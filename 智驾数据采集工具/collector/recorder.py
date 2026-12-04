# -*- coding: utf-8 -*-
"""采集引擎：把「遥测包」和「游戏画面」配成一条条训练样本。

线程/进程结构：

    ┌─ 捕获子进程 (CaptureProcess) ──┐      独立 GIL，不受 numpy 影响
    │  windows-capture -> 两段式缩放 │
    └────────────┬──────────────────┘
                 │ mp.Queue
    ┌─ 泵线程 (FrameSource) ─────────┐
    │  只保留最新一帧                │
    └────────────┬──────────────────┘
                 │ 取最新帧
    ┌─ 采集主循环 (net loop 线程) ───┐
    │  UDP 收包 -> 解析 -> 帧率闸门  │
    │  -> 配对 -> 写 sessions/x.csv  │
    └────────────┬──────────────────┘
                 │ queue.Queue
    ┌─ 存盘线程 (img saver) ─────────┐
    │  imencode + open() 异步落盘    │
    └───────────────────────────────┘

三个线程互不阻塞，所以 UDP 收包永远不会被磁盘 IO 或图像缩放拖慢。
"""

from __future__ import annotations

import os
import queue
import socket
import threading
import time

from .capture import FrameSource
from .dataset import (SessionWriter, merge_session_file, merge_telemetry_only,
                      next_session_name, safe_imwrite)
from .paths import DatasetPaths, dataset_paths
from .telemetry import packet_to_row, parse_packet

STATE_IDLE = "idle"
STATE_STARTING = "starting"
STATE_RUNNING = "running"
STATE_STOPPING = "stopping"
STATE_STOPPED = "stopped"
STATE_ERROR = "error"

STATE_LABELS = {
    STATE_IDLE: "空闲",
    STATE_STARTING: "正在启动",
    STATE_RUNNING: "采集中",
    STATE_STOPPING: "正在停止",
    STATE_STOPPED: "已停止",
    STATE_ERROR: "出错",
}

# 帧率闸门容差。
#
# 游戏按 60Hz 发遥测，间隔中位数约 16.65ms 且逐包抖动 ±0.5ms。如果闸门
# 严格要求间隔 >= 16.67ms，那么"早到一点点"的包会被整包丢掉，而被丢的包
# 后面那一包又要再等一整个周期 —— 实测 60.3 包/秒的输入只留下 38 帧/秒，
# 几乎丢掉四成数据（主项目历史采集 52.3fps / 目标 60fps 也是这个原因）。
#
# 放 8% 容差后：60Hz 输入能完整保留（实测 60.3 fps），而真正超频的输入
# 仍会被限制在目标帧率附近。
FPS_GATE_TOLERANCE = 0.92


def _default_log(message: str) -> None:
    print(message, flush=True)


class Recorder:
    """一次采集会话，可反复 start/stop。"""

    def __init__(self, cfg: dict, log=None):
        self.cfg = dict(cfg)
        self._log = log or _default_log

        self.paths: DatasetPaths = dataset_paths(self.cfg)
        self.state = STATE_IDLE
        self.session = ""
        self.window_title = ""
        self.window_hwnd = 0

        self._lock = threading.RLock()
        self._stop_evt = threading.Event()
        self._net_thread: threading.Thread | None = None
        self._saver_thread: threading.Thread | None = None
        self._sock: socket.socket | None = None
        self._frames: FrameSource | None = None
        self._writer: SessionWriter | None = None
        self._img_queue: queue.Queue | None = None
        self._capture_error = ""
        self._capture_warned = False

        self._start_time = 0.0
        self._first_row_time = 0.0
        self._last_packet_time = 0.0
        self._last_idle_hint = 0.0

        self._stats: dict = {
            "frames": 0,
            "images_queued": 0,
            "images_saved": 0,
            "images_failed": 0,
            "image_queue_dropped": 0,
            "packets_total": 0,
            "packets_bad": 0,
            "packets_not_racing": 0,
            "packets_below_speed": 0,
            "packets_fps_gated": 0,
            "capture_captured": 0,
            "capture_dropped": 0,
            "capture_errors": 0,
            "source_width": 0,
            "source_height": 0,
            "speed": 0.0,
            "steer": 0.0,
            "accel": 0.0,
            "brake": 0.0,
            "gear": 0,
            "rpm": 0.0,
            "norm_line": 0.0,
            "lap": 0,
            "record_fps": 0.0,
            "capture_fps": 0.0,
            "elapsed": 0.0,
            "telemetry_age": -1.0,
            "frame_age": -1.0,
        }
        self._result: dict = {}

    # ------------------------------------------------------------ 查询

    @property
    def running(self) -> bool:
        return self.state in (STATE_STARTING, STATE_RUNNING, STATE_STOPPING)

    def stats(self) -> dict:
        with self._lock:
            snapshot = dict(self._stats)
            first_row = self._first_row_time
        snapshot["state"] = self.state
        snapshot["state_label"] = STATE_LABELS.get(self.state, self.state)
        snapshot["session"] = self.session
        snapshot["window_title"] = self.window_title
        snapshot["output_dir"] = str(self.paths.dataset_dir)
        if first_row > 0:
            elapsed = time.time() - first_row
            snapshot["elapsed"] = elapsed
            if elapsed > 0:
                snapshot["record_fps"] = snapshot["frames"] / elapsed
                snapshot["capture_fps"] = snapshot["capture_captured"] / elapsed
        return snapshot

    def preview_frame(self):
        """采集过程中的最新画面（供界面预览）。"""
        source = self._frames
        return source.latest() if source is not None else None

    def result(self) -> dict:
        return dict(self._result)

    # ------------------------------------------------------------ 启动

    def start(self, session_name: str = "", window_title: str = "",
              window_hwnd: int = 0) -> tuple[bool, str]:
        if self.running:
            return False, "采集已经在运行中"

        self.state = STATE_STARTING
        self._stop_evt.clear()
        self._result = {}
        self._capture_error = ""
        self._capture_warned = False
        self._start_time = time.time()
        self._first_row_time = 0.0
        self._last_packet_time = 0.0
        self._last_idle_hint = 0.0
        with self._lock:
            for key, value in self._stats.items():
                if isinstance(value, bool):
                    continue
                if isinstance(value, int):
                    self._stats[key] = 0
                elif isinstance(value, float):
                    self._stats[key] = 0.0
            self._stats["telemetry_age"] = -1.0
            self._stats["frame_age"] = -1.0

        self.paths.create()
        self.window_title = window_title
        self.window_hwnd = int(window_hwnd or 0)

        # ---- 会话名（自动避开已有会话，绝不覆盖老数据）----
        prefix = session_name.strip() or str(self.cfg.get("session_prefix") or "manual_lap")
        try:
            self.session = next_session_name(
                prefix, self.paths,
                start=int(self.cfg.get("session_start_index", 1)))
        except Exception as exc:
            self.state = STATE_ERROR
            return False, f"无法生成会话名: {exc}"

        # ---- 单会话 CSV（崩溃安全的中间产物）----
        self._writer = SessionWriter(self.paths, self.session)
        try:
            self._writer.open()
        except Exception as exc:
            self.state = STATE_ERROR
            self._writer = None
            return False, f"无法创建会话文件: {exc}"

        # ---- 画面捕获 ----
        # 捕获是"增强项"：即使它起不来，遥测也要照常记录，
        # 而且必须给出人能看懂的原因，绝不能让整个采集崩掉。
        self._frames = None
        if self.cfg.get("save_images", True):
            target_fps = max(1, int(self.cfg.get("target_fps", 60) or 60))
            source = None
            try:
                source = FrameSource(
                    window_title=self.window_title,
                    window_hwnd=self.window_hwnd,
                    size=(int(self.cfg.get("image_width", 320)),
                          int(self.cfg.get("image_height", 180))),
                    queue_size=int(self.cfg.get("capture_queue_size", 32)),
                    minimum_update_interval=max(1, int(1000 / target_fps)),
                )
            except Exception as exc:
                self._capture_error = str(exc)
                self._log(f"[警告] 无法建立画面捕获: {exc}")
                self._log("[警告] 本次采集只记录遥测，没有图像（训练需要图像）")

            if source is not None:
                ok, message = source.start(timeout=8.0)
                if ok:
                    self._frames = source
                    self._log(f"[捕获] 已连接窗口: {self.window_title or '自动识别'}")
                else:
                    self._capture_error = message
                    source.stop()
                    self._log(f"[警告] 画面捕获启动失败: {message}")
                    self._log("[警告] 本次采集只记录遥测，没有图像（训练需要图像）")
        else:
            self._log("[捕获] 配置已关闭画面捕获，只记录遥测")

        # ---- UDP 遥测 ----
        ip = str(self.cfg.get("telemetry_ip", "0.0.0.0"))
        port = int(self.cfg.get("telemetry_port", 5606))
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            self._sock.bind((ip, port))
        except OSError as exc:
            self._log(f"[错误] 无法监听 {ip}:{port} -> {exc}")
            self._log("       端口被占用时，请先关闭其它采集/驾驶程序，"
                      "或在 config.json 里换一个端口（游戏端也要同步）。")
            self._abort_start()
            self.state = STATE_ERROR
            return False, f"UDP {ip}:{port} 绑定失败: {exc}"
        self._sock.settimeout(0.3)
        self._log(f"[遥测] 正在监听 {ip}:{port}（游戏里 Data Out 需指向本机该端口）")

        # ---- 存盘线程 ----
        if self._frames is not None:
            self._img_queue = queue.Queue(
                maxsize=max(8, int(self.cfg.get("image_queue_size", 256))))
            self._saver_thread = threading.Thread(
                target=self._saver_loop, daemon=True, name="fh-img-saver")
            self._saver_thread.start()

        # ---- 采集主循环 ----
        self._net_thread = threading.Thread(
            target=self._net_loop, daemon=True, name="fh-collect-loop")
        self._net_thread.start()

        self.state = STATE_RUNNING
        self._log(f"[开始] 会话 '{self.session}' 采集已启动")
        self._log(f"[目录] {self.paths.dataset_dir}")
        return True, self.session

    def _abort_start(self) -> None:
        """启动过程中途失败时的清理。"""
        self._stop_evt.set()
        self._cleanup_capture()
        if self._sock is not None:
            try:
                self._sock.close()
            except Exception:
                pass
            self._sock = None
        if self._img_queue is not None:
            try:
                self._img_queue.put_nowait(None)
            except Exception:
                pass
            self._img_queue = None
        if self._saver_thread is not None:
            self._saver_thread.join(timeout=5.0)
            self._saver_thread = None
        if self._writer is not None:
            self._writer.close()
            self._writer = None

    # ------------------------------------------------------------ 停止

    def stop(self, register_to_project: bool = True) -> dict:
        if self.state in (STATE_IDLE, STATE_STOPPED, STATE_ERROR):
            return self._result

        self.state = STATE_STOPPING
        self._log("[停止] 正在收尾 ...")
        self._stop_evt.set()

        if self._net_thread is not None:
            self._net_thread.join(timeout=5.0)
            self._net_thread = None

        if self._sock is not None:
            try:
                self._sock.close()
            except Exception:
                pass
            self._sock = None

        self._cleanup_capture()

        # 等存盘线程把队列里最后几张图写完，再做完整性校验
        if self._img_queue is not None:
            try:
                self._img_queue.put(None, timeout=1.0)
            except Exception:
                pass
        if self._saver_thread is not None:
            self._saver_thread.join(timeout=20.0)
            self._saver_thread = None
        self._img_queue = None

        if self._writer is not None:
            self._writer.close()

        with self._lock:
            frames = self._stats["frames"]
            saved = self._stats["images_saved"]
            failed = self._stats["images_failed"]
            dropped = self._stats["image_queue_dropped"]

        started = self._start_time
        finished = time.time()
        elapsed = max(0.0, finished - started)
        average_fps = frames / elapsed if elapsed > 0 else 0.0

        meta = {
            "driver": str(self.cfg.get("driver", "user")),
            "frames": frames,
            "images_saved": saved,
            "images_failed": failed,
            "image_queue_dropped": dropped,
            "window_title": self.window_title,
            "started_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(started)),
            "finished_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(finished)),
            "elapsed_seconds": round(elapsed, 1),
            "average_fps": round(average_fps, 2),
            "capture_error": self._capture_error,
            "config": {k: v for k, v in self.cfg.items() if not k.startswith("_")},
        }
        writer = self._writer
        if writer is not None:
            writer.write_meta(meta)

        # ---- 落库 ----
        # index.csv 是训练入口，必须每行都有真实图片：所以只在"保存图像"
        # 模式下才合并进去，并逐行校验图片确实存在。
        # 纯遥测模式的数据改存 telemetry_only.csv，一行都不丢。
        merged_rows = 0
        dropped_rows = 0
        telemetry_rows = 0
        if writer is not None and frames > 0:
            if self.cfg.get("save_images", True):
                merged_rows, dropped_rows, merge_note = merge_session_file(
                    self.paths, writer.csv_path)
                if merged_rows == 0:
                    # 开了图像采集却一张图都没成（独占全屏、窗口没找到、
                    # 安全软件拦截…）。这时候绝不能把整段数据丢掉，
                    # 退回遥测专用文件，至少把这一趟跑的遥测保住。
                    telemetry_rows, extra = merge_telemetry_only(
                        self.paths, writer.csv_path)
                    merge_note += f"；{extra}"
            else:
                telemetry_rows, merge_note = merge_telemetry_only(
                    self.paths, writer.csv_path)
        else:
            merge_note = "没有采集到数据，未写入 index.csv"
        self._log(f"[合并] {merge_note}")

        changed: list[str] = []
        project_dir = str(self.cfg.get("project_dir") or "").strip()
        if register_to_project and project_dir and merged_rows > 0:
            from .dataset import register_session_in_project
            changed = register_session_in_project(
                project_dir, self.session, meta["driver"], wp_dirty=False)

        summary = {
            "session": self.session,
            "frames": frames,
            "images_saved": saved,
            "images_failed": failed,
            "image_queue_dropped": dropped,
            "merged_rows": merged_rows,
            "dropped_rows": dropped_rows,
            "telemetry_rows": telemetry_rows,
            "merge_note": merge_note,
            "elapsed": elapsed,
            "average_fps": average_fps,
            "output_dir": str(self.paths.dataset_dir),
            "csv": str(writer.csv_path) if writer else "",
            "registered_files": changed,
            "capture_error": self._capture_error,
        }
        self._result = summary
        self._writer = None
        self.state = STATE_STOPPED

        self._log(f"[完成] 会话 {self.session}: 记录 {frames} 帧 / 存图 {saved} 张"
                  f"（耗时 {elapsed:.1f}s，平均 {average_fps:.1f} FPS）")
        if failed:
            self._log(f"[警告] 图片保存失败 {failed} 张，请检查磁盘空间与目录权限")
        if dropped:
            self._log(f"[警告] 存图队列溢出丢弃 {dropped} 帧"
                      "（磁盘较慢，可调低目标帧率或图像队列容量上限）")
        if dropped_rows:
            self._log(f"[警告] 有 {dropped_rows} 行因图片缺失未写入 index.csv"
                      "（这些行若写进去会让训练直接报错，所以被剔除）")
        for path in changed:
            self._log(f"[登记] 已写入 {path}")
        return summary

    def _cleanup_capture(self) -> None:
        if self._frames is not None:
            try:
                self._frames.stop()
            except Exception:
                pass
            self._frames = None

    # ------------------------------------------------------------ 采集主循环

    def _net_loop(self) -> None:
        """UDP 收包 -> 解析 -> 帧率闸门 -> 配对 -> 落盘。"""
        target_fps = float(self.cfg.get("target_fps", 60) or 0)
        min_interval = (1.0 / target_fps) * FPS_GATE_TOLERANCE if target_fps > 0 else 0.0
        require_race_on = bool(self.cfg.get("require_race_on", True))
        min_speed = float(self.cfg.get("min_speed", 0.0) or 0.0)
        quality = int(self.cfg.get("jpeg_quality", 90))

        last_frame_time = 0.0
        frame_idx = 0

        while not self._stop_evt.is_set():
            sock = self._sock
            if sock is None:
                break
            try:
                data, _addr = sock.recvfrom(2048)
            except socket.timeout:
                self._hint_if_idle()
                continue
            except OSError:
                break

            with self._lock:
                self._stats["packets_total"] += 1
            packet = parse_packet(data)
            if packet is None:
                with self._lock:
                    self._stats["packets_bad"] += 1
                continue

            self._last_packet_time = time.time()

            if require_race_on and packet["IsRaceOn"] != 1:
                with self._lock:
                    self._stats["packets_not_racing"] += 1
                continue

            if min_speed > 0 and packet["Speed"] < min_speed:
                with self._lock:
                    self._stats["packets_below_speed"] += 1
                continue

            # 帧率闸门：用 perf_counter（高精度单调钟）。
            # 用 time.time() 会与 Windows 约 15.6ms 的系统时钟节拍互相干扰，
            # 导致限速逻辑误跳大量包（历史实测 60fps 掉到 ~40fps）。
            now_pc = time.perf_counter()
            if min_interval and (now_pc - last_frame_time) < min_interval:
                with self._lock:
                    self._stats["packets_fps_gated"] += 1
                continue
            last_frame_time = now_pc

            if self._first_row_time <= 0:
                self._first_row_time = time.time()

            # ---- 取最新画面并入队异步存盘 ----
            image_name = ""
            source = self._frames
            if source is not None:
                image = source.latest()
                if image is not None:
                    image_name = f"{self.session}_{frame_idx:08d}.jpg"
                    try:
                        self._img_queue.put_nowait(
                            (image, self.paths.images_dir / image_name, quality))
                        with self._lock:
                            self._stats["images_queued"] += 1
                    except queue.Full:
                        # 队列满：本帧不留图片名。
                        # 若保留名字，CSV 就会指向一个不存在的图片，
                        # 后续训练打包图像库时直接崩（历史上踩过）。
                        with self._lock:
                            self._stats["image_queue_dropped"] += 1
                        image_name = ""

            row = packet_to_row(packet, self.session, frame_idx, image_name)
            try:
                if self._writer is not None:
                    self._writer.write_row(row)
            except Exception as exc:
                self._log(f"[错误] 写入会话 CSV 失败: {exc}")
                break

            frame_idx += 1

            with self._lock:
                self._stats["frames"] = frame_idx
                self._stats["speed"] = float(packet["Speed"])
                self._stats["steer"] = row["steer"]
                self._stats["accel"] = row["accel"]
                self._stats["brake"] = row["brake"]
                self._stats["gear"] = int(packet["Gear"])
                self._stats["rpm"] = float(packet["CurrentEngineRpm"])
                self._stats["norm_line"] = row["norm_line"]
                self._stats["lap"] = int(packet["LapNumber"])

            if frame_idx % 300 == 0:
                self._refresh_live_stats()

        self._refresh_live_stats()

    def _hint_if_idle(self) -> None:
        """长时间收不到遥测时给一次提示，避免用户对着空界面干等。"""
        now = time.time()
        if now - self._last_idle_hint < 5.0:
            return
        self._last_idle_hint = now
        with self._lock:
            frames = self._stats["frames"]
        if frames == 0:
            self._log("[等待] 还没收到遥测：请确认游戏已进入比赛，"
                      "且「数据输出 / Data Out」已开启并指向本机端口。")

    def _refresh_live_stats(self) -> None:
        with self._lock:
            if self._last_packet_time:
                self._stats["telemetry_age"] = time.time() - self._last_packet_time
            frames = self._stats["frames"]
        source = self._frames
        if source is None:
            return
        capture = source.stats()
        age = source.latest_age()
        with self._lock:
            self._stats["capture_captured"] = capture["captured"]
            self._stats["capture_dropped"] = capture["queue_dropped"]
            self._stats["capture_errors"] = capture["errors"]
            self._stats["source_width"] = capture["source_width"]
            self._stats["source_height"] = capture["source_height"]
            self._stats["frame_age"] = age

        # 捕获进程连上了、却一帧画面都收不到：几乎总是游戏跑在独占全屏。
        # 早点说出来，别让用户白采一整场。
        if not self._capture_warned and frames >= 300 and capture["captured"] == 0:
            self._capture_warned = True
            self._log("[警告] 已采集 300 帧但仍未收到任何画面。"
                      "最常见的原因是游戏处于「独占全屏」——"
                      "请改成「窗口化」或「无边框窗口」后重新开始采集，"
                      "否则本次不会保存任何图像。")

    # ------------------------------------------------------------ 存盘线程

    def _saver_loop(self) -> None:
        while True:
            item = self._img_queue.get()
            if item is None:
                self._img_queue.task_done()
                break
            image, path, quality = item
            ok, message = safe_imwrite(path, image, quality)
            with self._lock:
                if ok:
                    self._stats["images_saved"] += 1
                else:
                    self._stats["images_failed"] += 1
                    show = self._stats["images_failed"] <= 5
                if not ok and show:
                    self._log(f"[图片错误] {os.path.basename(str(path))}: {message}")
            self._img_queue.task_done()
        self._refresh_live_stats()


def format_summary_short(paths: DatasetPaths) -> str:
    """一行式数据集概览（界面/命令行状态栏用）。"""
    from .dataset import dataset_summary
    summary = dataset_summary(paths)
    return (f"{summary['index_rows']:,} 帧 / "
            f"{len(summary['sessions'])} 个会话 / "
            f"{summary['images_on_disk']:,} 张图")


def quick_summary(cfg: dict) -> str:
    return format_summary_short(dataset_paths(cfg))
