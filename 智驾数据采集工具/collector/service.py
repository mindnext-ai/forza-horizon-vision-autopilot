# -*- coding: utf-8 -*-
"""采集控制面板（桌面界面与网页界面共用的唯一控制层）。

为什么要有这一层：桌面窗口和网页端必须操作**同一个** Recorder 实例，
否则两边各自持有一份状态，就会出现"手机上点了开始、电脑上显示空闲"
这种鬼状态。所以所有控制动作都收敛到这里，两个界面只负责画界面。

职责：
  * 持有 Recorder（真正的采集引擎）与独立的预览捕获源
  * 保存最近若干条日志，并支持增量读取（网页端轮询用）
  * 提供统一的 start / stop / preview / stats / doctor 接口
"""

from __future__ import annotations

import collections
import threading
import time

from .capture import FrameSource
from .dataset import dataset_summary
from .paths import dataset_paths
from .recorder import STATE_LABELS, Recorder

LOG_CAPACITY = 500


class CollectorService:
    """采集控制面板。线程安全。"""

    def __init__(self, cfg: dict, log=None):
        self._lock = threading.RLock()
        self._cfg = dict(cfg)
        self._external_log = log

        self._lines: collections.deque = collections.deque(maxlen=LOG_CAPACITY)
        self._seq = 0

        self.recorder = Recorder(self._cfg, log=self.emit)
        self._preview: FrameSource | None = None
        self._preview_title = ""

    # ------------------------------------------------------------ 配置

    @property
    def cfg(self) -> dict:
        with self._lock:
            return dict(self._cfg)

    def update_config(self, new_cfg: dict) -> None:
        """更新配置，并同步到 Recorder（输出目录等立即生效）。"""
        with self._lock:
            self._cfg.update(new_cfg)
            self.recorder.cfg = self._cfg
            self.recorder.paths = dataset_paths(self._cfg)

    def dataset_dir(self):
        return dataset_paths(self.cfg).dataset_dir

    # ------------------------------------------------------------ 日志

    def emit(self, message: str) -> None:
        """写入日志。Recorder 的后台线程也会调这里，必须线程安全。"""
        stamp = time.strftime("%H:%M:%S")
        with self._lock:
            self._seq += 1
            self._lines.append((self._seq, f"{stamp}  {message}"))
        if self._external_log is not None:
            try:
                self._external_log(message)
            except Exception:
                pass

    def log_since(self, since: int = 0) -> tuple[list[dict], int]:
        """返回 (新增日志, 最新序号)。since=0 时返回最近 200 条。"""
        with self._lock:
            if since <= 0:
                newest = list(self._lines)[-200:]
            else:
                newest = [item for item in self._lines if item[0] > since]
            return ([{"seq": seq, "text": text} for seq, text in newest],
                    self._seq)

    # ------------------------------------------------------------ 画面

    @property
    def preview_on(self) -> bool:
        with self._lock:
            return self._preview is not None

    def start_preview(self, window_title: str = "", window_hwnd: int = 0
                      ) -> tuple[bool, str]:
        """只开预览不采数据（用来确认能采到画面）。"""
        if self.recorder.running:
            return False, "正在采集中，预览直接看采集画面即可"
        with self._lock:
            if self._preview is not None:
                return True, "预览已开启"
        cfg = self.cfg
        try:
            source = FrameSource(
                window_title=window_title, window_hwnd=window_hwnd,
                size=(int(cfg.get("image_width", 320)),
                      int(cfg.get("image_height", 180))),
                queue_size=32, minimum_update_interval=16)
        except Exception as exc:
            return False, f"无法建立捕获进程: {exc}"

        ok, message = source.start(timeout=8.0)
        if not ok:
            source.stop()
            return False, message

        with self._lock:
            self._preview = source
            self._preview_title = window_title or f"hwnd={window_hwnd}"
        self.emit(f"[预览] 已开始预览：{self._preview_title}")
        return True, "预览已开启"

    def stop_preview(self) -> None:
        with self._lock:
            source, self._preview = self._preview, None
            self._preview_title = ""
        if source is not None:
            try:
                source.stop()
            except Exception:
                pass
            self.emit("[预览] 已停止预览")

    def preview_frame(self):
        """当前该显示的一帧：采集中用采集画面，否则用独立预览。"""
        if self.recorder.running:
            frame = self.recorder.preview_frame()
            if frame is not None:
                return frame
        with self._lock:
            source = self._preview
        return source.latest() if source is not None else None

    def preview_age(self) -> float:
        if self.recorder.running:
            age = self.recorder.stats().get("frame_age", -1.0)
            if age >= 0:
                return age
        with self._lock:
            source = self._preview
        return source.latest_age() if source is not None else -1.0

    # ------------------------------------------------------------ 采集

    @property
    def running(self) -> bool:
        return self.recorder.running

    def start_recording(self, session_name: str = "", window_title: str = "",
                        window_hwnd: int = 0) -> tuple[bool, str]:
        if self.recorder.running:
            return False, "采集已经在运行中"
        # 采集和独立预览会抢同一个窗口的捕获资源，先把预览关掉
        self.stop_preview()
        ok, message = self.recorder.start(session_name=session_name,
                                          window_title=window_title,
                                          window_hwnd=window_hwnd)
        return ok, message

    def stop_recording(self, register_to_project: bool = True) -> dict:
        return self.recorder.stop(register_to_project=register_to_project)

    def result(self) -> dict:
        return self.recorder.result()

    # ------------------------------------------------------------ 状态

    def stats(self) -> dict:
        """给界面用的完整快照（采集统计 + 预览状态）。"""
        snapshot = self.recorder.stats()
        with self._lock:
            preview_on = self._preview is not None
            preview_title = self._preview_title
        snapshot["preview_on"] = preview_on
        snapshot["preview_title"] = preview_title
        snapshot["state_label"] = STATE_LABELS.get(snapshot.get("state", ""),
                                                   snapshot.get("state", ""))
        age = self.preview_age()
        snapshot["preview_age"] = age
        return snapshot

    def summary(self) -> dict:
        try:
            return dataset_summary(dataset_paths(self.cfg))
        except Exception:
            return {"index_rows": 0, "images_on_disk": 0,
                    "telemetry_only_rows": 0, "sessions": {}}

    def list_windows(self) -> list[dict]:
        from .window import detect_game_windows
        return [{"hwnd": w.hwnd, "title": w.title, "label": w.label,
                 "generation": w.generation, "width": w.width,
                 "height": w.height, "minimized": w.minimized,
                 "score": w.score}
                for w in detect_game_windows()]

    def pick_window(self, title_hint: str = ""):
        from .window import resolve_window
        return resolve_window(title_hint)

    def doctor_text(self, deep: bool = False) -> tuple[str, int]:
        """跑一次环境自检，返回 (报告文本, 失败项数)。"""
        from .doctor import format_report, run_checks, summarize
        checks = run_checks(self.cfg, deep=deep, capture_seconds=3.0)
        _, _, fail = summarize(checks)
        return format_report(checks, self.cfg), fail

    def shutdown(self) -> None:
        self.stop_preview()
        if self.recorder.running:
            try:
                self.recorder.stop()
            except Exception:
                pass
