#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""内置功能测试 —— 换电脑后判断"这份工具在这台机器上是否真的可用"。

覆盖范围：
  1. 遥测包解析（323/324/更长、异常长度、归一化边界）
  2. 窗口识别（中英文 FH4/FH5/FH6 标题、非游戏窗口）
  3. 会话名自动递增（绝不覆盖已有会话）
  4. 中文路径下的图像读写
  5. index.csv 合并 + 缺图行剔除
  6. 端到端：模拟遥测 -> 采集 -> index.csv（不需要游戏）
  7. 端到端带图：伪造画面源 -> 存图 -> 合并后每行都有图
  8. 图形界面能否正常构建

用法:
    python main.py --self-test
    python main.py --self-test --quick     （跳过费时的端到端用例）
"""

from __future__ import annotations

import csv
import os
import shutil
import socket
import sys
import traceback
from pathlib import Path

TOOL_ROOT = Path(__file__).resolve().parent
if str(TOOL_ROOT) not in sys.path:
    sys.path.insert(0, str(TOOL_ROOT))
# 依赖装在工具目录下的 vendor/（见 run.bat 与 main.py）
_VENDOR = TOOL_ROOT / "vendor"
if _VENDOR.is_dir() and str(_VENDOR) not in sys.path:
    sys.path.insert(0, str(_VENDOR))

import numpy as np  # noqa: E402

from collector import telemetry  # noqa: E402
from collector import window as window_mod  # noqa: E402
from collector.branding import APP_NAME, PUBLISHER, VERSION  # noqa: E402
from collector.dataset import (SessionWriter, dataset_summary,  # noqa: E402
                               merge_session_file, next_session_name,
                               read_registry, safe_imread, safe_imwrite)
from collector.paths import DatasetPaths, is_frozen, tool_root  # noqa: E402
from collector.recorder import Recorder  # noqa: E402
from collector.simulator import SimulatedGame  # noqa: E402

REQUIRED_COLUMNS = ["session", "frame_index", "image_path", "steer", "accel",
                    "brake", "speed", "norm_line", "pos_x", "pos_z", "yaw",
                    "slip_fl", "slip_fr", "slip_rl", "slip_rr"]


# ---------------------------------------------------------------- 测试框架

class Runner:
    def __init__(self):
        self.passed = 0
        self.failed = 0
        self.skipped = 0
        self.failures: list[tuple[str, str]] = []

    def run(self, name: str, func, *args, **kwargs):
        try:
            result = func(*args, **kwargs)
        except SkipTest as exc:
            self.skipped += 1
            print(f"  [跳过] {name} —— {exc}")
            return
        except Exception:
            self.failed += 1
            detail = traceback.format_exc()
            self.failures.append((name, detail))
            print(f"  [失败] {name}")
            for line in detail.strip().splitlines()[-4:]:
                print(f"         {line}")
            return
        if result is False:
            self.failed += 1
            self.failures.append((name, "断言返回 False"))
            print(f"  [失败] {name}")
            return
        self.passed += 1
        note = f" —— {result}" if isinstance(result, str) else ""
        print(f"  [通过] {name}{note}")


class SkipTest(Exception):
    pass


def check(condition, message: str) -> None:
    if not condition:
        raise AssertionError(message)


# ---------------------------------------------------------------- 用例

def test_telemetry_parse():
    """遥测包解析与归一化。"""
    packet = telemetry.build_packet(Speed=12.5, Steer=127, Accel=255,
                                    Brake=128, NormalizedDrivingLine=-127,
                                    Gear=4, IsRaceOn=1)
    check(len(packet) == telemetry.PACKET_SIZE_ALIGNED,
          f"包长应为 {telemetry.PACKET_SIZE_ALIGNED}，实际 {len(packet)}")

    parsed = telemetry.parse_packet(packet)
    check(parsed is not None, "标准包解析返回 None")
    check(abs(parsed["Speed"] - 12.5) < 1e-4, "Speed 解析错误")

    row = telemetry.packet_to_row(parsed, "s1", 0, "a.jpg")
    check(abs(row["steer"] - 1.0) < 1e-6, f"steer 归一化错误: {row['steer']}")
    check(abs(row["accel"] - 1.0) < 1e-6, "accel 归一化错误")
    check(abs(row["brake"] - 128 / 255) < 1e-6, "brake 归一化错误")
    check(abs(row["norm_line"] + 1.0) < 1e-6, "norm_line 归一化错误")
    check(row["gear"] == 4, "gear 解析错误")

    # 323 字节（无尾部填充）
    short = packet[:-1]
    check(len(short) == telemetry.PACKET_SIZE_MIN, "短包长度构造失败")
    check(telemetry.parse_packet(short) is not None, "323 字节包解析失败")

    # 更长（FH5/FH6 尾部扩展）应截断解析而不是失败
    longer = packet + b"\x00" * 40
    check(telemetry.parse_packet(longer) is not None, "扩展包解析失败")

    # 明显非法的长度必须被拒绝
    check(telemetry.parse_packet(b"\x00" * 100) is None, "非法长度未被拒绝")
    check(telemetry.parse_packet(b"") is None, "空包未被拒绝")

    # 全部必需列都要能生成
    missing = [c for c in REQUIRED_COLUMNS if c not in row]
    check(not missing, f"CSV 行缺少列: {missing}")
    return "323/324/扩展包均正常，归一化与列定义正确"


def test_window_classify():
    """窗口标题识别规则。"""
    cases = [
        ("极限竞速：地平线 4", "FH4"),
        ("极限竞速:地平线5", "FH5"),
        ("极限竞速：地平线 6", "FH6"),
        ("Forza Horizon 4", "FH4"),
        ("Forza Horizon 5", "FH5"),
        ("FORZAHORIZON6", "FH6"),
        ("ForzaHorizon4.exe", "FH4"),
    ]
    for title, expected in cases:
        matched, generation = window_mod.classify(title)
        check(matched, f"未识别为游戏窗口: {title!r}")
        check(generation == expected,
              f"{title!r} 代数识别为 {generation!r}，期望 {expected!r}")

    for title in ["记事本", "Google Chrome", APP_NAME,
                  "Visual Studio Code", ""]:
        matched, _ = window_mod.classify(title)
        check(not matched, f"误判为游戏窗口: {title!r}")

    normalized = window_mod.normalize_title("极限竞速：地平线 4")
    check(normalized == "极限竞速地平线4", f"归一化结果异常: {normalized}")

    windows = window_mod.enumerate_windows()
    check(isinstance(windows, list) and len(windows) > 0,
          "枚举窗口返回空列表（这台机器上没有可见窗口？）")
    return f"识别规则正确；本机可见窗口 {len(windows)} 个"


def test_session_naming(tmp_root: Path):
    """会话名自动递增，绝不生成重名。"""
    paths = DatasetPaths(tmp_root / "ds_naming")
    paths.create()

    first = next_session_name("manual_lap", paths)
    check(first == "manual_lap_01", f"首个会话名应为 manual_lap_01，实际 {first}")

    # 登记之后必须跳到 02
    with open(paths.sessions_txt, "a", encoding="utf-8") as handle:
        handle.write("manual_lap_01\tuser\t100\t100\t2026-01-01T00:00:00\n")
    second = next_session_name("manual_lap", paths)
    check(second == "manual_lap_02", f"递增结果错误: {second}")

    # 带位数的前缀要沿用位数
    third = next_session_name("manual_lap_07", paths)
    check(third == "manual_lap_07", f"带编号前缀结果错误: {third}")

    # 已存在的 index.csv 里的会话也要算占用
    with open(paths.index_csv, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["session", "frame_index"])
        writer.writeheader()
        writer.writerow({"session": "manual_lap_02", "frame_index": 0})
        writer.writerow({"session": "manual_lap_03", "frame_index": 0})
    fourth = next_session_name("manual_lap", paths)
    check(fourth == "manual_lap_04",
          f"应跳过 index.csv 中已用的名字，实际 {fourth}")
    return "自动递增与占用检测正确"


def test_image_io_chinese_path(tmp_root: Path):
    """中文路径下的图像读写（OpenCV 经典坑的回归测试）。"""
    target_dir = tmp_root / "中文目录测试" / "images"
    target_dir.mkdir(parents=True, exist_ok=True)
    path = target_dir / "手动圈_00000001.jpg"

    image = np.zeros((180, 320, 3), dtype=np.uint8)
    image[:, :, 2] = 200
    image[10:40, 20:80] = 255

    ok, message = safe_imwrite(path, image, 90)
    check(ok, f"中文路径写入失败: {message}")
    check(path.is_file() and path.stat().st_size > 0, "写入的文件为空")

    back = safe_imread(path)
    check(back is not None, "中文路径读回失败")
    check(back.shape == (180, 320, 3), f"读回尺寸异常: {back.shape}")
    check(int(back[20, 30, 2]) > 200, "读回像素与写入不一致")
    return f"可在含中文的路径下正常读写（{path.stat().st_size:,} 字节）"


def test_merge_and_missing_images(tmp_root: Path):
    """合并进 index.csv，并剔除缺图的行。"""
    paths = DatasetPaths(tmp_root / "ds_merge")
    paths.create()

    writer = SessionWriter(paths, "manual_lap_01")
    writer.open()
    for index in range(4):
        name = f"manual_lap_01_{index:08d}.jpg"
        row = telemetry.packet_to_row(
            telemetry.parse_packet(telemetry.build_packet(Speed=10.0 + index)),
            "manual_lap_01", index, name)
        writer.write_row(row)
    writer.close()

    # 只写其中 3 张图，第 2 帧故意缺图
    for index in (0, 2, 3):
        name = f"manual_lap_01_{index:08d}.jpg"
        image = np.full((180, 320, 3), index * 20, dtype=np.uint8)
        ok, message = safe_imwrite(paths.images_dir / name, image, 90)
        check(ok, f"造图失败: {message}")

    merged, dropped, note = merge_session_file(paths, writer.csv_path)
    check(merged == 3, f"应合并 3 行，实际 {merged}（{note}）")
    check(dropped == 1, f"应剔除 1 行缺图，实际 {dropped}")

    with open(paths.index_csv, "r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    check(len(rows) == 3, f"index.csv 应有 3 行，实际 {len(rows)}")
    for row in rows:
        check((paths.images_dir / row["image_path"]).is_file(),
              f"index.csv 引用了不存在的图片: {row['image_path']}")
    header = set(rows[0].keys())
    missing = [c for c in REQUIRED_COLUMNS if c not in header]
    check(not missing, f"index.csv 缺少训练脚本需要的列: {missing}")

    # 幂等：再合并一次不应重复写入
    merged2, _, note2 = merge_session_file(paths, writer.csv_path)
    check(merged2 == 0, f"重复合并应被跳过，实际写入 {merged2} 行（{note2}）")

    registry = read_registry(paths)
    check(len(registry) == 1 and registry[0]["session"] == "manual_lap_01",
          f"sessions.txt 登记异常: {registry}")
    return "合并 3 行 / 剔除 1 行缺图 / 重复合并被正确跳过"


def _free_udp_port() -> int:
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])
    finally:
        sock.close()


def _free_tcp_port() -> int:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])
    finally:
        sock.close()


def test_web_dashboard(tmp_root: Path, seconds: float = 2.5):
    """网页远程查看：口令、接口、以及"用 HTTP 遥控采集"的完整闭环。

    这是远程功能的真实回归 —— 不是只看页面能不能渲染，而是真的通过
    HTTP 开始采集、灌入模拟遥测、再通过 HTTP 停止，最后核对数据落库。
    """
    import json
    import time as _time
    from urllib.error import HTTPError
    from urllib.request import Request, urlopen

    from collector.service import CollectorService
    from collector.webui import WebDashboard

    cfg = {
        "output_dir": str(tmp_root / "ds_web"),
        "telemetry_ip": "127.0.0.1",
        "telemetry_port": _free_udp_port(),
        "save_images": False,
        "target_fps": 60,
        "require_race_on": True,
        "session_prefix": "web_test",
        "session_start_index": 1,
        "driver": "user",
        "project_dir": "",
    }
    token = "testtoken"
    service = CollectorService(cfg)
    port = _free_tcp_port()
    dashboard = WebDashboard(service, host="127.0.0.1", port=port, token=token)
    ok, _url, message = dashboard.start()
    check(ok, f"网页服务启动失败: {message}")

    base = f"http://127.0.0.1:{port}/"
    try:
        # ---- 1) 没带口令必须被拒绝 ----
        try:
            urlopen(base, timeout=5)
            raise AssertionError("不带访问口令竟然能打开首页")
        except HTTPError as exc:
            check(exc.code == 403, f"无口令应返回 403，实际 {exc.code}")

        # ---- 2) 带口令能拿到页面 ----
        html = urlopen(base + f"?k={token}", timeout=5).read().decode("utf-8")
        check("<html" in html.lower(), "首页不是 HTML")
        for marker in ("实时画面", "开始采集", "停止并保存", "stream.mjpg"):
            check(marker in html, f"页面里缺少关键元素: {marker}")

        # ---- 3) JSON 接口 ----
        stats = json.loads(urlopen(base + f"api/stats?k={token}", timeout=5).read())
        for key in ("state", "frames", "images_saved", "record_fps",
                    "telemetry_age", "state_label"):
            check(key in stats, f"/api/stats 缺少字段: {key}")
        check(stats["state"] == "idle", f"初始状态应为 idle: {stats['state']}")

        # ---- 4) 快照接口返回真 JPEG ----
        shot = urlopen(base + f"api/preview.jpg?k={token}", timeout=5).read()
        check(shot[:2] == b"\xff\xd8", "快照不是 JPEG（缺少 SOI 标记）")

        # ---- 5) MJPEG 流 ----
        stream = urlopen(base + f"stream.mjpg?k={token}", timeout=8)
        ctype = stream.headers.get("Content-Type", "")
        check("multipart/x-mixed-replace" in ctype,
              f"视频流 Content-Type 不对: {ctype}")
        chunk = b""
        deadline = _time.time() + 8
        while _time.time() < deadline:
            if b"--fhframe" in chunk and b"\xff\xd8" in chunk:
                break
            piece = stream.read(512)
            if not piece:
                break
            chunk += piece
        stream.close()
        check(b"--fhframe" in chunk, "视频流里没有 multipart 分界")
        check(b"\xff\xd8" in chunk, "视频流里没有 JPEG 帧")

        # ---- 6) 通过 HTTP 遥控采集（真闭环）----
        body = json.dumps({"session": "web_test"}).encode("utf-8")
        request = Request(base + f"api/start?k={token}", data=body,
                          headers={"Content-Type": "application/json"})
        started = json.loads(urlopen(request, timeout=15).read())
        check(started.get("ok"), f"远程开始采集失败: {started}")

        game = SimulatedGame(ip="127.0.0.1", port=cfg["telemetry_port"], fps=60)
        game.start()
        try:
            deadline = _time.time() + seconds
            while _time.time() < deadline:
                _time.sleep(0.2)
            live = json.loads(urlopen(base + f"api/stats?k={token}",
                                      timeout=5).read())
            check(live["state"] == "running",
                  f"远程启动后状态应为 running: {live['state']}")
            check(live["frames"] > 30,
                  f"远程采集帧数过少: {live['frames']}")
            check(live["speed"] > 0.5, "远程遥测里没有速度数据")
        finally:
            game.stop()

        request = Request(base + f"api/stop?k={token}", data=b"{}",
                          headers={"Content-Type": "application/json"})
        stopped = json.loads(urlopen(request, timeout=30).read())
        check(stopped.get("ok"), f"远程停止失败: {stopped}")
        check(stopped.get("frames", 0) > 30,
              f"远程停止返回的帧数过少: {stopped.get('frames')}")

        # ---- 7) 数据真的落库了 ----
        paths = DatasetPaths(cfg["output_dir"])
        telemetry_csv = paths.dataset_dir / "telemetry_only.csv"
        check(telemetry_csv.is_file(), "远程采集没有产出 telemetry_only.csv")
        with open(telemetry_csv, "r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        check(len(rows) > 30, f"落库行数过少: {len(rows)}")
        check(rows[0]["session"] == "web_test_01",
              f"会话名异常: {rows[0]['session']}")

        # ---- 8) 日志增量接口 ----
        log = json.loads(urlopen(base + f"api/log?k={token}&since=0",
                                 timeout=5).read())
        check(log["lines"] and log["seq"] > 0, "日志接口没有返回内容")

        return (f"口令校验/页面/统计/快照/MJPEG 全部正常；"
                f"HTTP 遥控采集落库 {len(rows)} 行")
    finally:
        dashboard.stop()
        service.shutdown()


def test_end_to_end_telemetry_only(tmp_root: Path, seconds: float = 3.0):
    """端到端：模拟遥测 -> 采集 -> index.csv（不需要游戏、不需要画面）。"""
    cfg = {
        "output_dir": str(tmp_root / "ds_e2e"),
        "telemetry_ip": "127.0.0.1",
        "telemetry_port": _free_udp_port(),
        "save_images": False,
        "target_fps": 60,
        "require_race_on": True,
        "session_prefix": "manual_lap",
        "session_start_index": 1,
        "driver": "user",
        "project_dir": "",
    }
    logs: list[str] = []
    recorder = Recorder(cfg, log=logs.append)
    ok, message = recorder.start()
    check(ok, f"采集启动失败: {message}")

    game = SimulatedGame(ip="127.0.0.1", port=cfg["telemetry_port"], fps=60)
    game.start()
    try:
        import time
        deadline = time.time() + seconds
        while time.time() < deadline:
            time.sleep(0.2)
    finally:
        game.stop()
        summary = recorder.stop(register_to_project=False)

    check(summary["frames"] > 60,
          f"3 秒应记录 60 帧以上，实际 {summary['frames']}")
    # 帧率闸门容差回归：60Hz 输入必须基本被完整保留。
    # 闸门若要求间隔严格 >= 16.67ms，实测只能留下 38fps（丢掉近四成）。
    expected = 60 * seconds * 0.80
    check(summary["frames"] >= expected,
          f"{seconds:.0f} 秒内应记录至少 {expected:.0f} 帧（目标 60fps），"
          f"实际只有 {summary['frames']} 帧 —— 帧率闸门在丢帧")
    check(summary["telemetry_rows"] == summary["frames"],
          f"遥测行数 {summary['telemetry_rows']} 与帧数 {summary['frames']} 不一致")
    check(summary["merged_rows"] == 0,
          "纯遥测模式不应写入 index.csv —— 训练入口必须每行都有图片")

    paths = DatasetPaths(cfg["output_dir"])
    check(not paths.index_csv.is_file(),
          "纯遥测模式不应生成 index.csv")
    telemetry_csv = paths.dataset_dir / "telemetry_only.csv"
    check(telemetry_csv.is_file(), "telemetry_only.csv 未生成")

    with open(telemetry_csv, "r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    check(len(rows) > 60, f"telemetry_only.csv 只有 {len(rows)} 行")
    missing = [c for c in REQUIRED_COLUMNS if c not in rows[0]]
    check(not missing, f"telemetry_only.csv 缺少列: {missing}")

    # 派生列要能算出有意义的标签，否则训练时会被判定为无效数据
    speeds = [float(r["speed"]) for r in rows]
    check(max(speeds) - min(speeds) > 1.0, "速度没有变化，模拟数据不合理")
    steers = [float(r["steer"]) for r in rows]
    check(max(abs(s) for s in steers) > 0.01, "转向始终为 0")
    sessions = {r["session"] for r in rows}
    check(sessions == {"manual_lap_01"}, f"会话名异常: {sessions}")

    fps = summary["frames"] / max(1e-6, summary["elapsed"])
    return (f"{summary['frames']} 帧 / {fps:.1f} FPS / "
            f"telemetry_only.csv {len(rows)} 行 / 列完整")


class _FakeFrameSource:
    """伪造的捕获源：不依赖游戏窗口，用来单独验证存图链路。"""

    def __init__(self, **_kwargs):
        self._frame = np.zeros((180, 320, 3), dtype=np.uint8)
        self._frame[:, :, 1] = 120
        self._frame[40:80, 60:160] = 255
        self._alive = False

    def start(self, timeout: float = 8.0):
        self._alive = True
        return True, ""

    def latest(self):
        return self._frame

    def latest_age(self) -> float:
        return 0.01

    def stats(self) -> dict:
        return {"captured": 1, "queue_dropped": 0, "errors": 0,
                "source_width": 1920, "source_height": 1080, "alive": self._alive}

    def is_alive(self) -> bool:
        return self._alive

    def stop(self) -> None:
        self._alive = False


def test_end_to_end_with_images(tmp_root: Path, seconds: float = 2.5):
    """端到端带图：伪造画面源 -> 真实存图 -> 合并后每行都有图。"""
    import collector.recorder as recorder_module

    cfg = {
        "output_dir": str(tmp_root / "ds_e2e_img"),
        "telemetry_ip": "127.0.0.1",
        "telemetry_port": _free_udp_port(),
        "save_images": True,
        "target_fps": 60,
        "require_race_on": True,
        "session_prefix": "manual_lap",
        "session_start_index": 1,
        "driver": "user",
        "jpeg_quality": 90,
        "project_dir": "",
    }

    original = recorder_module.FrameSource
    recorder_module.FrameSource = _FakeFrameSource
    try:
        recorder = Recorder(cfg, log=lambda _m: None)
        ok, message = recorder.start()
        check(ok, f"采集启动失败: {message}")

        game = SimulatedGame(ip="127.0.0.1", port=cfg["telemetry_port"], fps=60)
        game.start()
        try:
            import time
            deadline = time.time() + seconds
            while time.time() < deadline:
                time.sleep(0.2)
        finally:
            game.stop()
            summary = recorder.stop(register_to_project=False)
    finally:
        recorder_module.FrameSource = original

    check(summary["frames"] > 40, f"记录帧数过少: {summary['frames']}")
    expected = 60 * seconds * 0.70
    check(summary["frames"] >= expected,
          f"{seconds:.0f} 秒内应记录至少 {expected:.0f} 帧（目标 60fps），"
          f"实际只有 {summary['frames']} 帧")
    check(summary["images_saved"] > 40,
          f"存图数量过少: {summary['images_saved']}")
    check(summary["images_failed"] == 0,
          f"有 {summary['images_failed']} 张图保存失败")

    paths = DatasetPaths(cfg["output_dir"])
    with open(paths.index_csv, "r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    check(len(rows) > 40, f"index.csv 行数过少: {len(rows)}")

    missing = [r for r in rows if not (paths.images_dir / r["image_path"]).is_file()]
    check(not missing,
          f"index.csv 中有 {len(missing)} 行引用了不存在的图片")
    check(all(r["image_path"] for r in rows), "存在 image_path 为空的行")

    # 图片要能真的解码出来，且尺寸是训练时用的 320x180
    sample = safe_imread(paths.images_dir / rows[0]["image_path"])
    check(sample is not None, "抽样图片无法解码")
    check(sample.shape[:2] == (180, 320), f"图片尺寸异常: {sample.shape}")

    summary_text = dataset_summary(paths)
    return (f"{len(rows)} 行全部有图，抽样解码 {sample.shape}；"
            f"磁盘图片 {summary_text['images_on_disk']} 张")


def test_render3d_math():
    """3D 投影数学：右手系、透视收敛、近平面裁剪。

    这段数学错了会"看起来像 3D 但方向是反的"，肉眼很难发现，
    所以用可验证的不变量把它锁住。

    注意相机参数的选择：为了让"+z 向上 => 屏幕 y 更小"这条断言成立，
    注视点高度必须 ≥ 相机高度（否则相机是俯视的，抬高物体会更靠近屏幕中心
    而不是简单地向上移动）。这里用 pitch=0、目标高度=相机高度，
    得到一条水平的视线——这是自车正前方平视的几何，最容易验证。
    """
    import math as _math

    from collector.render3d import Camera, Projector

    width, height = 640, 360
    # 水平视线：相机在车后 10m 高 2m，注视点在前方 10m 同样高 2m。
    # 这样"+z 向上 => 屏幕 y 变小"这条断言才成立（俯视相机下不成立）。
    from collector.render3d import Camera as _Camera

    class _LevelCamera(_Camera):
        def target(self):
            return (0.0, 10.0, self.height)

    proj = Projector(_LevelCamera(yaw_deg=0.0, pitch_deg=0.0, distance=10.0,
                                  height=2.0, fov_deg=60.0), width, height)

    # 1) 相机在车后 10m、高 2m；注视点在前方 10m、同样高 2m
    check(abs(proj.eye[0]) < 1e-6 and abs(proj.eye[1] + 10.0) < 1e-6,
          f"相机位置不对: {proj.eye}")

    # 2) 相机正前方的点必须落在画面垂直中心（视线水平）
    on_axis = proj.project(0.0, 20.0, 2.0)
    check(on_axis is not None, "正前方点不该被裁掉")
    check(abs(on_axis[0] - width / 2) < 2.0,
          f"正前方点 x 应≈中心，实际 {on_axis[0]:.1f}")
    check(abs(on_axis[1] - height / 2) < 2.0,
          f"视线上点的 y 应≈中心，实际 {on_axis[1]:.1f}")

    # 3) +x = 车辆右侧 => 屏幕 x 变大
    right = proj.project(3.0, 20.0, 2.0)
    check(right is not None and right[0] > on_axis[0],
          "坐标系方向错误：+x 应投影到屏幕右侧")

    # 4) +z = 向上 => 屏幕 y 变小（屏幕 y 向下增长）
    up = proj.project(0.0, 20.0, 4.0)
    check(up is not None and up[1] < on_axis[1],
          "坐标系方向错误：+z 应投影到屏幕上方")

    # 5) 透视收敛：同样横向偏移，远点更靠近画面中心
    near = proj.project(2.0, 12.0, 2.0)
    far = proj.project(2.0, 45.0, 2.0)
    check(near is not None and far is not None, "测试点被裁掉了")
    check(abs(far[0] - width / 2) < abs(near[0] - width / 2),
          "透视错误：远点的横向偏移应更小")

    # 6) 相机背后的点必须被裁掉
    check(proj.project(0.0, -50.0, 2.0) is None, "相机背后的点应返回 None")

    # 7) 跨越近平面的线段裁成可见段；完全在背后的整段丢弃
    clipped = proj.clip_segment((0.0, -30.0, 2.0), (0.0, 30.0, 2.0))
    check(clipped is not None, "跨越近平面的线段不该被整段丢弃")
    check(proj.project(*clipped[0]) is not None
          and proj.project(*clipped[1]) is not None,
          "裁剪后的端点仍应可见")
    check(proj.clip_segment((0.0, -30.0, 2.0), (0.0, -20.0, 2.0)) is None,
          "完全在相机背后的线段应被丢弃")

    # 8) 焦距与视场角一致
    focal = (height / 2.0) / _math.tan(_math.radians(60.0) / 2)
    check(abs(proj.focal - focal) < 1e-6, "焦距计算与视场角不一致")

    # 9) 默认相机（俯视第三人称）下也必须能正常投影，不返回 None
    default_proj = Projector(Camera(), width, height)
    sample = default_proj.project(0.0, 8.0, 0.5)
    check(sample is not None, "默认相机参数下自车前方点不可见")

    return "坐标系方向、透视收敛、近平面裁剪、焦距一致性均正确"


def test_scene_builder():
    """场景构建：来源标注正确，且不凭空编造数据。"""
    from collector.datasource3d import SceneBuilder

    builder = SceneBuilder()
    empty = builder.build({})
    check(empty["valid"] is False, "空输入应标记为无效")

    payload = {
        "t": 1.0, "speed": 20.0, "steer_act": 0.1, "accel_act": 0.5,
        "brake_act": 0.0, "gear": 3, "line_act": 0.2, "enabled": True,
        "race_on": True, "wp_valid": True, "safety_level": "SAFE",
        "danger_score": 0.2, "danger_cars": 2, "pipeline_ms": 6.5,
        "wp_lat": [0.0, 0.5, 1.0], "wp_fwd": [5.0, 12.0, 22.0],
        "wp_spd": [20.0, 19.0, 18.0],
    }
    scene = builder.build(payload)
    check(scene["valid"], "有效输入应标记为有效")
    check(scene["ego"]["speed"] == 20.0, "速度未正确传递")

    wp = SceneBuilder.find(scene, "waypoint")
    check(wp is not None, "缺少预测轨迹元素")
    check(wp.source == "model", f"预测轨迹来源应为 model，实际 {wp.source}")
    check(len(wp.data["points"]) == 3, "航点数量不对")
    check(wp.data["distance"] > 15.0, "轨迹长度计算错误")

    # 引导线由 norm_line 换算而来，必须标成外推而不是实测
    lane = SceneBuilder.find(scene, "lane_line")
    check(lane is not None, "缺少引导线元素")
    check(lane.confidence == "medium",
          f"引导线是换算得来，置信度应为 medium，实际 {lane.confidence}")

    corridor = SceneBuilder.find(scene, "corridor")
    check(corridor is not None and corridor.confidence == "medium",
          "走廊应标记为外推")

    # 关键：周围车辆没有实测位置，只能给估算；不得把估算说成实测
    car = SceneBuilder.find(scene, "car")
    check(car is not None, "缺少车辆元素")
    check("points" not in car.data and "positions" not in car.data,
          "不得把周围车辆当作已知坐标直接给出（必须走 cars_est 估算通道）")
    check(car.data.get("count") == 2, "车辆计数应来自感知输出")
    check(car.data.get("estimated") is True,
          "有位置数据时必须标注为估算")

    # 有 cars_est 时必须转成可用元素，且保留估算标记
    payload_cars = dict(payload)
    payload_cars["cars_est"] = [
        {"lat": -1.5, "fwd": 20.0, "distance": 20.1, "width_m": 1.9,
         "conf": 0.8, "cls": "car", "closeness": 0.2},
        {"lat": 2.0, "fwd": 40.0, "distance": 40.1, "width_m": 2.1,
         "conf": 0.6, "cls": "truck", "closeness": 0.05},
    ]
    scene_cars = builder.build(payload_cars)
    car2 = SceneBuilder.find(scene_cars, "car")
    check(len(car2.data["items"]) == 2, "cars_est 未转成车辆元素")
    check(car2.confidence == "low", "估算位置置信度应为 low")
    check(car2.data["items"][0]["fwd"] == 20.0, "车辆纵向位置传递错误")

    # 缺字段时必须如实标记为不可用，而不是画假数据
    payload2 = dict(payload)
    payload2.pop("candidates", None)
    cand_none = SceneBuilder.find(builder.build(payload2), "candidate")
    check(cand_none is not None and cand_none.data.get("available") is False,
          "缺少候选轨迹时应标记为不可用，而不是画假数据")

    payload["candidates"] = [
        {"points": [[0, 5], [0, 12]], "conf": 0.7},
        {"points": [[1, 5], [2, 12]], "conf": 0.3},
    ]
    cand2 = SceneBuilder.find(builder.build(payload), "candidate")
    check(cand2.data["available"] is True, "有候选轨迹时应标记为可用")
    check(len(cand2.data["items"]) == 2, "候选轨迹条数不对")
    check(cand2.data["items"][0]["conf"] == 0.7, "候选置信度传递错误")

    return "来源标注正确；估算数据标注为估算，缺数据时如实报告"


def test_viewer3d_constructs(tmp_root: Path):
    """3D 界面能否构建并渲染一帧（无数据源时也不该崩）。"""
    try:
        import tkinter
    except Exception as exc:
        raise SkipTest(f"本机没有 tkinter: {exc}")
    try:
        probe = tkinter.Tk()
        probe.destroy()
    except Exception as exc:
        raise SkipTest(f"没有可用的图形显示环境: {exc}")

    from collector.viewer3d import Viewer3D

    def close_viewer(app):
        """按正式关闭路径收尾，并把 Tk 的待处理事件清干净。

        直接 destroy() 会留下已排队的 after 回调，之后被 Tcl 触发时窗口已经
        没了，控制台就会刷 `invalid command name ..._tick`。
        这里走 _on_close（内部 after_cancel），再把事件队列抽干一次。
        """
        try:
            app._on_close()
        except Exception:
            try:
                app.client.stop()
            except Exception:
                pass
            try:
                app.destroy()
            except Exception:
                pass
        # 抽干事件队列：让任何残留回调在窗口存在期间被处理掉
        try:
            probe = tkinter.Tk()
            for _ in range(3):
                probe.update()
            probe.destroy()
        except Exception:
            pass

    # 指向一个肯定没有服务的端口，验证"无数据"时也能正常渲染
    port = _free_tcp_port()
    app = Viewer3D(host="127.0.0.1", port=port, use_stream=False)
    try:
        app.withdraw()
        for _ in range(6):
            app.update_idletasks()
            app.update()
        check(app.canvas.winfo_exists(), "3D 画布不存在")
        # 手动跑一帧绘制，确认无数据路径不抛异常
        app._scene = app.builder.build({})
        app._draw()
        app.update_idletasks()
        items = app.canvas.find_all()
        check(len(items) > 0, "无数据时也该画出地面网格作为参照")
        # HUD 必须画在独立 tag 上：它是在 3D 场景 flush 之后叠加的屏幕层，
        # 不能参与深度排序（否则会被前景几何遮住）
        hud_items = app.canvas.find_withtag("hud")
        check(len(hud_items) > 0, "HUD 没有绘制")
        check(app._show_hud is True, "HUD 默认应开启")
        app._toggle_hud()
        app._draw()
        app.update_idletasks()
        check(len(app.canvas.find_withtag("hud")) == 0, "HUD 关闭后仍在绘制")
        app._toggle_hud()
        # 侧栏折叠：3D 视图要让出空间
        check(app._show_panel is True, "侧栏默认应展开")
        app._toggle_panel()
        app.update_idletasks()
        check(app._show_panel is False, "侧栏未折叠")
        # 窗口在测试里是 withdrawn 的，winfo_ismapped 恒为假，
        # 所以改用几何管理器判断按钮是否被 place 上去
        check(app.show_panel_btn.winfo_manager() == "place",
              "侧栏折叠后应出现悬浮展开按钮")
        app._toggle_panel()
        app.update_idletasks()
        check(app._show_panel is True, "侧栏未恢复")
        check(app.show_panel_btn.winfo_manager() == "",
              "侧栏展开后应移除悬浮按钮")
        # 关闭后必须停止自排回调，否则控制台会刷 invalid command name
        app._on_close()
        check(app._closed is True, "关闭后未置位 _closed")
        check(app._after_id is None, "关闭后刷新回调没有被取消")
    finally:
        close_viewer(app)

    # 有数据时应该能画出更多元素
    app2 = Viewer3D(host="127.0.0.1", port=_free_tcp_port(), use_stream=False)
    try:
        app2.withdraw()
        payload = {
            "speed": 25.0, "race_on": True, "wp_valid": True,
            "wp_lat": [0.0, 0.4, 0.8, 1.2], "wp_fwd": [6.0, 13.0, 21.0, 30.0],
            "wp_spd": [25.0, 24.0, 23.0, 22.0], "line_act": 0.1,
            "safety_level": "SAFE", "pipeline_ms": 6.0,
        }
        app2._scene = app2.builder.build(payload)
        app2._draw()
        app2.update_idletasks()
        with_data = len(app2.canvas.find_all())
        check(with_data > 0, "有数据时未画出任何元素")
    finally:
        close_viewer(app2)

    return f"无数据 {len(items)} 个图元、有数据 {with_data} 个图元，均正常渲染"


def test_gui_constructs(tmp_root: Path):
    """图形界面能否正常构建（不进入事件循环）。"""
    try:
        import tkinter
    except Exception as exc:
        raise SkipTest(f"本机没有 tkinter: {exc}")

    try:
        probe = tkinter.Tk()
        probe.destroy()
    except Exception as exc:
        raise SkipTest(f"没有可用的图形显示环境: {exc}")

    from collector.gui import CollectorApp

    cfg = {
        "output_dir": str(tmp_root / "ds_gui"),
        "telemetry_ip": "127.0.0.1",
        "telemetry_port": _free_udp_port(),
        "save_images": True,
        "target_fps": 60,
        "session_prefix": "manual_lap",
        "session_start_index": 1,
        "driver": "user",
    }
    app = CollectorApp(cfg)
    try:
        app.withdraw()
        for _ in range(5):
            app.update_idletasks()
            app.update()
        check(app.start_btn.winfo_exists(), "开始按钮不存在")
        check(app.stop_btn.winfo_exists(), "停止按钮不存在")
        check(app.window_box.winfo_exists(), "窗口下拉框不存在")
        check(app.web_btn.winfo_exists(), "远程查看按钮不存在")
        stats = app.service.stats()
        check(stats["state"] == "idle", f"初始状态异常: {stats['state']}")
        # 关闭时必须取消排队的刷新回调，否则窗口销毁后 Tcl 仍会触发它，
        # 打印 invalid command name ..._tick
        app._on_close()
        check(app._closed is True, "关闭后未置位 _closed")
        check(app._after_id is None, "关闭后刷新回调没有被取消")
    finally:
        try:
            if not app._closed:
                app._on_close()
        except Exception:
            pass
        try:
            app.destroy()
        except Exception:
            pass
        # 抽干事件队列，让任何残留回调在干净状态下被处理
        try:
            probe = tkinter.Tk()
            for _ in range(3):
                probe.update()
            probe.destroy()
        except Exception:
            pass
    return "界面可正常构建并渲染（含远程查看面板），关闭后无残留回调"


def test_dataset_summary(tmp_root: Path):
    """数据集概览统计。"""
    paths = DatasetPaths(tmp_root / "ds_summary")
    paths.create()
    with open(paths.index_csv, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["session", "frame_index",
                                                    "image_path"])
        writer.writeheader()
        for index in range(5):
            writer.writerow({"session": "a", "frame_index": index,
                             "image_path": f"a_{index}.jpg"})
        for index in range(3):
            writer.writerow({"session": "b", "frame_index": index,
                             "image_path": ""})
    summary = dataset_summary(paths)
    check(summary["index_rows"] == 8, f"总行数错误: {summary['index_rows']}")
    check(summary["sessions"]["a"]["frames"] == 5, "会话 a 统计错误")
    check(summary["sessions"]["b"]["missing_image"] == 3, "会话 b 缺图统计错误")
    return "按会话统计与缺图计数正确"


def test_frame_processing():
    """画面缩放管线：只读 BGRA -> 连续 BGR 320x180，且确实比老实现快。

    这一段是采集链路里最热、也最容易出错的代码。历史上出过
    "对只读 BGRA 帧直接 INTER_AREA，2K/4K 下单帧 25~40ms，捕获线程跟不上
    游戏帧率，记录 30 帧只存下 10 张图"。这里用真实形态的输入把它锁住：

      * 连续但只读的 4K BGRA —— windows-capture 最常见的形态
      * 非连续且只读的视图  —— 另一种形态，只验证正确性

    性能断言用「中位数」并且和同一次运行里的老实现对比，避免机器负载
    造成的绝对值抖动。
    """
    import time

    import cv2

    from collector.capture import process_frame

    rng = np.random.default_rng(0)

    # ---- 1) 正确性：连续只读 4K ----
    frame = rng.integers(0, 255, (2160, 3840, 4), dtype=np.uint8)
    frame.flags.writeable = False
    small = process_frame(frame, 320, 180)
    check(small.shape == (180, 320, 3), f"输出尺寸错误: {small.shape}")
    check(small.dtype == np.uint8, f"输出类型错误: {small.dtype}")
    check(small.flags["C_CONTIGUOUS"], "输出不是连续内存，cv2 编码会静默失败")
    check(small.flags["WRITEABLE"], "输出不可写")

    # ---- 2) 正确性：非连续只读视图 ----
    strided = process_frame(frame[::2, ::2], 320, 180)
    check(strided.shape == (180, 320, 3), "非连续输入输出尺寸错误")
    check(strided.flags["C_CONTIGUOUS"], "非连续输入下输出不是连续内存")

    # ---- 3) 性能：两段式 vs 直接 INTER_AREA（同一份输入，取中位数）----
    rounds = 15
    two_stage, direct = [], []
    for _ in range(rounds):
        start = time.perf_counter()
        process_frame(frame, 320, 180)
        two_stage.append((time.perf_counter() - start) * 1000)
        start = time.perf_counter()
        cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)
        direct.append((time.perf_counter() - start) * 1000)

    two_stage.sort()
    direct.sort()
    median_two = two_stage[len(two_stage) // 2]
    median_direct = direct[len(direct) // 2]

    check(median_two < 8.0,
          f"4K 单帧中位 {median_two:.2f}ms，明显超出预期（60fps 预算 16.7ms）")
    check(median_two * 2.5 < median_direct,
          f"两段式 {median_two:.2f}ms 未显著快于直接 AREA {median_direct:.2f}ms "
          "—— 两段式缩放可能被改回单段了（这正是历史上掉帧的原因）")

    return (f"4K 连续只读输入中位 {median_two:.2f}ms，"
            f"直接 AREA 为 {median_direct:.2f}ms（快 {median_direct / median_two:.1f}x）；"
            "非连续只读输入输出同样正确")


def test_vehicle_geometry():
    """单目测距几何：底边反投影到地面的不变量。

    这套换算错了会"距离看起来合理但系统性偏差"，靠肉眼看画面发现不了，
    所以用几何不变量锁住：
      * 地平线附近的框 -> 很远（而不是负距离或无穷）
      * 画面底部中央的框 -> 很近且横向为 0
      * 画面下方偏右的框 -> 更近且横向为正（右侧）
      * 越靠上的框 -> 越远（单调性）
    """
    import sys as _sys
    from pathlib import Path as _Path

    research = _Path(__file__).resolve().parent.parent / "forza-visionai-research"
    if not research.is_dir():
        # 打包版不带主项目目录，所以这条只能跳过 —— 说清楚原因，
        # 避免被误读成"这项检查通过了"。
        raise SkipTest(
            "未找到主项目目录 forza-visionai-research/（打包版不带它）；"
            "请在源码目录下用 `python main.py --self-test` 运行以包含本项检查")
    _sys.path.insert(0, str(research))
    try:
        from vehicle_geometry import (DEFAULT_CAM, GROUND_LINE_RATIO,
                                      box_to_ground, estimate_vehicles)
    except Exception as exc:
        raise SkipTest(f"无法导入 vehicle_geometry: {exc}")

    cam = dict(DEFAULT_CAM)
    W, H = 320, 180

    # 0) 先标定"哪些行能反投影到地面"。
    #    chase cam 俯角很小，画面大部分是地平线以上（射线朝上，无解）；
    #    靠近地平线的行即使朝下，距离也会暴涨到没有意义。
    #    这里先扫一遍，把测试限定在物理上有效的区间内，避免断言编造现实。
    valid_rows = []
    for y in range(H):
        got = box_to_ground(W / 2, y, cam, W, H)
        if got is not None and 0.5 < got[1] <= 60.0:
            valid_rows.append((y, got[1]))
    check(len(valid_rows) >= 5,
          f"相机参数下几乎没有可解的行，几何或参数有问题（{len(valid_rows)} 行）")
    # y 从小到大扫描：y 越小越靠画面顶部 -> 越远
    nearest_y, nearest_fwd = valid_rows[-1]

    # 1) 最靠画面下方（最近）的有效行应落在近处，且横向≈0
    lat, fwd = box_to_ground(W / 2, nearest_y, cam, W, H)
    check(abs(lat) < 0.6, f"底部中央横向应≈0，实际 {lat:.2f}m")
    check(fwd < 30.0, f"最靠下的有效行不该很远，实际 {fwd:.2f}m")

    # 2) 纵向单调性：越靠画面上方（y 越小）-> 越远
    mids = [f for _y, f in valid_rows[-12:]]
    check(len(mids) >= 2, "可用于单调性检查的采样点太少")
    for i in range(1, len(mids)):
        check(mids[i] < mids[i - 1],
              f"纵向单调性错误（y 越小应越远）：{mids[i-1]:.2f} -> {mids[i]:.2f}")

    # 3) 地平线以上（射线朝上）必须解不出来，而不是给出负距离
    check(box_to_ground(W / 2, 2, cam, W, H) is None,
          "地平线以上的点不应解出地面点")

    # 4) 横向符号：画面右侧 -> lat 为正（+x 是车辆右侧）
    right = box_to_ground(W * 0.75, nearest_y, cam, W, H)
    left = box_to_ground(W * 0.25, nearest_y, cam, W, H)
    check(right is not None and left is not None, "左右采样点应能解出")
    check(right[0] > 0 > left[0],
          f"横向符号错误：right={right[0]:.2f} left={left[0]:.2f}")

    # 5) 远处目标的距离必须比近处目标大。
    #    框的构造要符合物理：车越高（框越高）越近，接地线落在框底边。
    #    最靠画面底部的行解出的是 0.x 米（已贴到车头），会被 min_distance
    #    过滤掉，所以近处目标要往上挪到 ~5m 处。
    def _box_for_fwd(target_fwd: float, half_w_px: float = 50.0,
                     height_px: float = 40.0, conf: float = 0.9):
        """根据想要的纵向距离反推一个合理的检测框。"""
        best_y, best_err = None, 1e9
        for y in range(H):
            got = box_to_ground(W / 2, float(y), cam, W, H)
            if got is None:
                continue
            err = abs(got[1] - target_fwd)
            if err < best_err:
                best_err, best_y = err, y
        if best_y is None:
            raise AssertionError(f"无法为 {target_fwd}m 找到对应的图像行")
        ground_y = float(best_y)
        y1 = max(0.0, ground_y - height_px / GROUND_LINE_RATIO)
        return (W / 2 - half_w_px, y1, W / 2 + half_w_px, ground_y, conf, "car")

    near_box = _box_for_fwd(5.0, half_w_px=55.0, height_px=46.0, conf=0.92)
    far_box = _box_for_fwd(30.0, half_w_px=22.0, height_px=18.0, conf=0.71)
    vehicles = estimate_vehicles([far_box, near_box], cam, W, H)
    check(len(vehicles) == 2,
          f"应解出 2 辆车，实际 {len(vehicles)}（近 {near_box} 远 {far_box}）")
    check(vehicles[0].distance < vehicles[1].distance,
          "返回结果应按距离从近到远排序")
    check(vehicles[0].fwd < vehicles[1].fwd, "近处目标的纵向距离应更小")
    check(4.0 < vehicles[0].fwd < 6.5,
          f"近处目标应≈5m，实际 {vehicles[0].fwd:.2f}m")
    check(24.0 < vehicles[1].fwd < 36.0,
          f"远处目标应≈30m，实际 {vehicles[1].fwd:.2f}m")

    # 6) 地平线区的框必须被丢弃，而不是给出几百米的假距离
    sky = estimate_vehicles([(140.0, 20.0, 180.0, 40.0, 0.9, "car")],
                            cam, W, H)
    check(sky == [], f"地平线区的目标应被丢弃，实际解出 {len(sky)} 个")

    # 7) 非法/无解输入不能崩，也不能编造
    check(estimate_vehicles([], cam, W, H) == [], "空输入应返回空列表")
    for v in estimate_vehicles([(10, 90, 20, 95, 0.5, "car")], cam, W, H):
        check(v.distance > 0, "距离必须为正")

    return (f"可解区间 y∈[{valid_rows[0][0]},{nearest_y}]（"
            f"{valid_rows[0][1]:.0f}m~{nearest_fwd:.1f}m）、左右符号正确、"
            f"纵向单调、地平线区正确丢弃")


# ---------------------------------------------------------------- 入口

def run_all(cfg: dict | None = None, keep: bool = False, quick: bool = False) -> int:
    print("=" * 64)
    print(f"  {APP_NAME} v{VERSION} —— 内置功能测试")
    print(f"  by {PUBLISHER}")
    print("=" * 64)
    print(f"  工具目录: {tool_root()}"
          + ("（打包运行）" if is_frozen() else ""))

    # 临时目录放在工具目录下：源码运行和 exe 运行都能找到可写位置
    tmp_root = tool_root() / "_selftest"
    if tmp_root.exists():
        shutil.rmtree(tmp_root, ignore_errors=True)
    tmp_root.mkdir(parents=True, exist_ok=True)
    print(f"  临时目录: {tmp_root}")
    print("-" * 64)

    runner = Runner()
    runner.run("遥测包解析与归一化", test_telemetry_parse)
    runner.run("窗口标题识别", test_window_classify)
    runner.run("画面缩放管线", test_frame_processing)
    runner.run("会话名自动递增", test_session_naming, tmp_root)
    runner.run("中文路径图像读写", test_image_io_chinese_path, tmp_root)
    runner.run("index.csv 合并与缺图剔除", test_merge_and_missing_images, tmp_root)
    runner.run("数据集概览统计", test_dataset_summary, tmp_root)
    runner.run("3D 投影数学", test_render3d_math)
    runner.run("3D 场景来源标注", test_scene_builder)
    runner.run("单目测距几何（周围车辆）", test_vehicle_geometry)
    runner.run("图形界面构建", test_gui_constructs, tmp_root)
    runner.run("3D 环境可视化构建", test_viewer3d_constructs, tmp_root)
    runner.run("网页远程查看（含 HTTP 遥控采集）", test_web_dashboard, tmp_root)

    if quick:
        runner.skipped += 2
        print("  [跳过] 端到端采集（遥测） —— --quick 模式")
        print("  [跳过] 端到端采集（含图像） —— --quick 模式")
    else:
        runner.run("端到端采集（模拟遥测）", test_end_to_end_telemetry_only, tmp_root)
        runner.run("端到端采集（含图像）", test_end_to_end_with_images, tmp_root)

    print("-" * 64)
    print(f"  通过 {runner.passed} / 失败 {runner.failed} / 跳过 {runner.skipped}")
    if runner.failed:
        print("  失败的用例：")
        for name, _detail in runner.failures:
            print(f"    - {name}")
        print("  这些功能在换机后可能不可用，建议先解决再采集。")
    else:
        print("  全部通过：这份工具可以在这台电脑上使用。")
    print("=" * 64)

    if not keep and runner.failed == 0:
        shutil.rmtree(tmp_root, ignore_errors=True)
    elif keep:
        print(f"  临时文件已保留: {tmp_root}")

    return min(runner.failed, 255)


def _main() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    quick = "--quick" in sys.argv
    keep = "--keep" in sys.argv
    return run_all(quick=quick, keep=keep)


if __name__ == "__main__":
    sys.exit(_main())
