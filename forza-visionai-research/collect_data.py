# -*- coding: utf-8 -*-
"""Forza Horizon 4 数据采集脚本。

功能:
  1. 接收 FH4 UDP 遥测数据 (端口 5606)
  2. 按窗口标题捕获游戏画面 (320x180)
  3. 实时保存图像 + 遥测到 data/dataset/
  4. 生成 index.csv 供 train_v2.py 使用

用法:
  python collect_data.py --session-name my_session --driver user

  --driver user   : 你自己驾驶 (手柄/键盘)
  --driver anna   : 游戏内置 AI (安娜) 驾驶

前置条件:
  1. Forza Horizon 4 已启动并进入比赛
  2. 游戏内遥测设置: Data Out = ON, IP = 127.0.0.1, Port = 5606
  3. ViGEmBus 驱动已安装 (推理时需要, 采集时不需要)
"""

import argparse
import csv
import os
import struct
import sys
import time
import datetime
from collections import deque

import cv2
import numpy as np

# ============================================================
# 遥测数据包格式定义 (Forza Horizon 4 = Sled 232B + Horizon 12B + Dash 79B = 323B)
# FH4 可能发送 323 或 324 字节 (含尾部填充), 两种都接受
# ============================================================

TELEMETRY_FIELDS = [
    # ---- Sled 部分 (232 字节) ----
    ("IsRaceOn", "i"),
    ("TimestampMS", "I"),
    ("EngineMaxRpm", "f"),
    ("EngineIdleRpm", "f"),
    ("CurrentEngineRpm", "f"),
    ("AccelerationX", "f"),
    ("AccelerationY", "f"),
    ("AccelerationZ", "f"),
    ("VelocityX", "f"),
    ("VelocityY", "f"),
    ("VelocityZ", "f"),
    ("AngularVelocityX", "f"),
    ("AngularVelocityY", "f"),
    ("AngularVelocityZ", "f"),
    ("Yaw", "f"),
    ("Pitch", "f"),
    ("Roll", "f"),
    ("NormalizedSuspensionTravelFrontLeft", "f"),
    ("NormalizedSuspensionTravelFrontRight", "f"),
    ("NormalizedSuspensionTravelRearLeft", "f"),
    ("NormalizedSuspensionTravelRearRight", "f"),
    ("TireSlipRatioFrontLeft", "f"),
    ("TireSlipRatioFrontRight", "f"),
    ("TireSlipRatioRearLeft", "f"),
    ("TireSlipRatioRearRight", "f"),
    ("WheelRotationSpeedFrontLeft", "f"),
    ("WheelRotationSpeedFrontRight", "f"),
    ("WheelRotationSpeedRearLeft", "f"),
    ("WheelRotationSpeedRearRight", "f"),
    ("WheelOnRumbleStripFrontLeft", "i"),
    ("WheelOnRumbleStripFrontRight", "i"),
    ("WheelOnRumbleStripRearLeft", "i"),
    ("WheelOnRumbleStripRearRight", "i"),
    ("WheelInPuddleDepthFrontLeft", "f"),
    ("WheelInPuddleDepthFrontRight", "f"),
    ("WheelInPuddleDepthRearLeft", "f"),
    ("WheelInPuddleDepthRearRight", "f"),
    ("SurfaceRumbleFrontLeft", "f"),
    ("SurfaceRumbleFrontRight", "f"),
    ("SurfaceRumbleRearLeft", "f"),
    ("SurfaceRumbleRearRight", "f"),
    ("TireSlipAngleFrontLeft", "f"),
    ("TireSlipAngleFrontRight", "f"),
    ("TireSlipAngleRearLeft", "f"),
    ("TireSlipAngleRearRight", "f"),
    ("TireCombinedSlipFrontLeft", "f"),
    ("TireCombinedSlipFrontRight", "f"),
    ("TireCombinedSlipRearLeft", "f"),
    ("TireCombinedSlipRearRight", "f"),
    ("SuspensionTravelMetersFrontLeft", "f"),
    ("SuspensionTravelMetersFrontRight", "f"),
    ("SuspensionTravelMetersRearLeft", "f"),
    ("SuspensionTravelMetersRearRight", "f"),
    ("CarOrdinal", "i"),
    ("CarClass", "i"),
    ("CarPerformanceIndex", "i"),
    ("DrivetrainType", "i"),
    ("NumCylinders", "i"),
    # ---- Horizon 扩展 (12 字节) ----
    ("CarCategory", "I"),
    ("HorizonUnknown1", "f"),
    ("HorizonUnknown2", "f"),
    # ---- Dash 部分 (79 字节) ----
    ("PositionX", "f"),
    ("PositionY", "f"),
    ("PositionZ", "f"),
    ("Speed", "f"),
    ("Power", "f"),
    ("Torque", "f"),
    ("TireTempFrontLeft", "f"),
    ("TireTempFrontRight", "f"),
    ("TireTempRearLeft", "f"),
    ("TireTempRearRight", "f"),
    ("Boost", "f"),
    ("Fuel", "f"),
    ("DistanceTraveled", "f"),
    ("BestLap", "f"),
    ("LastLap", "f"),
    ("CurrentLap", "f"),
    ("CurrentRaceTime", "f"),
    ("LapNumber", "H"),
    ("RacePosition", "B"),
    ("Accel", "B"),
    ("Brake", "B"),
    ("Clutch", "B"),
    ("HandBrake", "B"),
    ("Gear", "B"),
    ("Steer", "b"),
    ("NormalizedDrivingLine", "b"),
    ("NormalizedAIBrakeDifference", "b"),
]

# 格式字符串: 小端序 + 所有字段 + 1字节尾部填充
TELEMETRY_FORMAT = "<" + "".join(fmt for _, fmt in TELEMETRY_FIELDS) + "x"
TELEMETRY_SIZE_324 = struct.calcsize(TELEMETRY_FORMAT)  # 324
TELEMETRY_SIZE_323 = TELEMETRY_SIZE_324 - 1  # 323 (无尾部填充)

# index.csv 需要的列名 (与 train_v2.py 对齐)
CSV_COLUMNS = [
    "session", "frame_index", "image_path",
    "steer", "accel", "brake", "speed",
    "norm_line",
    "pos_x", "pos_z", "yaw",
    "slip_fl", "slip_fr", "slip_rl", "slip_rr",
    "is_race_on", "timestamp_ms",
    "accel_x", "accel_y", "accel_z",
    "vel_x", "vel_y", "vel_z",
    "pitch", "roll",
    "engine_rpm", "gear", "hand_brake", "clutch",
    "lap", "race_position", "current_lap_time",
    "best_lap", "last_lap",
]

# 图像参数
IMG_WIDTH, IMG_HEIGHT = 320, 180
VIDEO_FPS = 60.0


def parse_telemetry(data: bytes) -> dict | None:
    """解析 Forza 遥测数据包, 支持 323/324 字节。"""
    size = len(data)
    if size == TELEMETRY_SIZE_323:
        # 补 1 字节尾部填充
        data = data + b"\x00"
    elif size != TELEMETRY_SIZE_324:
        return None

    try:
        values = struct.unpack(TELEMETRY_FORMAT, data)
    except struct.error:
        return None

    return dict(zip([name for name, _ in TELEMETRY_FIELDS], values))


def telemetry_to_csv_row(t: dict, session: str, frame_idx: int, img_name: str) -> dict:
    """将遥测数据转换为 index.csv 行 (字段名与 train_v2.py 对齐)。"""
    # 手柄输入归一化到 [0, 1] 或 [-1, 1]
    steer_raw = t["Steer"]  # s8: -128..127
    steer = steer_raw / 127.0  # 归一化到 [-1, 1]
    accel = t["Accel"] / 255.0  # u8: 0..255 -> [0, 1]
    brake = t["Brake"] / 255.0
    clutch = t["Clutch"] / 255.0

    # NormalizedDrivingLine: s8, -127..127, 0 = 赛车线中心
    norm_line = t["NormalizedDrivingLine"] / 127.0

    # 轮胎滑移率
    slip_fl = t["TireSlipRatioFrontLeft"]
    slip_fr = t["TireSlipRatioFrontRight"]
    slip_rl = t["TireSlipRatioRearLeft"]
    slip_rr = t["TireSlipRatioRearRight"]

    return {
        "session": session,
        "frame_index": frame_idx,
        "image_path": img_name,
        "steer": steer,
        "accel": accel,
        "brake": brake,
        "speed": t["Speed"],  # m/s
        "norm_line": norm_line,
        "pos_x": t["PositionX"],
        "pos_z": t["PositionZ"],
        "yaw": t["Yaw"],
        "slip_fl": slip_fl,
        "slip_fr": slip_fr,
        "slip_rl": slip_rl,
        "slip_rr": slip_rr,
        "is_race_on": t["IsRaceOn"],
        "timestamp_ms": t["TimestampMS"],
        "accel_x": t["AccelerationX"],
        "accel_y": t["AccelerationY"],
        "accel_z": t["AccelerationZ"],
        "vel_x": t["VelocityX"],
        "vel_y": t["VelocityY"],
        "vel_z": t["VelocityZ"],
        "pitch": t["Pitch"],
        "roll": t["Roll"],
        "engine_rpm": t["CurrentEngineRpm"],
        "gear": t["Gear"],
        "hand_brake": t["HandBrake"],
        "clutch": clutch,
        "lap": t["LapNumber"],
        "race_position": t["RacePosition"],
        "current_lap_time": t["CurrentLap"],
        "best_lap": t["BestLap"],
        "last_lap": t["LastLap"],
    }


class ScreenCaptureProcess:
    """独立进程窗口捕获 (2026-08-01 修复: 捕获不再抢占主进程 GIL)。

    问题: windows-capture 在游戏高帧率(120fps)比赛期间高频回调,
    回调中的 numpy/OpenCV 处理会长时间独占主进程 GIL, 使主循环
    无法及时读取 UDP 遥测, 采集帧率暴跌到 1-3fps。

    方案: 捕获+缩放放进子进程 (子进程拥有独立 GIL), 主进程只通过
    multiprocessing.Queue 取最新小帧, 遥测接收完全不受捕获影响。
    """

    def __init__(self, window_name="极限竞速：地平线 4"):
        import multiprocessing as mp
        self.window_name = window_name
        self._ctx = mp.get_context("spawn")
        self._queue = self._ctx.Queue(maxsize=32)
        self._stats = self._ctx.Array("q", [0, 0, 0])  # captured / queue_dropped / errors
        self._src = self._ctx.Array("i", [0, 0])       # source window (w, h)
        self._proc = None
        self._started = False

    def start(self):
        if self._started:
            return
        self._started = True
        self._proc = self._ctx.Process(
            target=_capture_worker,
            args=(self.window_name, self._queue, self._stats, self._src),
            daemon=True,
        )
        self._proc.start()
        time.sleep(1.0)  # 给子进程一点启动时间

    def get_frame(self):
        """获取最新一帧 (320x180 BGR); 无可用帧时返回 None。"""
        latest = None
        while True:
            try:
                latest = self._queue.get_nowait()
            except Exception:
                break
        return latest

    def get_stats(self):
        """返回 (已捕获, 队列丢弃, 错误, 源宽, 源高)。"""
        return (int(self._stats[0]), int(self._stats[1]), int(self._stats[2]),
                int(self._src[0]), int(self._src[1]))

    def stop(self):
        if self._proc is not None and self._proc.is_alive():
            self._proc.terminate()
            self._proc.join(timeout=2.0)
        self._started = False


def _capture_worker(window_name, out_queue, stats=None, src=None):
    """子进程入口: 运行 windows-capture, 快速缩放后放入队列 (只保留最新帧)。
    2026-08-03: 两段式缩放 (LINEAR->640x360, AREA->320x180)。
    原实现对只读 BGRA 视图直接 INTER_AREA, 2K/4K 下单帧 25-40ms,
    捕获线程跟不上游戏帧率 (20-30fps 游戏只投递约 10fps)。
    """
    import sys
    from windows_capture import InternalCaptureControl, WindowsCapture, Frame

    MID_W, MID_H = IMG_WIDTH * 2, IMG_HEIGHT * 2

    cap = WindowsCapture(
        cursor_capture=False,
        draw_border=False,
        window_name=window_name,
        minimum_update_interval=16,  # 最多 60fps 投递, 满足 60Hz 采集即可
    )

    @cap.event
    def on_frame_arrived(frame: Frame, capture_control: InternalCaptureControl):
        try:
            if src is not None and src[0] == 0:
                src[0], src[1] = int(frame.width), int(frame.height)
            mid = cv2.resize(frame.frame_buffer, (MID_W, MID_H),
                             interpolation=cv2.INTER_LINEAR)
            small = cv2.resize(mid, (IMG_WIDTH, IMG_HEIGHT),
                               interpolation=cv2.INTER_AREA)
            small = np.ascontiguousarray(small[:, :, :3])
            try:
                out_queue.put_nowait(small)
                if stats is not None:
                    stats[0] += 1
            except Exception:
                if stats is not None:
                    stats[1] += 1
        except Exception as e:
            if stats is not None:
                stats[2] += 1
                if stats[2] <= 3:
                    sys.stderr.write(f"[capture] 帧处理失败: {e}\n")

    @cap.event
    def on_closed():
        pass

    try:
        cap.start()
    except BaseException as e:
        msg = str(e)
        # Ctrl+C 退出时子进程与主进程同时收到中断, 属正常关闭, 静默退出
        if isinstance(e, KeyboardInterrupt) or "KeyboardInterrupt" in msg:
            return
        sys.stderr.write(f"[capture] 捕获启动失败: {msg}\n")


class ScreenCapture:
    """使用 windows-capture 按窗口标题捕获游戏画面 (后台线程)。"""

    def __init__(self, window_name="极限竞速：地平线 4"):
        from windows_capture import WindowsCapture, Frame, InternalCaptureControl
        import threading
        self.window_name = window_name
        self._latest_frame = None
        self._cap = None
        self._thread = None
        self._started = False

        try:
            self._cap = WindowsCapture(
                cursor_capture=False,
                draw_border=False,
                window_name=window_name,
            )
        except Exception as e:
            print(f"[警告] 无法初始化窗口捕获: {e}")
            print(f"       请确保 Forza Horizon 4 已启动")
            raise

        @self._cap.event
        def on_frame_arrived(frame: Frame, capture_control: InternalCaptureControl):
            # 取 BGR 通道, 缩放到 320x180
            # 注意: windows_capture 的 frame_buffer 可能是只读/非连续内存,
            # 必须用 np.ascontiguousarray 复制为可写连续数组, 否则
            # cv2.imwrite / cv2.resize 可能静默失败或产生空文件。
            try:
                mid = cv2.resize(frame.frame_buffer, (IMG_WIDTH * 2, IMG_HEIGHT * 2),
                                 interpolation=cv2.INTER_LINEAR)
                small = cv2.resize(mid, (IMG_WIDTH, IMG_HEIGHT),
                                   interpolation=cv2.INTER_AREA)
                self._latest_frame = np.ascontiguousarray(small[:, :, :3])
            except Exception:
                pass

        @self._cap.event
        def on_closed():
            print("[捕获] 窗口已关闭")
            self._latest_frame = None

    def get_frame(self):
        """获取最新一帧 (BGR, 320x180), 无可用帧时返回 None。"""
        return self._latest_frame

    def start(self):
        """在后台线程启动画面捕获 (非阻塞)。"""
        import threading
        if self._started:
            return
        self._started = True
        self._thread = threading.Thread(target=self._cap.start, daemon=True)
        self._thread.start()

    def stop(self):
        pass  # daemon 线程随主进程退出自动结束


def auto_increment_session(session_name, sessions_txt_path):
    """自动递增 session name 编号。

    如果 session_name 类似 'manual-lap-01' 或 'manual_lap_01' 且该名称已在
    sessions.txt 中存在, 则自动递增编号到 'manual-lap-02' 等, 直到找到
    未使用的名称。

    支持的编号格式: 前缀-数字 / 前缀_数字 / 前缀数字 (2-3 位)
    例如: manual-lap-01 → manual-lap-02, test_001 → test_002
    """
    import re

    # 匹配末尾的编号: -01, _01, 01 等 (1-4 位数字)
    m = re.match(r'^(.+?)[-_]?(\d{1,4})$', session_name)
    if not m:
        return session_name  # 不匹配编号格式, 原样返回

    prefix = m.group(1)
    sep = '-' if session_name[len(prefix)] == '-' else ('_' if session_name[len(prefix)] == '_' else '')
    num_str = m.group(2)
    num_width = len(num_str)  # 保持编号位数一致

    # 读取已存在的 session 列表
    existing = set()
    if os.path.isfile(sessions_txt_path):
        with open(sessions_txt_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split("\t")
                if parts:
                    existing.add(parts[0])

    # 也检查 train_v2.py 的 SESSIONS
    train_v2_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 "train_v2.py")
    if os.path.isfile(train_v2_path):
        with open(train_v2_path, "r", encoding="utf-8") as f:
            tv2_content = f.read()
        # 简单提取所有已注册的 session name
        for s in re.findall(r'"([^"]+)"\s*:\s*\(', tv2_content):
            existing.add(s)

    # 递增编号直到找到未使用的
    num = int(num_str)
    while True:
        candidate = f"{prefix}{sep}{num:0{num_width}d}"
        if candidate not in existing:
            if candidate != session_name:
                print(f"[会话] '{session_name}' 已存在, 自动递增为 '{candidate}'")
            return candidate
        num += 1


def register_session_to_train_v2(session_name, driver_type, wp_dirty=False):
    """将新会话自动注册到 train_v2.py 的 SESSIONS 字典。

    通过正则定位 SESSIONS = { ... } 块, 在闭合 } 前插入新条目。
    若会话已存在则跳过, 避免重复注册。
    """
    import re

    train_v2_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 "train_v2.py")
    if not os.path.isfile(train_v2_path):
        print(f"[注册] 未找到 train_v2.py: {train_v2_path}")
        return False

    with open(train_v2_path, "r", encoding="utf-8") as f:
        content = f.read()

    # 定位 SESSIONS 字典 (值中无嵌套大括号, 可安全用 [^}] 匹配)
    pattern = r'(SESSIONS\s*=\s*\{[^}]*?)(\n\s*\})'
    match = re.search(pattern, content)
    if not match:
        print("[注册] 无法在 train_v2.py 中定位 SESSIONS 字典")
        return False

    # 检查是否已注册
    sessions_block = match.group(0)
    if f'"{session_name}"' in sessions_block:
        print(f"[注册] 会话 '{session_name}' 已在 SESSIONS 中, 跳过")
        return True

    # 构造新条目并插入到闭合 } 之前
    # 注意: Python 布尔值为 False/True (首字母大写), 不能用 str().lower()
    driver_upper = driver_type.upper()
    wp_dirty_str = "False" if not wp_dirty else "True"
    new_entry_line = f'    "{session_name}": ({driver_upper}, {wp_dirty_str}),'
    new_content = (content[:match.end(1)]
                   + "\n" + new_entry_line
                   + content[match.start(2):])

    with open(train_v2_path, "w", encoding="utf-8") as f:
        f.write(new_content)

    print(f"[注册] 已将 '{session_name}' 添加到 train_v2.py 的 SESSIONS 字典")
    return True


def collect_data(args):
    """主采集循环。"""
    import socket

    # ---- 准备目录 ----
    project_root = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(project_root, "..", "data")
    dataset_dir = os.path.join(data_dir, "dataset")
    images_dir = os.path.join(dataset_dir, "images")
    os.makedirs(images_dir, exist_ok=True)

    # ---- 会话信息 ----
    session_name = args.session_name
    if not session_name:
        session_name = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    driver_type = args.driver  # "user" 或 "anna"

    # ---- 自动递增 session 编号 ----
    # 如果 manual-lap-01 已存在于 sessions.txt, 自动递增为 manual-lap-02 等
    sessions_txt_path = os.path.join(dataset_dir, "sessions.txt")
    session_name = auto_increment_session(session_name, sessions_txt_path)

    print("=" * 60)
    print("  Forza Horizon 4 数据采集工具")
    print("=" * 60)
    print(f"  会话名称: {session_name}")
    print(f"  驾驶员:   {driver_type}")
    print(f"  遥测端口: {args.telemetry_port}")
    print(f"  图像尺寸: {IMG_WIDTH}x{IMG_HEIGHT}")
    print(f"  保存路径: {images_dir}")
    print()
    print("  操作说明:")
    print("    - 在游戏中正常驾驶即可自动采集")
    print("    - 按 Ctrl+C 停止采集并保存")
    if driver_type == "anna":
        print("    - 安娜模式: 游戏内开启 Drivatar AI 自动驾驶")
    print("=" * 60)
    print()

    # ---- UDP 遥测接收 ----
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((args.telemetry_ip, args.telemetry_port))
    sock.settimeout(2.0)
    print(f"[遥测] 监听 {args.telemetry_ip}:{args.telemetry_port} ...")

    # ---- 屏幕捕获 ----
    capture = None
    if not args.no_capture:
        try:
            capture = ScreenCaptureProcess(args.window_name)
            capture.start()
            print(f"[捕获] 子进程窗口捕获: '{args.window_name}'")
        except Exception as e:
            print(f"[捕获] 初始化失败: {e}")
            print("[捕获] 将仅采集遥测数据 (无图像)")
            capture = None

    # ---- 后台图像保存线程 ----
    # cv2.imwrite 是阻塞 IO, 直接在主循环中调用会延迟 UDP 包接收,
    # 导致丢包和采集帧率下降。用队列 + 后台线程异步保存。
    import queue
    import threading

    img_save_queue = queue.Queue(maxsize=64)
    img_saved_count = [0]
    img_fail_count = [0]

    def _img_saver_worker(q, saved_ctr, fail_ctr):
        while True:
            item = q.get()
            if item is None:
                break
            img_data, img_path = item
            try:
                # 确保数据是连续可写的 uint8 BGR 数组
                if not img_data.flags['C_CONTIGUOUS']:
                    img_data = np.ascontiguousarray(img_data)
                if img_data.dtype != np.uint8:
                    img_data = img_data.astype(np.uint8)

                # OpenCV 5.x 在 Windows 上 cv2.imwrite 不支持路径含中文等非 ASCII 字符,
                # 会静默返回 False。改用 cv2.imencode 编码到内存缓冲区,
                # 再用 Python open() 写文件, 绕过该 Bug。
                ok, buf = cv2.imencode('.jpg', img_data,
                                        [cv2.IMWRITE_JPEG_QUALITY, 90])
                if ok:
                    with open(img_path, 'wb') as f:
                        f.write(buf.tobytes())
                    saved_ctr[0] += 1
                else:
                    fail_ctr[0] += 1
                    if fail_ctr[0] <= 5:
                        print(f"[图片错误] cv2.imencode 返回 False: {img_path} "
                              f"shape={img_data.shape} dtype={img_data.dtype}")
            except Exception as e:
                fail_ctr[0] += 1
                if fail_ctr[0] <= 5:
                    print(f"[图片异常] {img_path}: {e}")
            q.task_done()

    img_saver_thread = threading.Thread(
        target=_img_saver_worker, args=(img_save_queue, img_saved_count, img_fail_count),
        daemon=True)
    img_saver_thread.start()

    # ---- 启动诊断: 测试图片保存是否正常 ----
    # 使用 imencode + Python 写文件 (绕过 OpenCV 中文路径 Bug)
    test_img = np.zeros((IMG_HEIGHT, IMG_WIDTH, 3), dtype=np.uint8)
    cv2.putText(test_img, "DIAG TEST", (60, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
    test_path = os.path.join(images_dir, "_diag_test.jpg")
    _ok, _buf = cv2.imencode('.jpg', test_img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if _ok:
        with open(test_path, 'wb') as f:
            f.write(_buf.tobytes())
    test_ok = _ok and os.path.isfile(test_path) and os.path.getsize(test_path) > 0
    if test_ok:
        print(f"[诊断] 图片保存测试通过: {test_path} ({os.path.getsize(test_path)} bytes)")
        os.remove(test_path)  # 清理测试文件
    else:
        print(f"[诊断错误] 图片保存测试失败!")
        print(f"          路径: {test_path}")
        print(f"          请检查: 磁盘空间 / 路径权限 / OpenCV 编码器")
        print(f"          后续采集的图片可能无法保存!")

    # ---- 采集循环 ----
    csv_rows = []
    frame_idx = 0
    img_count = 0
    last_telemetry = None
    last_frame_time = 0.0  # perf_counter 基准
    min_frame_interval = 1.0 / args.max_fps if args.max_fps > 0 else 0

    # 统计: 转向/油门/刹车非零计数 (用于结束时摘要)
    steer_nz = 0
    accel_nz = 0
    brake_nz = 0
    steer_max = 0.0
    steer_min = 0.0

    # 进度输出间隔 (帧数, 按实际帧率自动调整)
    print_interval = args.print_every  # 默认每 60 帧打印一次 (≈1s @60FPS)

    # 真实墙钟起始时间 (用于准确计算 elapsed)
    wall_start = None

    # 初始化统计变量 (确保 except/finally 中可访问)
    img_failed = 0

    print()
    print("[就绪] 等待遥测数据 ... (在游戏中开始驾驶)")
    print()

    try:
        while True:
            # ---- 接收遥测 ----
            try:
                data, addr = sock.recvfrom(1024)
            except socket.timeout:
                if frame_idx > 0:
                    print("[提示] 遥测超时, 确认游戏正在运行 ...")
                continue

            t = parse_telemetry(data)
            if t is None:
                continue

            # 只在比赛中采集
            if t["IsRaceOn"] != 1:
                continue

            last_telemetry = t

            # ---- 控制采集帧率 ----
            # 用 perf_counter (高精度单调钟) 而非 time.time():
            # Windows 默认系统时钟节拍约 15.6ms, 与 16.7ms 的采集间隔互相
            # 干扰会导致限速逻辑误跳大量包 (采集率从 60fps 掉到 ~40fps)。
            now = time.time()
            if wall_start is None:
                wall_start = now
            now_pc = time.perf_counter()
            if now_pc - last_frame_time < min_frame_interval:
                continue
            last_frame_time = now_pc

            # ---- 捕获画面 ----
            img = None
            if capture is not None:
                img = capture.get_frame()

            img_name = ""
            if img is not None:
                img_name = f"{session_name}_{frame_idx:08d}.jpg"
                img_path = os.path.join(images_dir, img_name)
                # 非阻塞: 放入队列让后台线程保存
                try:
                    img_save_queue.put_nowait((img, img_path))
                    img_count += 1
                except queue.Full:
                    # 队列满则跳过本帧图像, 不阻塞遥测接收;
                    # 必须清空 img_name, 否则 CSV 会写入一个不存在的图片引用,
                    # 导致后续训练打包图像库时 FileNotFoundError
                    img_name = ""

            # ---- 构建 CSV 行 ----
            row = telemetry_to_csv_row(t, session_name, frame_idx, img_name)
            csv_rows.append(row)

            # 统计: 更新转向/油门/刹车非零计数
            sv = row["steer"]
            av = row["accel"]
            bv = row["brake"]
            if sv != 0.0:
                steer_nz += 1
                if sv > steer_max:
                    steer_max = sv
                if sv < steer_min:
                    steer_min = sv
            if av != 0.0:
                accel_nz += 1
            if bv != 0.0:
                brake_nz += 1

            frame_idx += 1

            # ---- 进度输出 (用真实墙钟时间, 不用 frame_idx / VIDEO_FPS) ----
            if frame_idx % print_interval == 0:
                elapsed = now - wall_start
                actual_fps = frame_idx / elapsed if elapsed > 0 else 0
                speed = t["Speed"]
                steer = row["steer"]
                cap_note = ""
                if capture is not None:
                    cap_stats = capture.get_stats()
                    cap_fps = cap_stats[0] / elapsed if elapsed > 0 else 0.0
                    cap_note = f" | 捕获 {cap_fps:4.1f}fps"
                    if cap_stats[1] or cap_stats[2]:
                        cap_note += f" | 队列丢 {cap_stats[1]} 错 {cap_stats[2]}"
                print(f"  [{frame_idx:6d} 帧] {elapsed:6.1f}s | "
                      f"FPS {actual_fps:4.1f} | "
                      f"速度 {speed:5.1f} m/s | 转向 {steer:+.2f} | "
                      f"油门 {row['accel']:.2f} 刹车 {row['brake']:.2f} | "
                      f"图片 {img_count}{cap_note}")

    except KeyboardInterrupt:
        print()
        print("=" * 60)
        print(f"  采集结束!")
        print(f"  总帧数:   {frame_idx}")
        print(f"  图片数:   {img_count}")
        print(f"  会话名:   {session_name}")
        print(f"  驾驶员:   {driver_type}")
        if wall_start is not None:
            elapsed_total = time.time() - wall_start
            avg_fps = frame_idx / elapsed_total if elapsed_total > 0 else 0
            print(f"  实际耗时: {elapsed_total:.1f}s")
            print(f"  平均帧率: {avg_fps:.1f} FPS")
        print("=" * 60)

    finally:
        sock.close()
        if capture is not None:
            try:
                capture.stop()
            except Exception:
                pass
        # 等待后台图像保存线程完成
        img_save_queue.put(None)
        img_saver_thread.join(timeout=5.0)
        img_count = img_saved_count[0]
        img_failed = img_fail_count[0]
        if img_failed > 0:
            print(f"[警告] 图片保存失败 {img_failed} 张 (请检查磁盘空间/路径权限)")

    if not csv_rows:
        print("[错误] 未采集到任何数据!")
        print("       请检查:")
        print("       1. Forza Horizon 4 是否正在运行")
        print("       2. 游戏内遥测设置是否正确 (Data Out = ON, Port = 5606)")
        print("       3. 是否已进入比赛 (IsRaceOn = 1)")
        return

    # ---- 数据质量摘要 ----
    print()
    print("-" * 60)
    print("  数据质量摘要:")
    print(f"    转向非零: {steer_nz:6d} / {frame_idx} ({100*steer_nz/frame_idx:.1f}%)"
          f"  范围 [{steer_min:.2f}, {steer_max:.2f}]")
    print(f"    油门非零: {accel_nz:6d} / {frame_idx} ({100*accel_nz/frame_idx:.1f}%)")
    print(f"    刹车非零: {brake_nz:6d} / {frame_idx} ({100*brake_nz/frame_idx:.1f}%)")
    print("-" * 60)
    print()

    # ---- 保存 index.csv ----
    csv_path = os.path.join(dataset_dir, "index.csv")
    write_header = not os.path.exists(csv_path)

    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        if write_header:
            writer.writeheader()
        for row in csv_rows:
            writer.writerow(row)

    print(f"[保存] index.csv: {csv_path} (追加 {len(csv_rows)} 行)")

    # ---- 保存 session 元信息 ----
    meta_path = os.path.join(dataset_dir, "sessions.txt")
    with open(meta_path, "a", encoding="utf-8") as f:
        f.write(f"{session_name}\t{driver_type}\t{frame_idx}\t{img_count}\t"
                f"{datetime.datetime.now().isoformat()}\n")

    print(f"[保存] sessions.txt: {meta_path}")
    print()
    print("采集完成! 后续步骤:")
    print(f"  1. 多次采集不同赛道/车辆以增加数据多样性")
    print(f"  2. 采集完成后运行 train_v2.py 训练模型")
    print(f"  3. 如使用安娜 AI 采集, 需创建 steer_map.json")
    print()

    # ---- 交互式注册 session ----
    print()
    try:
        ans = input("是否自动注册此会话到 train_v2.py? (y/n): ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        ans = "n"

    if ans == "y":
        register_session_to_train_v2(session_name, driver_type, wp_dirty=False)
    else:
        print("[跳过] 未注册。如需手动注册, 请在 train_v2.py 的 SESSIONS 中添加:")
        print(f'    "{session_name}": ({driver_type.upper()}, False),')
    print()


def main():
    p = argparse.ArgumentParser(description="Forza Horizon 4 数据采集工具")
    p.add_argument("--session-name", default="",
                   help="会话名称 (默认: 时间戳 YYYYMMDD_HHMMSS)")
    p.add_argument("--driver", default="user", choices=["user", "anna"],
                   help="驾驶员类型: user=手动驾驶, anna=游戏AI驾驶")
    p.add_argument("--telemetry-ip", default="0.0.0.0",
                   help="遥测监听 IP (默认 0.0.0.0)")
    p.add_argument("--telemetry-port", type=int, default=5606,
                   help="遥测监听端口 (默认 5606)")
    p.add_argument("--window-name", default="极限竞速：地平线 4",
                   help="游戏窗口标题 (FH4 中文版默认)")
    p.add_argument("--max-fps", type=int, default=60,
                   help="最大采集帧率 (0=不限, 默认 60)")
    p.add_argument("--print-every", type=int, default=60,
                   help="进度打印间隔帧数 (默认 60, 即约 1 秒一次)")
    p.add_argument("--no-capture", action="store_true",
                   help="不捕获画面, 仅采集遥测数据")
    args = p.parse_args()

    collect_data(args)


if __name__ == "__main__":
    main()
