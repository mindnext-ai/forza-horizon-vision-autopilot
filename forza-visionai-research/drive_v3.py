# -*- coding: utf-8 -*-
"""V3 实时驾驶: 画面 + 遥测 -> DrivingNetV3(CBAM+VLA) -> 安全管道 -> 虚拟 Xbox 手柄。

以原版 drive.py 为骨架（原版功能全部保留），新增：
  - DrivingNetV3：CBAM 注意力 + FiLM VLA（8 条语言指令，F10/F11 切换）
  - 安全管道：速度自适应增益 + 蓝色引导线修正 + 7 项安全检查 + 输出平滑
    （pipeline_v3.py，逻辑借鉴 V2 双系统方案，全新实现）
  - F12 切换蓝色引导线规则

依赖: ViGEmBus、Data Out 遥测、转向标定(可选)。

快捷键: F9 切换 AI 接管; F2~F8 overlay 相机(需 --overlay); Ctrl+C 退出。
V3 新增: F10/F11 切换语言指令; F12 切换蓝色引导线规则。

用法:
    python drive_v3.py --model-dir ../data/models/run --broadcast --overlay
    浏览器打开 http://127.0.0.1:8777/ 查看仪表盘。
"""

import argparse
import ctypes
import json
import math
import os
import socket
import struct
import sys
import threading
import time
from collections import deque
try:
    from ctypes import wintypes
except (ImportError, ValueError):
    wintypes = None
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
try:
    import keyboard
except ImportError:
    keyboard = None
import numpy as np
import torch

try:
    from windows_capture import Frame, InternalCaptureControl, WindowsCapture
except ImportError:
    Frame = None
    InternalCaptureControl = None
    WindowsCapture = None

from model_v3 import DrivingNetV3
from pipeline_v3 import DrivingPipelineV3, PipelineConfig
from safety_v3 import BlueLineConfig
from vla_v3 import DRIVING_COMMANDS, N_DEFAULT_COMMANDS, command_index
from attention_viz import (
    GradCAM, colorize_heatmap, detect_blue_line, lane_corridor, risk_color,
)
from detector_v3 import (
    CarDetector, box_color, danger_color, danger_heatmap, danger_score,
)

# ---- 遥测包格式 ----
TELEMETRY_FIELDS = [
    ("IsRaceOn", "i"), ("TimestampMS", "I"), ("EngineMaxRpm", "f"), ("EngineIdleRpm", "f"),
    ("CurrentEngineRpm", "f"), ("AccelerationX", "f"), ("AccelerationY", "f"), ("AccelerationZ", "f"),
    ("VelocityX", "f"), ("VelocityY", "f"), ("VelocityZ", "f"), ("AngularVelocityX", "f"),
    ("AngularVelocityY", "f"), ("AngularVelocityZ", "f"), ("Yaw", "f"), ("Pitch", "f"), ("Roll", "f"),
    ("NormalizedSuspensionTravelFrontLeft", "f"), ("NormalizedSuspensionTravelFrontRight", "f"),
    ("NormalizedSuspensionTravelRearLeft", "f"), ("NormalizedSuspensionTravelRearRight", "f"),
    ("TireSlipRatioFrontLeft", "f"), ("TireSlipRatioFrontRight", "f"), ("TireSlipRatioRearLeft", "f"),
    ("TireSlipRatioRearRight", "f"), ("WheelRotationSpeedFrontLeft", "f"),
    ("WheelRotationSpeedFrontRight", "f"), ("WheelRotationSpeedRearLeft", "f"),
    ("WheelRotationSpeedRearRight", "f"),
    ("WheelOnRumbleStripFrontLeft", "i"), ("WheelOnRumbleStripFrontRight", "i"),
    ("WheelOnRumbleStripRearLeft", "i"), ("WheelOnRumbleStripRearRight", "i"),
    ("WheelInPuddleFrontLeft", "i"), ("WheelInPuddleFrontRight", "i"),
    ("WheelInPuddleRearLeft", "i"), ("WheelInPuddleRearRight", "i"),
    ("SurfaceRumbleFrontLeft", "f"), ("SurfaceRumbleFrontRight", "f"),
    ("SurfaceRumbleRearLeft", "f"), ("SurfaceRumbleRearRight", "f"),
    ("TireSlipAngleFrontLeft", "f"), ("TireSlipAngleFrontRight", "f"),
    ("TireSlipAngleRearLeft", "f"), ("TireSlipAngleRearRight", "f"),
    ("TireCombinedSlipFrontLeft", "f"), ("TireCombinedSlipFrontRight", "f"),
    ("TireCombinedSlipRearLeft", "f"), ("TireCombinedSlipRearRight", "f"),
    ("SuspensionTravelMetersFrontLeft", "f"), ("SuspensionTravelMetersFrontRight", "f"),
    ("SuspensionTravelMetersRearLeft", "f"), ("SuspensionTravelMetersRearRight", "f"),
    ("CarOrdinal", "i"), ("CarClass", "i"), ("CarPerformanceIndex", "i"),
    ("DrivetrainType", "i"), ("NumCylinders", "i"), ("CarGroup", "I"),
    ("SmashableVelDiff", "f"), ("SmashableMass", "f"),
    ("PositionX", "f"), ("PositionY", "f"), ("PositionZ", "f"),
    ("Speed", "f"), ("Power", "f"), ("Torque", "f"),
    ("TireTempFrontLeft", "f"), ("TireTempFrontRight", "f"),
    ("TireTempRearLeft", "f"), ("TireTempRearRight", "f"),
    ("Boost", "f"), ("Fuel", "f"), ("DistanceTraveled", "f"),
    ("BestLap", "f"), ("LastLap", "f"), ("CurrentLap", "f"), ("CurrentRaceTime", "f"),
    ("LapNumber", "H"), ("RacePosition", "B"), ("Accel", "B"), ("Brake", "B"),
    ("Clutch", "B"), ("HandBrake", "B"), ("Gear", "B"), ("Steer", "b"),
    ("NormalizedDrivingLine", "b"), ("NormalizedAIBrakeDifference", "b"),
]
TELEMETRY_FIELD_NAMES = [name for name, _ in TELEMETRY_FIELDS]
TELEMETRY_FORMAT = "<" + "".join(fmt for _, fmt in TELEMETRY_FIELDS) + "x"
TELEMETRY_PACKET_SIZE = struct.calcsize(TELEMETRY_FORMAT)
_IDX = TELEMETRY_FIELD_NAMES.index
NORM_LINE_NORM_DIVISOR = 127.0
WHEELS = ("FrontLeft", "FrontRight", "RearLeft", "RearRight")
SLIP_INDICES = [_IDX(f"TireCombinedSlip{w}") for w in WHEELS]
WHEEL_SPEED_INDICES = [_IDX(f"WheelRotationSpeed{w}") for w in WHEELS]

UI_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ui", "dashboard.html")


def parse_args():
    p = argparse.ArgumentParser(description="V3 模型实时驾驶 (CBAM + VLA + 安全管道)")
    p.add_argument("--window-name", default="极限竞速：地平线 4")
    p.add_argument("--model-dir", default="../data/models")
    p.add_argument("--model-file", default=None, help="缺省取编号最大的 model_N.pt")
    p.add_argument("--telemetry-ip", default="0.0.0.0")
    p.add_argument("--telemetry-port", type=int, default=5606)
    p.add_argument("--control-hz", type=float, default=30.0)
    p.add_argument("--toggle-key", default="f9")
    p.add_argument("--print-every", type=int, default=10)
    p.add_argument("--min-brake-speed", type=float, default=3.0)
    p.add_argument("--slow-brake-speed", type=float, default=25.0)
    p.add_argument("--slow-brake-throttle", type=float, default=0.25)
    p.add_argument("--slow-accel-scale", type=float, default=0.9)
    p.add_argument("--slow-brake-gain", type=float, default=1.1)
    p.add_argument("--steer-calib", default="../data/steer_calibration.json")
    p.add_argument("--overlay", action="store_true")
    p.add_argument("--cam-height", type=float, default=2.8)
    p.add_argument("--cam-back", type=float, default=6.5)
    p.add_argument("--cam-pitch-deg", type=float, default=8.0)
    p.add_argument("--cam-fov-deg", type=float, default=75.0)
    p.add_argument("--cam-save", default="../data/overlay_cam.json")
    p.add_argument("--broadcast", action="store_true")
    p.add_argument("--broadcast-port", type=int, default=8777)
    p.add_argument("--broadcast-host", default="127.0.0.1")
    # ---- V3: VLA 语言指令 ----
    p.add_argument("--command", default=DRIVING_COMMANDS[0],
                   help="VLA 语言指令（名称或编号）")
    p.add_argument("--no-vla", action="store_true",
                   help="关闭 VLA 调制（模型行为等同原版）")
    # ---- V3: 安全管道 ----
    p.add_argument("--no-safety", action="store_true", help="关闭安全管道")
    p.add_argument("--blue-line", action="store_true",
                   help="启用蓝色引导线修正（默认关闭；FH4 norm_line 符号一致性低，易把车推偏）")
    p.add_argument("--no-blue-line", action="store_true",
                   help="强制关闭蓝色引导线修正")
    p.add_argument("--blue-line-gain", type=float, default=0.25)
    p.add_argument("--blue-line-ema", type=float, default=0.5)
    p.add_argument("--output-smooth", type=float, default=0.6,
                   help="最终输出一阶低通系数 (0=关闭)")
    # ---- V3: 安全层响应参数（调响应速度用）----
    p.add_argument("--max-steer-rate", type=float, default=3.0,
                   help="安全层转向变化率上限 (1/s)，越大转向越跟手")
    p.add_argument("--max-steer-delta", type=float, default=0.20,
                   help="安全层单帧最大转向变化")
    p.add_argument("--max-lat-accel", type=float, default=12.0,
                   help="曲率限幅最大横向加速度 (m/s^2)，FH4 运动车可到 12~15")
    p.add_argument("--max-curvature-rate", type=float, default=0.10,
                   help="曲率变化率系数 (1/(m*s))，越大转向建立越快")
    # ---- V3: 注意力/车道线可视化 ----
    p.add_argument("--no-heatmap", action="store_true",
                   help="关闭注意力热度图叠加（需 --overlay）")
    p.add_argument("--heatmap-hz", type=float, default=5.0,
                   help="注意力热度图刷新频率（默认 5Hz）")
    p.add_argument("--heatmap-thresh", type=float, default=0.30,
                   help="热度图显示阈值：低于该值完全透明（0~1）")
    p.add_argument("--lane-half-width", type=float, default=2.0,
                   help="车道走廊半宽 (m)，提示车辆保持在引导线两侧中间")
    # ---- V3: 车辆检测与危险度蒙版 ----
    p.add_argument("--no-car-detect", action="store_true",
                   help="关闭 YOLO 车辆检测（需 ultralytics + yolov8n.pt）")
    p.add_argument("--detect-hz", type=float, default=10.0,
                   help="车辆检测频率（默认 10Hz，GPU 约 20ms/帧）")
    p.add_argument("--no-car-brake", action="store_true",
                   help="前方有车时不自动减速（默认开启自动减速）")
    p.add_argument("--danger-blur", type=float, default=35.0,
                   help="危险光晕高斯模糊半径（越大越柔和）")
    p.add_argument("--danger-conf", type=float, default=0.35,
                   help="车辆检测置信度阈值")
    return p.parse_args()


def filter_wpspeed_profile(pred, wpspd_base, n_wp, speed_mps, arcs,
                           speed_norm=100.0, accel_max=3.0,
                           decel_max=10.0, max_speed=65.0):
    """把模型预测的航点速度修正为物理一致的速度剖面。

    约束（自当前车速向外逐点）：
      - 每个航点速度不低于"按最大减速度可达的下限"（近处不能突变到很慢）；
      - 不高于"按最大加速度可达的上限"（不能瞬间提速）。
    显示（仪表盘）与安全层使用同一份修正后的剖面，保证一致性。
    原地修改 pred 对应段（归一化单位），返回修正后的 m/s 数组。
    """
    v = np.clip(pred[wpspd_base:wpspd_base + n_wp] * speed_norm,
                0.0, max_speed)
    out = np.empty_like(v)
    prev = float(speed_mps)
    for i, ds in enumerate(arcs[:n_wp]):
        v_brake_min = max(0.0, math.sqrt(
            max(prev * prev - 2.0 * decel_max * ds, 0.0)))
        v_accel_max = math.sqrt(prev * prev + 2.0 * accel_max * ds)
        out[i] = float(np.clip(v[i], v_brake_min,
                               min(v_accel_max, max_speed)))
        prev = out[i]
    pred[wpspd_base:wpspd_base + n_wp] = out / speed_norm
    return out


# ---- 仪表盘 HTTP+SSE ----
def _json_default(o):
    if hasattr(o, "tolist"):
        return o.tolist()
    if hasattr(o, "item"):
        return o.item()
    raise TypeError(type(o))


class _BcastHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_args):
        pass

    def _send(self, body, ctype, status=200):
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        b = self.server.broadcaster
        if path in ("/", "/index.html", "/dashboard.html"):
            try:
                with open(UI_PATH, "rb") as f:
                    self._send(f.read(), "text/html; charset=utf-8")
            except OSError:
                self._send(b"UI missing", "text/plain", status=404)
        elif path == "/meta":
            self._send(json.dumps(b.meta, default=_json_default).encode("utf-8"),
                       "application/json")
        elif path == "/state":
            self._send(b.snapshot(), "application/json")
        elif path == "/stream":
            self._stream(b)
        else:
            self._send(b"not found", "text/plain", status=404)

    def _stream(self, b):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "keep-alive")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        version = -1
        try:
            while True:
                payload, version = b.wait(version, timeout=5.0)
                chunk = b": ping\n\n" if payload is None else b"data: " + payload + b"\n\n"
                self.wfile.write(chunk)
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass


class _BcastServer(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, _request, _client_address):
        pass


class StateBroadcaster:
    def __init__(self, port, host="127.0.0.1", meta=None):
        self.port, self.host = port, host
        self.meta = meta or {}
        self.cond = threading.Condition()
        self.payload = b"{}"
        self.version = 0
        self.server = None

    def start(self):
        try:
            self.server = _BcastServer((self.host, self.port), _BcastHandler)
        except OSError as e:
            print(f"广播端口绑定失败: {e}")
            return False
        self.server.broadcaster = self
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        host_show = "localhost" if self.host in ("127.0.0.1", "0.0.0.0") else self.host
        print(f"仪表盘: http://{host_show}:{self.port}/")
        return True

    def publish(self, state):
        payload = json.dumps(state, separators=(",", ":"), default=_json_default).encode("utf-8")
        with self.cond:
            self.payload = payload
            self.version += 1
            self.cond.notify_all()

    def snapshot(self):
        with self.cond:
            return self.payload

    def wait(self, last_version, timeout):
        with self.cond:
            if self.version == last_version:
                self.cond.wait(timeout)
            if self.version == last_version:
                return None, last_version
            return self.payload, self.version

    def close(self):
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()


class SteerCalibration:
    def __init__(self, calib):
        self.pos = self._build(calib["points_pos"])
        self.neg = self._build([[-c, -s] for c, s in calib["points_neg"]])

    @staticmethod
    def _build(points):
        pts = sorted((max(0.0, s), c) for c, s in points)
        steer_arr, cmd_arr = [], []
        for s, c in pts:
            if steer_arr and s <= steer_arr[-1] + 1e-6:
                cmd_arr[-1] = max(cmd_arr[-1], c) if s < 1e-6 else min(cmd_arr[-1], c)
                continue
            steer_arr.append(s)
            cmd_arr.append(c)
        return np.array(steer_arr), np.array(cmd_arr)

    def apply(self, steer):
        if abs(steer) < 1e-3:
            return 0.0
        steer_arr, cmd_arr = self.pos if steer > 0 else self.neg
        cmd = float(np.interp(abs(steer), steer_arr, cmd_arr))
        return cmd if steer > 0 else -cmd


class SharedState:
    def __init__(self):
        self.lock = threading.Lock()
        self.frames = deque(maxlen=240)
        self.enabled = False
        self.overlay_wps = None
        self.telemetry = {}
        self.last_telemetry = 0.0
        self.heatmap_rgb = None
        self.heatmap_alpha = None
        self.blue_line = None
        self.risk_color = (0, 255, 0)
        self.heatmap_on = True
        self.danger_map = None
        self.danger_boxes = []
        self.danger_score = 0.0
        self.car_detect_on = True


def telemetry_loop(ip, port, state: SharedState):
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((ip, port))
    print(f"遥测: UDP {ip}:{port}")
    while True:
        data, _ = sock.recvfrom(2048)
        # FH4 兼容: 接受 324 (带尾部填充) 与 323 (无填充) 两种包
        if len(data) not in (TELEMETRY_PACKET_SIZE, TELEMETRY_PACKET_SIZE - 1):
            continue
        fmt = TELEMETRY_FORMAT if len(data) == TELEMETRY_PACKET_SIZE else TELEMETRY_FORMAT[:-1]
        v = struct.unpack(fmt, data)
        t = {
            "is_race_on": v[_IDX("IsRaceOn")],
            "speed": v[_IDX("Speed")],
            "accel_z": v[_IDX("AccelerationZ")],
            "norm_line": v[_IDX("NormalizedDrivingLine")] / NORM_LINE_NORM_DIVISOR,
            "slip_front_act": max(v[SLIP_INDICES[0]], v[SLIP_INDICES[1]]),
            "slip_rear_act": max(v[SLIP_INDICES[2]], v[SLIP_INDICES[3]]),
            "slip_wheels": [v[i] for i in SLIP_INDICES],
            "wheel_speed": [v[i] for i in WHEEL_SPEED_INDICES],
            "rpm": v[_IDX("CurrentEngineRpm")],
            "rpm_max": v[_IDX("EngineMaxRpm")],
            "gear": v[_IDX("Gear")],
            "dataout_steer": v[_IDX("Steer")],
            "dataout_accel": v[_IDX("Accel")],
            "dataout_brake": v[_IDX("Brake")],
        }
        with state.lock:
            state.telemetry = t
            state.last_telemetry = time.time()


def _find_game_hwnd(title_substr):
    user32 = ctypes.windll.user32
    found = []

    @ctypes.WINFUNCTYPE(ctypes.c_bool, wintypes.HWND, wintypes.LPARAM)
    def enum_cb(hwnd, _lparam):
        if user32.IsWindowVisible(hwnd):
            n = user32.GetWindowTextLengthW(hwnd)
            if n:
                buf = ctypes.create_unicode_buffer(n + 1)
                user32.GetWindowTextW(hwnd, buf, n + 1)
                if title_substr.lower() in buf.value.lower():
                    found.append(hwnd)
        return True

    user32.EnumWindows(enum_cb, 0)
    return found[0] if found else None


def _game_client_rect(hwnd):
    user32 = ctypes.windll.user32
    rect = wintypes.RECT()
    if not user32.GetClientRect(hwnd, ctypes.byref(rect)):
        return None
    pt = wintypes.POINT(0, 0)
    user32.ClientToScreen(hwnd, ctypes.byref(pt))
    w, h = rect.right - rect.left, rect.bottom - rect.top
    if w <= 0 or h <= 0:
        return None
    return pt.x, pt.y, w, h


class TrajectoryOverlay:
    def __init__(self, window_name, state, cam_height, cam_back, cam_pitch_deg,
                 cam_fov_deg, save_path=None, lane_half_width=2.0):
        self.window_name = window_name
        self.state = state
        self.h, self.back = cam_height, cam_back
        self.pitch_deg, self.fov_deg = cam_pitch_deg, cam_fov_deg
        self.save_path = save_path
        self.lane_half_width = lane_half_width
        self._photo = None
        self._photo2 = None
        self._start_time = time.time()
        self._had_wps = False
        self._had_heat = False
        self._had_blue = False
        if save_path and os.path.exists(save_path):
            with open(save_path, "r", encoding="utf-8") as f:
                saved = json.load(f)
            self.h = saved.get("cam_height", self.h)
            self.back = saved.get("cam_back", self.back)
            self.pitch_deg = saved.get("cam_pitch_deg", self.pitch_deg)
            self.fov_deg = saved.get("cam_fov_deg", self.fov_deg)
        if keyboard is None:
            raise RuntimeError("轨迹叠加层需要 keyboard 依赖（仅支持 Windows 实时运行）")
        keyboard.add_hotkey("f2", lambda: self._adj("pitch_deg", -0.5))
        keyboard.add_hotkey("f3", lambda: self._adj("pitch_deg", +0.5))
        keyboard.add_hotkey("f4", lambda: self._adj("h", -0.3))
        keyboard.add_hotkey("f5", lambda: self._adj("h", +0.3))
        keyboard.add_hotkey("f6", lambda: self._adj("fov_deg", -2.0))
        keyboard.add_hotkey("f7", lambda: self._adj("fov_deg", +2.0))
        keyboard.add_hotkey("f8", self._save)
        keyboard.add_hotkey("f1", self._toggle_heat)
        threading.Thread(target=self._run, daemon=True).start()

    def _toggle_heat(self):
        with self.state.lock:
            self.state.heatmap_on = not self.state.heatmap_on
            on = self.state.heatmap_on
        print(f"[V3] 注意力热度图: {'开启' if on else '关闭'}")

    @staticmethod
    def _blend(frame_bgr, color_rgb, alpha):
        """半透明混合：frame 为底（BGR），color 为上层（RGB），alpha 0~1。"""
        if frame_bgr is None or color_rgb is None:
            return frame_bgr
        a = np.clip(alpha, 0.0, 1.0)[..., None].astype(np.float32)
        color_bgr = color_rgb[..., ::-1].astype(np.float32)
        out = (frame_bgr.astype(np.float32) * (1.0 - a)
               + color_bgr * a)
        return np.clip(out, 0, 255).astype(np.uint8)

    def _adj(self, attr, delta):
        setattr(self, attr, getattr(self, attr) + delta)
        print(f"overlay: h={self.h:.1f} pitch={self.pitch_deg:.1f} fov={self.fov_deg:.0f}")

    def _save(self):
        if not self.save_path:
            return
        with open(self.save_path, "w", encoding="utf-8") as f:
            json.dump({
                "cam_height": self.h, "cam_back": self.back,
                "cam_pitch_deg": self.pitch_deg, "cam_fov_deg": self.fov_deg,
            }, f, indent=2)
        print(f"相机参数已保存: {self.save_path}")

    def _project(self, pts, w, hgt):
        f = (w / 2) / math.tan(math.radians(self.fov_deg) / 2)
        cx, cy = w / 2, hgt / 2
        sin_t = math.sin(math.radians(self.pitch_deg))
        cos_t = math.cos(math.radians(self.pitch_deg))
        out = []
        for lat, fwd in pts:
            z = self.h * sin_t + (fwd + self.back) * cos_t
            if z < 1.0:
                continue
            y = self.h * cos_t - (fwd + self.back) * sin_t
            out.append((cx + f * lat / z, cy + f * y / z))
        return out

    def _run(self):
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            pass
        from overlay_win import (
            create_overlay_window, destroy_overlay_window, show as show_overlay,
        )

        hwnd_tk = create_overlay_window(0, 0, 1, 1)
        if not hwnd_tk:
            print("[V3] 叠加层窗口创建失败")
            return
        print(f"[V3] 叠加层窗口已创建 (hwnd={hwnd_tk})")

        def tick():
            hwnd = _find_game_hwnd(self.window_name)
            rect = _game_client_rect(hwnd) if hwnd else None
            if rect is None:
                time.sleep(0.2)
                return
            x, y, w, hgt = rect
            with self.state.lock:
                heat_rgb = self.state.heatmap_rgb
                heat_alpha = self.state.heatmap_alpha
                heat_on = self.state.heatmap_on
                dmap = self.state.danger_map
                dboxes = self.state.danger_boxes
                blue = self.state.blue_line
                wps = self.state.overlay_wps
                risk = self.state.risk_color

            # 只绘制"有内容"的像素：color=BGR，alpha=0~255，其余完全透明
            color = np.zeros((180, 320, 3), dtype=np.uint8)
            alpha = np.zeros((180, 320), dtype=np.uint8)

            # 启动自检：前 5 秒无条件画一个品红色十字，
            # 用于确认叠加层窗口本身能否显示
            if time.time() - self._start_time < 5.0:
                cv2.line(color, (160, 20), (160, 160), (255, 0, 255), 3, cv2.LINE_AA)
                cv2.line(color, (60, 90), (260, 90), (255, 0, 255), 3, cv2.LINE_AA)
                cv2.line(alpha, (160, 20), (160, 160), 255, 3, cv2.LINE_AA)
                cv2.line(alpha, (60, 90), (260, 90), 255, 3, cv2.LINE_AA)
                cv2.putText(color, "V3 OVERLAY OK", (70, 45),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
                            cv2.LINE_AA)
                cv2.putText(alpha, "V3 OVERLAY OK", (70, 45),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, 255, 1, cv2.LINE_AA)

            # 1) 注意力热度图（半透明彩色图层）
            if heat_on and heat_rgb is not None and heat_alpha is not None:
                if not self._had_heat:
                    self._had_heat = True
                    print("[V3] 叠加层: 首次收到注意力热度图")
                ha = (heat_alpha * 255).astype(np.uint8)
                m = ha > 0
                color[m] = heat_rgb[..., ::-1][m]
                alpha = np.maximum(alpha, ha)

            # 2) 车辆危险光晕（高斯模糊 绿/黄/红，半透明）
            if dmap is not None and float(dmap.max()) > 0.02:
                col = colorize_heatmap(dmap)
                a = np.clip((dmap - 0.05) / 0.25, 0.0, 1.0)
                ha = (a * 255).astype(np.uint8)
                m = ha > 0
                color[m] = col[..., ::-1][m]
                alpha = np.maximum(alpha, ha)

            # 3) 车道走廊 + 预测路径 + 蓝色引导线（不透明线条）
            risk_bgr = (risk[2], risk[1], risk[0])
            if wps:
                if not self._had_wps:
                    self._had_wps = True
                    print("[V3] 叠加层: 首次收到预测路径")
                left, right = lane_corridor(list(wps), self.lane_half_width)
                for side in (left, right):
                    px = self._project([(0.0, 0.0)] + side, 320, 180)
                    if len(px) >= 2:
                        pts = np.array(px, np.int32)
                        cv2.polylines(color, [pts], False, risk_bgr, 2, cv2.LINE_AA)
                        cv2.polylines(alpha, [pts], False, 255, 2, cv2.LINE_AA)
                px = self._project([(0.0, 0.0)] + list(wps), 320, 180)
                if len(px) >= 2:
                    pts = np.array(px, np.int32)
                    cv2.polylines(color, [pts], False, (85, 255, 0), 4, cv2.LINE_AA)
                    cv2.polylines(alpha, [pts], False, 255, 4, cv2.LINE_AA)
                for u, v in px[1:]:
                    cv2.circle(color, (int(u), int(v)), 5, (85, 255, 0), -1, cv2.LINE_AA)
                    cv2.circle(alpha, (int(u), int(v)), 5, 255, -1, cv2.LINE_AA)
            if blue is not None and len(blue) >= 3:
                if not self._had_blue:
                    self._had_blue = True
                    print("[V3] 叠加层: 首次收到蓝色引导线")
                pts = np.array(blue, np.int32)
                cv2.polylines(color, [pts], False, (255, 255, 0), 3, cv2.LINE_AA)
                cv2.polylines(alpha, [pts], False, 255, 3, cv2.LINE_AA)

            # 4) 车辆框 + 置信度
            for x1, y1, x2, y2, conf, cls in dboxes:
                c = box_color(x1, y1, x2, y2, conf, h=180)
                cb = (c[2], c[1], c[0])
                cv2.rectangle(color, (int(x1), int(y1)), (int(x2), int(y2)), cb, 2)
                cv2.rectangle(alpha, (int(x1), int(y1)), (int(x2), int(y2)), 255, 2)
                cv2.putText(color, f"{cls} {conf:.0%}",
                            (int(x1), max(int(y1) - 6, 12)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, cb, 1, cv2.LINE_AA)
                cv2.putText(alpha, f"{cls} {conf:.0%}",
                            (int(x1), max(int(y1) - 6, 12)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, 255, 1, cv2.LINE_AA)

            # 5) 预乘 BGRA + 放大到游戏窗口，逐像素透明叠加
            a_f = alpha.astype(np.float32) / 255.0
            bgra = np.dstack([color[..., 0], color[..., 1], color[..., 2], alpha])
            bgra[..., :3] = (
                bgra[..., :3].astype(np.float32) * a_f[..., None]).astype(np.uint8)
            bgra = cv2.resize(bgra, (w, hgt), interpolation=cv2.INTER_LINEAR)
            show_overlay(hwnd_tk, bgra, x, y, w, hgt)

        while True:
            try:
                tick()
            except Exception as e:
                print(f"[V3] 叠加层错误: {e}")
            time.sleep(1 / 30)


def main():
    args = parse_args()
    if keyboard is None or WindowsCapture is None:
        raise RuntimeError("实时驾驶模式需要安装 keyboard 与 windows-capture（仅支持 Windows）")

    # ---- 模型目录容错：run_v3 未训练时回退到原版权重目录 ----
    import glob
    import re
    if args.model_file is None:
        cands = (glob.glob(os.path.join(args.model_dir, "model_v3_*.pt"))
                 + glob.glob(os.path.join(args.model_dir, "model_*.pt")))
        if not cands:
            fb_dir = os.path.normpath(os.path.join(args.model_dir, "..", "run"))
            if os.path.isdir(fb_dir) and os.path.normpath(fb_dir) != os.path.normpath(args.model_dir):
                print(f"[V3] 警告: {args.model_dir} 尚无训练权重，"
                      f"回退 {fb_dir}（原版权重试车，模式5等价）")
                args.model_dir = fb_dir
    meta_path = os.path.join(args.model_dir, "meta.json")
    if not os.path.isfile(meta_path):
        alt = os.path.normpath(os.path.join(args.model_dir, "..", "meta.json"))
        if os.path.isfile(alt):
            print(f"[V3] 警告: {meta_path} 不存在，使用 {alt}")
            meta_path = alt
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    img_width, img_height = meta["img_width"], meta["img_height"]
    speed_norm = meta["speed_norm_divisor"]
    accel_z_norm = meta["accel_z_norm_divisor"]
    n_line_outputs = meta["n_line_outputs"]
    frame_stack = meta["frame_stack"]
    frame_stride_s = meta["frame_stride_s"]
    n_waypoints = meta["n_waypoints"]
    wp_divisor = meta["waypoint_norm_divisor"]
    n_slip_outputs = meta["n_slip_outputs"]
    slip_divisor = meta.get("slip_norm_divisor", 2.0)
    wp_arcs = meta.get("waypoint_arc_dists_m") or [
        8.0, 12.0, 17.0, 23.0, 30.0, 40.0, 52.0, 66.0, 85.0]
    if not meta.get("has_ctrl_head"):
        print("错误: 需要带 ctrl 头的模型")
        sys.exit(1)
    wpspd_base = 2 + n_line_outputs + 2 * n_waypoints
    slip_base = wpspd_base + n_waypoints
    ctrl_base = slip_base + n_slip_outputs

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        print("[V3] CUDA 加速已启用: cudnn.benchmark + TF32")
    model = DrivingNetV3(
        n_line_outputs=n_line_outputs, frame_stack=frame_stack,
        n_waypoints=n_waypoints, n_slip_outputs=n_slip_outputs).to(device)
    if args.model_file:
        ckpt_path = os.path.join(args.model_dir, args.model_file)
    else:
        cands = glob.glob(os.path.join(args.model_dir, "model_v3_*.pt"))
        if not cands:
            cands = glob.glob(os.path.join(args.model_dir, "model_*.pt"))
        if not cands:
            print(f"错误: {args.model_dir} 无 model_v3_*.pt / model_*.pt")
            sys.exit(1)
        is_v3_glob = any("model_v3_" in os.path.basename(p) for p in cands)
        pat = r"model_v3_(\d+)\.pt$" if is_v3_glob else r"model_(\d+)\.pt$"
        ckpt_path = max(cands, key=lambda p: int(re.search(pat, p).group(1)))
    print(f"加载: {ckpt_path}")
    try:
        sd = torch.load(ckpt_path, map_location=device, weights_only=True)
    except Exception:
        sd = torch.load(ckpt_path, map_location=device, weights_only=False)
    is_v3_ckpt = any(k.startswith(("vla.", "cbam.")) for k in sd)
    if is_v3_ckpt:
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print(f"[V3] 已加载 V3 权重: 缺失 {len(missing)} / 多余 {len(unexpected)}")
    else:
        model.load_original_weights(ckpt_path, device=device)
        missing = []
    if any(k.startswith("line_to_steer") for k in missing):
        model.ctrl_line_scale = 1.0
        import torch.nn as nn
        nn.init.zeros_(model.line_to_steer.weight)
        nn.init.zeros_(model.line_to_steer.bias)
    model.eval()
    print(f"设备: {device}")

    # ---- V3: VLA 指令嵌入 ----
    cmd_idx = command_index(args.command)
    lang_emb = None
    if not args.no_vla:
        emb_all = model.precompute_command_embeddings()
        lang_emb = emb_all[cmd_idx:cmd_idx + 1]
        print(f"[V3] 语言指令 [{cmd_idx}] {DRIVING_COMMANDS[cmd_idx]}")
    else:
        print("[V3] --no-vla: 关闭语言条件调制（行为等同原版）")

    # ---- V3: 安全管道 ----
    pipeline = None
    if not args.no_safety:
        from safety_v3 import SafetyConfig
        pipeline = DrivingPipelineV3(PipelineConfig(
            enable_blue_line=True,   # 总是创建规则对象，F12 可热切换
            blue_line_config=BlueLineConfig(
                gain=args.blue_line_gain, ema=args.blue_line_ema),
            smooth_alpha=args.output_smooth,
            safety_config=SafetyConfig(
                max_steer_rate=args.max_steer_rate,
                max_steer_delta=args.max_steer_delta,
                max_lat_accel=args.max_lat_accel,
                max_curvature_rate=args.max_curvature_rate,
            ),
        ))
        blue_on = args.blue_line and not args.no_blue_line
        if pipeline.blue is not None:
            pipeline.blue.enabled = blue_on
        print(f"[V3] 安全管道已启用 (增益 + 7项检查 + 平滑); "
              f"蓝色引导线修正{'开启' if blue_on else '关闭'} (F12 切换)")
    else:
        print("[V3] --no-safety: 安全管道已关闭")

    steer_calib = None
    if os.path.exists(args.steer_calib):
        with open(args.steer_calib, "r", encoding="utf-8") as f:
            steer_calib = SteerCalibration(json.load(f))
        print(f"转向标定: {args.steer_calib}")
    else:
        print(f"警告: 无转向标定 {args.steer_calib}")

    broadcaster = None
    if args.broadcast:
        broadcaster = StateBroadcaster(args.broadcast_port, args.broadcast_host, meta={
            "n_waypoints": n_waypoints,
            "waypoint_arc_dists_m": meta.get("waypoint_arc_dists_m"),
            "slip_offsets_s": meta.get("slip_offsets_s"),
            "n_slip_outputs": n_slip_outputs,
            "line_future_offsets_s": meta.get("line_future_offsets_s"),
            "control_hz": args.control_hz,
            "checkpoint": os.path.basename(ckpt_path),
            "model_dir": args.model_dir,
        })
        if not broadcaster.start():
            broadcaster = None

    import vgamepad as vg
    try:
        gamepad = vg.VX360Gamepad()
    except Exception as e:
        print(f"虚拟手柄失败: {e}\n请安装 ViGEmBus")
        sys.exit(1)
    gamepad.reset()
    gamepad.update()

    state = SharedState()
    threading.Thread(
        target=telemetry_loop,
        args=(args.telemetry_ip, args.telemetry_port, state), daemon=True).start()

    if args.overlay:
        TrajectoryOverlay(
            args.window_name, state, args.cam_height, args.cam_back,
            args.cam_pitch_deg, args.cam_fov_deg, save_path=args.cam_save,
            lane_half_width=args.lane_half_width)
        print("轨迹蒙版已开启 (预测路径 + 车道走廊 + 引导线蒙版)")
        print(f"注意力热度图: {'开启' if not args.no_heatmap else '关闭'}"
              f" (F1 切换, {args.heatmap_hz}Hz)")

    def toggle_enabled():
        with state.lock:
            state.enabled = not state.enabled
            status = "开启" if state.enabled else "关闭"
        if state.enabled and pipeline is not None:
            pipeline.reset()
        if not state.enabled:
            gamepad.reset()
            gamepad.update()
        print(f"\n>>> AI 接管: {status}")

    keyboard.add_hotkey(args.toggle_key, toggle_enabled)

    cur_cmd = [cmd_idx]

    def switch_command(delta):
        if args.no_vla:
            return
        cur_cmd[0] = (cur_cmd[0] + delta) % N_DEFAULT_COMMANDS
        nonlocal lang_emb
        lang_emb = emb_all[cur_cmd[0]:cur_cmd[0] + 1]
        print(f"[V3] 语言指令 -> [{cur_cmd[0]}] {DRIVING_COMMANDS[cur_cmd[0]]}")

    def toggle_blue_line():
        if pipeline is None or pipeline.blue is None:
            return
        pipeline.blue.enabled = not pipeline.blue.enabled
        print(f"[V3] 蓝色引导线修正: {'开启' if pipeline.blue.enabled else '关闭'}")

    keyboard.add_hotkey("f10", lambda: switch_command(-1))
    keyboard.add_hotkey("f11", lambda: switch_command(+1))
    keyboard.add_hotkey("f12", toggle_blue_line)

    capture = WindowsCapture(
        cursor_capture=False, draw_border=False, window_name=args.window_name)

    @capture.event
    def on_frame_arrived(frame: Frame, capture_control: InternalCaptureControl):
        small = cv2.resize(
            frame.frame_buffer[:, :, :3], (img_width, img_height),
            interpolation=cv2.INTER_AREA)
        with state.lock:
            state.frames.append((time.perf_counter(), small))

    @capture.event
    def on_closed():
        print("捕获结束")

    print(f"窗口: {args.window_name}")
    print(f"按 {args.toggle_key.upper()} 切换接管  Ctrl+C 退出")
    capture_control = capture.start_free_threaded()

    # ---- V3: 注意力热度图工作线程（低频，不阻塞 30Hz 控制环）----
    if args.overlay and not args.no_heatmap:
        grad_cam = GradCAM(model, model.conv[7], head="line")
        heat_interval = 1.0 / max(1.0, args.heatmap_hz)

        def heatmap_loop():
            while not capture_control.is_finished():
                loop0 = time.perf_counter()
                with state.lock:
                    snaps = list(state.frames)
                    tele = dict(state.telemetry)
                    on = state.heatmap_on
                if on and len(snaps) >= 3 and tele.get("is_race_on"):
                    try:
                        picked = [snaps[-1 - i][1] for i in range(2, -1, -1)]
                        rgb = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in picked]
                        img = np.concatenate(rgb, axis=2).astype(np.float32) / 255.0
                        img_t = torch.from_numpy(
                            np.transpose(img, (2, 0, 1))).unsqueeze(0).to(device)
                        speed = tele.get("speed", 0.0)
                        accel_z = max(-1.0, min(1.0,
                                                tele.get("accel_z", 0.0) / accel_z_norm))
                        state_t = torch.tensor(
                            [[speed / speed_norm, accel_z, 0.0]],
                            dtype=torch.float32, device=device)
                        heat = grad_cam.heatmap(
                            img_t, state_t,
                            lang_emb=lang_emb if lang_emb is not None else None)
                        colored = colorize_heatmap(heat)
                        alpha = np.clip(
                            (heat - args.heatmap_thresh) / 0.25, 0.0, 1.0)
                        with state.lock:
                            state.heatmap_rgb = colored
                            state.heatmap_alpha = alpha
                    except Exception as e:
                        print(f"[V3] 热度图计算失败: {e}")
                elapsed = time.perf_counter() - loop0
                if elapsed < heat_interval:
                    time.sleep(heat_interval - elapsed)

        threading.Thread(target=heatmap_loop, daemon=True).start()

    # ---- V3: 车辆检测线程（前方有车 -> 危险光晕 + 自动减速）----
    detector = None
    if not args.no_car_detect:
        detector = CarDetector(device=device, conf=args.danger_conf)
    if detector is not None and detector.available():
        detect_interval = 1.0 / max(1.0, args.detect_hz)

        def detect_loop():
            while not capture_control.is_finished():
                loop0 = time.perf_counter()
                with state.lock:
                    snaps = list(state.frames)
                    tele = dict(state.telemetry)
                    on = state.car_detect_on
                if on and snaps and tele.get("is_race_on"):
                    try:
                        boxes = detector.detect(snaps[-1][1])
                        dmap = danger_heatmap(
                            180, 320, boxes, blur=args.danger_blur)
                        dscore = danger_score(boxes, h=180)
                        with state.lock:
                            state.danger_boxes = boxes
                            state.danger_map = dmap
                            state.danger_score = dscore
                    except Exception as e:
                        print(f"[V3] 车辆检测失败: {e}")
                elapsed = time.perf_counter() - loop0
                if elapsed < detect_interval:
                    time.sleep(detect_interval - elapsed)

        threading.Thread(target=detect_loop, daemon=True).start()
        print(f"[V3] 车辆检测已启用 ({args.detect_hz}Hz, 置信度>={args.danger_conf}, "
              f"自动减速{'开' if not args.no_car_brake else '关'})")
    else:
        print("[V3] 车辆检测未启用 (缺少 ultralytics/yolov8n.pt 或 --no-car-detect)")

    min_interval = 1.0 / args.control_hz
    loop_count = 0
    prev_throttle = 0.0
    prev_steer = 0.0
    was_enabled = False
    last_status = 0.0
    try:
        while not capture_control.is_finished():
            loop_start = time.perf_counter()
            with state.lock:
                enabled = state.enabled
                frames_snapshot = list(state.frames)
                tele = dict(state.telemetry)
            speed = tele.get("speed", 0.0)
            is_race_on = tele.get("is_race_on", 0)

            if enabled and not was_enabled:
                prev_throttle = 0.0
                prev_steer = 0.0
            was_enabled = enabled
            bcast_pred = None

            run_infer = bool(frames_snapshot) and bool(is_race_on) and (enabled or args.overlay)
            if enabled and not is_race_on:
                gamepad.reset()
                gamepad.update()
                prev_throttle = 0.0
            if not run_infer:
                now = time.time()
                if now - last_status >= 5.0:
                    last_status = now
                    with state.lock:
                        n_frames = len(state.frames)
                        tel_age = (now - state.last_telemetry
                                   if state.last_telemetry > 0 else -1.0)
                    print(
                        f"[等待] 帧缓存={n_frames} 遥测={tel_age:.0f}s前 "
                        f"race_on={is_race_on} enabled={enabled}")
                    if n_frames == 0:
                        print("  [提示] 未捕获到画面: 游戏需窗口化, 标题含"
                              f"'{args.window_name}', 不能独占全屏")
                    if tel_age < 0 or tel_age > 3.0:
                        print("  [提示] 未收到遥测包: 游戏 Data Out=ON, "
                              "IP 127.0.0.1, 端口 5606, 且需进入比赛/自由驾驶")
                    elif is_race_on == 0:
                        print("  [提示] 已收到遥测但 IsRaceOn=0: "
                              "请在比赛/自由驾驶中(暂停/菜单不会动作)")
                with state.lock:
                    state.overlay_wps = None
            else:
                t_newest = frames_snapshot[-1][0]
                picked = []
                for j in range(frame_stack - 1, -1, -1):
                    t_target = t_newest - j * frame_stride_s
                    nearest = min(frames_snapshot, key=lambda x: abs(x[0] - t_target))
                    picked.append(cv2.cvtColor(nearest[1], cv2.COLOR_BGR2RGB))
                img = picked[0] if len(picked) == 1 else np.concatenate(picked, axis=2)
                img = np.transpose(img.astype(np.float32) / 255.0, (2, 0, 1))
                image_t = torch.from_numpy(img).unsqueeze(0).to(device)
                accel_z_n = max(-1.0, min(1.0, tele.get("accel_z", 0.0) / accel_z_norm))
                state_t = torch.tensor(
                    [[speed / speed_norm, accel_z_n, prev_throttle]],
                    dtype=torch.float32).to(device)
                action_t = torch.tensor(
                    [[prev_steer, prev_throttle]], dtype=torch.float32).to(device)

                with torch.no_grad():
                    pred = model(image_t, state_t, action=action_t,
                                 lang_emb=lang_emb)[0].cpu().numpy()

                # 航点速度物理一致性修正（安全层与仪表盘共用同一剖面）
                filter_wpspeed_profile(
                    pred, wpspd_base, n_waypoints, speed, wp_arcs,
                    speed_norm=speed_norm)

                wp = pred[2 + n_line_outputs:2 + n_line_outputs + 2 * n_waypoints] * wp_divisor
                lats, fwds = wp[0::2], wp[1::2]
                with state.lock:
                    state.overlay_wps = [
                        (float(lats[i]), float(fwds[i])) for i in range(n_waypoints)]
                slip_pred = pred[slip_base:slip_base + n_slip_outputs] * slip_divisor
                slip_pred_max = float(slip_pred.max())
                steer_ctrl = float(pred[ctrl_base])
                throttle_ctrl = float(pred[ctrl_base + 1])

                # ---- V3: 安全管道（增益 -> 引导线 -> 7项检查 -> 平滑）----
                wp_valid = 1.0
                if (not np.all(np.isfinite(wp))
                        or not np.all(np.isfinite(pred[wpspd_base:wpspd_base + n_waypoints]))
                        or float(np.max(np.abs(lats))) > 2.5):
                    wp_valid = 0.0
                pstate = {
                    "speed": speed,
                    "slip_front": max(tele.get("slip_wheels", [0.0] * 4)[:2]),
                    "slip_rear": max(tele.get("slip_wheels", [0.0] * 4)[2:]),
                    "wp_valid": wp_valid,
                    "n_line_outputs": n_line_outputs,
                    "n_waypoints": n_waypoints,
                    "n_slip_outputs": n_slip_outputs,
                    "speed_norm": speed_norm,
                    "slip_norm": slip_divisor,
                }
                if pipeline is not None:
                    pres = pipeline.process(
                        pred, pstate, norm_line=tele.get("norm_line", 0.0))
                    steer_wanted = pres.steer
                    throttle = pres.throttle
                else:
                    steer_wanted = max(-1.0, min(1.0, steer_ctrl))
                    throttle = max(-1.0, min(1.0, throttle_ctrl))

                # 前方车辆危险度 -> 自动减速（可 --no-car-brake 关闭）
                car_risk_name = None
                dscore = 0.0
                with state.lock:
                    dscore = state.danger_score
                    n_cars = len(state.danger_boxes)
                if dscore >= 0.45 and not args.no_car_brake and speed > 2.0:
                    if dscore >= 0.70:
                        throttle = min(throttle, -0.8)
                        car_risk_name = "CAR_EMERGENCY"
                    else:
                        throttle = min(throttle, 0.0)
                        car_risk_name = "CAR_DANGER"

                steer_cmd = steer_calib.apply(steer_wanted) if steer_calib else steer_wanted
                if (args.slow_brake_speed > 0 and speed < args.slow_brake_speed
                        and throttle < args.slow_brake_throttle):
                    if throttle > 0:
                        throttle *= args.slow_accel_scale
                    else:
                        throttle = max(-1.0, throttle * args.slow_brake_gain)
                if args.min_brake_speed > 0 and speed < args.min_brake_speed and throttle < 0:
                    throttle = 0.0
                accel = max(0.0, throttle)
                brake = max(0.0, -throttle)
                prev_throttle = accel - brake
                prev_steer = steer_wanted

                safety_level_name = "NONE"
                safety_reasons = []
                steer_gain_v = throttle_gain_v = 1.0
                pipeline_ms = 0.0
                if pipeline is not None:
                    safety_level_name = pres.safety_level.name
                    safety_reasons = pres.safety_reasons
                    steer_gain_v = pres.steer_gain
                    throttle_gain_v = pres.throttle_gain
                    pipeline_ms = round(pres.latency_ms, 3)
                if car_risk_name is not None:
                    safety_level_name = car_risk_name
                    safety_reasons = safety_reasons + [f"car_danger={dscore:.2f}"]
                blue_pts = detect_blue_line(frames_snapshot[-1][1])
                with state.lock:
                    state.blue_line = blue_pts
                    state.risk_color = (
                        danger_color(dscore) if car_risk_name is not None
                        else risk_color(pres.safety_level if pipeline is not None else 0))

                if broadcaster is not None:
                    bcast_pred = {
                        "steer_bc": round(float(pred[0]), 4),
                        "throttle_bc": round(float(pred[1]), 4),
                        "steer_ctrl": round(steer_ctrl, 4),
                        "throttle_ctrl": round(throttle_ctrl, 4),
                        "steer_exec": round(steer_wanted, 4),
                        "steer_cmd": round(steer_cmd, 4),
                        "accel_cmd": round(accel, 4),
                        "brake_cmd": round(brake, 4),
                        "line_pred": [round(float(x), 4) for x in pred[2:2 + n_line_outputs]],
                        "wp_lat": [round(float(x), 2) for x in lats],
                        "wp_fwd": [round(float(x), 2) for x in fwds],
                        "wp_spd": [round(float(x) * speed_norm, 2)
                                   for x in pred[wpspd_base:wpspd_base + n_waypoints]],
                        "slip_pred": [round(float(x), 3) for x in slip_pred],
                        "safety_level": safety_level_name,
                        "safety_reasons": safety_reasons,
                        "command": DRIVING_COMMANDS[cur_cmd[0]],
                        "command_idx": cur_cmd[0],
                        "steer_gain": steer_gain_v,
                        "throttle_gain": throttle_gain_v,
                        "pipeline_ms": pipeline_ms,
                        "wp_valid": wp_valid,
                        "danger_score": round(dscore, 3),
                        "danger_cars": n_cars,
                    }

                with state.lock:
                    if enabled and state.enabled:
                        gamepad.left_joystick_float(x_value_float=steer_cmd, y_value_float=0.0)
                        gamepad.right_trigger_float(value_float=accel)
                        gamepad.left_trigger_float(value_float=brake)
                        gamepad.update()

                loop_count += 1
                if loop_count % args.print_every == 0:
                    tag = "" if enabled else "[观察] "
                    print(
                        f"{tag}speed={speed:5.1f} steer={steer_ctrl:+.3f}"
                        f"(cmd{steer_cmd:+.3f}) a={accel:.2f} b={brake:.2f} "
                        f"slip={slip_pred_max:.2f} safety={safety_level_name}"
                        f" dang={dscore:.2f} cars={n_cars}"
                        f" cmd={DRIVING_COMMANDS[cur_cmd[0]][:14]}")

            if broadcaster is not None:
                payload = {
                    "t": round(loop_start, 3),
                    "enabled": bool(enabled),
                    "race_on": bool(is_race_on),
                    "inferring": bcast_pred is not None,
                    "speed": round(speed, 2),
                    "rpm": round(tele.get("rpm", 0.0), 0),
                    "rpm_max": round(tele.get("rpm_max", 0.0), 0),
                    "gear": tele.get("gear", 0),
                    "line_act": round(tele.get("norm_line", 0.0), 4),
                    "steer_act": round(tele.get("dataout_steer", 0) / 127.0, 4),
                    "accel_act": round(tele.get("dataout_accel", 0) / 255.0, 4),
                    "brake_act": round(tele.get("dataout_brake", 0) / 255.0, 4),
                    "slip_act": [round(float(x), 3) for x in tele.get("slip_wheels", [0.0] * 4)],
                    "wheel_speed": [round(float(x), 2) for x in tele.get("wheel_speed", [0.0] * 4)],
                }
                if bcast_pred is not None:
                    payload.update(bcast_pred)
                broadcaster.publish(payload)

            elapsed = time.perf_counter() - loop_start
            if elapsed < min_interval:
                time.sleep(min_interval - elapsed)
    except KeyboardInterrupt:
        pass
    finally:
        gamepad.reset()
        gamepad.update()
        capture_control.stop()
        if keyboard is not None:
            keyboard.unhook_all()
        if broadcaster is not None:
            broadcaster.close()
        print("\n已退出")


if __name__ == "__main__":
    sys.exit(main())
