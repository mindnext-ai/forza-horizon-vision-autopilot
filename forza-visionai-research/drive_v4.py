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
import glob
import json
import math
import os
import re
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

from ckpt_utils import load_checkpoint_state_dict, select_checkpoint
from model_v4 import DrivingNetV4
from pipeline_v3 import DrivingPipelineV3, PipelineConfig
from safety_v3 import BlueLineConfig
from safety_field_v4 import SafetyFieldV4, SafetyFieldConfig, AsyncRolloutWorker
from vla_v3 import DRIVING_COMMANDS, N_DEFAULT_COMMANDS, command_index
from attention_viz import (
    GradCAM, colorize_heatmap, detect_blue_line, lane_corridor, risk_color,
)
from detector_v3 import (
    CarDetector, box_color, danger_color, danger_heatmap, danger_score,
)
from vehicle_geometry import estimate_vehicles, load_camera, validate_cam_calib
from pixood_v4 import PixOODMonitor
from threat_gate_v4 import ThreatGate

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
    p.add_argument("--cam-height", type=float, default=None,
                   help="相机离地高度 (m)；未指定时优先读取 --cam-save，再回退默认值")
    p.add_argument("--cam-back", type=float, default=None,
                   help="相机在车后距离 (m)；未指定时优先读取 --cam-save，再回退默认值")
    p.add_argument("--cam-pitch-deg", type=float, default=None,
                   help="相机俯角 (度)；未指定时优先读取 --cam-save，再回退默认值")
    p.add_argument("--cam-fov-deg", type=float, default=None,
                   help="相机水平视场角 (度)；未指定时优先读取 --cam-save，再回退默认值")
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
    p.add_argument("--max-lat-accel", type=float, default=18.0,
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
    # ---- V4: 安全风险场 + 世界模型 rollout ----
    p.add_argument("--no-v4-safety", action="store_true",
                   help="关闭 V4 安全风险场（候选轨迹选择 + rollout 预判）")
    p.add_argument("--v4-rollout-steps", type=int, default=5,
                   help="世界模型未来预判步数（<=5 保持低延迟）")
    p.add_argument("--v4-rollout-hz", type=float, default=10.0,
                   help="世界模型 rollout 刷新频率")
    p.add_argument("--v4-steer-blend", type=float, default=0.0,
                   help="轨迹转向作为约束的强度（默认 0=关闭）：仅当模型转向与最安全轨迹方向相反且风险偏高时，向轨迹方向限幅；避免旧版混合造成的'选最直'偏航")
    p.add_argument("--v4-max-lat-accel", type=float, default=15.0,
                    help="V4 安全风险场抓地上限 (m/s^2)，与 V3 转向限幅解耦")
    p.add_argument("--v4-brake-threshold", type=float, default=0.60,
                   help="全部候选轨迹风险超过该值 -> 减速/刹车")
    p.add_argument("--v4-brake-hysteresis", type=float, default=0.08,
                   help="V4 刹车迟滞：风险回落到阈值-迟滞后才解除刹车，防抖")
    p.add_argument("--v4-min-brake-speed", type=float, default=5.0,
                   help="低于该速度不触发 V4 风险刹车（避免低速频繁顿挫）")
    p.add_argument("--sync-rollout", action="store_true",
                   help="关闭异步快慢解耦，退回主环同步执行世界模型 rollout")
    p.add_argument("--rollout-max-age", type=float, default=0.5,
                   help="异步 rollout 结果超时归零阈值 (s)")
    # ---- P0: PixOOD 分布外检测安全层 ----
    p.add_argument("--no-pixood", action="store_true",
                   help="关闭 PixOOD 分布外(OOD)检测安全层")
    p.add_argument("--pixood-stats", default="../data/models/pixood_stats.npz",
                   help="PixOOD 统计量文件（calibrate_pixood.py 产物）")
    p.add_argument("--pixood-alert-frames", type=int, default=3,
                   help="连续多少次评分超 ALERT 阈值才触发（防抖）")
    p.add_argument("--pixood-disable-frames", type=int, default=90,
                   help="持续触发多少次后自动退出 AI 接管（30Hz 下约 3 秒）")
    # ---- 多画面面板布局 ----
    p.add_argument("--panels", default=None,
                   help="显式指定面板子集（逗号分隔）: sr,attention,depth,drivable；"
                        "缺省自动判定（SR/注意力默认开，深度/可行驶区域按辅助头权重文件存在性）")
    p.add_argument("--no-panels", action="store_true",
                   help="关闭全部多画面面板")
    p.add_argument("--no-sr", action="store_true",
                   help="关闭 SR 环视面板")
    p.add_argument("--no-aux", action="store_true",
                   help="不加载深度/可行驶区域辅助头（对应面板显示占位）")
    # ---- P1b: 米制威胁闸门（YOLO 框 -> 单目测距 -> 确定性规则）----
    p.add_argument("--no-threat-gate", action="store_true",
                   help="关闭米制威胁闸门（仍保留原 danger_score 减速逻辑）")
    p.add_argument("--threat-brake-dist", type=float, default=12.0,
                   help="同车道前方估算距离低于该值 -> 强制刹车 (m)")
    p.add_argument("--threat-slow-dist", type=float, default=22.0,
                   help="同车道前方估算距离低于该值 -> 收油 (m)")
    p.add_argument("--threat-lat", type=float, default=2.6,
                   help="同车道横向窗口半宽 (m)")
    p.add_argument("--allow-unsafe-pickle", action="store_true",
                   help="允许对旧格式权重回退 weights_only=False（仅限可信本地权重）")
    # ---- P1-2: 深度头融合威胁闸门 ----
    p.add_argument("--no-depth-gate", action="store_true",
                   help="关闭 DepthHead 与 ThreatGate 的距离融合")
    p.add_argument("--depth-weights", default="../data/models/run_depth/depth_head.pt",
                   help="DepthHead 权重路径")
    p.add_argument("--drivable-weights", default="../data/models/run_drivable/drivable_head.pt",
                   help="DrivableHead 权重路径")
    p.add_argument("--depth-gate-weight", type=float, default=0.35,
                   help="深度头测距在 ThreatGate 融合中的权重 (0~1)")
    p.add_argument("--v5-corridor-ckpt", default=None,
                   help="可选 V5 WoTE-lite 走廊头权重路径（默认关闭；传入如 ../data/models/run_v5_corridor/corridor_head_v5.pt 时切换为 SafetyFieldV5）")
    p.add_argument("--v4-conf-weight", type=float, default=0.0,
                   help="可选候选轨迹置信度风险权重（默认 0.0；配合 P3 多模态权重可设 0.08）")
    p.add_argument("--v5-dual-loop", action="store_true",
                   help="配合 --v5-corridor-ckpt 启用 SlowPlannerV5 (5Hz) + FastActorV5 (30Hz) 双环编排")
    return p.parse_args()


def build_safety_field(
    cfg: SafetyFieldConfig,
    v5_corridor_ckpt: str = None,
    device="cpu",
    allow_unsafe_pickle: bool = False,
):
    """构造实时风险场实例；显式传入 v5_corridor_ckpt 时切换为 SafetyFieldV5 并加载 CorridorHeadV5。"""
    if not v5_corridor_ckpt:
        return SafetyFieldV4(cfg), None
    from corridor_world_v5 import CorridorHeadV5
    from safety_field_v5 import SafetyFieldV5

    corridor_head = CorridorHeadV5().to(device)
    corridor_head.load_state_dict(
        load_checkpoint_state_dict(
            v5_corridor_ckpt, device=device, allow_unsafe_pickle=allow_unsafe_pickle
        ),
        strict=True,
    )
    corridor_head.eval()
    return SafetyFieldV5(cfg), corridor_head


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
        self.danger_boxes_ts = 0.0
        self.danger_score = 0.0
        self.car_detect_on = True
        self.overlay_trajs = None
        self.overlay_traj_idx = -1
        self.traj_risk = 0.0
        self.rollout_risk = 0.0
        self.v4_attn_heat = None
        self.ood_score = 0.0
        self.ood_alert = False
        # ---- 多画面面板数据 ----
        self.last_frame_bgr = None
        self.depth_rgb = None
        self.drivable_prob = None
        self.cars_est = []
        self.cam_calib = None


SAFETY_LEVEL_PRIORITY = {
    "NONE": 0,
    "CORRECT": 20,
    "SLOW_DOWN": 40,
    "CAR_DANGER": 55,
    "THREAT_SLOW": 60,
    "V4_RISK": 70,
    "EMERGENCY": 80,
    "CAR_EMERGENCY": 85,
    "THREAT_EMERGENCY": 90,
    "OOD_ALERT": 100,
}


def resolve_safety_level(base_level: str, active_levels) -> str:
    """按严格优先级仲裁安全告警等级，避免低级别告警覆盖高级别告警。"""
    best = base_level if base_level in SAFETY_LEVEL_PRIORITY else "NONE"
    best_pri = SAFETY_LEVEL_PRIORITY.get(best, 0)
    for lv in active_levels:
        pri = SAFETY_LEVEL_PRIORITY.get(lv, 0)
        if pri > best_pri:
            best = lv
            best_pri = pri
    return best


def match_depth_for_timestamp(depth_history, target_ts: float,
                              max_skew_s: float = 0.05):
    """从 (ts, invdepth) 历史队列中匹配与 target_ts 最接近的深度图；偏差超阈值返回 None。"""
    if not depth_history or target_ts <= 0.0:
        return None
    best_dt = float("inf")
    best_map = None
    for ts, dmap in depth_history:
        dt = abs(float(ts) - float(target_ts))
        if dt < best_dt:
            best_dt = dt
            best_map = dmap
    if best_map is None or best_dt > max_skew_s:
        return None
    return best_map


def resolve_risk_color(safety_level_name: str, pipeline_level=0) -> tuple:
    """根据最终仲裁后的安全级别返回叠加层 RGB 颜色（含纯米制威胁告警）。"""
    if safety_level_name in ("OOD_ALERT", "THREAT_EMERGENCY",
                             "CAR_EMERGENCY", "EMERGENCY"):
        return (255, 0, 0)
    if safety_level_name in ("V4_RISK", "THREAT_SLOW",
                             "CAR_DANGER", "SLOW_DOWN"):
        return (255, 140, 0)
    if safety_level_name == "CORRECT":
        return (255, 255, 0)
    return risk_color(pipeline_level)


def resolve_cam_calib(cam_save: str = "", cam_height=None, cam_back=None,
                      cam_pitch_deg=None, cam_fov_deg=None) -> dict:
    """加载离线相机标定（--cam-save -> DEFAULT_CAM），仅用非 None 的 CLI 参数覆盖并校验。"""
    cam = load_camera(cam_save)
    overrides = {
        "cam_height": cam_height,
        "cam_back": cam_back,
        "cam_pitch_deg": cam_pitch_deg,
        "cam_fov_deg": cam_fov_deg,
    }
    for k, val in overrides.items():
        if val is not None:
            cam[k] = float(val)
    return validate_cam_calib(cam, strict=True)


def build_gradcam_isolated(model: DrivingNetV4, device):
    """构建独立于主模型的 Grad-CAM 模型副本，避免反向/hook 污染主线程监视器。"""
    cam_model = DrivingNetV4(
        n_line_outputs=model.n_line_outputs,
        frame_stack=model.frame_stack,
        n_waypoints=model.n_waypoints,
        n_slip_outputs=model.n_slip_outputs,
        n_candidates=model.n_candidates,
    ).to(device)
    cam_model.ctrl_line_scale = model.ctrl_line_scale
    cam_model.load_state_dict(model.state_dict())
    cam_model.eval()
    return cam_model, GradCAM(cam_model, cam_model.conv[7], head="line")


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
                 cam_fov_deg, save_path=None, lane_half_width=2.0,
                 panel_cfg=None, aux_vis=None, load_saved=True):
        self.window_name = window_name
        self.state = state
        self.h, self.back = cam_height, cam_back
        self.pitch_deg, self.fov_deg = cam_pitch_deg, cam_fov_deg
        self.save_path = save_path
        self.lane_half_width = lane_half_width
        self.panel_cfg = panel_cfg
        self.aux_vis = aux_vis
        self._photo = None
        self._photo2 = None
        self._start_time = time.time()
        self._had_wps = False
        self._had_heat = False
        self._had_blue = False
        if load_saved and save_path and os.path.exists(save_path):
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

    _ADJ_LIMITS = {
        "h": (0.5, 20.0),
        "back": (0.0, 30.0),
        "pitch_deg": (-60.0, 60.0),
        "fov_deg": (10.0, 160.0),
    }

    def _adj(self, attr, delta):
        with self.state.lock:
            val = float(getattr(self, attr)) + float(delta)
            lo, hi = self._ADJ_LIMITS.get(attr, (-1e9, 1e9))
            val = max(lo, min(hi, val))
            setattr(self, attr, val)
            if self.state.cam_calib is None:
                self.state.cam_calib = {}
            self.state.cam_calib.update({
                "cam_height": float(self.h),
                "cam_back": float(self.back),
                "cam_pitch_deg": float(self.pitch_deg),
                "cam_fov_deg": float(self.fov_deg),
            })
            h_now, pitch_now, fov_now = self.h, self.pitch_deg, self.fov_deg
        print(f"overlay: h={h_now:.1f} pitch={pitch_now:.1f} fov={fov_now:.0f}")

    def _save(self):
        if not self.save_path:
            return
        with self.state.lock:
            payload = {
                "cam_height": float(self.h),
                "cam_back": float(self.back),
                "cam_pitch_deg": float(self.pitch_deg),
                "cam_fov_deg": float(self.fov_deg),
            }
        with open(self.save_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"相机参数已保存: {self.save_path}")

    def _project(self, pts, w, hgt):
        if not math.isfinite(self.fov_deg) or not (0.0 < self.fov_deg < 180.0):
            return []
        tan_half = math.tan(math.radians(self.fov_deg) / 2)
        if tan_half <= 1e-9:
            return []
        f = (w / 2) / tan_half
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

        try:
            from panels_v4 import build_snap_panels, draw_panels
        except Exception:
            build_snap_panels = draw_panels = None
        cached_hwnd = [None]
        user32 = ctypes.windll.user32

        def tick():
            hwnd = cached_hwnd[0]
            if not hwnd or not user32.IsWindow(hwnd):
                hwnd = _find_game_hwnd(self.window_name)
                cached_hwnd[0] = hwnd
            rect = _game_client_rect(hwnd) if hwnd else None
            if rect is None:
                cached_hwnd[0] = None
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
                cands = self.state.overlay_trajs
                traj_idx = self.state.overlay_traj_idx
                attn_heat = self.state.v4_attn_heat
                cars_est = list(self.state.cars_est or [])
                last_frame_bgr = self.state.last_frame_bgr
                depth_rgb = self.state.depth_rgb
                drivable_prob = self.state.drivable_prob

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
                cv2.putText(color, "V4 OVERLAY OK", (70, 45),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
                            cv2.LINE_AA)
                cv2.putText(alpha, "V4 OVERLAY OK", (70, 45),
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

            # 3.5) V4 注意力蒙版（4x4 空间注意力 -> 半透明彩色层）
            if heat_on and attn_heat is not None:
                up = cv2.resize(
                    np.asarray(attn_heat, dtype=np.float32), (320, 180),
                    interpolation=cv2.INTER_LINEAR)
                colh = colorize_heatmap(up)
                a = np.clip((up - 0.25) / 0.5, 0.0, 0.6)
                ha = (a * 255).astype(np.uint8)
                m = ha > 0
                color[m] = colh[..., ::-1][m]
                alpha = np.maximum(alpha, ha)

            # 3.6) V4 候选轨迹（灰）+ 最安全轨迹（绿）
            if cands is not None and len(cands):
                for ci, traj in enumerate(cands):
                    pts = self._project(
                        [(0.0, 0.0)] + [(float(t[0]), float(t[1])) for t in traj],
                        320, 180)
                    if len(pts) >= 2:
                        sel_ci = ci == int(traj_idx)
                        col = (0, 255, 0) if sel_ci else (140, 140, 140)
                        wdt = 3 if sel_ci else 1
                        arr = np.array(pts, np.int32)
                        cv2.polylines(color, [arr], False, col, wdt, cv2.LINE_AA)
                        cv2.polylines(alpha, [arr], False, 255, wdt, cv2.LINE_AA)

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

            # 6) 多画面面板（按启用模块动态布局；中央空位留给游戏画面）
            if (self.panel_cfg is not None
                    and not self.panel_cfg.get("no_panels")
                    and build_snap_panels is not None):
                try:
                    snap = {
                        "overlay_wps": wps, "overlay_trajs": cands,
                        "overlay_traj_idx": traj_idx, "cars_est": cars_est,
                        "v4_attn_heat": attn_heat,
                        "last_frame_bgr": last_frame_bgr,
                        "depth_rgb": depth_rgb, "drivable_prob": drivable_prob,
                    }
                    panels = build_snap_panels(self.panel_cfg, self.aux_vis, snap)
                    if panels:
                        draw_panels(bgra, panels)
                except Exception as e:
                    print(f"[面板] 渲染失败: {e}")

            show_overlay(hwnd_tk, bgra, x, y, w, hgt)

        while True:
            t0 = time.perf_counter()
            try:
                tick()
            except Exception as e:
                print(f"[V3] 叠加层错误: {e}")
            rem = (1.0 / 30.0) - (time.perf_counter() - t0)
            if rem > 0:
                time.sleep(rem)


def main():
    args = parse_args()
    if keyboard is None or WindowsCapture is None:
        raise RuntimeError("实时驾驶模式需要安装 keyboard 与 windows-capture（仅支持 Windows）")

    # ---- 模型目录容错：run_v3 未训练时回退到原版权重目录 ----
    if args.model_file is None:
        ckpt_probe, _ = select_checkpoint(args.model_dir)
        if ckpt_probe is None:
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
    model = DrivingNetV4(
        n_line_outputs=n_line_outputs, frame_stack=frame_stack,
        n_waypoints=n_waypoints, n_slip_outputs=n_slip_outputs).to(device)
    ckpt_path, has_best_hint = select_checkpoint(args.model_dir, args.model_file)
    if ckpt_path is None:
        print(f"错误: {args.model_dir} 无 model_v4_*.pt / model_v3_*.pt / model_*.pt")
        sys.exit(1)
    if has_best_hint:
        print(f"[提示] 目录中存在 *_best.pt，当前按最大 epoch 加载 {os.path.basename(ckpt_path)}"
              f"（可用 --model-file model_v4_best.pt 指定）")
    print(f"加载: {ckpt_path}")
    sd = load_checkpoint_state_dict(
        ckpt_path, device=device,
        allow_unsafe_pickle=args.allow_unsafe_pickle)
    is_v4_ckpt = any(k.startswith(
        ("vla_attn.", "candidate_head.", "world_model.", "token_proj."))
        for k in sd)
    is_v3_ckpt = any(k.startswith(("vla.", "cbam.")) for k in sd)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if is_v4_ckpt:
        print(f"[V4] loaded V4 weights: missing {len(missing)} / extra {len(unexpected)}")
    else:
        allowed_missing = ("cbam.", "vla.", "vla_attn.", "candidate_head.",
                           "world_model.", "token_proj.")
        bad_missing = [k for k in missing if not k.startswith(allowed_missing)]
        kind = "V3" if is_v3_ckpt else "原版"
        print(f"[V4] 加载{kind}权重: 命中 {len(sd) - len(unexpected)} 键 / "
              f"缺失 {len(missing)} 键 / 多余 {len(unexpected)} 键")
        if bad_missing or unexpected:
            print(f"[V4] 警告: 非新增键缺失 {len(bad_missing)} 个 / 多余 {len(unexpected)} 个")
    if any(k.startswith("line_to_steer") for k in missing):
        model.ctrl_line_scale = 1.0
        import torch.nn as nn
        nn.init.zeros_(model.line_to_steer.weight)
        nn.init.zeros_(model.line_to_steer.bias)
    model.eval()
    print(f"设备: {device}")

    # ---- P0: PixOOD 分布外检测安全层 ----
    ood = None
    if not args.no_pixood:
        if os.path.isfile(args.pixood_stats):
            try:
                ood = PixOODMonitor.load(model, args.pixood_stats)
                print(f"[PixOOD] 已启用: {ood}")
            except Exception as e:
                print(f"[PixOOD] 加载失败（继续运行，无 OOD 监视）: {e}")
        else:
            print(f"[PixOOD] 未找到 {args.pixood_stats}，"
                  f"先运行 calibrate_pixood.py；本次不启用 OOD 监视")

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

    # ---- V4/V5: 安全风险场（候选轨迹选择 + 世界模型 rollout + 可选 opt-in V5 未来走廊/双环）----
    v4_safety = None
    v5_corridor_head = None
    v5_planner = None
    v5_actor = None
    rollout_worker = None
    if not args.no_v4_safety:
        sf_cfg = SafetyFieldConfig(
            max_lat_accel=args.v4_max_lat_accel,
            brake_risk_threshold=args.v4_brake_threshold,
            conf_weight=args.v4_conf_weight,
        )
        v4_safety, v5_corridor_head = build_safety_field(
            sf_cfg,
            v5_corridor_ckpt=args.v5_corridor_ckpt,
            device=device,
            allow_unsafe_pickle=args.allow_unsafe_pickle,
        )
        if args.v5_dual_loop and v5_corridor_head is not None:
            from corridor_world_v5 import CorridorWorldModelV5
            from drive_v5 import FastActorV5, SlowPlannerV5

            cwm = CorridorWorldModelV5(model.world_model, v5_corridor_head)
            v5_planner = SlowPlannerV5(
                v4_safety, cwm, device=device,
                hz=args.v4_rollout_hz, steps=max(1, args.v4_rollout_steps),
                max_age_s=args.rollout_max_age,
            )
            v5_actor = FastActorV5(
                brake_threshold=args.v4_brake_threshold,
                brake_hysteresis=args.v4_brake_hysteresis,
                min_brake_speed=args.v4_min_brake_speed,
                steer_blend=args.v4_steer_blend,
            )
            v5_planner.start()
            print(f"[V5] Think-{args.v4_rollout_hz}Hz / Act-{args.control_hz}Hz 双环已启动")
        elif v5_corridor_head is not None:
            print(f"[V5] 已启用 opt-in 未来走廊安全场: {args.v5_corridor_ckpt}")
        if v5_planner is None and not args.sync_rollout and args.v4_rollout_steps > 0:
            try:
                rollout_worker = AsyncRolloutWorker(
                    v4_safety, model, device,
                    hz=args.v4_rollout_hz,
                    steps=args.v4_rollout_steps,
                    traj_scale=wp_divisor,
                    max_age_s=args.rollout_max_age)
                rollout_worker.start()
                print(f"[V4] 安全风险场已启用 (K=8 候选轨迹 + 异步世界模型 "
                      f"{args.v4_rollout_steps} 步 rollout @ {args.v4_rollout_hz}Hz)")
            except Exception as e:
                rollout_worker = None
                print(f"[V4] 警告: 异步 rollout 初始化失败 ({e})，已降级为同步 rollout")
        else:
            print(f"[V4] 安全风险场已启用 (K=8 候选轨迹 + 同步世界模型 "
                  f"{args.v4_rollout_steps} 步 rollout @ {args.v4_rollout_hz}Hz)")
    else:
        print("[V4] --no-v4-safety: 安全风险场已关闭")

    # ---- 辅助头挂载（解耦：深度闸门无需 --overlay 也可启用；面板仅在 --overlay 时启用）----
    aux_vis = None
    panel_cfg = None
    enabled_panels = []
    want_panels = bool(args.overlay and not args.no_panels)
    want_depth_gate = (not args.no_threat_gate) and (not args.no_depth_gate)
    if want_depth_gate and (
            not math.isfinite(args.depth_gate_weight)
            or not (0.0 <= args.depth_gate_weight <= 1.0)):
        raise ValueError(
            f"--depth-gate-weight 须在 [0.0, 1.0] 内，收到: {args.depth_gate_weight!r}")
    need_depth = (want_panels or want_depth_gate) and not args.no_aux
    need_drivable = want_panels and not args.no_aux
    if need_depth or need_drivable:
        try:
            from panels_v4 import AuxVis
            aux_vis = AuxVis(
                model, device,
                args.depth_weights if need_depth else None,
                args.drivable_weights if need_drivable else None)
        except Exception as e:
            print(f"[面板] 辅助头初始化失败: {e}")

    # ---- P1b + P1-2: 米制威胁闸门（地平面反投影 + 深度头融合）----
    threat_gate = None
    if not args.no_threat_gate:
        depth_w = 0.0 if args.no_depth_gate else args.depth_gate_weight
        depth_ready = bool(aux_vis and aux_vis.depth_ready)
        if not args.no_depth_gate and not depth_ready:
            print(f"[P1b] 警告: 未加载到深度头权重 ({args.depth_weights})，"
                  f"威胁闸门已降级为纯几何反投影")
            depth_w = 0.0
        threat_gate = ThreatGate(brake_dist=args.threat_brake_dist,
                                 slow_dist=args.threat_slow_dist,
                                 lat_window=args.threat_lat,
                                 depth_weight=depth_w)
        depth_status = (f"深度融合已就绪 (weight={depth_w:.2f})"
                        if (depth_w > 0.0 and depth_ready)
                        else "纯几何反投影")
        print(f"[P1b] 威胁闸门: EMERGENCY<{args.threat_brake_dist}m / "
              f"SLOW<{args.threat_slow_dist}m / 同车道±{args.threat_lat}m ({depth_status})")
    if want_panels:
        panel_cfg = {"panels": args.panels, "no_panels": args.no_panels,
                     "no_sr": args.no_sr, "no_heatmap": args.no_heatmap}
        try:
            from panels_v4 import resolve_enabled
            enabled_panels = resolve_enabled(
                panel_cfg,
                bool(aux_vis and aux_vis.depth_ready),
                bool(aux_vis and aux_vis.drivable_ready))
            print(f"[面板] 启用: {enabled_panels or '无'} "
                  f"(中央空位保留给游戏画面)")
        except Exception as e:
            print(f"[面板] 启用判定失败: {e}")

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

    try:
        import vgamepad as vg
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

    # 相机标定（与 overlay 用同一份）：供车辆单目测距估算与叠加层投影共用。
    # 优先读取 --cam-save 离线标定，仅当命令行显式传参时覆盖对应项。
    cam_calib = resolve_cam_calib(
        args.cam_save, args.cam_height, args.cam_back,
        args.cam_pitch_deg, args.cam_fov_deg)
    with state.lock:
        state.cam_calib = dict(cam_calib)

    if args.overlay:
        TrajectoryOverlay(
            args.window_name, state,
            cam_calib["cam_height"], cam_calib["cam_back"],
            cam_calib["cam_pitch_deg"], cam_calib["cam_fov_deg"],
            save_path=args.cam_save,
            lane_half_width=args.lane_half_width,
            panel_cfg=panel_cfg, aux_vis=aux_vis, load_saved=False)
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

    # ---- V3: 注意力热度图工作线程（独立模型副本，避免反向/hook 污染主线程 OOD 与辅助头）----
    if args.overlay and not args.no_heatmap:
        _cam_model, grad_cam = build_gradcam_isolated(model, device)
        heat_interval = 1.0 / max(1.0, args.heatmap_hz)

        def heatmap_loop():
            while not capture_control.is_finished():
                loop0 = time.perf_counter()
                with state.lock:
                    snaps = list(state.frames)
                    tele = dict(state.telemetry)
                    on = state.heatmap_on
                if on and snaps and tele.get("is_race_on"):
                    try:
                        t_newest = snaps[-1][0]
                        picked = []
                        for j in range(frame_stack - 1, -1, -1):
                            t_target = t_newest - j * frame_stride_s
                            nearest = min(snaps, key=lambda item: abs(item[0] - t_target))
                            picked.append(cv2.cvtColor(nearest[1], cv2.COLOR_BGR2RGB))
                        img = picked[0] if len(picked) == 1 else np.concatenate(picked, axis=2)
                        img = img.astype(np.float32) / 255.0
                        img_t = torch.from_numpy(
                            np.transpose(img, (2, 0, 1))).unsqueeze(0).to(device)
                        speed = tele.get("speed", 0.0)
                        accel_z = max(-1.0, min(1.0,
                                                tele.get("accel_z", 0.0) / accel_z_norm))
                        state_t = torch.tensor(
                            [[speed / speed_norm, accel_z, 0.0]],
                            dtype=torch.float32, device=device)
                        lang_now = lang_emb.detach() if lang_emb is not None else None
                        heat = grad_cam.heatmap(img_t, state_t, lang_emb=lang_now)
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
                        frame_ts, frame_bgr = snaps[-1]
                        boxes = detector.detect(frame_bgr)
                        dmap = danger_heatmap(
                            180, 320, boxes, blur=args.danger_blur)
                        dscore = danger_score(boxes, h=180)
                        with state.lock:
                            state.danger_boxes = boxes
                            state.danger_boxes_ts = float(frame_ts)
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
    depth_history = deque(maxlen=12)
    rollout_risk = 0.0
    rollout_t_danger = -1
    v4_brake_on = False
    ood_hot = 0
    ood_score = 0.0
    ood_fired = False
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
                    pred, aux = model(image_t, state_t, action=action_t,
                                      lang_emb=lang_emb, return_aux=True)
                    pred = pred[0].cpu().numpy()

                # ---- P0: PixOOD OOD 评分（hook 已捕获本帧特征，仅 +1~3ms）----
                ood_score = 0.0
                ood_fired = False
                if ood is not None:
                    sc, _cellmap = ood.score_current()
                    if sc is not None:
                        ood_score = float(sc)
                        if sc >= ood.alert_thresh:
                            ood_hot += 1
                        elif sc < ood.warn_thresh:
                            ood_hot = 0
                        ood_fired = ood_hot >= args.pixood_alert_frames

                # ---- 多画面面板数据：辅助头逐帧计算（复用 conv7 特征）----
                if aux_vis is not None and (aux_vis.depth_ready
                                            or aux_vis.drivable_ready):
                    aux_vis.compute()
                    if aux_vis.depth_ready and aux_vis.depth_bgr is not None:
                        depth_history.append((float(t_newest), aux_vis.depth_bgr))
                    with state.lock:
                        state.last_frame_bgr = frames_snapshot[-1][1] \
                            if frames_snapshot else None
                        state.depth_rgb = aux_vis.depth_bgr
                        state.drivable_prob = aux_vis.drivable_prob

                # 航点速度物理一致性修正（安全层与仪表盘共用同一剖面）
                filter_wpspeed_profile(
                    pred, wpspd_base, n_waypoints, speed, wp_arcs,
                    speed_norm=speed_norm)

                wp = pred[2 + n_line_outputs:2 + n_line_outputs + 2 * n_waypoints] * wp_divisor
                lats, fwds = wp[0::2], wp[1::2]
                trajs_m = None
                conf_np = None
                attn_np = None
                try:
                    trajs_m = aux["traj"][0].detach().cpu().numpy() * wp_divisor
                    conf_np = aux["conf"][0].detach().cpu().numpy()
                    if aux["attn"] is not None:
                        attn_np = aux["attn"][0].detach().cpu().numpy().reshape(4, 4)
                except Exception as e:
                    print(f"[V4] 轨迹/注意力解析失败: {e}")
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
                        or float(np.max(np.abs(lats))) > 6.0):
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

                # 前方车辆危险度与单目测距（每帧只加锁取框并反投影一次，兼顾 ThreatGate 与 SR 面板）
                car_risk_name = None
                with state.lock:
                    dscore = state.danger_score
                    boxes_now = list(state.danger_boxes)
                    boxes_ts = float(state.danger_boxes_ts)
                    cam_now = dict(state.cam_calib) if state.cam_calib else cam_calib
                n_cars = len(boxes_now)
                est_vehicles = []
                car_list = []
                if boxes_now:
                    try:
                        est_vehicles = estimate_vehicles(boxes_now, cam_now)
                        car_list = [v.as_dict() for v in est_vehicles]
                    except Exception as e:
                        print(f"[V4] 车辆定位估算失败: {e}")
                with state.lock:
                    state.cars_est = car_list

                # 图像空间车辆危险度：ThreatGate 开启时仅保留极近距硬兜底 (>=0.70)，
                # 避免对邻道车辆重复误刹；关闭 ThreatGate 时保留原两级逻辑。
                if not args.no_car_brake and speed > 2.0:
                    if dscore >= 0.70:
                        throttle = min(throttle, -0.8)
                        car_risk_name = "CAR_EMERGENCY"
                    elif threat_gate is None and dscore >= 0.45:
                        throttle = min(throttle, 0.0)
                        car_risk_name = "CAR_DANGER"

                # ---- P1b + P1-2: 米制威胁闸门（地平面反投影 + 深度头融合）----
                threat_level = "NONE"
                threat_fwd = -1.0
                threat_lat = 0.0
                threat_fwd_depth = -1.0
                threat_fwd_source = "none"
                if threat_gate is not None:
                    invdepth_now = (
                        match_depth_for_timestamp(depth_history, boxes_ts, max_skew_s=0.05)
                        if (aux_vis is not None and aux_vis.depth_ready
                            and not args.no_depth_gate)
                        else None
                    )
                    threat, _nearest = threat_gate.evaluate(
                        boxes_now, cam_now,
                        vehicles=est_vehicles, invdepth=invdepth_now)
                    threat_level = threat["level"]
                    threat_fwd = threat["fwd"]
                    threat_lat = threat["lat"]
                    threat_fwd_depth = threat.get("fwd_depth", -1.0)
                    threat_fwd_source = threat.get("fwd_source", "none")
                    if threat_level == "EMERGENCY":
                        throttle = min(throttle, -0.7)
                    elif threat_level == "SLOW":
                        throttle = min(throttle, 0.15)

                # ---- V4: 安全风险场（候选轨迹选择 + 世界模型 rollout 预判）----
                v4_traj_idx = -1
                v4_traj_risk = 0.0
                v4_traj_steer = 0.0
                v4_risks = None
                v4_intervened = False
                if v4_safety is not None and trajs_m is not None:
                    if v5_planner is not None and v5_actor is not None:
                        v5_planner.submit(
                            aux["fc1"], action_t, trajs_m, conf_np, speed,
                            danger_score=dscore, wp_valid=wp_valid, lang_emb=lang_emb,
                        )
                        v5_plan = v5_planner.get_plan()
                        steer_wanted, throttle, v5_info = v5_actor.apply(
                            steer_wanted, throttle, speed, v5_plan
                        )
                        v4_traj_idx = v5_plan.get("idx", -1)
                        v4_traj_risk = v5_plan.get("risk", 0.0)
                        v4_traj_steer = v5_plan.get("steer_traj", 0.0)
                        v4_intervened = bool(v5_info.get("intervened", False))
                    else:
                        if rollout_worker is not None:
                            rollout_worker.submit(
                                aux["fc1"], action_t, state_t, speed,
                                danger_score=dscore, lang_emb=lang_emb)
                            rollout_risk, rollout_t_danger, _stale = \
                                rollout_worker.get_latest()
                        elif loop_count % max(1, int(round(
                                30.0 / max(1.0, args.v4_rollout_hz)))) == 0:
                            try:
                                rr = v4_safety.rollout_risk(
                                    model, aux["fc1"], action_t, state_t, speed,
                                    traj_scale=wp_divisor, danger_score=dscore,
                                    steps=max(0, args.v4_rollout_steps),
                                    lang_emb=lang_emb)
                                rollout_risk = rr["max_risk"]
                                rollout_t_danger = rr.get("t_danger", -1)
                            except Exception as e:
                                print(f"[V4] rollout 失败: {e}")
                        if v5_corridor_head is not None and hasattr(v4_safety, "score_with_future_corridor"):
                            with torch.no_grad():
                                c_pred, hw_pred = v5_corridor_head(aux["fc1"])
                            sel = v4_safety.score_with_future_corridor(
                                trajs_m, conf_np, speed,
                                corridor_center_m=c_pred[0].detach().cpu().numpy(),
                                corridor_half_w_m=hw_pred[0].detach().cpu().numpy(),
                                danger_score=dscore, rollout_risk=rollout_risk, wp_valid=wp_valid,
                            )
                        else:
                            sel = v4_safety.select_safest(
                                trajs_m, conf_np, speed, danger_score=dscore,
                                rollout_risk=rollout_risk, wp_valid=wp_valid)
                        v4_traj_idx = sel["idx"]
                        v4_traj_risk = sel["risk"]
                        v4_traj_steer = sel["steer_traj"]
                        v4_risks = sel.get("risks")
                        risk_now = max(v4_traj_risk, rollout_risk)
                        if speed <= args.v4_min_brake_speed:
                            v4_brake_on = False
                        elif risk_now >= args.v4_brake_threshold:
                            v4_brake_on = True
                        elif risk_now < args.v4_brake_threshold - args.v4_brake_hysteresis:
                            v4_brake_on = False
                        if v4_brake_on:
                            # 时间加权刹车：危险越早（t_danger 越小）刹车越强；
                            # 由 rollout 预判的危险在远期（t_danger 大）时用轻刹提前减速。
                            brake_strength = -0.35
                            if rollout_t_danger >= 0:
                                w = 1.0 / (rollout_t_danger + 1.0)  # 1 -> 0
                                # t_danger=0 用强刹 -0.7，远期用轻刹 -0.2
                                brake_strength = -float(np.clip(0.7 * w, 0.2, 0.7))
                            throttle = min(throttle, brake_strength)
                            v4_intervened = True
                        elif args.v4_steer_blend > 0:
                            # 轨迹转向作为"约束"而非"替换"：仅当模型转向与最安全轨迹
                            # 方向相反（符号冲突）且风险偏高时，把模型转向朝轨迹方向限幅。
                            # 与旧版"混合"不同：最安全轨迹若接近直行（steer≈0）则不动，
                            # 从而避免"选最直"把转向拽回 0 造成弯道偏航。
                            s_traj = v4_traj_steer
                            s_model = steer_wanted
                            if (s_traj * s_model < 0.0
                                    and abs(s_traj) > 0.05
                                    and v4_traj_risk > 0.5):
                                lim = args.v4_steer_blend * abs(s_traj)
                                steer_wanted = float(np.clip(s_model, -lim, lim))

                # ---- P0: PixOOD 告警联动（收油减速 + 持续异常自动退出接管）----
                if ood_fired:
                    if ood_hot >= args.pixood_disable_frames:
                        with state.lock:
                            was_on = state.enabled
                            if was_on:
                                state.enabled = False
                                enabled = False
                        if was_on:
                            gamepad.reset()
                            gamepad.update()
                            print(f"\n[PixOOD] 持续分布外 ({ood_hot} 帧, "
                                  f"score={ood_score:.2f}) -> 自动退出 AI 接管，交还人类")
                            ood_hot = 0
                    throttle = min(throttle, 0.0)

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
                    safety_reasons = list(pres.safety_reasons)
                    steer_gain_v = pres.steer_gain
                    throttle_gain_v = pres.throttle_gain
                    pipeline_ms = round(pres.latency_ms, 3)
                active_levels = []
                if car_risk_name is not None:
                    active_levels.append(car_risk_name)
                    safety_reasons.append(f"car_danger={dscore:.2f}")
                if v4_intervened:
                    active_levels.append("V4_RISK")
                    safety_reasons.append(
                        f"v4_risk={v4_traj_risk:.2f} rollout={rollout_risk:.2f}")
                if ood_fired:
                    active_levels.append("OOD_ALERT")
                    safety_reasons.append(f"ood_score={ood_score:.2f}")
                if threat_level in ("EMERGENCY", "SLOW"):
                    active_levels.append(f"THREAT_{threat_level}")
                    safety_reasons.append(
                        f"threat_fwd={threat_fwd:.1f}m lat={threat_lat:.1f}m")
                safety_level_name = resolve_safety_level(
                    safety_level_name, active_levels)
                blue_pts = detect_blue_line(frames_snapshot[-1][1]) if args.overlay else None
                with state.lock:
                    state.blue_line = blue_pts
                    state.ood_score = ood_score
                    state.ood_alert = ood_fired
                    state.risk_color = resolve_risk_color(
                        safety_level_name,
                        pres.safety_level if pipeline is not None else 0)
                    state.overlay_trajs = trajs_m
                    state.overlay_traj_idx = v4_traj_idx
                    state.traj_risk = v4_traj_risk
                    state.rollout_risk = rollout_risk
                    state.v4_attn_heat = attn_np

                if broadcaster is not None:
                    # 3D 可视化用：K 条候选轨迹（含置信度软概率与安全风险）。
                    # 通过广播接口暴露给外部可视化程序，驾驶逻辑本身不读它。
                    cand_list = []
                    if trajs_m is not None:
                        try:
                            _conf = np.asarray(conf_np, dtype=np.float64).reshape(-1)
                            # 置信度是 logits（训练用 cross_entropy），
                            # 转成 softmax 才是可展示的概率
                            if _conf.size:
                                _e = np.exp(_conf - np.max(_conf))
                                _prob = _e / max(float(_e.sum()), 1e-9)
                            else:
                                _prob = np.zeros(0)
                            _risks = (np.asarray(v4_risks, dtype=np.float64)
                                      if v4_risks is not None else None)
                            for _i, _traj in enumerate(np.asarray(trajs_m)):
                                _pts = [[round(float(_p[0]), 2), round(float(_p[1]), 2)]
                                        for _p in np.asarray(_traj)
                                        if np.isfinite(_p[0]) and np.isfinite(_p[1])]
                                if len(_pts) < 2:
                                    continue
                                cand_list.append({
                                    "points": _pts,
                                    "conf": round(float(_prob[_i]), 4)
                                    if _i < len(_prob) else 0.0,
                                    "risk": round(float(_risks[_i]), 3)
                                    if _risks is not None and _i < len(_risks) else -1.0,
                                })
                        except Exception as e:
                            print(f"[V4] 候选轨迹广播失败: {e}")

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
                        "traj_idx": v4_traj_idx,
                        "traj_risk": round(v4_traj_risk, 3),
                        "rollout_risk": round(rollout_risk, 3),
                        "traj_steer": round(v4_traj_steer, 3),
                        "candidates": cand_list,
                        "cars_est": car_list,
                        "panels": enabled_panels,
                        "ood_score": round(ood_score, 3),
                        "ood_alert": bool(ood_fired),
                        "threat_fwd": round(threat_fwd, 2),
                        "threat_lat": round(threat_lat, 2),
                        "threat_level": threat_level,
                        "threat_fwd_depth": round(threat_fwd_depth, 2),
                        "threat_fwd_source": threat_fwd_source,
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
                        f" v4={v4_traj_risk:.2f}/{rollout_risk:.2f}"
                        f" ood={ood_score:.2f}"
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
        if v5_planner is not None:
            v5_planner.stop(timeout=2.0)
        if rollout_worker is not None:
            rollout_worker.stop(timeout=2.0)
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
