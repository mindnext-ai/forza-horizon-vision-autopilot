# -*- coding: utf-8 -*-
"""FH6 VisionAI 实时仪表盘服务器。

功能:
  1. 在 8777 端口提供 HTTP 服务, 浏览器访问 dashboard.html
  2. SSE (Server-Sent Events) 推送实时遥测 + 模型推理 + 管线数据
  3. 支持 Demo 模式 (无游戏时生成模拟数据)
  4. 可接收 FH4 UDP 遥测 (端口 5606) 的真实数据
  5. 可被 driving_pipeline 注入推理结果

用法:
  # 独立运行 (Demo 模式, 无需游戏)
  python dashboard_server.py

  # 接收真实遥测
  python dashboard_server.py --telemetry

  # 自定义端口
  python dashboard_server.py --port 9000

  # 被推理脚本调用 (作为模块):
  from dashboard_server import DataBridge, run_server_thread
  bridge = DataBridge()
  run_server_thread(bridge, port=8777)
  # 在推理循环中:
  bridge.update(telemetry=t_dict, model=m_dict, pipeline=p_dict)
"""

import argparse
import json
import math
import os
import random
import struct
import socket
import threading
import time
import http.server
import socketserver
from collections import deque
from typing import Optional, Dict, Any


# ============================================================
# 遥测数据包格式 (与 collect_data.py 一致)
# ============================================================
TELEMETRY_FIELDS = [
    ("IsRaceOn", "i"), ("TimestampMS", "I"),
    ("EngineMaxRpm", "f"), ("EngineIdleRpm", "f"), ("CurrentEngineRpm", "f"),
    ("AccelerationX", "f"), ("AccelerationY", "f"), ("AccelerationZ", "f"),
    ("VelocityX", "f"), ("VelocityY", "f"), ("VelocityZ", "f"),
    ("AngularVelocityX", "f"), ("AngularVelocityY", "f"), ("AngularVelocityZ", "f"),
    ("Yaw", "f"), ("Pitch", "f"), ("Roll", "f"),
    ("NormalizedSuspensionTravelFrontLeft", "f"), ("NormalizedSuspensionTravelFrontRight", "f"),
    ("NormalizedSuspensionTravelRearLeft", "f"), ("NormalizedSuspensionTravelRearRight", "f"),
    ("TireSlipRatioFrontLeft", "f"), ("TireSlipRatioFrontRight", "f"),
    ("TireSlipRatioRearLeft", "f"), ("TireSlipRatioRearRight", "f"),
    ("WheelRotationSpeedFrontLeft", "f"), ("WheelRotationSpeedFrontRight", "f"),
    ("WheelRotationSpeedRearLeft", "f"), ("WheelRotationSpeedRearRight", "f"),
    ("WheelOnRumbleStripFrontLeft", "i"), ("WheelOnRumbleStripFrontRight", "i"),
    ("WheelOnRumbleStripRearLeft", "i"), ("WheelOnRumbleStripRearRight", "i"),
    ("WheelInPuddleDepthFrontLeft", "f"), ("WheelInPuddleDepthFrontRight", "f"),
    ("WheelInPuddleDepthRearLeft", "f"), ("WheelInPuddleDepthRearRight", "f"),
    ("SurfaceRumbleFrontLeft", "f"), ("SurfaceRumbleFrontRight", "f"),
    ("SurfaceRumbleRearLeft", "f"), ("SurfaceRumbleRearRight", "f"),
    ("TireSlipAngleFrontLeft", "f"), ("TireSlipAngleFrontRight", "f"),
    ("TireSlipAngleRearLeft", "f"), ("TireSlipAngleRearRight", "f"),
    ("TireCombinedSlipFrontLeft", "f"), ("TireCombinedSlipFrontRight", "f"),
    ("TireCombinedSlipRearLeft", "f"), ("TireCombinedSlipRearRight", "f"),
    ("SuspensionTravelMetersFrontLeft", "f"), ("SuspensionTravelMetersFrontRight", "f"),
    ("SuspensionTravelMetersRearLeft", "f"), ("SuspensionTravelMetersRearRight", "f"),
    ("CarOrdinal", "i"), ("CarClass", "i"), ("CarPerformanceIndex", "i"),
    ("DrivetrainType", "i"), ("NumCylinders", "i"),
    ("CarCategory", "I"), ("HorizonUnknown1", "f"), ("HorizonUnknown2", "f"),
    ("PositionX", "f"), ("PositionY", "f"), ("PositionZ", "f"),
    ("Speed", "f"), ("Power", "f"), ("Torque", "f"),
    ("TireTempFrontLeft", "f"), ("TireTempFrontRight", "f"),
    ("TireTempRearLeft", "f"), ("TireTempRearRight", "f"),
    ("Boost", "f"), ("Fuel", "f"), ("DistanceTraveled", "f"),
    ("BestLap", "f"), ("LastLap", "f"), ("CurrentLap", "f"),
    ("CurrentRaceTime", "f"), ("LapNumber", "H"), ("RacePosition", "B"),
    ("Accel", "B"), ("Brake", "B"), ("Clutch", "B"), ("HandBrake", "B"),
    ("Gear", "B"), ("Steer", "b"),
    ("NormalizedDrivingLine", "b"), ("NormalizedAIBrakeDifference", "b"),
]

TELEMETRY_FORMAT = "<" + "".join(fmt for _, fmt in TELEMETRY_FIELDS) + "x"
TELEMETRY_SIZE_324 = struct.calcsize(TELEMETRY_FORMAT)
TELEMETRY_SIZE_323 = TELEMETRY_SIZE_324 - 1


def parse_telemetry(data: bytes) -> Optional[dict]:
    """解析 FH4 遥测数据包 (323 或 324 字节)。"""
    size = len(data)
    if size == TELEMETRY_SIZE_323:
        data = data + b"\x00"
    elif size != TELEMETRY_SIZE_324:
        return None
    try:
        values = struct.unpack(TELEMETRY_FORMAT, data)
        return dict(zip([name for name, _ in TELEMETRY_FIELDS], values))
    except struct.error:
        return None


def normalize_telemetry(t: dict) -> dict:
    """将原始遥测字段归一化为 UI 所需格式。"""
    return {
        "speed": t.get("Speed", 0.0),
        "gear": int(t.get("Gear", 0)),
        "rpm": t.get("CurrentEngineRpm", 0.0),
        "steer": t.get("Steer", 0) / 127.0,
        "norm_line": t.get("NormalizedDrivingLine", 0) / 127.0,
        "accel": t.get("Accel", 0) / 255.0,
        "brake": t.get("Brake", 0) / 255.0,
        "hand_brake": t.get("HandBrake", 0) / 255.0,
        "clutch": t.get("Clutch", 0) / 255.0,
        "lap": int(t.get("LapNumber", 0)),
        "race_position": int(t.get("RacePosition", 0)),
        "accel_x": t.get("AccelerationX", 0.0),
        "accel_y": t.get("AccelerationY", 0.0),
        "accel_z": t.get("AccelerationZ", 0.0),
        "vel_x": t.get("VelocityX", 0.0),
        "vel_y": t.get("VelocityY", 0.0),
        "vel_z": t.get("VelocityZ", 0.0),
        "yaw": math.degrees(t.get("Yaw", 0.0)),
        "pitch": math.degrees(t.get("Pitch", 0.0)),
        "roll": math.degrees(t.get("Roll", 0.0)),
        "wheel_speed_fl": t.get("WheelRotationSpeedFrontLeft", 0.0),
        "wheel_speed_fr": t.get("WheelRotationSpeedFrontRight", 0.0),
        "wheel_speed_rl": t.get("WheelRotationSpeedRearLeft", 0.0),
        "wheel_speed_rr": t.get("WheelRotationSpeedRearRight", 0.0),
        "slip_fl": t.get("TireSlipRatioFrontLeft", 0.0),
        "slip_fr": t.get("TireSlipRatioFrontRight", 0.0),
        "slip_rl": t.get("TireSlipRatioRearLeft", 0.0),
        "slip_rr": t.get("TireSlipRatioRearRight", 0.0),
        "tire_temp_fl": t.get("TireTempFrontLeft", 0.0),
        "tire_temp_fr": t.get("TireTempFrontRight", 0.0),
        "tire_temp_rl": t.get("TireTempRearLeft", 0.0),
        "tire_temp_rr": t.get("TireTempRearRight", 0.0),
        "fuel": t.get("Fuel", 0.0),
        "boost": t.get("Boost", 0.0),
        "power": t.get("Power", 0.0),
        "torque": t.get("Torque", 0.0),
        "best_lap": t.get("BestLap", 0.0),
        "last_lap": t.get("LastLap", 0.0),
        "current_lap": t.get("CurrentLap", 0.0),
        "is_race_on": int(t.get("IsRaceOn", 0)),
    }


# ============================================================
# 数据桥接器 — 线程安全的实时数据共享
# ============================================================
class DataBridge:
    """线程安全的数据桥接器, 连接遥测源和 SSE 推送。

    数据流:
      遥测源 (UDP/注入) → DataBridge.latest → SSE 推送 → 浏览器
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._telemetry: Optional[dict] = None
        self._model: Optional[dict] = None
        self._pipeline: Optional[dict] = None
        self._stats: Optional[dict] = None
        self._paths: Optional[dict] = None  # VLA 多候选路径 (paths/probs/best/actions)
        self._gpu_util: float = 0.0
        self._last_update: float = 0.0
        self._telemetry_alive: bool = False
        self._pipeline_alive: bool = False

    def update_telemetry(self, telemetry: dict):
        """更新遥测数据 (来自 UDP 或注入)。"""
        with self._lock:
            self._telemetry = telemetry
            self._telemetry_alive = True
            self._last_update = time.time()

    def update_model(self, model: dict):
        """更新模型推理输出。"""
        with self._lock:
            self._model = model

    def update_pipeline(self, pipeline: dict):
        """更新管线处理结果。"""
        with self._lock:
            self._pipeline = pipeline
            self._pipeline_alive = True
            self._last_update = time.time()

    def update_stats(self, stats: dict):
        """更新各模块统计数据。"""
        with self._lock:
            self._stats = stats

    def update_gpu(self, gpu_util: float):
        """更新 GPU 利用率。"""
        with self._lock:
            self._gpu_util = gpu_util

    def update_paths(self, paths: dict):
        """更新 VLA 多候选路径 (理想 VLA 风格)。"""
        with self._lock:
            self._paths = paths

    def update(self, telemetry: Optional[dict] = None,
               model: Optional[dict] = None,
               pipeline: Optional[dict] = None,
               stats: Optional[dict] = None,
               gpu_util: Optional[float] = None):
        """一次性更新所有数据 (便捷方法)。"""
        with self._lock:
            if telemetry is not None:
                self._telemetry = telemetry
                self._telemetry_alive = True
            if model is not None:
                self._model = model
            if pipeline is not None:
                self._pipeline = pipeline
                self._pipeline_alive = True
            if stats is not None:
                self._stats = stats
            if gpu_util is not None:
                self._gpu_util = gpu_util
            self._last_update = time.time()

    def get_snapshot(self) -> dict:
        """获取当前数据的快照 (如果无真实数据, 返回 Demo 数据)。"""
        with self._lock:
            now = time.time()
            # 检查遥测是否超时 (2 秒无更新视为断开)
            tel_alive = self._telemetry_alive and (now - self._last_update < 2.0)

            if tel_alive and self._telemetry is not None:
                return {
                    "telemetry": self._telemetry,
                    "model": self._model or {},
                    "pipeline": self._pipeline or {},
                    "stats": self._stats or {},
                    "gpu_util": self._gpu_util,
                    "paths": self._paths or {},
                    "timestamp": now,
                    "mode": "live",
                }
            else:
                # Demo 模式
                return self._generate_demo_data(now)

    def _generate_demo_data(self, now: float) -> dict:
        """生成模拟驾驶数据 (Demo 模式)。"""
        t = now
        curve = t * 0.3
        steer = math.sin(curve) * 0.4 + math.sin(curve * 2.7) * 0.1
        throttle = 0.45 + math.sin(curve * 0.7) * 0.2 + random.uniform(-0.02, 0.02)
        brake = max(0, -math.sin(curve * 0.7) * 0.3)
        speed_kmh = 80 + math.sin(curve * 0.5) * 50 + random.uniform(-2, 2)
        speed_ms = speed_kmh / 3.6

        # 航点
        waypoints = []
        wp_speeds = []
        for i in range(9):
            dist = 8 + i * 8.5
            lat = math.sin(curve + i * 0.15) * (3 + i * 0.5)
            waypoints.append([lat, dist])
            wp_speeds.append(speed_kmh + math.sin(curve + i * 0.1) * 15)

        base_wheel = speed_ms / 0.34
        slip_base = 0.15 + abs(steer) * 0.3

        return {
            "telemetry": {
                "speed": speed_ms,
                "gear": max(1, min(6, int(speed_kmh / 35) + 1)),
                "rpm": 2000 + (speed_kmh / 200) * 5000 + random.uniform(0, 200),
                "steer": steer + random.uniform(-0.01, 0.01),
                "accel": max(0, min(1, throttle)),
                "brake": max(0, min(1, brake)),
                "hand_brake": 0,
                "clutch": 0,
                "lap": 3,
                "race_position": 2,
                "accel_x": 0, "accel_y": 0, "accel_z": speed_ms * 0.1,
                "vel_x": 0, "vel_y": 0, "vel_z": speed_ms,
                "yaw": t * 10, "pitch": 0, "roll": steer * 5,
                "wheel_speed_fl": base_wheel * (1 + steer * 0.1),
                "wheel_speed_fr": base_wheel * (1 - steer * 0.1),
                "wheel_speed_rl": base_wheel * (1 + steer * 0.05),
                "wheel_speed_rr": base_wheel * (1 - steer * 0.05),
                "slip_fl": slip_base + random.uniform(0, 0.1),
                "slip_fr": slip_base + random.uniform(0, 0.1),
                "slip_rl": slip_base * 0.7 + random.uniform(0, 0.1),
                "slip_rr": slip_base * 0.7 + random.uniform(0, 0.1),
                "tire_temp_fl": 85 + random.uniform(0, 10),
                "tire_temp_fr": 83 + random.uniform(0, 10),
                "tire_temp_rl": 78 + random.uniform(0, 10),
                "tire_temp_rr": 80 + random.uniform(0, 10),
                "fuel": 65, "boost": 0,
                "power": 150 + speed_kmh * 2,
                "torque": 300 + random.uniform(0, 50),
                "best_lap": 78.5, "last_lap": 82.3, "current_lap": 45.2,
                "is_race_on": 1,
            },
            "model": {
                "raw_steer": steer + random.uniform(-0.015, 0.015),
                "raw_throttle": throttle + random.uniform(-0.015, 0.015),
                "waypoints": waypoints,
                "waypoint_speeds": wp_speeds,
                "slip_pred": [slip_base, slip_base * 1.2, slip_base * 1.5,
                              slip_base * 0.8, slip_base, slip_base * 1.3],
                "line_offset": [0.05, 0.08, 0.12],
            },
            "pipeline": {
                "steer": steer,
                "throttle": throttle,
                "refined_steer": steer,
                "refined_throttle": throttle,
                "gain_adjusted_steer": steer * 0.85,
                "gain_adjusted_throttle": throttle,
                "safe_steer": steer * 0.85,
                "safe_throttle": throttle,
                "compensated_steer": steer * 0.85,
                "compensated_throttle": throttle,
                "estimated_speed": speed_ms,
                "steer_map_ratio": 0.92,
                "safety_level": "NONE",
                "safety_reasons": [],
                "latency_ms": 4.2 + random.uniform(0, 1),
                "step_latencies": {
                    "state_est": 0.08, "diffusion": 2.5, "steer_map": 0.02,
                    "speed_gain": 0.01, "safety": 0.5, "smoother": 0.8,
                    "latency_comp": 0.05,
                },
            },
            "stats": {
                "safety": {"total_checks": 1500, "interventions": 23,
                           "emergencies": 0, "intervention_rate": 0.015},
                "speed_adaptive_gain": {"current_gain": {"steer": 0.65, "throttle": 0.90}},
                "state_estimator": {"estimated_speed": speed_ms, "outlier_rate": 0.02},
                "latency_compensation": {"compensation_rate": 0.12, "delay_ms": 45},
                "steer_map_learner": {"steer_ratio": 0.92, "is_active": True},
            },
            "gpu_util": 78 + random.uniform(0, 8),
            "timestamp": now,
            "mode": "demo",
        }


# ============================================================
# UDP 遥测监听线程
# ============================================================
class TelemetryListener:
    """监听 FH4 UDP 遥测数据 (端口 5606), 解析后推送到 DataBridge。"""

    def __init__(self, bridge: DataBridge, ip: str = "0.0.0.0", port: int = 5606):
        self.bridge = bridge
        self.ip = ip
        self.port = port
        self._sock: Optional[socket.socket] = None
        self._thread: Optional[threading.Thread] = None
        self._running = False

    def start(self):
        """启动 UDP 监听线程。"""
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            self._sock.bind((self.ip, self.port))
        except OSError as e:
            print(f"[遥测] 无法绑定 {self.ip}:{self.port}: {e}")
            print("[遥测] 可能端口已被 collect_data.py 占用, 请先关闭采集脚本")
            return False

        self._sock.settimeout(1.0)
        self._running = True
        self._thread = threading.Thread(target=self._listen_loop, daemon=True)
        self._thread.start()
        print(f"[遥测] 监听 {self.ip}:{self.port} ...")
        return True

    def stop(self):
        self._running = False
        if self._sock:
            self._sock.close()

    def _listen_loop(self):
        while self._running:
            try:
                data, addr = self._sock.recvfrom(1024)
                t = parse_telemetry(data)
                if t is not None:
                    normalized = normalize_telemetry(t)
                    self.bridge.update_telemetry(normalized)
            except socket.timeout:
                continue
            except OSError:
                break


# ============================================================
# HTTP 请求处理器 — 提供 HTML + SSE
# ============================================================
class DashboardHandler(http.server.BaseHTTPRequestHandler):
    """HTTP 请求处理器: 服务 HTML 页面和 SSE 数据流。"""

    bridge: DataBridge = None  # 类变量, 由 run_server 设置

    def log_message(self, format, *args):
        # 静默日志 (除非调试)
        pass

    def do_GET(self):
        if self.path == "/" or self.path == "/dashboard.html":
            self._serve_html()
        elif self.path == "/api/stream":
            self._serve_sse()
        elif self.path == "/api/snapshot":
            self._serve_snapshot()
        else:
            self.send_error(404)

    def _serve_html(self):
        """返回 dashboard.html。"""
        html_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 "dashboard.html")
        if not os.path.isfile(html_path):
            self.send_error(404, "dashboard.html not found")
            return

        with open(html_path, "r", encoding="utf-8") as f:
            content = f.read()

        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(content.encode("utf-8"))))
        self.end_headers()
        self.wfile.write(content.encode("utf-8"))

    def _serve_sse(self):
        """SSE 端点 — 持续推送 JSON 数据。"""
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()

        try:
            while True:
                snapshot = self.bridge.get_snapshot()
                json_str = json.dumps(snapshot, ensure_ascii=False, default=str)
                self.wfile.write(f"data: {json_str}\n\n".encode("utf-8"))
                self.wfile.flush()
                time.sleep(1.0 / 30.0)  # 30 FPS 推送
        except (BrokenPipeError, ConnectionResetError):
            pass  # 客户端断开
        except Exception:
            pass

    def _serve_snapshot(self):
        """单次 JSON 快照 (供 AJAX 调用)。"""
        snapshot = self.bridge.get_snapshot()
        json_str = json.dumps(snapshot, ensure_ascii=False, default=str)
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(json_str.encode("utf-8"))


class ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    """多线程 HTTP 服务器, 支持多个 SSE 连接。"""
    daemon_threads = True
    allow_reuse_address = True


# ============================================================
# 服务器启动
# ============================================================
def run_server(bridge: DataBridge, port: int = 8777, host: str = "0.0.0.0"):
    """启动仪表盘服务器 (阻塞)。"""
    DashboardHandler.bridge = bridge
    server = ThreadingHTTPServer((host, port), DashboardHandler)
    print(f"[仪表盘] 服务器启动: http://127.0.0.1:{port}/")
    print(f"[仪表盘] SSE 端点:   http://127.0.0.1:{port}/api/stream")
    print(f"[仪表盘] 按 Ctrl+C 停止")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[仪表盘] 服务器停止")
        server.shutdown()


def run_server_thread(bridge: DataBridge, port: int = 8777,
                      host: str = "0.0.0.0") -> threading.Thread:
    """在后台线程启动服务器 (非阻塞, 供推理脚本调用)。"""
    def _run():
        run_server(bridge, port, host)

    t = threading.Thread(target=_run, daemon=True)
    t.start()
    return t


# ============================================================
# 模型输出解析 — 从 pred 数组提取 UI 所需数据
# ============================================================
def parse_model_output(pred, state_dict: Optional[dict] = None) -> dict:
    """将模型推理输出 pred 数组解析为 UI 所需格式。

    Args:
        pred: numpy 数组或列表, 40 维模型输出
        state_dict: 可选的状态字典 (含 n_line_outputs, n_waypoints 等)

    Returns:
        dict: { raw_steer, raw_throttle, waypoints, waypoint_speeds,
                slip_pred, line_offset }
    """
    state_dict = state_dict or {}
    n_line = state_dict.get("n_line_outputs", 3)
    n_wp = state_dict.get("n_waypoints", 9)
    n_slip = state_dict.get("n_slip_outputs", 6)

    wp_base = 2 + n_line          # 5
    wpspd_base = 2 + n_line + 2 * n_wp  # 23
    slip_base = wpspd_base + n_wp       # 32
    ctrl_base = slip_base + n_slip      # 38

    pred = list(pred) if not isinstance(pred, list) else pred

    raw_steer = float(pred[ctrl_base]) if len(pred) > ctrl_base else 0.0
    raw_throttle = float(pred[ctrl_base + 1]) if len(pred) > ctrl_base + 1 else 0.0

    # 航点: [lat, fwd] × n_wp
    waypoints = []
    for i in range(n_wp):
        idx = wp_base + i * 2
        if idx + 1 < len(pred):
            waypoints.append([float(pred[idx]), float(pred[idx + 1])])

    # 航点速度 (归一化 → km/h)
    waypoint_speeds = []
    for i in range(n_wp):
        idx = wpspd_base + i
        if idx < len(pred):
            waypoint_speeds.append(float(pred[idx]) * 100.0)

    # 滑移预测 (归一化 → 实际值)
    slip_pred = []
    for i in range(n_slip):
        idx = slip_base + i
        if idx < len(pred):
            slip_pred.append(float(pred[idx]) * 2.0)

    # 车道线偏移
    line_offset = [float(pred[i]) for i in range(2, 2 + n_line) if i < len(pred)]

    return {
        "raw_steer": raw_steer,
        "raw_throttle": raw_throttle,
        "waypoints": waypoints,
        "waypoint_speeds": waypoint_speeds,
        "slip_pred": slip_pred,
        "line_offset": line_offset,
    }


def parse_pipeline_result(result) -> dict:
    """将 PipelineResult 转换为 UI 所需的 JSON 格式。

    Args:
        result: DrivingPipeline.PipelineResult 对象

    Returns:
        dict: { steer, throttle, raw_steer, ..., latency_ms, step_latencies }
    """
    return {
        "steer": result.steer,
        "throttle": result.throttle,
        "raw_steer": result.raw_steer,
        "raw_throttle": result.raw_throttle,
        "refined_steer": result.refined_steer,
        "refined_throttle": result.refined_throttle,
        "gain_adjusted_steer": result.gain_adjusted_steer,
        "gain_adjusted_throttle": result.gain_adjusted_throttle,
        "safe_steer": result.safe_steer,
        "safe_throttle": result.safe_throttle,
        "compensated_steer": result.compensated_steer,
        "compensated_throttle": result.compensated_throttle,
        "estimated_speed": result.estimated_speed,
        "steer_map_ratio": result.steer_map_ratio,
        "safety_level": result.safety_level.name if hasattr(result.safety_level, 'name') else str(result.safety_level),
        "safety_reasons": result.safety_reasons,
        "latency_ms": result.latency_ms,
        "step_latencies": result.step_latencies,
    }


def parse_pipeline_stats(stats: dict) -> dict:
    """将 pipeline.get_stats() 的输出转换为 UI 格式。"""
    result = {}
    for key, val in stats.items():
        if isinstance(val, dict):
            result[key] = val
        elif hasattr(val, '__dict__'):
            result[key] = val.__dict__
        else:
            result[key] = str(val)
    return result


# ============================================================
# GPU 利用率监控 (可选, 需要 nvidia-ml-py3 或 pynvml)
# ============================================================
def get_gpu_util() -> float:
    """获取 GPU 利用率 (如果可用)。"""
    try:
        import pynvml
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        util = pynvml.nvmlDeviceGetUtilizationRates(handle)
        return float(util.gpu)
    except Exception:
        return 0.0


# ============================================================
# 主入口
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="FH6 VisionAI 实时仪表盘服务器")
    parser.add_argument("--port", type=int, default=8777, help="HTTP 端口 (默认 8777)")
    parser.add_argument("--host", default="0.0.0.0", help="监听地址")
    parser.add_argument("--telemetry", action="store_true",
                        help="监听 FH4 UDP 遥测 (端口 5606)")
    parser.add_argument("--telemetry-ip", default="0.0.0.0")
    parser.add_argument("--telemetry-port", type=int, default=5606)
    parser.add_argument("--gpu", action="store_true",
                        help="监控 GPU 利用率")
    args = parser.parse_args()

    bridge = DataBridge()

    # 启动遥测监听 (可选)
    if args.telemetry:
        listener = TelemetryListener(bridge, args.telemetry_ip, args.telemetry_port)
        listener.start()

    # GPU 监控线程 (可选)
    if args.gpu:
        def _gpu_monitor():
            while True:
                bridge.update_gpu(get_gpu_util())
                time.sleep(2.0)
        threading.Thread(target=_gpu_monitor, daemon=True).start()

    # 启动服务器
    run_server(bridge, port=args.port, host=args.host)


if __name__ == "__main__":
    main()
