# -*- coding: utf-8 -*-
"""实时驾驶: 画面 + 遥测 -> 模型 ctrl 头 -> 虚拟 Xbox 手柄。

依赖: ViGEmBus、Data Out 遥测、转向标定(可选)。

快捷键: F9 切换 AI 接管; F2~F8 overlay 相机(需 --overlay); Ctrl+C 退出。

用法:
    python drive.py --model-dir ../data/models --broadcast --overlay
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
from ctypes import wintypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import keyboard
import numpy as np
import torch
import vgamepad as vg
from windows_capture import Frame, InternalCaptureControl, WindowsCapture

from model import DrivingNet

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
    p = argparse.ArgumentParser(description="模型实时驾驶")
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
    return p.parse_args()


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
                 cam_fov_deg, save_path=None):
        self.window_name = window_name
        self.state = state
        self.h, self.back = cam_height, cam_back
        self.pitch_deg, self.fov_deg = cam_pitch_deg, cam_fov_deg
        self.save_path = save_path
        if save_path and os.path.exists(save_path):
            with open(save_path, "r", encoding="utf-8") as f:
                saved = json.load(f)
            self.h = saved.get("cam_height", self.h)
            self.back = saved.get("cam_back", self.back)
            self.pitch_deg = saved.get("cam_pitch_deg", self.pitch_deg)
            self.fov_deg = saved.get("cam_fov_deg", self.fov_deg)
        keyboard.add_hotkey("f2", lambda: self._adj("pitch_deg", -0.5))
        keyboard.add_hotkey("f3", lambda: self._adj("pitch_deg", +0.5))
        keyboard.add_hotkey("f4", lambda: self._adj("h", -0.3))
        keyboard.add_hotkey("f5", lambda: self._adj("h", +0.3))
        keyboard.add_hotkey("f6", lambda: self._adj("fov_deg", -2.0))
        keyboard.add_hotkey("f7", lambda: self._adj("fov_deg", +2.0))
        keyboard.add_hotkey("f8", self._save)
        threading.Thread(target=self._run, daemon=True).start()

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
        import tkinter as tk

        root = tk.Tk()
        root.overrideredirect(True)
        root.attributes("-topmost", True)
        root.attributes("-transparentcolor", "black")
        canvas = tk.Canvas(root, bg="black", highlightthickness=0)
        canvas.pack(fill="both", expand=True)

        user32 = ctypes.windll.user32
        root.update_idletasks()
        hwnd_tk = user32.GetParent(root.winfo_id()) or root.winfo_id()
        style = user32.GetWindowLongW(hwnd_tk, -20)
        user32.SetWindowLongW(hwnd_tk, -20, style | 0x80000 | 0x20 | 0x80 | 0x8000000)

        def tick():
            hwnd = _find_game_hwnd(self.window_name)
            rect = _game_client_rect(hwnd) if hwnd else None
            canvas.delete("all")
            if rect is None:
                root.geometry("1x1+0+0")
            else:
                x, y, w, hgt = rect
                root.geometry(f"{w}x{hgt}+{x}+{y}")
                with self.state.lock:
                    wps = self.state.overlay_wps
                if wps:
                    px = self._project([(0.0, 0.0)] + list(wps), w, hgt)
                    if len(px) >= 2:
                        flat = [c for p in px for c in p]
                        canvas.create_line(*flat, fill="#00ff55", width=4, smooth=True)
                    for u, v in px[1:]:
                        canvas.create_oval(u - 5, v - 5, u + 5, v + 5, outline="#00ff55", width=2)
            root.after(33, tick)

        root.after(33, tick)
        root.mainloop()


def main():
    args = parse_args()

    with open(os.path.join(args.model_dir, "meta.json"), "r", encoding="utf-8") as f:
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
    if not meta.get("has_ctrl_head"):
        print("错误: 需要带 ctrl 头的模型")
        sys.exit(1)
    wpspd_base = 2 + n_line_outputs + 2 * n_waypoints
    slip_base = wpspd_base + n_waypoints
    ctrl_base = slip_base + n_slip_outputs

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DrivingNet(
        n_line_outputs=n_line_outputs, frame_stack=frame_stack,
        n_waypoints=n_waypoints, n_slip_outputs=n_slip_outputs).to(device)
    if args.model_file:
        ckpt_path = os.path.join(args.model_dir, args.model_file)
    else:
        import glob
        import re
        cands = glob.glob(os.path.join(args.model_dir, "model_*.pt"))
        if not cands:
            print(f"错误: {args.model_dir} 无 model_*.pt")
            sys.exit(1)
        ckpt_path = max(cands, key=lambda p: int(re.search(r"model_(\d+)\.pt$", p).group(1)))
    print(f"加载: {ckpt_path}")
    sd = torch.load(ckpt_path, map_location=device, weights_only=True)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if any(k.startswith("line_to_steer") for k in missing):
        model.ctrl_line_scale = 1.0
        import torch.nn as nn
        nn.init.zeros_(model.line_to_steer.weight)
        nn.init.zeros_(model.line_to_steer.bias)
    model.eval()
    print(f"设备: {device}")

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
            args.cam_pitch_deg, args.cam_fov_deg, save_path=args.cam_save)
        print("轨迹蒙版已开启")

    def toggle_enabled():
        with state.lock:
            state.enabled = not state.enabled
            status = "开启" if state.enabled else "关闭"
        if not state.enabled:
            gamepad.reset()
            gamepad.update()
        print(f"\n>>> AI 接管: {status}")

    keyboard.add_hotkey(args.toggle_key, toggle_enabled)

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

    min_interval = 1.0 / args.control_hz
    loop_count = 0
    prev_throttle = 0.0
    prev_steer = 0.0
    was_enabled = False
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
                    pred = model(image_t, state_t, action=action_t)[0].cpu().numpy()

                wp = pred[2 + n_line_outputs:2 + n_line_outputs + 2 * n_waypoints] * wp_divisor
                lats, fwds = wp[0::2], wp[1::2]
                with state.lock:
                    state.overlay_wps = [
                        (float(lats[i]), float(fwds[i])) for i in range(n_waypoints)]
                slip_pred = pred[slip_base:slip_base + n_slip_outputs] * slip_divisor
                slip_pred_max = float(slip_pred.max())
                steer_ctrl = float(pred[ctrl_base])
                throttle_ctrl = float(pred[ctrl_base + 1])

                steer_wanted = max(-1.0, min(1.0, steer_ctrl))
                steer_cmd = steer_calib.apply(steer_wanted) if steer_calib else steer_wanted
                throttle = max(-1.0, min(1.0, throttle_ctrl))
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
                        f"slip={slip_pred_max:.2f}")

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
        keyboard.unhook_all()
        if broadcaster is not None:
            broadcaster.close()
        print("\n已退出")


if __name__ == "__main__":
    sys.exit(main())
