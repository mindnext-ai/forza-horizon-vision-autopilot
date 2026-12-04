#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""drive.py: Forza Horizon 4 实时自动驾驶主循环 (V2 闭环版)。

数据流:
  FH4 UDP 遥测 (默认 5606) + 窗口画面捕获 (windows-capture)
      → 状态向量 + 3 帧堆叠图像 → DrivingNetV2 推理 (CBAM + VLA)
      → DrivingPipeline (状态估计 / 扩散优化 / 转向学习 / 速度增益 /
                         安全检查 / 轨迹平滑 / 延迟补偿)
      → vgamepad 虚拟手柄 → 游戏

依赖 (one-click-packages/setup.bat 已安装):
  torch torchvision open_clip_torch opencv-python numpy pandas
  windows-capture vgamepad keyboard

用法:
  python drive.py --window-name "极限竞速：地平线 4" --model-dir ../data/models/run_v2

热键:
  F9           开关 AI 控制 (默认开关键, 可用 --toggle-key 修改)
  F10 / F11 / F12   切换语言指令 (竞速线 / 安全驾驶 / 超车)
  Ctrl+C       退出 (自动松开虚拟手柄)
"""

import argparse
import json
import os
import socket
import threading
import time
from collections import deque

import cv2
import numpy as np
import torch

from collect_data import ScreenCaptureProcess, parse_telemetry
from drive_v2 import CommandManager, inference_v2, load_model_v2, parse_args_v2
from driving_pipeline import DrivingPipeline, PipelineConfig

# ---- 与训练一致的常量 (train_v2.py) ----
IMG_WIDTH, IMG_HEIGHT = 320, 180
VIDEO_FPS = 60.0
FRAME_STACK = 3
FRAME_STRIDE_S = 0.1
SPEED_NORM_DIVISOR = 100.0
ACCEL_Z_NORM_DIVISOR = 20.0
STATE_DIM = 3


def load_meta(model_dir):
    """读取训练时保存的 meta.json (输出头尺寸等), 缺失时用默认值。"""
    path = os.path.join(model_dir, "meta.json")
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {}


def _build_curve(points):
    """points: [[cmd, steer], ...] -> (steer_axis, cmd_axis) 单调曲线。"""
    pts = sorted((max(0.0, s), c) for c, s in points)
    steer_arr, cmd_arr = [], []
    for s, c in pts:
        if steer_arr and s <= steer_arr[-1] + 1e-6:
            cmd_arr[-1] = max(cmd_arr[-1], c) if s < 1e-6 else min(cmd_arr[-1], c)
            continue
        steer_arr.append(s)
        cmd_arr.append(c)
    return np.asarray(steer_arr, dtype=np.float64), np.asarray(cmd_arr, dtype=np.float64)


def load_steer_calib(path):
    """加载转向标定 (可选), 兼容两种格式:
       - {"speed_grid": [...], "ratio": [...]}: 按速度缩放 steer (V2 格式)
       - {"points_pos": [[cmd, steer], ...], "points_neg": [...]}: 原版响应曲线
    """
    if not path or not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        if "speed_grid" in d and "ratio" in d:
            grid = np.asarray(d["speed_grid"], dtype=np.float64)
            ratio = np.asarray(d["ratio"], dtype=np.float64)
            if grid.shape == ratio.shape and len(grid) >= 2:
                return {"mode": "ratio", "grid": grid, "ratio": ratio}
        if "points_pos" in d and "points_neg" in d:
            pos = _build_curve(d["points_pos"])
            neg = _build_curve([[-c, -s] for c, s in d["points_neg"]])
            return {"mode": "curve", "pos": pos, "neg": neg}
    except Exception as e:
        print(f"[标定] {os.path.basename(path)} 解析失败, 忽略: {e}")
    return None


def apply_steer_calib(steer, speed, calib):
    if calib is None:
        return steer
    if calib["mode"] == "ratio":
        rho = float(np.interp(speed, calib["grid"], calib["ratio"]))
        return float(np.clip(steer * rho, -1.0, 1.0))
    if abs(steer) < 1e-3:
        return 0.0
    axis, cmd = calib["pos"] if steer > 0 else calib["neg"]
    out = float(np.interp(abs(steer), axis, cmd))
    return float(np.clip(out if steer > 0 else -out, -1.0, 1.0))


def apply_blue_line_rule(steer, norm_line, speed, gain=0.25, sign=1.0):
    """沿蓝色引导线规则: norm_line>0 表示引导线在车右侧 -> 向右修正。
    死区 0.05 防抖; 低速(起步/停车)削弱; tanh 压缩大偏移; 输出限幅 [-1,1]。
    """
    if abs(norm_line) < 0.05:
        return float(np.clip(steer, -1.0, 1.0))
    w = 0.3 if speed < 5.0 else 1.0
    bias = gain * w * sign * float(np.tanh(norm_line * 2.0))
    return float(np.clip(steer + bias, -1.0, 1.0))


class FrameStacker:
    """按训练一致的顺序堆叠最近 3 帧 (旧→新), 帧间隔约 0.1s。"""

    def __init__(self, stack=FRAME_STACK, stride_s=FRAME_STRIDE_S):
        self.stack = stack
        self.stride = stride_s
        self._history = deque(maxlen=64)

    def add(self, img, ts):
        self._history.append((ts, img))

    def _nearest(self, target_ts, exclude_ts):
        best = None
        for ts, img in self._history:
            if ts == exclude_ts:
                continue
            if best is None or abs(ts - target_ts) < abs(best[0] - target_ts):
                best = (ts, img)
        return best

    def build(self, ts_now):
        """返回 (H, W, 3*stack) 的堆叠帧, 无可用帧时返回 None。"""
        if not self._history:
            return None
        cur = None
        for ts, img in reversed(self._history):
            if ts <= ts_now:
                cur = (ts, img)
                break
        if cur is None:
            cur = self._history[-1]
        frames = [cur[1]]
        target = cur[0]
        for _ in range(1, self.stack):
            target -= self.stride
            prev = self._nearest(target, cur[0])
            if prev is None:
                prev = cur
            frames.append(prev[1])
        frames.reverse()  # [最旧 ... 最新]
        return np.concatenate(frames, axis=2)


class GamepadController:
    """vgamepad 虚拟手柄: 左摇杆转向, RT=油门, LT=制动。"""

    def __init__(self):
        import vgamepad as vg
        self.vg = vg
        self.pad = vg.VX360Gamepad()

    def send(self, steer, throttle):
        pad = self.pad
        steer = float(np.clip(steer, -1.0, 1.0))
        throttle = float(np.clip(throttle, -1.0, 1.0))
        pad.left_joystick_float(x_value_float=steer, y_value_float=0.0)
        if throttle >= 0:
            pad.right_trigger_float(value_float=throttle)
            pad.left_trigger_float(value_float=0.0)
        else:
            pad.right_trigger_float(value_float=0.0)
            pad.left_trigger_float(value_float=-throttle)
        pad.update()

    def release(self):
        pad = self.pad
        pad.left_joystick_float(x_value_float=0.0, y_value_float=0.0)
        pad.right_trigger_float(value_float=0.0)
        pad.left_trigger_float(value_float=0.0)
        pad.update()


def low_speed_adjust(steer, throttle, speed, args):
    """低速柔和化: 极低速限制制动幅度, 低速缩放油门/制动。"""
    if speed < args.min_brake_speed:
        if throttle < 0:
            throttle = max(throttle, -args.slow_brake_throttle)
    elif speed < args.slow_brake_speed:
        if throttle > 0:
            throttle = min(throttle * args.slow_accel_scale, 1.0)
        else:
            throttle = max(throttle * args.slow_brake_gain, -1.0)
    return steer, throttle


class Controller:
    """控制状态与热键回调。"""

    def __init__(self, gamepad, cmd_mgr):
        self.gamepad = gamepad
        self.cmd_mgr = cmd_mgr
        self.ai_enabled = True

    def toggle(self):
        self.ai_enabled = not self.ai_enabled
        print(f"[AI] {'已接管驾驶' if self.ai_enabled else '已交还玩家控制'}")
        if not self.ai_enabled:
            self.gamepad.release()

    def switch_command(self, cmd):
        def _fn():
            self.cmd_mgr.switch(cmd)
            print(f"[VLA] 切换指令: {cmd}")
        return _fn


class PathCandidateSampler:
    """VLA 多候选路径采样器 (理想 VLA 风格):
    用独立模型副本做 MC-Dropout + 输入扰动采样, 生成 N 条候选轨迹,
    按到共识路径的横向距离经 softmax 得到置信度百分比。
    后台线程 ~5Hz 运行, 不阻塞 30Hz 控制环。
    """

    def __init__(self, model, device, n_line=3, n_wp=9, wp_divisor=50.0,
                 n_candidates=16, sample_hz=5.0, noise_scale=0.01, temp=0.35):
        import copy
        self.device = device
        self.n_line = n_line
        self.n_wp = n_wp
        self.wp_divisor = wp_divisor
        self.n_candidates = n_candidates
        self.interval = 1.0 / sample_hz
        self.noise_scale = noise_scale
        self.temp = temp
        self.sampler_model = copy.deepcopy(model).to(device)
        self.sampler_model.eval()
        for m in self.sampler_model.modules():
            if isinstance(m, torch.nn.Dropout):
                m.train()  # 仅启用 Dropout, BN 保持 eval
        self._lock = threading.Lock()
        self._ctx = None
        self._latest = None
        self._thread = None

    def update_context(self, image_t, state_t, action_t, lang_emb, ctrl_pred):
        with self._lock:
            self._ctx = (image_t, state_t, action_t, lang_emb, ctrl_pred)

    def get_latest(self):
        with self._lock:
            return self._latest

    def start(self):
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()

    def _extract_wp(self, pred_np):
        wp = np.asarray(pred_np)[2 + self.n_line: 2 + self.n_line + 2 * self.n_wp]
        wp = wp * self.wp_divisor
        return list(zip(wp[0::2].tolist(), wp[1::2].tolist()))  # [(lat_m, fwd_m), ...]

    def _run(self):
        while True:
            with self._lock:
                ctx = self._ctx
            if ctx is not None:
                try:
                    self._sample(ctx)
                except Exception as e:
                    print(f"[VLA] 候选采样失败: {e}")
            time.sleep(self.interval)

    def _sample(self, ctx):
        image_t, state_t, action_t, lang_emb, ctrl_pred = ctx
        model = self.sampler_model
        paths = []
        with torch.no_grad():
            chosen = self._extract_wp(ctrl_pred)
            for _ in range(self.n_candidates):
                img_n = image_t + torch.randn_like(image_t) * self.noise_scale
                pred = model(img_n, state_t, action=action_t, lang_emb=lang_emb)[0]
                paths.append(self._extract_wp(pred.cpu().numpy()))
        all_paths = paths + [chosen]
        arr = np.asarray(all_paths, dtype=np.float64)
        mean_path = arr.mean(axis=0)
        lat_dist = np.abs(arr[:, :, 0] - mean_path[:, 0]).mean(axis=1)
        scores = np.exp(-lat_dist / max(self.temp, 1e-6))
        probs = scores / scores.sum() * 100.0
        with self._lock:
            self._latest = {
                "paths": all_paths,
                "probs": probs.tolist(),
                "best": int(np.argmax(probs)),
                "chosen": len(all_paths) - 1,
                "n_wp": self.n_wp,
                "ts": time.time(),
            }


def setup_hotkeys(args, ctrl, cmd_mgr):
    try:
        import keyboard
        keyboard.add_hotkey(args.toggle_key, ctrl.toggle)
        keyboard.add_hotkey("f10", ctrl.switch_command("follow the racing line"))
        keyboard.add_hotkey("f11", ctrl.switch_command("drive at safe speed"))
        keyboard.add_hotkey("f12", ctrl.switch_command("overtake the car ahead"))
        keyboard.add_hotkey("f8", ctrl.switch_command("follow the blue racing line"))
        print(f"[热键] {args.toggle_key}=开关AI, F8/F10/F11/F12=切换指令")
        return keyboard
    except Exception as e:
        print(f"[警告] 热键初始化失败 (需管理员权限): {e}")
        return None


def build_broadcast(args):
    """返回 DataBridge; 未开启 --broadcast 时返回 None。"""
    if not args.broadcast:
        return None
    from dashboard_server import DataBridge
    bridge = DataBridge()
    threading.Thread(
        target=_run_dashboard, args=(bridge, args.broadcast_port, args.broadcast_host),
        daemon=True).start()
    return bridge


def _run_dashboard(bridge, port, host):
    from dashboard_server import run_server
    try:
        run_server(bridge, port=port, host=host)
    except Exception as e:
        print(f"[仪表盘] 启动失败: {e}")


def main():
    args = parse_args_v2()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"设备: {device}")

    # ---- 模型元信息 (输出头尺寸) ----
    meta = load_meta(args.model_dir)
    n_line = int(meta.get("n_line_outputs", 3))
    frame_stack = int(meta.get("frame_stack", FRAME_STACK))
    n_wp = int(meta.get("n_waypoints", 9))
    n_slip = int(meta.get("n_slip_outputs", 6))
    state_dim = int(meta.get("state_dim", STATE_DIM))
    wp_divisor = float(meta.get("waypoint_norm_divisor", 50.0))
    print(f"模型配置: line={n_line} frame_stack={frame_stack} wp={n_wp} slip={n_slip}")

    # ---- 模型 + 语言嵌入 ----
    model, lang_emb = load_model_v2(args, n_line, frame_stack, n_wp, n_slip, meta, device)
    cmd_mgr = CommandManager(model, device)
    if args.command != cmd_mgr.current_command:
        cmd_mgr.switch(args.command)
    lang_emb = cmd_mgr.get_current_emb()

    # ---- 安全/平滑管线 ----
    pipeline = DrivingPipeline(PipelineConfig(device=str(device)))

    # ---- VLA 多候选路径采样 (可视化用, 后台线程) ----
    sampler = PathCandidateSampler(model, device, n_line=n_line, n_wp=n_wp,
                                   wp_divisor=wp_divisor)
    sampler.start()

    # ---- 采集/遥测 (子进程捕获, 避免 GIL 抢占推理主循环) ----
    capture = ScreenCaptureProcess(args.window_name)
    capture.start()
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((args.telemetry_ip, args.telemetry_port))
    sock.settimeout(1.0)
    print(f"[遥测] 监听 {args.telemetry_ip}:{args.telemetry_port}, 等待比赛数据...")

    # ---- 控制输出 ----
    gamepad = GamepadController()
    ctrl = Controller(gamepad, cmd_mgr)
    keyboard_mod = setup_hotkeys(args, ctrl, cmd_mgr)
    steer_calib = load_steer_calib(args.steer_calib)
    if steer_calib is not None:
        print(f"[标定] 已加载转向标定: {args.steer_calib}")

    # ---- 仪表盘广播 ----
    bridge = build_broadcast(args)
    if bridge is not None:
        print(f"[仪表盘] 广播中: http://127.0.0.1:{args.broadcast_port}/")

    stacker = FrameStacker(stack=frame_stack)
    frame_idx = 0
    prev_steer = 0.0
    prev_throttle = 0.0
    norm_line_f = 0.0            # 引导线输入 EMA 状态
    out_steer_f = 0.0            # 最终输出低通状态
    out_throttle_f = 0.0
    was_ai = None
    last_control = 0.0
    last_frame = 0.0
    last_print = 0.0

    try:
        while True:
            try:
                data, _addr = sock.recvfrom(1024)
            except socket.timeout:
                if frame_idx > 0:
                    print("[提示] 遥测超时, 请确认游戏正在运行且已进入比赛...")
                continue
            t = parse_telemetry(data)
            if t is None or t["IsRaceOn"] != 1:
                continue

            now = time.time()
            if now - last_control < 1.0 / args.control_hz:
                continue
            last_control = now

            # ---- 画面: 将最近捕获帧加入堆叠器 ----
            img = capture.get_frame()
            if img is not None:
                img_ts = time.time()
                if img_ts > last_frame:
                    stacker.add(img, img_ts)
                    last_frame = img_ts
            frame = stacker.build(now)
            if frame is None:
                continue

            # ---- 车辆状态 (单位与训练一致: 速度 m/s, 加速度 m/s²) ----
            speed = float(t["Speed"])
            norm_line = float(t.get("NormalizedDrivingLine", 0.0)) / 127.0
            if args.blue_line_ema > 0:
                norm_line_f = args.blue_line_ema * norm_line + (1.0 - args.blue_line_ema) * norm_line_f
                norm_line = norm_line_f
            accel_z = float(t["AccelerationZ"])
            yaw_rate = float(t.get("AngularVelocityY", 0.0))
            slip_fl = float(t["TireSlipRatioFrontLeft"])
            slip_fr = float(t["TireSlipRatioFrontRight"])
            slip_rl = float(t["TireSlipRatioRearLeft"])
            slip_rr = float(t["TireSlipRatioRearRight"])
            state = {
                "speed": speed,
                "yaw_rate": yaw_rate,
                "accel_z": accel_z,
                "a_long": float(t.get("AccelerationX", 0.0)),
                "slip_front": max(slip_fl, slip_fr),
                "slip_rear": max(slip_rl, slip_rr),
                "wp_valid": 1.0,
                "n_line_outputs": n_line,
                "n_waypoints": n_wp,
                "n_slip_outputs": n_slip,
            }

            # ---- 输入张量 ----
            image_np = frame.astype(np.float32) / 255.0
            image_t = torch.from_numpy(np.transpose(image_np, (2, 0, 1))).unsqueeze(0).to(device)
            state_t = torch.tensor(
                [[float(np.clip(speed / SPEED_NORM_DIVISOR, 0.0, 1.0)),
                  float(np.clip(accel_z / ACCEL_Z_NORM_DIVISOR, -1.0, 1.0)),
                  float(np.clip(prev_throttle, -1.0, 1.0))]],
                dtype=torch.float32, device=device)
            action_t = torch.tensor(
                [[float(np.clip(prev_steer, -1.0, 1.0)),
                  float(np.clip(prev_throttle, -1.0, 1.0))]],
                dtype=torch.float32, device=device)

            # ---- 推理 ----
            pred = inference_v2(model, image_t, state_t, action_t, lang_emb)
            sampler.update_context(image_t, state_t, action_t, lang_emb, pred)

            # ---- 扩散条件特征 (FC1 + 状态, 仅扩散启用时需要) ----
            cond = None
            if pipeline.refiner is not None:
                with torch.no_grad():
                    x = model.backbone(image_t)
                    x = model.pool(x)
                    x = torch.flatten(x, 1)
                    x = model.fc1(x)
                    x = model.vla.modulate_with_emb(x, lang_emb)
                    cond = torch.cat([x, state_t], dim=1)

            # ---- 安全/平滑/补偿管线 ----
            result = pipeline.process(pred, cond, state, timestamp=now)

            # ---- 后处理: 标定 + 低速柔和化 ----
            steer = apply_steer_calib(result.steer, speed, steer_calib)
            throttle = result.throttle
            steer, throttle = low_speed_adjust(steer, throttle, speed, args)
            if args.blue_line:
                steer = apply_blue_line_rule(steer, norm_line, speed,
                                             args.blue_line_gain, args.blue_line_sign)
            if args.output_smooth > 0:
                if ctrl.ai_enabled and was_ai is False:
                    out_steer_f, out_throttle_f = steer, throttle
                steer = args.output_smooth * steer + (1.0 - args.output_smooth) * out_steer_f
                throttle = args.output_smooth * throttle + (1.0 - args.output_smooth) * out_throttle_f
                out_steer_f, out_throttle_f = steer, throttle
            was_ai = ctrl.ai_enabled

            # ---- 输出 ----
            if ctrl.ai_enabled:
                gamepad.send(steer, throttle)
            else:
                gamepad.release()
            prev_steer, prev_throttle = steer, throttle

            # ---- 打印 / 广播 / 叠加 ----
            frame_idx += 1
            if frame_idx % args.print_every == 0:
                print(f"[{frame_idx:6d}] v={speed:6.2f} m/s steer={steer:+.2f} "
                      f"thr={throttle:+.2f} line={norm_line:+.2f} "
                      f"level={result.safety_level.name} lat={result.latency_ms:.1f}ms "
                      f"ai={ctrl.ai_enabled}")

            if bridge is not None:
                paths_latest = sampler.get_latest()
                if paths_latest is not None:
                    paths_latest["actions"] = {
                        "steer": float(steer), "throttle": float(throttle),
                        "brake": float(max(0.0, -throttle)), "speed": float(speed),
                    }
                    paths_latest["command"] = cmd_mgr.current_command
                    bridge.update_paths(paths_latest)
                from dashboard_server import normalize_telemetry
                bridge.update(
                    telemetry=normalize_telemetry(t),
                    model={"raw_steer": float(pred[0]), "raw_throttle": float(pred[1]),
                           "line_offset": pred[2:2 + n_line].tolist(),
                           "slip_pred": pred[2 + n_line + 2 * n_wp + n_wp:
                                            2 + n_line + 2 * n_wp + n_wp + n_slip].tolist()},
                    pipeline=result.__dict__ if hasattr(result, "__dict__") else {},
                    stats=pipeline.get_stats(),
                    gpu_util=_gpu_util())

            if args.overlay:
                _draw_overlay(frame[:, :, -3:], state, steer, throttle, result,
                              frame_idx, ctrl.ai_enabled)

    except KeyboardInterrupt:
        print("\n[退出] 松开控制并清理...")
    finally:
        gamepad.release()
        sock.close()
        if keyboard_mod is not None:
            try:
                keyboard_mod.unhook_all()
            except Exception:
                pass
        print("[退出] 已清理")


def _gpu_util():
    try:
        import pynvml
    except Exception:
        return 0.0
    try:
        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        return pynvml.nvmlDeviceGetUtilizationRates(h).gpu
    except Exception:
        return 0.0


def _draw_overlay(frame, state, steer, throttle, result, idx, ai_on):
    """可选调试叠加: 在捕获画面上绘制 HUD。"""
    try:
        disp = frame.copy()
        h, w = disp.shape[:2]
        lines = [
            f"AI {'ON ' if ai_on else 'OFF'}",
            f"v={state['speed']:.1f} m/s",
            f"steer={steer:+.2f}  thr={throttle:+.2f}",
            f"safety={result.safety_level.name}",
            f"lat={result.latency_ms:.1f} ms",
        ]
        for i, line in enumerate(lines):
            cv2.putText(disp, line, (6, 16 + i * 18), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, (0, 255, 0), 1, cv2.LINE_AA)
        cv2.imshow("FH4 VisionAI", disp)
        cv2.waitKey(1)
    except Exception:
        pass


if __name__ == "__main__":
    main()
