# -*- coding: utf-8 -*-
"""P0 修复专项回归测试（覆盖全部 6 项 P0）。

运行:
    python code-review/test_p0_fixes.py
"""

import json
import os
import sys
import tempfile

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "forza-visionai-research")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import drive_v4
import panels_v4
from attention_viz import GradCAM
from model_v4 import DrivingNetV4
from pipeline_v3 import DrivingPipelineV3, PipelineConfig
from pixood_v4 import PixOODMonitor
from threat_gate_v4 import ThreatGate
from vehicle_geometry import box_to_ground, estimate_vehicles

PASS = 0
FAIL = 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  [OK] {name}")
    else:
        FAIL += 1
        print(f"  [FAIL] {name} {detail}")


def _make_pred(ctrl_steer=0.0, ctrl_throttle=0.2, wpspd_mps=60.0):
    arr = np.zeros(40, dtype=np.float64)
    arr[2 + 3 + 18:2 + 3 + 18 + 9] = wpspd_mps / 100.0
    arr[38] = ctrl_steer
    arr[39] = ctrl_throttle
    return arr


def _base_state(speed=20.0):
    return {
        "speed": speed, "slip_front": 0.0, "slip_rear": 0.0, "wp_valid": 1.0,
        "n_line_outputs": 3, "n_waypoints": 9, "n_slip_outputs": 6,
        "speed_norm": 100.0, "slip_norm": 2.0,
    }


def test_p0_1_pipeline_gain_and_blue():
    print("[P0-1] 安全管道控制流传播")
    p_gain = DrivingPipelineV3(PipelineConfig(
        enable_speed_gain=True, enable_blue_line=False,
        enable_safety=True, smooth_alpha=0.0))
    r1 = p_gain.process(
        _make_pred(ctrl_steer=0.01, ctrl_throttle=0.5, wpspd_mps=80.0),
        _base_state(speed=50.0), norm_line=0.0)
    check("SpeedGain 穿透 SafetyChecker",
          abs(r1.steer - r1.gain_steer) < 1e-6 and abs(r1.steer) < 0.01,
          f"steer={r1.steer:.4f}, gain={r1.gain_steer:.4f}")

    p_blue = DrivingPipelineV3(PipelineConfig(
        enable_speed_gain=False, enable_blue_line=True,
        enable_safety=True, smooth_alpha=0.0))
    r2 = p_blue.process(
        _make_pred(ctrl_steer=0.0, ctrl_throttle=0.4, wpspd_mps=50.0),
        _base_state(speed=10.0), norm_line=0.25)
    check("BlueLineRule 穿透 SafetyChecker",
          abs(r2.steer - r2.blue_steer) < 1e-6 and r2.steer > 0.05,
          f"steer={r2.steer:.4f}, blue={r2.blue_steer:.4f}")


def test_p0_2_panels_ndarray():
    print("[P0-2] panels_v4 NumPy 数组兼容性")
    trajs = np.zeros((8, 9, 2), dtype=np.float32)
    trajs[:, :, 1] = np.linspace(5.0, 50.0, 9)
    snap = {
        "overlay_wps": None,
        "overlay_trajs": trajs,
        "overlay_traj_idx": 2,
        "cars_est": [{"lat": 0.5, "fwd": 15.0, "closeness": 0.5}],
        "v4_attn_heat": np.ones((4, 4), dtype=np.float32) * 0.5,
        "last_frame_bgr": np.zeros((180, 320, 3), dtype=np.uint8),
        "depth_rgb": np.linspace(0.05, 0.5, 48 * 80, dtype=np.float32).reshape(48, 80),
        "drivable_prob": np.full((24, 40), 0.7, dtype=np.float32),
    }

    class DummyAux:
        depth_ready = True
        drivable_ready = True

    cfg = {"panels": "sr,attention,depth,drivable", "no_panels": False}
    panels = panels_v4.build_snap_panels(cfg, DummyAux(), snap)
    check("4 面板生成成功", len(panels) == 4 and all(p[2].ndim == 3 for p in panels))
    bgra = np.zeros((720, 1280, 4), dtype=np.uint8)
    drawn = panels_v4.draw_panels(bgra, panels)
    check("draw_panels 绘制 4 个面板", len(drawn) == 4)

    img_empty = panels_v4.render_sr({"overlay_wps": [], "overlay_trajs": np.zeros((0, 9, 2))})
    check("空 ndarray 候选正常渲染占位", img_empty.shape == (158, 292, 3))


def test_p0_3_camera_and_fov():
    print("[P0-3] 相机标定解析与水平 FOV 互逆")
    with tempfile.TemporaryDirectory() as td:
        cam_path = os.path.join(td, "overlay_cam.json")
        with open(cam_path, "w", encoding="utf-8") as f:
            json.dump({
                "cam_height": 3.5, "cam_back": 7.0,
                "cam_pitch_deg": 10.0, "cam_fov_deg": 68.0,
            }, f)
        loaded = drive_v4.resolve_cam_calib(cam_path)
        check("未传 CLI 参数时保留标定文件",
              loaded["cam_height"] == 3.5 and loaded["cam_fov_deg"] == 68.0,
              f"got={loaded}")
        overridden = drive_v4.resolve_cam_calib(cam_path, cam_fov_deg=80.0)
        check("显式 CLI 参数只覆盖指定项",
              overridden["cam_height"] == 3.5 and overridden["cam_fov_deg"] == 80.0,
              f"got={overridden}")

        # TrajectoryOverlay._project 与 vehicle_geometry.box_to_ground 数学互逆
        ov = drive_v4.TrajectoryOverlay.__new__(drive_v4.TrajectoryOverlay)
        ov.h = loaded["cam_height"]
        ov.back = loaded["cam_back"]
        ov.pitch_deg = loaded["cam_pitch_deg"]
        ov.fov_deg = loaded["cam_fov_deg"]
        pt_gt = (1.7, 18.5)
        px = ov._project([pt_gt], 320, 180)
        check("投影点有效", len(px) == 1)
        back_pt = box_to_ground(px[0][0], px[0][1], loaded, 320, 180)
        err = float(np.hypot(back_pt[0] - pt_gt[0], back_pt[1] - pt_gt[1]))
        check("投影与反投影往返互逆误差 <1e-4m", err < 1e-4, f"err={err:.6e}")


def test_p0_4_gradcam_isolation():
    print("[P0-4] Grad-CAM 与 PixOOD hook 隔离")
    m_main = DrivingNetV4(n_line_outputs=3, frame_stack=3, n_waypoints=9, n_slip_outputs=6).eval()
    m_cam = DrivingNetV4(n_line_outputs=3, frame_stack=3, n_waypoints=9, n_slip_outputs=6).eval()
    m_cam.load_state_dict(m_main.state_dict())

    ood = PixOODMonitor(m_main, layer_idx=6)
    grad_cam = GradCAM(m_cam, m_cam.conv[7], head="line")

    x_main = torch.zeros(1, 9, 180, 320)
    s_main = torch.zeros(1, 3)
    with torch.no_grad():
        m_main(x_main, s_main)
    feat_before = ood._feat.clone()

    x_cam = torch.ones(1, 9, 180, 320)
    heat = grad_cam.heatmap(x_cam, s_main)
    check("Grad-CAM 产出有效热度图", heat.shape == (180, 320))
    check("独立 cam_model 不污染主模型 PixOOD hook",
          bool(torch.equal(ood._feat, feat_before)))


def test_p0_5_select_checkpoint():
    print("[P0-5] 权重自动选择容错")
    with tempfile.TemporaryDirectory() as td:
        for fn in ("model_v4_1.pt", "model_v4_12.pt", "model_v4_best.pt", "model_v4_stopped.pt"):
            open(os.path.join(td, fn), "wb").close()
        ckpt, hint = drive_v4.select_checkpoint(td)
        check("存在 best/stopped 时不崩溃且选最大数字轮次",
              ckpt is not None and os.path.basename(ckpt) == "model_v4_12.pt" and hint,
              f"ckpt={ckpt} hint={hint}")

    with tempfile.TemporaryDirectory() as td:
        open(os.path.join(td, "model_v4_best.pt"), "wb").close()
        ckpt, hint = drive_v4.select_checkpoint(td)
        check("仅存在 model_v4_best.pt 时正确回退选中",
              ckpt is not None and os.path.basename(ckpt) == "model_v4_best.pt" and not hint,
              f"ckpt={ckpt} hint={hint}")


def test_p0_6_safety_arbitration_and_threat_cache():
    print("[P0-6] 安全层级仲裁与单目测距复用")
    lv1 = drive_v4.resolve_safety_level("NONE", ["OOD_ALERT", "THREAT_SLOW"])
    check("THREAT_SLOW 不覆盖 OOD_ALERT", lv1 == "OOD_ALERT", f"got={lv1}")
    lv2 = drive_v4.resolve_safety_level("SLOW_DOWN", ["V4_RISK", "THREAT_EMERGENCY"])
    check("高优先级 THREAT_EMERGENCY 胜出", lv2 == "THREAT_EMERGENCY", f"got={lv2}")

    cam = dict(drive_v4.load_camera(""))
    boxes = [(130.0, 75.0, 190.0, 110.0, 0.9, "car")]
    tg = ThreatGate()
    res_direct, _ = tg.evaluate(boxes, cam)
    est = estimate_vehicles(boxes, cam)
    res_cached, _ = tg.evaluate(boxes, cam, vehicles=est)
    check("ThreatGate 复用 vehicles 与直接调用一致", res_direct == res_cached,
          f"{res_direct} vs {res_cached}")


def main():
    test_p0_1_pipeline_gain_and_blue()
    test_p0_2_panels_ndarray()
    test_p0_3_camera_and_fov()
    test_p0_4_gradcam_isolation()
    test_p0_5_select_checkpoint()
    test_p0_6_safety_arbitration_and_threat_cache()
    print(f"\n结果: {PASS} passed / {FAIL} failed")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
