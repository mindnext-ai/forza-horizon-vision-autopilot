# -*- coding: utf-8 -*-
"""P1 优化专项回归测试（覆盖 P1-1 / P1-2 / P1-3）。

运行:
    python code-review/test_p1_optimizations.py
"""

import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "forza-visionai-research")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import drive_v4
import panels_v4
from model_v4 import DrivingNetV4
from pixood_v4 import PixOODMonitor
from safety_field_v4 import AsyncRolloutWorker, SafetyFieldV4
from threat_gate_v4 import (
    DEPTH_MAX_M, DEPTH_MIN_M, ThreatGate,
    box_depth_forward, fuse_forward_distance,
)
from vehicle_geometry import box_to_ground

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


def _invdepth_for_fwd(fwd_m: float, cam_back: float = 6.5) -> float:
    d_cam = fwd_m + cam_back
    return float((1.0 / d_cam - 1.0 / DEPTH_MAX_M)
                 / (1.0 / DEPTH_MIN_M - 1.0 / DEPTH_MAX_M))


def test_p1_1_panels_depth_colorbar():
    print("[P1-1] 深度面板预计算色标与渲染速度")
    bar = panels_v4._DEPTH_COLORBAR
    check("预计算色标形状与类型",
          bar.shape == (10, 60, 3) and bar.dtype == np.uint8,
          f"shape={bar.shape} dtype={bar.dtype}")
    check("色标两端色值符合 JET 渐变",
          int(bar[0, 0, 0]) > int(bar[0, 0, 2])
          and int(bar[0, -1, 2]) > int(bar[0, -1, 0]),
          f"left={bar[0,0].tolist()} right={bar[0,-1].tolist()}")

    inv = np.linspace(0.05, 0.5, 48 * 80, dtype=np.float32).reshape(48, 80)
    t0 = time.perf_counter()
    for _ in range(50):
        out = panels_v4.render_depth(inv)
    avg_ms = (time.perf_counter() - t0) / 50 * 1000.0
    check("render_depth 输出尺寸正确且单帧 <5ms",
          out.shape == (158, 292, 3) and avg_ms < 5.0,
          f"shape={out.shape} avg={avg_ms:.2f}ms")


def test_p1_2_depth_threat_gate():
    print("[P1-2] 深度辅助头与 ThreatGate 融合")
    cam = dict(drive_v4.load_camera(""))
    box = (130.0, 80.0, 190.0, 120.0, 0.9, "car")
    for target_fwd in (5.0, 15.0, 40.0):
        a = _invdepth_for_fwd(target_fwd, cam["cam_back"])
        inv = np.full((48, 80), a, dtype=np.float32)
        est = box_depth_forward(box, inv, cam)
        check(f"box_depth_forward 反算 {target_fwd}m 误差 <0.5m",
              est is not None and abs(est - target_fwd) < 0.5,
              f"est={est}")

    sky_inv = np.zeros((48, 80), dtype=np.float32)
    check("天空饱和逆深度返回 None", box_depth_forward(box, sky_inv, cam) is None)

    v_none, s_none = fuse_forward_distance(15.0, None, depth_weight=0.35)
    check("无深度时纯用几何距离", v_none == 15.0 and s_none == "geom")

    v_fus, s_fus = fuse_forward_distance(15.0, 18.0, depth_weight=0.35)
    check("一致区间线性融合", abs(v_fus - 16.05) < 1e-6 and s_fus == "fused",
          f"{v_fus} {s_fus}")

    v_hi, s_hi = fuse_forward_distance(20.0, 100.0, depth_weight=0.35, max_ratio=2.5)
    check("分歧过大且深度偏远时取更近保守值（不压低减速）",
          abs(v_hi - 20.0) < 1e-6 and s_hi == "fused_conservative",
          f"{v_hi} {s_hi}")

    v_lo, s_lo = fuse_forward_distance(28.0, 8.0, depth_weight=0.35, max_ratio=2.5)
    check("上坡近车大幅分歧取更近保守值",
          abs(v_lo - 8.0) < 1e-6 and s_lo == "fused_conservative",
          f"{v_lo} {s_lo}")

    v_nan, s_nan = fuse_forward_distance(15.0, 10.0, depth_weight=float("nan"))
    check("NaN depth_weight 回退纯几何", v_nan == 15.0 and s_nan == "geom")

    nan_rejected = False
    try:
        ThreatGate(depth_weight=float("nan"))
    except ValueError:
        nan_rejected = True
    check("ThreatGate 拒绝 NaN depth_weight", nan_rejected)

    # 构造一个几何反投影 ≈ 13.5m (SLOW) 的框，配合 depth=6m 融合拉入 <12m (EMERGENCY)
    best_y, best_err = None, 1e9
    for y in range(60, 170):
        got = box_to_ground(160.0, float(y), cam, 320, 180)
        if got is not None and abs(got[1] - 13.5) < best_err:
            best_err = abs(got[1] - 13.5)
            best_y = float(y)
    test_box = (140.0, max(10.0, best_y - 30.0), 180.0, best_y / 0.98, 0.9, "car")
    tg = ThreatGate(brake_dist=12.0, slow_dist=22.0, depth_weight=0.35)
    res_geom, _ = tg.evaluate([test_box], cam, invdepth=None)
    check("仅几何反投影判定 SLOW",
          res_geom["level"] == "SLOW" and res_geom["fwd_source"] == "geom",
          f"res={res_geom}")

    # 几何 SLOW(20m<22m) 遇到偏远深度(45m，ratio=2.25<=2.5)时不允许清除 SLOW
    far_box = (140.0, 50.0, 180.0, 100.0, 0.9, "car")
    from vehicle_geometry import EstimatedVehicle
    v_slow = EstimatedVehicle(
        lat=0.0, fwd=20.0, distance=20.0, width_m=1.8,
        conf=0.9, cls_name="car", box=far_box[:4], closeness=0.4)
    inv_far = np.full((48, 80), _invdepth_for_fwd(45.0, cam["cam_back"]), dtype=np.float32)
    res_floor, nearest_floor = tg.evaluate([far_box], cam, vehicles=[v_slow], invdepth=inv_far)
    check("偏远深度不清除几何 SLOW 且 nearest.fwd 与字典一致",
          res_floor["level"] == "SLOW"
          and res_floor["fwd_source"] == "geom_safety_floor"
          and nearest_floor is not None
          and abs(nearest_floor.fwd - res_floor["fwd"]) < 1e-6,
          f"res={res_floor} nearest={nearest_floor}")

    inv_close = np.full((48, 80), _invdepth_for_fwd(6.0, cam["cam_back"]), dtype=np.float32)
    res_fused, nearest_fused = tg.evaluate([test_box], cam, invdepth=inv_close)
    check("融合近距深度后升级 EMERGENCY 且 nearest.fwd 一致",
          res_fused["level"] == "EMERGENCY"
          and res_fused["fwd_source"] == "fused"
          and res_fused["fwd"] < 12.0
          and nearest_fused is not None
          and abs(nearest_fused.fwd - res_fused["fwd"]) < 1e-6,
          f"res={res_fused} nearest={nearest_fused}")

    # 帧时间戳匹配校验
    hist = [(10.00, np.ones((48, 80), dtype=np.float32)),
            (10.04, np.full((48, 80), 0.25, dtype=np.float32))]
    hit = drive_v4.match_depth_for_timestamp(hist, 10.03, max_skew_s=0.05)
    miss = drive_v4.match_depth_for_timestamp(hist, 10.12, max_skew_s=0.05)
    check("match_depth_for_timestamp 命中近帧并拒绝超时帧",
          hit is not None and abs(float(hit[0, 0]) - 0.25) < 1e-6 and miss is None)

    depth_ckpt = os.path.join(ROOT, "data", "models", "run_depth", "depth_head.pt")
    v4_ckpt = os.path.join(ROOT, "data", "models", "run_v4", "model_v4_39.pt")
    if os.path.isfile(depth_ckpt) and os.path.isfile(v4_ckpt):
        model = DrivingNetV4(n_line_outputs=3, frame_stack=3,
                             n_waypoints=9, n_slip_outputs=6).eval()
        model.load_state_dict(
            torch.load(v4_ckpt, map_location="cpu", weights_only=True),
            strict=False)
        aux_vis = panels_v4.AuxVis(model, torch.device("cpu"), depth_ckpt, None)
        check("真实 depth_head.pt 挂载就绪", aux_vis.depth_ready)
        synth = torch.linspace(0.0, 1.0, 180, dtype=torch.float32).view(1, 1, 180, 1).expand(1, 9, 180, 320).clone()
        with torch.no_grad():
            model(synth, torch.zeros(1, 3))
        aux_vis.compute()
        dmap = aux_vis.depth_bgr
        check("AuxVis 输出 2D 逆深度在 [0,1]",
              dmap is not None and dmap.ndim == 2
              and float(dmap.min()) >= 0.0 and float(dmap.max()) <= 1.0,
              f"shape={None if dmap is None else dmap.shape}")
        res_real, nearest_real = tg.evaluate([test_box], cam, invdepth=dmap)
        check("真实 DepthHead 确已参与 ThreatGate 融合计算",
              res_real["fwd_depth"] > 0.0
              and res_real["fwd_source"] in ("fused", "fused_conservative", "geom_safety_floor")
              and nearest_real is not None
              and abs(nearest_real.fwd - res_real["fwd"]) < 1e-6,
              f"res={res_real}")
    else:
        print("  [SKIP] 缺少 depth_head.pt 或 model_v4_39.pt，跳过真权重冒烟")


def test_p1_3_async_rollout():
    print("[P1-3] 世界模型快慢异步解耦")
    model = DrivingNetV4(n_line_outputs=3, frame_stack=3,
                         n_waypoints=9, n_slip_outputs=6).eval()
    ood = PixOODMonitor(model, layer_idx=6)
    img = torch.zeros(1, 9, 180, 320)
    state = torch.zeros(1, 3)
    with torch.no_grad():
        _, aux = model(img, state, return_aux=True)
    feat_before = ood._feat.clone()

    sf = SafetyFieldV4()
    worker = AsyncRolloutWorker(
        sf, model, torch.device("cpu"),
        hz=20.0, steps=3, traj_scale=50.0, max_age_s=0.30)
    worker.start()

    r0, td0, stale0 = worker.get_latest()
    check("未提交前返回衰减默认值", r0 == 0.0 and td0 == -1 and stale0)

    t0 = time.perf_counter()
    worker.submit(aux["fc1"], torch.zeros(1, 2), state, speed=25.0, danger_score=0.0)
    submit_ms = (time.perf_counter() - t0) * 1000.0
    check("submit 非阻塞 (<5ms)", submit_ms < 5.0, f"{submit_ms:.3f}ms")

    deadline = time.perf_counter() + 2.0
    while time.perf_counter() < deadline:
        if worker.stats()["runs"] >= 1:
            break
        time.sleep(0.02)

    st = worker.stats()
    r1, td1, stale1 = worker.get_latest()
    check("后台完成异步 rollout", st["runs"] >= 1 and not stale1, f"stats={st}")
    check("异步风险在 [0,1] 且不污染 PixOOD hook",
          0.0 <= r1 <= 1.0 and bool(torch.equal(ood._feat, feat_before)),
          f"risk={r1}")

    time.sleep(0.35)
    r2, td2, stale2 = worker.get_latest()
    check("超过 max_age_s 后自动衰减防粘滞", r2 == 0.0 and td2 == -1 and stale2,
          f"got={(r2, td2, stale2)}")

    # 输入提交时间已过期（即使刚刚推理完成，也必须判为 stale）
    runs_prev = worker.stats()["runs"]
    worker.submit(
        aux["fc1"], torch.zeros(1, 2), state, speed=25.0, danger_score=0.0,
        submit_ts=time.monotonic() - 1.0)
    deadline2 = time.perf_counter() + 2.0
    while time.perf_counter() < deadline2:
        if worker.stats()["runs"] > runs_prev:
            break
        time.sleep(0.02)
    r_old, td_old, stale_old = worker.get_latest()
    check("过期提交时间戳推理完成后仍判为 stale",
          worker.stats()["runs"] > runs_prev
          and r_old == 0.0 and td_old == -1 and stale_old,
          f"got={(r_old, td_old, stale_old)}")

    stopped_ok = worker.stop(timeout=1.5)
    check("worker 优雅停止并返回 True",
          stopped_ok and worker._thread is not None and not worker._thread.is_alive())


def main():
    test_p1_1_panels_depth_colorbar()
    test_p1_2_depth_threat_gate()
    test_p1_3_async_rollout()
    print(f"\n结果: {PASS} passed / {FAIL} failed")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
