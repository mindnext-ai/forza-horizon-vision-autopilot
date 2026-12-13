# -*- coding: utf-8 -*-
"""P4 DrivableHead 路缘监督 V5 走廊、V5 Think-5Hz/Act-30Hz 双环与权重冒烟回归测试。

运行:
    python code-review/test_p4_drivable_corridor_and_v5.py
    python code-review/test_p4_drivable_corridor_and_v5.py --require-weights
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "forza-visionai-research")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import ckpt_utils
import corridor_world_v5 as cw5
import drive_v5
from depth_v4 import DEFAULT_CAM
from model_v4 import DrivingNetV4
from safety_field_v4 import SafetyFieldConfig
from safety_field_v5 import SafetyFieldV5
from world_model_v4 import WorldModelV4

PASS = 0
FAIL = 0
SKIP = 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  [OK] {name}")
    else:
        FAIL += 1
        print(f"  [FAIL] {name} {detail}")


def test_p4_1_drivable_road_edge_extraction():
    print("[P4-1] DrivableHead 路缘投影提取与多簇消歧")
    lat_g, fwd_g, g_mask = cw5.build_drivable_ground_grid(DEFAULT_CAM, h=24, w=40, device="cpu")
    check("地面投影网格形状 (24,40) 且存在有效地面带",
          lat_g.shape == (24, 40) and fwd_g.shape == (24, 40) and int(g_mask.sum()) > 100)

    # 构造主路中心 +3.0m（半宽 4.0m，覆盖 [-1.0, +7.0]m）+ 干扰邻道 [-12.5, -8.5]m
    probs = torch.zeros(2, 24, 40, dtype=torch.float32)
    main_road = g_mask & (lat_g >= -1.0) & (lat_g <= 7.0)
    distractor = g_mask & (lat_g >= -12.5) & (lat_g <= -8.5)
    probs[0, main_road | distractor] = 0.92
    # probs[1] 保持全 0，测试无路缘观测时自动回退

    wp_lat_m = torch.tensor([[2.8] * 9, [-1.2] * 9], dtype=torch.float32)
    norm_line = torch.tensor([0.1, -0.2], dtype=torch.float32)
    gt_c, gt_hw, obs_m = cw5.extract_drivable_corridor_targets(
        probs, wp_lat_m, norm_line, lat_g, fwd_g, g_mask,
    )
    obs_idx = obs_m[0] > 0.5
    fb_c, fb_hw = cw5.build_corridor_pseudo_targets(wp_lat_m[1:2], norm_line[1:2])
    check("近中场有效地面带观测到真实路缘，无观测样本精确回退伪标签",
          int(obs_idx.sum()) >= 3
          and int((obs_m[1] > 0.5).sum()) == 0
          and bool(torch.allclose(gt_c[1:2], fb_c, atol=1e-5))
          and bool(torch.allclose(gt_hw[1:2], fb_hw, atol=1e-5)),
          f"obs0={int(obs_idx.sum())}, obs1={int((obs_m[1] > 0.5).sum())}")
    c_err = float((gt_c[0, obs_idx] - 3.0).abs().max().item()) if obs_idx.any() else 999.0
    hw_err = float((gt_hw[0, obs_idx] - 4.0).abs().max().item()) if obs_idx.any() else 999.0
    check("多簇消歧准确提取主路中心 (~3.0m) 与半宽 (~4.0m)",
          c_err < 1.5 and hw_err < 1.5,
          f"c_err={c_err:.2f}m, hw_err={hw_err:.2f}m")

    pred_c = torch.zeros(2, 9, requires_grad=True)
    pred_w = torch.full((2, 9), 4.5, requires_grad=True)
    pt_w = torch.where(obs_m > 0.5, 1.0, 0.35)
    loss = cw5.corridor_loss(pred_c, pred_w, gt_c, gt_hw, torch.ones(2), point_weights=pt_w)
    loss_alt = cw5.corridor_loss(pred_c.detach(), pred_w.detach(), gt_c, gt_hw, torch.ones(2), point_weights=torch.full_like(pt_w, 0.1) + torch.eye(2, 9))
    loss.backward()
    check("带逐点路缘权重的 corridor_loss 可微、有限且随权重变化",
          bool(torch.isfinite(loss))
          and pred_c.grad is not None and pred_w.grad is not None
          and abs(float(loss.item()) - float(loss_alt.item())) > 1e-4)


def test_p4_2_drive_v5_dual_loop():
    print("[P4-2] drive_v5 Think-5Hz / Act-30Hz 快慢双环解耦")
    wm = WorldModelV4(feature_dim=256, action_dim=2, lang_dim=64, hidden=64)
    ch = cw5.CorridorHeadV5(feature_dim=256, n_points=9, hidden=64, default_half_width=4.5)
    cwm = cw5.CorridorWorldModelV5(wm, ch)
    sf = SafetyFieldV5(SafetyFieldConfig.for_calibrated_multimodal(0.08))
    planner = drive_v5.SlowPlannerV5(sf, cwm, device="cpu", hz=20.0, steps=2, max_age_s=0.3)
    actor = drive_v5.FastActorV5(ema_alpha=0.5, brake_threshold=0.60, min_brake_speed=5.0)

    init_plan = planner.get_plan()
    check("未提交规划前返回 stale=True 且不刹车",
          init_plan["stale"] is True and init_plan["brake"] is False and init_plan["risk"] == 0.0)

    planner.start()
    try:
        trajs = np.zeros((8, 9, 2), dtype=np.float32)
        trajs[:, :, 1] = np.linspace(8.0, 85.0, 9)[None, :]
        conf = np.zeros(8, dtype=np.float32)
        t0 = time.perf_counter()
        planner.submit(torch.zeros(1, 256), torch.zeros(1, 2), trajs, conf, speed=25.0)
        submit_ms = (time.perf_counter() - t0) * 1000.0
        check("SlowPlannerV5.submit 非阻塞 (<5ms)", submit_ms < 5.0, f"{submit_ms:.3f}ms")

        deadline = time.perf_counter() + 2.0
        got = None
        while time.perf_counter() < deadline:
            p = planner.get_plan()
            if not p["stale"]:
                got = p
                break
            time.sleep(0.02)
        check("后台慢环完成走廊推演并更新非过期快照",
              got is not None and not got["stale"] and got["idx"] >= 0)

        expired_mid = planner.get_plan(now=got["ts"] + 0.45)
        expired_full = planner.get_plan(now=got["ts"] + 1.0)
        check("超时计划按 age 线性衰减风险并在 2*max_age_s 归零且置 stale=True",
              expired_mid["stale"] is True and expired_mid["brake"] is False
              and expired_mid["risk"] <= got["risk"] + 1e-9
              and expired_full["stale"] is True and expired_full["brake"] is False
              and expired_full["risk"] == 0.0)

        # stale 高风险计划不得预热 FastActorV5 的 EMA 或刹车锁存器
        actor_clean = drive_v5.FastActorV5(ema_alpha=0.5, brake_threshold=0.60, min_brake_speed=5.0)
        _s_st, t_st, info_st = actor_clean.apply(0.1, 0.4, speed=25.0, plan={"risk": 0.9, "brake": True, "steer_traj": 0.0, "stale": True})
        _s_low, t_low, info_low = actor_clean.apply(0.1, 0.4, speed=25.0, plan={"risk": 0.1, "brake": False, "steer_traj": 0.0, "stale": False})
        s_ok, t_ok, info_ok = actor.apply(0.1, 0.4, speed=25.0, plan={"risk": 0.9, "brake": True, "steer_traj": -0.2, "stale": False})
        check("FastActorV5 在 stale 下不预热锁存器，在有效高风险下制动",
              t_st == 0.4 and info_st["intervened"] is False and info_st["ema_risk"] == 0.0
              and t_low == 0.4 and info_low["intervened"] is False
              and t_ok < 0.0 and info_ok["intervened"] is True)

        # 异常保活检查：传入坏张量触发异常后，后台线程不退出且能继续处理后续有效请求
        planner.submit(torch.zeros(1, 7), torch.zeros(1, 2), trajs, conf, speed=25.0)
        time.sleep(0.08)
        planner.submit(torch.zeros(1, 256), torch.zeros(1, 2), trajs, conf, speed=25.0)
        time.sleep(0.08)
        after_err = planner.get_plan()
        check("SlowPlannerV5 非 OOM 异常记录且线程保活继续处理后续请求",
              planner.worker_errors >= 1 and not after_err["stale"])
    finally:
        stopped = planner.stop(timeout=2.0)
        check("SlowPlannerV5 优雅停止", stopped)


def test_p4_3_trained_weights_smoke(require_weights=False):
    global SKIP
    print("[P4-3] P4 路缘监督 corridor_head_v5.pt 权重与元数据冒烟")
    corr_ckpt = os.path.join(ROOT, "data", "models", "run_v5_corridor", "corridor_head_v5.pt")
    corr_meta = os.path.join(ROOT, "data", "models", "run_v5_corridor", "corridor_train_meta.json")
    if not (os.path.isfile(corr_ckpt) and os.path.isfile(corr_meta)):
        if require_weights:
            check("P4 corridor_head_v5 权重与元数据存在", False, "缺少权重或元数据")
        else:
            SKIP += 1
            print("  [SKIP] 尚未生成 P4 走廊权重/元数据（传入 --require-weights 可强制失败）")
        return

    with open(corr_meta, encoding="utf-8") as f:
        meta = json.load(f)
    if meta.get("corridor_semantics") != "drivable_head_bev_road_edge_supervision":
        if require_weights:
            check("corridor_train_meta 标记 drivable_head_bev_road_edge_supervision",
                  False, f"got={meta.get('corridor_semantics')}")
        else:
            SKIP += 1
            print(f"  [SKIP] 当前走廊元数据尚未升级为 P4 路缘监督 ({meta.get('corridor_semantics')})")
        return

    check("corridor_train_meta 记录路缘观测覆盖率 (>0.3)、cam_params 与 SHA-256",
          float(meta.get("val_drivable_obs_ratio", 0.0)) > 0.3
          and isinstance(meta.get("cam_params"), dict)
          and "cam_fov_deg" in meta["cam_params"]
          and meta.get("corridor_head_sha256") == ckpt_utils.file_sha256(corr_ckpt),
          f"obs={meta.get('val_drivable_obs_ratio')}, cam={meta.get('cam_params')}")

    ch = cw5.CorridorHeadV5().eval()
    ch.load_state_dict(ckpt_utils.load_checkpoint_state_dict(corr_ckpt), strict=True)
    with torch.no_grad():
        c_out, w_out = ch(torch.randn(2, 256))
    check("P4 路缘走廊头输出有限且半宽在 [2, 10]m",
          bool(torch.isfinite(c_out).all() and torch.isfinite(w_out).all())
          and float(w_out.min()) >= 2.0 and float(w_out.max()) <= 10.0)


def main():
    p = argparse.ArgumentParser(description="P4 专项回归测试")
    p.add_argument("--require-weights", action="store_true")
    args = p.parse_args()
    req = args.require_weights or os.environ.get("REQUIRE_P4_WEIGHTS") == "1"

    test_p4_1_drivable_road_edge_extraction()
    test_p4_2_drive_v5_dual_loop()
    test_p4_3_trained_weights_smoke(require_weights=req)
    print(f"\nP4 测试总计: {PASS} 通过, {SKIP} 跳过, {FAIL} 失败")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
