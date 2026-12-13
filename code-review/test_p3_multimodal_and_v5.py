# -*- coding: utf-8 -*-
"""P3 公共工具、原子打包、K-Means 多模态与 WoTE-lite V5 走廊模块回归测试。

运行:
    python code-review/test_p3_multimodal_and_v5.py
    python code-review/test_p3_multimodal_and_v5.py --require-weights
"""

import argparse
import json
import os
import sys
import tempfile
import time

import cv2
import numpy as np
import pandas as pd
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "forza-visionai-research")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import ckpt_utils
import corridor_world_v5 as cw5
import drivable_v4
import drive_v4
import safety_field_v4 as sf4
import safety_field_v5 as sf5
import train_candidates_p3 as tcp3
import train_depth_v4
import train_fh6
import train_v4 as t4
from model_v4 import DrivingNetV4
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


def test_p3_1_ckpt_utils_and_atomic_pack():
    print("[P3-1] 公共 ckpt_utils 重导出与 PackedJpegStore 原子发布")
    check("各模块向后兼容重导出 ckpt_utils 函数",
          drive_v4.select_checkpoint is ckpt_utils.select_checkpoint
          and drive_v4.load_checkpoint_state_dict is ckpt_utils.load_checkpoint_state_dict
          and train_fh6.resolve_index_path is ckpt_utils.resolve_index_path
          and train_depth_v4.resolve_index_path is ckpt_utils.resolve_index_path
          and train_depth_v4.pick_model_file is ckpt_utils.pick_model_file
          and drivable_v4.resolve_index_path is ckpt_utils.resolve_index_path
          and drivable_v4.pick_model_file is ckpt_utils.pick_model_file)

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        mm_dir = os.path.join(td, "mm_only")
        os.makedirs(mm_dir, exist_ok=True)
        open(os.path.join(mm_dir, "model_v4_multimodal.pt"), "wb").close()
        sel_mm, _ = ckpt_utils.select_checkpoint(mm_dir)
        check("select_checkpoint 自动识别 model_v4_multimodal.pt",
              sel_mm is not None and os.path.basename(sel_mm) == "model_v4_multimodal.pt")
        open(os.path.join(mm_dir, "model_v4_12.pt"), "wb").close()
        sel_num, _ = ckpt_utils.select_checkpoint(mm_dir)
        check("存在数字 epoch 时 select_checkpoint 仍优先数字权重",
              sel_num is not None and os.path.basename(sel_num) == "model_v4_12.pt")

        csv_out = os.path.join(td, "clean.csv")
        ckpt_utils.atomic_text_save("session,frame_index\ns0,1\n", csv_out)
        csv_tmp = [f for f in os.listdir(td) if f.endswith(".tmp")]
        check("atomic_text_save 原子写入且无 .tmp 残留",
              os.path.isfile(csv_out) and not csv_tmp)

        img_dir = os.path.join(td, "images")
        os.makedirs(img_dir, exist_ok=True)
        rels = []
        for i in range(4):
            rel = f"s0/f_{i}.jpg"
            os.makedirs(os.path.join(img_dir, "s0"), exist_ok=True)
            img = np.full((60, 80, 3), (20 * i, 100, 200), dtype=np.uint8)
            cv2.imwrite(os.path.join(img_dir, rel), img)
            rels.append(rel)

        prefix = os.path.join(td, "pack_ok")
        store = t4.PackedJpegStore(img_dir, rels, None, prefix)
        tmp_left = [f for f in os.listdir(td) if ".tmp" in f]
        check("PackedJpegStore._build 原子写入带 manifest 且 size 匹配",
              not tmp_left
              and os.path.isfile(f"{prefix}.bin")
              and os.path.isfile(f"{prefix}.offsets.npy")
              and os.path.isfile(f"{prefix}.paths.json")
              and os.path.isfile(f"{prefix}.manifest.json")
              and int(store.offsets[-1]) == os.path.getsize(f"{prefix}.bin")
              and store.get("s0/f_1.jpg").shape == (180, 320, 3))

        # 破坏 offsets 与 manifest 摘要一致性时，复用检查应拒绝混杂文件并自动安全重建
        store.close()
        corrupt_off = store.offsets.copy()
        corrupt_off[-1] += 123
        np.save(f"{prefix}.offsets.npy", corrupt_off)
        rebuilt = t4.PackedJpegStore(img_dir, rels, None, prefix)
        check("PackedJpegStore 校验到 offsets/manifest 损坏后自动重建恢复",
              int(rebuilt.offsets[-1]) == os.path.getsize(f"{prefix}.bin")
              and rebuilt.get("s0/f_1.jpg").shape == (180, 320, 3))
        rebuilt.close()

        # 模拟中途缺图失败：不得发布半写成品或残留 .tmp
        bad_prefix = os.path.join(td, "pack_fail")
        failed = False
        try:
            t4.PackedJpegStore(img_dir, rels + ["s0/missing.jpg"], None, bad_prefix)
        except SystemExit:
            failed = True
        bad_artifacts = [f for f in os.listdir(td) if f.startswith("pack_fail") or f.endswith(".tmp")]
        check("中途读图失败不残留任何 pack_fail* 半成品或 .tmp",
              failed and not bad_artifacts, f"left={bad_artifacts}")


def test_p3_2_kmeans_and_safety_preset():
    print("[P3-2] K-Means 轨迹聚类与 SafetyFieldConfig 预设")
    rng = np.random.default_rng(7)
    s_fwd = np.linspace(8.0, 85.0, 9) / 50.0
    wps = []
    for k in range(8):
        end_lat = (-0.5 + k * (1.0 / 7.0))
        for _ in range(12):
            lat = end_lat * (s_fwd / s_fwd[-1]) ** 1.5 + rng.normal(0, 0.01, size=9)
            wps.append(np.stack([lat, s_fwd], axis=-1))
    wps = np.asarray(wps, dtype=np.float32)

    a1 = tcp3.kmeans_trajectories(wps, k=8, iters=30, seed=0)
    a2 = tcp3.kmeans_trajectories(wps, k=8, iters=30, seed=0)
    span = float(a1[:, -1, 0].max() - a1[:, -1, 0].min())
    near_lat = a1[:, :4, 0].mean(axis=1)
    expected_end_lat = np.array([-0.5 + k * (1.0 / 7.0) for k in range(8)], dtype=np.float32)
    center_fit_err = float(np.max(np.abs(a1[:, -1, 0] - expected_end_lat)))
    check("kmeans_trajectories 确定性、左→右排序、拟合植入模式中心 (<0.05)",
          a1.shape == (8, 9, 2)
          and np.allclose(a1, a2)
          and bool(np.all(np.diff(near_lat) >= -1e-6))
          and span > 0.7
          and center_fit_err < 0.05,
          f"span={span:.3f}, center_err={center_fit_err:.4f}")

    # 验证 wp_valid=1 但坐标含 NaN/Inf 的行会被过滤，绝不污染聚类
    rows = []
    for row_idx, is_nan in enumerate((False, True)):
        rec = {"wp_valid": 1.0}
        for wi in range(t4.N_WAYPOINTS):
            rec[f"wp{wi}_lat"] = float("nan") if (is_nan and wi == 0) else 0.1 * (row_idx + 1)
            rec[f"wp{wi}_fwd"] = float(8 + wi * 8) / 50.0
        rows.append(rec)
    ext_pts = tcp3.extract_gt_waypoints(pd.DataFrame(rows), include_mirror=True)
    check("extract_gt_waypoints 剔除 wp_valid=1 但含 NaN 的坏行",
          ext_pts.shape == (2, 9, 2) and bool(np.isfinite(ext_pts).all()),
          f"shape={ext_pts.shape}")

    cfg_default = sf4.SafetyFieldConfig()
    cfg_mm = sf4.SafetyFieldConfig.for_calibrated_multimodal(0.08)
    check("默认 conf_weight 保持 0.0 兼容旧权重，预设启用 0.08",
          cfg_default.conf_weight == 0.0 and abs(cfg_mm.conf_weight - 0.08) < 1e-9)

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        src_dir = os.path.join(td, "src")
        dst_dir = os.path.join(td, "dst")
        os.makedirs(src_dir, exist_ok=True)
        os.makedirs(dst_dir, exist_ok=True)
        ckpt_utils.atomic_json_save({"img_width": 320, "waypoint_norm_divisor": 50.0}, os.path.join(src_dir, "meta.json"))
        dst_meta = tcp3.sync_base_meta_json(os.path.join(src_dir, "model_v4_39.pt"), dst_dir)
        check("sync_base_meta_json 自动同步推理所需 meta.json",
              dst_meta is not None and os.path.isfile(dst_meta))


def test_p3_3_corridor_world_and_safety_v5():
    print("[P3-3] CorridorHeadV5 / CorridorWorldModelV5 与 SafetyFieldV5")
    wm = WorldModelV4(feature_dim=256, action_dim=2, lang_dim=64, hidden=64)
    ch = cw5.CorridorHeadV5(feature_dim=256, n_points=9, hidden=64, default_half_width=4.5)
    cwm = cw5.CorridorWorldModelV5(wm, ch)

    z = torch.randn(4, 256)
    c0, w0 = ch(z)
    check("未训练 CorridorHeadV5 严格输出 0m 中心与 4.5m 半宽",
          c0.shape == (4, 9) and w0.shape == (4, 9)
          and bool(torch.allclose(c0, torch.zeros_like(c0)))
          and bool(torch.allclose(w0, torch.full_like(w0, 4.5))))

    acts = torch.zeros(3, 4, 2)
    rc, rw = cwm.rollout_corridor(z, acts)
    check("rollout_corridor 输出形状 (3,4,9) 且有限",
          rc.shape == (3, 4, 9) and rw.shape == (3, 4, 9)
          and bool(torch.isfinite(rc).all() and torch.isfinite(rw).all()))

    # 梯度与伪标签损失校验（分别验证 center 与 width 均产生有效梯度与损失贡献）
    gt_c, gt_w = cw5.build_corridor_pseudo_targets(
        torch.randn(4, 9) * 3.0, torch.zeros(4))
    loss = cw5.corridor_loss(rc[0], rw[0], gt_c, gt_w, torch.ones(4))
    loss.backward()
    has_grad = any(p.grad is not None and float(p.grad.abs().sum()) > 0
                   for p in ch.parameters())

    c_fixed = rc[0].detach()
    w_probe = rw[0].detach().clone().requires_grad_(True)
    loss_w1 = cw5.corridor_loss(c_fixed, w_probe, gt_c, gt_w, torch.ones(4))
    loss_w1.backward()
    loss_w2 = cw5.corridor_loss(c_fixed, w_probe.detach() + 0.5, gt_c, gt_w, torch.ones(4))
    width_diff = float((loss_w2 - loss_w1.detach()).abs().item())
    width_grad = float(w_probe.grad.abs().sum().item()) if w_probe.grad is not None else 0.0
    check("corridor_loss 中心与宽度项均可微且宽度变化敏感",
          has_grad and width_diff > 1e-4 and width_grad > 0.0,
          f"width_diff={width_diff:.5f}, width_grad={width_grad:.5f}")

    with torch.no_grad():
        ch.eval()
        t0 = time.perf_counter()
        for _ in range(30):
            cwm.rollout_corridor(z[:1], acts[:, :1])
        dt_ms = (time.perf_counter() - t0) / 30 * 1000.0
    budget_ms = 25.0 if os.environ.get("CI") == "true" else 5.0
    check(f"3步走廊 rollout+解码单次 < {budget_ms:.0f}ms", dt_ms < budget_ms, f"{dt_ms:.3f}ms")

    # SafetyFieldV5: 弯道贴合未来走廊显著减轻误刹；偏离未来走廊仍判高风险
    fwd = np.linspace(8.0, 85.0, 9)
    lat_curve = 6.0 * (fwd / 85.0) ** 1.3
    trajs = np.stack([
        np.stack([lat_curve, fwd], axis=-1),       # #0 贴合弯道 (末点 6m)
        np.stack([np.zeros_like(fwd), fwd], axis=-1),  # #1 直行偏离弯道走廊
    ], axis=0)
    conf = np.zeros(2, dtype=np.float32)
    v4_sf = sf4.SafetyFieldV4()
    v5_sf = sf5.SafetyFieldV5()

    d_fallback = v5_sf.score_with_future_corridor(trajs, conf, speed=30.0)
    d_v4_ref = v4_sf.select_safest(trajs, conf, speed=30.0)
    check("未传未来走廊时 SafetyFieldV5 与 SafetyFieldV4 完全一致",
          d_fallback["idx"] == d_v4_ref["idx"]
          and abs(d_fallback["risk"] - d_v4_ref["risk"]) < 1e-6)

    d_v5_curve = v5_sf.score_with_future_corridor(
        trajs, conf, speed=30.0,
        corridor_center_m=lat_curve,
        corridor_half_w_m=np.full(9, 4.5, dtype=np.float32),
    )
    corr_risk_curve = v5_sf.corridor_violation_risk(trajs[0], lat_curve, np.full(9, 4.5))
    corr_risk_straight = v5_sf.corridor_violation_risk(trajs[1], lat_curve, np.full(9, 4.5))
    check("弯曲走廊选中弯道轨迹且显著低于偏离直行风险",
          d_v5_curve["idx"] == 0
          and d_v5_curve["risk"] < d_v4_ref["risks"][0]
          and corr_risk_curve < 1e-6
          and corr_risk_straight > 0.25,
          f"best={d_v5_curve['idx']}, v5_risk={d_v5_curve['risk']:.3f}, v4_curve={d_v4_ref['risks'][0]:.3f}, r_str={corr_risk_straight:.3f}")

    # 短走廊保护：预测长度 < 候选航点数时不得静默截断忽略后段风险
    short_r = v5_sf.corridor_violation_risk(trajs[0], lat_curve[:3], np.full(3, 4.5))
    short_risks, _ = v5_sf.score_trajectories_with_corridor(
        trajs, conf, speed=30.0,
        corridor_center_m=lat_curve[:3],
        corridor_half_w_m=np.full(3, 4.5),
    )
    check("短走廊不静默截断（保守返回最高走廊风险 1.0）",
          abs(short_r - 1.0) < 1e-6 and float(short_risks.min()) >= sf4.SafetyFieldConfig().corr_weight)

    # drive_v4.build_safety_field opt-in 接线校验
    sf_default, head_none = drive_v4.build_safety_field(sf4.SafetyFieldConfig(), v5_corridor_ckpt=None)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        tmp_ch = os.path.join(td, "ch_v5.pt")
        ckpt_utils.atomic_torch_save(ch.state_dict(), tmp_ch)
        sf_optin, head_loaded = drive_v4.build_safety_field(sf4.SafetyFieldConfig(), v5_corridor_ckpt=tmp_ch)
    with torch.no_grad():
        c_live, hw_live = head_loaded(z[:1])
    live_dec = sf_optin.score_with_future_corridor(
        trajs, conf, speed=30.0,
        corridor_center_m=c_live[0].numpy(),
        corridor_half_w_m=hw_live[0].numpy(),
    )
    check("drive_v4.build_safety_field 默认 V4 / opt-in 加载 V5 并完成决策",
          type(sf_default) is sf4.SafetyFieldV4 and head_none is None
          and isinstance(sf_optin, sf5.SafetyFieldV5) and head_loaded is not None
          and live_dec["idx"] in (0, 1))


def test_p3_4_trained_weights_smoke(require_weights=False):
    global SKIP
    print("[P3-4] P3 重训多模态与 V5 走廊权重冒烟")
    mm_ckpt = os.path.join(ROOT, "data", "models", "run_p3_multimodal", "model_v4_multimodal.pt")
    mm_meta = os.path.join(ROOT, "data", "models", "run_p3_multimodal", "multimodal_train_meta.json")
    mm_infer_meta = os.path.join(ROOT, "data", "models", "run_p3_multimodal", "meta.json")
    corr_ckpt = os.path.join(ROOT, "data", "models", "run_v5_corridor", "corridor_head_v5.pt")
    corr_meta = os.path.join(ROOT, "data", "models", "run_v5_corridor", "corridor_train_meta.json")

    if not all(os.path.isfile(p) for p in (mm_ckpt, mm_meta, corr_ckpt, corr_meta)):
        if require_weights:
            check("P3 训练权重与元数据全部存在", False, "缺少权重或元数据文件")
        else:
            SKIP += 1
            print("  [SKIP] 尚未生成完整 P3 权重/元数据（传入 --require-weights 可强制失败）")
        return

    check("run_p3_multimodal 目录自包含推理用 meta.json", os.path.isfile(mm_infer_meta))

    with open(mm_meta, encoding="utf-8") as f:
        m_info = json.load(f)
    with open(corr_meta, encoding="utf-8") as f:
        c_info = json.load(f)
    check("multimodal_train_meta.json 记录锚点横向跨度 > 5m",
          float(m_info.get("anchors_lat_span_m", 0.0)) > 5.0,
          f"span={m_info.get('anchors_lat_span_m')}")
    check("corridor_train_meta.json 走廊中心 MAE 显著优于静态 0m 基线",
          c_info.get("val_pred_center_mae_m", 999.0) < c_info.get("val_static_zero_center_mae_m", 0.0),
          f"pred={c_info.get('val_pred_center_mae_m')} vs static={c_info.get('val_static_zero_center_mae_m')}")

    m_mm = DrivingNetV4(n_line_outputs=3, frame_stack=3, n_waypoints=9, n_slip_outputs=6).eval()
    m_mm.load_state_dict(ckpt_utils.load_checkpoint_state_dict(mm_ckpt), strict=True)
    x = torch.rand(2, 9, 180, 320)
    st = torch.tensor([[0.4, 0.0, 0.2], [0.6, 0.0, -0.1]], dtype=torch.float32)
    with torch.no_grad():
        out_mm, aux_mm = m_mm(x, st, return_aux=True)
        cmd0 = m_mm.command_embedding(0).expand(2, -1)
        out_mm_cmd, aux_mm_cmd = m_mm(x, st, lang_emb=cmd0, return_aux=True)
    traj_span = float((aux_mm["traj"][0, :, -1, 0].max() - aux_mm["traj"][0, :, -1, 0].min()) * 50.0)
    traj_span_cmd = float((aux_mm_cmd["traj"][0, :, -1, 0].max() - aux_mm_cmd["traj"][0, :, -1, 0].min()) * 50.0)
    check("多模态 model_v4_multimodal.pt 无条件与默认指令输出有限且跨度 > 2m",
          bool(torch.isfinite(out_mm).all() and torch.isfinite(out_mm_cmd).all())
          and traj_span > 2.0 and traj_span_cmd > 2.0,
          f"span_uncond={traj_span:.2f}m, span_cmd0={traj_span_cmd:.2f}m")

    base_v4 = os.path.join(ROOT, "data", "models", "run_v4", "model_v4_39.pt")
    if os.path.isfile(base_v4):
        m_base = DrivingNetV4(n_line_outputs=3, frame_stack=3, n_waypoints=9, n_slip_outputs=6).eval()
        m_base.load_state_dict(ckpt_utils.load_checkpoint_state_dict(base_v4), strict=False)
        with torch.no_grad():
            out_base = m_base(x, st)
            out_base_cmd = m_base(x, st, lang_emb=m_base.command_embedding(0).expand(2, -1))
        max_diff = float(max((out_mm - out_base).abs().max(), (out_mm_cmd - out_base_cmd).abs().max()))
        check("多模态模型 40 维主控输出与 model_v4_39.pt 逐位一致", max_diff < 1e-5, f"max_diff={max_diff:.2e}")

    ch = cw5.CorridorHeadV5().eval()
    ch.load_state_dict(ckpt_utils.load_checkpoint_state_dict(corr_ckpt), strict=True)
    with torch.no_grad():
        c_out, w_out = ch(aux_mm["fc1"])
    check("corridor_head_v5.pt 前向输出有限且半宽在 [2, 10]m",
          bool(torch.isfinite(c_out).all() and torch.isfinite(w_out).all())
          and float(w_out.min()) >= 2.0 and float(w_out.max()) <= 10.0)


def main():
    p = argparse.ArgumentParser(description="P3 专项回归测试")
    p.add_argument("--require-weights", action="store_true",
                   help="若缺少训练后的 P3 权重/元数据则直接判 FAIL（等价 REQUIRE_P3_WEIGHTS=1）")
    args = p.parse_args()
    req = args.require_weights or os.environ.get("REQUIRE_P3_WEIGHTS") == "1"

    test_p3_1_ckpt_utils_and_atomic_pack()
    test_p3_2_kmeans_and_safety_preset()
    test_p3_3_corridor_world_and_safety_v5()
    test_p3_4_trained_weights_smoke(require_weights=req)
    print(f"\nP3 测试总计: {PASS} 通过, {SKIP} 跳过, {FAIL} 失败")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
