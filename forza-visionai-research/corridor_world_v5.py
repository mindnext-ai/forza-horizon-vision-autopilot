# -*- coding: utf-8 -*-
"""P3-3 WoTE-lite 未来可行驶走廊世界模型（V5 增量模块，不改 V4 核心逻辑）。

设计来源:
  docs/plans/2026-08-14-v5-low-latency-design.md §P0-1 (WoTE)
核心思想:
  - 现有 V4 世界模型只预测潜特征 z_{t+k}；本模块增加轻量 CorridorHeadV5，
    把潜特征解码为前向 9 个弧长处的“未来可行驶走廊中心线 center_lat_m 与半宽 half_width_m”。
  - 零先验/门控初始化：未训练时 center_lat_m == 0.0m、half_width_m == 4.5m，
    与 V4 静态直道走廊完全恒等，保证向后兼容与安全。
  - 训练完全自监督：利用现有数据集的真实航点横向偏移与 norm_line 构造“路径偏移走廊先验”
    伪标签，无需任何人工新标注；注意该输出表征历史轨迹周围的曲率收缩走廊先验，而非像素级路缘分隔边界。

用法:
    python corridor_world_v5.py --steps 2500 --batch-size 64
"""

import argparse
import json
import os
import random
import sys
import time
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class CorridorHeadV5(nn.Module):
    """潜特征 z (B, d) -> 未来可行驶走廊 (center_lat_m (B, T), half_width_m (B, T))。"""

    def __init__(self, feature_dim: int = 256, n_points: int = 9,
                 hidden: int = 64, default_half_width: float = 4.5):
        super().__init__()
        self.feature_dim = feature_dim
        self.n_points = n_points
        self.default_half_width = float(default_half_width)
        self.backbone = nn.Sequential(
            nn.Linear(feature_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden),
            nn.ReLU(inplace=True),
        )
        self.center_out = nn.Linear(hidden, n_points)
        self.width_out = nn.Linear(hidden, n_points)
        # 零初始化中心预测与半宽门控：未训练时严格输出 0.0m 中心与 default_half_width (4.5m)
        nn.init.zeros_(self.center_out.weight)
        nn.init.zeros_(self.center_out.bias)
        nn.init.normal_(self.width_out.weight, std=0.01)
        nn.init.zeros_(self.width_out.bias)
        self.width_gate = nn.Parameter(torch.zeros(()))

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.backbone(z)
        center_lat_m = self.center_out(h)
        delta_w = self.width_out(h)
        half_width_m = torch.clamp(
            self.default_half_width + self.width_gate * delta_w,
            min=2.0,
            max=10.0,
        )
        return center_lat_m, half_width_m


class CorridorWorldModelV5(nn.Module):
    """组合 WorldModelV4 潜空间 rollout 与 CorridorHeadV5 物理走廊解码。"""

    def __init__(self, world_model: nn.Module, corridor_head: CorridorHeadV5):
        super().__init__()
        self.world_model = world_model
        self.corridor_head = corridor_head

    def rollout_corridor(
        self,
        z0: torch.Tensor,
        actions: torch.Tensor,
        lang_emb: torch.Tensor = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """从 z0 起沿 actions (T, B, 2) 推演未来走廊，返回 (center_seq, half_w_seq) (T, B, 9)。"""
        z_preds, _ = self.world_model.rollout(z0, actions, lang_emb=lang_emb)
        t_steps, b_sz, feat_dim = z_preds.shape
        centers, half_ws = self.corridor_head(z_preds.reshape(t_steps * b_sz, feat_dim))
        n_pts = self.corridor_head.n_points
        return centers.view(t_steps, b_sz, n_pts), half_ws.view(t_steps, b_sz, n_pts)


def build_corridor_pseudo_targets(
    wp_lat_m: torch.Tensor,
    norm_line: torch.Tensor,
    base_half_width: float = 4.5,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """自监督构造路径偏移走廊先验伪标签 (gt_center_m, gt_half_width_m)。

    - 走廊中心取自真实弧长航点横向坐标 wp_lat_m (B, 9)；
    - 走廊半宽为基于弯道曲率与 norm_line 的启发式裕度 [3.2, 5.5]m（表征推荐走线偏移容忍度，
      而非视觉语义路缘分割边界）。
    """
    gt_center = wp_lat_m
    near_bend = wp_lat_m[:, :min(5, wp_lat_m.shape[1])].abs().max(
        dim=1, keepdim=True
    ).values
    curv_factor = torch.clamp(near_bend / 6.0, 0.0, 1.0)
    line_factor = torch.clamp(norm_line.abs().view(-1, 1), 0.0, 1.0)
    target_w = base_half_width + 0.5 - 1.1 * curv_factor - 0.6 * line_factor
    gt_half_w = torch.clamp(target_w, min=3.2, max=5.5).expand_as(gt_center)
    return gt_center, gt_half_w


def build_drivable_ground_grid(
    cam: dict,
    h: int = 48,
    w: int = 80,
    device="cpu",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """将 DrivableHead 输出分辨率 (48, 80) 的每个像素投影到车辆地面系 (lat_m, fwd_m, ground_mask)。"""
    from depth_v4 import pixel_rays

    rays, _ = pixel_rays(h, w, cam, device)
    ground_mask = rays[1] < -1e-3
    t_plane = -float(cam["cam_height"]) / rays[1].clamp(max=-1e-3)
    lat_m = t_plane * rays[0]
    fwd_m = t_plane * rays[2] - float(cam["cam_back"])
    ground_mask = ground_mask & (fwd_m >= 2.0) & (fwd_m <= 110.0)
    return lat_m, fwd_m, ground_mask


def extract_drivable_corridor_targets(
    drivable_probs: torch.Tensor,
    wp_lat_m: torch.Tensor,
    norm_line: torch.Tensor,
    lat_grid_m: torch.Tensor,
    fwd_grid_m: torch.Tensor,
    ground_mask: torch.Tensor,
    arc_dists=(8.0, 12.0, 17.0, 23.0, 30.0, 40.0, 52.0, 66.0, 85.0),
    prob_thresh: float = 0.5,
    min_half_w: float = 2.2,
    max_half_w: float = 8.5,
    cluster_gap_m: float = 2.5,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """从 DrivableHead 概率图 (B, H, W) 提取各前向弧长处的真实路缘走廊中心与半宽。

    对每个前向弧长带 d_k：
      1) 收集地面带内 drivable_probs > prob_thresh 的像素横向坐标；
      2) 按横向间隔 > cluster_gap_m 拆分为连通道路簇，取距离录制航点 wp_lat_m[b, k] 最近的簇；
      3) 若簇宽 >= 2.0m 且点数 >= 3，则产出真实路缘 (center, half_w) 并记 obs_mask=1；
      4) 远视距/无观测带自动回退到 build_corridor_pseudo_targets（obs_mask=0）。
    """
    fb_c, fb_hw = build_corridor_pseudo_targets(wp_lat_m, norm_line)
    gt_c = fb_c.clone()
    gt_hw = fb_hw.clone()
    bsz, n_pts = wp_lat_m.shape
    obs_mask = torch.zeros_like(wp_lat_m)

    probs_flat = drivable_probs.reshape(bsz, -1).detach().cpu().numpy()
    wp_np = wp_lat_m.detach().cpu().numpy()
    fwd_flat = fwd_grid_m.reshape(-1).detach().cpu().numpy()
    lat_flat = lat_grid_m.reshape(-1).detach().cpu().numpy()
    g_flat = ground_mask.reshape(-1).detach().cpu().numpy()

    band_indices = []
    band_lats = []
    for d_k in arc_dists[:n_pts]:
        # 收窄前向带至 [0.88, 1.14]，减少远距弯道弧线混叠带来的假路宽展宽
        m = g_flat & (fwd_flat >= d_k * 0.88) & (fwd_flat <= d_k * 1.14)
        idx = np.flatnonzero(m)
        band_indices.append(idx)
        band_lats.append(lat_flat[idx])

    gt_c_np = gt_c.detach().cpu().numpy()
    gt_hw_np = gt_hw.detach().cpu().numpy()
    obs_np = np.zeros((bsz, n_pts), dtype=np.float32)

    for b in range(bsz):
        p_row = probs_flat[b]
        for k in range(n_pts):
            idx = band_indices[k]
            if idx.size == 0:
                continue
            sel = p_row[idx] > prob_thresh
            if int(np.sum(sel)) < 3:
                continue
            lats = np.sort(band_lats[k][sel])
            splits = np.flatnonzero(np.diff(lats) > cluster_gap_m)
            starts = np.concatenate(([0], splits + 1))
            ends = np.concatenate((splits + 1, [len(lats)]))

            anchor = float(wp_np[b, k])
            best_pair = None
            best_dist = float("inf")
            for s_i, e_i in zip(starts, ends):
                if e_i - s_i < 3:
                    continue
                lo = float(lats[s_i])
                hi = float(lats[e_i - 1])
                if hi - lo < 2.0:
                    continue
                dist = 0.0 if lo <= anchor <= hi else min(abs(anchor - lo), abs(anchor - hi))
                if dist < best_dist:
                    best_dist = dist
                    best_pair = (lo, hi)

            if best_pair is not None:
                lo, hi = best_pair
                gt_c_np[b, k] = 0.5 * (lo + hi)
                gt_hw_np[b, k] = float(np.clip(0.5 * (hi - lo), min_half_w, max_half_w))
                obs_np[b, k] = 1.0

    dev = wp_lat_m.device
    return (
        torch.from_numpy(gt_c_np).to(dev),
        torch.from_numpy(gt_hw_np).to(dev),
        torch.from_numpy(obs_np).to(dev),
    )


def corridor_loss(
    pred_center: torch.Tensor,
    pred_half_w: torch.Tensor,
    gt_center: torch.Tensor,
    gt_half_w: torch.Tensor,
    wp_mask: torch.Tensor,
    point_weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """按有效航点掩码（及可选逐点路缘观测权重）加权的走廊中心 + 宽度 SmoothL1 损失。"""
    m = wp_mask.view(-1, 1).float().expand_as(pred_center)
    if point_weights is not None:
        m = m * point_weights.float()
    denom = m.sum().clamp_min(1.0)
    l_c = (F.smooth_l1_loss(pred_center, gt_center, reduction="none") * m).sum() / denom
    l_w = (F.smooth_l1_loss(pred_half_w, gt_half_w, reduction="none") * m).sum() / denom
    return l_c + 0.5 * l_w


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="P3/P4 WoTE-lite 可行驶走廊世界模型头训练")
    p.add_argument("--dataset-dir", default="../data/dataset")
    p.add_argument("--index-file", default="auto")
    p.add_argument("--base-ckpt", default="../data/models/run_v4/model_v4_39.pt")
    p.add_argument("--drivable-ckpt", default="../data/models/run_drivable/drivable_head.pt",
                   help="DrivableHead 权重路径（存在时启用真实路缘监督；传 none 关闭回退纯航点伪标签）")
    p.add_argument("--cam-json", default="../data/overlay_cam.json")
    p.add_argument("--out-dir", default="../data/models/run_v5_corridor")
    p.add_argument("--steps", type=int, default=2500)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--rollout-consistency-weight", type=float, default=0.35)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args(argv)


def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    import train_fh6 as tfh6
    import train_v4 as t4
    from ckpt_utils import (
        atomic_json_save,
        atomic_torch_save,
        file_sha256,
        load_checkpoint_state_dict,
    )
    from model_v4 import DrivingNetV4

    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    with tfh6.OutputDirLock(args.out_dir):
        return _train_locked(
            args, tfh6, t4, atomic_json_save, atomic_torch_save,
            file_sha256, load_checkpoint_state_dict, DrivingNetV4,
        )


def _train_locked(args, tfh6, t4, atomic_json_save, atomic_torch_save,
                  file_sha256, load_checkpoint_state_dict, DrivingNetV4):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bundle = tfh6.load_dataset_bundle(
        args.dataset_dir, index_file=args.index_file, drop_dirty=True)
    wp_cols = []
    for i in range(t4.N_WAYPOINTS):
        wp_cols.extend([f"wp{i}_lat", f"wp{i}_fwd"])

    def _finite_mask(df):
        vals = df[wp_cols].to_numpy(dtype=np.float32)
        return (df["wp_valid"].to_numpy() > 0.5) & np.isfinite(vals).all(axis=1)

    train_wp_df = bundle["train_df"][_finite_mask(bundle["train_df"])].reset_index(drop=True)
    val_wp_df = bundle["val_df"][_finite_mask(bundle["val_df"])].reset_index(drop=True)
    if len(train_wp_df) == 0:
        raise ValueError("训练集无 wp_valid > 0.5 且坐标有限的样本，无法训练 V5 走廊头")
    print(f"[P3-3] 走廊头有效有限航点: 训练 {len(train_wp_df)} / 验证 {len(val_wp_df)}, device={device}")

    model = DrivingNetV4(
        n_line_outputs=t4.N_LINE_OUTPUTS, frame_stack=t4.FRAME_STACK,
        n_waypoints=t4.N_WAYPOINTS, n_slip_outputs=t4.N_SLIP_OUTPUTS,
        n_candidates=t4.V4_N_CANDIDATES,
        v4_world_hidden=t4.V4_WORLD_HIDDEN,
    ).to(device)
    model.load_state_dict(load_checkpoint_state_dict(args.base_ckpt, device=device), strict=False)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    corridor_head = CorridorHeadV5(
        feature_dim=t4.FC1_DIM, n_points=t4.N_WAYPOINTS, hidden=64, default_half_width=4.5
    ).to(device)
    corridor_wm = CorridorWorldModelV5(model.world_model, corridor_head)

    drivable_head = None
    conv7_box = [None]
    lat_grid_m = fwd_grid_m = ground_mask = None
    use_drivable = (
        args.drivable_ckpt
        and str(args.drivable_ckpt).lower() != "none"
        and os.path.isfile(args.drivable_ckpt)
    )
    cam_effective = None
    if use_drivable:
        from depth_v4 import load_cam_params
        from drivable_v4 import DrivableHead

        drivable_head = DrivableHead().to(device).eval()
        drivable_head.load_state_dict(
            load_checkpoint_state_dict(args.drivable_ckpt, device=device), strict=True
        )
        for p in drivable_head.parameters():
            p.requires_grad_(False)
        model.conv[7].register_forward_hook(lambda _m, _i, out: conv7_box.__setitem__(0, out))
        with torch.no_grad():
            _dummy_img = torch.zeros(1, t4.FRAME_STACK * 3, t4.IMG_HEIGHT, t4.IMG_WIDTH, device=device)
            model.forward_features(_dummy_img)
            _d_shape = drivable_head(conv7_box[0]).shape
        if not os.path.isfile(args.cam_json):
            print(f"[警告] 未找到相机标定文件 {args.cam_json}，已回退默认相机参数；路缘反投影可能存在系统偏差", flush=True)
        cam_effective = load_cam_params(args.cam_json)
        lat_grid_m, fwd_grid_m, ground_mask = build_drivable_ground_grid(
            cam_effective, h=int(_d_shape[-2]), w=int(_d_shape[-1]), device=device
        )
        print(f"[P4-1] 已挂载 DrivableHead 真实路缘监督 ({int(_d_shape[-2])}x{int(_d_shape[-1])}, cam={cam_effective}): {args.drivable_ckpt}")
    else:
        print("[P4-1] 未启用 DrivableHead，使用路径偏移伪标签训练")

    # 启用 DrivableHead 路缘监督时保持训练集不水平翻转，确保与 DrivableHead 训练视角完全一致
    train_ds = t4.DrivingDataset(
        train_wp_df, augment=(drivable_head is None), packed_store=bundle["store"],
        prev_throttle_augment_prob=0.0, command_training=False, return_next=True, n_future=0)
    val_ds = t4.DrivingDataset(
        val_wp_df, augment=False, packed_store=bundle["store"],
        prev_throttle_augment_prob=0.0, command_training=False, return_next=True, n_future=0)
    use_drop_last = len(train_ds) >= args.batch_size
    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=False,
        persistent_workers=args.num_workers > 0, drop_last=use_drop_last)
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=False)

    opt = torch.optim.AdamW(
        corridor_head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, args.steps), eta_min=args.lr * 0.1)

    line_lo = 2
    line_hi = line_lo + t4.N_LINE_OUTPUTS
    wp_hi = line_hi + 2 * t4.N_WAYPOINTS
    train_iter = iter(train_loader)
    t0 = time.perf_counter()

    corridor_head.train(True)
    for step in range(1, args.steps + 1):
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            batch = next(train_iter)
        img, state, target, _lm, wp_mask, _sm, _st, _cmd, next_img = batch
        img = img.to(device)
        next_img = next_img.to(device)
        state = state.to(device)
        target = target.to(device)
        wp_mask = wp_mask.to(device)

        wp_lat_m = target[:, line_hi:wp_hi].view(-1, t4.N_WAYPOINTS, 2)[..., 0] * t4.WAYPOINT_NORM_DIVISOR
        norm_line_now = target[:, line_lo]

        with torch.no_grad():
            z_t, _, _ = model.forward_features(img)
            conv7_t = conv7_box[0]
            z_next_real, _, _ = model.forward_features(next_img)
            z_next_pred = model.world_model(z_t, target[:, :2])
            if drivable_head is not None and conv7_t is not None:
                d_probs = torch.sigmoid(drivable_head(conv7_t)[:, 0])
                gt_c, gt_w, obs_mask = extract_drivable_corridor_targets(
                    d_probs, wp_lat_m, norm_line_now,
                    lat_grid_m, fwd_grid_m, ground_mask,
                    arc_dists=t4.WAYPOINT_ARC_DISTS_M,
                )
                pt_weights = torch.where(obs_mask > 0.5, 1.0, 0.35)
            else:
                gt_c, gt_w = build_corridor_pseudo_targets(wp_lat_m, norm_line_now)
                pt_weights = None

        pred_c, pred_w = corridor_head(z_t.detach())
        loss_cur = corridor_loss(pred_c, pred_w, gt_c, gt_w, wp_mask, point_weights=pt_weights)

        # 一致性训练：world_model rollout 出的未来潜特征与下一帧真实特征解码走廊对齐
        loss_cons = torch.tensor(0.0, device=device)
        if args.rollout_consistency_weight > 0:
            pred_c_next, pred_w_next = corridor_head(z_next_pred.detach())
            with torch.no_grad():
                tgt_c_next, tgt_w_next = corridor_head(z_next_real.detach())
            loss_cons = F.smooth_l1_loss(pred_c_next, tgt_c_next) + 0.5 * F.smooth_l1_loss(pred_w_next, tgt_w_next)

        loss = loss_cur + args.rollout_consistency_weight * loss_cons
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(corridor_head.parameters(), 5.0)
        opt.step()
        scheduler.step()

        if step % 200 == 0 or step == 1 or step == args.steps:
            el = time.perf_counter() - t0
            print(f"step {step:4d}/{args.steps}  loss={loss.item():.4f}  "
                  f"cur={loss_cur.item():.4f}  cons={loss_cons.item():.4f}  {el:.0f}s", flush=True)

    # 验证评估（对比静态 0m 直道基线 vs 预测走廊中心 MAE，以及有 DrivableHead 时的路缘边界误差）
    corridor_head.eval()
    static_errs, pred_errs, roll_cons_errs = [], [], []
    road_c_errs, road_w_errs, road_obs_ratios = [], [], []
    t_inf_ms = []
    with torch.no_grad():
        for bi, batch in enumerate(val_loader):
            if bi >= 60:
                break
            img, state, target, _lm, wp_mask, _sm, _st, _cmd, next_img = batch
            valid = wp_mask > 0.5
            if not valid.any():
                continue
            img = img[valid].to(device)
            next_img = next_img[valid].to(device)
            target = target[valid].to(device)
            wp_lat_m = target[:, line_hi:wp_hi].view(-1, t4.N_WAYPOINTS, 2)[..., 0] * t4.WAYPOINT_NORM_DIVISOR
            norm_line_v = target[:, line_lo]

            z_t, _, _ = model.forward_features(img)
            d_probs_v = (
                torch.sigmoid(drivable_head(conv7_box[0].clone())[:, 0])
                if drivable_head is not None and conv7_box[0] is not None
                else None
            )
            z_next_real, _, _ = model.forward_features(next_img)
            acts = target[:, :2].unsqueeze(0)  # 1 步 rollout (1, B, 2)

            if device.type == "cuda":
                torch.cuda.synchronize()
            ts = time.perf_counter()
            pred_c, pred_w = corridor_head(z_t)
            roll_c, _roll_w = corridor_wm.rollout_corridor(z_t, acts)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_inf_ms.append((time.perf_counter() - ts) * 1000.0)

            real_next_c, _ = corridor_head(z_next_real)
            static_errs.append(wp_lat_m.abs().mean().item())
            pred_errs.append((pred_c - wp_lat_m).abs().mean().item())
            roll_cons_errs.append((roll_c[0] - real_next_c).abs().mean().item())

            if d_probs_v is not None:
                gt_rc, gt_rw, obs_m = extract_drivable_corridor_targets(
                    d_probs_v, wp_lat_m, norm_line_v,
                    lat_grid_m, fwd_grid_m, ground_mask,
                    arc_dists=t4.WAYPOINT_ARC_DISTS_M,
                )
                road_obs_ratios.append(float(obs_m.mean().item()))
                if obs_m.sum() > 0:
                    m_b = obs_m > 0.5
                    road_c_errs.append(float((pred_c[m_b] - gt_rc[m_b]).abs().mean().item()))
                    road_w_errs.append(float((pred_w[m_b] - gt_rw[m_b]).abs().mean().item()))

    static_mae = float(np.mean(static_errs)) if static_errs else None
    pred_mae = float(np.mean(pred_errs)) if pred_errs else None
    roll_cons_mae = float(np.mean(roll_cons_errs)) if roll_cons_errs else None
    avg_ms = float(np.mean(t_inf_ms)) if t_inf_ms else None
    road_obs_ratio = float(np.mean(road_obs_ratios)) if road_obs_ratios else None
    road_c_mae = float(np.mean(road_c_errs)) if road_c_errs else None
    road_w_mae = float(np.mean(road_w_errs)) if road_w_errs else None
    print(f"[P4-1] 验证集走廊中心 MAE: 静态0m基线={static_mae:.3f}m -> "
          f"航点中心={pred_mae:.3f}m, rollout一致性MAE={roll_cons_mae:.3f}m, "
          f"走廊解码+rollout耗时={avg_ms:.3f}ms", flush=True)
    if road_c_mae is not None:
        print(f"[P4-1] DrivableHead 路缘观测覆盖率={road_obs_ratio:.1%}, "
              f"路缘中心MAE={road_c_mae:.3f}m, 半宽MAE={road_w_mae:.3f}m", flush=True)

    ckpt_path = os.path.join(args.out_dir, "corridor_head_v5.pt")
    meta_path = os.path.join(args.out_dir, "corridor_train_meta.json")
    run_id = f"{os.getpid()}_{time.time_ns()}"
    semantics = (
        "drivable_head_bev_road_edge_supervision"
        if drivable_head is not None
        else "path_deviation_prior_from_recorded_waypoints_and_heuristic_margin"
    )
    atomic_torch_save(corridor_head.state_dict(), ckpt_path)
    atomic_json_save({
        "run_id": run_id,
        "corridor_semantics": semantics,
        "base_ckpt": args.base_ckpt,
        "drivable_ckpt": args.drivable_ckpt if drivable_head is not None else None,
        "cam_params": cam_effective,
        "dataset_dir": args.dataset_dir,
        "index_file": os.path.basename(bundle["index_path"]),
        "steps": args.steps,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "val_static_zero_center_mae_m": round(static_mae, 4) if static_mae is not None else None,
        "val_pred_center_mae_m": round(pred_mae, 4) if pred_mae is not None else None,
        "val_rollout_consistency_mae_m": round(roll_cons_mae, 4) if roll_cons_mae is not None else None,
        "val_drivable_obs_ratio": round(road_obs_ratio, 4) if road_obs_ratio is not None else None,
        "val_drivable_center_mae_m": round(road_c_mae, 4) if road_c_mae is not None else None,
        "val_drivable_half_w_mae_m": round(road_w_mae, 4) if road_w_mae is not None else None,
        "avg_decode_plus_rollout_ms": round(avg_ms, 3) if avg_ms is not None else None,
        "corridor_head_sha256": file_sha256(ckpt_path),
    }, meta_path)
    print(f"[P4-1] V5 走廊头已原子发布至 {args.out_dir} (run_id={run_id})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
