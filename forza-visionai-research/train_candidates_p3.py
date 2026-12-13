# -*- coding: utf-8 -*-
"""P3-2 多模态候选轨迹破塌缩训练器（K-Means 先验锚点 + Winner-Take-All + 置信度校准）。

背景:
  eval_p2_calibration.py 实测现有 K=8 候选几乎塌缩到同一路径（Oracle 与 Mean 仅差 ~0.02m）。
策略:
  1) 从干净训练集的真实 GT 航点 (N, 9, 2) 做零依赖 K-Means++ 聚类（含镜像对称增强），
     得到覆盖左急弯/左缓弯/直行/右缓弯/右急弯的 K=8 多模态先验锚点；
  2) 严格冻结 backbone 与 40 维主控头（主控输出与 base_ckpt 逐位一致，零回归风险）；
  3) 仅训练 CandidateTrajectoryHead：Winner-Take-All 仅回归最优候选 + 锚点偏移约束 +
     近中场横向多样性间隔正则 + 锐化温度置信度 KL(q‖p) 校准。

用法:
    python train_candidates_p3.py --steps 3000 --batch-size 64
"""

import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import eval_p2_calibration as evalp2
import train_fh6 as tfh6
import train_v4 as t4
from ckpt_utils import (
    atomic_json_save,
    atomic_numpy_save,
    atomic_torch_save,
    file_sha256,
    load_checkpoint_state_dict,
)
from model_v4 import DrivingNetV4


def _wp_columns():
    cols = []
    for i in range(t4.N_WAYPOINTS):
        cols.extend([f"wp{i}_lat", f"wp{i}_fwd"])
    return cols


def finite_wp_mask(df) -> np.ndarray:
    """筛选 wp_valid > 0.5 且全部航点坐标均为有限数值的样本掩码。"""
    cols = _wp_columns()
    wp_vals = df[cols].to_numpy(dtype=np.float32)
    valid_flag = df["wp_valid"].to_numpy() > 0.5
    return valid_flag & np.isfinite(wp_vals).all(axis=1)


def extract_gt_waypoints(df, include_mirror: bool = True) -> np.ndarray:
    """从派生列后的 DataFrame 提取有效且有限的航点 (N, 9, 2)，可选拼入左右镜像扩充。"""
    ok = finite_wp_mask(df)
    if not np.any(ok):
        raise ValueError("数据集中无 wp_valid > 0.5 且坐标有限的有效航点样本")
    pts = df.loc[ok, _wp_columns()].to_numpy(dtype=np.float32).reshape(-1, t4.N_WAYPOINTS, 2)
    if include_mirror:
        mir = pts.copy()
        mir[:, :, 0] = -mir[:, :, 0]
        pts = np.concatenate([pts, mir], axis=0)
    return pts


def kmeans_trajectories(waypoints: np.ndarray, k: int = 8,
                        iters: int = 30, seed: int = 0) -> np.ndarray:
    """零 SciPy/sklearn 依赖的 K-Means++ 轨迹聚类，返回按左→右排序的 (K, T, 2) 锚点。"""
    if waypoints.ndim != 3:
        raise ValueError(f"waypoints 维度须为 3 (N,T,2)，收到 {waypoints.shape}")
    n, t_pts, d = waypoints.shape
    if n < k:
        raise ValueError(f"有效航点样本数 ({n}) 少于聚类数 k={k}")
    x = waypoints.reshape(n, t_pts * d).astype(np.float64)
    rng = np.random.default_rng(seed)

    # 若样本过多先子采样 40k 做聚类，兼具精度与 <1s 耗时
    if n > 40000:
        sub_idx = rng.choice(n, size=40000, replace=False)
        x_fit = x[sub_idx]
    else:
        x_fit = x

    # K-Means++ 初始化
    centers = np.empty((k, t_pts * d), dtype=np.float64)
    first_idx = int(rng.integers(len(x_fit)))
    centers[0] = x_fit[first_idx]
    min_d2 = np.sum((x_fit - centers[0]) ** 2, axis=1)
    for c_idx in range(1, k):
        tot = float(min_d2.sum())
        if tot <= 1e-12:
            pick = int(rng.integers(len(x_fit)))
        else:
            probs = min_d2 / tot
            pick = int(rng.choice(len(x_fit), p=probs))
        centers[c_idx] = x_fit[pick]
        d2_new = np.sum((x_fit - centers[c_idx]) ** 2, axis=1)
        min_d2 = np.minimum(min_d2, d2_new)

    # Lloyd 迭代
    for _ in range(iters):
        dists = np.sum((x_fit[:, None, :] - centers[None, :, :]) ** 2, axis=-1)
        assign = np.argmin(dists, axis=1)
        new_centers = np.empty_like(centers)
        for j in range(k):
            mask = assign == j
            if np.any(mask):
                new_centers[j] = x_fit[mask].mean(axis=0)
            else:
                # 空簇重定位到距各自当前中心最远的点
                nearest_d2 = dists[np.arange(len(x_fit)), assign]
                new_centers[j] = x_fit[int(np.argmax(nearest_d2))]
        if np.allclose(new_centers, centers, atol=1e-6):
            centers = new_centers
            break
        centers = new_centers

    anchors = centers.reshape(k, t_pts, d).astype(np.float32)
    # 按近中场横向均值从左到右排序，确保 K 条模态顺序确定
    lat_order = np.argsort(anchors[:, :min(4, t_pts), 0].mean(axis=1))
    return anchors[lat_order]


def multimodal_candidate_loss(pred_traj: torch.Tensor, conf_logits: torch.Tensor,
                              wp_gt: torch.Tensor, anchors: torch.Tensor,
                              conf_tau: float = 20.0,
                              anchor_weight: float = 0.05,
                              diversity_weight: float = 0.30,
                              diversity_margin: float = 0.06):
    """Winner-Take-All 轨迹回归 + 锚点紧约束 + 横向多样性正则 + 锐化 KL 校准。"""
    # d: (B, K) 每条候选与 GT 的坐标平均 L1
    d = (pred_traj - wp_gt.unsqueeze(1)).abs().mean(dim=(-2, -1))
    best_idx = d.argmin(dim=1)
    traj_loss = d.gather(1, best_idx.unsqueeze(1)).mean()

    anchor_reg = (pred_traj - anchors.unsqueeze(0)).abs().mean()

    near_lat = pred_traj[..., :min(5, pred_traj.shape[2]), 0]  # (B, K, 5)
    pw = (near_lat.unsqueeze(2) - near_lat.unsqueeze(1)).abs().mean(dim=-1)
    k_cand = pred_traj.shape[1]
    off = ~torch.eye(k_cand, dtype=torch.bool, device=pred_traj.device)
    div_loss = torch.relu(diversity_margin - pw.masked_select(off)).mean()

    q = torch.softmax(-d.detach() * conf_tau, dim=1)
    conf_loss = F.kl_div(F.log_softmax(conf_logits, dim=1), q, reduction="batchmean")

    total = (
        traj_loss
        + conf_loss
        + anchor_weight * anchor_reg
        + diversity_weight * div_loss
    )
    return total, {
        "traj_wta": float(traj_loss.item()),
        "conf_kl": float(conf_loss.item()),
        "anchor_reg": float(anchor_reg.item()),
        "div": float(div_loss.item()),
    }


def _eval_multimodal(model, val_loader, device, max_batches=60,
                     lang_emb_single: torch.Tensor = None):
    was_train = model.candidate_head.training
    model.eval()
    line_hi = 2 + t4.N_LINE_OUTPUTS
    wp_hi = line_hi + 2 * t4.N_WAYPOINTS
    top1_ades, mean_ades, oracle_ades = [], [], []
    sample_spearmans = []
    all_conf, all_d = [], []
    with torch.no_grad():
        for bi, batch in enumerate(val_loader):
            if bi >= max_batches:
                break
            img, state, target, _lm, wp_mask, *_ = batch
            valid = wp_mask > 0.5
            if not valid.any():
                continue
            img = img[valid].to(device)
            state = state[valid].to(device)
            wp_gt = target[valid, line_hi:wp_hi].view(-1, t4.N_WAYPOINTS, 2).to(device)
            lang_b = (
                lang_emb_single.expand(img.shape[0], -1)
                if lang_emb_single is not None
                else None
            )
            _, aux = model(img, state, lang_emb=lang_b, return_aux=True)
            traj, conf = aux["traj"], aux["conf"]
            ade = torch.linalg.vector_norm(
                traj - wp_gt.unsqueeze(1), dim=-1
            ).mean(dim=-1) * t4.WAYPOINT_NORM_DIVISOR
            top1_idx = conf.argmax(dim=1)
            top1_ades.append(ade.gather(1, top1_idx.unsqueeze(1)).squeeze(1).cpu().numpy())
            mean_ades.append(ade.mean(dim=1).cpu().numpy())
            oracle_ades.append(ade.min(dim=1).values.cpu().numpy())
            d_l1 = (traj - wp_gt.unsqueeze(1)).abs().sum(dim=(-2, -1))
            probs = torch.softmax(conf, dim=1).cpu().numpy()
            neg_d = (-d_l1).cpu().numpy()
            for p_row, nd_row in zip(probs, neg_d):
                sample_spearmans.append(evalp2.spearman_1d(p_row, nd_row))
            all_conf.append(conf.cpu())
            all_d.append(d_l1.cpu())
    model.candidate_head.train(was_train)
    if not top1_ades:
        return {}
    return evalp2.compute_calibration_metrics(
        torch.cat(all_conf, dim=0),
        torch.cat(all_d, dim=0),
        sample_spearmans,
        float(np.mean(np.concatenate(top1_ades))),
        float(np.mean(np.concatenate(mean_ades))),
        float(np.mean(np.concatenate(oracle_ades))),
    )


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="P3-2 多模态候选轨迹破塌缩训练")
    p.add_argument("--dataset-dir", default="../data/dataset")
    p.add_argument("--index-file", default="auto")
    p.add_argument("--base-ckpt", default="../data/models/run_v4/model_v4_39.pt")
    p.add_argument("--out-dir", default="../data/models/run_p3_multimodal")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--conf-tau", type=float, default=20.0)
    p.add_argument("--anchor-weight", type=float, default=0.05)
    p.add_argument("--diversity-weight", type=float, default=0.30)
    p.add_argument("--diversity-margin", type=float, default=0.06)
    p.add_argument("--lang-cond-prob", type=float, default=0.75,
                   help="训练 batch 注入 VLA 指令嵌入的概率（对齐 drive_v4 默认 VLA 推理分布）")
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args(argv)


def sync_base_meta_json(base_ckpt: str, out_dir: str):
    """从 base_ckpt 所在目录（或其上层）复制推理所需的 meta.json 到 out_dir，保证目录自包含。"""
    base_dir = os.path.dirname(os.path.abspath(base_ckpt))
    candidates = [
        os.path.join(base_dir, "meta.json"),
        os.path.normpath(os.path.join(base_dir, "..", "meta.json")),
    ]
    for src in candidates:
        if os.path.isfile(src):
            with open(src, "r", encoding="utf-8") as f:
                meta = json.load(f)
            dst = os.path.join(out_dir, "meta.json")
            if os.path.abspath(src) != os.path.abspath(dst):
                atomic_json_save(meta, dst)
            return dst
    return None


def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    with tfh6.OutputDirLock(args.out_dir):
        return _train_locked(args)


def _train_locked(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bundle = tfh6.load_dataset_bundle(
        args.dataset_dir, index_file=args.index_file, drop_dirty=True)
    tr_df = bundle["train_df"]
    va_df = bundle["val_df"]
    train_wp_df = tr_df[finite_wp_mask(tr_df)].reset_index(drop=True)
    val_wp_df = va_df[finite_wp_mask(va_df)].reset_index(drop=True)
    if len(train_wp_df) == 0:
        raise ValueError("训练集无 wp_valid > 0.5 且坐标有限的样本，无法训练多模态候选头")
    print(f"[P3-2] 有效有限航点样本: 训练 {len(train_wp_df)} / 验证 {len(val_wp_df)}, device={device}")

    gt_wps = extract_gt_waypoints(train_wp_df, include_mirror=True)
    anchors = kmeans_trajectories(
        gt_wps, k=t4.V4_N_CANDIDATES, iters=30, seed=args.seed)
    lat_span_m = float((anchors[:, -1, 0].max() - anchors[:, -1, 0].min()) * t4.WAYPOINT_NORM_DIVISOR)
    print(f"[P3-2] K-Means K={t4.V4_N_CANDIDATES} 完成，最远航点横向跨度={lat_span_m:.2f}m, "
          f"各锚点末点 lat(m)={[round(float(a[-1, 0] * t4.WAYPOINT_NORM_DIVISOR), 1) for a in anchors]}")

    model = DrivingNetV4(
        n_line_outputs=t4.N_LINE_OUTPUTS, frame_stack=t4.FRAME_STACK,
        n_waypoints=t4.N_WAYPOINTS, n_slip_outputs=t4.N_SLIP_OUTPUTS,
        n_candidates=t4.V4_N_CANDIDATES,
        v4_world_hidden=t4.V4_WORLD_HIDDEN,
    ).to(device)
    sd = load_checkpoint_state_dict(args.base_ckpt, device=device)
    model.load_state_dict(sd, strict=False)

    # 严格冻结 backbone 与主控 40 维输出头（保证主策略零退化），仅训练 candidate_head
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    for p in model.candidate_head.parameters():
        p.requires_grad_(True)
    model.candidate_head.train(True)

    with torch.no_grad():
        model.candidate_head.anchors.copy_(torch.from_numpy(anchors).to(device))
        nn.init.normal_(model.candidate_head.traj_out.weight, std=0.002)
        nn.init.normal_(model.candidate_head.traj_out.bias, std=0.002)
        nn.init.zeros_(model.candidate_head.conf_out.weight)
        nn.init.zeros_(model.candidate_head.conf_out.bias)
        cmd_embs = model.precompute_command_embeddings().detach()

    train_ds = t4.DrivingDataset(
        train_wp_df, augment=True, packed_store=bundle["store"],
        prev_throttle_augment_prob=0.0, command_training=False, return_next=False)
    val_ds = t4.DrivingDataset(
        val_wp_df, augment=False, packed_store=bundle["store"],
        prev_throttle_augment_prob=0.0, command_training=False, return_next=False)
    use_drop_last = len(train_ds) >= args.batch_size
    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=False,
        persistent_workers=args.num_workers > 0, drop_last=use_drop_last)
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=0, pin_memory=False)

    opt = torch.optim.AdamW(
        model.candidate_head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, args.steps), eta_min=args.lr * 0.1)

    line_hi = 2 + t4.N_LINE_OUTPUTS
    wp_hi = line_hi + 2 * t4.N_WAYPOINTS
    train_iter = iter(train_loader)
    t0 = time.perf_counter()
    hist = []
    for step in range(1, args.steps + 1):
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            batch = next(train_iter)
        img, state, target, *_ = batch
        img = img.to(device)
        state = state.to(device)
        wp_gt = target[:, line_hi:wp_hi].view(-1, t4.N_WAYPOINTS, 2).to(device)

        batch_lang = None
        if random.random() < args.lang_cond_prob:
            bsz = img.shape[0]
            if random.random() < 0.6:
                batch_lang = cmd_embs[0:1].expand(bsz, -1)
            else:
                r_idx = torch.randint(0, cmd_embs.shape[0], (bsz,), device=device)
                batch_lang = cmd_embs[r_idx]

        with torch.no_grad():
            _, aux = model(img, state, lang_emb=batch_lang, return_aux=True)
        feat = aux["fc1"].detach()
        pred_traj, conf_logits = model.candidate_head(feat, state, lang_emb=batch_lang)
        loss, m = multimodal_candidate_loss(
            pred_traj, conf_logits, wp_gt, model.candidate_head.anchors,
            conf_tau=args.conf_tau, anchor_weight=args.anchor_weight,
            diversity_weight=args.diversity_weight, diversity_margin=args.diversity_margin,
        )
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.candidate_head.parameters(), 5.0)
        opt.step()
        scheduler.step()

        hist.append({"step": step, "loss": round(float(loss.item()), 4), **m})
        if step % 200 == 0 or step == 1 or step == args.steps:
            el = time.perf_counter() - t0
            print(f"step {step:4d}/{args.steps}  loss={loss.item():.4f}  "
                  f"wta={m['traj_wta']:.4f}  kl={m['conf_kl']:.4f}  "
                  f"div={m['div']:.4f}  {el:.0f}s", flush=True)

    val_calib = _eval_multimodal(model, val_loader, device, lang_emb_single=None)
    val_calib_cmd0 = _eval_multimodal(model, val_loader, device, lang_emb_single=cmd_embs[0:1])
    print(f"[P3-2] 验证校准汇总(uncond): {val_calib}", flush=True)
    print(f"[P3-2] 验证校准汇总(cmd0)  : {val_calib_cmd0}", flush=True)

    anchors_path = os.path.join(args.out_dir, "anchors_kmeans.npy")
    mm_ckpt_path = os.path.join(args.out_dir, "model_v4_multimodal.pt")
    head_ckpt_path = os.path.join(args.out_dir, "candidate_head.pt")
    meta_path = os.path.join(args.out_dir, "multimodal_train_meta.json")
    run_id = f"{os.getpid()}_{time.time_ns()}"

    atomic_numpy_save(anchors, anchors_path)
    atomic_torch_save(model.state_dict(), mm_ckpt_path)
    atomic_torch_save(model.candidate_head.state_dict(), head_ckpt_path)
    synced_meta = sync_base_meta_json(args.base_ckpt, args.out_dir)
    sha_map = {
        "anchors_kmeans.npy": file_sha256(anchors_path),
        "model_v4_multimodal.pt": file_sha256(mm_ckpt_path),
        "candidate_head.pt": file_sha256(head_ckpt_path),
    }
    if synced_meta and os.path.isfile(synced_meta):
        sha_map["meta.json"] = file_sha256(synced_meta)
    atomic_json_save({
        "run_id": run_id,
        "base_ckpt": args.base_ckpt,
        "dataset_dir": args.dataset_dir,
        "index_file": os.path.basename(bundle["index_path"]),
        "steps": args.steps,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "conf_tau": args.conf_tau,
        "anchor_weight": args.anchor_weight,
        "diversity_weight": args.diversity_weight,
        "diversity_margin": args.diversity_margin,
        "lang_cond_prob": args.lang_cond_prob,
        "anchors_end_lat_m": [round(float(a[-1, 0] * t4.WAYPOINT_NORM_DIVISOR), 2) for a in anchors],
        "anchors_lat_span_m": round(lat_span_m, 2),
        "val_calibration": val_calib,
        "val_calibration_default_cmd": val_calib_cmd0,
        "artifacts_sha256": sha_map,
        "hist_tail": hist[-10:],
    }, meta_path)
    print(f"[P3-2] 多模态权重已原子发布至 {args.out_dir} (run_id={run_id})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
