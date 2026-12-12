# -*- coding: utf-8 -*-
"""P2 评估脚本：FH4/FH6 跨场景泛化与多候选轨迹置信度校准分析。

对比检查点:
  1) ../data/models/run_v4/model_v4_39.pt      (FH4 基线)
  2) ../data/models/run_fh6/model_v4_best.pt   (原纯 FH6 微调)
  3) ../data/models/run_p2_mixed/model_v4_best.pt (P2 FH4+FH6 混合训练)

输出每个模型在相同 FH4/FH6 验证集上的:
  - val_loss, val_steer_mae, val_throttle_mae
  - 候选轨迹 Top-1 置信度 ADE / K=8 均值 ADE / Oracle 最优 ADE（米）
  - softmax(conf) 与 -d 的样本内 Spearman 相关系数（均值、中位数及样本内归一化相关）
  - 温度搜索下的双向 KL 散度：KL(q ‖ p)（与训练损失同向）与 KL(p ‖ q)（正向 KL）

用法:
    python eval_p2_calibration.py
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

import train_v4 as t4
import train_fh6 as tfh6
from model_v4 import DrivingNetV4


def _rankdata_1d(a: np.ndarray) -> np.ndarray:
    """平均秩（处理并列值），零 SciPy 依赖。"""
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a), dtype=np.float64)
    sorted_a = a[order]
    n = len(a)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sorted_a[j + 1] == sorted_a[i]:
            j += 1
        avg_rank = 0.5 * (i + j)
        ranks[order[i:j + 1]] = avg_rank
        i = j + 1
    return ranks


def spearman_1d(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2:
        return 0.0
    rx = _rankdata_1d(x) - (len(x) - 1) / 2.0
    ry = _rankdata_1d(y) - (len(y) - 1) / 2.0
    denom = float(np.sqrt(np.sum(rx * rx) * np.sum(ry * ry)))
    if denom <= 1e-12:
        return 0.0
    return float(np.sum(rx * ry) / denom)


def compute_calibration_metrics(conf_t: torch.Tensor, d_t: torch.Tensor,
                                sample_spearmans: list,
                                top1_m: float, mean_m: float, oracle_m: float) -> dict:
    """汇总置信度排序相关性与双向 KL 温度校准指标（显式区分 KL(q‖p) 与 KL(p‖q)）。"""
    p = torch.softmax(conf_t, dim=1)
    log_p = F.log_softmax(conf_t, dim=1)
    best_temp_qp, best_kl_qp, kl_qp_t2 = None, float("inf"), None
    best_temp_pq, best_kl_pq, kl_pq_t2 = None, float("inf"), None
    for temp in (0.5, 1.0, 2.0, 4.0, 8.0, 16.0):
        q = torch.softmax(-d_t * temp, dim=1)
        # F.kl_div(log_p, q) = sum q * (log q - log p) = KL(q || p)，与训练损失同向
        kl_qp = float(F.kl_div(log_p, q, reduction="batchmean").item())
        # 正向 KL(p || q) = sum p * (log p - log q)
        kl_pq = float((p * (log_p - torch.log(q.clamp_min(1e-12)))).sum(dim=1).mean().item())
        if abs(temp - 2.0) < 1e-6:
            kl_qp_t2 = kl_qp
            kl_pq_t2 = kl_pq
        if kl_qp < best_kl_qp:
            best_kl_qp = kl_qp
            best_temp_qp = temp
        if kl_pq < best_kl_pq:
            best_kl_pq = kl_pq
            best_temp_pq = temp

    # 样本内零均值归一化后算跨样本 Spearman，避免直道/弯道绝对尺度混淆排序相关
    p_np = p.numpy()
    nd_np = (-d_t).numpy()
    p_norm = (p_np - p_np.mean(axis=1, keepdims=True)) / np.maximum(
        p_np.std(axis=1, keepdims=True), 1e-12)
    nd_norm = (nd_np - nd_np.mean(axis=1, keepdims=True)) / np.maximum(
        nd_np.std(axis=1, keepdims=True), 1e-12)
    return {
        "n_wp_samples": int(conf_t.shape[0]),
        "top1_ade_m": round(top1_m, 3),
        "mean_ade_m": round(mean_m, 3),
        "oracle_ade_m": round(oracle_m, 3),
        "top1_vs_mean_improve_pct": round(
            (mean_m - top1_m) / max(mean_m, 1e-6) * 100.0, 2),
        "sample_spearman_mean": round(float(np.mean(sample_spearmans)), 4),
        "sample_spearman_median": round(float(np.median(sample_spearmans)), 4),
        "within_sample_norm_spearman": round(
            spearman_1d(p_norm.reshape(-1), nd_norm.reshape(-1)), 4),
        "kl_q_to_p_t2": round(kl_qp_t2, 4) if kl_qp_t2 is not None else None,
        "best_temp_q_to_p": best_temp_qp,
        "best_kl_q_to_p": round(best_kl_qp, 4),
        "kl_p_to_q_t2": round(kl_pq_t2, 4) if kl_pq_t2 is not None else None,
        "best_temp_p_to_q": best_temp_pq,
        "best_kl_p_to_q": round(best_kl_pq, 4),
    }


def eval_checkpoint(ckpt_path: str, val_bundles: list, device: torch.device,
                    batch_size: int = 64, max_calib_batches: int = 80):
    model = DrivingNetV4(
        n_line_outputs=t4.N_LINE_OUTPUTS, frame_stack=t4.FRAME_STACK,
        n_waypoints=t4.N_WAYPOINTS, n_slip_outputs=t4.N_SLIP_OUTPUTS,
        n_candidates=t4.V4_N_CANDIDATES,
        v4_world_hidden=t4.V4_WORLD_HIDDEN,
    ).to(device).eval()
    sd = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(sd, strict=False)
    criterion = torch.nn.SmoothL1Loss(reduction="none")

    line_hi = 2 + t4.N_LINE_OUTPUTS
    wp_hi = line_hi + 2 * t4.N_WAYPOINTS
    out = {"ckpt": ckpt_path, "datasets": {}}

    for b in val_bundles:
        ds = t4.DrivingDataset(
            b["val_df"], augment=False, packed_store=b["store"],
            command_training=False, return_next=False)
        loader = torch.utils.data.DataLoader(
            ds, batch_size=batch_size, shuffle=False, num_workers=0)
        vloss, vmae, *_ = t4.run_epoch(
            model, loader, device, criterion, optimizer=None,
            tf_prob=0.0, mono_weight=0.0, use_commands=False, use_amp=False)

        # 候选轨迹与置信度校准分析
        top1_ades, mean_ades, oracle_ades = [], [], []
        sample_spearmans = []
        all_conf_chunks, all_d_chunks = [], []
        with torch.no_grad():
            for bi, batch in enumerate(loader):
                if bi >= max_calib_batches:
                    break
                img, state, target, _lm, wp_mask, *_ = batch
                valid = wp_mask > 0.5
                if not valid.any():
                    continue
                img = img[valid].to(device)
                state = state[valid].to(device)
                wp_gt = target[valid, line_hi:wp_hi].view(
                    -1, t4.N_WAYPOINTS, 2).to(device)
                _pred, aux = model(img, state, return_aux=True)
                traj = aux["traj"]          # (N,K,T,2)
                conf = aux["conf"]          # (N,K)

                # 欧氏 ADE（米）
                ade = torch.linalg.vector_norm(
                    traj - wp_gt.unsqueeze(1), dim=-1
                ).mean(dim=-1) * t4.WAYPOINT_NORM_DIVISOR  # (N,K)
                top1_idx = conf.argmax(dim=1)
                top1_ade = ade.gather(1, top1_idx.unsqueeze(1)).squeeze(1)
                top1_ades.append(top1_ade.cpu().numpy())
                mean_ades.append(ade.mean(dim=1).cpu().numpy())
                oracle_ades.append(ade.min(dim=1).values.cpu().numpy())

                # L1 距离（与 trajectory_matching_loss 口径一致）
                d_l1 = (traj - wp_gt.unsqueeze(1)).abs().sum(dim=(-2, -1))
                probs = torch.softmax(conf, dim=1).cpu().numpy()
                neg_d = (-d_l1).cpu().numpy()
                for p_row, nd_row in zip(probs, neg_d):
                    sample_spearmans.append(spearman_1d(p_row, nd_row))
                all_conf_chunks.append(conf.cpu())
                all_d_chunks.append(d_l1.cpu())

        calib = {}
        if top1_ades:
            top1_m = float(np.mean(np.concatenate(top1_ades)))
            mean_m = float(np.mean(np.concatenate(mean_ades)))
            oracle_m = float(np.mean(np.concatenate(oracle_ades)))
            conf_t = torch.cat(all_conf_chunks, dim=0)
            d_t = torch.cat(all_d_chunks, dim=0)
            calib = compute_calibration_metrics(
                conf_t, d_t, sample_spearmans, top1_m, mean_m, oracle_m
            )

        out["datasets"][b["name"]] = {
            "val_loss": round(float(vloss), 4),
            "val_steer_mae": round(float(vmae[0]), 4),
            "val_throttle_mae": round(float(vmae[1]), 4),
            "calibration": calib,
        }
    return out


def parse_args():
    p = argparse.ArgumentParser(description="P2 混合模型泛化与置信度校准评估")
    p.add_argument("--fh4-dir", default="../data/dataset")
    p.add_argument("--fh6-dir", default="../data/dataset_fh6")
    p.add_argument("--ckpts", nargs="+", default=[
        "../data/models/run_v4/model_v4_39.pt",
        "../data/models/run_fh6/model_v4_best.pt",
        "../data/models/run_p2_mixed/model_v4_best.pt",
    ])
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--max-calib-batches", type=int, default=80)
    p.add_argument("--out-json", default="../tmp/p2_eval_report.json")
    return p.parse_args()


def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[评估] 设备: {device}")

    val_bundles = []
    for tag, ddir in (("fh4", args.fh4_dir), ("fh6", args.fh6_dir)):
        b = tfh6.load_dataset_bundle(ddir, index_file="auto", ds_tag=None)
        b["name"] = tag
        val_bundles.append(b)

    results = []
    for ckpt in args.ckpts:
        if not os.path.isfile(ckpt):
            print(f"[跳过] 缺少检查点: {ckpt}")
            continue
        print(f"\n[评估] {ckpt}")
        res = eval_checkpoint(ckpt, val_bundles, device, args.batch_size,
                              args.max_calib_batches)
        results.append(res)
        for dname, d in res["datasets"].items():
            c = d["calibration"]
            print(
                f"  [{dname}] val_loss={d['val_loss']:.4f} "
                f"steer_mae={d['val_steer_mae']:.4f} thr_mae={d['val_throttle_mae']:.4f} | "
                f"ADE(top1/mean/oracle)={c.get('top1_ade_m')}/{c.get('mean_ade_m')}/{c.get('oracle_ade_m')}m "
                f"improve={c.get('top1_vs_mean_improve_pct')}% "
                f"spearman={c.get('sample_spearman_mean')} "
                f"norm_sp={c.get('within_sample_norm_spearman')} "
                f"kl_qp_t2={c.get('kl_q_to_p_t2')} bestT_qp={c.get('best_temp_q_to_p')} "
                f"kl_pq_t2={c.get('kl_p_to_q_t2')} bestT_pq={c.get('best_temp_p_to_q')}"
            )

    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n[评估] 报告已写入: {args.out_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
