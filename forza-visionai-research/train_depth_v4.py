# -*- coding: utf-8 -*-
"""P1a 深度头训练：遥测位姿自监督（backbone 冻结，仅训 DepthHead）。

用法:
    python train_depth_v4.py --steps 300 --batch-size 8      # 冒烟
    python train_depth_v4.py --steps 6000 --batch-size 16    # 正式
产物:
    ../data/models/run_depth/depth_head.pt   深度头权重
    ../tmp/depth_viz_*.png                   验证集深度图可视化
"""

import argparse
import glob
import json
import os
import random
import re
import sys
import time

import cv2
import numpy as np
import pandas as pd
import torch

from depth_v4 import (DrivingNetV4Depth, photometric_loss, pixel_rays,
                      build_pose_pairs, load_cam_params,
                      compute_plane_invdepth, _reproj_errs)
from calibrate_pixood import PackedReader

IMG_W, IMG_H = 320, 180
VIDEO_FPS = 60.0
PAIR_STRIDE_MULT = 2   # 训练对基线 = stride×2 = 0.2s，增强视差信号


def parse_args():
    p = argparse.ArgumentParser(description="深度辅助头训练（自监督光度）")
    p.add_argument("--dataset-dir", default="../data/dataset")
    p.add_argument("--index-file", default="auto",
                   help="索引文件名（auto 时若存在 index_clean.csv 则优先选用，否则 index.csv）")
    p.add_argument("--model-dir", default="../data/models/run_v4")
    p.add_argument("--model-file", default=None)
    p.add_argument("--out-dir", default="../data/models/run_depth")
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--smooth-weight", type=float, default=1e-4)
    p.add_argument("--plane-weight", type=float, default=0.3,
                   help="地面平面先验权重（含共识门控）")
    p.add_argument("--val-sessions", default="manual_lap_18",
                   help="逗号分隔的验证 session")
    p.add_argument("--viz-every", type=int, default=100)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def resolve_index_path(dataset_dir, index_file="auto"):
    """auto 模式下优先选用最新且非空的 index_clean.csv，若已过期则告警回退 index.csv。"""
    if index_file == "auto":
        clean_path = os.path.join(dataset_dir, "index_clean.csv")
        raw_path = os.path.join(dataset_dir, "index.csv")
        if os.path.isfile(clean_path):
            clean_empty = os.path.getsize(clean_path) == 0
            stale = (
                os.path.isfile(raw_path)
                and os.path.getmtime(raw_path) > os.path.getmtime(clean_path)
            )
            if not clean_empty and not stale:
                return clean_path
            reason = "为空" if clean_empty else "早于 index.csv（可能已追加新帧）"
            print(
                f"[警告] {clean_path} {reason}，自动回退使用 {raw_path}；建议重跑 filter_ood_frames.py",
                flush=True,
            )
            if os.path.isfile(raw_path):
                return raw_path
            return clean_path
        return raw_path
    return index_file if os.path.isabs(index_file) else os.path.join(dataset_dir, index_file)


def pick_model_file(model_dir, override=None):
    if override:
        return override if os.path.isabs(override) else os.path.join(model_dir, override)
    cands = glob.glob(os.path.join(model_dir, "model_v4_*.pt"))
    if not cands:
        raise SystemExit("无 model_v4_*.pt")
    numbered = []
    for p in cands:
        m = re.search(r"model_v4_(\d+)\.pt$", p)
        if m:
            numbered.append((int(m.group(1)), p))
    if numbered:
        return max(numbered, key=lambda x: x[0])[1]
    for fb in ("model_v4_best.pt", "model_v4_stopped.pt"):
        fb_path = os.path.join(model_dir, fb)
        if os.path.isfile(fb_path):
            return fb_path
    raise SystemExit("无可用的 model_v4 检查点")


def eval_val_photometric(model, val_pairs, batch_images, pose_dicts,
                         rays, cam, batch_size, device, max_samples=64, seed=0):
    if not val_pairs:
        return None
    was_train = model.depth_head.training
    model.depth_head.eval()
    rng = random.Random(seed)
    vals = rng.sample(range(len(val_pairs)), min(max_samples, len(val_pairs)))
    tot = []
    with torch.no_grad():
        for i in range(0, len(vals), batch_size):
            s, t, pose = batch_images(vals[i:i + batch_size], val_pairs)
            img0 = torch.from_numpy(s[:, -3:]).to(device)
            tgt = torch.from_numpy(t).to(device)
            model(torch.from_numpy(s).to(device),
                  torch.zeros(len(s), 3, device=device))
            inv = model.depth_head(model._conv7_feat.detach())
            loss, _m, _ = photometric_loss(img0, tgt, inv, pose_dicts(pose),
                                           rays, cam, 0)
            tot.append(float(loss.item()))
    model.depth_head.train(was_train)
    return float(np.mean(tot)) if tot else None


def stack_paths(session_map, fi, stride_frames, frame_stack):
    """返回帧栈路径（老->新），缺失帧回退当前帧。"""
    cur = session_map[fi].image_path
    return [session_map[fi - j * stride_frames].image_path
            if (fi - j * stride_frames) in session_map else cur
            for j in range(frame_stack - 1, 0, -1)] + [cur]


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs("../tmp", exist_ok=True)

    # ---- 数据 ----
    store = PackedReader(os.path.join(args.dataset_dir,
                                      f"images_packed_{IMG_W}x{IMG_H}"))
    index_path = resolve_index_path(args.dataset_dir, args.index_file)
    print(f"[深度] 索引文件: {index_path}")
    df = pd.read_csv(index_path,
                     usecols=["session", "frame_index", "image_path",
                              "pos_x", "pos_z", "yaw"])
    df = df[df["image_path"].isin(store.idx)]
    with open(os.path.join(args.model_dir, "meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    stride_frames = max(1, int(round(meta.get("frame_stride_s", 0.1) * VIDEO_FPS)))
    frame_stack = meta["frame_stack"]

    val_sessions = set(args.val_sessions.split(","))
    train_df = df[~df["session"].isin(val_sessions)]
    pairs_all = build_pose_pairs(df, stride_frames * PAIR_STRIDE_MULT)
    pairs = [q for q in pairs_all if q["session"] not in val_sessions]
    val_pairs = [q for q in pairs_all if q["session"] in val_sessions]
    print(f"[深度] 训练对 {len(pairs)} / 验证对 {len(val_pairs)} "
          f"(stride={stride_frames}帧)")

    # session -> frame_index -> row（帧栈回查用）
    sess_map = {}
    for sess, g in df.groupby("session"):
        sess_map[sess] = {int(r.frame_index): r for r in g.itertuples()}

    # ---- 模型 ----
    ckpt = pick_model_file(args.model_dir, args.model_file)
    model = DrivingNetV4Depth(
        n_line_outputs=meta["n_line_outputs"], frame_stack=frame_stack,
        n_waypoints=meta["n_waypoints"], n_slip_outputs=meta["n_slip_outputs"],
    ).to(device).eval()
    sd = torch.load(ckpt, map_location=device, weights_only=True)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"[深度] 权重 {os.path.basename(ckpt)}: 缺失 {len(missing)} "
          f"(depth_head 预期缺失) / 多余 {len(unexpected)}")
    for p_ in model.parameters():          # 冻结主干，只训深度头
        p_.requires_grad_(False)
    model.depth_head.requires_grad_(True)
    opt = torch.optim.AdamW(model.depth_head.parameters(), lr=args.lr)

    cam = load_cam_params("../data/overlay_cam.json")
    print(f"[深度] 相机: {cam}")
    rays, _ = pixel_rays(IMG_H, IMG_W, cam, device)

    # 平面先验（与样本无关，只算一次）：已知相机高度 -> 地面解析深度
    a_plane, mask_plane = compute_plane_invdepth(
        rays, cam, (48, 80))
    a_plane = a_plane.to(device)
    mask_plane = mask_plane.to(device)
    print(f"[深度] 平面先验有效格子占比: {mask_plane.mean().item():.2f}")

    def batch_images(idxs, pair_list):
        """构造输入帧栈 (B,C,H,W) + 目标帧 (B,K,3,H,W) + poses。"""
        stacks, tgts, poses = [], [], []
        for i in idxs:
            q = pair_list[i]
            smap = sess_map[q["session"]]
            fi = q["fi"]
            paths = stack_paths(smap, fi, stride_frames, frame_stack)
            frames = [store.get_rgb(p) for p in paths]
            stacks.append(np.concatenate(frames, axis=2))
            tgts.append(np.stack([store.get_rgb(q["path_p"]),
                                  store.get_rgb(q["path_m"])]))
            poses.append((q["yaw0"], q["yaw1"], q["dx"], q["dz"],
                          q["yawm1"], q["dxm"], q["dzm"]))
        s = np.transpose(np.stack(stacks).astype(np.float32) / 255.0,
                         (0, 3, 1, 2))
        t = np.transpose(np.stack(tgts).astype(np.float32) / 255.0,
                         (0, 1, 4, 2, 3))          # (B,K,3,H,W)
        pose = {
            "yaw0": torch.tensor([p[0] for p in poses], device=device),
            "yaw1": torch.tensor([p[1] for p in poses], device=device),
            "dx": torch.tensor([p[2] for p in poses], device=device),
            "dz": torch.tensor([p[3] for p in poses], device=device),
            "yawm1": torch.tensor([p[4] for p in poses], device=device),
            "dxm": torch.tensor([p[5] for p in poses], device=device),
            "dzm": torch.tensor([p[6] for p in poses], device=device),
        }
        return s, t, pose

    def pose_dicts(pose):
        return [
            {"yaw0": pose["yaw0"], "yaw1": pose["yaw1"],
             "dx": pose["dx"], "dz": pose["dz"]},
            {"yaw0": pose["yaw0"], "yaw1": pose["yawm1"],
             "dx": pose["dxm"], "dz": pose["dzm"]},
        ]

    def save_viz(step, pair_idx):
        s, t, pose = batch_images([pair_idx], val_pairs if val_pairs else pairs)
        with torch.no_grad():
            model(torch.from_numpy(s).to(device),
                  torch.zeros(1, 3, device=device))
            inv = model.predict_invdepth()
        a = inv[0, 0].cpu().numpy()
        a8 = (np.clip(a, 0, 1) * 255).astype(np.uint8)
        heat = cv2.applyColorMap(cv2.resize(a8, (IMG_W, IMG_H),
                                            interpolation=cv2.INTER_LINEAR),
                                 cv2.COLORMAP_TURBO)
        base = (np.transpose(s[0, -3:], (1, 2, 0)) * 255).astype(np.uint8)
        base = cv2.cvtColor(base, cv2.COLOR_RGB2BGR)
        blend = cv2.addWeighted(base, 0.45, heat, 0.55, 0)
        out = f"../tmp/depth_viz_s{step}.png"
        cv2.imwrite(out, np.concatenate([base, blend], axis=1))
        return out

    # ---- 训练循环 ----
    rng = random.Random(args.seed)
    hist = []
    t_start = time.perf_counter()
    for step in range(1, args.steps + 1):
        idxs = rng.sample(range(len(pairs)),
                          min(args.batch_size, len(pairs)))
        s, t, pose = batch_images(idxs, pairs)
        img0 = torch.from_numpy(s[:, -3:]).to(device)      # 最新帧 (B,3,H,W)
        tgt = torch.from_numpy(t).to(device)
        with torch.no_grad():                              # 主干冻结
            model(torch.from_numpy(s).to(device),
                  torch.zeros(len(idxs), 3, device=device))
        inv = model.depth_head(model._conv7_feat.detach())
        loss, m, err_pred = photometric_loss(img0, tgt, inv, pose_dicts(pose),
                                             rays, cam, args.smooth_weight)
        # ---- 地面平面先验 + 共识门控：仅在"平面假设的光度误差不劣于
        # 预测深度"的像素上施加（ ROAD 像素锚定尺度，车辆像素让位光度项）----
        if args.plane_weight > 0:
            ap_b = a_plane.expand(len(idxs), -1, -1, -1)
            with torch.no_grad():
                err_plane, _, _ = _reproj_errs(img0, tgt, ap_b,
                                               pose_dicts(pose), rays, cam)
            err_pred_p = torch.nn.functional.adaptive_avg_pool2d(
                err_pred, a_plane.shape[-2:])
            err_plane_p = torch.nn.functional.adaptive_avg_pool2d(
                err_plane, a_plane.shape[-2:])
            gate = ((err_plane_p <= err_pred_p + 0.01)
                    & (mask_plane > 0.5)).float()
            pl = torch.nn.functional.smooth_l1_loss(
                inv, ap_b, reduction="none") * gate
            pl = pl.sum() / gate.sum().clamp_min(1.0)
            loss = loss + args.plane_weight * pl
            m["plane"] = float(pl.item())
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.depth_head.parameters(), 5.0)
        opt.step()
        hist.append((step, m["pix"], m["smooth"], m["mask_frac"]))
        if step % 20 == 0 or step == 1:
            recent = hist[-20:]
            mp = float(np.mean([h[1] for h in recent]))
            extra = f"  plane={m.get('plane', 0):.4f}" if args.plane_weight > 0 else ""
            print(f"step {step:5d}  pix={mp:.4f}  smooth={m['smooth']:.4f}"
                  f"{extra}  mask={m['mask_frac']:.2f}  "
                  f"{time.perf_counter()-t_start:.0f}s")
        if args.viz_every and (step % args.viz_every == 0 or step == args.steps):
            if val_pairs or pairs:
                vi = rng.randrange(len(val_pairs)) if val_pairs else \
                    rng.randrange(len(pairs))
                out = save_viz(step, vi)
                print(f"  可视化: {out}")

    # ---- 验证集指标 ----
    val_photo_loss = eval_val_photometric(
        model, val_pairs, batch_images, pose_dicts, rays, cam,
        args.batch_size, device, max_samples=64, seed=args.seed)
    if val_photo_loss is not None:
        print(f"[深度] 验证集光度损失: {val_photo_loss:.4f} "
              f"({min(64, len(val_pairs))} 对)")

    torch.save(model.depth_head.state_dict(),
               os.path.join(args.out_dir, "depth_head.pt"))
    with open(os.path.join(args.out_dir, "depth_train_meta.json"), "w",
              encoding="utf-8") as f:
        json.dump({
            "base_ckpt": os.path.basename(ckpt),
            "steps": args.steps,
            "fov_mode": "horizontal",
            "index_file": os.path.basename(index_path),
            "val_sessions": sorted(val_sessions),
            "val_photometric_loss": val_photo_loss,
            "cam": cam,
            "hist_tail": hist[-50:],
        }, f, ensure_ascii=False, indent=2)
    print(f"[深度] 深度头已保存: {args.out_dir}/depth_head.pt")


if __name__ == "__main__":
    sys.exit(main())
