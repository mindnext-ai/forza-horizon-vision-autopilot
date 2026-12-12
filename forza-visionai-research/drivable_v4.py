# -*- coding: utf-8 -*-
"""P2 可行驶区域分割辅助头 + 规则自动伪标签（DriveLaneNet 路线的落地版）。

伪标签生成（无人工标注，纯规则）:
    1) 几何: 像素射线与地面相交且深度在 [2,60]m 内 -> 地面候选带
       （利用已知相机高度/俯角，与 depth_v4 同一套几何）
    2) 颜色: 沥青路 = 低饱和 + 中低亮度（HSV 阈值）；排除绿色植被/天空
    3) 形态学: 闭运算填小洞 + 开运算去噪点
诚实声明: 伪标签是启发式的，越野/特殊路面会错。定位为**辅助监督**，
若验证集主任务指标无收益则不启用（评估脚本输出对比）。

用法:
    python drivable_v4.py --viz-only                    # 只看伪标签质量
    python drivable_v4.py --steps 300                   # 冒烟训练
    python drivable_v4.py --steps 4000                  # 正式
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
import torch.nn as nn
import torch.nn.functional as F

from model_v4 import DrivingNetV4
from depth_v4 import pixel_rays, load_cam_params
from calibrate_pixood import PackedReader

IMG_W, IMG_H = 320, 180


# ---------------- 伪标签 ----------------

def pseudo_drivable_mask(bgr, rays, cam, d_range=(2.0, 60.0)):
    """规则伪标签：返回 (mask 0/1 (H,W), valid (H,W) 参与损失的像素)。

    bgr: (H,W,3) uint8（BGR）
    rays: (3,H,W) body 射线（pixel_rays）
    """
    t_plane = -float(cam["cam_height"]) / rays[1].clamp(max=-1e-4)
    t_plane = t_plane.cpu().numpy()
    H, W = t_plane.shape
    v = np.arange(H, dtype=np.float32)[:, None] * np.ones((1, W))
    below = v >= H * 0.30                       # 地平线以下
    ground = below & (t_plane >= d_range[0]) & (t_plane <= d_range[1])

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    sat, val = hsv[..., 1], hsv[..., 2]
    # 沥青: 低饱和、非死黑非过曝；草地/树: 高饱和绿 -> 排除
    asphalt = (sat < 70) & (val > 30) & (val < 210)
    green = (hsv[..., 0] > 35) & (hsv[..., 0] < 90) & (hsv[..., 1] > 60)
    road = asphalt & ~green & ground
    mask = road.astype(np.uint8)

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    valid = ground.astype(np.uint8)               # 只在地面带内算损失
    return mask, valid


# ---------------- 头与模型 ----------------

class DrivableHead(nn.Module):
    """conv[7] (512,6,10) -> 道路概率图 (1,48,80)。"""

    def __init__(self):
        super().__init__()
        self.dec = nn.Sequential(
            nn.Conv2d(512, 256, 3, padding=1), nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(256, 128, 3, padding=1), nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(128, 64, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(64, 1, 3, padding=1),
        )

    def forward(self, feat):
        return self.dec(feat)          # logits (B,1,48,80)


class DrivingNetV4Drivable(DrivingNetV4):
    """DrivingNetV4 + 可行驶区域辅助头（hook conv[7]，主 forward 零改动）。"""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.drivable_head = DrivableHead()
        self._conv7_feat = None
        self.conv[7].register_forward_hook(self._grab)

    def _grab(self, _m, _i, output):
        self._conv7_feat = output

    def predict_logits(self):
        return self.drivable_head(self._conv7_feat.detach())


# ---------------- 训练 ----------------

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


def split_train_val_df(df, val_sessions_str="", val_frac=0.15, gap_frac=0.02):
    """按 --val-sessions 或 per-session 时间尾部切分训练/验证集，严格拒绝空分区。"""
    val_sessions = {s.strip() for s in str(val_sessions_str).split(",") if s.strip()}
    if val_sessions:
        avail = set(df["session"].unique())
        missing = sorted(val_sessions - avail)
        if missing:
            raise ValueError(f"--val-sessions 包含不存在的会话: {missing}")
        train_df = df[~df["session"].isin(val_sessions)]
        val_df = df[df["session"].isin(val_sessions)]
        if len(train_df) == 0 or len(val_df) == 0:
            raise ValueError(
                f"--val-sessions 导致训练或验证集为空 (train={len(train_df)}, val={len(val_df)})"
            )
        return train_df, val_df, "session_holdout", val_sessions

    tr_parts, va_parts = [], []
    for _s, g in df.groupby("session", sort=False):
        g = g.sort_values("frame_index")
        n = len(g)
        if n < 3:
            raise ValueError(f"会话 {_s!r} 样本数过少 ({n})，无法按尾部留出切分")
        val_n = max(1, int(n * val_frac))
        gap_n = max(1, int(n * gap_frac))
        tr_end = n - val_n - gap_n
        if tr_end < 1:
            tr_end = max(1, n - val_n)
        val_start = max(tr_end + gap_n, n - val_n)
        if val_start >= n:
            val_start = n - 1
        tr_parts.append(g.iloc[:tr_end])
        va_parts.append(g.iloc[val_start:])
    if not tr_parts or not va_parts:
        raise ValueError("数据集为空，无法切分训练与验证集")
    train_df = pd.concat(tr_parts, ignore_index=True)
    val_df = pd.concat(va_parts, ignore_index=True)
    if len(train_df) == 0 or len(val_df) == 0:
        raise ValueError(
            f"切分后训练或验证集为空 (train={len(train_df)}, val={len(val_df)})"
        )
    return train_df, val_df, "per_session_tail", val_sessions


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


def eval_val_drivable(model, val_rows, build_stack, rays, cam,
                      batch_size, device, max_samples=128, seed=0):
    if not val_rows:
        return None, None
    was_train = model.drivable_head.training
    model.drivable_head.eval()
    rng = random.Random(seed)
    sample_rows = rng.sample(val_rows, min(max_samples, len(val_rows)))
    tot_bce, tot_w, tot_inter, tot_union = 0.0, 0.0, 0.0, 0.0
    with torch.no_grad():
        for i in range(0, len(sample_rows), batch_size):
            batch = sample_rows[i:i + batch_size]
            imgs, masks, valids = [], [], []
            for r in batch:
                frames = build_stack(r.session, int(r.frame_index))
                m, valid = pseudo_drivable_mask(
                    cv2.cvtColor(frames[-1], cv2.COLOR_RGB2BGR), rays, cam)
                imgs.append(np.concatenate(frames, axis=2))
                masks.append(m)
                valids.append(valid)
            x = torch.from_numpy(np.transpose(
                np.stack(imgs).astype(np.float32) / 255.0, (0, 3, 1, 2))).to(device)
            y = torch.from_numpy(np.stack(masks)).float().unsqueeze(1).to(device)
            wgt = torch.from_numpy(np.stack(valids)).float().unsqueeze(1).to(device)
            model(x, torch.zeros(len(batch), 3, device=device))
            lg = F.interpolate(model.predict_logits(), size=(IMG_H, IMG_W),
                               mode="bilinear", align_corners=False)
            bce_sum = F.binary_cross_entropy_with_logits(
                lg, y, weight=wgt, reduction="sum").item()
            tot_bce += bce_sum
            tot_w += float(wgt.sum().item())
            pred_road = (torch.sigmoid(lg) >= 0.5) & (wgt > 0.5)
            gt_road = (y >= 0.5) & (wgt > 0.5)
            tot_inter += float((pred_road & gt_road).sum().item())
            tot_union += float((pred_road | gt_road).sum().item())
    model.drivable_head.train(was_train)
    val_bce = tot_bce / max(tot_w, 1.0)
    val_iou = tot_inter / max(tot_union, 1.0)
    return val_bce, val_iou


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset-dir", default="../data/dataset")
    p.add_argument("--index-file", default="auto",
                   help="索引文件名（auto 时若存在 index_clean.csv 则优先选用，否则 index.csv）")
    p.add_argument("--model-dir", default="../data/models/run_v4")
    p.add_argument("--model-file", default=None)
    p.add_argument("--out-dir", default="../data/models/run_drivable")
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--val-sessions", default="",
                   help="可选逗号分隔的整段留出验证 session；留空则按每段尾部 --val-frac 切分")
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--gap-frac", type=float, default=0.02)
    p.add_argument("--n-frames", type=int, default=0, help="0=全部可用帧")
    p.add_argument("--viz-only", action="store_true")
    p.add_argument("--viz-n", type=int, default=6)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    os.makedirs("../tmp", exist_ok=True)

    store = PackedReader(os.path.join(args.dataset_dir,
                                      f"images_packed_{IMG_W}x{IMG_H}"))
    index_path = resolve_index_path(args.dataset_dir, args.index_file)
    print(f"[P2] 索引文件: {index_path}")
    df = pd.read_csv(index_path,
                     usecols=["session", "frame_index", "image_path"])
    df = df[df["image_path"].isin(store.idx)]
    if args.n_frames:
        df = df.sample(args.n_frames, random_state=args.seed)
    meta = json.load(open(os.path.join(args.model_dir, "meta.json"),
                          encoding="utf-8"))
    cam = load_cam_params("../data/overlay_cam.json")
    rays, _ = pixel_rays(IMG_H, IMG_W, cam, device)

    if args.viz_only:
        panels = []
        for _, r in df.sample(args.viz_n, random_state=args.seed).iterrows():
            img = store.get_rgb(r.image_path)
            bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            m, valid = pseudo_drivable_mask(bgr, rays, cam)
            over = bgr.copy()
            over[m > 0] = (0.4 * over[m > 0] + np.array([0, 160, 255]) * 0.6).astype(np.uint8)
            panel = np.concatenate([bgr, over], axis=1)
            panels.append(panel)
        out = "../tmp/drivable_labels.png"
        cv2.imwrite(out, np.concatenate(panels, axis=0))
        print(f"伪标签可视化: {out}")
        return 0

    ckpt = pick_model_file(args.model_dir, args.model_file)
    model = DrivingNetV4Drivable(
        n_line_outputs=meta["n_line_outputs"], frame_stack=meta["frame_stack"],
        n_waypoints=meta["n_waypoints"], n_slip_outputs=meta["n_slip_outputs"],
    ).to(device).eval()
    sd = torch.load(ckpt, map_location=device, weights_only=True)
    model.load_state_dict(sd, strict=False)
    for p_ in model.parameters():
        p_.requires_grad_(False)
    model.drivable_head.requires_grad_(True)
    opt = torch.optim.AdamW(model.drivable_head.parameters(), lr=args.lr)

    # 帧栈构建（与 train_depth_v4 同款）：老->新，缺失回退当前帧
    stride_frames = max(1, int(round(meta.get("frame_stride_s", 0.1) * 60.0)))
    sess_map = {}
    for sess, g in df.groupby("session"):
        sess_map[sess] = {int(r.frame_index): r for r in g.itertuples()}

    def build_stack(sess, fi):
        smap = sess_map[sess]
        cur = smap[fi].image_path
        paths = [smap[fi - j * stride_frames].image_path
                 if (fi - j * stride_frames) in smap else cur
                 for j in range(meta["frame_stack"] - 1, 0, -1)] + [cur]
        return [store.get_rgb(p_) for p_ in paths]

    train_df, val_df, val_split_mode, val_sessions = split_train_val_df(
        df, args.val_sessions, args.val_frac, args.gap_frac
    )
    rows = [r for r in train_df.itertuples()
            if int(r.frame_index) in sess_map[r.session]]
    val_rows = [r for r in val_df.itertuples()
                if int(r.frame_index) in sess_map[r.session]]
    if not rows or not val_rows:
        raise ValueError(
            f"构建帧栈后训练或验证帧为空 (train={len(rows)}, val={len(val_rows)})"
        )
    print(f"[P2] 训练帧 {len(rows)} / 验证帧 {len(val_rows)} "
          f"(split={val_split_mode}, val_sessions={sorted(val_sessions)})")
    rng = random.Random(args.seed)
    t0 = time.perf_counter()
    for step in range(1, args.steps + 1):
        batch = rng.sample(rows, min(args.batch_size, len(rows)))
        imgs, logits_masks, valids = [], [], []
        for r in batch:
            frames = build_stack(r.session, int(r.frame_index))
            m, valid = pseudo_drivable_mask(
                cv2.cvtColor(frames[-1], cv2.COLOR_RGB2BGR), rays, cam)
            imgs.append(np.concatenate(frames, axis=2))
            logits_masks.append(m)
            valids.append(valid)
        x = torch.from_numpy(np.transpose(
            np.stack(imgs).astype(np.float32) / 255.0, (0, 3, 1, 2))).to(device)
        y = torch.from_numpy(np.stack(logits_masks)).float().unsqueeze(1).to(device)
        wgt = torch.from_numpy(np.stack(valids)).float().unsqueeze(1).to(device)
        with torch.no_grad():
            model(x, torch.zeros(len(batch), 3, device=device))
        logits = model.predict_logits()
        loss = (F.binary_cross_entropy_with_logits(
            F.interpolate(logits, size=(IMG_H, IMG_W), mode="bilinear",
                          align_corners=False), y, weight=wgt, reduction="sum")
            / wgt.sum().clamp_min(1.0))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 20 == 0 or step == 1:
            print(f"step {step:5d}  bce={loss.item():.4f}  "
                  f"{time.perf_counter()-t0:.0f}s")
        if step in (1, args.steps // 2, args.steps):
            with torch.no_grad():
                model(x[:2], torch.zeros(2, 3, device=device))
                lg = model.predict_logits()
            panels = []
            for i in range(2):
                prob = torch.sigmoid(lg[i, 0]).cpu().numpy()
                prob = cv2.resize((prob * 255).astype(np.uint8), (IMG_W, IMG_H))
                heat = cv2.applyColorMap(prob, cv2.COLORMAP_JET)
                base = cv2.cvtColor(imgs[i][:, :, -3:], cv2.COLOR_RGB2BGR)
                panels.append(np.concatenate([base, heat], axis=1))
            cv2.imwrite(f"../tmp/drivable_s{step}.png",
                        np.concatenate(panels, axis=0))

    val_bce, val_iou = eval_val_drivable(
        model, val_rows, build_stack, rays, cam, args.batch_size, device,
        max_samples=256, seed=args.seed)
    val_per_session = {}
    for sess_name in sorted({r.session for r in val_rows}):
        s_rows = [r for r in val_rows if r.session == sess_name]
        sbce, siou = eval_val_drivable(
            model, s_rows, build_stack, rays, cam, args.batch_size, device,
            max_samples=128, seed=args.seed)
        if sbce is not None:
            val_per_session[sess_name] = {
                "val_bce": round(sbce, 4),
                "val_iou": round(siou, 4),
                "n_val_rows": len(s_rows),
            }
    if val_bce is not None:
        print(f"[P2] 验证集指标: val_bce={val_bce:.4f}  val_iou={val_iou:.4f}  per_session={val_per_session}")

    os.makedirs(args.out_dir, exist_ok=True)
    torch.save(model.drivable_head.state_dict(),
               os.path.join(args.out_dir, "drivable_head.pt"))
    with open(os.path.join(args.out_dir, "drivable_train_meta.json"), "w",
              encoding="utf-8") as f:
        json.dump({
            "base_ckpt": os.path.basename(ckpt),
            "steps": args.steps,
            "fov_mode": "horizontal",
            "index_file": os.path.basename(index_path),
            "val_split": val_split_mode,
            "val_frac": args.val_frac,
            "gap_frac": args.gap_frac,
            "val_sessions": sorted(val_sessions),
            "val_bce": round(val_bce, 4) if val_bce is not None else None,
            "val_iou": round(val_iou, 4) if val_iou is not None else None,
            "val_per_session": val_per_session,
            "cam": cam,
        }, f, ensure_ascii=False, indent=2)
    print(f"[P2] 可行驶区域头已保存: {args.out_dir}/drivable_head.pt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
