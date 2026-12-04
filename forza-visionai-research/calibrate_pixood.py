# -*- coding: utf-8 -*-
"""P0 PixOOD 校准：在现有数据集(ID 帧)上拟合统计量 + 定阈值 + 扰动评测。

用法:
    python calibrate_pixood.py                       # 默认 run_v4 最新权重
    python calibrate_pixood.py --n-frames 400        # 快速校准
    python calibrate_pixood.py --layer 7             # 换 layer4 特征

产物:
    ../data/models/pixood_stats.npz   (统计量 + warn/alert 阈值 + 评测结果)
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

from model_v4 import DrivingNetV4
from pixood_v4 import PixOODMonitor

IMG_W, IMG_H = 320, 180
VIDEO_FPS = 60.0


def parse_args():
    p = argparse.ArgumentParser(description="PixOOD 校准（ID 统计量 + 阈值 + 扰动评测）")
    p.add_argument("--dataset-dir", default="../data/dataset")
    p.add_argument("--model-dir", default="../data/models/run_v4")
    p.add_argument("--model-file", default=None,
                   help="缺省取 model_v4_N.pt 编号最大者")
    p.add_argument("--n-frames", type=int, default=512,
                   help="参与拟合统计量的帧栈数")
    p.add_argument("--eval-frames", type=int, default=96,
                   help="扰动评测用的帧栈数")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--layer", type=int, default=6,
                   help="特征层索引: 6=layer3(256ch,11x20) 7=layer4(512ch,6x10)")
    p.add_argument("--topk-frac", type=float, default=0.10)
    p.add_argument("--warn-q", type=float, default=0.99,
                   help="ID 分数分位数 -> WARN 阈值")
    p.add_argument("--alert-q", type=float, default=0.999,
                   help="ID 分数分位数 -> ALERT 阈值")
    p.add_argument("--out", default="../data/models/pixood_stats.npz")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


class PackedReader:
    """只读 packed 图像库（等价 train_v4.PackedJpegStore 的读路径，绝不触发重建）。"""

    def __init__(self, store_prefix):
        self.blob = np.memmap(store_prefix + ".bin", dtype=np.uint8, mode="r")
        self.offsets = np.load(store_prefix + ".offsets.npy")
        with open(store_prefix + ".paths.json", "r", encoding="utf-8") as f:
            paths = json.load(f)
        self.idx = {p: i for i, p in enumerate(paths)}

    def get_rgb(self, rel_path):
        i = self.idx[rel_path]
        data = self.blob[self.offsets[i]:self.offsets[i + 1]]
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def pick_model_file(model_dir, override):
    if override:
        return os.path.join(model_dir, override)
    cands = glob.glob(os.path.join(model_dir, "model_v4_*.pt")) \
        + glob.glob(os.path.join(model_dir, "model_v3_*.pt")) \
        + glob.glob(os.path.join(model_dir, "model_*.pt"))
    if not cands:
        raise SystemExit(f"{model_dir} 下无权重文件")
    for pat, tag in ((r"model_v4_(\d+)\.pt$", "v4"), (r"model_v3_(\d+)\.pt$", "v3"),
                     (r"model_(\d+)\.pt$", "orig")):
        hits = [c for c in cands if re.search(pat, c)]
        if hits:
            return max(hits, key=lambda p: int(re.search(pat, p).group(1)))
    raise SystemExit("无可用权重")


def build_stacks(df, store, stride_frames, n_stacks, frame_stack=3, seed=0):
    """跨 session 分层采样帧栈，返回 (imgs: (N, C=3*stack, H, W) float32, rels)。

    只使用 packed 库里实际存在的帧（与 train_v4 对 packed 库的过滤行为一致）；
    帧栈内缺失的历史帧回退用当前帧（等价 train 的 fillna(image_path)）。
    """
    rng = random.Random(seed)
    df = df[df["image_path"].isin(store.idx)]
    per_sess = []
    for sess, g in df.groupby("session"):
        g = g.sort_values("frame_index")
        per_sess.append((sess, g))
    total = sum(len(g) for _, g in per_sess)
    quotas = [(sess, max(1, int(round(n_stacks * len(g) / total))), g)
              for sess, g in per_sess]
    imgs, rels = [], []
    for sess, quota, g in quotas:
        rows = g.to_dict("records")
        fi2path = {int(r["frame_index"]): r["image_path"] for r in rows}
        fis = np.array(sorted(fi2path))
        pick_n = min(quota, len(rows))
        for fi in rng.sample(list(fis), pick_n):
            cur = fi2path[fi]
            paths = [fi2path.get(fi - j * stride_frames, cur)
                     for j in range(frame_stack - 1, 0, -1)] + [cur]
            frames = [store.get_rgb(p) for p in paths]
            img = np.concatenate(frames, axis=2)  # HWC, 老帧在前
            imgs.append(img)
            rels.append((sess, fi, cur))
    arr = np.stack(imgs).astype(np.float32) / 255.0     # (N,H,W,C)
    arr = np.transpose(arr, (0, 3, 1, 2))               # (N,C,H,W)
    return arr, rels


def perturb(batch, kind):
    """batch: (N,C,H,W) float32 RGB 0~1。仅在 HWC 视角逐帧处理。"""
    out = batch.copy()
    n, c, h, w = out.shape
    fs = c // 3
    for i in range(n):
        frames = [out[i, j * 3:(j + 1) * 3] for j in range(fs)]
        if kind == "bright_up":
            frames = [np.clip(f * 1.4, 0, 1) for f in frames]
        elif kind == "bright_down":
            frames = [np.clip(f * 0.6, 0, 1) for f in frames]
        elif kind == "blur":
            frames = [cv2.GaussianBlur(np.transpose(f, (1, 2, 0)), (0, 0), 2.0)
                      for f in frames]
            frames = [np.transpose(f, (2, 0, 1)) for f in frames]
        elif kind == "noise":
            frames = [np.clip(f + np.random.normal(0, 0.08, f.shape), 0, 1)
                      for f in frames]
        elif kind == "jpeg":
            enc = []
            for f in frames:
                u8 = (np.transpose(f, (1, 2, 0)) * 255).astype(np.uint8)
                ok, buf = cv2.imencode(".jpg", cv2.cvtColor(u8, cv2.COLOR_RGB2BGR),
                                       [cv2.IMWRITE_JPEG_QUALITY, 30])
                dec = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR),
                                   cv2.COLOR_BGR2RGB)
                enc.append(np.transpose(dec.astype(np.float32) / 255.0, (2, 0, 1)))
            frames = enc
        elif kind == "menu_patch":
            # 结构性伪 OOD：右下角深色半透明面板 + 三条亮条（模拟回放/菜单浮层）
            new_frames = []
            for f in frames:
                f3 = np.transpose(f, (1, 2, 0))              # -> HWC
                panel = f3[100:, 190:].copy() * 0.35
                for r0 in (10, 34, 58):                       # 亮条（UI 文本感）
                    panel[r0:r0 + 8, 12:100] = 0.95
                f3[100:, 190:] = panel
                new_frames.append(np.transpose(f3, (2, 0, 1)))  # -> CHW
            frames = new_frames
        elif kind == "vflip":
            frames = [f[:, ::-1, :] for f in frames]  # CHW 垂直翻转
        for j, f in enumerate(frames):
            out[i, j * 3:(j + 1) * 3] = f
    return out


def extract_features(model, mon, imgs, batch_size, device):
    """imgs: (N,C,H,W) float32 -> 特征 (N,Ch,h,w) cpu float32。"""
    chunks = []
    with torch.no_grad():
        for i in range(0, len(imgs), batch_size):
            xb = torch.from_numpy(imgs[i:i + batch_size]).to(device)
            model(xb, torch.zeros(len(xb), 3, device=device))
            chunks.append(mon._feat.float().cpu())
    return torch.cat(chunks)


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # ---- 模型 ----
    with open(os.path.join(args.model_dir, "meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    ckpt = pick_model_file(args.model_dir, args.model_file)
    device = torch.device(args.device)
    model = DrivingNetV4(
        n_line_outputs=meta["n_line_outputs"], frame_stack=meta["frame_stack"],
        n_waypoints=meta["n_waypoints"], n_slip_outputs=meta["n_slip_outputs"],
    ).to(device).eval()
    sd = torch.load(ckpt, map_location=device, weights_only=True)
    if isinstance(sd, dict) and "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"[PixOOD] 模型: {ckpt}  缺失 {len(missing)} / 多余 {len(unexpected)} 键")

    # ---- 数据 ----
    store = PackedReader(os.path.join(args.dataset_dir,
                                      f"images_packed_{IMG_W}x{IMG_H}"))
    df = pd.read_csv(os.path.join(args.dataset_dir, "index.csv"))
    stride_frames = max(1, int(round(meta.get("frame_stride_s", 0.1) * VIDEO_FPS)))
    print(f"[PixOOD] 数据集 {len(df)} 行 / {df['session'].nunique()} 个 session, "
          f"stride={stride_frames} 帧")

    t0 = time.perf_counter()
    calib_imgs, calib_rels = build_stacks(
        df, store, stride_frames, args.n_frames, frame_stack=meta["frame_stack"],
        seed=args.seed)
    print(f"[PixOOD] 采样 {len(calib_imgs)} 个帧栈 ({time.perf_counter()-t0:.1f}s)")

    # ---- 前向取特征 ----
    mon = PixOODMonitor(model, layer_idx=args.layer, topk_frac=args.topk_frac)
    t0 = time.perf_counter()
    feats = extract_features(model, mon, calib_imgs, args.batch_size, device)
    fw, fh = feats.shape[-1], feats.shape[-2]
    dt = (time.perf_counter() - t0) / len(calib_imgs) * 1000
    print(f"[PixOOD] 特征 {tuple(feats.shape)}  前向均摊 {dt:.1f} ms/帧栈 (batch={args.batch_size})")

    # ---- 拟合 + ID 分数分布 ----
    mon.fit(feats)
    id_scores, _ = mon.score_batch(feats)
    warn = float(np.quantile(id_scores, args.warn_q))
    alert = max(warn * 1.05, float(np.quantile(id_scores, args.alert_q)))
    mon.warn_thresh, mon.alert_thresh = warn, alert
    mon.id_mean, mon.id_std = float(id_scores.mean()), float(id_scores.std())
    print(f"[PixOOD] ID 分数: mean={id_scores.mean():.3f} p50={np.quantile(id_scores, .5):.3f} "
          f"p99={warn:.3f} p999={alert:.3f} max={id_scores.max():.3f}")

    # ---- 扰动评测（伪 OOD）----
    eval_imgs, _ = build_stacks(df, store, stride_frames, args.eval_frames,
                                frame_stack=meta["frame_stack"], seed=args.seed + 1)
    eval_imgs = eval_imgs[:args.eval_frames]
    base_scores, _ = mon.score_batch(
        extract_features(model, mon, eval_imgs, args.batch_size, device))
    results = {"clean": {"mean": float(base_scores.mean()),
                         "warn_hit": float((base_scores >= warn).mean()),
                         "alert_hit": float((base_scores >= alert).mean())}}
    print(f"\n{'扰动':<12}{'均分':>8}{'>WARN':>8}{'>ALERT':>8}")
    print(f"{'clean(ID)':<12}{results['clean']['mean']:>8.3f}"
          f"{results['clean']['warn_hit']:>8.0%}{results['clean']['alert_hit']:>8.0%}")
    for kind in ("bright_up", "bright_down", "blur", "noise", "jpeg",
                 "menu_patch", "vflip"):
        pb = perturb(eval_imgs, kind)
        scores, _ = mon.score_batch(
            extract_features(model, mon, pb, args.batch_size, device))
        results[kind] = {"mean": float(scores.mean()),
                         "warn_hit": float((scores >= warn).mean()),
                         "alert_hit": float((scores >= alert).mean())}
        print(f"{kind:<12}{results[kind]['mean']:>8.3f}"
              f"{results[kind]['warn_hit']:>8.0%}{results[kind]['alert_hit']:>8.0%}")

    # ---- 保存 ----
    mon.save(args.out, extra_meta={
        "model_file": os.path.basename(ckpt),
        "img_width": meta["img_width"], "img_height": meta["img_height"],
        "frame_stack": meta["frame_stack"], "frame_stride_s": meta["frame_stride_s"],
        "n_calib_frames": int(len(calib_imgs)),
        "warn_q": args.warn_q, "alert_q": args.alert_q,
        "feature_hw": [int(fh), int(fw)],
        "perturbation_eval": results,
        "sessions": sorted(df["session"].unique().tolist()),
    })
    print(f"\n[PixOOD] 完成。接入 drive_v4: python drive_v4.py "
          f"(stats 默认路径 {args.out} 存在即自动启用, --no-pixood 关闭)")


if __name__ == "__main__":
    sys.exit(main())
