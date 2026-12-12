# -*- coding: utf-8 -*-
"""P0 PixOOD 误帧过滤：对数据集逐帧打 OOD 分数，标出/剔除菜单、回放等误采集帧。

采集工具是免 torch 的轻量程序，不在采集端做推理；本工具在**采集之后、
训练之前**对 index.csv 逐行评分，产出：
  - index_ood_flags.csv   每帧的 OOD 分数与级别（NORMAL/WARN/ALERT）
  - 可选 --clean-out       生成剔除 ALERT 帧后的干净 index

用法:
    python filter_ood_frames.py --frame-step 2        # 隔帧评分，约 5 分钟
    python filter_ood_frames.py --limit 300           # 只试跑 300 帧
    python filter_ood_frames.py --clean-out ../data/dataset/index_clean.csv
"""

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

from calibrate_pixood import PackedReader, extract_features, pick_model_file
from ckpt_utils import atomic_text_save
from model_v4 import DrivingNetV4
from pixood_v4 import PixOODMonitor

IMG_W, IMG_H = 320, 180
VIDEO_FPS = 60.0


def parse_args():
    p = argparse.ArgumentParser(description="PixOOD 数据集误帧过滤")
    p.add_argument("--dataset-dir", default="../data/dataset")
    p.add_argument("--model-dir", default="../data/models/run_v4")
    p.add_argument("--model-file", default=None)
    p.add_argument("--stats", default="../data/models/pixood_stats.npz")
    p.add_argument("--frame-step", type=int, default=1,
                   help="每 N 帧评一次分（未评分帧标记 SKIP）")
    p.add_argument("--limit", type=int, default=0, help="只评分前 N 帧（0=全部）")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--out", default="../data/dataset/index_ood_flags.csv")
    p.add_argument("--clean-out", default=None,
                   help="可选：写出剔除 ALERT 帧后的 index csv")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main():
    args = parse_args()
    import json
    with open(os.path.join(args.model_dir, "meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    device = torch.device(args.device)
    ckpt = pick_model_file(args.model_dir, args.model_file)
    model = DrivingNetV4(
        n_line_outputs=meta["n_line_outputs"], frame_stack=meta["frame_stack"],
        n_waypoints=meta["n_waypoints"], n_slip_outputs=meta["n_slip_outputs"],
    ).to(device).eval()
    sd = torch.load(ckpt, map_location=device, weights_only=True)
    model.load_state_dict(sd, strict=False)
    mon = PixOODMonitor.load(model, args.stats)
    print(f"[过滤] 模型 {os.path.basename(ckpt)}  {mon}")

    store = PackedReader(os.path.join(args.dataset_dir,
                                      f"images_packed_{IMG_W}x{IMG_H}"))
    df = pd.read_csv(os.path.join(args.dataset_dir, "index.csv"),
                     usecols=["session", "frame_index", "image_path"])
    df = df[df["image_path"].isin(store.idx)].reset_index(drop=True)
    stride_frames = max(1, int(round(meta.get("frame_stride_s", 0.1) * VIDEO_FPS)))
    n_eval = len(df) if args.limit <= 0 else min(args.limit, len(df))
    print(f"[过滤] 可评帧 {len(df)}（packed 库内）, 本次评估 {n_eval}, "
          f"step={args.frame_step}")

    # 分帧构建帧栈（与训练一致：老帧 -> 新帧，缺失回退当前帧）
    stack_jobs = []
    for sess, g in df.iloc[:n_eval].groupby("session", sort=False):
        fi2path = {int(r.frame_index): r.image_path for r in g.itertuples()}
        for r in g.itertuples():
            fi, cur = int(r.frame_index), r.image_path
            paths = [fi2path.get(fi - j * stride_frames, cur)
                     for j in range(meta["frame_stack"] - 1, 0, -1)] + [cur]
            stack_jobs.append((r.session, fi, cur, paths))

    rows = []
    t0 = time.perf_counter()
    buf_imgs, buf_meta = [], []
    flush_n = 0

    def flush():
        nonlocal flush_n
        if not buf_imgs:
            return
        arr = np.transpose(np.stack(buf_imgs).astype(np.float32) / 255.0,
                           (0, 3, 1, 2))
        scores, _ = mon.score_batch(extract_features(
            model, mon, arr, args.batch_size, device))
        for (sess, fi, cur), sc in zip(buf_meta, scores):
            level = ("ALERT" if sc >= mon.alert_thresh
                     else "WARN" if sc >= mon.warn_thresh else "NORMAL")
            rows.append((sess, fi, cur, float(sc), level))
        buf_imgs.clear()
        buf_meta.clear()
        flush_n += len(scores)
        el = time.perf_counter() - t0
        print(f"\r[过滤] {flush_n}/{n_eval}  {el:.0f}s  "
              f"{flush_n / max(el, 1e-6):.0f} 帧/s", end="", flush=True)

    for k, (sess, fi, cur, paths) in enumerate(stack_jobs):
        if args.frame_step > 1 and k % args.frame_step:
            continue
        frames = [store.get_rgb(p) for p in paths]
        buf_imgs.append(np.concatenate(frames, axis=2))
        buf_meta.append((sess, fi, cur))
        if len(buf_imgs) >= args.batch_size:
            flush()
    flush()
    print()

    out_df = pd.DataFrame(rows, columns=["session", "frame_index",
                                         "image_path", "ood_score", "level"])
    atomic_text_save(lambda f: out_df.to_csv(f, index=False), args.out)
    vc = out_df["level"].value_counts()
    print(f"\n[过滤] 完成: {args.out}")
    print(f"  NORMAL={vc.get('NORMAL', 0)}  WARN={vc.get('WARN', 0)}  "
          f"ALERT={vc.get('ALERT', 0)}")
    per = out_df.groupby("session")["level"].apply(
        lambda s: f"alert={int((s == 'ALERT').sum())} warn={int((s == 'WARN').sum())}")
    print(per.to_string())
    top = out_df.nlargest(5, "ood_score")
    print("最异常 5 帧:")
    for r in top.itertuples():
        print(f"  {r.session}#{r.frame_index} score={r.ood_score:.2f} {r.level}")

    if args.clean_out:
        base = pd.read_csv(os.path.join(args.dataset_dir, "index.csv"))
        bad = set(zip(out_df.loc[out_df["level"] == "ALERT", "session"],
                      out_df.loc[out_df["level"] == "ALERT", "frame_index"]))
        mask = [(_s, int(_f)) not in bad
                for _s, _f in zip(base["session"], base["frame_index"])]
        clean_df = base.loc[mask]
        atomic_text_save(lambda f: clean_df.to_csv(f, index=False), args.clean_out)
        print(f"[过滤] 干净 index 已写出: {args.clean_out} "
              f"({int(np.sum(mask))}/{len(base)} 行)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
