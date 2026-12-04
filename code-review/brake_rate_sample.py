# -*- coding: utf-8 -*-
"""真实帧刹车率抽样：用当前 V4 权重对 manual_lap_17/18 各抽样 N 帧，
跑安全风险场统计"轨迹风险触发刹车"的比例与各风险分量均值。

用途：量化风险场调参（softmax 置信度 / 近场走廊 / 多项式曲率 / danger 拆出）
对实车刹车率的影响，作为实车前的回归指标。

用法:
  D:\\anaconda\\envs\\forza-visionai\\python.exe code-review/brake_rate_sample.py \
      [--sessions manual_lap_17,manual_lap_18] [--n 64] [--min-brake-speed 5.0]
"""

import argparse
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "forza-visionai-research")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from model_v4 import DrivingNetV4
from safety_field_v4 import SafetyFieldV4
from train_v4 import (
    DrivingDataset, PackedJpegStore, IMG_WIDTH, IMG_HEIGHT,
    add_derived_columns, load_steer_map,
)


def latest_checkpoint(model_dir):
    cands = sorted(
        glob.glob(os.path.join(model_dir, "model_v4_*.pt")),
        key=lambda p: int(re.search(r"model_v4_(\d+)\.pt$", p).group(1)))
    return cands[-1] if cands else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sessions", default="manual_lap_17,manual_lap_18")
    p.add_argument("--n", type=int, default=64)
    p.add_argument("--min-brake-speed", type=float, default=5.0)
    p.add_argument("--brake-threshold", type=float, default=0.60)
    p.add_argument("--model-file", default=None,
                   help="指定权重文件名（默认取 model_dir 里编号最大的 model_v4_*.pt）")
    p.add_argument("--model-dir", default=None,
                   help="权重目录（默认 data/models/run_v4）")
    args = p.parse_args()

    sessions = [s.strip() for s in args.sessions.split(",") if s.strip()]
    model_dir = args.model_dir or os.path.join(ROOT, "data", "models", "run_v4")
    if args.model_file:
        ckpt = os.path.join(model_dir, args.model_file)
        if not os.path.isfile(ckpt):
            raise SystemExit(f"找不到权重: {ckpt}")
    else:
        ckpt = latest_checkpoint(model_dir)
    meta_path = os.path.join(model_dir, "meta.json")
    if ckpt is None:
        raise SystemExit(f"{model_dir} 无 model_v4_*.pt")
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    wp_divisor = float(meta["waypoint_norm_divisor"])
    speed_norm = float(meta["speed_norm_divisor"])

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = DrivingNetV4(n_line_outputs=3, frame_stack=3,
                         n_waypoints=9, n_slip_outputs=6).to(device).eval()
    sd = torch.load(ckpt, map_location=device, weights_only=True)
    miss, unexp = model.load_state_dict(sd, strict=False)
    assert not miss and not unexp, f"权重不匹配: missing={len(miss)} unexp={len(unexp)}"
    lang_emb = model.precompute_command_embeddings()[0:1].to(device)

    index = os.path.join(ROOT, "data", "dataset", "index.csv")
    steer_map = os.path.join(ROOT, "data", "steer_map.json")
    df = add_derived_columns(pd.read_csv(index), steer_map=load_steer_map(steer_map))
    df = df[df["image_path"].notna()].reset_index(drop=True)
    df = df[df["session"].isin(sessions)].reset_index(drop=True)

    images_dir = os.path.join(ROOT, "data", "dataset", "images")
    store_prefix = os.path.join(ROOT, "data", "dataset",
                                f"images_packed_{IMG_WIDTH}x{IMG_HEIGHT}")
    with open(f"{store_prefix}.paths.json", "r", encoding="utf-8") as f:
        valid_paths = set(json.load(f))
    df = df[df["image_path"].isin(valid_paths)].reset_index(drop=True)
    packed = PackedJpegStore(images_dir, sorted(valid_paths), None, store_prefix)
    ds = DrivingDataset(df, augment=False, packed_store=packed, return_next=False)

    sf = SafetyFieldV4()
    sf.cfg.brake_risk_threshold = args.brake_threshold

    print(f"检查点: {os.path.basename(ckpt)}  (设备 {device})")
    print(f"抽样帧数/会话: {args.n}, 刹车阈值: {args.brake_threshold}, "
          f"最低刹车速度: {args.min_brake_speed} m/s")
    print("=" * 72)

    grand_brake = 0
    grand_total = 0
    for session in sessions:
        idxs = df.index[df["session"] == session].to_numpy()
        if len(idxs) == 0:
            print(f"[{session}] 无帧，跳过")
            continue
        step = max(1, len(idxs) // args.n)
        sample = idxs[::step][:args.n]
        brakes = 0
        eligible = 0
        risk_vals = []
        comp = {"lat": [], "curv": [], "conf": [], "corr": []}
        for pos in sample:
            image_t, state_t, *_ = ds[pos]
            speed = float(state_t[0]) * speed_norm
            row = ds.df.iloc[pos]
            wp_valid = float(row["wp_valid"])
            img = image_t.unsqueeze(0).to(device)
            st = state_t.unsqueeze(0).to(device)
            with torch.no_grad():
                _, aux = model(img, st, action=torch.zeros(1, 2, device=device),
                               lang_emb=lang_emb, return_aux=True)
            trajs_m = aux["traj"][0].detach().cpu().numpy() * wp_divisor
            conf_np = aux["conf"][0].detach().cpu().numpy()
            sel = sf.select_safest(trajs_m, conf_np, speed, wp_valid=wp_valid)
            d = sel["details"][sel["idx"]] if sel["idx"] >= 0 else {}
            risk_vals.append(sel["risk"])
            comp["lat"].append(d.get("lat_risk", 0.0))
            comp["curv"].append(d.get("curv_risk", 0.0))
            comp["conf"].append(d.get("conf_risk", 0.0))
            comp["corr"].append(d.get("corr_risk", 0.0))
            if speed > args.min_brake_speed:
                eligible += 1
                if sel["brake"]:
                    brakes += 1
            else:
                eligible += 1
        n = len(sample)
        mean = lambda a: float(np.mean(a)) if a else float("nan")
        print(f"[{session}] 抽样 {n} 帧")
        print(f"  刹车率: {brakes}/{eligible} ({brakes / max(eligible, 1):.1%})  "
              f"(speed>{args.min_brake_speed} 视为可刹)")
        print(f"  平均风险: {mean(risk_vals):.3f}  "
              f"lat={mean(comp['lat']):.3f} curv={mean(comp['curv']):.3f} "
              f"conf={mean(comp['conf']):.3f} corr={mean(comp['corr']):.3f}")
        grand_brake += brakes
        grand_total += eligible
    print("=" * 72)
    print(f"合计刹车率: {grand_brake}/{grand_total} "
          f"({grand_brake / max(grand_total, 1):.1%})")


if __name__ == "__main__":
    main()
