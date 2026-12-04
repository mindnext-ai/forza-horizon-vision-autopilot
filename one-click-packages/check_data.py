#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""训练前数据健康检查 (60fps 采样节奏 + 航点有效性)。"""
import os
import sys

if len(sys.argv) > 1:
    dataset_dir = sys.argv[1]
else:
    dataset_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "dataset")

index_path = os.path.join(dataset_dir, "index.csv")
if not os.path.isfile(index_path):
    print("[数据检查] 未找到 index.csv:", index_path)
    sys.exit(1)

import numpy as np
import pandas as pd

df = pd.read_csv(index_path)
n_total = len(df)
df_img = df[df["image_path"].notna() & (df["image_path"].astype(str).str.strip() != "")]
n_img = len(df_img)
print(f"[数据检查] index.csv 共 {n_total} 行, 有图片 {n_img} 行, 会话 {df['session'].nunique()} 个")
dropped = n_total - n_img
if dropped:
    print(f"[数据检查] 训练时会自动剔除 {dropped} 行无图数据")

dt = df_img["timestamp_ms"].to_numpy(dtype=float)
if len(dt) > 1:
    d = np.diff(dt)
    d = d[d > 0]
    if len(d):
        med = float(np.median(d))
        p90 = float(np.percentile(d, 90))
        print(f"[数据检查] 帧间隔: 中位数 {med:.0f} ms (~{1000 / med:.0f} fps), P90 {p90:.0f} ms")
        if med > 40 or p90 > 300:
            print("[警告] 采样间隔过大(卡顿/低帧率), 航点与未来线标签会失真, 建议用修复后的代码重新采集 60fps 数据")
        else:
            print("[数据检查] 采样节奏正常")

try:
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "forza-visionai-research"))
    try:
        from train_v2 import add_derived_columns
    except Exception:
        from train import add_derived_columns
    d2 = add_derived_columns(df_img.copy(), steer_map=None)
    wp_frac = float(d2["wp_valid"].mean())
    print(f"[数据检查] 航点有效比例 wp_valid = {wp_frac:.1%}")
    if wp_frac < 0.3:
        print("[警告] 航点有效比例过低, ctrl/waypoint 头缺少监督, 建议重新采集后再正式训练")
except Exception as e:
    print(f"[数据检查] 航点检查跳过: {e}")
