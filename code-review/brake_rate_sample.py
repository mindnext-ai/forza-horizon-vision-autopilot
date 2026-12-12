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
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "forza-visionai-research")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from ckpt_utils import (
    atomic_json_save,
    file_sha256,
    load_checkpoint_state_dict,
    resolve_index_path,
    select_checkpoint,
)
from model_v4 import DrivingNetV4
from safety_field_v4 import SafetyFieldConfig, SafetyFieldV4
from train_fh6 import (
    ReadOnlyPackedStore,
    align_temporal_columns_by_frame_index,
    detect_fps,
)
from train_v4 import (
    DrivingDataset, PackedJpegStore, _PackBuildLock, IMG_WIDTH, IMG_HEIGHT,
    add_derived_columns, load_steer_map,
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sessions", default="manual_lap_16,manual_lap_17,manual_lap_18")
    p.add_argument("--n", type=int, default=64)
    p.add_argument("--min-brake-speed", type=float, default=5.0)
    p.add_argument("--brake-threshold", type=float, default=0.60)
    p.add_argument("--conf-weight", type=float, default=0.0)
    p.add_argument("--v5-corridor-ckpt", default=None,
                   help="可选 V5 走廊头权重路径；传入时启用 SafetyFieldV5 未来走廊打分")
    p.add_argument("--model-file", default=None,
                   help="指定权重文件名（默认由 select_checkpoint 自动选出）")
    p.add_argument("--model-dir", default=None,
                   help="权重目录（默认 data/models/run_v4）")
    p.add_argument("--out-json", default=None,
                   help="可选 JSON 报告输出路径")
    args = p.parse_args()

    sessions = [s.strip() for s in args.sessions.split(",") if s.strip()]
    model_dir = args.model_dir or os.path.join(ROOT, "data", "models", "run_v4")
    ckpt, _ = select_checkpoint(model_dir, args.model_file)
    meta_path = os.path.join(model_dir, "meta.json")
    if not os.path.isfile(meta_path):
        alt_meta = os.path.normpath(os.path.join(model_dir, "..", "meta.json"))
        if os.path.isfile(alt_meta):
            meta_path = alt_meta
    if ckpt is None or not os.path.isfile(ckpt):
        raise SystemExit(f"{model_dir} 无可用 model_v4 检查点")
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    wp_divisor = float(meta["waypoint_norm_divisor"])
    speed_norm = float(meta["speed_norm_divisor"])

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = DrivingNetV4(n_line_outputs=3, frame_stack=3,
                         n_waypoints=9, n_slip_outputs=6).to(device).eval()
    sd = load_checkpoint_state_dict(ckpt, device=device)
    miss, unexp = model.load_state_dict(sd, strict=False)
    assert not miss and not unexp, f"权重不匹配: missing={len(miss)} unexp={len(unexp)}"
    lang_emb = model.precompute_command_embeddings()[0:1].to(device)

    dataset_dir = os.path.join(ROOT, "data", "dataset")
    index = resolve_index_path(dataset_dir, "auto")
    steer_map = os.path.join(ROOT, "data", "steer_map.json")
    raw_df = pd.read_csv(index)
    raw_df = raw_df[raw_df["image_path"].notna()].reset_index(drop=True)
    df = add_derived_columns(raw_df, steer_map=load_steer_map(steer_map))
    df = align_temporal_columns_by_frame_index(df, detect_fps(df))
    df = df[df["session"].isin(sessions)].reset_index(drop=True)

    images_dir = os.path.join(dataset_dir, "images")
    store_prefix = os.path.join(dataset_dir, f"images_packed_{IMG_WIDTH}x{IMG_HEIGHT}")
    lock_path = os.path.join(dataset_dir, ".packed_build.lock")
    with _PackBuildLock(lock_path):
        manifest_p = f"{store_prefix}.manifest.json"
        has_all = all(
            os.path.isfile(f"{store_prefix}{ext}")
            for ext in (".bin", ".offsets.npy", ".paths.json")
        )
        manifest_ok = True
        if has_all and os.path.isfile(manifest_p):
            try:
                with open(manifest_p, "r", encoding="utf-8") as mf:
                    man = json.load(mf)
                manifest_ok = (
                    int(man.get("blob_bytes", -1)) == os.path.getsize(f"{store_prefix}.bin")
                    and man.get("offsets_sha256") == file_sha256(f"{store_prefix}.offsets.npy")
                    and man.get("paths_sha256") == file_sha256(f"{store_prefix}.paths.json")
                )
            except (OSError, ValueError, json.JSONDecodeError):
                manifest_ok = False
        if has_all and manifest_ok:
            packed = ReadOnlyPackedStore(store_prefix)
            valid_paths = set(packed.path_to_idx.keys())
        else:
            with open(f"{store_prefix}.paths.json", "r", encoding="utf-8") as f:
                valid_paths = set(json.load(f))
            packed = PackedJpegStore(images_dir, sorted(valid_paths), None, store_prefix)
    keep = df["image_path"].isin(valid_paths)
    for col in ("stack_path_1", "stack_path_2"):
        if col in df.columns:
            keep = keep & df[col].isin(valid_paths)
    df = df[keep].reset_index(drop=True)
    ds = DrivingDataset(df, augment=False, packed_store=packed, return_next=False)

    sf_cfg = SafetyFieldConfig(
        brake_risk_threshold=args.brake_threshold,
        conf_weight=args.conf_weight,
    )
    corridor_head = None
    if args.v5_corridor_ckpt:
        from corridor_world_v5 import CorridorHeadV5
        from safety_field_v5 import SafetyFieldV5

        corridor_head = CorridorHeadV5().to(device).eval()
        corridor_head.load_state_dict(
            load_checkpoint_state_dict(args.v5_corridor_ckpt, device=device), strict=True
        )
        sf = SafetyFieldV5(sf_cfg)
    else:
        sf = SafetyFieldV4(sf_cfg)

    print(f"检查点: {os.path.basename(ckpt)}  (设备 {device}, mode={'V5' if corridor_head else 'V4'}, conf_w={args.conf_weight})")
    print(f"抽样帧数/会话: {args.n}, 刹车阈值: {args.brake_threshold}, "
          f"最低刹车速度: {args.min_brake_speed} m/s")
    print("=" * 72)

    grand_brake = 0
    grand_total = 0
    per_session = {}
    t_all = []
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
            t0 = time.perf_counter()
            with torch.no_grad():
                _, aux = model(img, st, action=torch.zeros(1, 2, device=device),
                               lang_emb=lang_emb, return_aux=True)
                if corridor_head is not None:
                    c_pred, hw_pred = corridor_head(aux["fc1"])
                    c_np = c_pred[0].detach().cpu().numpy()
                    hw_np = hw_pred[0].detach().cpu().numpy()
                else:
                    c_np = hw_np = None
            trajs_m = aux["traj"][0].detach().cpu().numpy() * wp_divisor
            conf_np = aux["conf"][0].detach().cpu().numpy()
            if corridor_head is not None:
                sel = sf.score_with_future_corridor(
                    trajs_m, conf_np, speed,
                    corridor_center_m=c_np, corridor_half_w_m=hw_np,
                    wp_valid=wp_valid,
                )
            else:
                sel = sf.select_safest(trajs_m, conf_np, speed, wp_valid=wp_valid)
            t_all.append((time.perf_counter() - t0) * 1000.0)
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
        n = len(sample)
        mean = lambda a: float(np.mean(a)) if a else float("nan")
        rate = brakes / max(eligible, 1)
        per_session[session] = {
            "n": n, "brakes": brakes, "eligible": eligible,
            "brake_rate": round(rate, 4),
            "mean_risk": round(mean(risk_vals), 4),
            "lat_risk": round(mean(comp["lat"]), 4),
            "curv_risk": round(mean(comp["curv"]), 4),
            "conf_risk": round(mean(comp["conf"]), 4),
            "corr_risk": round(mean(comp["corr"]), 4),
        }
        print(f"[{session}] 抽样 {n} 帧")
        print(f"  刹车率: {brakes}/{eligible} ({rate:.1%})  "
              f"(speed>{args.min_brake_speed} 视为可刹)")
        print(f"  平均风险: {mean(risk_vals):.3f}  "
              f"lat={mean(comp['lat']):.3f} curv={mean(comp['curv']):.3f} "
              f"conf={mean(comp['conf']):.3f} corr={mean(comp['corr']):.3f}")
        grand_brake += brakes
        grand_total += eligible
    print("=" * 72)
    avg_ms = float(np.mean(t_all)) if t_all else 0.0
    print(f"合计刹车率: {grand_brake}/{grand_total} "
          f"({grand_brake / max(grand_total, 1):.1%}), 平均耗时: {avg_ms:.2f}ms/帧")
    if args.out_json:
        atomic_json_save({
            "ckpt": ckpt,
            "mode": "V5" if corridor_head else "V4",
            "v5_corridor_ckpt": args.v5_corridor_ckpt,
            "conf_weight": args.conf_weight,
            "brake_threshold": args.brake_threshold,
            "total_brakes": grand_brake,
            "total_frames": grand_total,
            "total_brake_rate": round(grand_brake / max(grand_total, 1), 4),
            "avg_ms_per_frame": round(avg_ms, 3),
            "per_session": per_session,
        }, args.out_json)
        print(f"JSON 报告已写入: {args.out_json}")


if __name__ == "__main__":
    main()
