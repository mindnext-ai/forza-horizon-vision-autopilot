# -*- coding: utf-8 -*-
"""V3 预训练: data/dataset/index.csv -> DrivingNetV3 (CBAM + VLA)。

以原版 train.py 数据管道为骨架（SESSIONS / 派生列 / 打包图像库 / 采样权重 /
teacher forcing / mono 正则 / 逐头加权 L1 全部保留），改动点：
  - 模型换成 DrivingNetV3（原版权重可热启动，CBAM/VLA 参数随机初始化）
  - 差分学习率：backbone --lr，CBAM+VLA 新增参数 --lr-new
  - 指令条件训练：每样本随机分配一条 VLA 指令，让 FiLM 学到指令差异
  - 产物 model_v3_N.pt（原版产物命名不受影响）

用法:
  python train_v3.py --dataset-dir ../data/dataset --out-dir ../data/models/run_v3 \
      --epochs 15 --batch-size 32 --legacy-weights ../data/models/run/model_30.pt
"""

import argparse
import csv
import datetime
import json
import os
import random
import sys
import tempfile
import time

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from ckpt_utils import file_sha256
from model_v4 import DrivingNetV4, FC1_DIM, N_WP_DIMS, CTRL_LINE_SCALE
from vla_v3 import DRIVING_COMMANDS, N_DEFAULT_COMMANDS, command_index
from trajectory_head_v4 import trajectory_matching_loss
from world_model_v4 import next_feature_loss, rollout_feature_loss

# ---- session 注册表: session -> (driver, wp_dirty) ----
# driver: "user"=手柄 / "anna"=游戏AI; wp_dirty=路径不可信时屏蔽航点
USER, ANNA = "user", "anna"
SESSIONS = {
    "20260713_231954": (ANNA, False), "20260713_232256": (ANNA, False),
    "20260713_232515": (ANNA, False), "20260713_232731": (ANNA, True),
    "20260713_233355": (ANNA, False), "20260713_233916": (ANNA, False),
    "20260713_234344": (ANNA, False), "20260713_235058": (ANNA, True),
    "20260714_000005": (ANNA, False), "20260714_000548": (ANNA, False),
    "20260714_001348": (ANNA, False), "20260715_013308": (ANNA, False),
    "20260715_014055": (ANNA, False), "20260715_014606": (ANNA, False),
    "20260715_014955": (ANNA, False), "20260715_015746": (ANNA, False),
    "20260715_021453": (ANNA, False), "20260715_022413": (ANNA, False),
    "20260715_174823": (ANNA, False), "20260715_180559": (ANNA, False),
    "20260715_183233": (ANNA, False), "20260716_165844": (USER, True),
    "20260716_170444": (USER, True), "20260716_171253": (USER, True),
    "20260716_171648": (USER, True), "20260716_190309": (USER, True),
    "20260716_190905": (USER, True), "20260716_191555": (USER, False),
    "20260716_193042": (USER, False), "20260717_011400": (USER, False),
    "20260717_012409": (USER, False), "20260717_013035": (USER, False),
    "20260717_153645": (USER, False), "20260717_161506": (USER, False),
    "20260717_213500": (ANNA, False), "20260717_214044": (ANNA, False),
    "20260717_220133": (ANNA, False), "20260718_144228": (USER, False),
    "20260718_145420": (USER, False), "20260718_210807": (USER, False),
    "20260718_211213": (USER, False), "20260718_211707": (USER, True),
    "20260718_212218": (USER, True),
    # ---- 本地 FH4 采集会话 (2026-08) ----
    "manual_lap_11": (USER, True),   # 采集修复前的低帧率数据, 航点/未来线标签不可信, 排除
    "manual_lap_12": (USER, True),
    "manual_lap_13": (USER, True),
    "manual_lap_14": (USER, True),
    "manual_lap_15": (USER, True),
    "manual_lap_16": (USER, False),
    "manual_lap_17": (USER, False),
    "manual_lap_18": (USER, False),
}


def _check_sessions(sessions):
    unknown = sorted(set(sessions) - set(SESSIONS))
    if unknown:
        raise SystemExit(f"未登记 session: {unknown}，请在 SESSIONS 中标注后重试")


def _is_user(s):
    return SESSIONS[s][0] == USER


def _wp_ok(s):
    return not SESSIONS[s][1]


# ---- 超参数 ----
IMG_WIDTH, IMG_HEIGHT = 320, 180
SPEED_NORM_DIVISOR = 100.0
ACCEL_Z_NORM_DIVISOR = 20.0
LOW_SPEED_THRESHOLD = 8.0
VIDEO_FPS = 60.0

LINE_FUTURE_OFFSETS_S = [0.5, 1.0]
N_LINE_OUTPUTS = 1 + len(LINE_FUTURE_OFFSETS_S)
SESSION_LINE_MIN_STD = 0.05
LINE_SIGN_DEADBAND = 0.15
LINE_SIGN_MARGIN = 0.2
LINE_SIGN_WEIGHT = 3.0
LINE_OFF_DEADBAND = 0.25
OVERSAMPLE_LINE_COEF = 6.0
CTRL_STEER_LINE_BOOST = 2.5
LINE_CTRL_FORCE_TF = True

FRAME_STACK = 3
FRAME_STRIDE_S = 0.1

WAYPOINT_ARC_DISTS_M = [8.0, 12.0, 17.0, 23.0, 30.0, 40.0, 52.0, 66.0, 85.0]
N_WAYPOINTS = len(WAYPOINT_ARC_DISTS_M)
WAYPOINT_NORM_DIVISOR = 50.0
POS_JUMP_FACTOR = 3.0
POS_JUMP_MIN_M = 2.0

SLIP_OFFSETS_S = [0.0, 0.25, 0.5]
N_SLIP_OUTPUTS = 2 * len(SLIP_OFFSETS_S)
SLIP_CLIP = 2.0
SLIP_NORM_DIVISOR = 2.0
N_CTRL_OUTPUTS = 2

CTRL_TEACHER_FORCING = 0.5
MONO_WEIGHT = 0.5

STEER_MAP_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              "..", "data", "steer_map.json")
ANNA_STEER_LOSS_SCALE = 0.4
ANNA_STEER_SAT_SCALE = 0.5

VTARGET_DECEL = 6.0
VTARGET_KP = 0.15
VTARGET_SCALE = 1.05

LOSS_WEIGHTS = {
    "steer": 8.0, "throttle": 2.0, "line": 6.0, "waypoint": 6.0,
    "wpspeed": 3.0, "slip": 3.0, "ctrl_steer": 8.0, "ctrl_throttle": 4.0,
}

# ---- V4 added losses ----
V4_TRAJ_LOSS_WEIGHT = 1.0
V4_WM_LOSS_WEIGHT = 1.0
V4_N_CANDIDATES = 8
V4_WORLD_HIDDEN = 64
V4_TRAJ_SAFETY_WEIGHT = 0.5      # 冲突损失权重（VADv2 L_conflict：压低压线/贴墙候选概率）
V4_TRAJ_SAFETY_LAT_LIMIT = 0.10  # 近场横向偏移限（归一化 ≈5m），正常弯道近场远低于此值
V4_WM_ROLLOUT_STEPS = 3          # 世界模型多步 rollout loss 的步数（自回归，对齐推理）

OVERSAMPLE_STEER_COEF = 4.0
OVERSAMPLE_BRAKE_COEF = 5.0
OVERSAMPLE_SPEED_COEF = 6.0
OVERSAMPLE_TRANSITION_WEIGHT = 5.0
OVERSAMPLE_CURV_COEF = 2.5
OVERSAMPLE_MAX_WEIGHT = 30.0
SLIPPING_FRAME_WEIGHT = 0.3
SLIPPING_SLIP_THRESH = 2.0
PREV_THROTTLE_AUGMENT_PROB = 0.5
DROP_DIRTY_SESSIONS = True


def parse_args():
    p = argparse.ArgumentParser(description="V3 预训练驾驶模型 (CBAM + VLA)")
    p.add_argument("--dataset-dir", default="../data/dataset")
    p.add_argument("--out-dir", default="../data/models/run_v3")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--start-epoch", type=int, default=1,
                   help="起始轮号（配合 --resume 断点续训，产物按全局轮号命名）")
    p.add_argument("--resume", default=None,
                   help="从已有 V4 检查点继续训练（如 model_v4_9.pt）")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lr-new", type=float, default=1e-3,
                   help="CBAM+VLA 新增参数的学习率")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--gap-frac", type=float, default=0.02)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--prefetch-factor", type=int, default=4,
                   help="DataLoader 预取批次数（加大可缓解 JPEG 解码瓶颈）")
    p.add_argument("--no-pin-memory", action="store_true",
                   help="关闭 DataLoader pin_memory（Windows 上 worker+persistent+pin_memory 易触发 shared-event 崩溃，见变更记录 §46）")
    p.add_argument("--steer-map", default=STEER_MAP_PATH)
    p.add_argument("--legacy-weights", default=None,
                   help="原版 DrivingNet 权重路径（热启动）；不指定则随机初始化")
    p.add_argument("--no-commands", action="store_true",
                   help="关闭 VLA 指令条件训练（FiLM 保持恒等，等同原版训练）")
    p.add_argument("--limit-frames", type=int, default=0,
                   help="冒烟模式: 每段仅使用前 N 帧（0=全部）")
    p.add_argument("--amp", action="store_true",
                   help="混合精度训练（CUDA 下显著加速并降低显存占用）")
    return p.parse_args()


def load_steer_map(path):
    if not path or not os.path.isfile(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    grid = np.asarray(d["speed_grid"], dtype=np.float64)
    ratio = np.asarray(d["ratio"], dtype=np.float64)
    if grid.shape != ratio.shape or len(grid) < 2:
        raise SystemExit(f"steer_map 格式非法: {path}")
    print(f"已加载 steer_map: {path}")
    return grid, ratio


def apply_steer_map(steer, speed, steer_map):
    grid, ratio = steer_map
    rho = np.interp(np.asarray(speed, dtype=np.float64), grid, ratio)
    mapped = np.asarray(steer, dtype=np.float64) * rho
    sat = np.abs(mapped) > 1.0
    return np.clip(mapped, -1.0, 1.0), sat


class _Tee:
    def __init__(self, stream, f):
        self.stream, self.f = stream, f

    def write(self, s):
        self.stream.write(s)
        self.f.write(s)
        self.f.flush()

    def flush(self):
        self.stream.flush()
        self.f.flush()


def head_slices():
    line_lo, line_hi = 2, 2 + N_LINE_OUTPUTS
    wp_lo, wp_hi = line_hi, line_hi + N_WP_DIMS * N_WAYPOINTS
    wpspd_lo, wpspd_hi = wp_hi, wp_hi + N_WAYPOINTS
    slip_lo, slip_hi = wpspd_hi, wpspd_hi + N_SLIP_OUTPUTS
    return [
        ("steer", 0, 1), ("throttle", 1, 2), ("line", line_lo, line_hi),
        ("waypoint", wp_lo, wp_hi), ("wpspeed", wpspd_lo, wpspd_hi),
        ("slip", slip_lo, slip_hi),
        ("ctrl_steer", slip_hi, slip_hi + 1),
        ("ctrl_throttle", slip_hi + 1, slip_hi + 2),
    ]


def loss_weight_vector(device):
    w = LOSS_WEIGHTS
    return torch.tensor(
        [w["steer"], w["throttle"]]
        + [w["line"] / N_LINE_OUTPUTS] * N_LINE_OUTPUTS
        + [w["waypoint"] / (N_WP_DIMS * N_WAYPOINTS)] * (N_WP_DIMS * N_WAYPOINTS)
        + [w["wpspeed"] / N_WAYPOINTS] * N_WAYPOINTS
        + [w["slip"] / N_SLIP_OUTPUTS] * N_SLIP_OUTPUTS
        + [w["ctrl_steer"], w["ctrl_throttle"]],
        device=device,
    )


def build_meta(steer_map_path=None):
    return {
        "img_width": IMG_WIDTH,
        "img_height": IMG_HEIGHT,
        "speed_norm_divisor": SPEED_NORM_DIVISOR,
        "accel_z_norm_divisor": ACCEL_Z_NORM_DIVISOR,
        "state_mode": "full",
        "state_dim": 3,
        "state_inputs": ["speed_norm", "accel_z_norm", "prev_throttle"],
        "n_line_outputs": N_LINE_OUTPUTS,
        "line_future_offsets_s": LINE_FUTURE_OFFSETS_S,
        "frame_stack": FRAME_STACK,
        "frame_stride_s": FRAME_STRIDE_S,
        "backbone": "resnet18",
        "fc1_dim": FC1_DIM,
        "n_waypoints": N_WAYPOINTS,
        "wp_dims": N_WP_DIMS,
        "waypoint_arc_dists_m": WAYPOINT_ARC_DISTS_M,
        "waypoint_norm_divisor": WAYPOINT_NORM_DIVISOR,
        "wp_speed": True,
        "wpspeed_speed_anchored": True,
        "n_slip_outputs": N_SLIP_OUTPUTS,
        "slip_offsets_s": SLIP_OFFSETS_S,
        "slip_norm_divisor": SLIP_NORM_DIVISOR,
        "slip_supervised": True,
        "has_ctrl_head": True,
        "n_ctrl_outputs": N_CTRL_OUTPUTS,
        "ctrl_decoupled": True,
        "slip_action_conditioned": True,
        "vtarget": True,
        "vtarget_params": {"decel": VTARGET_DECEL, "kp": VTARGET_KP, "scale": VTARGET_SCALE},
        "ctrl_teacher_forcing": CTRL_TEACHER_FORCING,
        "line_sign": {
            "deadband": LINE_SIGN_DEADBAND, "margin": LINE_SIGN_MARGIN,
            "weight": LINE_SIGN_WEIGHT,
        },
        "line_follow": {
            "ctrl_line_scale": CTRL_LINE_SCALE,
            "line_off_deadband": LINE_OFF_DEADBAND,
            "ctrl_steer_line_boost": CTRL_STEER_LINE_BOOST,
            "line_ctrl_force_tf": LINE_CTRL_FORCE_TF,
            "oversample_line_coef": OVERSAMPLE_LINE_COEF,
            "line_to_steer_residual": True,
        },
        "anna_steer_map": steer_map_path,
        "anna_steer_loss_scale": ANNA_STEER_LOSS_SCALE,
        "ctrl_src": "geom",
        "version": "v18.3",
        "v3_build": "2026-08-07",
        "v3_model": "DrivingNetV3",
        "v3_cbam": True,
        "v3_vla": True,
        "v3_n_commands": N_DEFAULT_COMMANDS,
        "v3_commands": DRIVING_COMMANDS,
        "v3_lang_dim": 64,
        "v4_build": "2026-08-11",
        "v4_model": "DrivingNetV4",
        "v4_vla_attn": True,
        "v4_n_candidates": V4_N_CANDIDATES,
        "v4_world_hidden": V4_WORLD_HIDDEN,
        "v4_loss_weights": {
            "trajectory": V4_TRAJ_LOSS_WEIGHT,
            "world_model": V4_WM_LOSS_WEIGHT,
        },
    }


class _CsvLogger:
    def __init__(self, path, flush_every=200):
        self.path, self.flush_every = path, flush_every
        self.f = self.writer = None
        self.n = 0

    def log(self, row):
        if self.f is None:
            self.f = open(self.path, "a", newline="", encoding="utf-8")
            self.writer = csv.DictWriter(self.f, fieldnames=list(row))
            if self.f.tell() == 0:
                self.writer.writeheader()
        self.writer.writerow(row)
        self.n += 1
        if self.n % self.flush_every == 0:
            self.f.flush()

    def close(self):
        if self.f is not None:
            self.f.flush()
            self.f.close()


def add_derived_columns(df, steer_map=None):
    df = df.sort_values(["session", "frame_index"]).reset_index(drop=True)
    sessions = df["session"].unique()
    _check_sessions(sessions)

    df["steer_ok"] = df["session"].map({s: float(_is_user(s)) for s in sessions})
    df["is_anna"] = df["session"].map({s: float(not _is_user(s)) for s in sessions})
    df["steer_raw"] = df["steer"].astype(float)
    df["steer_sup"] = df["steer_ok"].astype(float)
    anna_sessions = sorted(s for s in sessions if not _is_user(s))
    if anna_sessions:
        if steer_map is not None:
            anna_mask = df["is_anna"] > 0
            mapped, sat = apply_steer_map(
                df.loc[anna_mask, "steer_raw"].to_numpy(),
                df.loc[anna_mask, "speed"].to_numpy(),
                steer_map,
            )
            df.loc[anna_mask, "steer"] = mapped
            scales = np.full(anna_mask.sum(), ANNA_STEER_LOSS_SCALE, dtype=np.float64)
            scales[sat] *= ANNA_STEER_SAT_SCALE
            df.loc[anna_mask, "steer_sup"] = scales
            print(f"安娜 {len(anna_sessions)} 段 steer 已映射可监督")
        else:
            print(f"安娜 {len(anna_sessions)} 段无 steer_map，steer/slip 屏蔽")

    df["throttle"] = df["accel"] - df["brake"]
    df["prev_throttle"] = df.groupby("session")["throttle"].shift(1).fillna(0.0)
    for i, sec in enumerate(LINE_FUTURE_OFFSETS_S):
        k = int(round(sec * VIDEO_FPS))
        df[f"norm_line_f{i}"] = df.groupby("session")["norm_line"].shift(-k)
        df[f"norm_line_f{i}"] = df[f"norm_line_f{i}"].fillna(df["norm_line"])
    stride_frames = max(1, int(round(FRAME_STRIDE_S * VIDEO_FPS)))
    for j in range(1, FRAME_STACK):
        df[f"stack_path_{j}"] = df.groupby("session")["image_path"].shift(j * stride_frames)
        df[f"stack_path_{j}"] = df[f"stack_path_{j}"].fillna(df["image_path"])

    session_std = df.groupby("session")["norm_line"].std().fillna(0.0)
    has_route = session_std >= SESSION_LINE_MIN_STD
    df["session_clean"] = df["session"].map(has_route).astype(float)

    if "pos_x" not in df.columns:
        raise SystemExit("index.csv 缺少 pos_x/pos_z/yaw")
    for i in range(N_WAYPOINTS):
        df[f"wp{i}_lat"] = 0.0
        df[f"wp{i}_fwd"] = 0.0
        df[f"wp{i}_spd"] = 0.0
    df["wp_valid"] = 0.0
    for _session, g in df.groupby("session"):
        gi = g.index.to_numpy()
        x, z, yaw = g["pos_x"].to_numpy(), g["pos_z"].to_numpy(), g["yaw"].to_numpy()
        spd = g["speed"].to_numpy()
        ddx, ddz = np.diff(x), np.diff(z)
        disp = np.hypot(ddx, ddz)
        expect = spd[:-1] / VIDEO_FPS
        is_jump = disp > np.maximum(POS_JUMP_FACTOR * expect, POS_JUMP_MIN_M)
        fwd_step = ddz * np.cos(yaw[:-1]) + ddx * np.sin(yaw[:-1])
        is_break = is_jump | (fwd_step < -0.05)
        step = np.where(is_break, expect, disp)
        arc = np.concatenate([[0.0], np.cumsum(step)])
        seg = np.concatenate([[0], np.cumsum(is_break)])
        cos_y, sin_y = np.cos(yaw), np.sin(yaw)
        valid = np.ones(len(g), dtype=bool)
        for i, dist in enumerate(WAYPOINT_ARC_DISTS_M):
            j = np.searchsorted(arc, arc + dist)
            ok = j < len(g)
            jj = np.clip(j, 0, len(g) - 1)
            ok &= seg[jj] == seg
            dx, dz = x[jj] - x, z[jj] - z
            df.loc[gi, f"wp{i}_lat"] = np.where(ok, dx * cos_y - dz * sin_y, 0.0) / WAYPOINT_NORM_DIVISOR
            df.loc[gi, f"wp{i}_fwd"] = np.where(ok, dz * cos_y + dx * sin_y, 0.0) / WAYPOINT_NORM_DIVISOR
            df.loc[gi, f"wp{i}_spd"] = np.where(ok, spd[jj], 0.0) / SPEED_NORM_DIVISOR
            valid &= ok
        df.loc[gi, "wp_valid"] = valid.astype(float)

    wp_dirty = sorted(s for s in sessions if not _wp_ok(s))
    if wp_dirty:
        hit = df["session"].isin(wp_dirty)
        df.loc[hit, "wp_valid"] = 0.0

    spd_mat = df[[f"wp{i}_spd" for i in range(N_WAYPOINTS)]].to_numpy() * SPEED_NORM_DIVISOR
    v_allow = spd_mat[:, -1].copy()
    for i in range(N_WAYPOINTS - 2, -1, -1):
        ds = WAYPOINT_ARC_DISTS_M[i + 1] - WAYPOINT_ARC_DISTS_M[i]
        v_allow = np.minimum(spd_mat[:, i], np.sqrt(v_allow ** 2 + 2.0 * VTARGET_DECEL * ds))
    df["v_target"] = np.sqrt(v_allow ** 2 + 2.0 * VTARGET_DECEL * WAYPOINT_ARC_DISTS_M[0])

    slip_cols = ["slip_fl", "slip_fr", "slip_rl", "slip_rr"]
    if not all(c in df.columns for c in slip_cols):
        raise SystemExit("index.csv 缺少 slip_fl/fr/rl/rr")
    df["slip_front"] = df[["slip_fl", "slip_fr"]].max(axis=1).clip(0.0, SLIP_CLIP) / SLIP_NORM_DIVISOR
    df["slip_rear"] = df[["slip_rl", "slip_rr"]].max(axis=1).clip(0.0, SLIP_CLIP) / SLIP_NORM_DIVISOR
    for i, sec in enumerate(SLIP_OFFSETS_S):
        k = int(round(sec * VIDEO_FPS))
        for axle in ("front", "rear"):
            col = f"slip_{axle}_f{i}"
            df[col] = df.groupby("session")[f"slip_{axle}"].shift(-k) if k > 0 else df[f"slip_{axle}"]
            df[col] = df[col].fillna(df[f"slip_{axle}"])
    df["slip_valid"] = 1.0
    return df


def make_split(df, val_frac, gap_frac):
    train_idx, val_idx = [], []
    for _session, g in df.groupby("session"):
        g = g.sort_values("frame_index")
        n = len(g)
        val_n = max(1, int(n * val_frac))
        gap_n = max(1, int(n * gap_frac))
        train_end = max(1, n - val_n - gap_n)
        train_idx.extend(g.index[:train_end].tolist())
        val_idx.extend(g.index[n - val_n:].tolist())
    return train_idx, val_idx


class _PackBuildLock:
    """进程级打包排他锁，防止多进程并发读写混杂 PackedJpegStore 生成代次。"""

    def __init__(self, lock_path: str, timeout_s: float = 120.0):
        self.lock_path = lock_path
        self.timeout_s = timeout_s
        self._fp = None

    def __enter__(self):
        os.makedirs(os.path.dirname(os.path.abspath(self.lock_path)), exist_ok=True)
        fp = open(self.lock_path, "a+b")
        deadline = time.perf_counter() + self.timeout_s
        while True:
            try:
                fp.seek(0, os.SEEK_END)
                if fp.tell() == 0:
                    fp.write(b"0")
                    fp.flush()
                fp.seek(0)
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(fp.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                self._fp = fp
                return self
            except OSError:
                if time.perf_counter() >= deadline:
                    fp.close()
                    raise RuntimeError(f"等待打包锁超时: {self.lock_path}")
                time.sleep(0.05)

    def __exit__(self, *args):
        if self._fp is None:
            return
        try:
            self._fp.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self._fp.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(self._fp.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        finally:
            self._fp.close()
            self._fp = None


class PackedJpegStore:
    def __init__(self, images_dir, rel_paths, cache_dir, store_prefix):
        unique_paths = sorted(set(rel_paths))
        self.path_to_idx = {p: i for i, p in enumerate(unique_paths)}
        self.blob_path = f"{store_prefix}.bin"
        offsets_path = f"{store_prefix}.offsets.npy"
        paths_path = f"{store_prefix}.paths.json"
        manifest_path = f"{store_prefix}.manifest.json"
        lock_dir = os.path.dirname(os.path.abspath(store_prefix))
        lock_path = os.path.join(lock_dir, ".packed_build.lock")
        with _PackBuildLock(lock_path):
            reuse = False
            offsets = None
            if (
                os.path.exists(self.blob_path)
                and os.path.exists(offsets_path)
                and os.path.exists(paths_path)
            ):
                try:
                    with open(paths_path, "r", encoding="utf-8") as f:
                        paths_ok = json.load(f) == unique_paths
                    offsets_cand = np.load(offsets_path)
                    blob_size = os.path.getsize(self.blob_path)
                    offsets_ok = (
                        offsets_cand.ndim == 1
                        and len(offsets_cand) == len(unique_paths) + 1
                        and int(offsets_cand[0]) == 0
                        and bool(np.all(np.diff(offsets_cand) >= 0))
                        and int(offsets_cand[-1]) == blob_size
                    )
                    manifest_ok = True
                    if os.path.exists(manifest_path):
                        with open(manifest_path, "r", encoding="utf-8") as mf:
                            man = json.load(mf)
                        manifest_ok = (
                            isinstance(man, dict)
                            and int(man.get("n_images", -1)) == len(unique_paths)
                            and int(man.get("blob_bytes", -1)) == blob_size
                            and man.get("offsets_sha256") == file_sha256(offsets_path)
                            and man.get("paths_sha256") == file_sha256(paths_path)
                        )
                    if paths_ok and offsets_ok and manifest_ok:
                        reuse = True
                        offsets = offsets_cand
                except (OSError, ValueError, json.JSONDecodeError):
                    reuse = False
            if reuse:
                self.offsets = offsets
                print(f"复用图像库: {self.blob_path}")
            else:
                self._build(images_dir, unique_paths, cache_dir,
                            offsets_path, paths_path, manifest_path)
        self._blob = None

    def _build(self, images_dir, unique_paths, cache_dir,
               offsets_path, paths_path, manifest_path):
        from concurrent.futures import ThreadPoolExecutor
        n = len(unique_paths)
        print(f"打包图像库: {n} 张 -> {self.blob_path}")

        def encode(rel):
            if cache_dir:
                cache_file = os.path.join(cache_dir, rel)
                if os.path.exists(cache_file):
                    with open(cache_file, "rb") as f:
                        return f.read()
            img = None
            raw = None
            for attempt in range(3):
                try:
                    with open(os.path.join(images_dir, rel), "rb") as f:
                        raw = f.read()
                    img = cv2.imdecode(
                        np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
                except OSError:
                    img = None
                if img is not None and img.size > 0:
                    break
                time.sleep(0.5 * (attempt + 1))
            if img is None or img.size == 0:
                raise SystemExit(f"[打包] 无法读取图片: {rel}")
            img = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT), interpolation=cv2.INTER_AREA)
            _ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
            return buf.tobytes()

        parent = os.path.dirname(os.path.abspath(self.blob_path))
        base = os.path.basename(self.blob_path)
        os.makedirs(parent, exist_ok=True)
        offsets = np.zeros(n + 1, dtype=np.int64)
        tmp_files = []

        def _mk_tmp(tag: str) -> str:
            fd, p = tempfile.mkstemp(dir=parent, prefix=f".{base}.{tag}.", suffix=".tmp")
            os.close(fd)
            tmp_files.append(p)
            return p

        try:
            fd_blob, tmp_blob = tempfile.mkstemp(dir=parent, prefix=f".{base}.bin.", suffix=".tmp")
            tmp_files.append(tmp_blob)
            with os.fdopen(fd_blob, "wb") as blob, ThreadPoolExecutor(max_workers=1) as ex:
                for i, data in enumerate(ex.map(encode, unique_paths)):
                    blob.write(data)
                    offsets[i + 1] = offsets[i] + len(data)
                    if (i + 1) % 10000 == 0 or i + 1 == n:
                        print(f"  打包: {i + 1}/{n}")
                blob.flush()
            if int(offsets[-1]) != os.path.getsize(tmp_blob):
                raise RuntimeError("打包图像库大小校验不一致，中止发布")

            tmp_offsets = _mk_tmp("off")
            with open(tmp_offsets, "wb") as f:
                np.save(f, offsets)
            tmp_paths = _mk_tmp("paths")
            with open(tmp_paths, "w", encoding="utf-8") as f:
                json.dump(unique_paths, f)
            tmp_manifest = _mk_tmp("man")
            manifest = {
                "version": 1,
                "generation": f"{os.getpid()}_{time.time_ns()}",
                "n_images": n,
                "blob_bytes": int(offsets[-1]),
                "offsets_sha256": file_sha256(tmp_offsets),
                "paths_sha256": file_sha256(tmp_paths),
            }
            with open(tmp_manifest, "w", encoding="utf-8") as f:
                json.dump(manifest, f, ensure_ascii=False, indent=2)

            if os.path.exists(manifest_path):
                os.remove(manifest_path)
            os.replace(tmp_blob, self.blob_path)
            os.replace(tmp_offsets, offsets_path)
            os.replace(tmp_paths, paths_path)
            os.replace(tmp_manifest, manifest_path)
            self.offsets = offsets
        except BaseException:
            for p_tmp in tmp_files:
                if os.path.exists(p_tmp):
                    try:
                        os.remove(p_tmp)
                    except OSError:
                        pass
            raise

    def close(self):
        if self._blob is not None:
            mmap_obj = getattr(self._blob, "_mmap", None)
            self._blob = None
            if mmap_obj is not None:
                try:
                    mmap_obj.close()
                except OSError:
                    pass

    def __getstate__(self):
        d = self.__dict__.copy()
        d["_blob"] = None
        return d

    def get(self, rel_path):
        if self._blob is None:
            self._blob = np.memmap(self.blob_path, dtype=np.uint8, mode="r")
        i = self.path_to_idx[rel_path]
        data = self._blob[self.offsets[i]:self.offsets[i + 1]]
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


class DrivingDataset(Dataset):
    def __init__(self, df, augment, packed_store, prev_throttle_augment_prob=0.0,
                 command_training=False, return_next=False, n_future=0):
        self.df = df.reset_index(drop=True)
        self.augment = augment
        self.packed_store = packed_store
        self.prev_throttle_augment_prob = prev_throttle_augment_prob
        self.command_training = command_training
        self.return_next = return_next
        self.n_future = n_future

    def __len__(self):
        return len(self.df)

    def _load_stack(self, paths, do_flip):
        frames = [self.packed_store.get(p) for p in paths]
        img = frames[0] if len(frames) == 1 else np.concatenate(frames, axis=2)
        if do_flip:
            img = np.ascontiguousarray(img[:, ::-1, :])
        img = img.astype(np.float32) / 255.0
        return torch.from_numpy(np.transpose(img, (2, 0, 1)))

    def _find_row(self, idx, delta):
        """返回 frame_index 偏移 delta 的同 session 行；找不到返回 None。"""
        row = self.df.iloc[idx]
        target_fi = int(row["frame_index"]) + delta
        j = idx + 1
        while j < len(self.df):
            rj = self.df.iloc[j]
            if rj["session"] != row["session"]:
                break
            if int(rj["frame_index"]) == target_fi:
                return rj
            if int(rj["frame_index"]) > target_fi:
                break
            j += 1
        return None

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        steer = float(row["steer"])
        throttle = float(row["throttle"])
        line_targets = [float(row["norm_line"])] + [
            float(row[f"norm_line_f{i}"]) for i in range(N_LINE_OUTPUTS - 1)
        ]
        wp_targets = []
        for i in range(N_WAYPOINTS):
            wp_targets += [float(row[f"wp{i}_lat"]), float(row[f"wp{i}_fwd"])]
        wpspd_targets = [float(row[f"wp{i}_spd"]) for i in range(N_WAYPOINTS)]
        slip_targets = []
        for i in range(len(SLIP_OFFSETS_S)):
            slip_targets += [float(row[f"slip_front_f{i}"]), float(row[f"slip_rear_f{i}"])]

        line_mask = float(row["session_clean"])
        wp_mask = float(row["wp_valid"])
        steer_mask = float(row["steer_sup"])
        slip_mask = float(row["slip_valid"]) * float(row["steer_ok"])

        do_flip = self.augment and random.random() < 0.5
        if do_flip:
            steer = -steer
            line_targets = [-v for v in line_targets]
            for i in range(0, len(wp_targets), 2):
                wp_targets[i] = -wp_targets[i]

        paths = [row[f"stack_path_{j}"] for j in range(FRAME_STACK - 1, 0, -1)] + [row["image_path"]]
        image_t = self._load_stack(paths, do_flip)

        next_image_t = None
        future_actions = None
        future_image_t = None
        if self.return_next:
            row_next = self._find_row(idx, 1)
            if row_next is None:
                row_next = row  # end of sequence: persistent prior
            paths_next = ([row_next[f"stack_path_{k}"]
                           for k in range(FRAME_STACK - 1, 0, -1)]
                          + [row_next["image_path"]])
            next_image_t = self._load_stack(paths_next, do_flip)
            # 多步 rollout：未来动作序列 (n_future,2) + 第 n_future 步后的帧，
            # 供世界模型自回归 rollout 对齐推理分布。
            if self.n_future > 0:
                acts = []
                for k in range(1, self.n_future + 1):
                    rk = self._find_row(idx, k)
                    if rk is None:
                        rk = row  # 越界回退当前帧（persistent prior）
                    a_steer = float(rk["steer"])
                    a_thr = float(rk["throttle"])
                    if do_flip:
                        a_steer = -a_steer
                    acts.append([a_steer, a_thr])
                future_actions = torch.tensor(acts, dtype=torch.float32)  # (n_future, 2)
                row_far = self._find_row(idx, self.n_future)
                if row_far is None:
                    row_far = row
                paths_far = ([row_far[f"stack_path_{k}"]
                              for k in range(FRAME_STACK - 1, 0, -1)]
                             + [row_far["image_path"]])
                future_image_t = self._load_stack(paths_far, do_flip)

        speed = float(row["speed"])
        accel_z = float(row["accel_z"])
        prev_throttle = float(row["prev_throttle"])
        if self.prev_throttle_augment_prob > 0 and random.random() < self.prev_throttle_augment_prob:
            prev_throttle = random.uniform(-1.0, 1.0)
            slip_mask = 0.0
        if self.prev_throttle_augment_prob > 0 and random.random() < self.prev_throttle_augment_prob:
            accel_z = random.uniform(-ACCEL_Z_NORM_DIVISOR, ACCEL_Z_NORM_DIVISOR)
            slip_mask = 0.0
        accel_z_norm = max(-1.0, min(1.0, accel_z / ACCEL_Z_NORM_DIVISOR))
        state_t = torch.tensor(
            [speed / SPEED_NORM_DIVISOR, accel_z_norm, prev_throttle], dtype=torch.float32)

        throttle_cf = throttle
        if float(row["wp_valid"]) > 0:
            v_allow = float(row["v_target"]) * VTARGET_SCALE
            if speed > v_allow:
                throttle_cf = min(throttle_cf, max(-1.0, VTARGET_KP * (v_allow - speed)))

        target_t = torch.tensor(
            [steer, throttle] + line_targets + wp_targets + wpspd_targets + slip_targets
            + [steer, throttle_cf], dtype=torch.float32)
        cmd = random.randrange(N_DEFAULT_COMMANDS) if self.command_training else 0
        out = (image_t, state_t, target_t,
               torch.tensor(line_mask), torch.tensor(wp_mask),
               torch.tensor(slip_mask), torch.tensor(steer_mask),
               torch.tensor(cmd, dtype=torch.long))
        if self.return_next:
            out = out + (next_image_t,)
            if self.n_future > 0:
                out = out + (future_actions, future_image_t)
        return out


def compute_sample_weights(df):
    low_speed_factor = ((LOW_SPEED_THRESHOLD - df["speed"]) / LOW_SPEED_THRESHOLD).clip(lower=0.0)
    is_transition = (df["prev_throttle"] < -0.1) & (df["throttle"] > -0.05)
    steer_w = df["steer"].abs() * df["steer_sup"]
    w = (
        1.0
        + OVERSAMPLE_STEER_COEF * steer_w
        + OVERSAMPLE_BRAKE_COEF * df["brake"]
        + OVERSAMPLE_SPEED_COEF * low_speed_factor
        + OVERSAMPLE_TRANSITION_WEIGHT * is_transition.astype(float)
    )
    curv = df[["wp3_lat", "wp4_lat", "wp5_lat"]].abs().max(axis=1).clip(upper=0.6) * df["wp_valid"]
    w = w + OVERSAMPLE_CURV_COEF * curv
    if OVERSAMPLE_LINE_COEF > 0:
        line_off = df["norm_line"].abs().clip(upper=1.0) * df["session_clean"]
        w = w + OVERSAMPLE_LINE_COEF * line_off
    is_slipping = df[["slip_front", "slip_rear"]].max(axis=1) * SLIP_NORM_DIVISOR >= SLIPPING_SLIP_THRESH
    w = w * np.where(is_slipping, SLIPPING_FRAME_WEIGHT, 1.0)
    return w.clip(upper=OVERSAMPLE_MAX_WEIGHT).to_numpy()


def _mono_regularizer(model, device, n_pairs=256, margin=0.02):
    arc = torch.tensor(WAYPOINT_ARC_DISTS_M, device=device)
    r_s = torch.exp(torch.empty(n_pairs, device=device).uniform_(
        float(np.log(12.0)), float(np.log(150.0))))
    r_g = r_s * torch.empty(n_pairs, device=device).uniform_(1.4, 4.0)
    v = torch.empty(n_pairs, 1, device=device).uniform_(
        5.0 / SPEED_NORM_DIVISOR, 65.0 / SPEED_NORM_DIVISOR)
    slip = torch.empty(n_pairs, 1, device=device).uniform_(
        0.1 / SLIP_NORM_DIVISOR, 0.8 / SLIP_NORM_DIVISOR)
    sign = torch.where(torch.rand(n_pairs, 1, device=device) < 0.5, 1.0, -1.0)
    line0 = torch.zeros(n_pairs, N_LINE_OUTPUTS, device=device)
    scale = float(getattr(model, "ctrl_line_scale", CTRL_LINE_SCALE))

    def geom(r):
        a = arc.unsqueeze(0) / r.unsqueeze(1)
        lat = r.unsqueeze(1) * (1 - torch.cos(a)) * sign / WAYPOINT_NORM_DIVISOR
        fwd = r.unsqueeze(1) * torch.sin(a) / WAYPOINT_NORM_DIVISOR
        wp = torch.stack([lat, fwd], dim=2).reshape(n_pairs, -1)
        return torch.cat([line0 * scale, wp, v.expand(-1, N_WAYPOINTS),
                          slip.expand(-1, N_SLIP_OUTPUTS), v], dim=1)

    g = torch.cat([geom(r_s), geom(r_g)])
    line0_2 = torch.zeros(g.shape[0], N_LINE_OUTPUTS, device=device)
    line_bias = model.line_to_steer(line0_2)
    steer = torch.tanh(model.ctrl_steer_mlp(g) + line_bias)
    thr = torch.tanh(model.ctrl_throttle_mlp(g))
    s_s, s_g = steer[:n_pairs] * sign, steer[n_pairs:] * sign
    t_s, t_g = thr[:n_pairs], thr[n_pairs:]
    return (torch.relu(s_g - s_s + margin).mean()
            + torch.relu(t_s - t_g + margin).mean())


def run_epoch(model, loader, device, criterion, optimizer=None,
              step_logger=None, epoch=None, global_step=0,
              tf_prob=CTRL_TEACHER_FORCING, mono_weight=MONO_WEIGHT,
              use_commands=True, use_amp=False, scaler=None,
              v4_traj_weight=V4_TRAJ_LOSS_WEIGHT,
              v4_wm_weight=V4_WM_LOSS_WEIGHT):
    is_train = optimizer is not None
    model.train(is_train)

    n_outputs = (2 + N_LINE_OUTPUTS + N_WP_DIMS * N_WAYPOINTS + N_WAYPOINTS
                 + N_SLIP_OUTPUTS + N_CTRL_OUTPUTS)
    total_loss = 0.0
    total_mae = torch.zeros(n_outputs)
    hard_mae = torch.zeros(n_outputs)
    n = hard_n = 0
    weights = loss_weight_vector(device)
    line_lo, line_hi = 2, 2 + N_LINE_OUTPUTS
    wp_hi = line_hi + N_WP_DIMS * N_WAYPOINTS
    wpspd_hi = wp_hi + N_WAYPOINTS
    slip_lo, slip_hi = wpspd_hi, wpspd_hi + N_SLIP_OUTPUTS

    heads = head_slices()
    head_loss_sum = torch.zeros(len(heads), device=device)
    sharp_ctrl_sum = 0.0
    sharp_ctrl_n = 0
    mono_sum = sign_sum = 0.0
    v4_traj_sum = v4_wm_sum = 0.0
    sign_acc_hit = sign_acc_n = 0.0

    torch.set_grad_enabled(is_train)
    for batch in loader:
        has_next = len(batch) >= 9
        has_future = len(batch) >= 11
        image, state, target, line_mask, wp_mask, slip_mask, steer_mask, command_idx = batch[:8]
        next_image = batch[8] if has_next else None
        future_actions = batch[9] if has_future else None
        future_image = batch[10] if has_future else None
        image, state, target = image.to(device), state.to(device), target.to(device)
        line_mask, wp_mask = line_mask.to(device), wp_mask.to(device)
        slip_mask, steer_mask = slip_mask.to(device), steer_mask.to(device)
        if has_next and next_image is not None:
            next_image = next_image.to(device)
        if has_future and future_actions is not None:
            future_actions = future_actions.to(device)
        if has_future and future_image is not None:
            future_image = future_image.to(device)
        if use_commands:
            command_idx = command_idx.to(device)

        ctrl_gt = ctrl_gt_mask = ctrl_line_mask = None
        line_now = target[:, line_lo]
        if is_train and (tf_prob > 0 or LINE_CTRL_FORCE_TF):
            ctrl_gt = target[:, line_lo:slip_hi]
            if tf_prob > 0:
                ctrl_gt_mask = (
                    (torch.rand(target.shape[0], 1, device=device) < tf_prob).float()
                    * line_mask.unsqueeze(1) * wp_mask.unsqueeze(1) * slip_mask.unsqueeze(1)
                )
            if LINE_CTRL_FORCE_TF:
                ctrl_line_mask = (
                    (line_now.abs() > LINE_OFF_DEADBAND).float() * line_mask
                ).unsqueeze(1)
        cmd_kwargs = {}
        if use_commands:
            cmd_kwargs["command_idx"] = command_idx.to(device)
        with torch.autocast(device_type="cuda" if torch.cuda.is_available() else "cpu",
                            enabled=use_amp and torch.cuda.is_available()):
            pred, aux = model(image, state, action=target[:, :2],
                              ctrl_gt=ctrl_gt, ctrl_gt_mask=ctrl_gt_mask,
                              ctrl_line_mask=ctrl_line_mask,
                              return_aux=True, **cmd_kwargs)

            traj_loss = torch.tensor(0.0, device=device)
            if v4_traj_weight > 0:
                wp_gt = target[:, line_hi:wp_hi].view(
                    -1, N_WAYPOINTS, N_WP_DIMS)
                traj_loss, _ = trajectory_matching_loss(
                    aux["traj"], wp_gt, wp_mask.unsqueeze(1), aux["conf"],
                    safety_weight=V4_TRAJ_SAFETY_WEIGHT,
                    safety_lat_limit=V4_TRAJ_SAFETY_LAT_LIMIT)
                v4_traj_sum += traj_loss.item() * image.size(0)

            wm_loss = torch.tensor(0.0, device=device)
            if is_train and v4_wm_weight > 0 and has_next and next_image is not None:
                # 复用主前向已算出的 fc1 特征，省掉一整个骨干前向（约 30% 提速）
                z_t = aux["fc1"]
                z_next, _, _ = model.forward_features(
                    next_image, command_idx=command_idx if use_commands else None)
                wm_loss = model.world_loss(z_t, target[:, :2], z_next)
                # 多步 rollout loss：自回归 N 步（喂预测 z，对齐推理 rollout_risk 分布），
                # 对比第 N 步真实特征（stop-grad）。
                if has_future and future_image is not None and future_actions is not None:
                    z_far, _, _ = model.forward_features(
                        future_image, command_idx=command_idx if use_commands else None)
                    acts = future_actions.transpose(0, 1)  # (n_future, B, 2)
                    z_preds, _ = model.world_model.rollout(z_t, acts)
                    wm_loss = wm_loss + rollout_feature_loss(
                        z_preds[-1:], z_far.unsqueeze(0))
                v4_wm_sum += wm_loss.item() * image.size(0)

            loss_mat = criterion(pred, target)
            mask = torch.ones_like(loss_mat)
            mask[:, 0] = steer_mask
            mask[:, line_lo:line_hi] = line_mask.unsqueeze(1)
            mask[:, line_hi:wp_hi] = wp_mask.unsqueeze(1)
            mask[:, wp_hi:wpspd_hi] = wp_mask.unsqueeze(1)
            mask[:, slip_lo:slip_hi] = slip_mask.unsqueeze(1)
            mask[:, slip_hi] = steer_mask
            if CTRL_STEER_LINE_BOOST > 1.0:
                off = ((line_now.abs() > LINE_OFF_DEADBAND).float() * line_mask
                       * (steer_mask > 0).float())
                mask[:, slip_hi] = mask[:, slip_hi] * (
                    1.0 + (CTRL_STEER_LINE_BOOST - 1.0) * off)
            per_output_loss = (loss_mat * mask).sum(dim=0) / mask.sum(dim=0).clamp(min=1.0)
            loss = (per_output_loss * weights).sum()

            line_pred = pred[:, line_lo:line_hi]
            line_tgt = target[:, line_lo:line_hi]
            sign_active = (line_tgt.abs() > LINE_SIGN_DEADBAND).float() * line_mask.unsqueeze(1)
            sign_loss = None
            if LINE_SIGN_WEIGHT > 0:
                hinge = torch.relu(LINE_SIGN_MARGIN - line_pred * torch.sign(line_tgt + 1e-12))
                sign_loss = (hinge * sign_active).sum() / sign_active.sum().clamp(min=1.0)
                sign_sum += sign_loss.item() * image.size(0)
            act0 = (line_tgt[:, 0].abs() > LINE_SIGN_DEADBAND) & (line_mask > 0)
            if act0.any():
                sign_acc_hit += ((line_pred[:, 0] * line_tgt[:, 0] > 0) & act0).sum().item()
                sign_acc_n += act0.sum().item()

            mono = None
            if is_train and mono_weight > 0:
                mono = _mono_regularizer(model, device)
                mono_sum += mono.item() * image.size(0)

        if is_train:
            optimizer.zero_grad()
            reg = loss
            if sign_loss is not None:
                reg = reg + LINE_SIGN_WEIGHT * sign_loss
            if mono is not None:
                reg = reg + mono_weight * mono
            if v4_traj_weight > 0:
                reg = reg + v4_traj_weight * traj_loss
            if is_train and v4_wm_weight > 0 and wm_loss > 0:
                reg = reg + v4_wm_weight * wm_loss
            if scaler is not None:
                scaler.scale(reg).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                reg.backward()
                optimizer.step()
            global_step += 1

        batch_n = image.size(0)
        total_loss += loss.item() * batch_n
        abs_err = (pred.detach().cpu() - target.detach().cpu()).abs()
        total_mae += abs_err.mean(dim=0) * batch_n
        pol = per_output_loss.detach()
        batch_head_vec = torch.stack(
            [(pol[lo:hi] * weights[lo:hi]).sum() for _, lo, hi in heads])
        head_loss_sum += batch_head_vec * batch_n

        if is_train and step_logger is not None:
            row = {"step": global_step, "epoch": epoch, "loss": round(loss.item(), 6)}
            row.update({name: round(v, 6) for (name, _, _), v in
                        zip(heads, batch_head_vec.tolist())})
            step_logger.log(row)

        target_cpu = target.detach().cpu()
        steer_ok_cpu = steer_mask.detach().cpu() > 0
        hard = ((target_cpu[:, 0].abs() > 0.1) & steer_ok_cpu) | (target_cpu[:, 1] < -0.1)
        if hard.any():
            hard_mae += abs_err[hard].sum(dim=0)
            hard_n += hard.sum().item()
        sharp = (target_cpu[:, 0].abs() > 0.4) & steer_ok_cpu
        if sharp.any():
            sharp_ctrl_sum += abs_err[sharp, slip_hi].sum().item()
            sharp_ctrl_n += sharp.sum().item()
        n += batch_n

    torch.set_grad_enabled(True)
    hard_mae_list = (hard_mae / hard_n).tolist() if hard_n > 0 else [float("nan")] * n_outputs
    head_loss_epoch = dict(zip([name for name, _, _ in heads], (head_loss_sum / n).tolist()))
    if mono_weight > 0 and is_train:
        head_loss_epoch["mono_reg"] = mono_sum / n
    if LINE_SIGN_WEIGHT > 0 and is_train:
        head_loss_epoch["line_sign"] = sign_sum / n
    if v4_traj_weight > 0:
        head_loss_epoch["v4_traj"] = v4_traj_sum / n
    if v4_wm_weight > 0 and is_train:
        head_loss_epoch["v4_wm"] = v4_wm_sum / n
    head_loss_epoch["line_sign_acc"] = (
        sign_acc_hit / sign_acc_n if sign_acc_n > 0 else float("nan"))
    sharp_ctrl_mae = sharp_ctrl_sum / sharp_ctrl_n if sharp_ctrl_n > 0 else float("nan")
    return (total_loss / n, (total_mae / n).tolist(), hard_mae_list, hard_n,
            head_loss_epoch, sharp_ctrl_mae, sharp_ctrl_n, global_step)


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    log_f = open(os.path.join(args.out_dir, "train.log"), "a", encoding="utf-8")
    sys.stdout = _Tee(sys.__stdout__, log_f)
    sys.stderr = _Tee(sys.__stderr__, log_f)
    run_started = datetime.datetime.now()
    print(f"\n训练开始: {run_started.isoformat(timespec='seconds')}")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    index_path = os.path.join(args.dataset_dir, "index.csv")
    images_dir = os.path.join(args.dataset_dir, "images")
    steer_map = load_steer_map(args.steer_map)
    df = add_derived_columns(pd.read_csv(index_path), steer_map=steer_map)
    if df["image_path"].isna().any():
        n0 = len(df)
        df = df[df["image_path"].notna()].reset_index(drop=True)
        print(f"[V3] 剔除无 image_path 行: {n0} -> {len(df)}")
    if DROP_DIRTY_SESSIONS:
        dirty = sorted(s for s in df["session"].unique() if not _wp_ok(s))
        if dirty:
            n0 = len(df)
            df = df[~df["session"].isin(dirty)].reset_index(drop=True)
            print(f"丢弃 dirty session {len(dirty)} 个: {n0} -> {len(df)} 帧")
    print(f"数据集 {len(df)} 条, {df['session'].nunique()} 段")

    train_idx, val_idx = make_split(df, args.val_frac, args.gap_frac)
    train_df, val_df = df.loc[train_idx], df.loc[val_idx]
    print(f"训练 {len(train_df)} / 验证 {len(val_df)}")
    if args.limit_frames > 0:
        train_df = train_df.head(args.limit_frames)
        val_df = val_df.head(max(1, args.limit_frames // 4))
        print(f"[V3] 冒烟模式: 训练 {len(train_df)} / 验证 {len(val_df)} 帧")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"设备: {device}")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        print("[V4] 训练加速: cudnn.benchmark + TF32")

    path_cols = ["image_path"] + [f"stack_path_{j}" for j in range(1, FRAME_STACK)]
    all_paths = pd.concat([d[c] for d in (train_df, val_df) for c in path_cols])
    jpg_cache = os.path.join(args.dataset_dir, f"images_cache_{IMG_WIDTH}x{IMG_HEIGHT}")
    store_prefix = os.path.join(args.dataset_dir, f"images_packed_{IMG_WIDTH}x{IMG_HEIGHT}")
    packed_store = PackedJpegStore(
        images_dir, all_paths,
        jpg_cache if os.path.isdir(jpg_cache) else None, store_prefix)

    train_ds = DrivingDataset(
        train_df, augment=True, packed_store=packed_store,
        prev_throttle_augment_prob=PREV_THROTTLE_AUGMENT_PROB,
        command_training=not args.no_commands, return_next=True,
        n_future=V4_WM_ROLLOUT_STEPS)
    val_ds = DrivingDataset(val_df, augment=False, packed_store=packed_store,
                            command_training=False, return_next=True)

    sample_weights = np.array(compute_sample_weights(train_df), copy=True)
    sampler = torch.utils.data.WeightedRandomSampler(
        sample_weights, num_samples=len(train_df), replacement=True)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, sampler=sampler,
        num_workers=args.num_workers, pin_memory=not args.no_pin_memory,
        persistent_workers=args.num_workers > 0 and not args.no_pin_memory,
        prefetch_factor=args.prefetch_factor)
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=not args.no_pin_memory,
        persistent_workers=args.num_workers > 0 and not args.no_pin_memory,
        prefetch_factor=args.prefetch_factor)

    model = DrivingNetV4(
        n_line_outputs=N_LINE_OUTPUTS, frame_stack=FRAME_STACK,
        n_waypoints=N_WAYPOINTS, n_slip_outputs=N_SLIP_OUTPUTS,
        n_candidates=V4_N_CANDIDATES,
        v4_world_hidden=V4_WORLD_HIDDEN).to(device)
    if args.resume and os.path.isfile(args.resume):
        sd = torch.load(args.resume, map_location=device, weights_only=True)
        # P1 结构迁移：candidate_head.net[0] 因新增 lang_proj 输入维度从 259 -> 387。
        # 旧权重复制前 in_old 列，语言部分保持零初始化（语言调制从恒等开始），
        # 并从 sd 中移除该键，避免 load_state_dict 的 shape mismatch 崩溃。
        key = "candidate_head.net.0.weight"
        new_w = model.candidate_head.net[0].weight
        if key in sd and sd[key].shape != new_w.shape:
            old_w = sd[key]
            in_old = old_w.shape[1]
            new_w.data[:, :in_old] = old_w.to(device, new_w.dtype)
            del sd[key]
            print(f"[V4] 迁移 candidate_head.net.0: {list(old_w.shape)} -> "
                  f"{list(new_w.shape)}（语言部分零初始化）")
        miss, unexp = model.load_state_dict(sd, strict=False)
        print(f"[V4] 断点续训: {args.resume} "
              f"(missing {len(miss)} / unexpected {len(unexp)})")
    elif args.resume:
        print(f"[V4] 警告: 找不到续训检查点 {args.resume}，从初始权重开始")
        if args.legacy_weights and os.path.isfile(args.legacy_weights):
            model.load_original_weights(args.legacy_weights, device=device)
    elif args.legacy_weights and os.path.isfile(args.legacy_weights):
        model.load_original_weights(args.legacy_weights, device=device)
    elif args.legacy_weights:
        print(f"[V3] 警告: 找不到原版权重 {args.legacy_weights}，从头初始化")
    else:
        print("[V3] 未指定 --legacy-weights，CBAM/VLA 与骨干全部随机初始化")

    base_params, new_params = [], []
    for name, param in model.named_parameters():
        if param.requires_grad and name.startswith(
                ("cbam.", "vla.", "vla_attn.", "candidate_head.",
                 "world_model.", "token_proj.")):
            new_params.append(param)
        elif param.requires_grad:
            base_params.append(param)
    print(f"[V3] 参数分组: backbone {len(base_params)} 组, "
          f"CBAM+VLA {len(new_params)} 组 (lr {args.lr:.0e}/{args.lr_new:.0e})")
    optimizer = torch.optim.Adam([
        {"params": base_params, "lr": args.lr},
        {"params": new_params, "lr": args.lr_new},
    ])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3)
    criterion = nn.SmoothL1Loss(reduction="none")
    scaler = torch.amp.GradScaler(
        "cuda" if torch.cuda.is_available() else "cpu",
        enabled=args.amp and torch.cuda.is_available())
    if args.amp:
        if torch.cuda.is_available():
            print("[V3] AMP 混合精度训练已启用")
        else:
            print("[V3] 警告: --amp 需要 CUDA，当前为 CPU，AMP 未生效")

    map_path = os.path.abspath(args.steer_map) if steer_map is not None else None
    with open(os.path.join(args.out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(build_meta(steer_map_path=map_path), f, ensure_ascii=False, indent=2)

    step_logger = _CsvLogger(os.path.join(args.out_dir, "steps.csv"))
    metrics_csv_path = os.path.join(args.out_dir, "metrics.csv")
    head_names = [name for name, _, _ in head_slices()]
    if not os.path.exists(metrics_csv_path):
        with open(metrics_csv_path, "w", encoding="utf-8") as f:
            f.write(
                "epoch,time_s,lr,train_loss,val_loss,val_steer_mae,val_throttle_mae,"
                "val_line_now_mae,val_line_sign_acc,wp_lat_mae_m,wp_fwd_mae_m,"
                "wp_spd_mae_mps,slip_mae,hard_steer_mae,hard_throttle_mae,hard_n,"
                "sharp_ctrl_steer_mae,sharp_n,"
                "train_v4_traj_loss,train_v4_wm_loss,val_v4_traj_loss,"
                + ",".join(f"val_{h}_loss" for h in head_names) + "\n")

    best_val_loss, best_epoch = float("inf"), 0
    global_step = 0
    for epoch in range(args.start_epoch, args.epochs + 1):
        epoch_start = time.perf_counter()
        train_loss, _, _, _, train_head_loss, _, _, global_step = run_epoch(
            model, train_loader, device, criterion, optimizer,
            step_logger=step_logger, epoch=epoch, global_step=global_step,
            use_commands=not args.no_commands, use_amp=args.amp, scaler=scaler)
        val_loss, val_mae, val_hard_mae, hard_n, val_head_loss, sharp_ctrl_mae, sharp_n, _ = run_epoch(
            model, val_loader, device, criterion, optimizer=None,
            tf_prob=0.0, mono_weight=0.0, use_commands=not args.no_commands,
            use_amp=args.amp)
        epoch_time = time.perf_counter() - epoch_start
        scheduler.step(val_loss)
        if val_loss < best_val_loss:
            best_val_loss, best_epoch = val_loss, epoch

        wp_base = 2 + N_LINE_OUTPUTS
        wp_lat_mae = (sum(val_mae[wp_base:wp_base + N_WP_DIMS * N_WAYPOINTS:N_WP_DIMS])
                      / N_WAYPOINTS * WAYPOINT_NORM_DIVISOR)
        wp_fwd_mae = (sum(val_mae[wp_base + 1:wp_base + N_WP_DIMS * N_WAYPOINTS:N_WP_DIMS])
                      / N_WAYPOINTS * WAYPOINT_NORM_DIVISOR)
        spd_base = wp_base + N_WP_DIMS * N_WAYPOINTS
        wpspd_mae = sum(val_mae[spd_base:spd_base + N_WAYPOINTS]) / N_WAYPOINTS * SPEED_NORM_DIVISOR
        slip_base = spd_base + N_WAYPOINTS
        slip_mae = sum(val_mae[slip_base:slip_base + N_SLIP_OUTPUTS]) / N_SLIP_OUTPUTS * SLIP_NORM_DIVISOR
        ctrl_base = slip_base + N_SLIP_OUTPUTS
        lr_now = optimizer.param_groups[0]["lr"]
        line_sign_acc = val_head_loss.get("line_sign_acc", float("nan"))
        v4_traj_t = train_head_loss.get("v4_traj", float("nan"))
        v4_wm_t = train_head_loss.get("v4_wm", float("nan"))
        v4_traj_v = val_head_loss.get("v4_traj", float("nan"))
        print(
            f"[epoch {epoch}/{args.epochs}] train={train_loss:.4f} val={val_loss:.4f} "
            f"steer/thr={val_mae[0]:.4f}/{val_mae[1]:.4f} "
            f"ctrl={val_mae[ctrl_base]:.4f}/{val_mae[ctrl_base + 1]:.4f} "
            f"wp_lat={wp_lat_mae:.2f}m wp_spd={wpspd_mae:.1f} "
            f"v4traj={v4_traj_t:.4f}/{v4_traj_v:.4f} v4wm={v4_wm_t:.4f} "
            f"lr={lr_now:.2e}")

        with open(metrics_csv_path, "a", encoding="utf-8") as f:
            f.write(
                f"{epoch},{epoch_time:.1f},{lr_now:.3e},{train_loss:.6f},{val_loss:.6f},"
                f"{val_mae[0]:.6f},{val_mae[1]:.6f},{val_mae[2]:.6f},{line_sign_acc:.4f},"
                f"{wp_lat_mae:.4f},{wp_fwd_mae:.4f},{wpspd_mae:.4f},{slip_mae:.6f},"
                f"{val_hard_mae[0]:.6f},{val_hard_mae[1]:.6f},{hard_n},"
                f"{sharp_ctrl_mae:.6f},{sharp_n},"
                f"{v4_traj_t:.6f},{v4_wm_t:.6f},{v4_traj_v:.6f},"
                + ",".join(f"{val_head_loss[h]:.6f}" for h in head_names) + "\n")

        ckpt_path = os.path.join(args.out_dir, f"model_v4_{epoch}.pt")
        torch.save(model.state_dict(), ckpt_path)
        print(f"  保存 {ckpt_path}")

    print(f"训练结束, best val_loss={best_val_loss:.4f} (epoch {best_epoch})")
    step_logger.close()


if __name__ == "__main__":
    main()
