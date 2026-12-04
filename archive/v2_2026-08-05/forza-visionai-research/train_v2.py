# -*- coding: utf-8 -*-
"""预训练 V2: CBAM 注意力 + VLA 语言条件控制。

在原 train.py 基础上:
  1. 模型替换为 DrivingNetV2 (ResNet-18 + CBAM ×4 + FiLM 调制)
  2. 数据集增加语言指令字段 (默认 "follow the racing line")
  3. 优化器使用差异化学习率 (骨干网络低, 新增模块高)
  4. 支持 legacy 权重热启动 (--legacy-weights)
  5. CLIP 文本编码器可选冻结 (--freeze-clip)
  6. 推理时语言嵌入预计算, 训练时批量缓存

用法:
  # 从零训练
  python train_v2.py --epochs 30 --batch-size 32 --out-dir ../data/models/run_v2

  # 从原版权重热启动
  python train_v2.py --epochs 15 --legacy-weights ../data/models/run/model_30.pt \
      --out-dir ../data/models/run_v2

  # 无 CLIP (纯 learnable embedding)
  python train_v2.py --no-clip --out-dir ../data/models/run_v2
"""

import argparse
import csv
import datetime
import json
import os
import random
import sys
import time

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from model_v2 import DrivingNetV2, FC1_DIM, N_WP_DIMS, CTRL_LINE_SCALE, DEFAULT_COMMAND
from vla import DRIVING_COMMANDS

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
    "manual_lap_01": (USER, False),
    "manual_lap_02": (USER, False),
    "manual_lap_03": (USER, False),
    "manual_lap_04": (USER, False),
    "manual_lap_05": (USER, False),
    "manual_lap_06": (USER, False),
    "manual_lap_07": (USER, False),
    "manual_lap_08": (USER, False),
    "manual_lap_09": (USER, False),
    "manual_lap_10": (USER, False),
    # 11~15: 采集修复前的低帧率(卡顿)数据, 航点/未来线标签不可信 (wp_valid=0), 训练时排除
    "manual_lap_11": (USER, True),
    "manual_lap_12": (USER, True),
    "manual_lap_13": (USER, True),
    "manual_lap_14": (USER, True),
    "manual_lap_15": (USER, True),
    "manual_lap_16": (USER, False),
    "manual_lap_17": (USER, False),
}


def _check_sessions(sessions):
    unknown = sorted(set(sessions) - set(SESSIONS))
    if unknown:
        raise SystemExit(f"未登记 session: {unknown}，请在 SESSIONS 中标注后重试")


def _is_user(s):
    return SESSIONS[s][0] == USER


def _wp_ok(s):
    return not SESSIONS[s][1]


# ---- 超参数 (与原版一致) ----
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

# ---- V2 新增超参数 ----
# 按 driver 类型分配默认语言指令 (可在 --command-map 中覆盖)
DEFAULT_COMMAND_MAP = {
    USER: "follow the racing line",
    ANNA: "follow the racing line",  # Anna 默认同指令, 保持与原训练一致
}
# CLIP 冻结时仅训练 FiLM MLP, 解冻时 CLIP 也参与但用极低学习率
CLIP_FREEZE_LR = 0.0


def parse_args():
    p = argparse.ArgumentParser(description="预训练驾驶模型 V2 (CBAM + VLA)")
    p.add_argument("--dataset-dir", default="../data/dataset")
    p.add_argument("--out-dir", default="../data/models/run_v2")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--gap-frac", type=float, default=0.02)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--steer-map", default=STEER_MAP_PATH)
    # V2 新增参数
    p.add_argument("--legacy-weights", default=None,
                   help="原版 DrivingNet 权重路径, 用于热启动")
    p.add_argument("--lr-backbone", type=float, default=1e-4,
                   help="骨干网络 (含 CBAM) 学习率")
    p.add_argument("--lr-new", type=float, default=1e-3,
                   help="VLA FiLM + 输出头学习率")
    p.add_argument("--lr-clip", type=float, default=CLIP_FREEZE_LR,
                   help="CLIP 文本编码器学习率 (0=冻结)")
    p.add_argument("--no-clip", action="store_true",
                   help="禁用 CLIP, 使用 learnable embedding")
    p.add_argument("--lang-dim", type=int, default=512,
                   help="语言嵌入维度")
    p.add_argument("--command-map", default=None,
                   help="JSON 文件: {session_type: command}, 覆盖默认指令分配")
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


def build_meta_v2(steer_map_path=None, use_clip=True, lang_dim=512,
                  command_map=None, legacy_weights=None):
    meta = {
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
        "backbone": "resnet18_cbam",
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
        # ---- V2 新增字段 ----
        "version": "v2.0",
        "architecture": "DrivingNetV2",
        "attention": {
            "type": "CBAM",
            "position": "after_each_resnet_layer",
            "channels": [64, 128, 256, 512],
            "reduction": 16,
            "spatial_kernel": 7,
        },
        "vla": {
            "enabled": True,
            "clip_encoder": use_clip,
            "lang_dim": lang_dim,
            "modulation": "FiLM",
            "default_command": DEFAULT_COMMAND,
            "command_map": command_map or DEFAULT_COMMAND_MAP,
            "film_zero_init": True,
        },
        "legacy_weights": legacy_weights,
    }
    return meta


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
    """计算派生列: 航点、滑移、目标速度、语言指令等。

    这是数据处理的核心函数，负责从原始遥测数据中计算出训练所需的标签:
    1. 安娜(Anna)AI 的转向角映射 (通过 steer_map)
    2. 油门 = 加速 - 刹车
    3. 未来帧的赛车线偏移 (用于多步预测)
    4. 多帧堆叠的图像路径 (用于时序输入)
    5. 航点 (waypoint) 计算: 沿弧长查找前方位置，转换到车辆坐标系
    6. 目标速度 (v_target): 基于航点限速和减速度反向递推
    7. 滑移率 (slip) 的未来帧偏移
    8. 按 driver 类型分配语言指令
    """
    # 按 session 和帧索引排序，确保时间顺序正确
    df = df.sort_values(["session", "frame_index"]).reset_index(drop=True)
    sessions = df["session"].unique()
    _check_sessions(sessions)  # 检查所有 session 是否已在 SESSIONS 中注册

    # ---- 标记哪些 session 的转向角可信 ----
    # user session: 手柄输入，转向角可信 → steer_ok=1
    # anna session: AI 驾驶，转向角需要映射后才可信 → steer_ok=0 (映射后设为缩放系数)
    df["steer_ok"] = df["session"].map({s: float(_is_user(s)) for s in sessions})
    df["is_anna"] = df["session"].map({s: float(not _is_user(s)) for s in sessions})
    df["steer_raw"] = df["steer"].astype(float)  # 保存原始转向角
    df["steer_sup"] = df["steer_ok"].astype(float)  # 转向监督权重

    # ---- 安娜 session 的转向角映射 ----
    # Anna AI 的转向输入与真实转向角之间有非线性关系
    # steer_map 提供了速度→比例因子的查找表
    anna_sessions = sorted(s for s in sessions if not _is_user(s))
    if anna_sessions:
        if steer_map is not None:
            anna_mask = df["is_anna"] > 0
            # 对安娜的转向角乘以速度相关的比例因子
            mapped, sat = apply_steer_map(
                df.loc[anna_mask, "steer_raw"].to_numpy(),
                df.loc[anna_mask, "speed"].to_numpy(),
                steer_map,
            )
            df.loc[anna_mask, "steer"] = mapped
            # 安娜数据的监督权重较低 (0.4)，饱和时更低 (×0.5)
            scales = np.full(anna_mask.sum(), ANNA_STEER_LOSS_SCALE, dtype=np.float64)
            scales[sat] *= ANNA_STEER_SAT_SCALE
            df.loc[anna_mask, "steer_sup"] = scales
            print(f"安娜 {len(anna_sessions)} 段 steer 已映射可监督")
        else:
            print(f"安娜 {len(anna_sessions)} 段无 steer_map，steer/slip 屏蔽")

    # ---- 油门 = 加速 - 刹车 ----
    # accel 和 brake 都是 [0,1] 范围，差值给出净油门 [-1,1]
    df["throttle"] = df["accel"] - df["brake"]
    # 上一帧的油门 (用于模型输入 state 中的 prev_throttle)
    df["prev_throttle"] = df.groupby("session")["throttle"].shift(1).fillna(0.0)

    # ---- 未来赛车线偏移 ----
    # 用于多步预测: 预测 0.5s 和 1.0s 后的赛车线位置
    for i, sec in enumerate(LINE_FUTURE_OFFSETS_S):
        k = int(round(sec * VIDEO_FPS))  # 将秒转换为帧数
        df[f"norm_line_f{i}"] = df.groupby("session")["norm_line"].shift(-k)
        df[f"norm_line_f{i}"] = df[f"norm_line_f{i}"].fillna(df["norm_line"])
    stride_frames = max(1, int(round(FRAME_STRIDE_S * VIDEO_FPS)))
    # 多帧堆叠: 取过去 FRAME_STACK 帧的图像路径，用于时序输入
    # stride_frames=6 表示每 0.1s 取一帧 (60fps 下每隔 6 帧)
    for j in range(1, FRAME_STACK):
        df[f"stack_path_{j}"] = df.groupby("session")["image_path"].shift(j * stride_frames)
        df[f"stack_path_{j}"] = df[f"stack_path_{j}"].fillna(df["image_path"])

    # ---- 检查 session 是否有有效的赛车线数据 ----
    # 如果整个 session 的 norm_line 标准差太小，说明没有有效赛车线
    session_std = df.groupby("session")["norm_line"].std().fillna(0.0)
    has_route = session_std >= SESSION_LINE_MIN_STD
    df["session_clean"] = df["session"].map(has_route).astype(float)

    # ============================================================
    # 航点 (Waypoint) 计算: 核心几何推理
    # ============================================================
    # 对每个 session，沿车辆行驶轨迹构建弧长参数化路径，
    # 然后在指定弧长距离处查找前方位置，转换到车辆坐标系。
    # 
    # 车辆坐标系: x=右, y=上, z=前
    # 航点输出: wp_lat (横向偏移), wp_fwd (前方距离), wp_spd (该处速度)
    # ============================================================
    if "pos_x" not in df.columns:
        raise SystemExit("index.csv 缺少 pos_x/pos_z/yaw")
    # 初始化航点列
    for i in range(N_WAYPOINTS):
        df[f"wp{i}_lat"] = 0.0
        df[f"wp{i}_fwd"] = 0.0
        df[f"wp{i}_spd"] = 0.0
    df["wp_valid"] = 0.0

    # 逐 session 计算航点
    for _session, g in df.groupby("session"):
        gi = g.index.to_numpy()
        x, z, yaw = g["pos_x"].to_numpy(), g["pos_z"].to_numpy(), g["yaw"].to_numpy()
        spd = g["speed"].to_numpy()
        
        # ---- 计算帧间位移和弧长 ----
        ddx, ddz = np.diff(x), np.diff(z)  # 帧间位置差
        disp = np.hypot(ddx, ddz)  # 帧间位移大小
        expect = spd[:-1] / VIDEO_FPS  # 期望位移 = 速度 / 帧率
        
        # 检测位置跳跃 (传送、重置等异常)
        # 如果实际位移远大于期望位移，说明位置发生了跳跃
        is_jump = disp > np.maximum(POS_JUMP_FACTOR * expect, POS_JUMP_MIN_M)
        # 检测前进方向反转 (倒车或数据异常)
        fwd_step = ddz * np.cos(yaw[:-1]) + ddx * np.sin(yaw[:-1])
        is_break = is_jump | (fwd_step < -0.05)
        
        # 用期望位移替代异常帧的位移，保持弧长连续性
        step = np.where(is_break, expect, disp)
        arc = np.concatenate([[0.0], np.cumsum(step)])  # 累积弧长
        seg = np.concatenate([[0], np.cumsum(is_break)])  # 分段标记 (跳跃处分割)
        
        # 车辆坐标系的旋转矩阵分量
        cos_y, sin_y = np.cos(yaw), np.sin(yaw)
        valid = np.ones(len(g), dtype=bool)
        
        # 对每个航点距离 (8m, 12m, 17m, 23m, 30m, 40m, 52m, 66m, 85m)
        for i, dist in enumerate(WAYPOINT_ARC_DISTS_M):
            # 在弧长数组中查找 arc + dist 对应的帧索引
            j = np.searchsorted(arc, arc + dist)
            ok = j < len(g)  # 不能超出数据范围
            jj = np.clip(j, 0, len(g) - 1)
            ok &= seg[jj] == seg  # 必须在同一段内 (没有跳跃)
            
            # 世界坐标系 → 车辆坐标系变换
            dx, dz = x[jj] - x, z[jj] - z
            # 横向偏移: 右为正
            df.loc[gi, f"wp{i}_lat"] = np.where(ok, dx * cos_y - dz * sin_y, 0.0) / WAYPOINT_NORM_DIVISOR
            # 前方距离: 前为正
            df.loc[gi, f"wp{i}_fwd"] = np.where(ok, dz * cos_y + dx * sin_y, 0.0) / WAYPOINT_NORM_DIVISOR
            # 该航点处的速度
            df.loc[gi, f"wp{i}_spd"] = np.where(ok, spd[jj], 0.0) / SPEED_NORM_DIVISOR
            valid &= ok
        df.loc[gi, "wp_valid"] = valid.astype(float)

    # ---- 屏蔽 dirty session 的航点 ----
    # wp_dirty=True 的 session 路径不可信 (如倒车、抄近路等)，屏蔽其航点
    wp_dirty = sorted(s for s in sessions if not _wp_ok(s))
    if wp_dirty:
        hit = df["session"].isin(wp_dirty)
        df.loc[hit, "wp_valid"] = 0.0

    # ============================================================
    # 目标速度 (v_target) 计算: 基于航点限速反向递推
    # ============================================================
    # 从最远航点开始，考虑最大减速度，反向递推每个位置的安全速度:
    #   v_allow[i] = min(spd[i], sqrt(v_allow[i+1]^2 + 2*decel*ds))
    # 这保证了即使前方有限速，当前速度也不会导致来不及减速
    # ============================================================
    spd_mat = df[[f"wp{i}_spd" for i in range(N_WAYPOINTS)]].to_numpy() * SPEED_NORM_DIVISOR
    v_allow = spd_mat[:, -1].copy()  # 从最远航点开始
    for i in range(N_WAYPOINTS - 2, -1, -1):
        ds = WAYPOINT_ARC_DISTS_M[i + 1] - WAYPOINT_ARC_DISTS_M[i]  # 相邻航点间距
        # 物理约束: v^2 = v0^2 + 2*a*s → v = sqrt(v0^2 + 2*decel*ds)
        v_allow = np.minimum(spd_mat[:, i], np.sqrt(v_allow ** 2 + 2.0 * VTARGET_DECEL * ds))
    # 加上从当前位置到第一个航点的减速余量
    df["v_target"] = np.sqrt(v_allow ** 2 + 2.0 * VTARGET_DECEL * WAYPOINT_ARC_DISTS_M[0])

    # ============================================================
    # 滑移率 (Slip) 计算
    # ============================================================
    # 取前轴/后轴的最大滑移率，裁剪到 [0, SLIP_CLIP] 并归一化
    # 然后计算未来 0s, 0.25s, 0.5s 的滑移率 (用于多步预测)
    # ============================================================
    slip_cols = ["slip_fl", "slip_fr", "slip_rl", "slip_rr"]
    if not all(c in df.columns for c in slip_cols):
        raise SystemExit("index.csv 缺少 slip_fl/fr/rl/rr")
    # 前轴取左右轮最大值，后轴同理
    df["slip_front"] = df[["slip_fl", "slip_fr"]].max(axis=1).clip(0.0, SLIP_CLIP) / SLIP_NORM_DIVISOR
    df["slip_rear"] = df[["slip_rl", "slip_rr"]].max(axis=1).clip(0.0, SLIP_CLIP) / SLIP_NORM_DIVISOR
    # 未来帧滑移率偏移 (用于预测未来打滑)
    for i, sec in enumerate(SLIP_OFFSETS_S):
        k = int(round(sec * VIDEO_FPS))
        for axle in ("front", "rear"):
            col = f"slip_{axle}_f{i}"
            df[col] = df.groupby("session")[f"slip_{axle}"].shift(-k) if k > 0 else df[f"slip_{axle}"]
            df[col] = df[col].fillna(df[f"slip_{axle}"])
    df["slip_valid"] = 1.0

    # ---- V2 新增: 按 session 类型分配语言指令 ----
    df["driver_type"] = df["session"].map({s: USER if _is_user(s) else ANNA for s in sessions})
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


class PackedJpegStore:
    def __init__(self, images_dir, rel_paths, cache_dir, store_prefix):
        unique_paths = sorted(set(rel_paths))
        self.path_to_idx = {p: i for i, p in enumerate(unique_paths)}
        self.blob_path = f"{store_prefix}.bin"
        offsets_path = f"{store_prefix}.offsets.npy"
        paths_path = f"{store_prefix}.paths.json"
        reuse = False
        if os.path.exists(self.blob_path) and os.path.exists(offsets_path) and os.path.exists(paths_path):
            with open(paths_path, "r", encoding="utf-8") as f:
                reuse = json.load(f) == unique_paths
        if reuse:
            self.offsets = np.load(offsets_path)
            print(f"复用图像库: {self.blob_path}")
        else:
            self._build(images_dir, unique_paths, cache_dir, offsets_path, paths_path)
        self._blob = None

    def _build(self, images_dir, unique_paths, cache_dir, offsets_path, paths_path):
        from concurrent.futures import ThreadPoolExecutor
        n = len(unique_paths)
        print(f"打包图像库: {n} 张 -> {self.blob_path}")

        def encode(rel):
            if cache_dir:
                cache_file = os.path.join(cache_dir, rel)
                if os.path.exists(cache_file):
                    with open(cache_file, "rb") as f:
                        return f.read()
            # OpenCV 5.x 在 Windows 上 cv2.imread 不支持路径含中文等非 ASCII 字符,
            # 会返回 None。改用 Python open() 读取二进制 + cv2.imdecode 解码。
            full_path = os.path.join(images_dir, rel)
            with open(full_path, "rb") as f:
                raw = f.read()
            img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError(f"无法解码图片: {full_path}")
            img = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT), interpolation=cv2.INTER_AREA)
            _ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
            return buf.tobytes()

        offsets = np.zeros(n + 1, dtype=np.int64)
        with open(self.blob_path, "wb") as blob, ThreadPoolExecutor(max_workers=8) as ex:
            for i, data in enumerate(ex.map(encode, unique_paths)):
                blob.write(data)
                offsets[i + 1] = offsets[i] + len(data)
                if (i + 1) % 10000 == 0 or i + 1 == n:
                    print(f"  打包: {i + 1}/{n}")
        np.save(offsets_path, offsets)
        with open(paths_path, "w", encoding="utf-8") as f:
            json.dump(unique_paths, f)
        self.offsets = offsets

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


class DrivingDatasetV2(Dataset):
    """V2 数据集: 在原版基础上增加语言指令字段。

    语言指令来源 (优先级):
      1. command_map[session] (若提供)
      2. DEFAULT_COMMAND_MAP[driver_type]
      3. DEFAULT_COMMAND
    """

    def __init__(self, df, augment, packed_store, command_map=None,
                 prev_throttle_augment_prob=0.0):
        self.df = df.reset_index(drop=True)
        self.augment = augment
        self.packed_store = packed_store
        self.prev_throttle_augment_prob = prev_throttle_augment_prob
        self.command_map = command_map or DEFAULT_COMMAND_MAP

    def __len__(self):
        return len(self.df)

    def _get_command(self, session, driver_type):
        if session in self.command_map:
            return self.command_map[session]
        return self.command_map.get(driver_type, DEFAULT_COMMAND)

    def _load_stack(self, paths, do_flip):
        frames = [self.packed_store.get(p) for p in paths]
        img = frames[0] if len(frames) == 1 else np.concatenate(frames, axis=2)
        if do_flip:
            img = np.ascontiguousarray(img[:, ::-1, :])
        img = img.astype(np.float32) / 255.0
        return torch.from_numpy(np.transpose(img, (2, 0, 1)))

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

        # ---- V2 新增: 语言指令 ----
        command = self._get_command(row["session"], row["driver_type"])

        return (image_t, state_t, target_t,
                torch.tensor(line_mask), torch.tensor(wp_mask),
                torch.tensor(slip_mask), torch.tensor(steer_mask),
                command)


def compute_sample_weights(df):
    """计算每个样本的过采样权重 (用于 WeightedRandomSampler)。

    目的: 让模型更多关注"有价值"的样本:
    - 大转向角样本 (弯道驾驶)
    - 刹车样本 (减速场景)
    - 低速样本 (起步、发卡弯)
    - 油门过渡样本 (加速/减速切换)
    - 高曲率航点样本 (弯道)
    - 大赛车线偏移样本 (偏离赛车线)

    打滑样本反而降权 (因为打滑时的驾驶行为不可学习)
    """
    # 低速因子: 速度越低权重越高 (低速场景稀有)
    low_speed_factor = ((LOW_SPEED_THRESHOLD - df["speed"]) / LOW_SPEED_THRESHOLD).clip(lower=0.0)
    # 油门过渡: 上一帧刹车但当前帧不刹车 (刹车→加速的切换点)
    is_transition = (df["prev_throttle"] < -0.1) & (df["throttle"] > -0.05)
    # 转向权重: 只对可信转向 (user session) 加权
    steer_w = df["steer"].abs() * df["steer_sup"]
    w = (
        1.0  # 基础权重
        + OVERSAMPLE_STEER_COEF * steer_w          # 大转向过采样
        + OVERSAMPLE_BRAKE_COEF * df["brake"]       # 刹车过采样
        + OVERSAMPLE_SPEED_COEF * low_speed_factor  # 低速过采样
        + OVERSAMPLE_TRANSITION_WEIGHT * is_transition.astype(float)  # 过渡帧过采样
    )
    # 高曲率航点过采样 (弯道场景)
    curv = df[["wp3_lat", "wp4_lat", "wp5_lat"]].abs().max(axis=1).clip(upper=0.6) * df["wp_valid"]
    w = w + OVERSAMPLE_CURV_COEF * curv
    # 大赛车线偏移过采样 (偏离路线的场景)
    if OVERSAMPLE_LINE_COEF > 0:
        line_off = df["norm_line"].abs().clip(upper=1.0) * df["session_clean"]
        w = w + OVERSAMPLE_LINE_COEF * line_off
    # 打滑样本降权 (打滑时驾驶行为不可靠)
    is_slipping = df[["slip_front", "slip_rear"]].max(axis=1) * SLIP_NORM_DIVISOR >= SLIPPING_SLIP_THRESH
    w = w * np.where(is_slipping, SLIPPING_FRAME_WEIGHT, 1.0)
    return w.clip(upper=OVERSAMPLE_MAX_WEIGHT).to_numpy()


def _mono_regularizer(model, device, n_pairs=256, margin=0.02):
    """单调性正则化器: 确保转弯半径越大，转向角越小。

    物理直觉: 大半径弯道 (缓弯) 应该比小半径弯道 (急弯) 用更小的转向角。
    这个正则化项构造虚拟的航点几何 (不同转弯半径)，
    然后约束模型输出满足: 急弯的转向角 > 缓弯的转向角。

    具体做法:
    1. 随机采样 n_pairs 对转弯半径 (r_small < r_large)
    2. 用自行车模型生成对应的航点几何
    3. 通过模型的 ctrl_steer_mlp 和 ctrl_throttle_mlp 计算转向/油门
    4. 施加 hinge loss: max(0, steer_large - steer_small + margin)
       即缓弯的转向角不应超过急弯太多
    """
    arc = torch.tensor(WAYPOINT_ARC_DISTS_M, device=device)
    # 随机采样转弯半径: r_s (小半径=急弯), r_g (大半径=缓弯)
    r_s = torch.exp(torch.empty(n_pairs, device=device).uniform_(
        float(np.log(12.0)), float(np.log(150.0))))  # 12m ~ 150m
    r_g = r_s * torch.empty(n_pairs, device=device).uniform_(1.4, 4.0)  # 大1.4~4倍
    # 随机速度和滑移率
    v = torch.empty(n_pairs, 1, device=device).uniform_(
        5.0 / SPEED_NORM_DIVISOR, 65.0 / SPEED_NORM_DIVISOR)
    slip = torch.empty(n_pairs, 1, device=device).uniform_(
        0.1 / SLIP_NORM_DIVISOR, 0.8 / SLIP_NORM_DIVISOR)
    # 随机左转或右转
    sign = torch.where(torch.rand(n_pairs, 1, device=device) < 0.5, 1.0, -1.0)
    line0 = torch.zeros(n_pairs, N_LINE_OUTPUTS, device=device)
    scale = float(getattr(model, "ctrl_line_scale", CTRL_LINE_SCALE))

    def geom(r):
        """根据转弯半径 r 生成航点几何 (自行车模型)。"""
        # 弧长对应的角度: a = arc / r
        a = arc.unsqueeze(0) / r.unsqueeze(1)
        # 横向偏移: lat = r * (1 - cos(a)) * sign
        lat = r.unsqueeze(1) * (1 - torch.cos(a)) * sign / WAYPOINT_NORM_DIVISOR
        # 前方距离: fwd = r * sin(a)
        fwd = r.unsqueeze(1) * torch.sin(a) / WAYPOINT_NORM_DIVISOR
        wp = torch.stack([lat, fwd], dim=2).reshape(n_pairs, -1)
        # 构造完整的 ctrl 输入: [line, wp, wpspd, slip, speed]
        return torch.cat([line0 * scale, wp, v.expand(-1, N_WAYPOINTS),
                          slip.expand(-1, N_SLIP_OUTPUTS), v], dim=1)

    # 生成急弯和缓弯的几何输入
    g = torch.cat([geom(r_s), geom(r_g)])
    line0_2 = torch.zeros(g.shape[0], N_LINE_OUTPUTS, device=device)
    line_bias = model.line_to_steer(line0_2)
    steer = torch.tanh(model.ctrl_steer_mlp(g) + line_bias)
    thr = torch.tanh(model.ctrl_throttle_mlp(g))
    # 分离急弯和缓弯的输出 (乘 sign 使左转/右转统一为正向比较)
    s_s, s_g = steer[:n_pairs] * sign, steer[n_pairs:] * sign
    t_s, t_g = thr[:n_pairs], thr[n_pairs:]
    # Hinge loss: 急弯转向应大于缓弯转向 (减去 margin)
    # 同时: 急弯油门应小于缓弯油门 (急弯减速)
    return (torch.relu(s_g - s_s + margin).mean()
            + torch.relu(t_s - t_g + margin).mean())


def collate_with_commands(batch):
    """自定义 collate: 处理 command 字符串列表。

    Returns:
        image, state, target, line_mask, wp_mask, slip_mask, steer_mask, commands
    """
    images = torch.stack([b[0] for b in batch])
    states = torch.stack([b[1] for b in batch])
    targets = torch.stack([b[2] for b in batch])
    line_masks = torch.stack([b[3] for b in batch])
    wp_masks = torch.stack([b[4] for b in batch])
    slip_masks = torch.stack([b[5] for b in batch])
    steer_masks = torch.stack([b[6] for b in batch])
    commands = [b[7] for b in batch]
    return (images, states, targets, line_masks, wp_masks,
            slip_masks, steer_masks, commands)


def run_epoch_v2(model, loader, device, criterion, optimizer=None,
                 step_logger=None, epoch=None, global_step=0,
                 tf_prob=CTRL_TEACHER_FORCING, mono_weight=MONO_WEIGHT,
                 lang_emb_cache=None):
    """V2 训练 epoch: 支持 VLA 语言条件调制。

    Args:
        lang_emb_cache: dict, 预计算的语言嵌入缓存 {command: Tensor}
    """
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
    sign_acc_hit = sign_acc_n = 0.0

    torch.set_grad_enabled(is_train)
    for batch in loader:
        (image, state, target, line_mask, wp_mask, slip_mask, steer_mask,
         commands) = batch
        image, state, target = image.to(device), state.to(device), target.to(device)
        line_mask, wp_mask = line_mask.to(device), wp_mask.to(device)
        slip_mask, steer_mask = slip_mask.to(device), steer_mask.to(device)

        # ---- V2: 语言嵌入处理 ----
        # 同一 batch 内可能有不同指令, 但通常同一 session 的指令一致
        # 策略: 取 batch 内唯一指令, 逐条编码后合并
        unique_cmds = list(set(commands))
        if len(unique_cmds) == 1:
            # 单指令 batch: 预计算一次, 扩展到 batch 大小
            cmd = unique_cmds[0]
            if cmd not in lang_emb_cache:
                with torch.no_grad():
                    lang_emb_cache[cmd] = model.precompute_lang_emb(cmd).to(device)
            lang_emb = lang_emb_cache[cmd].expand(image.size(0), -1)
        else:
            # 多指令 batch: 逐条编码
            embs = []
            for cmd in commands:
                if cmd not in lang_emb_cache:
                    with torch.no_grad():
                        lang_emb_cache[cmd] = model.precompute_lang_emb(cmd).to(device)
                embs.append(lang_emb_cache[cmd])
            lang_emb = torch.cat([e.unsqueeze(0) for e in embs], dim=0)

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

        # ---- V2: 传入 lang_emb ----
        pred = model(image, state, action=target[:, :2],
                     ctrl_gt=ctrl_gt, ctrl_gt_mask=ctrl_gt_mask,
                     ctrl_line_mask=ctrl_line_mask, lang_emb=lang_emb)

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
    head_loss_epoch["line_sign_acc"] = (
        sign_acc_hit / sign_acc_n if sign_acc_n > 0 else float("nan"))
    sharp_ctrl_mae = sharp_ctrl_sum / sharp_ctrl_n if sharp_ctrl_n > 0 else float("nan")
    return (total_loss / n, (total_mae / n).tolist(), hard_mae_list, hard_n,
            head_loss_epoch, sharp_ctrl_mae, sharp_ctrl_n, global_step)


def build_optimizer_v2(model, lr_backbone, lr_new, lr_clip, freeze_clip):
    """构建 V2 优化器: 三组差异化学习率。

    Args:
        lr_backbone: 骨干网络 (ResNet-18 + CBAM) 学习率
        lr_new: VLA FiLM + 输出头学习率
        lr_clip: CLIP 文本编码器学习率 (0=冻结)
        freeze_clip: 是否完全冻结 CLIP
    """
    backbone_params = []
    new_params = []
    clip_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith('vla.language_encoder.clip_model'):
            if freeze_clip or lr_clip == 0.0:
                param.requires_grad = False
                continue
            clip_params.append(param)
        elif name.startswith('backbone.') or name.startswith('backbone.cbam'):
            backbone_params.append(param)
        else:
            new_params.append(param)

    param_groups = [
        {'params': backbone_params, 'lr': lr_backbone, 'name': 'backbone'},
        {'params': new_params, 'lr': lr_new, 'name': 'new'},
    ]
    if clip_params:
        param_groups.append({'params': clip_params, 'lr': lr_clip, 'name': 'clip'})

    total = sum(len(g['params']) for g in param_groups)
    print(f"优化器参数组: backbone={len(backbone_params)} new={len(new_params)} "
          f"clip={len(clip_params)} (冻结={freeze_clip or lr_clip == 0.0}) 总计={total}")
    return torch.optim.Adam(param_groups)


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    log_f = open(os.path.join(args.out_dir, "train.log"), "a", encoding="utf-8")
    sys.stdout = _Tee(sys.__stdout__, log_f)
    sys.stderr = _Tee(sys.__stderr__, log_f)
    run_started = datetime.datetime.now()
    print(f"\n训练开始 (V2): {run_started.isoformat(timespec='seconds')}")
    print(f"架构: DrivingNetV2 (CBAM + VLA)")
    print(f"  CBAM: 4 模块 (通道+空间注意力)")
    print(f"  VLA: {'CLIP' if not args.no_clip else 'learnable'} 编码器 + FiLM 调制")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    # ---- 加载命令映射 ----
    command_map = DEFAULT_COMMAND_MAP
    if args.command_map and os.path.isfile(args.command_map):
        with open(args.command_map, "r", encoding="utf-8") as f:
            command_map = json.load(f)
        print(f"已加载 command_map: {args.command_map}")

    index_path = os.path.join(args.dataset_dir, "index.csv")
    images_dir = os.path.join(args.dataset_dir, "images")
    steer_map = load_steer_map(args.steer_map)
    df = pd.read_csv(index_path)
    n_before = len(df)
    df = df[df["image_path"].notna() & (df["image_path"].astype(str).str.strip() != "")].reset_index(drop=True)
    if len(df) != n_before:
        print(f"已剔除缺失图片的行: {n_before - len(df)} 行 (仅保留有 image_path 的帧)")
    df = add_derived_columns(df, steer_map=steer_map)
    if DROP_DIRTY_SESSIONS:
        dirty = sorted(s for s in df["session"].unique() if not _wp_ok(s))
        if dirty:
            n0 = len(df)
            df = df[~df["session"].isin(dirty)].reset_index(drop=True)
            print(f"丢弃 dirty session {len(dirty)} 个: {n0} -> {len(df)} 帧")
    print(f"数据集 {len(df)} 条, {df['session'].nunique()} 段")

    # ---- 打印语言指令分布 ----
    cmd_dist = df.groupby("driver_type")["session"].count()
    print(f"语言指令分布: {dict(cmd_dist)}")
    print(f"  USER 指令: {command_map.get(USER, DEFAULT_COMMAND)}")
    print(f"  ANNA 指令: {command_map.get(ANNA, DEFAULT_COMMAND)}")

    train_idx, val_idx = make_split(df, args.val_frac, args.gap_frac)
    train_df, val_df = df.loc[train_idx], df.loc[val_idx]
    print(f"训练 {len(train_df)} / 验证 {len(val_df)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"设备: {device}")

    path_cols = ["image_path"] + [f"stack_path_{j}" for j in range(1, FRAME_STACK)]
    all_paths = pd.concat([d[c] for d in (train_df, val_df) for c in path_cols])
    jpg_cache = os.path.join(args.dataset_dir, f"images_cache_{IMG_WIDTH}x{IMG_HEIGHT}")
    store_prefix = os.path.join(args.dataset_dir, f"images_packed_{IMG_WIDTH}x{IMG_HEIGHT}")
    packed_store = PackedJpegStore(
        images_dir, all_paths,
        jpg_cache if os.path.isdir(jpg_cache) else None, store_prefix)

    train_ds = DrivingDatasetV2(
        train_df, augment=True, packed_store=packed_store,
        command_map=command_map,
        prev_throttle_augment_prob=PREV_THROTTLE_AUGMENT_PROB)
    val_ds = DrivingDatasetV2(
        val_df, augment=False, packed_store=packed_store, command_map=command_map)

    sample_weights = compute_sample_weights(train_df)
    sampler = torch.utils.data.WeightedRandomSampler(
        sample_weights, num_samples=len(train_df), replacement=True)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, sampler=sampler,
        num_workers=args.num_workers, pin_memory=True,
        persistent_workers=args.num_workers > 0,
        collate_fn=collate_with_commands)
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
        persistent_workers=args.num_workers > 0,
        collate_fn=collate_with_commands)

    # ---- 构建 V2 模型 ----
    use_clip = not args.no_clip
    model = DrivingNetV2(
        n_line_outputs=N_LINE_OUTPUTS, frame_stack=FRAME_STACK,
        n_waypoints=N_WAYPOINTS, n_slip_outputs=N_SLIP_OUTPUTS,
        use_clip=use_clip, lang_dim=args.lang_dim).to(device)

    # ---- 热启动: 从原版权重加载 ----
    if args.legacy_weights and os.path.isfile(args.legacy_weights):
        print(f"从原版权重热启动: {args.legacy_weights}")
        missing, unexpected = model.load_legacy_weights(args.legacy_weights)
        print(f"  缺失 (CBAM+VLA 新增, 随机初始化): {len(missing)}")
        print(f"  未使用: {len(unexpected)}")
    else:
        print("从零训练 (无 legacy 权重)")

    # ---- 优化器: 差异化学习率 ----
    freeze_clip = args.lr_clip == 0.0
    optimizer = build_optimizer_v2(
        model, lr_backbone=args.lr_backbone, lr_new=args.lr_new,
        lr_clip=args.lr_clip, freeze_clip=freeze_clip)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3)
    criterion = nn.SmoothL1Loss(reduction="none")

    # ---- 语言嵌入缓存 (训练期间复用) ----
    lang_emb_cache = {}
    # 预热缓存: 提前编码所有可能用到的指令
    print("预热语言嵌入缓存...")
    for cmd in set(list(command_map.values()) + [DEFAULT_COMMAND]):
        with torch.no_grad():
            lang_emb_cache[cmd] = model.precompute_lang_emb(cmd).to(device)
        print(f"  '{cmd}' -> shape={lang_emb_cache[cmd].shape}")

    # ---- 保存 meta.json ----
    map_path = os.path.abspath(args.steer_map) if steer_map is not None else None
    with open(os.path.join(args.out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(build_meta_v2(
            steer_map_path=map_path, use_clip=use_clip, lang_dim=args.lang_dim,
            command_map=command_map, legacy_weights=args.legacy_weights),
            f, ensure_ascii=False, indent=2)

    step_logger = _CsvLogger(os.path.join(args.out_dir, "steps.csv"))
    metrics_csv_path = os.path.join(args.out_dir, "metrics.csv")
    head_names = [name for name, _, _ in head_slices()]
    if not os.path.exists(metrics_csv_path):
        with open(metrics_csv_path, "w", encoding="utf-8") as f:
            f.write(
                "epoch,time_s,lr_backbone,lr_new,lr_clip,train_loss,val_loss,"
                "val_steer_mae,val_throttle_mae,val_line_now_mae,val_line_sign_acc,"
                "wp_lat_mae_m,wp_fwd_mae_m,wp_spd_mae_mps,slip_mae,"
                "hard_steer_mae,hard_throttle_mae,hard_n,"
                "sharp_ctrl_steer_mae,sharp_n,"
                + ",".join(f"val_{h}_loss" for h in head_names) + "\n")

    best_val_loss, best_epoch = float("inf"), 0
    global_step = 0
    for epoch in range(1, args.epochs + 1):
        epoch_start = time.perf_counter()
        train_loss, _, _, _, _, _, _, global_step = run_epoch_v2(
            model, train_loader, device, criterion, optimizer,
            step_logger=step_logger, epoch=epoch, global_step=global_step,
            lang_emb_cache=lang_emb_cache)
        val_loss, val_mae, val_hard_mae, hard_n, val_head_loss, sharp_ctrl_mae, sharp_n, _ = run_epoch_v2(
            model, val_loader, device, criterion, optimizer=None,
            tf_prob=0.0, mono_weight=0.0, lang_emb_cache=lang_emb_cache)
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

        # 读取各参数组当前学习率
        lr_bb = optimizer.param_groups[0]["lr"]
        lr_new = optimizer.param_groups[1]["lr"] if len(optimizer.param_groups) > 1 else 0.0
        lr_clip = optimizer.param_groups[2]["lr"] if len(optimizer.param_groups) > 2 else 0.0
        line_sign_acc = val_head_loss.get("line_sign_acc", float("nan"))
        print(
            f"[epoch {epoch}/{args.epochs}] train={train_loss:.4f} val={val_loss:.4f} "
            f"steer/thr={val_mae[0]:.4f}/{val_mae[1]:.4f} "
            f"ctrl={val_mae[ctrl_base]:.4f}/{val_mae[ctrl_base + 1]:.4f} "
            f"wp_lat={wp_lat_mae:.2f}m wp_spd={wpspd_mae:.1f} "
            f"lr=[bb={lr_bb:.2e} new={lr_new:.2e} clip={lr_clip:.2e}]")

        with open(metrics_csv_path, "a", encoding="utf-8") as f:
            f.write(
                f"{epoch},{epoch_time:.1f},{lr_bb:.3e},{lr_new:.3e},{lr_clip:.3e},"
                f"{train_loss:.6f},{val_loss:.6f},"
                f"{val_mae[0]:.6f},{val_mae[1]:.6f},{val_mae[2]:.6f},{line_sign_acc:.4f},"
                f"{wp_lat_mae:.4f},{wp_fwd_mae:.4f},{wpspd_mae:.4f},{slip_mae:.6f},"
                f"{val_hard_mae[0]:.6f},{val_hard_mae[1]:.6f},{hard_n},"
                f"{sharp_ctrl_mae:.6f},{sharp_n},"
                + ",".join(f"{val_head_loss[h]:.6f}" for h in head_names) + "\n")

        ckpt_path = os.path.join(args.out_dir, f"model_v2_{epoch}.pt")
        torch.save(model.state_dict(), ckpt_path)
        print(f"  保存 {ckpt_path}")

    print(f"训练结束, best val_loss={best_val_loss:.4f} (epoch {best_epoch})")
    step_logger.close()


if __name__ == "__main__":
    main()
