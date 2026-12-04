# -*- coding: utf-8 -*-
"""Forza 遥测数据包解析（FH4 / FH5 / FH6 通用）。

数据包格式（Forza "Data Out" UDP）：
    Sled   232 字节  —— 车辆物理
    Horizon 12 字节  —— 地平线系列扩展
    Dash    79 字节  —— 仪表 / 输入
    ------------------------------------
    合计   323 字节，官方文档常按 324 字节对齐（含 1 字节尾部填充）。

兼容策略：长度 >= 323 就按前 324 字节解析（323 补 1 字节，更长则截断），
因此 FH5/FH6 在尾部追加字段也不会导致解析失败。

本文件是「采集端」的唯一真值来源：CSV_COLUMNS 定义了 index.csv 的列，
与主项目 train_v3.py / train_v4.py 读取的列名严格一致。
"""

from __future__ import annotations

import struct

# ---------------------------------------------------------------- 包结构定义

TELEMETRY_FIELDS: list[tuple[str, str]] = [
    # ---- Sled 部分 (232 字节) ----
    ("IsRaceOn", "i"),
    ("TimestampMS", "I"),
    ("EngineMaxRpm", "f"),
    ("EngineIdleRpm", "f"),
    ("CurrentEngineRpm", "f"),
    ("AccelerationX", "f"),
    ("AccelerationY", "f"),
    ("AccelerationZ", "f"),
    ("VelocityX", "f"),
    ("VelocityY", "f"),
    ("VelocityZ", "f"),
    ("AngularVelocityX", "f"),
    ("AngularVelocityY", "f"),
    ("AngularVelocityZ", "f"),
    ("Yaw", "f"),
    ("Pitch", "f"),
    ("Roll", "f"),
    ("NormalizedSuspensionTravelFrontLeft", "f"),
    ("NormalizedSuspensionTravelFrontRight", "f"),
    ("NormalizedSuspensionTravelRearLeft", "f"),
    ("NormalizedSuspensionTravelRearRight", "f"),
    ("TireSlipRatioFrontLeft", "f"),
    ("TireSlipRatioFrontRight", "f"),
    ("TireSlipRatioRearLeft", "f"),
    ("TireSlipRatioRearRight", "f"),
    ("WheelRotationSpeedFrontLeft", "f"),
    ("WheelRotationSpeedFrontRight", "f"),
    ("WheelRotationSpeedRearLeft", "f"),
    ("WheelRotationSpeedRearRight", "f"),
    ("WheelOnRumbleStripFrontLeft", "i"),
    ("WheelOnRumbleStripFrontRight", "i"),
    ("WheelOnRumbleStripRearLeft", "i"),
    ("WheelOnRumbleStripRearRight", "i"),
    ("WheelInPuddleDepthFrontLeft", "f"),
    ("WheelInPuddleDepthFrontRight", "f"),
    ("WheelInPuddleDepthRearLeft", "f"),
    ("WheelInPuddleDepthRearRight", "f"),
    ("SurfaceRumbleFrontLeft", "f"),
    ("SurfaceRumbleFrontRight", "f"),
    ("SurfaceRumbleRearLeft", "f"),
    ("SurfaceRumbleRearRight", "f"),
    ("TireSlipAngleFrontLeft", "f"),
    ("TireSlipAngleFrontRight", "f"),
    ("TireSlipAngleRearLeft", "f"),
    ("TireSlipAngleRearRight", "f"),
    ("TireCombinedSlipFrontLeft", "f"),
    ("TireCombinedSlipFrontRight", "f"),
    ("TireCombinedSlipRearLeft", "f"),
    ("TireCombinedSlipRearRight", "f"),
    ("SuspensionTravelMetersFrontLeft", "f"),
    ("SuspensionTravelMetersFrontRight", "f"),
    ("SuspensionTravelMetersRearLeft", "f"),
    ("SuspensionTravelMetersRearRight", "f"),
    ("CarOrdinal", "i"),
    ("CarClass", "i"),
    ("CarPerformanceIndex", "i"),
    ("DrivetrainType", "i"),
    ("NumCylinders", "i"),
    # ---- Horizon 扩展 (12 字节) ----
    ("CarCategory", "I"),
    ("HorizonUnknown1", "f"),
    ("HorizonUnknown2", "f"),
    # ---- Dash 部分 (79 字节) ----
    ("PositionX", "f"),
    ("PositionY", "f"),
    ("PositionZ", "f"),
    ("Speed", "f"),
    ("Power", "f"),
    ("Torque", "f"),
    ("TireTempFrontLeft", "f"),
    ("TireTempFrontRight", "f"),
    ("TireTempRearLeft", "f"),
    ("TireTempRearRight", "f"),
    ("Boost", "f"),
    ("Fuel", "f"),
    ("DistanceTraveled", "f"),
    ("BestLap", "f"),
    ("LastLap", "f"),
    ("CurrentLap", "f"),
    ("CurrentRaceTime", "f"),
    ("LapNumber", "H"),
    ("RacePosition", "B"),
    ("Accel", "B"),
    ("Brake", "B"),
    ("Clutch", "B"),
    ("HandBrake", "B"),
    ("Gear", "B"),
    ("Steer", "b"),
    ("NormalizedDrivingLine", "b"),
    ("NormalizedAIBrakeDifference", "b"),
]

_PACK_FORMAT = "<" + "".join(fmt for _, fmt in TELEMETRY_FIELDS) + "x"
PACKET_SIZE_ALIGNED = struct.calcsize(_PACK_FORMAT)   # 324
PACKET_SIZE_MIN = PACKET_SIZE_ALIGNED - 1             # 323
FIELD_NAMES = [name for name, _ in TELEMETRY_FIELDS]

# index.csv 列定义。前半段是主项目训练脚本实际读取的列，
# 后半段是原始遥测快照（便于事后分析与扩充标签），保持与历史数据一致。
CSV_COLUMNS: list[str] = [
    "session", "frame_index", "image_path",
    "steer", "accel", "brake", "speed",
    "norm_line",
    "pos_x", "pos_z", "yaw",
    "slip_fl", "slip_fr", "slip_rl", "slip_rr",
    "is_race_on", "timestamp_ms",
    "accel_x", "accel_y", "accel_z",
    "vel_x", "vel_y", "vel_z",
    "pitch", "roll",
    "engine_rpm", "gear", "hand_brake", "clutch",
    "lap", "race_position", "current_lap_time",
    "best_lap", "last_lap",
]


# ---------------------------------------------------------------- 解析

def parse_packet(data: bytes) -> dict | None:
    """解析一个 Forza 遥测包；长度或内容不合法时返回 None。"""
    if not data:
        return None
    size = len(data)
    if size == PACKET_SIZE_MIN:
        data = data + b"\x00"
    elif size > PACKET_SIZE_ALIGNED:
        # FH5/FH6 尾部扩展字段：只取前 324 字节，前向兼容
        data = data[:PACKET_SIZE_ALIGNED]
    elif size != PACKET_SIZE_ALIGNED:
        return None

    try:
        values = struct.unpack(_PACK_FORMAT, data)
    except struct.error:
        return None

    return dict(zip(FIELD_NAMES, values))


def is_valid_packet_size(size: int) -> bool:
    return size >= PACKET_SIZE_MIN


def build_packet(**overrides) -> bytes:
    """构造一个合法遥测包（自检 / 离线回放 / 模拟驾驶用）。"""
    values = []
    for name, fmt in TELEMETRY_FIELDS:
        if name in overrides:
            values.append(overrides[name])
        elif name == "IsRaceOn":
            values.append(1)
        elif fmt == "f":
            values.append(0.0)
        else:
            values.append(0)
    return struct.pack(_PACK_FORMAT, *values)


# ---------------------------------------------------------------- 行转换

def _clamp(value: float, lo: float, hi: float) -> float:
    return lo if value < lo else (hi if value > hi else value)


def packet_to_row(t: dict, session: str, frame_idx: int, image_path: str = "") -> dict:
    """遥测包 -> index.csv 一行。

    归一化规则与主项目训练脚本一致，改动会破坏既有数据集兼容性：
      steer     s8  -128..127 -> [-1, 1]      （除以 127）
      accel     u8   0..255   -> [0, 1]       （除以 255）
      brake     u8   0..255   -> [0, 1]
      norm_line s8  -127..127 -> [-1, 1]      （0 = 赛车线中心）
    """
    return {
        "session": session,
        "frame_index": frame_idx,
        "image_path": image_path,
        "steer": _clamp(t["Steer"] / 127.0, -1.0, 1.0),
        "accel": t["Accel"] / 255.0,
        "brake": t["Brake"] / 255.0,
        "speed": t["Speed"],
        "norm_line": t["NormalizedDrivingLine"] / 127.0,
        "pos_x": t["PositionX"],
        "pos_z": t["PositionZ"],
        "yaw": t["Yaw"],
        "slip_fl": t["TireSlipRatioFrontLeft"],
        "slip_fr": t["TireSlipRatioFrontRight"],
        "slip_rl": t["TireSlipRatioRearLeft"],
        "slip_rr": t["TireSlipRatioRearRight"],
        "is_race_on": t["IsRaceOn"],
        "timestamp_ms": t["TimestampMS"],
        "accel_x": t["AccelerationX"],
        "accel_y": t["AccelerationY"],
        "accel_z": t["AccelerationZ"],
        "vel_x": t["VelocityX"],
        "vel_y": t["VelocityY"],
        "vel_z": t["VelocityZ"],
        "pitch": t["Pitch"],
        "roll": t["Roll"],
        "engine_rpm": t["CurrentEngineRpm"],
        "gear": t["Gear"],
        "hand_brake": t["HandBrake"],
        "clutch": t["Clutch"] / 255.0,
        "lap": t["LapNumber"],
        "race_position": t["RacePosition"],
        "current_lap_time": t["CurrentLap"],
        "best_lap": t["BestLap"],
        "last_lap": t["LastLap"],
    }
