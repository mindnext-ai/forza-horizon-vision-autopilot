# -*- coding: utf-8 -*-
"""P0-1: 速度自适应增益调整器。

借鉴 OpenPilot 的 steerScaleFactor 机制 (latcontrol_torque.py),
根据当前车速对模型输出的 steer/throttle 进行增益缩放:

  - 低速 (0-15 m/s): 全权限 (gain=1.0), 保证灵活转向和泊车
  - 中速 (15-40 m/s): 逐渐降低转向增益 (1.0→0.75), 防止过度转向
  - 高速 (40-80 m/s): 明显降低转向增益 (0.75→0.45), 保证高速稳定性
  - 超高速 (>80 m/s): 最小转向权限 (0.45→0.30), 防止高速失控

同时对 throttle 施加温和的增益调整:
  - 高速时略微降低油门权限, 防止速度失控
  - 低速时保持全权限, 保证加速性能

特点:
  - 纯 CPU 计算, <0.01ms 延迟
  - 不修改模型, 作为推理后处理层
  - 断点表插值, 可灵活调整
  - 完全向后兼容: 默认可禁用, 不影响现有流程
"""

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np


@dataclass
class GainConfig:
    """增益调整器配置。"""
    # 是否启用转向增益调整
    enable_steer_gain: bool = True
    # 是否启用油门增益调整
    enable_throttle_gain: bool = True

    # 转向增益断点表: [(speed_m/s, gain), ...]
    # 必须按 speed 升序排列
    steer_gain_breakpoints: List[Tuple[float, float]] = None

    # 油门增益断点表: [(speed_m/s, gain), ...]
    throttle_gain_breakpoints: List[Tuple[float, float]] = None

    # 最小增益下限 (防止增益过小导致无法转向)
    min_steer_gain: float = 0.30
    min_throttle_gain: float = 0.70

    def __post_init__(self):
        if not self.steer_gain_breakpoints:
            self.steer_gain_breakpoints = [
                (0.0, 1.00),    # 静止: 全权限
                (15.0, 1.00),   # 低速: 全权限 (城市道路转弯)
                (30.0, 0.85),   # 中速: 轻微缩减
                (50.0, 0.70),   # 高速: 明显缩减
                (80.0, 0.50),   # 超高速: 大幅缩减
                (120.0, 0.35),  # 极速: 最小权限
            ]
        if not self.throttle_gain_breakpoints:
            self.throttle_gain_breakpoints = [
                (0.0, 1.00),
                (30.0, 1.00),
                (60.0, 0.95),
                (100.0, 0.85),
                (150.0, 0.75),
            ]


class SpeedAdaptiveGain:
    """速度自适应增益调整器。

    用法:
        gain = SpeedAdaptiveGain()
        adjusted_steer, adjusted_throttle = gain.apply(steer, throttle, speed)

    原理:
        在高速度下, 相同的转向输入会产生更大的横向加速度 (a_lat = v²·κ),
        因此需要根据速度缩减转向增益, 防止高速时过度转向导致失控。
        这与 OpenPilot 的 steerScaleFactor 思路一致: 通过速度相关的
        缩放因子, 使控制器在不同速度下产生合适的横向加速度。
    """

    def __init__(self, config: GainConfig = None):
        """初始化增益调整器。

        Args:
            config: 配置, 默认 GainConfig()
        """
        self.cfg = config or GainConfig()
        self._prev_speed = 0.0
        self._call_count = 0
        self._last_steer_gain = 1.0
        self._last_throttle_gain = 1.0

    def _interpolate_gain(self, speed: float,
                          breakpoints: List[Tuple[float, float]],
                          min_gain: float) -> float:
        """线性插值计算增益。

        Args:
            speed: 当前速度 (m/s)
            breakpoints: 断点表 [(speed, gain), ...]
            min_gain: 增益下限

        Returns:
            插值后的增益值
        """
        if not breakpoints:
            return 1.0  # 空表防御: 视为无增益
        if speed <= breakpoints[0][0]:
            return breakpoints[0][1]
        if speed >= breakpoints[-1][0]:
            return breakpoints[-1][1]

        # 二分查找或线性搜索
        for i in range(len(breakpoints) - 1):
            s0, g0 = breakpoints[i]
            s1, g1 = breakpoints[i + 1]
            if s0 <= speed <= s1:
                # 线性插值
                t = (speed - s0) / (s1 - s0) if s1 > s0 else 0.0
                gain = g0 + t * (g1 - g0)
                return max(gain, min_gain)

        return max(breakpoints[-1][1], min_gain)

    def apply(self, steer: float, throttle: float,
              speed: float) -> Tuple[float, float]:
        """应用速度自适应增益。

        Args:
            steer: 原始转向 (-1 ~ 1)
            throttle: 原始油门 (-1 ~ 1)
            speed: 当前速度 (m/s)

        Returns:
            (调整后的 steer, 调整后的 throttle)
        """
        self._call_count += 1

        # NaN/Inf 安全: 非有限值先替换为 0, 再做增益计算 (防止 NaN 穿透到输出)
        if not np.isfinite(steer):
            steer = 0.0
        if not np.isfinite(throttle):
            throttle = 0.0
        if not np.isfinite(speed):
            speed = 0.0
        adjusted_steer = steer
        adjusted_throttle = throttle

        # 转向增益调整
        if self.cfg.enable_steer_gain:
            steer_gain = self._interpolate_gain(
                speed,
                self.cfg.steer_gain_breakpoints,
                self.cfg.min_steer_gain,
            )
            self._last_steer_gain = steer_gain
            adjusted_steer = steer * steer_gain
        else:
            self._last_steer_gain = 1.0

        # 油门增益调整 (仅对正向油门缩放, 不影响制动)
        if self.cfg.enable_throttle_gain:
            throttle_gain = self._interpolate_gain(
                speed,
                self.cfg.throttle_gain_breakpoints,
                self.cfg.min_throttle_gain,
            )
            self._last_throttle_gain = throttle_gain
            # 仅缩放正向油门 (加速), 不影响负向油门 (制动)
            if throttle > 0:
                adjusted_throttle = throttle * throttle_gain
        else:
            self._last_throttle_gain = 1.0

        # 限幅
        adjusted_steer = float(np.clip(adjusted_steer, -1.0, 1.0))
        adjusted_throttle = float(np.clip(adjusted_throttle, -1.0, 1.0))

        self._prev_speed = speed
        return adjusted_steer, adjusted_throttle

    def reset(self):
        """重置状态。"""
        self._prev_speed = 0.0
        self._call_count = 0

    def get_stats(self) -> dict:
        """获取统计信息。"""
        return {
            "call_count": self._call_count,
            "prev_speed": self._prev_speed,
            "current_gain": {
                "steer": self._last_steer_gain,
                "throttle": self._last_throttle_gain,
            },
            "enabled_steer": self.cfg.enable_steer_gain,
            "enabled_throttle": self.cfg.enable_throttle_gain,
        }
