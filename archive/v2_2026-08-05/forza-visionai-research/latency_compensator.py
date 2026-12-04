# -*- coding: utf-8 -*-
"""P0-3: 延迟补偿环形缓冲区。

借鉴 OpenPilot 的延迟补偿机制 (controlsd.py 中的 delay compensation),
通过环形缓冲区存储近期控制输出历史, 利用前向预测补偿处理与执行延迟:

  1. 环形缓冲区存储最近 N 帧的 (steer, throttle, speed, timestamp)
  2. 当新控制输出产生时, 检索 delay_ms 前的历史输出
  3. 计算控制信号的变化率 (steer_rate, throttle_rate)
  4. 前向外推: predicted = current + rate * delay
  5. 混合输出: compensated = current * (1-α) + predicted * α

这是一种简化的 Smith 预测器, 适用于恒定或缓变延迟系统。
α 参数控制预测强度: α=0 完全不补偿, α=1 完全使用预测值。

特点:
  - 纯 CPU 计算, <0.01ms 延迟
  - 不修改模型, 作为推理后处理层
  - 环形缓冲区, 固定内存, O(1) 插入/检索
  - 完全向后兼容: 默认可禁用, 不影响现有流程
"""

from dataclasses import dataclass
from typing import Optional, Tuple, List
import numpy as np


@dataclass
class LatencyConfig:
    """延迟补偿器配置。"""
    # 估计的总延迟 (ms): 处理延迟 + 执行延迟
    # 典型值: 30Hz 系统 → 33ms 处理 + 50ms 执行 = 83ms
    delay_ms: float = 80.0

    # 环形缓冲区大小 (帧数), 应 >= delay_ms / frame_time * 2
    # 30Hz → 33ms/帧, 80ms ≈ 2.4帧, buffer=15 足够
    buffer_size: int = 15

    # 预测混合系数 α: 0=不补偿, 1=完全预测
    # 建议值: 0.2-0.3 (保守, 避免过预测导致振荡)
    alpha: float = 0.25

    # 最大允许的预测变化量 (防止极端外推)
    max_predict_steer: float = 0.1   # 单次预测最大转向修正
    max_predict_throttle: float = 0.15  # 单次预测最大油门修正

    # 是否启用
    enabled: bool = True


class RingBuffer:
    """固定大小的环形缓冲区, O(1) 插入和检索。"""

    def __init__(self, capacity: int):
        self.capacity = max(capacity, 2)
        self._buffer: List[tuple] = [None] * self.capacity
        self._head = 0  # 下一个写入位置
        self._size = 0  # 当前元素数

    def push(self, item: tuple):
        """插入一个元素。"""
        self._buffer[self._head] = item
        self._head = (self._head + 1) % self.capacity
        if self._size < self.capacity:
            self._size += 1

    def get_oldest(self) -> Optional[tuple]:
        """获取最旧的元素。"""
        if self._size == 0:
            return None
        if self._size < self.capacity:
            return self._buffer[0]
        return self._buffer[self._head]  # head 指向最旧 (满时)

    def get_at_time(self, target_time: float) -> Optional[tuple]:
        """获取时间戳最接近 target_time 的元素。

        Args:
            target_time: 目标时间戳 (秒)

        Returns:
            (steer, throttle, speed, timestamp) 或 None
        """
        if self._size == 0:
            return None

        best = None
        best_diff = float('inf')

        for i in range(self._size):
            idx = (self._head - self._size + i) % self.capacity
            item = self._buffer[idx]
            if item is None:
                continue
            diff = abs(item[3] - target_time)
            if diff < best_diff:
                best_diff = diff
                best = item

        return best

    def clear(self):
        """清空缓冲区。"""
        self._buffer = [None] * self.capacity
        self._head = 0
        self._size = 0

    @property
    def size(self) -> int:
        return self._size


class LatencyCompensator:
    """延迟补偿器: 环形缓冲区 + 前向预测。

    用法:
        comp = LatencyCompensator()
        steer_comp, throttle_comp = comp.compensate(steer, throttle, speed, timestamp)

    原理:
        控制系统存在固有延迟 (处理 + 执行), 导致模型基于过期状态
        计算的控制指令在执行时已经不再最优。本模块通过:
        1. 存储近期控制输出历史
        2. 计算控制信号的变化趋势
        3. 前向外推预测未来控制需求
        来补偿这一延迟, 类似 Smith 预测器的思路。
    """

    def __init__(self, config: LatencyConfig = None):
        """初始化延迟补偿器。

        Args:
            config: 配置, 默认 LatencyConfig()
        """
        self.cfg = config or LatencyConfig()
        self._buffer = RingBuffer(self.cfg.buffer_size)
        self._call_count = 0
        self._compensation_count = 0

    def compensate(self, steer: float, throttle: float,
                   speed: float, timestamp: float) -> Tuple[float, float]:
        """应用延迟补偿。

        Args:
            steer: 当前转向 (-1 ~ 1)
            throttle: 当前油门 (-1 ~ 1)
            speed: 当前速度 (m/s)
            timestamp: 当前时间戳 (秒)

        Returns:
            (补偿后的 steer, 补偿后的 throttle)
        """
        self._call_count += 1

        # NaN/Inf 安全: 非有限值替换为 0, 防止 NaN 传播
        if not np.isfinite(steer):
            steer = 0.0
        if not np.isfinite(throttle):
            throttle = 0.0
        if not np.isfinite(speed):
            speed = 0.0

        # 存储当前输出到环形缓冲区
        self._buffer.push((steer, throttle, speed, timestamp))

        if not self.cfg.enabled or self._buffer.size < 2:
            return steer, throttle

        # 检索 delay_ms 前的历史输出
        delay_s = self.cfg.delay_ms / 1000.0
        target_time = timestamp - delay_s
        delayed = self._buffer.get_at_time(target_time)

        if delayed is None:
            return steer, throttle

        delayed_steer, delayed_throttle, delayed_speed, delayed_ts = delayed

        # 计算实际时间差
        dt = timestamp - delayed_ts
        if dt <= 0 or dt < 1e-6:
            return steer, throttle  # 时间差无效, 不补偿

        # 计算变化率
        steer_rate = (steer - delayed_steer) / dt
        throttle_rate = (throttle - delayed_throttle) / dt

        # 前向外推: 预测 delay_s 后的控制值
        predicted_steer = steer + steer_rate * delay_s
        predicted_throttle = throttle + throttle_rate * delay_s

        # 限制预测变化量, 防止极端外推
        steer_correction = predicted_steer - steer
        steer_correction = float(np.clip(
            steer_correction,
            -self.cfg.max_predict_steer,
            self.cfg.max_predict_steer,
        ))

        throttle_correction = predicted_throttle - throttle
        throttle_correction = float(np.clip(
            throttle_correction,
            -self.cfg.max_predict_throttle,
            self.cfg.max_predict_throttle,
        ))

        # 混合: compensated = current + α * correction
        compensated_steer = steer + self.cfg.alpha * steer_correction
        compensated_throttle = throttle + self.cfg.alpha * throttle_correction

        # 限幅
        compensated_steer = float(np.clip(compensated_steer, -1.0, 1.0))
        compensated_throttle = float(np.clip(compensated_throttle, -1.0, 1.0))

        # 最终 NaN 安全
        if not np.isfinite(compensated_steer):
            compensated_steer = steer
        if not np.isfinite(compensated_throttle):
            compensated_throttle = throttle

        if abs(steer_correction) > 1e-4 or abs(throttle_correction) > 1e-4:
            self._compensation_count += 1

        return compensated_steer, compensated_throttle

    def reset(self):
        """重置补偿器状态。"""
        self._buffer.clear()
        self._call_count = 0
        self._compensation_count = 0

    def get_stats(self) -> dict:
        """获取统计信息。"""
        return {
            "call_count": self._call_count,
            "compensation_count": self._compensation_count,
            "compensation_rate": self._compensation_count / max(self._call_count, 1),
            "buffer_size": self._buffer.size,
            "delay_ms": self.cfg.delay_ms,
            "alpha": self.cfg.alpha,
            "enabled": self.cfg.enabled,
        }
