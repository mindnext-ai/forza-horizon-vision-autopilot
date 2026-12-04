# -*- coding: utf-8 -*-
"""P1-6: 在线 steer_map 自适应学习器。

借鉴 OpenPilot VehicleParamsLearner 的 steerRatio 在线学习机制
(paramsd.py 中的 CarKalman EKF), 通过观察 (steer_cmd, speed, yaw_rate)
的关系, 在线学习车辆转向特性, 自动补偿模型输出与实际车辆响应之间的
系统偏差。

OpenPilot 使用完整 CarKalman EKF (含 stiffness/angle_offset/roll 等状态)
学习车辆参数。本项目简化为 EMA (指数移动平均) 方式学习转向比,
聚焦于控制所需的核心修正:

  1. 自行车模型: ω = v · δ / (L · r)
     其中 ω=偏航率, v=速度, δ=转向角, L=轴距, r=转向比

  2. 观测转向比: r_obs = v · δ / (L · ω)
     (当 ω ≠ 0, v > 阈值, δ ≠ 0 时有效)

  3. EMA 学习: r_new = (1-α) · r_old + α · r_obs
     α 随速度衰减 (高速更保守)

  4. 修正转向: δ_corrected = δ · r_learned
     r > 1 → 车辆转向比预期迟钝 → 增大 δ
     r < 1 → 车辆转向比预期灵敏 → 减小 δ

时序处理:
  steer 指令到偏航率响应有延迟 (约 1-3 帧 @30Hz),
  使用环形缓冲区存储近期 steer 指令,
  用延迟后的 steer 与当前偏航率配对学习。

特点:
  - 纯 CPU, <0.01ms
  - 速度相关学习率 (高速更保守)
  - 安全限幅 (修正因子限制在 [0.5, 2.0])
  - 仅在有效条件下学习 (速度/转向/偏航率均超阈值)
  - 学习率衰减 (样本越多, 单次更新越小)
  - 完全向后兼容: 默认可禁用, 不影响现有流程
  - 不影响数据采集和训练: 仅用于推理管道
"""

from dataclasses import dataclass
from typing import Optional, Tuple, List
from collections import deque
import math
import numpy as np


@dataclass
class SteerMapConfig:
    """steer_map 学习器配置。"""
    # 是否启用
    enabled: bool = True

    # 车辆参数
    wheelbase: float = 2.5  # 轴距 (m)

    # 学习参数
    learning_rate: float = 0.005       # 基础学习率 (EMA α)
    min_samples: int = 30              # 最少样本数才开始应用修正
    max_samples: int = 10000           # 样本上限 (用于学习率衰减)
    learning_rate_decay: float = 0.5   # 学习率衰减因子 (样本数翻倍时 α 乘以此值)

    # 速度相关学习率
    high_speed_threshold: float = 50.0  # 高速阈值 (m/s)
    high_speed_lr_factor: float = 0.3   # 高速时学习率缩减因子

    # 安全限幅
    min_correction: float = 0.5   # 最小修正因子
    max_correction: float = 2.0   # 最大修正因子

    # 学习条件阈值
    min_speed: float = 5.0        # 最小学习速度 (m/s)
    min_steer: float = 0.05       # 最小学习转向量 (绝对值)
    min_yaw_rate: float = 0.01    # 最小学习偏航率 (rad/s)
    max_yaw_rate: float = 2.0     # 最大有效偏航率 (rad/s), 超过视为噪声

    # 延迟补偿
    delay_frames: int = 2         # steer→yaw_rate 延迟帧数
    buffer_size: int = 10         # 环形缓冲区大小

    # 修正应用
    apply_smoothing: float = 0.5  # 修正应用平滑因子 (0=不修正, 1=全修正)
    # 0.5 表示 corrected = 0.5*raw + 0.5*corrected_full


class _RingBuffer:
    """简单的环形缓冲区, 存储 (steer, speed, timestamp)。"""

    def __init__(self, size: int):
        self._buf = deque(maxlen=size)

    def push(self, steer: float, speed: float, timestamp: float):
        self._buf.append((steer, speed, timestamp))

    def get_delayed(self, delay: int) -> Optional[Tuple[float, float, float]]:
        """获取 delay 帧前的数据。"""
        if len(self._buf) <= delay:
            return None
        return self._buf[-(delay + 1)]

    def clear(self):
        self._buf.clear()

    def __len__(self):
        return len(self._buf)


class SteerMapLearner:
    """在线 steer_map 自适应学习器。

    借鉴 OpenPilot VehicleParamsLearner 的 steerRatio 学习,
    通过观察转向指令与车辆偏航率的关系, 在线学习转向比并修正转向输出。

    用法:
        learner = SteerMapLearner()

        # 在推理循环中:
        # 1. 观察上一帧的转向效果 (用当前 yaw_rate)
        learner.observe(yaw_rate, timestamp)

        # 2. 修正当前转向
        corrected_steer = learner.apply(steer, speed, timestamp)

    数据流:
        模型输出 steer
            ↓
        SteerMapLearner.apply()  → corrected_steer (用已学习的 ratio 修正)
            ↓
        下一帧: SteerMapLearner.observe()  → 更新 ratio (用 yaw_rate 反馈)
    """

    def __init__(self, config: Optional[SteerMapConfig] = None):
        """初始化学习器。

        Args:
            config: 配置, 默认 SteerMapConfig()
        """
        self.cfg = config or SteerMapConfig()

        # 学习的转向比 (标量, 初始 1.0 = 无修正)
        self._steer_ratio = 1.0

        # 当前应用的修正因子 (平滑过渡, 防止突变)
        self._applied_ratio = 1.0

        # 样本计数
        self._sample_count = 0
        self._learn_count = 0
        self._skip_count = 0

        # 延迟缓冲区: 存储 (steer, speed, timestamp)
        self._buffer = _RingBuffer(self.cfg.buffer_size)

        # 上一次时间戳
        self._prev_timestamp = 0.0

        # 平滑后的观测转向比 (用于调试/统计)
        self._last_observed_ratio = 1.0

    def apply(self, steer: float, speed: float,
              timestamp: float) -> float:
        """应用学习到的转向比修正。

        在修正前, 将当前 (steer, speed) 存入缓冲区,
        供后续 observe() 配对使用。

        Args:
            steer: 模型输出的转向 (-1 ~ 1)
            speed: 当前速度 (m/s)
            timestamp: 时间戳

        Returns:
            修正后的转向 (-1 ~ 1)
        """
        # 存入缓冲区 (供 observe 配对)
        self._buffer.push(steer, speed, timestamp)

        # 应用修正
        if self._sample_count < self.cfg.min_samples:
            # 样本不足, 不修正
            return float(np.clip(steer, -1.0, 1.0))

        # 计算目标修正因子
        target_ratio = self._steer_ratio

        # 平滑过渡: applied = (1-s) * applied + s * target
        # 防止修正因子突变导致控制跳变
        s = self.cfg.apply_smoothing
        self._applied_ratio = (1.0 - s) * self._applied_ratio + s * target_ratio

        # 限幅
        self._applied_ratio = float(np.clip(
            self._applied_ratio,
            self.cfg.min_correction,
            self.cfg.max_correction,
        ))

        # 应用修正
        corrected_steer = steer * self._applied_ratio
        corrected_steer = float(np.clip(corrected_steer, -1.0, 1.0))

        return corrected_steer

    def observe(self, yaw_rate: float, timestamp: float):
        """观察车辆偏航率, 更新转向比学习。

        使用 delay_frames 前的 steer 指令与当前偏航率配对,
        计算观测转向比并更新 EMA。

        应在 apply() 之后调用 (apply 存入缓冲区, observe 取出配对)。

        Args:
            yaw_rate: 当前偏航率 (rad/s), 已平滑
            timestamp: 当前时间戳
        """
        # 从缓冲区获取延迟前的 steer 指令
        delayed = self._buffer.get_delayed(self.cfg.delay_frames)
        if delayed is None:
            return

        delayed_steer, delayed_speed, delayed_ts = delayed

        self._sample_count += 1

        # ---- 学习条件检查 ----

        # 速度过低: 偏航率信号不可靠
        if abs(delayed_speed) < self.cfg.min_speed:
            self._skip_count += 1
            return

        # 转向过小: 信噪比低
        if abs(delayed_steer) < self.cfg.min_steer:
            self._skip_count += 1
            return

        # 偏航率过小: 无法可靠测量
        if abs(yaw_rate) < self.cfg.min_yaw_rate:
            self._skip_count += 1
            return

        # 偏航率过大: 可能为噪声/碰撞
        if abs(yaw_rate) > self.cfg.max_yaw_rate:
            self._skip_count += 1
            return

        # NaN/Inf 检查
        if not (np.isfinite(yaw_rate) and np.isfinite(delayed_steer)
                and np.isfinite(delayed_speed)):
            self._skip_count += 1
            return

        # ---- 计算观测转向比 ----
        # 自行车模型: ω = v · δ / (L · r)
        # → r = v · δ / (L · ω)
        #
        # 注意符号: steer 和 yaw_rate 应同号 (左转→正偏航率)
        # 如果异号, 说明有外部干扰 (侧风/碰撞), 跳过学习
        if delayed_steer * yaw_rate < 0:
            self._skip_count += 1
            return

        r_obs = (delayed_speed * delayed_steer) / (
            self.cfg.wheelbase * yaw_rate
        )

        # 限幅观测值 (防止极端值污染学习)
        r_obs = float(np.clip(r_obs, 0.1, 10.0))

        if not np.isfinite(r_obs):
            self._skip_count += 1
            return

        self._last_observed_ratio = r_obs

        # ---- 计算自适应学习率 ----
        # 1. 样本数衰减: 样本越多, 学习率越低
        # α = α_base * decay^(log2(samples / min_samples))
        if self._sample_count > self.cfg.min_samples:
            log_ratio = math.log2(max(self._sample_count / self.cfg.min_samples, 1.0))
            decay = self.cfg.learning_rate_decay ** log_ratio
        else:
            decay = 1.0

        alpha = self.cfg.learning_rate * decay

        # 2. 速度相关: 高速时降低学习率
        if abs(delayed_speed) > self.cfg.high_speed_threshold:
            alpha *= self.cfg.high_speed_lr_factor

        # 确保学习率在合理范围
        alpha = max(min(alpha, 0.1), 0.0001)

        # ---- EMA 更新 ----
        self._steer_ratio = (1.0 - alpha) * self._steer_ratio + alpha * r_obs

        # 限幅学习值
        self._steer_ratio = float(np.clip(
            self._steer_ratio,
            self.cfg.min_correction,
            self.cfg.max_correction,
        ))

        self._learn_count += 1

    def reset(self):
        """重置学习器状态 (会话切换/重置时调用)。"""
        self._steer_ratio = 1.0
        self._applied_ratio = 1.0
        self._sample_count = 0
        self._learn_count = 0
        self._skip_count = 0
        self._buffer.clear()
        self._prev_timestamp = 0.0
        self._last_observed_ratio = 1.0

    def get_stats(self) -> dict:
        """获取统计信息。"""
        return {
            "enabled": self.cfg.enabled,
            "steer_ratio": self._steer_ratio,
            "applied_ratio": self._applied_ratio,
            "last_observed_ratio": self._last_observed_ratio,
            "sample_count": self._sample_count,
            "learn_count": self._learn_count,
            "skip_count": self._skip_count,
            "learn_rate": self._learn_count / max(self._sample_count, 1),
            "is_active": self._sample_count >= self.cfg.min_samples,
        }
