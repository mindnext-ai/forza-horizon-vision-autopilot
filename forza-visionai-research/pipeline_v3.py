# -*- coding: utf-8 -*-
"""V3 驾驶安全管道：速度增益 → 引导线修正 → 安全检查 → 输出平滑。

数据流（30Hz 控制环内，纯 CPU，总开销 <0.2ms）：
  DrivingNetV3 推理
      ↓ pred (numpy, 40 维)
  SpeedGain.apply()          速度自适应增益（高速减权）
      ↓
  BlueLineRule.apply()       蓝色引导线确定性修正（EMA 滤波）
      ↓
  SafetyCheckerV3.check()    7 项检查 + 分级干预
      ↓
  OutputSmoother.apply()     一阶低通兜底
      ↓ 手柄输出
"""

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from safety_v3 import (
    BlueLineConfig, BlueLineRule, GainConfig, InterventionLevel,
    OutputSmoother, SafetyCheckerV3, SafetyConfig, SpeedGain,
)


@dataclass
class PipelineConfig:
    enable_speed_gain: bool = True
    gain_config: Optional[GainConfig] = None
    enable_blue_line: bool = True
    blue_line_config: Optional[BlueLineConfig] = None
    enable_safety: bool = True
    safety_config: Optional[SafetyConfig] = None
    enable_smoother: bool = True
    smooth_alpha: float = 0.6


@dataclass
class PipelineResult:
    steer: float
    throttle: float
    raw_steer: float
    raw_throttle: float
    gain_steer: float
    gain_throttle: float
    blue_steer: float
    safety_level: InterventionLevel
    safety_reasons: List[str]
    interventions: Dict
    steer_gain: float = 1.0
    throttle_gain: float = 1.0
    latency_ms: float = 0.0


class DrivingPipelineV3:
    """V3 安全管道（全新实现，逻辑借鉴 V2 双系统方案）。"""

    def __init__(self, config: Optional[PipelineConfig] = None):
        self.cfg = config or PipelineConfig()
        self.gain = SpeedGain(self.cfg.gain_config) if self.cfg.enable_speed_gain else None
        self.blue = BlueLineRule(self.cfg.blue_line_config) if self.cfg.enable_blue_line else None
        self.safety = SafetyCheckerV3(self.cfg.safety_config) if self.cfg.enable_safety else None
        self.smoother = OutputSmoother(self.cfg.smooth_alpha) if self.cfg.enable_smoother else None

    def reset(self):
        """AI 接管/退出时复位所有内部状态，避免跨会话串扰。"""
        if self.blue is not None:
            self.blue.reset()
        if self.safety is not None:
            self.safety.reset()
        if self.smoother is not None:
            self.smoother.reset()

    def process(self, pred: np.ndarray, state: dict,
                norm_line: float = 0.0,
                timestamp: Optional[float] = None) -> PipelineResult:
        """处理模型输出，返回最终控制信号。state 需含 speed/slip_*/wp_valid 等。"""
        if timestamp is None:
            timestamp = time.time()
        t0 = time.perf_counter()

        # 解析模型输出中的 ctrl 头（与原版布局一致）
        n_line = int(state.get("n_line_outputs", 3))
        n_wp = int(state.get("n_waypoints", 9))
        n_slip = int(state.get("n_slip_outputs", 6))
        ctrl_base = 2 + n_line + 2 * n_wp + n_wp + n_slip
        steer = float(pred[ctrl_base])
        throttle = float(pred[ctrl_base + 1])
        speed = float(state.get("speed", 0.0))

        gain_steer, gain_throttle = steer, throttle
        steer_gain = throttle_gain = 1.0
        if self.gain is not None:
            gain_steer, gain_throttle, steer_gain, throttle_gain = \
                self.gain.apply(steer, throttle, speed)

        blue_steer = gain_steer
        if self.blue is not None:
            blue_steer = self.blue.apply(gain_steer, norm_line, speed)

        safe_steer, safe_throttle = blue_steer, gain_throttle
        level = InterventionLevel.NONE
        reasons: List[str] = []
        interventions: Dict = {}
        if self.safety is not None:
            sres = self.safety.check(
                pred, state, timestamp,
                steer_in=blue_steer, throttle_in=gain_throttle)
            safe_steer, safe_throttle = sres.steer, sres.throttle
            level, reasons, interventions = sres.level, sres.reasons, sres.interventions

        final_steer, final_throttle = safe_steer, safe_throttle
        if self.smoother is not None:
            final_steer, final_throttle = self.smoother.apply(safe_steer, safe_throttle)

        return PipelineResult(
            steer=final_steer, throttle=final_throttle,
            raw_steer=steer, raw_throttle=throttle,
            gain_steer=gain_steer, gain_throttle=gain_throttle,
            blue_steer=blue_steer,
            safety_level=level, safety_reasons=reasons, interventions=interventions,
            steer_gain=steer_gain, throttle_gain=throttle_gain,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )
