# -*- coding: utf-8 -*-
"""V3 安全逻辑：分级干预检查器 + 速度自适应增益 + 输出平滑 + 蓝色引导线规则。

与 V2 封存版（safety_layer.py / speed_adaptive_gain.py）是同一套安全思路，
但全部为全新代码：
  - 分级干预：NONE / CORRECT（修正）/ SLOW_DOWN（降速）/ EMERGENCY（紧急制动）
  - 7 项检查：转向速率 / 高速转向限幅 / 打滑分级 / 航点限速 / 低置信度降速 /
    物理边界 / 曲率三层约束（绝对曲率、横向加速度、曲率变化率）
  - 纯 CPU，<0.1ms 量级；NaN/Inf 全程防护
"""

import math
import time
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Dict, List, Optional, Tuple

import numpy as np


class InterventionLevel(IntEnum):
    """干预级别（逐级递增）。"""
    NONE = 0
    CORRECT = 1
    SLOW_DOWN = 2
    EMERGENCY = 3


def _finite(x: float, fallback: float = 0.0) -> float:
    return float(x) if np.isfinite(x) else fallback


# ============================================================
# 速度自适应增益（借鉴 OpenPilot steerScaleFactor 思路）
# ============================================================

@dataclass
class GainConfig:
    steer_breakpoints: List[Tuple[float, float]] = field(default_factory=lambda: [
        (0.0, 1.00), (15.0, 1.00), (30.0, 0.85), (50.0, 0.70),
        (80.0, 0.50), (120.0, 0.35),
    ])
    throttle_breakpoints: List[Tuple[float, float]] = field(default_factory=lambda: [
        (0.0, 1.00), (30.0, 1.00), (60.0, 0.95), (100.0, 0.85), (150.0, 0.75),
    ])
    min_steer_gain: float = 0.30
    min_throttle_gain: float = 0.70


class SpeedGain:
    """速度自适应增益：高速时降低转向/油门权限，防止过度转向与失控。"""

    def __init__(self, config: Optional[GainConfig] = None):
        self.cfg = config or GainConfig()

    def _gain(self, speed: float, breakpoints, min_gain: float) -> float:
        if not breakpoints:
            return 1.0
        speeds = [s for s, _ in breakpoints]
        gains = [g for _, g in breakpoints]
        return float(np.clip(np.interp(speed, speeds, gains), min_gain, 1.0))

    def apply(self, steer: float, throttle: float,
              speed: float) -> Tuple[float, float, float, float]:
        steer = _finite(steer)
        throttle = _finite(throttle)
        speed = _finite(speed)
        sg = self._gain(speed, self.cfg.steer_breakpoints, self.cfg.min_steer_gain)
        tg = self._gain(speed, self.cfg.throttle_breakpoints, self.cfg.min_throttle_gain)
        out_steer = float(np.clip(steer * sg, -1.0, 1.0))
        out_throttle = throttle * (tg if throttle > 0 else 1.0)
        out_throttle = float(np.clip(out_throttle, -1.0, 1.0))
        return out_steer, out_throttle, sg, tg


# ============================================================
# 蓝色引导线确定性修正（输入 EMA + 死区 + tanh 限幅）
# ============================================================

@dataclass
class BlueLineConfig:
    gain: float = 0.25
    sign: float = 1.0
    ema: float = 0.5          # 0=不滤波；越小越平滑但响应越慢
    deadzone: float = 0.05
    low_speed: float = 5.0    # 低于此速度削弱修正


class BlueLineRule:
    """沿游戏内蓝色引导线行驶的确定性修正规则。"""

    def __init__(self, config: Optional[BlueLineConfig] = None):
        self.cfg = config or BlueLineConfig()
        self.enabled = True
        self._ema_value = 0.0
        self._initialized = False

    def reset(self):
        self._ema_value = 0.0
        self._initialized = False

    def apply(self, steer: float, norm_line: float, speed: float) -> float:
        if not self.enabled:
            return _finite(steer)
        steer = _finite(steer)
        nl = _finite(norm_line)
        speed = _finite(speed)
        if not self._initialized:
            self._ema_value = nl
            self._initialized = True
        elif self.cfg.ema > 0:
            self._ema_value = (1.0 - self.cfg.ema) * self._ema_value + self.cfg.ema * nl
        damp = 1.0
        if speed < self.cfg.low_speed:
            damp = max(0.2, speed / self.cfg.low_speed)
        if abs(self._ema_value) < self.cfg.deadzone:
            return steer
        corr = self.cfg.gain * self.cfg.sign * damp * float(np.tanh(self._ema_value * 2.0))
        return float(np.clip(steer + corr, -1.0, 1.0))


# ============================================================
# 输出低通平滑
# ============================================================

class OutputSmoother:
    """一阶 EMA 低通；AI 重新接管时调用 reset()。"""

    def __init__(self, alpha: float = 0.6):
        self.alpha = max(0.0, min(1.0, alpha))
        self.steer = 0.0
        self.throttle = 0.0
        self._initialized = False

    def reset(self):
        self.steer = 0.0
        self.throttle = 0.0
        self._initialized = False

    def apply(self, steer: float, throttle: float) -> Tuple[float, float]:
        steer = _finite(steer)
        throttle = _finite(throttle)
        if self.alpha <= 0 or not self._initialized:
            self.steer, self.throttle = steer, throttle
            self._initialized = True
            return steer, throttle
        self.steer = (1.0 - self.alpha) * self.steer + self.alpha * steer
        self.throttle = (1.0 - self.alpha) * self.throttle + self.alpha * throttle
        return float(np.clip(self.steer, -1.0, 1.0)), \
            float(np.clip(self.throttle, -1.0, 1.0))


# ============================================================
# 安全检查器
# ============================================================

@dataclass
class SafetyConfig:
    max_steer_rate: float = 3.0
    max_steer_delta: float = 0.20
    high_speed: float = 80.0
    high_speed_steer_limit: float = 0.5
    slip_warning: float = 1.0
    slip_danger: float = 2.0
    slip_emergency: float = 3.0
    slip_clip: float = 2.0
    wp_speed_margin: float = 8.0
    wp_speed_emergency: float = 15.0
    low_conf_speed_limit: float = 30.0
    emergency_throttle: float = -0.8
    wheelbase: float = 2.5
    steer_to_curv_scale: float = 0.4
    max_curvature_abs: float = 0.35
    max_lat_accel: float = 18.0
    min_speed_curv: float = 5.0
    max_curvature_rate: float = 0.10
    corner_brake_gain: float = 0.5
    max_corner_brake: float = 0.7
    cruise_floor: float = 6.0      # 弯道/航点刹车的最低巡航速度 (m/s)，防止卡低速
    brake_hysteresis: float = 1.0  # 刹车到目标下方多少后停止（防震荡）


@dataclass
class SafetyState:
    prev_steer: float = 0.0
    prev_throttle: float = 0.0
    prev_timestamp: float = 0.0
    prev_curvature: float = 0.0
    check_count: int = 0
    intervention_count: int = 0
    emergency_count: int = 0


@dataclass
class SafetyResult:
    steer: float
    throttle: float
    level: InterventionLevel
    reasons: List[str]
    interventions: Dict
    slip_max: float = 0.0

    def __repr__(self):
        return (f"SafetyResult(steer={self.steer:.3f}, throttle={self.throttle:.3f}, "
                f"level={self.level.name}, reasons={self.reasons})")


class SafetyCheckerV3:
    """系统2：基于规则的安全检查器（全新实现，逻辑借鉴 V2 双系统方案）。"""

    def __init__(self, config: Optional[SafetyConfig] = None):
        self.cfg = config or SafetyConfig()
        self.state = SafetyState()
        self._log = []

    def reset(self):
        self.state = SafetyState()
        self._log.clear()

    def _parse(self, pred, state: dict):
        n_line = int(state.get("n_line_outputs", 3))
        n_wp = int(state.get("n_waypoints", 9))
        n_slip = int(state.get("n_slip_outputs", 6))
        speed_norm = float(state.get("speed_norm", 100.0))
        slip_norm = float(state.get("slip_norm", 2.0))
        wpspd_base = 2 + n_line + 2 * n_wp
        slip_base = wpspd_base + n_wp
        ctrl_base = slip_base + n_slip
        steer = _finite(pred[ctrl_base])
        throttle = _finite(pred[ctrl_base + 1])
        raw_steer = _finite(pred[0])
        wpspd = pred[wpspd_base:wpspd_base + n_wp] * speed_norm
        slip_pred = pred[slip_base:slip_base + n_slip] * slip_norm
        slip_max = float(np.nanmax(slip_pred)) if np.any(np.isfinite(slip_pred)) else 0.0
        if not np.isfinite(slip_max):
            slip_max = 0.0
        return {
            "n_line": n_line, "n_wp": n_wp, "n_slip": n_slip,
            "steer": steer, "throttle": throttle, "raw_steer": raw_steer,
            "wpspd": wpspd, "slip_max": slip_max,
        }

    def check(self, pred: np.ndarray, state: dict,
              timestamp: Optional[float] = None,
              steer_in: Optional[float] = None,
              throttle_in: Optional[float] = None) -> SafetyResult:
        """执行安全检查，返回修正后的控制指令与干预信息。"""
        if timestamp is None:
            timestamp = time.time()
        p = self._parse(pred, state)
        steer = _finite(steer_in) if steer_in is not None else p["steer"]
        throttle = _finite(throttle_in) if throttle_in is not None else p["throttle"]
        speed = _finite(state.get("speed", 0.0))
        slip_front = _finite(np.clip(state.get("slip_front", 0.0), 0.0, self.cfg.slip_clip))
        slip_rear = _finite(np.clip(state.get("slip_rear", 0.0), 0.0, self.cfg.slip_clip))
        wp_valid = _finite(state.get("wp_valid", 1.0))

        dt = (timestamp - self.state.prev_timestamp
              if self.state.prev_timestamp > 0 else 1.0 / 30.0)
        dt = max(dt, 1e-6)
        reasons: List[str] = []
        interventions: Dict = {}
        level = InterventionLevel.NONE
        self.state.check_count += 1

        # 1) 转向变化率限幅
        if self.state.prev_timestamp > 0:
            delta = steer - self.state.prev_steer
            rate = abs(delta) / dt
            if rate > self.cfg.max_steer_rate:
                steer = self.state.prev_steer + float(
                    np.clip(delta, -self.cfg.max_steer_delta, self.cfg.max_steer_delta))
                reasons.append(f"steer_rate={rate:.2f}>{self.cfg.max_steer_rate}")
                interventions["steer_rate"] = {"raw": p["raw_steer"], "clamped": steer}
                level = max(level, InterventionLevel.CORRECT)

        # 2) 高速转向幅值限幅
        if speed > self.cfg.high_speed and abs(steer) > self.cfg.high_speed_steer_limit:
            old = steer
            steer = float(np.clip(steer, -self.cfg.high_speed_steer_limit,
                                  self.cfg.high_speed_steer_limit))
            reasons.append(f"high_speed_steer v={speed:.1f} {old:.2f}->{steer:.2f}")
            interventions["high_speed_steer"] = {"raw": old, "clamped": steer}
            level = max(level, InterventionLevel.CORRECT)

        # 3) 打滑风险（预测 + 实测，三级）
        current_slip = max(slip_front, slip_rear)
        if p["slip_max"] > self.cfg.slip_emergency or current_slip > self.cfg.slip_emergency:
            steer *= 0.3
            throttle = self.cfg.emergency_throttle
            reasons.append(f"slip_emergency pred={p['slip_max']:.2f} cur={current_slip:.2f}")
            interventions["slip_emergency"] = {"action": "brake+straighten"}
            level = max(level, InterventionLevel.EMERGENCY)
        elif p["slip_max"] > self.cfg.slip_danger or current_slip > self.cfg.slip_danger:
            throttle = min(throttle, -0.3)
            reasons.append(f"slip_danger pred={p['slip_max']:.2f} cur={current_slip:.2f}")
            interventions["slip_danger"] = {"action": "reduce_throttle"}
            level = max(level, InterventionLevel.SLOW_DOWN)
        elif p["slip_max"] > self.cfg.slip_warning:
            throttle = min(throttle, throttle * 0.7)
            reasons.append(f"slip_warning pred={p['slip_max']:.2f}")
            interventions["slip_warning"] = {"action": "throttle_scale"}
            level = max(level, InterventionLevel.CORRECT)

        # 4) 航点限速（最近 3 个航点）
        if wp_valid > 0.5 and len(p["wpspd"]) > 0:
            wp_limit = float(np.min(p["wpspd"][:3]))
            # 刹车目标不低于最低巡航速度，避免被低预测值卡在低速
            target = max(wp_limit + self.cfg.wp_speed_margin,
                         self.cfg.cruise_floor)
            excess = speed - target
            if speed > target + self.cfg.brake_hysteresis:
                if excess > self.cfg.wp_speed_emergency:
                    throttle = self.cfg.emergency_throttle
                    reasons.append(f"speed_excess_emergency {excess:.1f}m/s")
                    interventions["speed_excess_emergency"] = {"limit": wp_limit}
                    level = max(level, InterventionLevel.EMERGENCY)
                else:
                    throttle = min(throttle, -0.2)
                    reasons.append(f"speed_excess {excess:.1f}m/s (target={target:.1f})")
                    interventions["speed_excess"] = {"limit": wp_limit}
                    level = max(level, InterventionLevel.SLOW_DOWN)
            elif speed > target:
                # 接近目标：松油门滑行，不继续刹车（防震荡）
                throttle = min(throttle, 0.0)

        # 5) 低置信度降速
        if wp_valid < 0.5 and speed > self.cfg.low_conf_speed_limit:
            throttle = min(throttle, -0.1)
            reasons.append(f"low_confidence wp_valid={wp_valid:.2f} v={speed:.1f}")
            interventions["low_confidence"] = {"wp_valid": wp_valid}
            level = max(level, InterventionLevel.SLOW_DOWN)

        # 6) 物理边界
        if abs(steer) > 1.0 or abs(throttle) > 1.0:
            steer, throttle = float(np.clip(steer, -1.0, 1.0)), float(np.clip(throttle, -1.0, 1.0))
            reasons.append("physical_limit")
            interventions["physical_limit"] = {"steer": steer, "throttle": throttle}
            level = max(level, InterventionLevel.CORRECT)

        # 7) 曲率三层约束
        curv = steer * self.cfg.steer_to_curv_scale
        # 层1 绝对曲率
        if abs(curv) > self.cfg.max_curvature_abs:
            curv = float(np.clip(curv, -self.cfg.max_curvature_abs, self.cfg.max_curvature_abs))
            reasons.append("curvature_abs_limit")
            interventions["curvature_abs"] = {"clamped": curv}
            level = max(level, InterventionLevel.CORRECT)
        # 层2 速度相关（横向加速度 a_lat = v^2 * κ）
        if speed > self.cfg.min_speed_curv:
            kappa_max = self.cfg.max_lat_accel / (speed * speed)
            if abs(curv) > kappa_max:
                curv = float(np.clip(curv, -kappa_max, kappa_max))
                reasons.append(f"curvature_speed_limit v={speed:.1f}")
                interventions["curvature_speed"] = {"kappa_max": kappa_max}
                level = max(level, InterventionLevel.CORRECT)
                # 大弯处理：转向需求超过当前速度可承受曲率 -> 主动刹车降速，
                # 让车减速后能完成转弯，而不是被限转向导致偏航
                k_demand = abs(steer) * self.cfg.steer_to_curv_scale
                v_limit = math.sqrt(
                    self.cfg.max_lat_accel / max(k_demand, 1e-4))
                v_limit = max(v_limit, self.cfg.cruise_floor)
                if speed > v_limit + self.cfg.brake_hysteresis:
                    brake = float(np.clip(
                        self.cfg.corner_brake_gain * (v_limit - speed),
                        -self.cfg.max_corner_brake, 0.0))
                    throttle = min(throttle, brake)
                    excess = speed - v_limit
                    reasons.append(
                        f"corner_speed v={speed:.1f}>{v_limit:.1f} brake={brake:.2f}")
                    interventions["corner_speed"] = {
                        "v_limit": v_limit, "brake": brake}
                    level = max(
                        level,
                        InterventionLevel.EMERGENCY if excess > 10.0
                        else InterventionLevel.SLOW_DOWN)
        # 层3 曲率变化率
        if self.state.prev_timestamp > 0:
            rate_max = self.cfg.max_curvature_rate * max(speed, 1.0)
            d_curv = curv - self.state.prev_curvature
            if abs(d_curv) / dt > rate_max:
                curv = self.state.prev_curvature + float(
                    np.clip(d_curv, -rate_max * dt, rate_max * dt))
                reasons.append("curvature_rate_limit")
                interventions["curvature_rate"] = {"rate_max": rate_max}
                level = max(level, InterventionLevel.CORRECT)
        steer = curv / self.cfg.steer_to_curv_scale

        # 最终限幅 + NaN 兜底
        steer = float(np.clip(_finite(steer), -1.0, 1.0))
        throttle = float(np.clip(_finite(throttle), -1.0, 1.0))

        # 更新状态
        self.state.prev_steer = steer
        self.state.prev_throttle = throttle
        self.state.prev_speed = speed
        self.state.prev_timestamp = timestamp
        self.state.prev_curvature = steer * self.cfg.steer_to_curv_scale
        if level >= InterventionLevel.CORRECT:
            self.state.intervention_count += 1
        if level >= InterventionLevel.EMERGENCY:
            self.state.emergency_count += 1
        if reasons:
            self._log.append({
                "t": round(timestamp, 3), "level": level.name,
                "reasons": reasons, "steer": steer, "throttle": throttle,
                "speed": speed, "slip_max": p["slip_max"],
            })
            if len(self._log) > 200:
                self._log = self._log[-100:]

        return SafetyResult(
            steer=steer, throttle=throttle, level=level,
            reasons=reasons, interventions=interventions, slip_max=p["slip_max"])

    def get_stats(self) -> dict:
        total = max(self.state.check_count, 1)
        return {
            "total_checks": self.state.check_count,
            "interventions": self.state.intervention_count,
            "emergencies": self.state.emergency_count,
            "intervention_rate": self.state.intervention_count / total,
            "recent_log": self._log[-20:],
        }
