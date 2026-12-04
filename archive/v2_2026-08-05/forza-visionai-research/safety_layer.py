# -*- coding: utf-8 -*-
"""方案 B: 双系统安全架构 — 基于规则的系统2安全检查器。

文档依据: 理想汽车双系统架构
  - 系统1 (快): DrivingNetV2, 30Hz, 处理 95% 常规场景
  - 系统2 (本模块, 慢): 规则检查器, 处理 5% 异常场景

工作方式:
  模型输出 → SafetyChecker.check(pred, state) → (safe_steer, safe_throttle, interventions)

检查项:
  1. 轨迹曲率突变检测 (steer 变化率超限)
  2. 速度-航点限速不匹配 (超速 / 低速危险)
  3. 打滑风险 (slip 预测超阈值)
  4. 航点置信度低 (wp_valid=0 时降速)
  5. 物理边界检查 (steer/throttle 限幅)
  6. 碰撞预警 (航点前向距离异常)
  7. 曲率限幅 (P0-2: 三层物理曲率约束, 借鉴 OpenPilot clip_curvature)

特点:
  - 纯 CPU 计算, <1ms 延迟, 不占 VRAM
  - 不修改模型, 作为推理后处理层
  - 支持分级干预: 修正 / 降速 / 紧急制动
  - 完整日志记录, 用于事后分析
"""

import time
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Optional

import numpy as np


class InterventionLevel(IntEnum):
    """干预级别 (逐级递增)。"""
    NONE = 0       # 无干预, 信任模型输出
    CORRECT = 1    # 轻度修正 (限幅/微调)
    SLOW_DOWN = 2  # 降速 (减少油门)
    EMERGENCY = 3  # 紧急制动


@dataclass
class SafetyState:
    """安全检查器的状态缓存 (跨帧保持)。"""
    prev_steer: float = 0.0
    prev_throttle: float = 0.0
    prev_speed: float = 0.0
    prev_timestamp: float = 0.0
    prev_curvature: float = 0.0   # P0-2: 上一帧曲率, 用于曲率变化率限制
    steer_history: list = field(default_factory=list)
    check_count: int = 0
    intervention_count: int = 0
    emergency_count: int = 0


@dataclass
class SafetyResult:
    """安全检查结果。"""
    steer: float              # 修正后的转向
    throttle: float           # 修正后的油门
    level: InterventionLevel  # 干预级别
    reasons: list             # 触发原因列表 (字符串)
    interventions: dict       # 详细干预信息

    def __repr__(self):
        return (f"SafetyResult(steer={self.steer:.3f}, throttle={self.throttle:.3f}, "
                f"level={self.level.name}, reasons={self.reasons})")


class SafetyChecker:
    """系统2: 基于规则的安全检查器。

    用法:
        checker = SafetyChecker()
        result = checker.check(pred, state_dict)
        steer_cmd = result.steer
        throttle_cmd = result.throttle
    """

    # ---- 可调参数 ----
    # 转向变化率限制 (per second)
    MAX_STEER_RATE = 2.0      # 最大转向变化率 (1/s), 防止抖动
    MAX_STEER_DELTA = 0.15    # 单帧最大转向变化 (30Hz → 0.15/帧)

    # 打滑阈值
    SLIP_WARNING = 1.0        # slip 预测 > 1.0 触发警告
    SLIP_DANGER = 2.0         # slip 预测 > 2.0 触发降速
    SLIP_EMERGENCY = 3.0      # slip 预测 > 3.0 触发紧急制动

    # 速度安全
    MIN_SPEED = 3.0           # 低于此速度允许大转向
    HIGH_SPEED = 80.0         # 高速时限制转向幅度
    HIGH_SPEED_STEER_LIMIT = 0.5  # 高速时最大转向

    # 航点限速
    WP_SPEED_MARGIN = 5.0     # 允许超出航点限速的余量 (m/s)
    WP_SPEED_EMERGENCY = 15.0 # 超出此值触发紧急制动

    # 紧急制动
    EMERGENCY_THROTTLE = -0.8  # 紧急制动油门值
    EMERGENCY_SPEED = 5.0     # 紧急制动减速目标

    # 置信度
    LOW_CONFIDENCE_SPEED_LIMIT = 30.0  # 低置信度时限速

    # ---- P0-2: 曲率限幅参数 (借鉴 OpenPilot clip_curvature) ----
    # 车辆动力学参数 (与 trajectory_smoother.SimpleMPC 保持一致)
    WHEELBASE = 2.5              # 轴距 (m)
    MAX_LAT_ACCEL = 8.0          # 最大横向加速度 (m/s²), 约 0.8g
    # steer → curvature 转换: kappa = steer / wheelbase (与 SimpleMPC 一致)
    # steer=1.0 → kappa=0.4 rad/m (对应约 45° 转向角)
    STEER_TO_CURV_SCALE = 0.4    # = 1.0 / WHEELBASE
    # 最大曲率 (rad/m), 略低于满舵防止极端转向
    MAX_CURVATURE_ABS = 0.35     # 绝对曲率上限 (steer_max ≈ 0.875)
    # 最低速度 (m/s), 低于此速度时不施加速度相关曲率限制 (允许低速大转)
    MIN_SPEED_FOR_CURV_LIMIT = 5.0
    # 曲率变化率上限 (1/(m·s)), 与速度成正比: dkappa/dt_max = rate * v
    MAX_CURVATURE_RATE = 0.05    # 基础曲率变化率 (per second per m/s)

    # 滑移率上限 (与 train_v2.py 的 SLIP_CLIP 一致)
    # 遥测原始滑移率可达 ±60, 而阈值/训练标签均基于 [0, SLIP_CLIP],
    # 必须先裁剪到同一量纲再比较, 否则正常打滑也会误判为紧急制动
    SLIP_CLIP = 2.0

    def __init__(self, config: Optional[dict] = None):
        """初始化安全检查器。

        Args:
            config: 可选的参数覆盖字典, 键名与类属性一致
        """
        self.state = SafetyState()
        if config:
            for k, v in config.items():
                if hasattr(self, k):
                    setattr(self, k, v)
        self._log = []

    def check(self, pred: np.ndarray, state: dict,
              timestamp: Optional[float] = None) -> SafetyResult:
        """执行安全检查。

        Args:
            pred: 模型输出, 格式 [steer, throttle, line(3), wp(18), wpspd(9),
                  slip(6), ctrl_steer, ctrl_throttle]
            state: 车辆状态字典, 包含:
                - speed: 当前速度 (m/s)
                - slip_front: 前轮滑移率
                - slip_rear: 后轮滑移率
                - wp_valid: 航点有效性 (0/1)
                - n_line_outputs: 线输出数 (默认3)
                - n_waypoints: 航点数 (默认9)
            timestamp: 当前时间戳 (秒), 默认 time.time()

        Returns:
            SafetyResult: 修正后的控制指令 + 干预信息
        """
        if timestamp is None:
            timestamp = time.time()

        # 解析 pred
        # pred 数组布局: [raw_steer, raw_throttle, 车道线(n_line), 航点xy(2*n_wp),
        #                 航点限速(n_wp), 打滑预测(n_slip), 最终steer, 最终throttle]
        n_line = state.get("n_line_outputs", 3)  # 车道线输出数量
        n_wp = state.get("n_waypoints", 9)       # 航点数量
        # slip 起始索引 = 2(原始控制) + n_line(车道线) + 2*n_wp(航点xy) + n_wp(航点限速)
        slip_base = 2 + n_line + 2 * n_wp + n_wp
        n_slip = state.get("n_slip_outputs", 6)  # 打滑预测输出数量 (前后轮 x 3个时刻)
        # 控制量起始索引 = 打滑预测之后
        ctrl_base = slip_base + n_slip

        # 取出网络输出的最终控制指令 (经过模型决策的 steer/throttle)
        steer = float(pred[ctrl_base])
        throttle = float(pred[ctrl_base + 1])
        # 原始控制指令 (pred 前 2 位), 用于干预记录对比
        raw_steer = float(pred[0])
        raw_throttle = float(pred[1])

        # NaN/Inf 安全: 非有限值替换为 0, 防止 NaN 传播到控制输出
        if not np.isfinite(steer):
            steer = 0.0
        if not np.isfinite(throttle):
            throttle = 0.0
        if not np.isfinite(raw_steer):
            raw_steer = 0.0
        if not np.isfinite(raw_throttle):
            raw_throttle = 0.0

        # 解析 slip 预测 (6 个值: front_f0, rear_f0, front_f1, rear_f1, front_f2, rear_f2)
        # 乘 2.0 反归一化: 训练时滑移率归一化到 [-1,1], 实际范围为 [-2,2]
        slip_pred = pred[slip_base:slip_base + n_slip] * 2.0
        # NaN 安全: 使用 nanmax 忽略 NaN, 全 NaN 时返回 0
        slip_max = float(np.nanmax(slip_pred)) if np.any(np.isfinite(slip_pred)) else 0.0

        # 解析航点限速
        # 航点限速起始索引 = 2(原始控制) + n_line(车道线) + 2*n_wp(航点xy)
        wpspd_base = 2 + n_line + 2 * n_wp
        # 乘 100.0 反归一化: 训练时限速归一化到 [0,1], 实际单位为 km/h (0~100)
        wpspd_pred = pred[wpspd_base:wpspd_base + n_wp] * 100.0
        wp_valid = state.get("wp_valid", 1.0)       # 航点是否有效 (0/1)
        speed = state.get("speed", 0.0)              # 当前车速 (m/s)
        slip_front = state.get("slip_front", 0.0)    # 当前前轮滑移率
        slip_rear = state.get("slip_rear", 0.0)      # 当前后轮滑移率

        # NaN 安全: 状态值中的 NaN 替换为 0
        if not np.isfinite(speed):
            speed = 0.0
        if not np.isfinite(slip_front):
            slip_front = 0.0
        if not np.isfinite(slip_rear):
            slip_rear = 0.0
        # 量纲统一: 裁剪到与训练一致的 [0, SLIP_CLIP], 防止原始滑移率误触发紧急制动
        slip_front = float(np.clip(slip_front, 0.0, self.SLIP_CLIP))
        slip_rear = float(np.clip(slip_rear, 0.0, self.SLIP_CLIP))

        # 计算时间差: 用于后续转向变化率检查; 首帧无历史时间戳时默认 30fps
        dt = timestamp - self.state.prev_timestamp if self.state.prev_timestamp > 0 else 1.0 / 30.0
        dt = max(dt, 1e-6)  # 防止除零

        reasons = []
        interventions = {}
        level = InterventionLevel.NONE
        self.state.check_count += 1

        # ============================================================
        # 检查 1: 转向变化率 (首帧无历史状态时跳过, 避免起步误报)
        # ============================================================
        if self.state.prev_timestamp > 0:
            steer_delta = steer - self.state.prev_steer
            steer_rate = abs(steer_delta) / dt

            if steer_rate > self.MAX_STEER_RATE:
                # 限幅: 限制单帧转向变化
                clamped_delta = np.clip(steer_delta, -self.MAX_STEER_DELTA, self.MAX_STEER_DELTA)
                steer = self.state.prev_steer + clamped_delta
                reasons.append(f"steer_rate={steer_rate:.2f} > {self.MAX_STEER_RATE}")
                interventions["steer_rate_limit"] = {
                    "raw": float(raw_steer), "clamped": steer,
                    "rate": steer_rate, "limit": self.MAX_STEER_RATE,
                }
                level = max(level, InterventionLevel.CORRECT)

        # ============================================================
        # 检查 2: 高速大转向限制
        # ============================================================
        if speed > self.HIGH_SPEED and abs(steer) > self.HIGH_SPEED_STEER_LIMIT:
            old_steer = steer
            steer = np.clip(steer, -self.HIGH_SPEED_STEER_LIMIT, self.HIGH_SPEED_STEER_LIMIT)
            reasons.append(f"high_speed_steer: speed={speed:.1f} > {self.HIGH_SPEED}, "
                          f"steer={old_steer:.3f} > {self.HIGH_SPEED_STEER_LIMIT}")
            interventions["high_speed_steer_limit"] = {
                "speed": speed, "raw": old_steer, "clamped": steer,
            }
            level = max(level, InterventionLevel.CORRECT)

        # ============================================================
        # 检查 3: 打滑风险
        # 综合当前滑移率和预测滑移率, 分三级响应:
        #   - WARNING  (轻微): 仅缩放油门, 提前预防
        #   - DANGER   (危险): 主动制动降速, 避免失控
        #   - EMERGENCY(紧急): 强制回正+全力制动, 抢救失控
        # 预测值和当前值任一超阈值即触发, 取较保守的策略
        # ============================================================
        current_slip = max(slip_front, slip_rear)  # 当前最大滑移率 (前/后轮取大)
        predicted_slip = slip_max                   # 模型预测的未来最大滑移率

        if predicted_slip > self.SLIP_EMERGENCY or current_slip > self.SLIP_EMERGENCY:
            # 紧急级: 车辆即将/已经失控, 需立即抢救
            # 回正方向 (保留 30% 转向) + 紧急制动, 优先稳住车身姿态
            steer = steer * 0.3  # 大幅减少转向, 帮助轮胎恢复抓地力
            throttle = self.EMERGENCY_THROTTLE  # 强制制动油门 (负值)
            reasons.append(f"slip_emergency: pred={predicted_slip:.2f}, "
                          f"cur={current_slip:.2f} > {self.SLIP_EMERGENCY}")
            interventions["slip_emergency"] = {
                "predicted": predicted_slip, "current": current_slip,
                "action": "brake+straighten",
            }
            level = max(level, InterventionLevel.EMERGENCY)

        elif predicted_slip > self.SLIP_DANGER or current_slip > self.SLIP_DANGER:
            # 危险级: 滑移率偏高但尚未失控, 主动降速避免进一步恶化
            # 强制油门不低于 -0.3 (制动), 同时不限制原始油门更低的情况
            throttle = min(throttle, -0.3)
            reasons.append(f"slip_danger: pred={predicted_slip:.2f}, "
                          f"cur={current_slip:.2f} > {self.SLIP_DANGER}")
            interventions["slip_danger"] = {
                "predicted": predicted_slip, "current": current_slip,
                "action": "reduce_throttle",
            }
            level = max(level, InterventionLevel.SLOW_DOWN)

        elif predicted_slip > self.SLIP_WARNING:
            # 警告级: 仅预测值超阈值 (当前尚可), 预防性缩放油门到 70%
            # 不改变方向, 仅轻微降速以提前预防
            throttle = min(throttle, throttle * 0.7)
            reasons.append(f"slip_warning: pred={predicted_slip:.2f} > {self.SLIP_WARNING}")
            interventions["slip_warning"] = {
                "predicted": predicted_slip, "action": "throttle_scale",
            }
            level = max(level, InterventionLevel.CORRECT)

        # ============================================================
        # 检查 4: 航点限速检查
        # ============================================================
        if wp_valid > 0 and len(wpspd_pred) > 0:
            wp_speed_limit = float(np.min(wpspd_pred[:3]))  # 最近3个航点的最小速度
            speed_excess = speed - wp_speed_limit

            if speed_excess > self.WP_SPEED_EMERGENCY:
                throttle = self.EMERGENCY_THROTTLE
                reasons.append(f"speed_excess_emergency: {speed_excess:.1f} > "
                              f"{self.WP_SPEED_EMERGENCY} (limit={wp_speed_limit:.1f})")
                interventions["speed_excess_emergency"] = {
                    "speed": speed, "limit": wp_speed_limit, "excess": speed_excess,
                }
                level = max(level, InterventionLevel.EMERGENCY)

            elif speed_excess > self.WP_SPEED_MARGIN:
                throttle = min(throttle, -0.2)
                reasons.append(f"speed_excess: {speed_excess:.1f} > "
                              f"{self.WP_SPEED_MARGIN} (limit={wp_speed_limit:.1f})")
                interventions["speed_excess"] = {
                    "speed": speed, "limit": wp_speed_limit, "excess": speed_excess,
                }
                level = max(level, InterventionLevel.SLOW_DOWN)

        # ============================================================
        # 检查 5: 低置信度降速
        # ============================================================
        if wp_valid < 0.5 and speed > self.LOW_CONFIDENCE_SPEED_LIMIT:
            old_throttle = throttle
            throttle = min(throttle, -0.1)
            reasons.append(f"low_confidence: wp_valid={wp_valid:.2f}, "
                          f"speed={speed:.1f} > {self.LOW_CONFIDENCE_SPEED_LIMIT}")
            interventions["low_confidence_slow"] = {
                "wp_valid": wp_valid, "speed": speed, "raw_throttle": old_throttle,
            }
            level = max(level, InterventionLevel.SLOW_DOWN)

        # ============================================================
        # 检查 6: 物理边界
        # ============================================================
        if abs(steer) > 1.0 or abs(throttle) > 1.0:
            old_steer, old_throttle = steer, throttle
            steer = float(np.clip(steer, -1.0, 1.0))
            throttle = float(np.clip(throttle, -1.0, 1.0))
            if old_steer != steer or old_throttle != throttle:
                reasons.append(f"physical_limit: steer={old_steer:.3f}, throttle={old_throttle:.3f}")
                interventions["physical_limit"] = {
                    "raw_steer": old_steer, "raw_throttle": old_throttle,
                    "clamped_steer": steer, "clamped_throttle": throttle,
                }
                level = max(level, InterventionLevel.CORRECT)

        # ============================================================
        # 检查 7: 曲率限幅 (P0-2, 借鉴 OpenPilot clip_curvature)
        # 三层曲率约束, 从物理层面限制转向:
        #   层1 - 绝对曲率限幅: |κ| ≤ κ_max (防止超出最大转向角)
        #   层2 - 速度相关曲率限幅: |κ| ≤ a_lat_max / max(v², v_min²)
        #         (防止横向加速度超限: a_lat = v²·κ)
        #   层3 - 曲率变化率限幅: |dκ/dt| ≤ rate_max · v
        #         (防止曲率突变导致车辆失控)
        # ============================================================
        curvature = steer * self.STEER_TO_CURV_SCALE
        curvature_limited = False

        # 层1: 绝对曲率限幅
        if abs(curvature) > self.MAX_CURVATURE_ABS:
            old_curvature = curvature
            curvature = float(np.clip(curvature, -self.MAX_CURVATURE_ABS, self.MAX_CURVATURE_ABS))
            steer = curvature / self.STEER_TO_CURV_SCALE
            reasons.append(f"curvature_abs_limit: κ={old_curvature:.4f} > {self.MAX_CURVATURE_ABS}")
            interventions["curvature_abs_limit"] = {
                "raw_curvature": old_curvature, "clamped_curvature": curvature,
            }
            level = max(level, InterventionLevel.CORRECT)
            curvature_limited = True

        # 层2: 速度相关曲率限幅 (横向加速度约束)
        # a_lat = v² · κ ≤ a_lat_max → κ ≤ a_lat_max / v²
        if speed > self.MIN_SPEED_FOR_CURV_LIMIT:
            kappa_speed_max = self.MAX_LAT_ACCEL / (speed * speed)
            if abs(curvature) > kappa_speed_max:
                old_curvature = curvature
                curvature = float(np.clip(curvature, -kappa_speed_max, kappa_speed_max))
                steer = curvature / self.STEER_TO_CURV_SCALE
                a_lat = speed * speed * abs(old_curvature)
                reasons.append(f"curvature_speed_limit: κ={old_curvature:.4f} > "
                              f"{kappa_speed_max:.4f} (v={speed:.1f}, a_lat={a_lat:.1f})")
                interventions["curvature_speed_limit"] = {
                    "speed": speed, "raw_curvature": old_curvature,
                    "clamped_curvature": curvature, "a_lat_est": a_lat,
                    "kappa_max": kappa_speed_max,
                }
                level = max(level, InterventionLevel.CORRECT)
                curvature_limited = True

        # 层3: 曲率变化率限幅 (防止曲率突变)
        # |dκ/dt| ≤ rate_max · v (高速时允许更快的曲率变化)
        if self.state.prev_timestamp > 0 and dt > 0:
            kappa_rate_max = self.MAX_CURVATURE_RATE * max(speed, 1.0)
            d_curvature = curvature - self.state.prev_curvature
            d_curvature_rate = abs(d_curvature) / dt
            if d_curvature_rate > kappa_rate_max:
                old_curvature = curvature
                max_delta = kappa_rate_max * dt
                d_clamped = float(np.clip(d_curvature, -max_delta, max_delta))
                curvature = self.state.prev_curvature + d_clamped
                steer = curvature / self.STEER_TO_CURV_SCALE
                reasons.append(f"curvature_rate_limit: dκ/dt={d_curvature_rate:.4f} > "
                              f"{kappa_rate_max:.4f}")
                interventions["curvature_rate_limit"] = {
                    "prev_curvature": self.state.prev_curvature,
                    "raw_curvature": old_curvature,
                    "clamped_curvature": curvature,
                    "rate": d_curvature_rate, "rate_max": kappa_rate_max,
                }
                level = max(level, InterventionLevel.CORRECT)
                curvature_limited = True

        # ============================================================
        # 最终限幅
        # ============================================================
        steer = float(np.clip(steer, -1.0, 1.0))
        throttle = float(np.clip(throttle, -1.0, 1.0))

        # ============================================================
        # 更新状态
        # ============================================================
        self.state.prev_steer = steer
        self.state.prev_throttle = throttle
        self.state.prev_speed = speed
        self.state.prev_timestamp = timestamp
        self.state.prev_curvature = steer * self.STEER_TO_CURV_SCALE  # P0-2: 记录曲率
        self.state.steer_history.append(steer)
        if len(self.state.steer_history) > 60:  # 保留最近2秒 (30Hz)
            self.state.steer_history.pop(0)

        if level >= InterventionLevel.CORRECT:
            self.state.intervention_count += 1
        if level >= InterventionLevel.EMERGENCY:
            self.state.emergency_count += 1

        # 日志
        if reasons:
            self._log.append({
                "timestamp": timestamp, "level": level.name,
                "reasons": reasons, "steer": steer, "throttle": throttle,
                "speed": speed, "slip_pred": predicted_slip,
            })

        # 最终 NaN 安全: 确保输出始终为有限值
        if not np.isfinite(steer):
            steer = self.state.prev_steer if np.isfinite(self.state.prev_steer) else 0.0
        if not np.isfinite(throttle):
            throttle = 0.0

        # 最终限幅
        steer = float(np.clip(steer, -1.0, 1.0))
        throttle = float(np.clip(throttle, -1.0, 1.0))

        return SafetyResult(
            steer=steer, throttle=throttle,
            level=level, reasons=reasons, interventions=interventions,
        )

    def get_stats(self) -> dict:
        """获取统计信息。"""
        total = max(self.state.check_count, 1)
        return {
            "total_checks": self.state.check_count,
            "interventions": self.state.intervention_count,
            "emergencies": self.state.emergency_count,
            "intervention_rate": self.state.intervention_count / total,
            "recent_log": self._log[-20:],
        }

    def reset(self):
        """重置状态 (会话切换时调用)。"""
        self.state = SafetyState()
        self._log.clear()
