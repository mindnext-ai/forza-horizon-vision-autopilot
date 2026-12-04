# -*- coding: utf-8 -*-
"""方案 D: 轨迹时序平滑与简化 MPC 后处理。

文档依据: 物理AI执行层 — 毫秒级低时延闭环控制与系统集成

工作方式:
  安全检查后的 steer/throttle → TrajectorySmoother.smooth() → 最终控制信号

包含三个子模块:
  1. KalmanFilter1D: 一维卡尔曼滤波, 消除高频噪声
  2. RateLimiter: 变化率限制器, 防止突变
  3. SimpleMPC: 简化模型预测控制, 基于速度-曲率联合约束

特点:
  - 纯 CPU 计算, <1ms 延迟
  - 不修改模型, 作为推理后处理层
  - 支持前馈补偿 (基于 slip 预测)
  - 自适应增益 (根据速度调整平滑强度)
"""

import time
from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np


class KalmanFilter1D:
    """一维卡尔曼滤波器, 用于平滑 steer/throttle 信号。

    状态模型: x[k] = x[k-1] + w,  w ~ N(0, Q)
    观测模型: z[k] = x[k] + v,    v ~ N(0, R)
    """

    def __init__(self, process_noise: float = 0.01,
                 measurement_noise: float = 0.1,
                 initial_value: float = 0.0):
        """初始化。

        Args:
            process_noise: 过程噪声 Q (越小越平滑, 但响应越慢)
            measurement_noise: 观测噪声 R (越大越不信任观测)
            initial_value: 初始状态
        """
        self.Q = process_noise
        self.R = measurement_noise
        self.x = initial_value  # 状态估计
        self.P = 1.0            # 估计协方差

    def update(self, measurement: float) -> float:
        """更新滤波器并返回平滑后的值。

        Args:
            measurement: 观测值 (原始 steer/throttle)

        Returns:
            平滑后的值
        """
        # ---- 预测步骤 ----
        # 先验协方差 = 上次后验协方差 + 过程噪声
        # 过程噪声 Q 代表模型自身的不确定性, 累加后使不确定度随时间增长
        self.P = self.P + self.Q

        # ---- 更新步骤 ----
        # 卡尔曼增益 K: 衡量对观测值的信任程度
        # K = P / (P + R), 当估计不确定度 P 大时 K→1 (更信任观测);
        # 当观测噪声 R 大时 K→0 (更信任预测), 起到平滑滤波效果
        K = self.P / (self.P + self.R)
        # 状态更新: 用观测残差 (measurement - x) 乘以增益修正估计值
        # K 大时快速跟随观测, K 小时保持平滑
        self.x = self.x + K * (measurement - self.x)
        # 后验协方差: 更新后不确定度降低, 缩减因子 (1 - K)
        self.P = (1 - K) * self.P

        return self.x

    def reset(self, value: float = 0.0):
        """重置滤波器。"""
        self.x = value
        self.P = 1.0


class RateLimiter:
    """变化率限制器, 防止控制信号突变。

    对 steer 和 throttle 分别施加:
      - 最大上升变化率
      - 最大下降变化率
      - 可选自适应: 高速时更严格
    """

    def __init__(self, max_rate_up: float = 2.0, max_rate_down: float = 2.0,
                 high_speed_factor: float = 0.5, high_speed_threshold: float = 80.0):
        """初始化。

        Args:
            max_rate_up: 最大上升变化率 (per second)
            max_rate_down: 最大下降变化率 (per second, 正数)
            high_speed_factor: 高速时的变化率缩减因子
            high_speed_threshold: 高速阈值 (m/s)
        """
        self.max_rate_up = max_rate_up
        self.max_rate_down = max_rate_down
        self.high_speed_factor = high_speed_factor
        self.high_speed_threshold = high_speed_threshold
        self._prev_value = 0.0
        self._prev_time = 0.0

    def limit(self, value: float, speed: float = 0.0,
              timestamp: Optional[float] = None) -> float:
        """施加变化率限制。

        Args:
            value: 目标值
            speed: 当前速度 (m/s), 用于自适应
            timestamp: 时间戳

        Returns:
            限制后的值
        """
        if timestamp is None:
            timestamp = time.time()

        if self._prev_time == 0.0:
            self._prev_time = timestamp
            self._prev_value = value
            return value

        dt = max(timestamp - self._prev_time, 1e-6)

        # 高速时缩减变化率
        speed_factor = 1.0
        if speed > self.high_speed_threshold:
            speed_factor = self.high_speed_factor

        delta = value - self._prev_value
        rate = delta / dt

        max_up = self.max_rate_up * speed_factor
        max_down = self.max_rate_down * speed_factor

        if rate > max_up:
            value = self._prev_value + max_up * dt
        elif rate < -max_down:
            value = self._prev_value - max_down * dt

        self._prev_value = value
        self._prev_time = timestamp
        return value

    def reset(self, value: float = 0.0):
        """重置限制器。"""
        self._prev_value = value
        self._prev_time = 0.0


class SimpleMPC:
    """简化模型预测控制 (MPC)。

    基于简化的车辆动力学模型, 对 steer 和 throttle 做联合优化:
      - 速度-曲率约束: 弯道自动减速
      - g-g 图横纵向耦合 (P1-4): 摩擦圆约束, 弯道限制油门
      - slip 前馈补偿: 预测打滑时提前修正转向
      - 航点跟踪: 根据航点横向偏差微调转向

    非完整 MPC 求解器, 而是基于规则的近似, 延迟 <1ms。
    """

    # 车辆动力学参数 (Forza 通用估算)
    WHEELBASE = 2.5          # 轴距 (m)
    MAX_LATERAL_ACCEL = 8.0  # 最大横向加速度 (m/s²), 约 0.8g
    GRAVITY = 9.81

    # P1-4: g-g 图 (摩擦圆) 参数
    MAX_TOTAL_ACCEL = 8.0    # 摩擦圆半径 (m/s²), 总加速度上限
    MAX_LONG_ACCEL = 10.0    # 最大纵向加速度 (m/s²), 满油门时

    # 速度-曲率关系: v_max = sqrt(a_lat_max / kappa)
    # kappa = |steer| / wheelbase (简化自行车模型)

    def __init__(self, wheelbase: float = 2.5,
                 max_lateral_accel: float = 8.0,
                 slip_compensation_gain: float = 0.3,
                 wp_tracking_gain: float = 0.5,
                 enable_gg_diagram: bool = True,
                 max_total_accel: float = 8.0,
                 max_long_accel: float = 10.0):
        """初始化 MPC。

        Args:
            wheelbase: 轴距 (m)
            max_lateral_accel: 最大横向加速度 (m/s²)
            slip_compensation_gain: slip 前馈补偿增益
            wp_tracking_gain: 航点跟踪增益
            enable_gg_diagram: 是否启用 g-g 图横纵向耦合约束 (P1-4)
            max_total_accel: 摩擦圆半径 (m/s²), 总加速度上限
            max_long_accel: 最大纵向加速度 (m/s²), 满油门时
        """
        self.wheelbase = wheelbase
        self.max_lateral_accel = max_lateral_accel
        self.slip_gain = slip_compensation_gain
        self.wp_gain = wp_tracking_gain
        self.enable_gg_diagram = enable_gg_diagram
        self.max_total_accel = max_total_accel
        self.max_long_accel = max_long_accel

    def compute_speed_limit(self, steer: float, speed: float) -> float:
        """基于曲率计算最大安全速度。

        自行车模型: kappa = steer / wheelbase
        约束: v² * kappa <= a_lat_max
        → v_max = sqrt(a_lat_max / kappa)  (kappa > 0 时)

        Args:
            steer: 转向角 (-1 ~ 1)
            speed: 当前速度 (m/s)

        Returns:
            最大安全速度 (m/s)
        """
        kappa = abs(steer) / self.wheelbase
        if kappa < 1e-4:
            return 999.0  # 直道不限速
        v_max = np.sqrt(self.max_lateral_accel / kappa)
        return float(v_max)

    def compute_gg_limit(self, steer: float, speed: float,
                         throttle: float) -> Tuple[float, float, float]:
        """P1-4: 基于 g-g 图 (摩擦圆) 计算纵向加速度限制。

        摩擦圆约束: a_lat² + a_long² ≤ g_max²
        → a_long_max = sqrt(max(0, g_max² - a_lat²))

        当横向加速度 (弯道) 占用大量抓地力时, 纵向可用加速度减少,
        迫使车辆在弯道中减速, 防止超出轮胎总抓地力极限。

        Args:
            steer: 转向角 (-1 ~ 1)
            speed: 当前速度 (m/s)
            throttle: 当前油门 (-1 ~ 1)

        Returns:
            (a_lat, a_long_max, throttle_scaled): 横向加速度, 纵向加速度上限, 缩放后的油门
        """
        # 计算当前横向加速度: a_lat = v² · κ
        kappa = abs(steer) / self.wheelbase
        a_lat = speed * speed * kappa

        # 计算纵向可用加速度 (摩擦圆)
        g_max_sq = self.max_total_accel * self.max_total_accel
        a_long_max_sq = max(0.0, g_max_sq - a_lat * a_lat)
        a_long_max = float(np.sqrt(a_long_max_sq))

        # 估算请求的纵向加速度: a_long_req = throttle · max_long_accel
        # 仅对正向油门 (加速) 限制, 制动 (负油门) 不受限
        if throttle > 0:
            a_long_req = throttle * self.max_long_accel
            if a_long_req > a_long_max and a_long_req > 0:
                # 缩放油门到可用纵向加速度
                throttle_scaled = a_long_max / self.max_long_accel
                throttle_scaled = max(throttle_scaled, 0.0)  # 不允许负值
            else:
                throttle_scaled = throttle
        else:
            throttle_scaled = throttle  # 制动不受 g-g 限制

        return a_lat, a_long_max, throttle_scaled

    def apply(self, steer: float, throttle: float,
              speed: float, slip_front: float = 0.0, slip_rear: float = 0.0,
              wp_lateral: float = 0.0) -> Tuple[float, float]:
        """应用 MPC 约束。

        Args:
            steer: 安全检查后的转向 (-1 ~ 1)
            throttle: 安全检查后的油门 (-1 ~ 1)
            speed: 当前速度 (m/s)
            slip_front: 前轮滑移率
            slip_rear: 后轮滑移率
            wp_lateral: 最近航点的横向偏差 (归一化)

        Returns:
            (修正后的 steer, 修正后的 throttle)
        """
        # ---- 1. 速度-曲率约束: 弯道自动减速 ----
        # 基于自行车模型计算当前转向角对应的最大安全速度 (v²·κ ≤ a_lat_max)
        # 弯道曲率越大 (steer 越大), 允许速度越低, 防止离心力导致侧滑
        v_max = self.compute_speed_limit(steer, speed)
        if speed > v_max:
            # 超速: 减少油门, 超速量越大制动越强 (线性比例制动)
            overSpeed = speed - v_max
            # 超速越多, 制动越强, 上限为满制动 0.5
            brake_strength = min(overSpeed / 10.0, 1.0)
            throttle = min(throttle, -brake_strength * 0.5)

        # ---- 1.5 g-g 图横纵向耦合约束 (P1-4) ----
        # 摩擦圆: a_lat² + a_long² ≤ g_max²
        # 弯道中横向加速度占用抓地力, 纵向可用加速度减少
        # 限制油门使总加速度不超过摩擦圆极限
        if self.enable_gg_diagram:
            a_lat, a_long_max, throttle_scaled = self.compute_gg_limit(
                steer, speed, throttle,
            )
            throttle = throttle_scaled

        # ---- 2. slip 前馈补偿 ----
        # 根据打滑类型施加不同的修正策略, 在失控发生前主动补偿:
        # 后轮打滑时, 稍微反打方向盘 (甩尾修正)
        # 前轮打滑时, 减少转向 (推头修正)
        if slip_rear > 0.5:
            # 甩尾 (后轮失去抓地力, 车尾外甩): 反打方向抵消旋转
            # compensation 与转向同号, 减去后产生反向修正
            compensation = self.slip_gain * min(slip_rear, 2.0) * np.sign(steer)
            steer = steer - compensation * 0.3  # 轻微反打, 0.3 为补偿强度系数
        elif slip_front > 0.5:
            # 推头 (前轮失去抓地力, 转向不足): 减小转向角让前轮恢复抓地
            steer = steer * (1.0 - self.slip_gain * min(slip_front / 3.0, 0.5))

        # ---- 3. 航点跟踪微调 ----
        # 当车辆偏离规划航点时, 施加微小转向修正使其回归轨迹
        # 仅在横向偏差较大 (>0.05) 时介入, 避免高频抖动
        if abs(wp_lateral) > 0.05:
            # 横向偏差大时, 微调转向
            # correction 与偏差同号, 将车辆拉回航点连线
            correction = self.wp_gain * wp_lateral
            steer = steer + correction * 0.1  # 轻微修正, 0.1 为修正强度系数

        # ---- 限幅 ----
        steer = float(np.clip(steer, -1.0, 1.0))
        throttle = float(np.clip(throttle, -1.0, 1.0))

        return steer, throttle


@dataclass
class SmootherConfig:
    """平滑器配置。"""
    # 卡尔曼滤波参数
    steer_process_noise: float = 0.005
    steer_measurement_noise: float = 0.05
    throttle_process_noise: float = 0.01
    throttle_measurement_noise: float = 0.1

    # 变化率限制
    steer_max_rate: float = 3.0      # 最大转向变化率 (1/s)
    throttle_max_rate: float = 5.0   # 最大油门变化率 (1/s)
    high_speed_steer_factor: float = 0.6  # 高速时转向变化率缩减
    high_speed_threshold: float = 80.0    # 高速阈值 (m/s)

    # MPC 参数
    enable_mpc: bool = True
    wheelbase: float = 2.5
    max_lateral_accel: float = 8.0
    slip_compensation_gain: float = 0.3
    wp_tracking_gain: float = 0.5

    # P1-4: g-g 图参数
    enable_gg_diagram: bool = True       # 启用横纵向耦合约束
    max_total_accel: float = 8.0         # 摩擦圆半径 (m/s²)
    max_long_accel: float = 10.0         # 最大纵向加速度 (m/s²)

    # 自适应平滑
    adaptive: bool = True  # 根据速度自适应调整平滑强度


class TrajectorySmoother:
    """轨迹时序平滑器: 卡尔曼滤波 + 变化率限制 + 简化MPC。

    处理流水线:
      输入 → 卡尔曼滤波 → 变化率限制 → MPC约束 → 输出

    用法:
        smoother = TrajectorySmoother()
        steer, throttle = smoother.smooth(raw_steer, raw_throttle, speed, ...)
    """

    def __init__(self, config: Optional[SmootherConfig] = None):
        """初始化平滑器。

        Args:
            config: 配置, 默认使用 SmootherConfig()
        """
        cfg = config or SmootherConfig()

        # 卡尔曼滤波器
        self.steer_kf = KalmanFilter1D(
            process_noise=cfg.steer_process_noise,
            measurement_noise=cfg.steer_measurement_noise,
        )
        self.throttle_kf = KalmanFilter1D(
            process_noise=cfg.throttle_process_noise,
            measurement_noise=cfg.throttle_measurement_noise,
        )

        # 变化率限制器
        self.steer_rl = RateLimiter(
            max_rate_up=cfg.steer_max_rate,
            max_rate_down=cfg.steer_max_rate,
            high_speed_factor=cfg.high_speed_steer_factor,
            high_speed_threshold=cfg.high_speed_threshold,
        )
        self.throttle_rl = RateLimiter(
            max_rate_up=cfg.throttle_max_rate,
            max_rate_down=cfg.throttle_max_rate,
        )

        # MPC
        self.mpc = SimpleMPC(
            wheelbase=cfg.wheelbase,
            max_lateral_accel=cfg.max_lateral_accel,
            slip_compensation_gain=cfg.slip_compensation_gain,
            wp_tracking_gain=cfg.wp_tracking_gain,
            enable_gg_diagram=cfg.enable_gg_diagram,
            max_total_accel=cfg.max_total_accel,
            max_long_accel=cfg.max_long_accel,
        ) if cfg.enable_mpc else None

        self.cfg = cfg
        self._prev_speed = 0.0

    def smooth(self, steer: float, throttle: float,
               speed: float = 0.0,
               slip_front: float = 0.0, slip_rear: float = 0.0,
               wp_lateral: float = 0.0,
               timestamp: Optional[float] = None) -> Tuple[float, float]:
        """平滑控制信号。

        流水线: 卡尔曼滤波 → 变化率限制 → MPC约束

        Args:
            steer: 原始转向 (-1 ~ 1)
            throttle: 原始油门 (-1 ~ 1)
            speed: 当前速度 (m/s)
            slip_front: 前轮滑移率
            slip_rear: 后轮滑移率
            wp_lateral: 航点横向偏差 (归一化)
            timestamp: 时间戳

        Returns:
            (平滑后的 steer, 平滑后的 throttle)
        """
        if timestamp is None:
            timestamp = time.time()

        # NaN/Inf 安全: 非有限值替换为 0, 防止 NaN 传播到控制输出
        if not np.isfinite(steer):
            steer = 0.0
        if not np.isfinite(throttle):
            throttle = 0.0
        if not np.isfinite(speed):
            speed = 0.0
        if not np.isfinite(slip_front):
            slip_front = 0.0
        if not np.isfinite(slip_rear):
            slip_rear = 0.0
        if not np.isfinite(wp_lateral):
            wp_lateral = 0.0

        # ---- Step 1: 自适应平滑强度 ----
        if self.cfg.adaptive:
            # 高速时增强平滑 (增大测量噪声)
            speed_factor = min(speed / 100.0, 1.0)
            self.steer_kf.R = 0.05 + 0.15 * speed_factor
            self.throttle_kf.R = 0.1 + 0.2 * speed_factor

        # ---- Step 2: 卡尔曼滤波 ----
        steer_smoothed = self.steer_kf.update(steer)
        throttle_smoothed = self.throttle_kf.update(throttle)

        # ---- Step 3: 变化率限制 ----
        steer_limited = self.steer_rl.limit(steer_smoothed, speed, timestamp)
        throttle_limited = self.throttle_rl.limit(throttle_smoothed, speed, timestamp)

        # ---- Step 4: MPC 约束 ----
        if self.mpc is not None:
            steer_final, throttle_final = self.mpc.apply(
                steer_limited, throttle_limited,
                speed, slip_front, slip_rear, wp_lateral,
            )
        else:
            steer_final = steer_limited
            throttle_final = throttle_limited

        self._prev_speed = speed

        # 最终 NaN 安全 + 限幅
        if not np.isfinite(steer_final):
            steer_final = 0.0
        if not np.isfinite(throttle_final):
            throttle_final = 0.0
        steer_final = float(np.clip(steer_final, -1.0, 1.0))
        throttle_final = float(np.clip(throttle_final, -1.0, 1.0))

        return steer_final, throttle_final

    def reset(self):
        """重置所有滤波器状态。"""
        self.steer_kf.reset()
        self.throttle_kf.reset()
        self.steer_rl.reset()
        self.throttle_rl.reset()
        self._prev_speed = 0.0

    def get_latency_estimate(self) -> float:
        """估算处理延迟 (ms)。"""
        # 卡尔曼: ~0.01ms
        # 变化率: ~0.01ms
        # MPC: ~0.05ms
        return 0.1
