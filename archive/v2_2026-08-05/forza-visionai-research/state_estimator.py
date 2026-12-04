# -*- coding: utf-8 -*-
"""P1-5: 卡尔曼滤波状态估计器 — 融合遥测数据平滑。

借鉴 OpenPilot PoseKalman 的传感器融合 + 偏差估计理念,
为 Forza Horizon 4 遥测数据提供平滑的车辆状态估计。

OpenPilot 的 PoseKalman 使用 18 状态 EKF (含姿态/速度/角速度/偏差),
通过 sympy 符号代码生成实现高效率。本项目简化为多维线性卡尔曼滤波,
聚焦于控制所需的核心物理量:

  1. 速度估计 (3 状态 KF):
     状态: [speed, longitudinal_accel, speed_bias]
     观测: [speed_measured, accel_measured] (加速度可选)
     - 融合速度测量与加速度积分, 提高跟踪响应
     - 偏差估计自动补偿速度传感器系统误差

  2. 偏航率估计 (2 状态 KF):
     状态: [yaw_rate, yaw_rate_bias]
     观测: [yaw_rate_measured]
     - 平滑偏航率, 消除高频抖动
     - 偏差估计补偿陀螺仪漂移

  3. 滑移率平滑 (1 状态 KF × 4):
     状态: [slip_ratio]
     观测: [slip_measured]
     - 简单卡尔曼滤波 + 异常值拒绝
     - 分别处理四个车轮的滑移率

特点:
  - 纯 numpy 实现, 无外部依赖 (不需要 sympy/rednose)
  - <0.1ms 延迟 (3 个小矩阵运算)
  - 异常值检测: Mahalanobis 距离 > 阈值时拒绝观测
  - 数值安全: NaN/Inf 检测, 异常时回退到原始观测
  - 完全向后兼容: 默认可禁用, 不影响现有流程
  - 不影响数据采集和训练: 仅用于推理管道
"""

from dataclasses import dataclass, field
from typing import Optional, Dict, Any, Tuple

import numpy as np


# ============================================================
# 速度卡尔曼滤波器 (3 状态)
# ============================================================

class SpeedKalmanFilter:
    """3 状态卡尔曼滤波器: 速度 + 加速度 + 偏差。

    状态模型 (常加速度):
        v[k]      = v[k-1] + a[k-1] * dt
        a[k]      = a[k-1]
        v_bias[k] = v_bias[k-1]

    观测模型:
        v_obs = v + v_bias
        a_obs = a                 (加速度可用时)

    用法:
        kf = SpeedKalmanFilter()
        kf.predict(dt)
        kf.update(speed_measured=50.0, accel_measured=2.0)
        smoothed_speed = kf.get_speed()
    """

    def __init__(self, process_noise_v: float = 0.5,
                 process_noise_a: float = 2.0,
                 process_noise_vb: float = 0.001,
                 meas_noise_v: float = 2.0,
                 meas_noise_a: float = 5.0):
        """初始化速度 KF。

        Args:
            process_noise_v: 速度过程噪声 (m/s)²
            process_noise_a: 加速度过程噪声 (m/s²)²
            process_noise_vb: 偏差过程噪声 (m/s)², 越小偏差变化越慢
            meas_noise_v: 速度观测噪声 (m/s)²
            meas_noise_a: 加速度观测噪声 (m/s²)²
        """
        # 状态向量: [v, a, v_bias]
        self.x = np.zeros(3)
        self._initialized = False

        # 协方差矩阵
        self.P = np.diag([10.0, 10.0, 1.0])

        # 过程噪声
        self.Q_base = np.diag([
            process_noise_v ** 2,
            process_noise_a ** 2,
            process_noise_vb ** 2,
        ])

        # 观测噪声
        self.R_v = meas_noise_v ** 2
        self.R_a = meas_noise_a ** 2

        self._dt = 0.0

    def initialize(self, speed: float, accel: float = 0.0):
        """用首次测量值初始化状态。"""
        self.x = np.array([speed, accel, 0.0])
        self.P = np.diag([10.0, 10.0, 1.0])
        self._initialized = True

    def predict(self, dt: float):
        """预测步骤。

        Args:
            dt: 时间步长 (秒)
        """
        if not self._initialized or dt <= 0:
            self._dt = dt
            return

        self._dt = dt

        # 状态转移矩阵
        F = np.array([
            [1.0, dt,  0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ])

        # 状态预测
        self.x = F @ self.x

        # 协方差预测: P = F P F^T + Q
        # Q 随 dt 缩放 (离散化过程噪声)
        Q = self.Q_base * dt
        self.P = F @ self.P @ F.T + Q

    def update(self, speed_measured: float,
               accel_measured: Optional[float] = None,
               outlier_threshold: float = 5.0) -> bool:
        """更新步骤。

        Args:
            speed_measured: 速度观测值 (m/s)
            accel_measured: 加速度观测值 (m/s²), None 时不融合加速度
            outlier_threshold: 异常值拒绝阈值 (Mahalanobis 距离的标准差倍数)

        Returns:
            True 表示观测被接受, False 表示被拒绝 (异常值)
        """
        if not self._initialized:
            if not np.isfinite(speed_measured):
                return False  # 首次观测无效, 等待下次
            self.initialize(speed_measured, accel_measured or 0.0)
            return True

        # 拒绝非有限值 (NaN/Inf)
        if not np.isfinite(speed_measured):
            return False
        if accel_measured is not None and not np.isfinite(accel_measured):
            accel_measured = None  # 丢弃加速度, 仅用速度

        if accel_measured is not None:
            # 双观测: [v_obs, a_obs]
            H = np.array([
                [1.0, 0.0, 1.0],
                [0.0, 1.0, 0.0],
            ])
            z = np.array([speed_measured, accel_measured])
            R = np.diag([self.R_v, self.R_a])
        else:
            # 单观测: [v_obs]
            H = np.array([[1.0, 0.0, 1.0]])
            z = np.array([speed_measured])
            R = np.array([[self.R_v]])

        # 新息 (残差)
        y = z - H @ self.x

        # 新息协方差
        S = H @ self.P @ H.T + R

        # 异常值检测 (Mahalanobis 距离)
        try:
            if len(z) == 1:
                maha_dist = abs(y[0]) / np.sqrt(S[0, 0])
            else:
                S_inv = np.linalg.inv(S)
                maha_dist = float(np.sqrt(y @ S_inv @ y))
        except (np.linalg.LinAlgError, FloatingPointError):
            maha_dist = 0.0  # 计算失败时不拒绝

        if maha_dist > outlier_threshold:
            return False  # 拒绝异常观测

        # 卡尔曼增益
        try:
            S_inv = np.linalg.inv(S)
        except np.linalg.LinAlgError:
            return False  # 矩阵奇异, 跳过更新

        K = self.P @ H.T @ S_inv

        # 状态更新
        self.x = self.x + K @ y

        # 协方差更新 (Joseph 形式, 数值更稳定)
        I = np.eye(3)
        self.P = (I - K @ H) @ self.P @ (I - K @ H).T + K @ R @ K.T

        return True

    def get_speed(self) -> float:
        """返回平滑后的速度。"""
        return float(self.x[0])

    def get_accel(self) -> float:
        """返回平滑后的纵向加速度。"""
        return float(self.x[1])

    def get_speed_bias(self) -> float:
        """返回估计的速度偏差。"""
        return float(self.x[2])

    def reset(self):
        """重置滤波器。"""
        self.x = np.zeros(3)
        self.P = np.diag([10.0, 10.0, 1.0])
        self._initialized = False
        self._dt = 0.0


# ============================================================
# 偏航率卡尔曼滤波器 (2 状态)
# ============================================================

class YawRateKalmanFilter:
    """2 状态卡尔曼滤波器: 偏航率 + 偏差。

    状态模型 (常速率):
        ω[k]      = ω[k-1]
        ω_bias[k] = ω_bias[k-1]

    观测模型:
        ω_obs = ω + ω_bias
    """

    def __init__(self, process_noise_w: float = 0.05,
                 process_noise_wb: float = 0.001,
                 meas_noise_w: float = 0.1):
        """初始化偏航率 KF。

        Args:
            process_noise_w: 偏航率过程噪声 (rad/s)²
            process_noise_wb: 偏差过程噪声 (rad/s)²
            meas_noise_w: 偏航率观测噪声 (rad/s)²
        """
        self.x = np.zeros(2)
        self._initialized = False
        self.P = np.diag([1.0, 0.5])

        self.Q_base = np.diag([
            process_noise_w ** 2,
            process_noise_wb ** 2,
        ])
        self.R_w = meas_noise_w ** 2

    def initialize(self, yaw_rate: float):
        """用首次测量值初始化。"""
        self.x = np.array([yaw_rate, 0.0])
        self.P = np.diag([1.0, 0.5])
        self._initialized = True

    def predict(self, dt: float):
        """预测步骤。"""
        if not self._initialized or dt <= 0:
            return

        # 常速率模型: F = I
        Q = self.Q_base * dt
        self.P = self.P + Q

    def update(self, yaw_rate_measured: float,
               outlier_threshold: float = 5.0) -> bool:
        """更新步骤。

        Args:
            yaw_rate_measured: 偏航率观测值 (rad/s)
            outlier_threshold: 异常值拒绝阈值

        Returns:
            True 表示观测被接受
        """
        if not self._initialized:
            if not np.isfinite(yaw_rate_measured):
                return False
            self.initialize(yaw_rate_measured)
            return True

        # 拒绝非有限值
        if not np.isfinite(yaw_rate_measured):
            return False

        H = np.array([[1.0, 1.0]])
        z = np.array([yaw_rate_measured])
        R = np.array([[self.R_w]])

        y = z - H @ self.x
        S = H @ self.P @ H.T + R

        # 异常值检测
        try:
            maha_dist = abs(y[0]) / np.sqrt(S[0, 0])
        except (ZeroDivisionError, FloatingPointError):
            maha_dist = 0.0

        if maha_dist > outlier_threshold:
            return False

        try:
            S_inv = np.linalg.inv(S)
        except np.linalg.LinAlgError:
            return False

        K = self.P @ H.T @ S_inv
        self.x = self.x + K @ y

        I = np.eye(2)
        self.P = (I - K @ H) @ self.P @ (I - K @ H).T + K @ R @ K.T

        return True

    def get_yaw_rate(self) -> float:
        """返回平滑后的偏航率。"""
        return float(self.x[0])

    def get_bias(self) -> float:
        """返回估计的偏差。"""
        return float(self.x[1])

    def reset(self):
        """重置滤波器。"""
        self.x = np.zeros(2)
        self.P = np.diag([1.0, 0.5])
        self._initialized = False


# ============================================================
# 滑移率平滑器 (1 状态 + 异常值拒绝)
# ============================================================

class SlipSmoother:
    """1 状态卡尔曼滤波器: 滑移率平滑。

    带异常值拒绝, 防止 FH4 遥测中的尖峰/毛刺影响控制。
    """

    def __init__(self, process_noise: float = 0.1,
                 meas_noise: float = 0.5,
                 outlier_threshold: float = 4.0):
        """初始化滑移率平滑器。

        Args:
            process_noise: 过程噪声
            meas_noise: 观测噪声
            outlier_threshold: 异常值拒绝阈值 (标准差倍数)
        """
        self.x = 0.0
        self.P = 5.0
        self.Q = process_noise ** 2
        self.R = meas_noise ** 2
        self.outlier_threshold = outlier_threshold
        self._initialized = False

    def update(self, slip_measured: float, dt: float = 0.033) -> float:
        """更新并返回平滑后的滑移率。

        Args:
            slip_measured: 滑移率观测值
            dt: 时间步长 (秒)

        Returns:
            平滑后的滑移率
        """
        if not self._initialized:
            if not np.isfinite(slip_measured):
                return float(self.x)
            self.x = slip_measured
            self.P = 5.0
            self._initialized = True
            return float(self.x)

        # 拒绝非有限值
        if not np.isfinite(slip_measured):
            return float(self.x)  # 返回上一次估计

        # 预测
        self.P = self.P + self.Q * dt

        # 新息
        y = slip_measured - self.x
        S = self.P + self.R

        # 异常值检测
        if S > 0:
            maha_dist = abs(y) / np.sqrt(S)
            if maha_dist > self.outlier_threshold:
                return float(self.x)  # 拒绝观测, 返回预测值

        # 更新
        K = self.P / S
        self.x = self.x + K * y
        self.P = (1.0 - K) * self.P

        return float(self.x)

    def reset(self):
        """重置平滑器。"""
        self.x = 0.0
        self.P = 5.0
        self._initialized = False


# ============================================================
# 配置
# ============================================================

@dataclass
class StateEstimatorConfig:
    """状态估计器配置。"""
    # 是否启用
    enabled: bool = True

    # 速度 KF 参数
    enable_speed_filter: bool = True
    speed_process_noise: float = 0.5      # 速度过程噪声 (m/s)
    accel_process_noise: float = 2.0      # 加速度过程噪声 (m/s²)
    speed_bias_process_noise: float = 0.001  # 偏差过程噪声
    speed_meas_noise: float = 2.0         # 速度观测噪声 (m/s)
    accel_meas_noise: float = 5.0         # 加速度观测噪声 (m/s²)

    # 偏航率 KF 参数
    enable_yaw_rate_filter: bool = True
    yaw_rate_process_noise: float = 0.05  # 偏航率过程噪声 (rad/s)
    yaw_rate_bias_process_noise: float = 0.001
    yaw_rate_meas_noise: float = 0.1      # 偏航率观测噪声 (rad/s)

    # 滑移率平滑参数
    enable_slip_filter: bool = True
    slip_process_noise: float = 0.1
    slip_meas_noise: float = 0.5
    slip_outlier_threshold: float = 4.0   # 异常值拒绝阈值 (σ)

    # 通用
    outlier_threshold: float = 5.0        # 速度/偏航率异常值拒绝阈值 (σ)
    max_dt: float = 0.2                   # 最大 dt (秒), 超过则跳过预测 (防止暂停后跳变)


# ============================================================
# 主类: 状态估计器
# ============================================================

class StateEstimator:
    """融合 FH4 遥测数据, 提供平滑的车辆状态估计。

    借鉴 OpenPilot PoseKalman 的设计理念, 简化为多维线性卡尔曼滤波。
    仅用于推理管道, 不影响数据采集 (collect_data.py) 和训练 (train_v2.py)。

    用法:
        estimator = StateEstimator()

        # 在推理循环中:
        smoothed_state = estimator.update(state_dict, timestamp)
        # smoothed_state 包含平滑后的 speed, yaw_rate, slip 等

    数据流:
        原始 state_dict (含 speed, slip, yaw_rate 等)
            ↓
        StateEstimator.update()
            ↓ 速度 KF + 偏航率 KF + 滑移率 KF
        平滑 state_dict (同结构, 值已平滑)
    """

    def __init__(self, config: Optional[StateEstimatorConfig] = None):
        """初始化状态估计器。

        Args:
            config: 配置, 默认 StateEstimatorConfig()
        """
        self.cfg = config or StateEstimatorConfig()

        # 全局启用/禁用
        globally_enabled = self.cfg.enabled

        # 速度 KF
        self.speed_kf = SpeedKalmanFilter(
            process_noise_v=self.cfg.speed_process_noise,
            process_noise_a=self.cfg.accel_process_noise,
            process_noise_vb=self.cfg.speed_bias_process_noise,
            meas_noise_v=self.cfg.speed_meas_noise,
            meas_noise_a=self.cfg.accel_meas_noise,
        ) if (globally_enabled and self.cfg.enable_speed_filter) else None

        # 偏航率 KF
        self.yaw_rate_kf = YawRateKalmanFilter(
            process_noise_w=self.cfg.yaw_rate_process_noise,
            process_noise_wb=self.cfg.yaw_rate_bias_process_noise,
            meas_noise_w=self.cfg.yaw_rate_meas_noise,
        ) if (globally_enabled and self.cfg.enable_yaw_rate_filter) else None

        # 滑移率平滑器 (4 个车轮)
        if globally_enabled and self.cfg.enable_slip_filter:
            self.slip_smoothers = {
                "slip_fl": SlipSmoother(
                    process_noise=self.cfg.slip_process_noise,
                    meas_noise=self.cfg.slip_meas_noise,
                    outlier_threshold=self.cfg.slip_outlier_threshold,
                ),
                "slip_fr": SlipSmoother(
                    process_noise=self.cfg.slip_process_noise,
                    meas_noise=self.cfg.slip_meas_noise,
                    outlier_threshold=self.cfg.slip_outlier_threshold,
                ),
                "slip_rl": SlipSmoother(
                    process_noise=self.cfg.slip_process_noise,
                    meas_noise=self.cfg.slip_meas_noise,
                    outlier_threshold=self.cfg.slip_outlier_threshold,
                ),
                "slip_rr": SlipSmoother(
                    process_noise=self.cfg.slip_process_noise,
                    meas_noise=self.cfg.slip_meas_noise,
                    outlier_threshold=self.cfg.slip_outlier_threshold,
                ),
            }
        else:
            self.slip_smoothers = {}

        self._prev_timestamp = 0.0
        self._call_count = 0
        self._outlier_rejected = 0

    def update(self, state_dict: dict,
               timestamp: Optional[float] = None) -> dict:
        """更新状态估计并返回平滑后的 state_dict。

        不会修改原始 state_dict, 返回一个新的浅拷贝。

        Args:
            state_dict: 原始状态字典, 可能包含:
                - "speed": 速度 (m/s) — 必须存在
                - "yaw_rate": 偏航率 (rad/s) — 可选
                - "a_long": 纵向加速度 (m/s²) — 可选
                - "slip_front": 前轮平均滑移率 — 可选
                - "slip_rear": 后轮平均滑移率 — 可选
                - "slip_fl", "slip_fr", "slip_rl", "slip_rr": 四轮滑移率 — 可选
                - 其他字段原样保留
            timestamp: 时间戳 (秒), None 时使用 time.time()

        Returns:
            新的 state_dict, 结构与输入相同, 但 speed/yaw_rate/slip 已平滑
        """
        import time as _time
        if timestamp is None:
            timestamp = _time.time()

        self._call_count += 1

        # 浅拷贝, 不修改原始字典
        smoothed = dict(state_dict)

        # 计算 dt
        dt = 0.0
        if self._prev_timestamp > 0:
            dt = timestamp - self._prev_timestamp
            # 防止暂停后大跳变
            if dt > self.cfg.max_dt:
                dt = 0.0
            elif dt < 0:
                dt = 0.0
        self._prev_timestamp = timestamp

        # ---- 速度平滑 ----
        if self.speed_kf is not None and "speed" in state_dict:
            raw_speed = float(state_dict["speed"])

            # 预测
            self.speed_kf.predict(dt)

            # 更新
            accel = None
            if "a_long" in state_dict:
                accel = float(state_dict["a_long"])
            elif "accel_long" in state_dict:
                accel = float(state_dict["accel_long"])

            accepted = self.speed_kf.update(
                raw_speed, accel,
                outlier_threshold=self.cfg.outlier_threshold,
            )

            if not accepted:
                self._outlier_rejected += 1
                # 观测被拒绝 (异常值/NaN), 使用上一次估计
                if self.speed_kf._initialized:
                    prev_speed = self.speed_kf.get_speed()
                    if np.isfinite(prev_speed) and prev_speed >= 0:
                        smoothed["speed"] = prev_speed
            else:
                smoothed_speed = self.speed_kf.get_speed()
                if np.isfinite(smoothed_speed) and smoothed_speed >= 0:
                    smoothed["speed"] = smoothed_speed

            # 也提供平滑后的加速度
            if accel is not None and self.speed_kf._initialized:
                smoothed_a = self.speed_kf.get_accel()
                if np.isfinite(smoothed_a):
                    if "a_long" in state_dict:
                        smoothed["a_long"] = smoothed_a
                    elif "accel_long" in state_dict:
                        smoothed["accel_long"] = smoothed_a

        # ---- 偏航率平滑 ----
        if self.yaw_rate_kf is not None and "yaw_rate" in state_dict:
            raw_yaw_rate = float(state_dict["yaw_rate"])

            self.yaw_rate_kf.predict(dt)
            accepted = self.yaw_rate_kf.update(
                raw_yaw_rate,
                outlier_threshold=self.cfg.outlier_threshold,
            )

            if not accepted:
                self._outlier_rejected += 1
                # 使用上一次估计
                if self.yaw_rate_kf._initialized:
                    prev_yaw_rate = self.yaw_rate_kf.get_yaw_rate()
                    if np.isfinite(prev_yaw_rate):
                        smoothed["yaw_rate"] = prev_yaw_rate
            else:
                smoothed_yaw_rate = self.yaw_rate_kf.get_yaw_rate()
                if np.isfinite(smoothed_yaw_rate):
                    smoothed["yaw_rate"] = smoothed_yaw_rate

        # ---- 滑移率平滑 ----
        # 支持两种格式: 四轮独立 (slip_fl 等) 或前后轴平均 (slip_front, slip_rear)
        slip_key_map = {
            "slip_fl": "slip_fl",
            "slip_fr": "slip_fr",
            "slip_rl": "slip_rl",
            "slip_rr": "slip_rr",
        }

        for state_key, smoother_key in slip_key_map.items():
            if state_key in state_dict and smoother_key in self.slip_smoothers:
                raw_slip = float(state_dict[state_key])
                smoothed_slip = self.slip_smoothers[smoother_key].update(raw_slip, dt)
                if np.isfinite(smoothed_slip):
                    smoothed[state_key] = smoothed_slip

        # 前后轴平均滑移率 (兼容现有 state_dict 格式)
        # 如果 state_dict 用 slip_front / slip_rear 而非四轮独立值,
        # 用 slip_fl smoother 处理 slip_front, slip_rl smoother 处理 slip_rear
        if "slip_front" in state_dict and "slip_fl" not in state_dict:
            if "slip_fl" in self.slip_smoothers:
                raw_slip = float(state_dict["slip_front"])
                smoothed_slip = self.slip_smoothers["slip_fl"].update(raw_slip, dt)
                if np.isfinite(smoothed_slip):
                    smoothed["slip_front"] = smoothed_slip

        if "slip_rear" in state_dict and "slip_rl" not in state_dict:
            if "slip_rl" in self.slip_smoothers:
                raw_slip = float(state_dict["slip_rear"])
                smoothed_slip = self.slip_smoothers["slip_rl"].update(raw_slip, dt)
                if np.isfinite(smoothed_slip):
                    smoothed["slip_rear"] = smoothed_slip

        # ---- 默认值回退 ----
        # 确保关键字段始终存在, 即使输入 state_dict 缺少它们
        if "speed" not in smoothed:
            if self.speed_kf is not None and self.speed_kf._initialized:
                est_speed = self.speed_kf.get_speed()
                smoothed["speed"] = est_speed if np.isfinite(est_speed) else 0.0
            else:
                smoothed["speed"] = 0.0

        return smoothed

    def reset(self):
        """重置所有滤波器状态 (会话切换/重置时调用)。"""
        if self.speed_kf:
            self.speed_kf.reset()
        if self.yaw_rate_kf:
            self.yaw_rate_kf.reset()
        for smoother in self.slip_smoothers.values():
            smoother.reset()
        self._prev_timestamp = 0.0
        self._call_count = 0
        self._outlier_rejected = 0

    def get_stats(self) -> dict:
        """获取统计信息。"""
        stats = {
            "call_count": self._call_count,
            "outlier_rejected": self._outlier_rejected,
            "outlier_rate": (self._outlier_rejected / max(self._call_count, 1)),
            "enabled_speed": self.speed_kf is not None,
            "enabled_yaw_rate": self.yaw_rate_kf is not None,
            "enabled_slip": len(self.slip_smoothers) > 0,
        }
        if self.speed_kf and self.speed_kf._initialized:
            stats["estimated_speed"] = self.speed_kf.get_speed()
            stats["estimated_accel"] = self.speed_kf.get_accel()
            stats["speed_bias"] = self.speed_kf.get_speed_bias()
        if self.yaw_rate_kf and self.yaw_rate_kf._initialized:
            stats["estimated_yaw_rate"] = self.yaw_rate_kf.get_yaw_rate()
            stats["yaw_rate_bias"] = self.yaw_rate_kf.get_bias()
        return stats
