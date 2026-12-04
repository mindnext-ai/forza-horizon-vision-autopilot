# -*- coding: utf-8 -*-
"""集成管道: 状态估计 → 扩散优化 → 速度自适应增益 → 安全检查 → 物理平滑 → 延迟补偿。

数据流:
  DrivingNetV2 推理
      ↓ pred (numpy)
  StateEstimator.update()                 [CPU, <0.1ms]   (P1-5)
      ↓ smoothed_state (speed/slip/yaw_rate 已平滑)
  DiffusionTrajectoryRefiner.refine()     [GPU, ~3ms]
      ↓ refined_steer, refined_throttle
  SpeedAdaptiveGain.apply()               [CPU, <0.01ms]  (P0-1)
      ↓ gain_adjusted_steer, gain_adjusted_throttle
  SafetyChecker.check()                   [CPU, <1ms]
      ↓ safe_steer, safe_throttle
  TrajectorySmoother.smooth()             [CPU, <1ms]
      ↓ final_steer, final_throttle
  LatencyCompensator.compensate()         [CPU, <0.01ms]  (P0-3)
      ↓ compensated_steer, compensated_throttle
  手柄控制输出

总延迟: ~5ms (GPU扩散 + CPU估计/增益/安全/平滑/补偿), 满足 30Hz 实时控制。
"""

import time
from dataclasses import dataclass, field
from typing import Optional, Dict, Any

import numpy as np
import torch

from safety_layer import SafetyChecker, SafetyResult, InterventionLevel
from trajectory_smoother import TrajectorySmoother, SmootherConfig
from diffusion_head import DiffusionTrajectoryRefiner
from speed_adaptive_gain import SpeedAdaptiveGain, GainConfig
from latency_compensator import LatencyCompensator, LatencyConfig
from state_estimator import StateEstimator, StateEstimatorConfig
from steer_map_learner import SteerMapLearner, SteerMapConfig


@dataclass
class PipelineConfig:
    """管道配置。"""
    # 扩散头
    # 扩散头默认关闭: 该模块需先经 train_diffusion.py 训练并加载权重,
    # 未训练(随机/零初始化)时会把控制指令放大到 ±1, 导致满转向满油门
    enable_diffusion: bool = False
    diffusion_steps: int = 2         # 去噪步数 (2=最快, 4=更精细)
    diffusion_cond_dim: int = 259    # FC1(256) + state(3)
    use_classifier_guidance: bool = True
    guidance_scale: float = 0.5

    # 安全层
    enable_safety: bool = True
    safety_config: Optional[dict] = None

    # 速度自适应增益 (P0-1)
    enable_speed_adaptive_gain: bool = True
    gain_config: Optional[GainConfig] = None

    # 延迟补偿 (P0-3)
    enable_latency_compensation: bool = True
    latency_config: Optional[LatencyConfig] = None

    # 状态估计 (P1-5)
    enable_state_estimator: bool = True
    state_estimator_config: Optional[StateEstimatorConfig] = None

    # steer_map 在线学习 (P1-6)
    enable_steer_map_learner: bool = True
    steer_map_config: Optional[SteerMapConfig] = None

    # 平滑器
    enable_smoother: bool = True
    smoother_config: Optional[SmootherConfig] = None

    # 通用
    device: str = "cuda"
    verbose: bool = False             # 打印每步延迟


@dataclass
class PipelineResult:
    """管道处理结果。"""
    steer: float                      # 最终转向
    throttle: float                   # 最终油门
    raw_steer: float                  # 模型原始输出
    raw_throttle: float               # 模型原始输出
    refined_steer: Optional[float]    # 扩散优化后
    refined_throttle: Optional[float]
    gain_adjusted_steer: Optional[float]   # 速度自适应增益后 (P0-1)
    gain_adjusted_throttle: Optional[float]
    safe_steer: Optional[float]       # 安全检查后
    safe_throttle: Optional[float]
    compensated_steer: Optional[float]    # 延迟补偿后 (P0-3)
    compensated_throttle: Optional[float]
    estimated_speed: Optional[float]      # EKF 平滑后速度 (P1-5)
    steer_map_corrected: Optional[float]  # steer_map 修正后转向 (P1-6)
    steer_map_ratio: Optional[float]      # 当前 steer_map 修正因子 (P1-6)
    safety_level: InterventionLevel   # 安全干预级别
    safety_reasons: list              # 安全干预原因
    latency_ms: float                 # 总延迟
    step_latencies: dict              # 各步骤延迟


class DrivingPipeline:
    """驾驶控制管道: 扩散优化 → 安全检查 → 物理平滑。

    用法:
        pipeline = DrivingPipeline()

        # 推理循环中:
        with torch.no_grad():
            pred = model(image_t, state_t, action=action_t, lang_emb=lang_emb)

        result = pipeline.process(
            pred=pred.cpu().numpy(),
            cond_features=cond_features,  # 可选, 扩散头条件
            state_dict={
                "speed": speed,
                "slip_front": slip_fl,
                "slip_rear": slip_rl,
                "wp_valid": wp_valid,
                "wp_lateral": wp_lat,
            },
        )

        steer_cmd = result.steer
        throttle_cmd = result.throttle
    """

    def __init__(self, config: Optional[PipelineConfig] = None):
        """初始化管道。

        Args:
            config: 管道配置, 默认 PipelineConfig()
        """
        cfg = config or PipelineConfig()
        self.cfg = cfg

        # 扩散优化器
        self.refiner = None
        if cfg.enable_diffusion:
            self.refiner = DiffusionTrajectoryRefiner(
                traj_dim=2,
                cond_dim=cfg.diffusion_cond_dim,
                num_steps=cfg.diffusion_steps,
                device=cfg.device,
                use_classifier_guidance=cfg.use_classifier_guidance,
                guidance_scale=cfg.guidance_scale,
            )

        # 安全检查器
        self.safety_checker = None
        if cfg.enable_safety:
            self.safety_checker = SafetyChecker(config=cfg.safety_config)

        # 速度自适应增益调整器 (P0-1)
        self.gain_adjuster = None
        if cfg.enable_speed_adaptive_gain:
            self.gain_adjuster = SpeedAdaptiveGain(config=cfg.gain_config)

        # 延迟补偿器 (P0-3)
        self.latency_compensator = None
        if cfg.enable_latency_compensation:
            self.latency_compensator = LatencyCompensator(config=cfg.latency_config)

        # 状态估计器 (P1-5)
        self.state_estimator = None
        if cfg.enable_state_estimator:
            self.state_estimator = StateEstimator(config=cfg.state_estimator_config)

        # steer_map 学习器 (P1-6)
        self.steer_map_learner = None
        if cfg.enable_steer_map_learner:
            self.steer_map_learner = SteerMapLearner(config=cfg.steer_map_config)

        # 轨迹平滑器
        self.smoother = None
        if cfg.enable_smoother:
            self.smoother = TrajectorySmoother(config=cfg.smoother_config)

    def process(self, pred: np.ndarray,
                cond_features: Optional[torch.Tensor] = None,
                state_dict: Optional[dict] = None,
                timestamp: Optional[float] = None) -> PipelineResult:
        """处理模型输出, 返回最终控制信号。

        Args:
            pred: 模型输出 numpy 数组
            cond_features: 扩散头条件特征 (可选, 不提供则跳过扩散)
            state_dict: 车辆状态 (speed, slip, wp_valid 等)
            timestamp: 时间戳

        Returns:
            PipelineResult: 最终控制信号 + 全链路信息
        """
        if timestamp is None:
            timestamp = time.time()
        state_dict = state_dict or {}
        step_latencies = {}

        # ============================================================
        # Step 0: 状态估计 (P1-5)
        # 借鉴 OpenPilot PoseKalman, 用卡尔曼滤波融合遥测数据
        # 平滑 speed/yaw_rate/slip, 提供更稳定的车辆状态供后续步骤使用
        # ============================================================
        smoothed_state = state_dict
        estimated_speed = None

        if self.state_estimator is not None:
            t0 = time.perf_counter()
            smoothed_state = self.state_estimator.update(state_dict, timestamp)
            estimated_speed = smoothed_state.get("speed")
            step_latencies["state_est"] = (time.perf_counter() - t0) * 1000
        else:
            step_latencies["state_est"] = 0.0

        # 解析模型输出
        n_line = smoothed_state.get("n_line_outputs", 3)
        n_wp = smoothed_state.get("n_waypoints", 9)
        slip_base = 2 + n_line + 2 * n_wp + n_wp
        n_slip = smoothed_state.get("n_slip_outputs", 6)
        ctrl_base = slip_base + n_slip

        raw_steer = float(pred[ctrl_base])
        raw_throttle = float(pred[ctrl_base + 1])

        # NaN/Inf 安全: 模型输出可能包含 NaN, 替换为 0 防止传播
        if not np.isfinite(raw_steer):
            raw_steer = 0.0
        if not np.isfinite(raw_throttle):
            raw_throttle = 0.0

        refined_steer = raw_steer
        refined_throttle = raw_throttle
        steer_map_corrected = raw_steer
        steer_map_ratio = None
        gain_adjusted_steer = raw_steer
        gain_adjusted_throttle = raw_throttle
        compensated_steer = raw_steer
        compensated_throttle = raw_throttle

        # ============================================================
        # Step 1: 扩散轨迹优化
        # 用扩散模型对网络输出的原始控制指令进行细化, 利用条件特征
        # (感知/预测/状态) 引导生成更优的 steer/throttle
        # ============================================================
        if self.refiner is not None and cond_features is not None:
            t0 = time.perf_counter()

            # 将原始控制指令转为张量, 作为扩散优化的起点
            traj = torch.tensor([raw_steer, raw_throttle],
                                dtype=torch.float32, device=self.refiner.device)
            # 确保 cond_features 为 2D (batch, feature), 适配扩散模型输入
            if cond_features.dim() == 1:
                cond_features = cond_features.unsqueeze(0)

            # 执行扩散细化: 在条件特征引导下修正控制指令
            refined = self.refiner.refine(traj, cond_features)
            refined_steer = float(refined[0])
            refined_throttle = float(refined[1])

            step_latencies["diffusion"] = (time.perf_counter() - t0) * 1000
        else:
            step_latencies["diffusion"] = 0.0

        # ============================================================
        # Step 1.3: steer_map 在线学习修正 (P1-6)
        # 借鉴 OpenPilot VehicleParamsLearner 的 steerRatio 学习,
        # 用学习到的转向比修正模型输出的转向, 补偿车辆转向特性偏差
        # 先 observe (用上帧 yaw_rate 更新学习), 再 apply (修正当前 steer)
        # ============================================================
        steer_map_corrected = refined_steer

        if self.steer_map_learner is not None:
            t0 = time.perf_counter()

            # 观察阶段: 用平滑后的偏航率更新转向比学习
            yaw_rate = smoothed_state.get("yaw_rate", 0.0)
            self.steer_map_learner.observe(yaw_rate, timestamp)

            # 应用阶段: 用学习到的转向比修正当前 steer
            speed_for_map = smoothed_state.get("speed", 0.0)
            steer_map_corrected = self.steer_map_learner.apply(
                refined_steer, speed_for_map, timestamp,
            )

            steer_map_ratio = self.steer_map_learner._applied_ratio
            step_latencies["steer_map"] = (time.perf_counter() - t0) * 1000
        else:
            step_latencies["steer_map"] = 0.0

        # ============================================================
        # Step 1.5: 速度自适应增益 (P0-1)
        # 借鉴 OpenPilot steerScaleFactor, 根据车速缩放转向/油门增益
        # 高速时降低转向权限防止过度转向, 低速时保持全权限
        # ============================================================
        gain_adjusted_steer = steer_map_corrected
        gain_adjusted_throttle = refined_throttle

        if self.gain_adjuster is not None:
            t0 = time.perf_counter()

            speed = smoothed_state.get("speed", 0.0)
            gain_adjusted_steer, gain_adjusted_throttle = self.gain_adjuster.apply(
                steer_map_corrected, refined_throttle, speed,
            )

            step_latencies["speed_gain"] = (time.perf_counter() - t0) * 1000
        else:
            step_latencies["speed_gain"] = 0.0

        # ============================================================
        # Step 2: 安全检查
        # 对增益调整后的指令施加安全约束, 防止危险操作下发给车辆
        # 包括: 转向变化率限制、高速大转向限制、打滑风险、航点限速
        # ============================================================
        safe_steer = gain_adjusted_steer
        safe_throttle = gain_adjusted_throttle
        safety_level = InterventionLevel.NONE
        safety_reasons = []

        if self.safety_checker is not None:
            t0 = time.perf_counter()

            # 构造修改后的 pred: 用增益调整后的控制值替换 pred 中的对应位置
            # 这样安全检查器能解析完整的 pred 数组 (含航点/滑移率等上下文)
            pred_modified = pred.copy()
            pred_modified[ctrl_base] = gain_adjusted_steer
            pred_modified[ctrl_base + 1] = gain_adjusted_throttle

            # 执行安全检查, 返回修正后的指令 + 干预等级/原因
            result = self.safety_checker.check(pred_modified, smoothed_state, timestamp)
            safe_steer = result.steer
            safe_throttle = result.throttle
            safety_level = result.level
            safety_reasons = result.reasons

            step_latencies["safety"] = (time.perf_counter() - t0) * 1000
        else:
            step_latencies["safety"] = 0.0

        # ============================================================
        # Step 3: 轨迹平滑
        # 对安全检查后的指令做时域平滑 (卡尔曼滤波 + 变化率限制 + MPC约束)
        # 消除高频抖动并施加物理约束, 确保控制信号平滑可执行
        # ============================================================
        final_steer = safe_steer
        final_throttle = safe_throttle

        if self.smoother is not None:
            t0 = time.perf_counter()

            # 从状态中提取平滑器所需的车辆状态量
            speed = smoothed_state.get("speed", 0.0)
            slip_front = smoothed_state.get("slip_front", 0.0)
            slip_rear = smoothed_state.get("slip_rear", 0.0)
            wp_lateral = smoothed_state.get("wp_lateral", 0.0)

            # 执行平滑: 卡尔曼滤波去噪 + 变化率限制 + MPC物理约束
            final_steer, final_throttle = self.smoother.smooth(
                safe_steer, safe_throttle,
                speed=speed,
                slip_front=slip_front,
                slip_rear=slip_rear,
                wp_lateral=wp_lateral,
                timestamp=timestamp,
            )

            step_latencies["smoother"] = (time.perf_counter() - t0) * 1000
        else:
            step_latencies["smoother"] = 0.0

        # ============================================================
        # Step 4: 延迟补偿 (P0-3)
        # 基于环形缓冲区的前向预测, 补偿处理与执行延迟
        # 通过历史控制变化率外推未来控制需求
        # ============================================================
        compensated_steer = final_steer
        compensated_throttle = final_throttle

        if self.latency_compensator is not None:
            t0 = time.perf_counter()

            speed = smoothed_state.get("speed", 0.0)
            compensated_steer, compensated_throttle = self.latency_compensator.compensate(
                final_steer, final_throttle, speed, timestamp,
            )

            # 补偿后的值作为最终输出
            final_steer = compensated_steer
            final_throttle = compensated_throttle

            step_latencies["latency_comp"] = (time.perf_counter() - t0) * 1000
        else:
            step_latencies["latency_comp"] = 0.0

        total_latency = sum(step_latencies.values())

        # 最终 NaN 安全: 确保输出始终为有限值且在 [-1, 1] 范围内
        if not np.isfinite(final_steer):
            final_steer = 0.0
        if not np.isfinite(final_throttle):
            final_throttle = 0.0
        final_steer = float(np.clip(final_steer, -1.0, 1.0))
        final_throttle = float(np.clip(final_throttle, -1.0, 1.0))

        if self.cfg.verbose:
            print(f"[Pipeline] total={total_latency:.2f}ms "
                  f"est={step_latencies['state_est']:.2f}ms "
                  f"diff={step_latencies['diffusion']:.2f}ms "
                  f"smap={step_latencies['steer_map']:.2f}ms "
                  f"gain={step_latencies['speed_gain']:.2f}ms "
                  f"safety={step_latencies['safety']:.2f}ms "
                  f"smooth={step_latencies['smoother']:.2f}ms "
                  f"lcomp={step_latencies['latency_comp']:.2f}ms "
                  f"level={safety_level.name}")

        return PipelineResult(
            steer=final_steer,
            throttle=final_throttle,
            raw_steer=raw_steer,
            raw_throttle=raw_throttle,
            refined_steer=refined_steer if self.refiner else None,
            refined_throttle=refined_throttle if self.refiner else None,
            gain_adjusted_steer=gain_adjusted_steer if self.gain_adjuster else None,
            gain_adjusted_throttle=gain_adjusted_throttle if self.gain_adjuster else None,
            safe_steer=safe_steer if self.safety_checker else None,
            safe_throttle=safe_throttle if self.safety_checker else None,
            compensated_steer=compensated_steer if self.latency_compensator else None,
            compensated_throttle=compensated_throttle if self.latency_compensator else None,
            estimated_speed=estimated_speed if self.state_estimator else None,
            steer_map_corrected=steer_map_corrected if self.steer_map_learner else None,
            steer_map_ratio=steer_map_ratio if self.steer_map_learner else None,
            safety_level=safety_level,
            safety_reasons=safety_reasons,
            latency_ms=total_latency,
            step_latencies=step_latencies,
        )

    def reset(self):
        """重置所有模块状态 (会话切换/重置时调用)。"""
        if self.safety_checker:
            self.safety_checker.reset()
        if self.gain_adjuster:
            self.gain_adjuster.reset()
        if self.latency_compensator:
            self.latency_compensator.reset()
        if self.state_estimator:
            self.state_estimator.reset()
        if self.steer_map_learner:
            self.steer_map_learner.reset()
        if self.smoother:
            self.smoother.reset()

    def get_stats(self) -> dict:
        """获取各模块统计信息。"""
        stats = {}
        if self.safety_checker:
            stats["safety"] = self.safety_checker.get_stats()
        if self.gain_adjuster:
            stats["speed_adaptive_gain"] = self.gain_adjuster.get_stats()
        if self.latency_compensator:
            stats["latency_compensation"] = self.latency_compensator.get_stats()
        if self.state_estimator:
            stats["state_estimator"] = self.state_estimator.get_stats()
        if self.steer_map_learner:
            stats["steer_map_learner"] = self.steer_map_learner.get_stats()
        if self.refiner:
            stats["diffusion"] = {
                "param_count": self.refiner.param_count(),
                "num_steps": self.refiner.num_steps,
            }
        return stats

    def load_diffusion_weights(self, path: str):
        """加载扩散头权重。"""
        if self.refiner:
            self.refiner.load(path)
            print(f"扩散头权重已加载: {path}")

    def save_diffusion_weights(self, path: str):
        """保存扩散头权重。"""
        if self.refiner:
            self.refiner.save(path)
            print(f"扩散头权重已保存: {path}")


# ============================================================
# 便捷工厂函数
# ============================================================

def create_fast_pipeline(device: str = "cuda") -> DrivingPipeline:
    """创建快速管道 (最低延迟)。

    - 扩散: 2步, 无分类器引导
    - 安全: 启用
    - 平滑: 启用, 轻度平滑
    """
    cfg = PipelineConfig(
        enable_diffusion=True,
        diffusion_steps=2,
        use_classifier_guidance=False,
        enable_safety=True,
        enable_smoother=True,
        smoother_config=SmootherConfig(
            steer_process_noise=0.003,
            steer_measurement_noise=0.03,
            adaptive=True,
        ),
        device=device,
    )
    return DrivingPipeline(cfg)


def create_safe_pipeline(device: str = "cuda") -> DrivingPipeline:
    """创建安全优先管道。

    - 扩散: 4步, 分类器引导
    - 安全: 启用, 严格参数
    - 平滑: 启用, 强平滑
    """
    cfg = PipelineConfig(
        enable_diffusion=True,
        diffusion_steps=4,
        use_classifier_guidance=True,
        guidance_scale=1.0,
        enable_safety=True,
        safety_config={
            "MAX_STEER_RATE": 1.5,
            "SLIP_WARNING": 0.8,
            "SLIP_DANGER": 1.5,
            "SLIP_EMERGENCY": 2.5,
            "WP_SPEED_MARGIN": 3.0,
        },
        enable_smoother=True,
        smoother_config=SmootherConfig(
            steer_process_noise=0.005,
            steer_measurement_noise=0.08,
            steer_max_rate=2.0,
            adaptive=True,
        ),
        device=device,
    )
    return DrivingPipeline(cfg)


def create_cpu_only_pipeline() -> DrivingPipeline:
    """创建纯 CPU 管道 (无 GPU 时使用)。

    - 扩散: 禁用
    - 安全: 启用
    - 平滑: 启用
    """
    cfg = PipelineConfig(
        enable_diffusion=False,
        enable_safety=True,
        enable_smoother=True,
        device="cpu",
    )
    return DrivingPipeline(cfg)
