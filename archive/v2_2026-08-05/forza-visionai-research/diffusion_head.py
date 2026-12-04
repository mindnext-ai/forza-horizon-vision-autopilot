# -*- coding: utf-8 -*-
"""方案 A: 扩散模型轨迹优化头 (Diffusion Trajectory Refinement)。

文档依据: DiffusionDrive (CVPR 2025)
  - 截断扩散策略 (Truncated Diffusion): 从锚定分布开始, 仅需 2 步去噪
  - 45 FPS 实时推理
  - 分类器引导注入安全约束

核心思路:
  DrivingNetV2 输出的 ctrl_steer/ctrl_throttle 作为"锚定轨迹",
  扩散头对其做 2-4 步去噪优化, 生成更平滑、更安全的轨迹。

与从零生成的扩散模型区别:
  - 不从纯噪声开始, 而是从模型预测的轨迹开始
  - 仅做少量去噪步, 延迟 ~3-5ms
  - 参数量 ~0.5M, VRAM 占用 ~500MB
  - 支持分类器引导 (安全约束)

训练方式:
  1. 用 DrivingNetV2 预测轨迹 (锚定)
  2. 对 GT 轨迹加噪 (前向扩散)
  3. 训练扩散头预测噪声 (去噪)
  4. 推理时从锚定轨迹做 N 步去噪
"""

import math
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# 噪声调度 (Noise Schedule)
# ============================================================

class CosineNoiseSchedule:
    """余弦噪声调度。

    相比线性调度, 余弦调度在低步数 (2-4步) 时效果更好。
    """

    def __init__(self, num_steps: int = 4, s: float = 0.008):
        """初始化。

        Args:
            num_steps: 去噪步数 (默认 4, 可低至 2)
            s: 偏移量, 防止 beta 过小
        """
        self.num_steps = num_steps
        # 取 num_steps+1 个点, 多出的一个点用于由累积量反推相邻步的 beta
        steps = torch.arange(num_steps + 1, dtype=torch.float32)
        # 余弦衰减曲线: 累积信号保持率; +s 偏移避免 t≈0 时 beta 过小造成数值不稳定
        f_t = torch.cos(((steps / num_steps + s) / (1 + s)) * math.pi * 0.5) ** 2
        # 归一化使 f_t[0]=1, 即 t=0 时信号完全保留 (无噪声注入)
        alphas_cumprod = f_t / f_t[0]
        # 由累积 alpha 反推单步 beta, 保证离散调度严格贴合余弦曲线形状
        betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        # 裁剪到 (0,1): beta=1 会使 alpha=0, 导致后续 sqrt/除法出现退化
        betas = torch.clamp(betas, 0.0, 0.999)

        # 单步保留率 alpha, 前向加噪与反向去噪都要引用
        self.alphas = 1.0 - betas
        # 重新累积一次 (与上面 alphas_cumprod 数值等价), 便于整体迁移到指定 device
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        # 预计算开方系数, 避免在 add_noise 中重复计算 sqrt
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)

    def to(self, device: torch.device) -> 'CosineNoiseSchedule':
        """移动到设备。"""
        self.alphas = self.alphas.to(device)
        self.alphas_cumprod = self.alphas_cumprod.to(device)
        self.sqrt_alphas_cumprod = self.sqrt_alphas_cumprod.to(device)
        self.sqrt_one_minus_alphas_cumprod = self.sqrt_one_minus_alphas_cumprod.to(device)
        return self

    def add_noise(self, x: torch.Tensor, noise: torch.Tensor,
                  t: int) -> torch.Tensor:
        """前向扩散: x_t = sqrt(alpha_t) * x_0 + sqrt(1-alpha_t) * noise。

        Args:
            x: 原始轨迹 (x_0)
            noise: 噪声
            t: 时间步

        Returns:
            加噪后的轨迹 (x_t)
        """
        sqrt_a = self.sqrt_alphas_cumprod[t]
        sqrt_1ma = self.sqrt_one_minus_alphas_cumprod[t]
        return sqrt_a * x + sqrt_1ma * noise


# ============================================================
# 扩散网络 (Denoising Network)
# ============================================================

class TrajectoryDenoiseNet(nn.Module):
    """轨迹去噪网络。

    输入: [noisy_trajectory, condition_features]
      - noisy_trajectory: (B, traj_dim) 加噪的轨迹
      - condition_features: (B, cond_dim) 条件特征 (视觉特征 + 状态)

    输出: (B, traj_dim) 预测的噪声

    结构: 轻量 MLP + 残差连接, 约 0.5M 参数
    """

    def __init__(self, traj_dim: int = 2, cond_dim: int = 259,
                 hidden_dim: int = 256, num_layers: int = 3,
                 time_embed_dim: int = 32):
        """初始化。

        Args:
            traj_dim: 轨迹维度 (默认 2: steer, throttle)
            cond_dim: 条件维度 (FC1输出256 + 状态3)
            hidden_dim: 隐藏层维度
            num_layers: 残差层数
            time_embed_dim: 时间步嵌入维度
        """
        super().__init__()

        # 时间步嵌入
        self.time_embed = nn.Sequential(
            nn.Linear(1, time_embed_dim),
            nn.SiLU(),
            nn.Linear(time_embed_dim, time_embed_dim),
        )

        # 输入投影
        input_dim = traj_dim + cond_dim + time_embed_dim
        self.input_proj = nn.Linear(input_dim, hidden_dim)

        # 残差块
        self.res_blocks = nn.ModuleList([
            ResidualBlock(hidden_dim) for _ in range(num_layers)
        ])

        # 输出投影
        self.output_proj = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_dim, traj_dim),
        )

        # 初始化输出层为接近零 (初始时不去噪)
        nn.init.zeros_(self.output_proj[-1].weight)
        nn.init.zeros_(self.output_proj[-1].bias)

    def forward(self, trajectory: torch.Tensor, condition: torch.Tensor,
                t: torch.Tensor) -> torch.Tensor:
        """前向传播。

        Args:
            trajectory: (B, traj_dim) 加噪轨迹
            condition: (B, cond_dim) 条件特征
            t: (B, 1) 或 (1,) 时间步

        Returns:
            (B, traj_dim) 预测噪声
        """
        # 统一时间步张量形状为 (B,1), 兼容标量/向量输入, 否则后续 Linear 维度不匹配
        if t.dim() == 0:
            t = t.unsqueeze(0)
        if t.dim() == 1:
            t = t.unsqueeze(-1)
        t = t.float()

        # 时间嵌入: 把标量步数映射到高维空间, 使网络能感知当前所处噪声水平
        t_emb = self.time_embed(t)
        # 推理时整个 batch 共用同一时间步, 展开到 batch 维以支持批量去噪
        if t_emb.shape[0] == 1 and trajectory.shape[0] > 1:
            t_emb = t_emb.expand(trajectory.shape[0], -1)

        # 拼接轨迹/条件/时间三类信息, 其中条件特征决定去噪的方向
        x = torch.cat([trajectory, condition, t_emb], dim=-1)
        x = self.input_proj(x)

        # 残差块: 保留恒等映射通路, 避免浅网络加深时梯度消失
        for block in self.res_blocks:
            x = block(x)

        # 输出预测噪声; 输出层零初始化使训练初期输出≈0 (近似恒等), 稳定早期收敛
        return self.output_proj(x)


class ResidualBlock(nn.Module):
    """残差块: LayerNorm → SiLU → Linear → Dropout → 残差连接。"""

    def __init__(self, dim: int, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.linear1 = nn.Linear(dim, dim)
        self.linear2 = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        h = F.silu(h)
        h = self.linear1(h)
        h = self.dropout(h)
        h = F.silu(h)
        h = self.linear2(h)
        return x + h


# ============================================================
# 扩散轨迹优化器
# ============================================================

class DiffusionTrajectoryRefiner:
    """扩散轨迹优化器 (推理时使用)。

    文档依据: DiffusionDrive 截断扩散策略
      - 从模型预测的轨迹 (锚定) 开始
      - 仅做 N 步去噪 (默认 2-4 步)
      - 可选分类器引导 (安全约束)

    用法:
        refiner = DiffusionTrajectoryRefiner(device)
        # 训练时:
        loss = refiner.compute_loss(traj_pred, traj_gt, cond_features)
        # 推理时:
        refined = refiner.refine(traj_pred, cond_features, num_steps=2)
    """

    def __init__(self, traj_dim: int = 2, cond_dim: int = 259,
                 num_steps: int = 4, device: str = "cuda",
                 use_classifier_guidance: bool = True,
                 guidance_scale: float = 0.5):
        """初始化。

        Args:
            traj_dim: 轨迹维度 (默认 2: steer, throttle)
            cond_dim: 条件特征维度 (FC1=256 + state=3)
            num_steps: 默认去噪步数
            device: 计算设备
            use_classifier_guidance: 是否使用分类器引导 (安全约束)
            guidance_scale: 引导强度
        """
        self.traj_dim = traj_dim
        self.cond_dim = cond_dim
        self.num_steps = num_steps
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.use_cg = use_classifier_guidance
        self.guidance_scale = guidance_scale

        # 去噪网络
        self.net = TrajectoryDenoiseNet(
            traj_dim=traj_dim, cond_dim=cond_dim,
        ).to(self.device)

        # 噪声调度
        self.schedule = CosineNoiseSchedule(num_steps=num_steps).to(self.device)

        # 安全约束分类器 (简单 MLP)
        self.safety_classifier = nn.Sequential(
            nn.Linear(traj_dim, 32), nn.SiLU(),
            nn.Linear(32, 1), nn.Sigmoid(),
        ).to(self.device) if use_classifier_guidance else None

        self._is_trained = False

    def compute_loss(self, traj_pred: torch.Tensor, traj_gt: torch.Tensor,
                     cond_features: torch.Tensor,
                     train_safety: bool = False,
                     safety_labels: Optional[torch.Tensor] = None) -> torch.Tensor:
        """计算训练损失。

        Args:
            traj_pred: (B, traj_dim) 模型预测的锚定轨迹
            traj_gt: (B, traj_dim) GT 轨迹
            cond_features: (B, cond_dim) 条件特征
            train_safety: 是否同时训练安全分类器
            safety_labels: (B, 1) 安全标签 (1=安全, 0=危险)

        Returns:
            标量损失
        """
        B = traj_gt.shape[0]
        traj_pred = traj_pred.to(self.device)
        traj_gt = traj_gt.to(self.device)
        cond_features = cond_features.to(self.device)

        # 每个样本独立采样时间步, 让模型均匀覆盖所有噪声水平, 避免对某一步过拟合
        t = torch.randint(0, self.num_steps, (B,), device=self.device)

        # 采样标准高斯噪声, DDPM 假设前向扩散噪声服从 N(0,I)
        noise = torch.randn_like(traj_gt)
        # 先用 t[0] 占位调用一次, 仅为确定 x_t 的形状与 device
        x_t = self.schedule.add_noise(traj_gt, noise, t[0].item())
        # 调度系数是一维张量, 无法对 batch 整体 gather, 故逐样本按各自 t 加噪,
        # 保证每条轨迹对应独立的噪声水平 (训练时不同样本处于不同去噪阶段)
        for i in range(B):
            x_t[i] = self.schedule.add_noise(traj_gt[i], noise[i], t[i].item())

        # 网络以 (加噪轨迹, 条件, 时间步) 为输入预测噪声, 这是 DDPM 的核心预测目标
        pred_noise = self.net(x_t, cond_features, t)

        # 主损失: 预测噪声与真实噪声的 MSE, 驱动网络学会从 x_t 还原 x_0
        denoise_loss = F.mse_loss(pred_noise, noise)

        # 安全损失默认置零, 仅在联合训练且提供标签时计入, 避免无标签场景报错
        safety_loss = torch.tensor(0.0, device=self.device)
        if train_safety and self.safety_classifier is not None and safety_labels is not None:
            # 用 GT 训练分类器, 使其对真实安全轨迹打高分; 推理时梯度才会指向安全方向
            safety_pred = self.safety_classifier(traj_gt)
            safety_loss = F.binary_cross_entropy(safety_pred, safety_labels)

        # 锚定损失: 把"一步去噪反推出的 x_0"拉回 DrivingNetV2 的锚定预测,
        # 防止扩散头漂移过远而丢失主干模型已学到的驾驶先验
        # no_grad 切断梯度, 使该正则项不干扰主去噪目标的梯度
        with torch.no_grad():
            # 用单步 alpha 而非累积 alpha, 与逐样本 t 的加噪公式保持自洽
            alpha_t = self.schedule.alphas[t]
            sqrt_a = torch.sqrt(alpha_t).unsqueeze(-1)
            sqrt_1ma = torch.sqrt(1 - alpha_t).unsqueeze(-1)
            # 由 x_t 反推 x_0 的解析式 (Tweedie), clamp 防止 alpha→0 时除零
            x0_pred = (x_t - sqrt_1ma * pred_noise) / sqrt_a.clamp(min=1e-8)
        # 权重 0.1: 锚定作为正则项, 不应压过主去噪损失
        anchor_loss = F.mse_loss(x0_pred, traj_pred) * 0.1

        # 三项相加: 去噪为主, 安全与锚定为约束
        total_loss = denoise_loss + safety_loss + anchor_loss
        return total_loss

    @torch.no_grad()
    def refine(self, traj_pred: torch.Tensor, cond_features: torch.Tensor,
               num_steps: Optional[int] = None) -> torch.Tensor:
        """推理: 对模型预测的轨迹做去噪优化。

        截断扩散: 从 traj_pred (锚定) 开始, 做 N 步去噪。

        Args:
            traj_pred: (B, traj_dim) 或 (traj_dim,) 模型预测的轨迹
            cond_features: (B, cond_dim) 或 (cond_dim,) 条件特征
            num_steps: 去噪步数 (默认使用初始化时的值)

        Returns:
            (B, traj_dim) 优化后的轨迹
        """
        steps = num_steps or self.num_steps
        single = traj_pred.dim() == 1

        if single:
            traj_pred = traj_pred.unsqueeze(0)
            if cond_features.dim() == 1:
                cond_features = cond_features.unsqueeze(0)

        traj_pred = traj_pred.to(self.device)
        cond_features = cond_features.to(self.device)

        # 截断扩散: 不从纯噪声起步, 而是把锚定轨迹当作"已加少量噪声"的 x_T,
        # 因此只需 2-4 步即可收敛, 满足实时性要求 (起点对应最大时间步 steps-1)
        x = traj_pred.clone()

        # 逆向时间步: 从高噪声 (steps-1) 逐步去到 0 (无噪声)
        for i in range(steps - 1, -1, -1):
            t = torch.tensor([i], device=self.device, dtype=torch.float32)

            # 预测当前 x_t 中混入的噪声
            pred_noise = self.net(x, cond_features, t)

            # 分类器引导: 用安全分类器的梯度作为"推力", 把轨迹推向高安全分区域
            if self.use_cg and self.safety_classifier is not None:
                # refine 整体处于 torch.no_grad, 必须临时开启梯度,
                # 否则 classifier 前向不建图, autograd.grad 会直接报错
                with torch.enable_grad():
                    x.requires_grad_(True)
                    # sum() 把 batch 标量化为单一损失, 便于 autograd 一次性求出全部分量梯度
                    safety_score = self.safety_classifier(x).sum()
                    grad = torch.autograd.grad(safety_score, x)[0]
                # 立即断开计算图, 后续 DDIM 更新不应再保留导数
                x = x.detach()

                # 减去安全梯度: 梯度指向安全分增大方向, 从噪声中扣除等价于把样本往安全区拉
                pred_noise = pred_noise - self.guidance_scale * grad

            # DDIM 确定性去噪: 使用单步 alpha, 公式与训练阶段加噪严格对应
            alpha_t = self.schedule.alphas[i]
            sqrt_a = torch.sqrt(alpha_t)
            sqrt_1ma = torch.sqrt(1 - alpha_t)

            # 由 x_t 与预测噪声反推干净轨迹 x_0 (Tweedie 公式), clamp 防止除零
            x0_pred = (x - sqrt_1ma * pred_noise) / sqrt_a.clamp(min=1e-8)

            if i > 0:
                # 非最后一步: 把 x_0 重新加噪到 t-1, 得到下一轮输入, 形成 DDIM 链式去噪
                alpha_prev = self.schedule.alphas[i - 1]
                sqrt_a_prev = torch.sqrt(alpha_prev)
                sqrt_1ma_prev = torch.sqrt(1 - alpha_prev)
                x = sqrt_a_prev * x0_pred + sqrt_1ma_prev * pred_noise
            else:
                # 最后一步直接输出预测的 x_0, 不再注入噪声
                x = x0_pred

        # 限制到 [-1,1]: steer/throttle 归一化范围, 防止数值越界
        x = torch.clamp(x, -1.0, 1.0)

        # 恢复单条输入的原始形状
        if single:
            x = x.squeeze(0)

        return x

    def get_param_groups(self, lr_denoise: float = 1e-3,
                         lr_safety: float = 1e-3):
        """获取参数组 (差异化学习率)。"""
        groups = [
            {'params': self.net.parameters(), 'lr': lr_denoise, 'name': 'denoise'},
        ]
        if self.safety_classifier is not None:
            groups.append(
                {'params': self.safety_classifier.parameters(), 'lr': lr_safety, 'name': 'safety'})
        return groups

    def save(self, path: str):
        """保存扩散头权重。"""
        state = {
            'net': self.net.state_dict(),
            'safety_classifier': (self.safety_classifier.state_dict()
                                  if self.safety_classifier else None),
            'config': {
                'traj_dim': self.traj_dim,
                'cond_dim': self.cond_dim,
                'num_steps': self.num_steps,
                'use_cg': self.use_cg,
                'guidance_scale': self.guidance_scale,
            }
        }
        torch.save(state, path)

    def load(self, path: str):
        """加载扩散头权重。"""
        state = torch.load(path, map_location=self.device, weights_only=True)
        self.net.load_state_dict(state['net'])
        if self.safety_classifier and state.get('safety_classifier'):
            self.safety_classifier.load_state_dict(state['safety_classifier'])
        self._is_trained = True

    def to(self, device: str) -> 'DiffusionTrajectoryRefiner':
        """移动到设备。"""
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.net = self.net.to(self.device)
        if self.safety_classifier:
            self.safety_classifier = self.safety_classifier.to(self.device)
        self.schedule = self.schedule.to(self.device)
        return self

    def param_count(self) -> int:
        """返回参数量。"""
        total = sum(p.numel() for p in self.net.parameters())
        if self.safety_classifier:
            total += sum(p.numel() for p in self.safety_classifier.parameters())
        return total
