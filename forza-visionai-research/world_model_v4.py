# -*- coding: utf-8 -*-
"""V4 轻量世界模型（潜空间动力学）。

设计（2026-08-11）：
  - z_t（fc1 特征 256）+ action(steer, throttle) + 语言嵌入 -> GRU(64) -> 预测 z_{t+1}。
  - 自监督：目标为下一帧真实 fc1 特征（stop-grad），用现有 FH4 相邻帧天然成对。
  - 残差门控初始 0 -> 预测 z 的持续（persistent）先验，加载旧权重时行为安全。
  - 推理 rollout <=5 步：用轨迹头从预测 z 解码未来轨迹，交给安全风险场提前预判。

参考：WorldVLA（自回归动作世界模型）、DriveWorld-VLA（潜空间统一）、GAIA-1（动作条件）。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class WorldModelV4(nn.Module):
    """潜空间世界模型：z_t + action -> z_{t+1}。"""

    def __init__(self, feature_dim: int = 256, action_dim: int = 2,
                 lang_dim: int = 64, hidden: int = 64):
        super().__init__()
        self.feature_dim = feature_dim
        self.action_dim = action_dim
        self.lang_dim = lang_dim
        self.hidden = hidden
        self.in_proj = nn.Linear(feature_dim + action_dim + lang_dim, hidden)
        self.gru = nn.GRUCell(hidden, hidden)
        self.out_proj = nn.Linear(hidden, feature_dim)
        # 小随机初始化（保证门控能获得梯度），残差门初始 0 -> 持续先验
        nn.init.normal_(self.out_proj.weight, std=0.01)
        nn.init.normal_(self.out_proj.bias, std=0.01)
        self.gate = nn.Parameter(torch.zeros(()))

    def _lang(self, z: torch.Tensor, lang_emb: torch.Tensor = None) -> torch.Tensor:
        if lang_emb is None:
            return torch.zeros(
                z.shape[0], self.lang_dim, device=z.device, dtype=z.dtype)
        return lang_emb

    def step(self, z: torch.Tensor, action: torch.Tensor,
             lang_emb: torch.Tensor = None,
             h: torch.Tensor = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """单步：z_t + action -> z_{t+1}，返回 (z_next, h_next)。
        h 为 GRU 隐状态（None 时初始化为 0）。"""
        lang = self._lang(z, lang_emb)
        if h is None:
            h = torch.zeros(z.shape[0], self.hidden, device=z.device, dtype=z.dtype)
        h = self.gru(self.in_proj(torch.cat([z, action, lang], dim=-1)), h)
        return z + self.gate * self.out_proj(h), h

    def forward(self, z: torch.Tensor, action: torch.Tensor,
                lang_emb: torch.Tensor = None) -> torch.Tensor:
        """单步预测（向后兼容：隐状态从 0 起算）。"""
        z_next, _ = self.step(z, action, lang_emb=lang_emb, h=None)
        return z_next

    def rollout(self, z0: torch.Tensor, actions: torch.Tensor,
                lang_emb: torch.Tensor = None):
        """多步 rollout（隐状态步间传递，BPTT 可穿过 GRU）。
        z0: (B,d)，actions: (T,B,2)，返回 (z_preds (T,B,d), h_final (B,hidden))。"""
        lang = self._lang(z0, lang_emb)
        h = torch.zeros(z0.shape[0], self.hidden, device=z0.device, dtype=z0.dtype)
        z = z0
        zs = []
        for a in actions.unbind(0):
            z, h = self.step(z, a, lang_emb=lang, h=h)
            zs.append(z)
        return torch.stack(zs, dim=0), h


def next_feature_loss(pred_z: torch.Tensor, z_next: torch.Tensor) -> torch.Tensor:
    """自监督世界模型损失：预测与下一帧真实特征（stop-grad）的 L2。"""
    return F.mse_loss(pred_z, z_next.detach())


def rollout_feature_loss(pred_z_seq: torch.Tensor,
                         z_targets: torch.Tensor) -> torch.Tensor:
    """多步 rollout 自监督损失：每一步预测与对应真实特征（stop-grad）的 L2 平均。

    pred_z_seq: (T,B,d)，z_targets: (T,B,d)。
    （完整接入需数据集返回 N 个未来帧 + 未来动作，见 train_v4.py 的 TODO。）"""
    return F.mse_loss(pred_z_seq, z_targets.detach())
