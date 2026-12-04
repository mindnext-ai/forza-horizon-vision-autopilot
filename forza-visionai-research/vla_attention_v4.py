# -*- coding: utf-8 -*-
"""V4 VLA 交叉注意力（语言 Query x 视觉空间 Token）。

设计（2026-08-11）：
  - 输入：空间 Token (N, T=16, d=256) 来自 4x4 池化特征，语言嵌入 (N, lang_dim) 来自 V3 指令表。
  - 单头点积注意力：语言 Query 只“看”一次全图 Token，输出 256 维向量，残差门控叠加到 fc1。
  - gate 初始为 0 -> 加载原版/V3 权重时恒等；注意力权重可输出为热力图（注意力蒙版）。
  - 参数约 0.2M，4060 上单次前向 <0.5ms。

参考：VADv2（概率规划）、EMMA（多模态 LLM 轨迹生成）中“语言/场景 Token 交互”思想。
"""

import math

import torch
import torch.nn as nn


class VLAV4Module(nn.Module):
    """轻量 VLA 交叉注意力：语言 Query x 视觉 KV。"""

    def __init__(self, feature_dim: int = 256, lang_dim: int = 64):
        super().__init__()
        self.feature_dim = feature_dim
        self.lang_dim = lang_dim
        self.q_proj = nn.Linear(lang_dim, feature_dim)
        self.k_proj = nn.Linear(feature_dim, feature_dim)
        self.v_proj = nn.Linear(feature_dim, feature_dim)
        self.out_proj = nn.Linear(feature_dim, feature_dim)
        # 输出投影小随机初始化（保证门控能获得梯度），标量门初始 0：
        # 加载旧权重时 delta=0，保持恒等；训练时先开 gate，再学 out_proj。
        nn.init.normal_(self.out_proj.weight, std=0.01)
        nn.init.normal_(self.out_proj.bias, std=0.01)
        self.gate = nn.Parameter(torch.zeros(()))
        self.scale = 1.0 / math.sqrt(feature_dim)

    def forward(self, tokens: torch.Tensor, lang_emb: torch.Tensor):
        """tokens: (N, T, d)，lang_emb: (N, lang_dim)。
        返回 (delta, attn_weights)：delta 已含 gate（叠加到 fc1 特征），
        attn_weights 为 (N, T) 0~1 空间注意力。"""
        q = self.q_proj(lang_emb).unsqueeze(1)          # (N,1,d)
        k = self.k_proj(tokens)                          # (N,T,d)
        v = self.v_proj(tokens)                          # (N,T,d)
        attn = torch.softmax(
            q @ k.transpose(-2, -1) * self.scale, dim=-1)  # (N,1,T)
        out = attn @ v                                   # (N,1,d)
        delta = self.gate * self.out_proj(out).squeeze(1)  # (N,d)
        return delta, attn.squeeze(1)
