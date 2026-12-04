# -*- coding: utf-8 -*-
"""V3 轻量 VLA（Vision-Language-Action）模块：预定义指令 + FiLM 调制。

与 V2 封存版 vla.py 是"同一思路、全新代码"，并做了简化：
  - 不再依赖 CLIP：8 条预定义指令用可学习 nn.Embedding（无新增依赖、可端到端训练）
  - FiLM 两层 MLP 最后一层零初始化：gamma=0、beta=0 -> 初始为恒等变换
  - 推理时指令嵌入可预计算，调制仅一次 Linear，延迟 <0.1ms

参考：Perez et al., "FiLM: Visual Reasoning with a General Conditioning Layer"
"""

import torch
import torch.nn as nn

# ---- 预定义驾驶指令集（顺序即编号）----
DRIVING_COMMANDS = [
    "follow the racing line",
    "drive at safe speed",
    "overtake the car ahead",
    "turn left",
    "turn right",
    "follow the blue driving line",
    "slow down for the corner",
    "accelerate on the straight",
]
N_DEFAULT_COMMANDS = len(DRIVING_COMMANDS)
DEFAULT_COMMAND = DRIVING_COMMANDS[0]


def command_index(name_or_idx) -> int:
    """把指令名或编号归一化为编号。非法输入回退到默认指令。"""
    if isinstance(name_or_idx, int):
        return name_or_idx if 0 <= name_or_idx < N_DEFAULT_COMMANDS else 0
    name = str(name_or_idx).strip().lower()
    for i, cmd in enumerate(DRIVING_COMMANDS):
        if cmd == name:
            return i
    return 0


class FiLMLayer(nn.Module):
    """Feature-wise Linear Modulation：output = features * (1 + gamma) + beta。"""

    def __init__(self, feature_dim: int, lang_dim: int = 64):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(lang_dim, feature_dim),
            nn.ReLU(inplace=True),
            nn.Linear(feature_dim, feature_dim * 2),
        )
        # 零初始化最后一层：gamma=0、beta=0 -> 恒等变换
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, features: torch.Tensor, lang_emb: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.mlp(lang_emb).chunk(2, dim=-1)
        return features * (1.0 + gamma) + beta


class VLAModule(nn.Module):
    """指令嵌入 + FiLM 调制。"""

    def __init__(self, n_commands: int = N_DEFAULT_COMMANDS,
                 lang_dim: int = 64, feature_dim: int = 256):
        super().__init__()
        self.n_commands = n_commands
        self.lang_dim = lang_dim
        self.embedding = nn.Embedding(n_commands, lang_dim)
        nn.init.normal_(self.embedding.weight, std=0.02)
        self.film = FiLMLayer(feature_dim, lang_dim)

    def embed(self, command_idx: torch.Tensor) -> torch.Tensor:
        return self.embedding(command_idx)

    def modulate(self, features: torch.Tensor,
                 lang_emb: torch.Tensor) -> torch.Tensor:
        return self.film(features, lang_emb)
