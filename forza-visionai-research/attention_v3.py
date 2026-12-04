# -*- coding: utf-8 -*-
"""V3 注意力模块：CBAM（通道 + 空间注意力）+ 零初始化残差门。

与 V2 封存版 attention.py 是"同一思路、全新代码"：
  - 通道注意力：avg-pool 与 max-pool 双路 → 共享 1x1 卷积 MLP → sigmoid
  - 空间注意力：通道维 avg/max → 7x7 卷积 → sigmoid
  - 残差门 gate（标量，初始 0）：out = x + gate * x * ca * sa
    保证加载原版权重时注意力初始为恒等变换，不破坏原版行为。

参考：Woo et al., "CBAM: Convolutional Block Attention Module", ECCV 2018
"""

import torch
import torch.nn as nn


class ChannelAttention(nn.Module):
    """通道注意力：学习"关注哪些特征通道"。"""

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        mid = max(channels // reduction, 4)
        self.shared_mlp = nn.Sequential(
            nn.Conv2d(channels, mid, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, channels, 1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = self.shared_mlp(x.mean(dim=(2, 3), keepdim=True))
        mx = self.shared_mlp(x.amax(dim=(2, 3), keepdim=True))
        return torch.sigmoid(avg + mx)


class SpatialAttention(nn.Module):
    """空间注意力：学习"关注哪个位置"。"""

    def __init__(self, kernel_size: int = 7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = x.mean(dim=1, keepdim=True)
        mx = x.amax(dim=1, keepdim=True)
        return torch.sigmoid(self.conv(torch.cat([avg, mx], dim=1)))


class CBAMBlock(nn.Module):
    """CBAM 块：通道注意力 → 空间注意力，叠加零初始化残差门。"""

    def __init__(self, channels: int, reduction: int = 16, kernel_size: int = 7):
        super().__init__()
        self.channel_attn = ChannelAttention(channels, reduction)
        self.spatial_attn = SpatialAttention(kernel_size)
        # 标量残差门：初始 0 -> out = x（恒等），随训练逐步开启注意力
        self.gate = nn.Parameter(torch.zeros(()))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn = x * self.channel_attn(x)
        attn = attn * self.spatial_attn(attn)
        return x + self.gate * attn
