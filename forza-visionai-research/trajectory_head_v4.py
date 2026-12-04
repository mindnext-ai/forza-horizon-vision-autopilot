# -*- coding: utf-8 -*-
"""V4 多候选轨迹头（K=8）+ 匹配损失。

设计（2026-08-11）：
  - 借鉴 VADv2 / DiffusionDrive 的“多模态轨迹 + 置信度”思路，但去掉扩散采样，直接输出
    K 条固定长度轨迹（9 航点，lat/fwd 车辆系，归一化单位）与 K 个置信度 logits。
  - 训练用“赢家通吃”匹配：每条候选与 GT 算 L1，软分配（softmax(-d*tau)）作为匹配权重；
    置信度学习 argmin 的那条候选。
  - 输出层零初始化：加载旧权重时候选轨迹全部为 0（直行），置信度均匀，天然安全。
  - 推理时轨迹选择交给 safety_field_v4（安全风险场），不以最高置信度直接执行。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CandidateTrajectoryHead(nn.Module):
    """fc1 特征 + 状态 (+ 语言意图) -> K 条候选轨迹 (N,K,T,2) 与置信度 logits (N,K)。

    P1 增强（2026-08-13）：
      - 可学习锚点 anchors (K,T,2)：输出 = 锚点 + 相对偏移。锚点初始 0（加载旧权重恒等），
        训练后随匹配损失 + 多样性正则分化出多模态（DiffusionDrive 确定性版）。
      - 意图嵌入 lang_proj：语言指令投影后拼进 net 输入，让语言直连候选头（MindVLA-U1
        意图 token 思想），而非只经 fc1 间接调制。
    """

    def __init__(self, feature_dim: int = 256, state_dim: int = 3,
                 n_candidates: int = 8, n_points: int = 9, wp_dim: int = 2,
                 hidden: int = 128, lang_dim: int = None):
        super().__init__()
        self.n_candidates = n_candidates
        self.n_points = n_points
        self.wp_dim = wp_dim
        self.lang_dim = lang_dim
        in_dim = feature_dim + state_dim
        self.lang_proj = None
        if lang_dim is not None:
            self.lang_proj = nn.Linear(lang_dim, hidden)
            nn.init.normal_(self.lang_proj.weight, std=0.01)
            nn.init.normal_(self.lang_proj.bias, std=0.01)
            in_dim += hidden
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden),
            nn.ReLU(inplace=True),
        )
        self.traj_out = nn.Linear(hidden, n_candidates * n_points * wp_dim)
        self.conf_out = nn.Linear(hidden, n_candidates)
        # 轨迹输出极小随机初始化（初始近似直行、且梯度可达），置信度零初始化（均匀）
        nn.init.normal_(self.traj_out.weight, std=0.002)
        nn.init.normal_(self.traj_out.bias, std=0.002)
        nn.init.zeros_(self.conf_out.weight)
        nn.init.zeros_(self.conf_out.bias)
        # 可学习锚点：初始 0（直行先验），训练后分化
        self.anchors = nn.Parameter(torch.zeros(n_candidates, n_points, wp_dim))

    def forward(self, feature: torch.Tensor, state: torch.Tensor,
                lang_emb: torch.Tensor = None):
        """feature: (N,d)，state: (N,s)，lang_emb: (N,lang_dim) 或 None。返回 (traj, conf)。"""
        parts = [feature, state]
        if self.lang_proj is not None:
            if lang_emb is not None:
                parts.append(self.lang_proj(lang_emb))
            else:
                # 缺省语言时补零，保持 net 输入维度一致（条件缺省的标准做法）
                parts.append(torch.zeros(
                    feature.shape[0], self.lang_proj.out_features,
                    device=feature.device, dtype=feature.dtype))
        h = self.net(torch.cat(parts, dim=-1))
        delta = self.traj_out(h).view(
            -1, self.n_candidates, self.n_points, self.wp_dim)
        traj = self.anchors + delta
        conf = self.conf_out(h)
        return traj, conf


def trajectory_matching_loss(pred_traj: torch.Tensor, gt_wp: torch.Tensor,
                             wp_mask: torch.Tensor, conf_logits: torch.Tensor,
                             temperature: float = 2.0,
                             conf_scale: float = 1.0,
                             diversity_weight: float = 0.1,
                             diversity_margin: float = 0.05,
                             safety_weight: float = 0.0,
                             safety_lat_limit: float = 0.10) -> torch.Tensor:
    """多候选匹配损失。

    pred_traj: (N,K,T,2)，gt_wp: (N,T,2)，wp_mask: (N,1) 或 (N,)，
    conf_logits: (N,K)。
    - 每条候选与 GT 的掩码 L1 距离 d；
    - 软分配 p = softmax(-d*tau)。tau 不宜过大（原 8.0 近乎 winner-take-all，
      只训练一条候选，其余 K-1 条塌缩成"最直"的垃圾轨迹）；轨迹损失 = sum(p.detach()*d)；
    - 置信度软目标：KL(log_softmax(conf) ‖ p)，校准（VADv2 概率规划）；
    - 多样性正则：鼓励候选轨迹近场横向分散，防止 K 条塌缩到同一条；
    - 冲突损失（VADv2 L_conflict 简化）：近场横向偏移超限的候选加罚，
      压低"压线/贴墙"候选的概率（安全约束注入训练，默认关闭）。
    """
    if wp_mask.dim() == 1:
        wp_mask = wp_mask.unsqueeze(1)
    mask = wp_mask.unsqueeze(1).unsqueeze(-1)          # (N,1,1,1)
    n_valid = wp_mask.sum(dim=1, keepdim=True).clamp(min=1.0)  # (N,1)
    diff = (pred_traj - gt_wp.unsqueeze(1)).abs() * mask
    d = diff.sum(dim=(-2, -1)) / n_valid               # (N,K)
    p = torch.softmax(-d * temperature, dim=1).detach()
    traj_loss = (p * d).sum(dim=1).mean()
    # 软目标：置信度对齐"匹配概率" p（softmax(-d·tau)），用 KL 而非硬 argmin CE。
    # 硬 argmin 会让置信度过自信（one-hot 正样本），软 KL 校准更好（VADv2 概率规划）。
    conf_loss = F.kl_div(
        F.log_softmax(conf_logits, dim=1), p, reduction="batchmean")
    loss = traj_loss + conf_scale * conf_loss
    if diversity_weight > 0:
        # 近场（前 3 个航点）横向两两距离，惩罚过近 -> 鼓励多模态
        near_lat = pred_traj[..., :3, 0]               # (N,K,3)
        pw = (near_lat.unsqueeze(2) - near_lat.unsqueeze(1)).abs().mean(dim=-1)  # (N,K,K)
        k = pred_traj.shape[1]
        off = ~torch.eye(k, dtype=torch.bool, device=pred_traj.device)
        div = torch.relu(diversity_margin - pw.masked_select(off)).mean()
        loss = loss + diversity_weight * div
    if safety_weight > 0:
        # 冲突损失：近场（前 2 航点，弧距 8/12m）横向偏移超限的候选加罚。
        # safety_lat_limit 为归一化单位（默认 0.10 ≈ 5m），正常弯道近场远低于此值。
        near_lat = pred_traj[..., :2, 0]               # (N,K,2)
        violation = torch.relu(near_lat.abs() - safety_lat_limit).mean(dim=-1)  # (N,K)
        loss = loss + safety_weight * violation.mean()
    return loss, d
