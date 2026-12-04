# -*- coding: utf-8 -*-
"""V4 安全优先智驾大模型：原版结构 + CBAM + FiLM VLA + VLA 交叉注意力 + 多候选轨迹头 + 轻量世界模型。

设计（2026-08-11）：
  - 以原版 DrivingNet 为基座（零改动），在 V3（CBAM + FiLM VLA）基础上新增：
      * token_proj：池化 4x4 特征 -> 16 个空间 Token (256)；
      * vla_attn：语言 Query x 视觉 Token 交叉注意力（单头，残差门控初始 0）；
      * candidate_head：K=8 多候选轨迹 + 置信度（零初始化 -> 全直行）；
      * world_model：GRU 潜空间动力学（残差门控初始 0 -> 持续预测）。
  - 加载原版/V3 权重时所有新模块保持恒等，主输出 40 维与原版布局完全一致。
  - 推理可用 return_aux=True 取轨迹/注意力/特征，交给安全风险场与世界模型 rollout。

参考：DiffusionDrive、VADv2、WorldVLA、DriveWorld-VLA、EMMA、华为 WEWA 安全风险场。
"""

import torch
import torch.nn as nn
import torchvision

from attention_v3 import CBAMBlock
from vla_v3 import VLAModule, N_DEFAULT_COMMANDS, DEFAULT_COMMAND, command_index
from vla_attention_v4 import VLAV4Module
from trajectory_head_v4 import CandidateTrajectoryHead
from world_model_v4 import WorldModelV4, next_feature_loss

FC1_DIM = 256
N_WP_DIMS = 2
CTRL_LINE_SCALE = 3.0


def _build_backbone(frame_stack: int) -> nn.Sequential:
    """与 model_v3 完全一致的 ResNet-18 骨干（前 6 层 + layer1..4）。"""
    try:
        net = torchvision.models.resnet18(
            weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
    except Exception:
        net = torchvision.models.resnet18(weights=None)
    if frame_stack > 1:
        old = net.conv1
        net.conv1 = nn.Conv2d(
            3 * frame_stack, old.out_channels,
            kernel_size=old.kernel_size, stride=old.stride,
            padding=old.padding, bias=False,
        )
        with torch.no_grad():
            net.conv1.weight.copy_(
                old.weight.repeat(1, frame_stack, 1, 1) / frame_stack)
    return nn.Sequential(*list(net.children())[:-2])


class DrivingNetV4(nn.Module):
    """原版 DrivingNet + CBAM(×4) + FiLM VLA + VLA 交叉注意力 + 候选轨迹 + 世界模型。"""

    def __init__(self, n_line_outputs=3, frame_stack=3, n_waypoints=9,
                 n_slip_outputs=6, n_commands=None, lang_dim=64,
                 n_candidates=8, v4_world_hidden=64):
        super().__init__()
        self.state_dim = 3
        self.fc1_dim = FC1_DIM
        self.n_line_outputs = n_line_outputs
        self.n_waypoints = n_waypoints
        self.n_slip_outputs = n_slip_outputs
        self.frame_stack = frame_stack
        self.ctrl_line_scale = CTRL_LINE_SCALE
        self.n_candidates = n_candidates

        # ---- 原版结构（键名与原版一致）----
        self.conv = _build_backbone(frame_stack)
        self.pool = nn.AdaptiveAvgPool2d((4, 4))
        self.fc1 = nn.Sequential(
            nn.Linear(512 * 4 * 4, FC1_DIM), nn.ReLU(inplace=True), nn.Dropout(0.3),
        )
        self.fc2 = nn.Sequential(
            nn.Linear(FC1_DIM + self.state_dim, 50), nn.ReLU(inplace=True),
            nn.Dropout(0.3),
        )
        self.steer_head = nn.Linear(50, 1)
        self.throttle_head = nn.Linear(50, 1)
        self.line_head = nn.Linear(FC1_DIM, n_line_outputs)
        self.wp_head = nn.Sequential(
            nn.Linear(FC1_DIM, 128), nn.ReLU(inplace=True), nn.Dropout(0.1),
            nn.Linear(128, N_WP_DIMS * n_waypoints),
        )
        self.wpspeed_head = nn.Sequential(
            nn.Linear(FC1_DIM + 1, 128), nn.ReLU(inplace=True), nn.Dropout(0.1),
            nn.Linear(128, n_waypoints),
        )
        self.slip_head = nn.Sequential(
            nn.Linear(50 + 2, 64), nn.ReLU(inplace=True), nn.Linear(64, n_slip_outputs),
        )
        ctrl_in = n_line_outputs + N_WP_DIMS * n_waypoints + n_waypoints + n_slip_outputs + 1
        self.ctrl_steer_mlp = nn.Sequential(
            nn.Linear(ctrl_in, 64), nn.ReLU(inplace=True),
            nn.Linear(64, 32), nn.ReLU(inplace=True),
            nn.Linear(32, 1),
        )
        self.ctrl_throttle_mlp = nn.Sequential(
            nn.Linear(ctrl_in, 64), nn.ReLU(inplace=True),
            nn.Linear(64, 32), nn.ReLU(inplace=True),
            nn.Linear(32, 1),
        )
        self.line_to_steer = nn.Linear(n_line_outputs, 1)
        nn.init.zeros_(self.line_to_steer.weight)
        nn.init.zeros_(self.line_to_steer.bias)

        # ---- V3 新增：CBAM 注意力（layer1~4 之后）----
        self.cbam = nn.ModuleList([
            CBAMBlock(64), CBAMBlock(128), CBAMBlock(256), CBAMBlock(512),
        ])
        self._cbam_hooks = []
        for layer_idx, cbam in zip((4, 5, 6, 7), self.cbam):
            hook = self.conv[layer_idx].register_forward_hook(self._make_cbam_hook(cbam))
            self._cbam_hooks.append(hook)

        # ---- V3 新增：FiLM VLA ----
        self.vla = VLAModule(
            n_commands=n_commands or N_DEFAULT_COMMANDS,
            lang_dim=lang_dim, feature_dim=FC1_DIM)

        # ---- V4 新增：空间 Token + VLA 交叉注意力 ----
        self.token_proj = nn.Conv2d(512, FC1_DIM, 1)
        self.vla_attn = VLAV4Module(FC1_DIM, lang_dim)

        # ---- V4 新增：多候选轨迹头 ----
        self.candidate_head = CandidateTrajectoryHead(
            feature_dim=FC1_DIM, state_dim=self.state_dim,
            n_candidates=n_candidates, n_points=n_waypoints, lang_dim=lang_dim)

        # ---- V4 新增：轻量世界模型 ----
        self.world_model = WorldModelV4(
            feature_dim=FC1_DIM, action_dim=2, lang_dim=lang_dim,
            hidden=v4_world_hidden)

    @staticmethod
    def _make_cbam_hook(cbam):
        def hook(_module, _inputs, output):
            return cbam(output)
        return hook

    # ---- VLA 辅助 ----

    def precompute_command_embeddings(self) -> torch.Tensor:
        idx = torch.arange(self.vla.n_commands, device=self.vla.embedding.weight.device)
        return self.vla.embed(idx)

    def command_embedding(self, command_idx) -> torch.Tensor:
        if not isinstance(command_idx, torch.Tensor):
            command_idx = torch.tensor(
                [command_index(command_idx)], device=self.vla.embedding.weight.device)
        return self.vla.embed(command_idx)

    # ---- 特征提取（世界模型自监督训练用）----

    def forward_features(self, image: torch.Tensor, lang_emb=None,
                         command_idx=None):
        """返回 (fc1_feature, spatial_tokens, attn_weights)。"""
        x = self.conv(image)
        pooled = self.pool(x)
        tokens = self.token_proj(pooled).flatten(2).transpose(1, 2)
        z = self.fc1(torch.flatten(pooled, 1))
        attn = None
        if lang_emb is not None:
            z = self.vla.modulate(z, lang_emb)
            delta, attn = self.vla_attn(tokens, lang_emb)
            z = z + delta
        elif command_idx is not None:
            emb = self.command_embedding(command_idx)
            z = self.vla.modulate(z, emb)
            delta, attn = self.vla_attn(tokens, emb)
            z = z + delta
        return z, tokens, attn

    def world_loss(self, z_t: torch.Tensor, action: torch.Tensor,
                   z_next: torch.Tensor, lang_emb=None) -> torch.Tensor:
        """世界模型自监督损失：预测 z_{t+1} 对比下一帧真实特征（stop-grad）。"""
        pred = self.world_model(z_t, action, lang_emb=lang_emb)
        return next_feature_loss(pred, z_next)

    # ---- 前向 ----

    def forward(self, image, state, action=None, ctrl_gt=None, ctrl_gt_mask=None,
                ctrl_line_mask=None, command_idx=None, lang_emb=None,
                return_aux=False):
        """主输出与原版/V3 完全一致的 40 维；
        return_aux=True 时返回 (pred, aux)，aux 含
        fc1/tokens/attn/traj/conf。"""
        n_line = self.n_line_outputs
        x = self.conv(image)
        pooled = self.pool(x)
        tokens = self.token_proj(pooled).flatten(2).transpose(1, 2)
        x = self.fc1(torch.flatten(pooled, 1))

        attn = None
        lang_for_head = lang_emb
        if lang_emb is not None:
            x = self.vla.modulate(x, lang_emb)
            delta, attn = self.vla_attn(tokens, lang_emb)
            x = x + delta
        elif command_idx is not None:
            emb = self.command_embedding(command_idx)
            lang_for_head = emb
            x = self.vla.modulate(x, emb)
            delta, attn = self.vla_attn(tokens, emb)
            x = x + delta

        # ---- 与原版完全一致的主干 ----
        line = torch.tanh(self.line_head(x))
        wp = self.wp_head(x)
        wpspd = state[:, :1] + self.wpspeed_head(torch.cat([x, state[:, :1]], dim=1))
        xc = torch.cat([x, state], dim=1)
        xc = self.fc2(xc)
        if action is None:
            action = torch.zeros(xc.shape[0], 2, device=xc.device, dtype=xc.dtype)
        slip = self.slip_head(torch.cat([xc, action], dim=1))
        steer = torch.tanh(self.steer_head(xc))
        throttle = torch.tanh(self.throttle_head(xc))

        scale = self.ctrl_line_scale
        line_d = line.detach() * scale
        geom = torch.cat([line_d, wp.detach(), wpspd.detach(), slip.detach()], dim=1)
        if ctrl_gt is not None:
            gt_line = ctrl_gt[:, :n_line] * scale
            gt_rest = ctrl_gt[:, n_line:]
            gt_scaled = torch.cat([gt_line, gt_rest], dim=1)
            if ctrl_gt_mask is not None:
                geom = ctrl_gt_mask * gt_scaled + (1.0 - ctrl_gt_mask) * geom
            if ctrl_line_mask is not None:
                lm = ctrl_line_mask
                geom = torch.cat([
                    lm * gt_line + (1.0 - lm) * geom[:, :n_line],
                    geom[:, n_line:],
                ], dim=1)
        ctrl_in = torch.cat([geom, state[:, :1]], dim=1)
        ctrl_steer = torch.tanh(
            self.ctrl_steer_mlp(ctrl_in) + self.line_to_steer(line.detach()))
        ctrl_throttle = torch.tanh(self.ctrl_throttle_mlp(ctrl_in))
        pred = torch.cat(
            [steer, throttle, line, wp, wpspd, slip, ctrl_steer, ctrl_throttle],
            dim=1)
        if not return_aux:
            return pred
        traj, conf = self.candidate_head(x, state, lang_emb=lang_for_head)
        aux = {
            "fc1": x,
            "tokens": tokens,
            "attn": attn,
            "traj": traj,
            "conf": conf,
        }
        return pred, aux

    # ---- 权重迁移 ----

    def load_original_weights(self, path: str, device="cpu") -> dict:
        """加载原版 DrivingNet 权重（model_30.pt 等）或 V3 权重。
        返回 {"missing","unexpected","ok"}；V4 新增模块缺失属正常。"""
        try:
            sd = torch.load(path, map_location=device, weights_only=True)
        except Exception:
            sd = torch.load(path, map_location=device, weights_only=False)
        if isinstance(sd, dict) and "model_state_dict" in sd:
            sd = sd["model_state_dict"]
        missing, unexpected = self.load_state_dict(sd, strict=False)
        allowed_missing = ("cbam.", "vla.", "vla_attn.", "candidate_head.",
                           "world_model.", "token_proj.")
        bad_missing = [k for k in missing
                       if not k.startswith(allowed_missing)]
        ok = not bad_missing and not unexpected
        print(f"[V4] 加载权重: {path}")
        print(f"[V4] 命中 {len(sd) - len(unexpected)} 键 / 缺失 {len(missing)} 键"
              f"（新增模块）/ 多余 {len(unexpected)} 键")
        if not ok:
            print(f"[V4] 警告: 非新增键缺失 {len(bad_missing)} 个 / 多余 {len(unexpected)} 个")
            for k in bad_missing[:10]:
                print(f"      missing: {k}")
            for k in unexpected[:10]:
                print(f"      unexpected: {k}")
        return {"missing": list(missing), "unexpected": list(unexpected), "ok": ok}
