# -*- coding: utf-8 -*-
"""V3 驾驶模型：原版 DrivingNet 结构 + CBAM 注意力 + FiLM VLA。

设计原则（2026-08-07）：
  - 原版 model.py 零改动；本文件是独立新模块。
  - 与原版完全相同的模块命名与结构，因此 model_30.pt 的键名 1:1 兼容，
    加载后缺失键只可能是新增的 cbam.* / vla.*。
  - CBAM 通过 forward hook 挂载在 conv[4..7]（layer1~4 输出处），
    不改变原版 conv 的 Sequential 结构；残差门初始为 0 -> 恒等。
  - FiLM 最后一层零初始化 -> 初始恒等；加载原版权重后行为与原版一致。
  - 输出布局 40 维与原版完全一致：
    [steer, throttle, line(3), wp(18), wpspd(9), slip(6), ctrl_steer, ctrl_throttle]
"""

import torch
import torch.nn as nn
import torchvision

from attention_v3 import CBAMBlock
from vla_v3 import VLAModule, N_DEFAULT_COMMANDS, DEFAULT_COMMAND, command_index

FC1_DIM = 256
N_WP_DIMS = 2
CTRL_LINE_SCALE = 3.0


def _build_backbone(frame_stack: int) -> nn.Sequential:
    """构造与原版 model.py 完全一致的 conv Sequential。"""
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


class DrivingNetV3(nn.Module):
    """原版 DrivingNet + CBAM(×4) + FiLM VLA。"""

    def __init__(self, n_line_outputs=3, frame_stack=3, n_waypoints=9,
                 n_slip_outputs=6, n_commands=None, lang_dim=64):
        super().__init__()
        self.state_dim = 3
        self.fc1_dim = FC1_DIM
        self.n_line_outputs = n_line_outputs
        self.n_waypoints = n_waypoints
        self.n_slip_outputs = n_slip_outputs
        self.frame_stack = frame_stack
        self.ctrl_line_scale = CTRL_LINE_SCALE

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

    @staticmethod
    def _make_cbam_hook(cbam):
        def hook(_module, _inputs, output):
            return cbam(output)
        return hook

    # ---- VLA 辅助 ----

    def precompute_command_embeddings(self) -> torch.Tensor:
        """返回全部指令嵌入 (N, lang_dim)，供推理时一次性取用。"""
        idx = torch.arange(self.vla.n_commands, device=self.vla.embedding.weight.device)
        return self.vla.embed(idx)

    def command_embedding(self, command_idx) -> torch.Tensor:
        if not isinstance(command_idx, torch.Tensor):
            command_idx = torch.tensor(
                [command_index(command_idx)], device=self.vla.embedding.weight.device)
        return self.vla.embed(command_idx)

    # ---- 前向 ----

    def forward(self, image, state, action=None, ctrl_gt=None, ctrl_gt_mask=None,
                ctrl_line_mask=None, command_idx=None, lang_emb=None):
        """与原版 forward 一致，另支持 command_idx / lang_emb 两个可选参数。

        都不提供时（--no-vla / 加载原版权重对比）行为与原版完全相同。
        """
        n_line = self.n_line_outputs
        x = self.conv(image)          # CBAM 经 hook 自动施加
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = self.fc1(x)

        # FiLM 语言条件调制（可选）
        if lang_emb is not None:
            x = self.vla.modulate(x, lang_emb)
        elif command_idx is not None:
            emb = self.command_embedding(command_idx)
            x = self.vla.modulate(x, emb)

        # ---- 以下与原版完全一致 ----
        line = torch.tanh(self.line_head(x))
        wp = self.wp_head(x)
        wpspd = state[:, :1] + self.wpspeed_head(torch.cat([x, state[:, :1]], dim=1))
        x = torch.cat([x, state], dim=1)
        x = self.fc2(x)
        if action is None:
            action = torch.zeros(x.shape[0], 2, device=x.device, dtype=x.dtype)
        slip = self.slip_head(torch.cat([x, action], dim=1))
        steer = torch.tanh(self.steer_head(x))
        throttle = torch.tanh(self.throttle_head(x))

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
        return torch.cat(
            [steer, throttle, line, wp, wpspd, slip, ctrl_steer, ctrl_throttle], dim=1)

    # ---- 权重迁移 ----

    def load_original_weights(self, path: str, device="cpu") -> dict:
        """加载原版 DrivingNet 权重（model_30.pt 等）。

        返回 {"missing": [...], "unexpected": [...], "ok": bool}。
        原版键全部命中；缺失键应仅限新增的 cbam.* / vla.*。
        """
        try:
            sd = torch.load(path, map_location=device, weights_only=True)
        except Exception:
            sd = torch.load(path, map_location=device, weights_only=False)
        if isinstance(sd, dict) and "model_state_dict" in sd:
            sd = sd["model_state_dict"]
        missing, unexpected = self.load_state_dict(sd, strict=False)
        allowed_missing = ("cbam.", "vla.")
        bad_missing = [k for k in missing
                       if not k.startswith(allowed_missing)]
        ok = not bad_missing and not unexpected
        print(f"[V3] 加载原版权重: {path}")
        print(f"[V3] 命中 {len(sd) - len(unexpected)} 键 / 缺失 {len(missing)} 键"
              f"（新增模块）/ 多余 {len(unexpected)} 键")
        if not ok:
            print(f"[V3] 警告: 非新增键缺失 {len(bad_missing)} 个 / 多余 {len(unexpected)} 个")
            for k in bad_missing[:10]:
                print(f"      missing: {k}")
            for k in unexpected[:10]:
                print(f"      unexpected: {k}")
        return {"missing": list(missing), "unexpected": list(unexpected), "ok": ok}
