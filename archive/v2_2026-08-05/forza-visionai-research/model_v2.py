# -*- coding: utf-8 -*-
"""增强版 DrivingNet: 集成 CBAM 注意力 + 轻量 VLA。

在原有 DrivingNet 基础上:
  1. 骨干网络替换为 CBAMResNetBackbone (ResNet-18 + CBAM ×4)
  2. FC1 后插入 FiLM 调制层 (语言条件控制)
  3. 输出头结构完全保留，向后兼容原有输出格式

向后兼容:
  - 不提供 command 参数时，默认使用 "follow the racing line"
  - FiLM 最后一层零初始化，训练初期为恒等变换
  - 可通过 load_legacy_weights() 加载原版 DrivingNet 权重

新增参数量:
  - CBAM: ~28K (4 个模块 × 通道注意力 + 空间注意力)
  - FiLM: ~132K (512→256 + 256→512 两层 MLP)
  - 总计: ~160K，约为原模型的 6%
"""

import torch
import torch.nn as nn
import torchvision

from attention import CBAM
from vla import VLAController, DRIVING_COMMANDS

FC1_DIM = 256
N_WP_DIMS = 2
CTRL_LINE_SCALE = 3.0
DEFAULT_COMMAND = "follow the racing line"


class CBAMResNetBackbone(nn.Module):
    """ResNet-18 骨干网络，在每个 layer 组后插入 CBAM 注意力。

    结构: conv1 → bn1 → relu → maxpool →
          layer1 → CBAM(64) →
          layer2 → CBAM(128) →
          layer3 → CBAM(256) →
          layer4 → CBAM(512)
    """

    def __init__(self, frame_stack: int = 3, pretrained: bool = True):
        super().__init__()
        if pretrained:
            net = torchvision.models.resnet18(
                weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
        else:
            net = torchvision.models.resnet18(weights=None)

        # 适配多帧堆叠: 原版 conv1 只接收 3 通道 (单帧 RGB)，这里需要接收 3*frame_stack 通道
        if frame_stack > 1:
            old = net.conv1
            # 重建 conv1: 输入通道扩展为 3*frame_stack，其余参数沿用预训练配置
            net.conv1 = nn.Conv2d(
                3 * frame_stack, old.out_channels,
                kernel_size=old.kernel_size, stride=old.stride,
                padding=old.padding, bias=False,
            )
            with torch.no_grad():
                # 将预训练权重沿通道维重复 frame_stack 次，覆盖所有输入通道
                # 这样每个帧组都能复用 ImageNet 学到的 RGB 卷积核
                # 除以 frame_stack 是为了保持输出幅度不变: 重复后卷积输出会叠加 frame_stack 倍，
                # 除以 frame_stack 使单帧时的激活量级与多帧时一致，避免破坏后续 BN 的统计量
                net.conv1.weight.copy_(
                    old.weight.repeat(1, frame_stack, 1, 1) / frame_stack)

        self.conv1 = net.conv1
        self.bn1 = net.bn1
        self.relu = net.relu
        self.maxpool = net.maxpool
        self.layer1 = net.layer1
        self.layer2 = net.layer2
        self.layer3 = net.layer3
        self.layer4 = net.layer4

        # CBAM 注意力模块
        self.cbam1 = CBAM(64)
        self.cbam2 = CBAM(128)
        self.cbam3 = CBAM(256)
        self.cbam4 = CBAM(512)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)
        x = self.cbam1(self.layer1(x))
        x = self.cbam2(self.layer2(x))
        x = self.cbam3(self.layer3(x))
        x = self.cbam4(self.layer4(x))
        return x


class DrivingNetV2(nn.Module):
    """增强版 DrivingNet: CBAM 注意力 + VLA 语言条件控制。

    输出格式与原版 DrivingNet 完全一致:
        [steer, throttle, line, wp, wpspd, slip, ctrl_steer, ctrl_throttle]

    新增参数:
        command (str): 语言指令，默认 "follow the racing line"
        lang_emb (Tensor, optional): 预计算的语言嵌入，优先于 command
    """

    def __init__(self, n_line_outputs=3, frame_stack=3, n_waypoints=9,
                 n_slip_outputs=6, use_clip=True, lang_dim=512):
        super().__init__()
        self.state_dim = 3
        self.fc1_dim = FC1_DIM
        self.n_line_outputs = n_line_outputs
        self.n_waypoints = n_waypoints
        self.n_slip_outputs = n_slip_outputs
        self.frame_stack = frame_stack
        self.ctrl_line_scale = CTRL_LINE_SCALE

        # ---- CBAM 增强骨干 ----
        self.backbone = CBAMResNetBackbone(frame_stack=frame_stack, pretrained=True)
        self.pool = nn.AdaptiveAvgPool2d((4, 4))
        self.fc1 = nn.Sequential(
            nn.Linear(512 * 4 * 4, FC1_DIM), nn.ReLU(inplace=True), nn.Dropout(0.3),
        )

        # ---- VLA 语言条件控制 ----
        self.vla = VLAController(feature_dim=FC1_DIM, lang_dim=lang_dim, use_clip=use_clip)

        # ---- 输出头 (与原版完全一致) ----
        self.fc2 = nn.Sequential(
            nn.Linear(FC1_DIM + self.state_dim, 50), nn.ReLU(inplace=True), nn.Dropout(0.3),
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

    def forward(self, image, state, action=None, ctrl_gt=None, ctrl_gt_mask=None,
                ctrl_line_mask=None, command=DEFAULT_COMMAND, lang_emb=None):
        """前向推理。

        Args:
            image: (B, 3*frame_stack, H, W) 堆叠帧
            state: (B, 3) 车辆状态 [speed_norm, accel_z_norm, prev_throttle]
            action: (B, 2) 可选的历史动作 (训练用)
            ctrl_gt: (B, ctrl_in) 可选的控制 GT (训练用)
            ctrl_gt_mask: (B, 1) 可选的 GT 混合掩码
            ctrl_line_mask: (B, 1) 可选的路径线 GT 掩码
            command: str 语言指令 (默认 "follow the racing line")
            lang_emb: (B, lang_dim) 预计算语言嵌入，若提供则优先于 command

        Returns:
            (B, output_dim) 与原版 DrivingNet 输出格式一致
        """
        n_line = self.n_line_outputs

        # 视觉特征提取 (CBAM 增强)
        x = self.backbone(image)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = self.fc1(x)

        # VLA 语言条件调制 (FiLM)
        if lang_emb is not None:
            x = self.vla.modulate_with_emb(x, lang_emb)
        else:
            x = self.vla.modulate(x, command)

        # ---- 以下与原版 DrivingNet 完全一致 ----
        line = torch.tanh(self.line_head(x))
        wp = self.wp_head(x)
        wpspd = state[:, :1] + self.wpspeed_head(torch.cat([x, state[:, :1]], dim=1))
        x_state = torch.cat([x, state], dim=1)
        x_state = self.fc2(x_state)
        if action is None:
            action = torch.zeros(x_state.shape[0], 2, device=x_state.device, dtype=x_state.dtype)
        slip = self.slip_head(torch.cat([x_state, action], dim=1))
        steer = torch.tanh(self.steer_head(x_state))
        throttle = torch.tanh(self.throttle_head(x_state))

        # ---- 控制头 (ctrl_steer / ctrl_throttle) 计算 ----
        # 控制头以感知头的输出 (line/wp/wpspd/slip) 作为输入，做二次精修控制
        scale = self.ctrl_line_scale
        # detach 切断梯度: 控制头的损失不会反传到感知头，避免控制头干扰感知头的训练
        # 这样感知头只由各自的监督信号训练，控制头只学习"如何用好感知结果"
        line_d = line.detach() * scale
        geom = torch.cat([line_d, wp.detach(), wpspd.detach(), slip.detach()], dim=1)
        # Teacher forcing: 训练时可选地将真实标签 (GT) 混入控制头输入
        # 让控制头在训练阶段看到干净的 GT 几何信息，加速收敛、稳定训练
        # 推理时 ctrl_gt 为 None，自动跳过，控制头完全依赖模型自身预测
        if ctrl_gt is not None:
            gt_line = ctrl_gt[:, :n_line] * scale
            gt_rest = ctrl_gt[:, n_line:]
            gt_scaled = torch.cat([gt_line, gt_rest], dim=1)
            # ctrl_gt_mask: 控制整条 geom 向量的 GT/预测混合比例 (软掩码)
            if ctrl_gt_mask is not None:
                geom = ctrl_gt_mask * gt_scaled + (1.0 - ctrl_gt_mask) * geom
            # ctrl_line_mask: 仅对 line 部分做 GT/预测混合，其余维度仍用模型预测
            if ctrl_line_mask is not None:
                lm = ctrl_line_mask
                geom = torch.cat([
                    lm * gt_line + (1.0 - lm) * geom[:, :n_line],
                    geom[:, n_line:],
                ], dim=1)
        # 拼入速度作为额外条件，供控制头判断当前速度区间
        ctrl_in = torch.cat([geom, state[:, :1]], dim=1)
        # ctrl_steer = MLP(几何特征) + line_to_steer(line)
        # line_to_steer 零初始化，训练初期为 0，随训练逐步引入路径线对转向的直接约束
        ctrl_steer = torch.tanh(
            self.ctrl_steer_mlp(ctrl_in) + self.line_to_steer(line.detach()))
        # ctrl_throttle 仅依赖几何特征，不引入 line 的直连
        ctrl_throttle = torch.tanh(self.ctrl_throttle_mlp(ctrl_in))

        return torch.cat(
            [steer, throttle, line, wp, wpspd, slip, ctrl_steer, ctrl_throttle], dim=1)

    # ---- 权重迁移工具 ----

    def load_legacy_weights(self, legacy_path: str, strict: bool = False):
        """从原版 DrivingNet 权重文件加载兼容参数。

        原版权重键名以 'conv.' 开头 (nn.Sequential)，新版以 'backbone.' 开头。
        此方法自动做键名映射，CBAM 和 VLA 参数保持初始化状态。

        Args:
            legacy_path: 原版 .pt 文件路径
            strict: 是否严格匹配 (默认 False，允许部分加载)
        """
        try:
            # 优先安全加载 (纯张量 dict); 旧版 checkpoint 含非张量对象时回退
            legacy = torch.load(legacy_path, map_location='cpu', weights_only=True)
        except Exception:
            legacy = torch.load(legacy_path, map_location='cpu', weights_only=False)
        if 'model_state_dict' in legacy:
            legacy = legacy['model_state_dict']

        # 键名映射: 原版骨干网络用 nn.Sequential 组织，键名形如 "conv.0.weight"
        # 新版骨干网络用 CBAMResNetBackbone (具名属性)，键名形如 "backbone.conv1.weight"
        # 需要把 Sequential 的数字索引翻译为具名层名
        new_state = {}
        for k, v in legacy.items():
            # 骨干网络键名映射: "conv.{idx}.xxx" → "backbone.{layer_name}.xxx"
            # 原版 Sequential 顺序: 0=conv1, 1=bn1, 2=relu, 3=maxpool, 4-7=layer1-4
            if k.startswith('conv.'):
                rest = k.split('.')
                idx = int(rest[1])
                layer_map = {0: 'conv1', 1: 'bn1', 2: 'relu', 3: 'maxpool',
                             4: 'layer1', 5: 'layer2', 6: 'layer3', 7: 'layer4'}
                if idx in layer_map:
                    new_key = f'backbone.{layer_map[idx]}'
                    # 若键名还带子层后缀 (如 "conv.4.0.conv1.weight")，原样拼接
                    if len(rest) > 2:
                        new_key += '.' + '.'.join(rest[2:])
                    new_state[new_key] = v
            # fc1, fc2, 各输出头: 新旧版命名一致，直接保留
            # 排除 vla.* : 旧版权重不含 VLA，避免误加载无关键
            elif not k.startswith('vla.'):
                new_state[k] = v

        missing, unexpected = self.load_state_dict(new_state, strict=False)
        print(f"[V2] 从原版权重加载: {len(new_state)} 个参数")
        print(f"  缺失 (CBAM+VLA 新增): {len(missing)}")
        print(f"  未使用: {len(unexpected)}")
        return missing, unexpected

    # ---- 推理辅助 ----

    def precompute_lang_emb(self, command: str) -> torch.Tensor:
        """预计算语言嵌入 (推理时每条指令只需调用一次)。"""
        return self.vla.get_lang_emb(command)

    def get_param_groups(self, lr_backbone=1e-4, lr_new=1e-3):
        """获取参数组 (不同学习率)。

        骨干网络 (含 CBAM) 使用较低学习率，
        VLA FiLM 和输出头使用较高学习率。
        """
        backbone_params = []
        new_params = []

        for name, param in self.named_parameters():
            # 跳过冻结参数 (如 CLIP 文本编码器)，不参与优化
            if not param.requires_grad:
                continue
            # 预训练骨干 (backbone.*) 和 CLIP 编码器使用低学习率
            # 原因: 这些参数已具备良好的特征提取能力，高学习率会破坏预训练知识
            # CBAM 虽是新模块，但紧贴骨干、依赖骨干特征，也用低学习率微调更稳定
            if name.startswith('backbone.') or name.startswith('vla.language_encoder.clip_model'):
                backbone_params.append(param)
            # 其余新增模块 (FiLM、输出头、控制头) 从零或随机初始化，需要高学习率快速收敛
            else:
                new_params.append(param)

        return [
            {'params': backbone_params, 'lr': lr_backbone},
            {'params': new_params, 'lr': lr_new},
        ]
