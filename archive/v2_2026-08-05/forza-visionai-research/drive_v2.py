# -*- coding: utf-8 -*-
"""drive_v2.py: DrivingNetV2 实时推理适配脚本。

基于原版 drive.py 修改, 关键变更点标注 [V2]:
  1. 导入 DrivingNetV2 替代 DrivingNet
  2. 新增 --command 参数 (语言指令)
  3. 模型文件 glob 改为 model_v2_*.pt
  4. 推理时预计算 lang_emb 并传入 forward
  5. 支持 --legacy-model 兼容原版权重

本文件仅包含与原版 drive.py 的差异部分。
完整运行需要将以下修改应用到原版 drive.py, 或将本文件与原版合并使用。

合并方式:
  cp drive.py drive_v2.py
  # 然后按照本文件中的 [V2] 标记逐处替换
"""

import argparse
import glob
import os
import re

import torch

# [V2] 替换原版第 34 行:
# 原版: from model import DrivingNet
# V2:   from model_v2 import DrivingNetV2, DEFAULT_COMMAND
from model_v2 import DrivingNetV2, DEFAULT_COMMAND


# [V2] 在 parse_args() 中新增参数 (原版第 85-110 行)
def parse_args_v2():
    """V2 参数解析: 在原版基础上增加语言指令相关参数。"""
    p = argparse.ArgumentParser(description="模型实时驾驶 V2 (CBAM + VLA)")

    # ---- 原版参数保持不变 ----
    p.add_argument("--window-name", default="极限竞速：地平线 4")
    p.add_argument("--model-dir", default="../data/models")
    p.add_argument("--model-file", default=None,
                   help="缺省取编号最大的 model_v2_N.pt")
    p.add_argument("--telemetry-ip", default="0.0.0.0")
    p.add_argument("--telemetry-port", type=int, default=5606)
    p.add_argument("--control-hz", type=float, default=30.0)
    p.add_argument("--toggle-key", default="f9")
    p.add_argument("--print-every", type=int, default=10)
    p.add_argument("--min-brake-speed", type=float, default=3.0)
    p.add_argument("--slow-brake-speed", type=float, default=25.0)
    p.add_argument("--slow-brake-throttle", type=float, default=0.25)
    p.add_argument("--slow-accel-scale", type=float, default=0.9)
    p.add_argument("--slow-brake-gain", type=float, default=1.1)
    p.add_argument("--steer-calib", default="../data/steer_calibration.json")
    p.add_argument("--overlay", action="store_true")
    p.add_argument("--cam-height", type=float, default=2.8)
    p.add_argument("--cam-back", type=float, default=6.5)
    p.add_argument("--cam-pitch-deg", type=float, default=8.0)
    p.add_argument("--cam-fov-deg", type=float, default=75.0)
    p.add_argument("--cam-save", default="../data/overlay_cam.json")
    p.add_argument("--broadcast", action="store_true")
    p.add_argument("--broadcast-port", type=int, default=8777)
    p.add_argument("--broadcast-host", default="127.0.0.1")

    # ---- V2 新增参数 ----
    p.add_argument("--command", default=DEFAULT_COMMAND,
                   help=f"语言指令 (默认: '{DEFAULT_COMMAND}')")
    p.add_argument("--legacy-model", action="store_true",
                   help="加载原版 DrivingNet 权重 (自动键名映射)")
    p.add_argument("--no-clip", action="store_true",
                   help="模型使用 learnable embedding (无 CLIP)")
    p.add_argument("--blue-line", action=argparse.BooleanOptionalAction, default=True,
                   help="沿蓝色引导线规则 (默认开启; --no-blue-line 关闭)")
    p.add_argument("--blue-line-gain", type=float, default=0.25,
                   help="蓝色引导线修正增益 (默认 0.25)")
    p.add_argument("--blue-line-sign", type=float, default=1.0,
                   help="引导线修正方向 (默认 1.0; 方向反了改 -1.0)")
    p.add_argument("--blue-line-ema", type=float, default=0.5,
                   help="引导线输入 EMA 系数 (默认 0.5; 0=不滤波)")
    p.add_argument("--output-smooth", type=float, default=0.6,
                   help="最终输出一阶低通系数 (默认 0.6; 0=关闭)")
    return p.parse_args()


# [V2] 替换原版第 440-462 行的模型加载逻辑
def load_model_v2(args, n_line_outputs, frame_stack, n_waypoints, n_slip_outputs,
                  meta, device):
    """V2 模型加载: DrivingNetV2 + 语言嵌入预计算。

    替换原版:
        model = DrivingNet(...)
        ...
        sd = torch.load(ckpt_path, ...)
        missing, unexpected = model.load_state_dict(sd, strict=False)
        model.eval()
    """
    use_clip = not args.no_clip

    # 实例化 V2 模型
    model = DrivingNetV2(
        n_line_outputs=n_line_outputs, frame_stack=frame_stack,
        n_waypoints=n_waypoints, n_slip_outputs=n_slip_outputs,
        use_clip=use_clip, lang_dim=512,
    ).to(device)

    # 查找模型文件
    if args.model_file:
        ckpt_path = os.path.join(args.model_dir, args.model_file)
    else:
        # [V2] glob 模式改为 model_v2_*.pt
        cands = glob.glob(os.path.join(args.model_dir, "model_v2_*.pt"))
        if not cands:
            # 回退到原版命名
            cands = glob.glob(os.path.join(args.model_dir, "model_*.pt"))
        if not cands:
            raise FileNotFoundError(f"{args.model_dir} 无 model_v2_*.pt 或 model_*.pt")
        ckpt_path = max(cands, key=lambda p: int(
            re.search(r"model(?:_v2)?_(\d+)\.pt$", p).group(1)))

    print(f"加载模型: {ckpt_path}")
    sd = torch.load(ckpt_path, map_location=device, weights_only=True)

    if args.legacy_model:
        # 原版权重: 使用 load_legacy_weights 自动映射
        print("  使用 legacy 权重映射模式")
        model.load_legacy_weights(ckpt_path)
    else:
        # V2 原生权重: 直接加载
        missing, unexpected = model.load_state_dict(sd, strict=False)
        if missing:
            print(f"  缺失参数: {len(missing)} 个")
        if unexpected:
            print(f"  未使用参数: {len(unexpected)} 个")

    model.eval()
    print(f"设备: {device}")

    # [V2] 预计算语言嵌入 (推理时只需一次)
    print(f"预计算语言嵌入: '{args.command}'")
    with torch.no_grad():
        lang_emb = model.precompute_lang_emb(args.command).to(device)
    print(f"  嵌入形状: {lang_emb.shape}")

    return model, lang_emb


# [V2] 替换原版第 583-584 行的推理调用
def inference_v2(model, image_t, state_t, action_t, lang_emb):
    """V2 推理: 传入预计算的 lang_emb。

    替换原版:
        with torch.no_grad():
            pred = model(image_t, state_t, action=action_t)[0].cpu().numpy()

    V2 版本:
        with torch.no_grad():
            pred = model(image_t, state_t, action=action_t,
                         lang_emb=lang_emb)[0].cpu().numpy()
    """
    with torch.no_grad():
        pred = model(image_t, state_t, action=action_t,
                     lang_emb=lang_emb)[0].cpu().numpy()
    return pred


# [V2] 动态切换指令示例 (可选功能)
class CommandManager:
    """运行时语言指令管理器。

    支持通过快捷键动态切换驾驶指令:
      F10: "follow the racing line" (默认, 追求最快圈速)
      F11: "drive at safe speed" (保守驾驶, 适合湿滑路面)
      F12: "overtake the car ahead" (超车模式)

    使用方式 (在主循环中):
        cmd_mgr = CommandManager(model, device)
        # 在键盘事件回调中:
        cmd_mgr.switch("drive at safe speed")
        # 在推理时:
        lang_emb = cmd_mgr.get_current_emb()
        pred = model(image_t, state_t, action=action_t, lang_emb=lang_emb)
    """

    COMMANDS = [
        "follow the racing line",
        "drive at safe speed",
        "overtake the car ahead",
        "brake early for corners",
        "follow the blue racing line",
    ]

    # 蓝色引导线指令复用已训练的 "follow the racing line" 嵌入,
    # 避免未训练指令破坏 FiLM 调制; 蓝色线行为由确定性规则 (drive.py) 实现
    EMBED_ALIASES = {
        "follow the blue racing line": "follow the racing line",
    }

    def __init__(self, model, device):
        self.model = model
        self.device = device
        self._cache = {}
        self._current = "follow the racing line"
        self._precompute_all()

    def _precompute_all(self):
        """预计算所有指令的嵌入。"""
        print("预计算所有语言指令嵌入...")
        with torch.no_grad():
            for cmd in self.COMMANDS:
                embed_cmd = self.EMBED_ALIASES.get(cmd, cmd)
                self._cache[cmd] = self.model.precompute_lang_emb(embed_cmd).to(device=self.device)
                print(f"  '{cmd}' -> {self._cache[cmd].shape}")

    def switch(self, command: str):
        """切换当前指令。"""
        if command not in self._cache:
            with torch.no_grad():
                embed_cmd = self.EMBED_ALIASES.get(command, command)
                self._cache[command] = self.model.precompute_lang_emb(embed_cmd).to(device=self.device)
        self._current = command
        print(f"[VLA] 切换指令: '{command}'")

    def get_current_emb(self) -> torch.Tensor:
        """获取当前指令的嵌入 (shape: [1, lang_dim])。"""
        return self._cache[self._current]

    @property
    def current_command(self) -> str:
        return self._current


# ============================================================
# 完整修改清单 (应用到原版 drive.py)
# ============================================================
"""
原版 drive.py 修改清单:

1. 第 34 行 (导入):
   - from model import DrivingNet
   + from model_v2 import DrivingNetV2, DEFAULT_COMMAND

2. 第 89 行 (参数, 在 --model-file 后添加):
   + p.add_argument("--command", default=DEFAULT_COMMAND,
   +                help=f"语言指令 (默认: '{DEFAULT_COMMAND}')")
   + p.add_argument("--legacy-model", action="store_true",
   +                help="加载原版 DrivingNet 权重")
   + p.add_argument("--no-clip", action="store_true",
   +                help="无 CLIP 模式")

3. 第 441-443 行 (模型实例化):
   - model = DrivingNet(
   -     n_line_outputs=n_line_outputs, frame_stack=frame_stack,
   -     n_waypoints=n_waypoints, n_slip_outputs=n_slip_outputs).to(device)
   + use_clip = not args.no_clip
   + model = DrivingNetV2(
   +     n_line_outputs=n_line_outputs, frame_stack=frame_stack,
   +     n_waypoints=n_waypoints, n_slip_outputs=n_slip_outputs,
   +     use_clip=use_clip, lang_dim=512).to(device)

4. 第 449 行 (glob 模式):
   - cands = glob.glob(os.path.join(args.model_dir, "model_*.pt"))
   + cands = glob.glob(os.path.join(args.model_dir, "model_v2_*.pt"))
   + if not cands:
   +     cands = glob.glob(os.path.join(args.model_dir, "model_*.pt"))

5. 第 453 行 (正则匹配):
   - ckpt_path = max(cands, key=lambda p: int(re.search(r"model_(\\d+)\\.pt$", p).group(1)))
   + ckpt_path = max(cands, key=lambda p: int(
   +     re.search(r"model(?:_v2)?_(\\d+)\\.pt$", p).group(1)))

6. 第 455-456 行 (权重加载):
   - sd = torch.load(ckpt_path, map_location=device, weights_only=True)
   - missing, unexpected = model.load_state_dict(sd, strict=False)
   + sd = torch.load(ckpt_path, map_location=device, weights_only=True)
   + if args.legacy_model:
   +     model.load_legacy_weights(ckpt_path)
   + else:
   +     missing, unexpected = model.load_state_dict(sd, strict=False)

7. 第 462 行后 (预计算语言嵌入):
   + # V2: 预计算语言嵌入
   + with torch.no_grad():
   +     lang_emb = model.precompute_lang_emb(args.command).to(device)
   + print(f"语言指令: '{args.command}'")

8. 第 583-584 行 (推理调用):
   - with torch.no_grad():
   -     pred = model(image_t, state_t, action=action_t)[0].cpu().numpy()
   + with torch.no_grad():
   +     pred = model(image_t, state_t, action=action_t,
   +                  lang_emb=lang_emb)[0].cpu().numpy()
"""


if __name__ == "__main__":
    print("本文件为 drive.py 的 V2 适配补丁, 请按照文件内注释合并到原版 drive.py")
    print("\n修改清单摘要:")
    print(__doc__)
