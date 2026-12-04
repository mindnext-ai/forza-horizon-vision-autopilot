#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""一键脚本环境检查 (train.bat / start.bat 共用)。
用法: python check_env.py [train|infer]
退出码 = 失败项数量。
"""
import os
import shutil
import subprocess
import sys

_args = sys.argv[1:]
MODE = "train"
if "--mode" in _args:
    _i = _args.index("--mode")
    if _i + 1 < len(_args) and _args[_i + 1] in ("train", "infer"):
        MODE = _args[_i + 1]
elif _args and _args[0] in ("train", "infer"):
    MODE = _args[0]
BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(BASE, ".."))
DATA = os.path.join(ROOT, "data")
DATASET = os.path.join(DATA, "dataset")
MODELS_V2 = os.path.join(DATA, "models", "run_v2")
MODELS_LEGACY = os.path.join(DATA, "models", "run")

fails = 0


def ok(text):
    print(f"[OK] {text}")


def warn(text):
    print(f"[警告] {text}")


def fail(text):
    print(f"[失败] {text}")


ok(f"Python {sys.version.split()[0]}")

conda = shutil.which("conda")
if conda:
    try:
        r = subprocess.run([conda, "env", "list"], capture_output=True, text=True, timeout=30)
        if "forza-visionai" in r.stdout:
            ok("conda 环境 forza-visionai 存在")
        else:
            warn("conda 环境 'forza-visionai' 不存在 (使用系统 Python 继续)")
    except Exception:
        warn("无法枚举 conda 环境 (使用系统 Python 继续)")
else:
    warn("未找到 conda (使用系统 Python 继续)")

deps = ["torch", "cv2", "numpy", "pandas"]
if MODE == "infer":
    deps += ["vgamepad", "keyboard", "windows_capture", "open_clip"]
for d in deps:
    try:
        __import__(d)
        ok(f"依赖 {d}")
    except Exception:
        fail(f"缺少依赖 {d}")
        fails += 1

if MODE == "train":
    idx = os.path.join(DATASET, "index.csv")
    if os.path.isfile(idx):
        ok(f"index.csv ({os.path.getsize(idx):,} bytes)")
    else:
        fail(f"未找到 index.csv: {idx}")
        fails += 1
    img = os.path.join(DATASET, "images")
    if os.path.isdir(img):
        ok(f"images/ ({len(os.listdir(img))} 个文件)")
    else:
        fail(f"未找到 images/: {img}")
        fails += 1
    sm = os.path.join(DATA, "steer_map.json")
    if os.path.isfile(sm):
        ok("steer_map.json")
    else:
        warn(f"未找到 steer_map.json: {sm}")
    legacy = os.path.join(MODELS_LEGACY, "model_30.pt")
    if os.path.isfile(legacy):
        ok(f"原版权重 model_30.pt ({os.path.getsize(legacy) // 1024 // 1024} MB, 模式1热启动可用)")
    else:
        warn("未找到原版权重 data/models/run/model_30.pt (模式1热启动不可用)")

try:
    import torch
    if torch.cuda.is_available():
        ok(f"CUDA 可用 - {torch.cuda.get_device_name(0)}")
    else:
        fail("CUDA 不可用 (训练/推理将使用 CPU, 极慢)")
        fails += 1
except Exception:
    fail("无法导入 torch 检查 CUDA")
    fails += 1

if MODE == "infer":
    try:
        import vgamepad
        pad = vgamepad.VX360Gamepad()
        pad.reset()
        pad.update()
        ok("虚拟手柄 vgamepad 可用")
    except Exception as e:
        fail(f"虚拟手柄初始化失败: {e}")
        fails += 1
    r = subprocess.run(["reg", "query", r"HKLM\SYSTEM\CurrentControlSet\Services\ViGEmBus"],
                       capture_output=True)
    if r.returncode == 0:
        ok("ViGEmBus 驱动已安装")
    else:
        fail("未检测到 ViGEmBus 驱动")
        fails += 1
    if os.path.isdir(MODELS_V2):
        v2 = sorted(f for f in os.listdir(MODELS_V2) if f.startswith("model_v2_") and f.endswith(".pt"))
        if v2:
            ok(f"V2 模型: {v2[-1]}")
        else:
            warn("未找到 V2 模型 (先运行 train.bat 训练)")
    else:
        warn(f"未找到 V2 模型目录: {MODELS_V2}")
    if os.path.isdir(MODELS_LEGACY):
        lg = sorted(f for f in os.listdir(MODELS_LEGACY) if f.startswith("model_") and f.endswith(".pt"))
        if lg:
            ok(f"原版权重: {lg[-1]} (模式4兼容推理可用)")
        else:
            warn("未找到原版权重 (模式4不可用)")
    else:
        warn(f"未找到原版权重目录: {MODELS_LEGACY}")
    cal = os.path.join(DATA, "steer_calibration.json")
    if os.path.isfile(cal):
        ok("steer_calibration.json")
    else:
        warn("未找到 steer_calibration.json")

print()
if fails:
    print(f"检测到 {fails} 个问题, 部分功能可能受限。")
else:
    print("所有检查通过!")
sys.exit(min(fails, 255))
