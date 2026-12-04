# -*- coding: utf-8 -*-
"""端到端冒烟测试 (需 torch 已安装): 模型前向 + 驾驶管线闭环, 纯 CPU。"""
import os, sys, time
import numpy as np
import torch

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "forza-visionai-research")
sys.path.insert(0, SRC)

FAIL = []

def check(name, cond, detail=""):
    status = "PASS" if cond else "FAIL"
    if not cond:
        FAIL.append(name)
    print(f"  [{status}] {name} {detail}")

# 1. DrivingNetV2 前向 (无 CLIP -> learnable embedding, 无预训练权重)
from model_v2 import DrivingNetV2
model = DrivingNetV2(frame_stack=3, n_waypoints=9, n_slip_outputs=6, use_clip=False)
model.eval()
B = 2
img = torch.randn(B, 9, 180, 320)
state = torch.randn(B, 3)
action = torch.randn(B, 2)
with torch.no_grad():
    out = model(img, state, action=action, command="follow the racing line")
check("model forward shape", out.shape == (B, 40), f"got {tuple(out.shape)}")
check("model output finite", bool(torch.isfinite(out).all()))

# 2. 扩散头: 训练损失 + 推理 refine
from diffusion_head import DiffusionTrajectoryRefiner
ref = DiffusionTrajectoryRefiner(traj_dim=2, cond_dim=259, num_steps=2, device="cpu")
cond = torch.randn(B, 259)
gt = torch.randn(B, 2)
loss = ref.compute_loss(out[:, -2:].detach(), gt, cond)
check("diffusion loss finite", bool(torch.isfinite(loss)), f"loss={loss.item():.4f}")
with torch.no_grad():
    refined = ref.refine(out[0, -2:].detach(), cond[0], num_steps=2)
check("diffusion refine shape", refined.shape == (2,), f"got {tuple(refined.shape)}")
check("diffusion refine in [-1,1]", bool((refined.abs() <= 1.0 + 1e-6).all()))

# 3. 完整管线闭环 (disable diffusion to keep CPU fast, 启用安全/平滑/增益/状态估计)
from driving_pipeline import DrivingPipeline, PipelineConfig
cfg = PipelineConfig(enable_diffusion=False, enable_safety=True, enable_smoother=True,
                     enable_speed_adaptive_gain=True, enable_state_estimator=True,
                     enable_steer_map_learner=True, enable_latency_compensation=True,
                     device="cpu")
pipeline = DrivingPipeline(cfg)
pred = out[0].detach().numpy()
state_dict = {"speed": 25.0, "yaw_rate": 0.2, "slip_front": 0.5, "slip_rear": 0.3,
              "wp_valid": 1.0, "a_long": 0.0, "n_line_outputs": 3, "n_waypoints": 9,
              "n_slip_outputs": 6}
t0 = time.time()
results = []
for i in range(60):
    r = pipeline.process(pred, None, dict(state_dict, speed=25.0 + (i % 5) * 0.1),
                         timestamp=t0 + i / 30.0)
    results.append(r)
    assert np.isfinite(r.steer) and np.isfinite(r.throttle)
check("pipeline 60 frames finite", True)
check("pipeline steer in [-1,1]", all(-1 <= r.steer <= 1 for r in results))
check("pipeline safety reasons type", isinstance(results[-1].safety_reasons, list))
stats = pipeline.get_stats()
check("pipeline stats populated", "safety" in stats and "state_estimator" in stats)
check("safety intervention_rate sane", 0 <= stats["safety"]["intervention_rate"] <= 1.0)

# 3.5 扩散开启的完整管线 (回归: refine 条件维度兼容)
from driving_pipeline import DrivingPipeline, PipelineConfig
cfg_diff = PipelineConfig(enable_diffusion=True, enable_safety=True, enable_smoother=True,
                          enable_speed_adaptive_gain=True, enable_state_estimator=True,
                          enable_steer_map_learner=True, enable_latency_compensation=True,
                          device="cpu")
pipeline_diff = DrivingPipeline(cfg_diff)
cond_t = torch.randn(1, 259)
r = pipeline_diff.process(pred, cond_t, state_dict, timestamp=t0 + 0.1)
check("pipeline diffusion enabled runs", np.isfinite(r.steer) and np.isfinite(r.throttle),
      f"steer={r.steer:.3f} thr={r.throttle:.3f}")

# 4. drive.py 可导入 (不启动主循环)
import importlib
import drive
check("drive.py imports", True)

print(f"\n=== {'ALL PASS' if not FAIL else f'{len(FAIL)} FAILED: {FAIL}'} ===")
sys.exit(1 if FAIL else 0)
