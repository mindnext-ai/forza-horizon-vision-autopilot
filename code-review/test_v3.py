# -*- coding: utf-8 -*-
"""V3 系统测试：安全逻辑单测（纯 numpy）+ 模型/管道端到端冒烟（需 torch）。

运行:
  python test_v3.py            # 全部
  python test_v3.py --unit     # 仅安全逻辑单测（无 torch 依赖）
"""

import os
import sys
import time

import cv2
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "forza-visionai-research")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from safety_v3 import (BlueLineConfig, BlueLineRule, GainConfig, OutputSmoother,
                       SafetyCheckerV3, SafetyConfig, SpeedGain, InterventionLevel)
from vla_v3 import command_index, DRIVING_COMMANDS, N_DEFAULT_COMMANDS
from attention_viz import (
    GradCAM, colorize_heatmap, detect_blue_line, lane_corridor, risk_color,
)
from detector_v3 import (
    box_color, danger_color, danger_heatmap, danger_score,
)

PASS = 0
FAIL = 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  [OK] {name}")
    else:
        FAIL += 1
        print(f"  [FAIL] {name} {detail}")


def make_pred(ctrl_steer=0.0, ctrl_throttle=0.2, n_line=3, n_wp=9, n_slip=6,
              wpspd_mps=None, slip_raw=None):
    """构造 40 维模型输出（与原版布局一致）。"""
    arr = np.zeros(2 + n_line + 2 * n_wp + n_wp + n_slip + 2, dtype=np.float64)
    arr[0], arr[1] = 0.1, 0.2
    arr[2:2 + n_line] = 0.0
    wpspd_base = 2 + n_line + 2 * n_wp
    if wpspd_mps is not None:
        arr[wpspd_base:wpspd_base + n_wp] = np.asarray(wpspd_mps) / 100.0
    else:
        arr[wpspd_base:wpspd_base + n_wp] = 0.5
    slip_base = wpspd_base + n_wp
    if slip_raw is not None:
        arr[slip_base:slip_base + n_slip] = np.asarray(slip_raw) / 2.0
    ctrl_base = slip_base + n_slip
    arr[ctrl_base] = ctrl_steer
    arr[ctrl_base + 1] = ctrl_throttle
    return arr


def base_state(**kw):
    s = {
        "speed": 20.0, "slip_front": 0.1, "slip_rear": 0.1, "wp_valid": 1.0,
        "n_line_outputs": 3, "n_waypoints": 9, "n_slip_outputs": 6,
        "speed_norm": 100.0, "slip_norm": 2.0,
    }
    s.update(kw)
    return s


def test_commands():
    print("[命令索引]")
    check("默认指令编号为 0", command_index("follow the racing line") == 0)
    check("名称匹配", command_index("turn left") == 3)
    check("编号透传", command_index(5) == 5)
    check("非法编号回退 0", command_index(99) == 0)
    check("未知名称回退 0", command_index("fly to the moon") == 0)
    check("指令数量", N_DEFAULT_COMMANDS == len(DRIVING_COMMANDS) == 8)


def test_gain():
    print("[速度自适应增益]")
    g = SpeedGain()
    s1, _, sg1, _ = g.apply(0.8, 1.0, 5.0)
    s2, _, sg2, _ = g.apply(0.8, 1.0, 90.0)
    check("低速全权限", abs(s1 - 0.8) < 1e-9 and abs(sg1 - 1.0) < 1e-9)
    check("高速降权", sg2 < 0.6 and abs(s2) < 0.8)
    check("NaN 安全", np.isfinite(g.apply(np.nan, np.inf, -5.0)[0]))
    check("负油门不受油门增益影响", abs(g.apply(0.0, -1.0, 100.0)[1] + 1.0) < 1e-9)


def test_blue_line():
    print("[蓝色引导线规则]")
    b = BlueLineRule(BlueLineConfig(gain=0.25, ema=0.5, deadzone=0.05))
    check("死区内不变", abs(b.apply(0.3, 0.02, 30.0) - 0.3) < 1e-9)
    check("引导线在右则右修(正)", b.apply(0.0, 0.5, 30.0) > 0.0)
    check("引导线在左则左修(负)", b.apply(0.0, -0.5, 30.0) < 0.0)
    b2 = BlueLineRule(BlueLineConfig(ema=0.0))
    b3 = BlueLineRule(BlueLineConfig(ema=0.3))
    noisy = [0.3 if i % 2 else -0.3 for i in range(200)]
    raw_steps = [abs(b2.apply(0.0, v, 30.0) - 0.0) for v in noisy]
    smooth = [b3.apply(0.0, v, 30.0) for v in noisy]
    smooth_steps = [abs(smooth[i + 1] - smooth[i]) for i in range(len(smooth) - 1)]
    check("EMA 平滑抖动", max(smooth_steps) < max(raw_steps),
          f"raw={max(raw_steps):.3f} smooth={max(smooth_steps):.3f}")
    b4 = BlueLineRule(BlueLineConfig(ema=0.5))
    b4.enabled = False
    check("禁用后不修正", abs(b4.apply(0.3, 0.9, 30.0) - 0.3) < 1e-9)
    check("低速削弱", abs(BlueLineRule(BlueLineConfig(ema=0.0)).apply(0.0, 0.9, 1.0)) < 0.1)


def test_smoother():
    print("[输出平滑]")
    sm = OutputSmoother(alpha=1.0)
    check("alpha=1 直通", sm.apply(0.7, -0.4) == (0.7, -0.4))
    sm = OutputSmoother(alpha=0.5)
    v = 0.0
    for _ in range(100):
        v = sm.apply(0.8, 0.2)[0]
    check("收敛到目标", abs(v - 0.8) < 1e-3)
    sm.reset()
    check("reset 后首帧直通", sm.apply(0.3, 0.0)[0] == 0.3)


def test_safety():
    print("[安全检查器]")
    c = SafetyCheckerV3()
    t0 = time.time()

    r = c.check(make_pred(ctrl_steer=0.02), base_state(), timestamp=t0)
    check("正常场景无干预", r.level == InterventionLevel.NONE)

    r = c.check(make_pred(ctrl_steer=0.9), base_state(speed=10.0), timestamp=t0 + 0.1)
    check("转向速率限制", r.level >= InterventionLevel.CORRECT and abs(r.steer) < 0.9)

    r = c.check(make_pred(ctrl_steer=0.9), base_state(speed=90.0), timestamp=t0 + 0.2)
    check("高速转向限幅", abs(r.steer) <= 0.5 + 1e-9)

    r = c.check(make_pred(ctrl_steer=0.1, slip_raw=[3.5, 3.5, 0.5, 0.5, 0.5, 0.5]),
                base_state(), timestamp=t0 + 0.3)
    check("打滑紧急制动", r.level == InterventionLevel.EMERGENCY and r.throttle < -0.5)

    r = c.check(make_pred(ctrl_steer=0.1, slip_raw=[2.5, 2.5, 0.5, 0.5, 0.5, 0.5]),
                base_state(), timestamp=t0 + 0.4)
    check("打滑危险降速", r.level == InterventionLevel.SLOW_DOWN)

    r = c.check(make_pred(ctrl_steer=0.1, wpspd_mps=[20, 20, 20] + [40] * 6),
                base_state(speed=30.0), timestamp=t0 + 0.5)
    check("航点超速降速", r.level >= InterventionLevel.SLOW_DOWN and r.throttle < 0.0)

    r = c.check(make_pred(ctrl_steer=0.1, wpspd_mps=[8] * 9),
                base_state(speed=40.0), timestamp=t0 + 0.6)
    check("航点严重超速紧急制动", r.level == InterventionLevel.EMERGENCY)

    r = c.check(make_pred(ctrl_steer=0.1), base_state(speed=50.0, wp_valid=0.0),
                timestamp=t0 + 0.7)
    check("低置信度降速", r.level >= InterventionLevel.SLOW_DOWN)

    r = c.check(make_pred(ctrl_steer=1.5, ctrl_throttle=1.5), base_state(),
                timestamp=t0 + 0.8)
    check("物理边界限幅", abs(r.steer) <= 1.0 and abs(r.throttle) <= 1.0)

    r = c.check(make_pred(ctrl_steer=1.0), base_state(speed=30.0), timestamp=t0 + 0.9)
    check("曲率速度约束", abs(r.steer) < 1.0)

    r = c.check(make_pred(ctrl_steer=0.9), base_state(speed=25.0), timestamp=t0 + 0.95)
    check("大弯自动刹车", r.throttle < -0.3
          and r.level >= InterventionLevel.SLOW_DOWN,
          f"throttle={r.throttle:.2f} level={r.level.name}")

    r = c.check(make_pred(ctrl_steer=np.nan, ctrl_throttle=np.nan), base_state(),
                timestamp=t0 + 1.0)
    check("NaN 输入兜底", np.isfinite(r.steer) and np.isfinite(r.throttle))

    stats = c.get_stats()
    check("统计信息", stats["total_checks"] >= 10 and 0 <= stats["intervention_rate"] <= 1)


def test_pipeline():
    print("[安全管道]")
    from pipeline_v3 import DrivingPipelineV3, PipelineConfig
    pipe = DrivingPipelineV3(PipelineConfig(enable_blue_line=True, smooth_alpha=0.0))
    pred = make_pred(ctrl_steer=0.4, ctrl_throttle=0.6, wpspd_mps=[30] * 9)
    res = pipe.process(pred, base_state(speed=25.0), norm_line=0.3)
    check("输出有界", -1.0 <= res.steer <= 1.0 and -1.0 <= res.throttle <= 1.0)
    check("引导线已施加", abs(res.blue_steer - 0.4) > 0.0)
    check("延迟记录", res.latency_ms >= 0.0)
    pipe.reset()
    pipe2 = DrivingPipelineV3(PipelineConfig(enable_speed_gain=False,
                                             enable_blue_line=False,
                                             enable_safety=False,
                                             enable_smoother=False))
    r2 = pipe2.process(pred, base_state(), norm_line=0.0)
    check("全关时接近直通", abs(r2.steer - 0.4) < 0.05)

    # P0-1 回归：启用安全检查时 SpeedGain 与 BlueLineRule 必须传递到最终控制输出
    pipe_gain = DrivingPipelineV3(PipelineConfig(
        enable_speed_gain=True, enable_blue_line=False,
        enable_safety=True, smooth_alpha=0.0))
    rg = pipe_gain.process(
        make_pred(ctrl_steer=0.01, ctrl_throttle=0.4, wpspd_mps=[80] * 9),
        base_state(speed=50.0), norm_line=0.0)
    check("安全检查启用时速度增益生效",
          abs(rg.steer - rg.gain_steer) < 1e-6 and abs(rg.steer) < 0.01,
          f"steer={rg.steer:.4f} gain_steer={rg.gain_steer:.4f}")

    pipe_blue = DrivingPipelineV3(PipelineConfig(
        enable_speed_gain=False, enable_blue_line=True,
        enable_safety=True, smooth_alpha=0.0))
    rb = pipe_blue.process(
        make_pred(ctrl_steer=0.0, ctrl_throttle=0.4, wpspd_mps=[50] * 9),
        base_state(speed=10.0), norm_line=0.2)
    check("安全检查启用时蓝线修正生效",
          abs(rb.steer - rb.blue_steer) < 1e-6 and rb.steer > 0.05,
          f"steer={rb.steer:.4f} blue_steer={rb.blue_steer:.4f}")


def test_attention_viz():
    print("[注意力/车道线可视化]")
    check("风险色映射", risk_color(0) == (0, 255, 0)
          and risk_color(3) == (255, 0, 0)
          and risk_color(99) == (0, 255, 0))

    heat = np.linspace(0.0, 1.0, 100).reshape(10, 10).astype(np.float32)
    rgb = colorize_heatmap(heat)
    check("热度图尺寸", rgb.shape == (10, 10, 3) and rgb.dtype == np.uint8)
    g = rgb[0, 0]     # heat=0 -> 绿
    r = rgb[-1, -1]   # heat=1 -> 红
    check("热度图绿端", g[1] > g[0] and g[1] > g[2])
    check("热度图红端", r[0] > r[1] and r[0] > r[2])

    img = np.zeros((180, 320, 3), dtype=np.uint8)
    for y in range(0, 180, 2):
        x = int(160 + (y - 90) * 0.3)
        cv2.line(img, (x, y), (x + 3, y), (255, 0, 0), 2)
    pts = detect_blue_line(img)
    check("蓝线检测命中", pts is not None and len(pts) >= 3)
    if pts is not None:
        check("蓝线坐标在画面内",
              bool(np.all(pts[:, 0] >= 0) and np.all(pts[:, 0] < 320)
                   and np.all(pts[:, 1] >= 0) and np.all(pts[:, 1] < 180)))
        check("蓝线方向正确（随 y 增大向右移）",
              pts[-1, 0] > pts[0, 0])
    check("无蓝线返回 None", detect_blue_line(np.zeros((180, 320, 3), np.uint8)) is None)

    wps = [(0.0, 0.0), (0.0, 5.0), (0.0, 10.0)]
    left, right = lane_corridor(wps, half_width=2.0)
    check("走廊左右对称",
          abs(left[1][0] + right[1][0]) < 1e-9
          and abs(left[1][1] - right[1][1]) < 1e-9)
    check("走廊半宽正确", abs(right[1][0] - left[1][0] - 4.0) < 1e-9)


def test_car_danger():
    print("[车辆危险度蒙版]")
    h, w = 180, 320
    near = [(120, 60, 200, 150, 0.9, "car")]     # 大且靠下 -> 近
    far = [(140, 30, 180, 60, 0.9, "car")]       # 小且靠上 -> 远
    m_near = danger_heatmap(h, w, near)
    m_far = danger_heatmap(h, w, far)
    check("近车危险度高", float(m_near.max()) > 0.5)
    check("远车危险度低", float(m_far.max()) < float(m_near.max()))
    check("空检测为 0", float(danger_heatmap(h, w, []).max()) == 0.0)
    cy_near = float(m_near[int((60 + 150) / 2), int((120 + 200) / 2)])
    check("高斯模糊光斑（中心非尖峰）",
          abs(cy_near - float(m_near.max())) < 0.15)
    check("危险度单调", danger_score(near) > danger_score(far))
    check("危险色映射",
          danger_color(0.8) == (255, 0, 0)
          and danger_color(0.3) == (255, 255, 0)
          and danger_color(0.1) == (0, 255, 0))
    check("车辆框颜色", box_color(120, 60, 200, 150, 0.9, h) == (255, 140, 0))


def test_speed_consistency():
    print("[速度一致性]")
    from drive_v3 import filter_wpspeed_profile
    n_wp, base = 9, 23
    arcs = [8.0, 12.0, 17.0, 23.0, 30.0, 40.0, 52.0, 66.0, 85.0]
    pred = np.zeros(40)
    pred[23:32] = 5.0 / 100.0   # 模型预测整条剖面都是 5 m/s
    out = filter_wpspeed_profile(pred, base, n_wp, 30.0, arcs, speed_norm=100.0)
    check("近处航点贴近当前速度", 25.0 < out[0] < 31.5, f"{out[0]:.2f}")
    check("远处可降到慢速（刹车可达）", out[-1] < 20.0, f"{out[-1]:.2f}")
    check("剖面不突然提速", bool(np.all(np.diff(out) <= 0.01)))
    back = pred[23:32] * 100.0
    check("pred 已同步修正（显示=控制）", bool(np.allclose(back, out)))


def test_cruise_floor():
    print("[最低巡航速度]")
    c = SafetyCheckerV3()
    t0 = time.time() + 100.0
    r = c.check(make_pred(ctrl_steer=0.02, wpspd_mps=[0] * 9),
                base_state(speed=4.0), timestamp=t0)
    check("低速不被低预测值刹停",
          r.throttle >= 0.0 and r.level == InterventionLevel.NONE,
          f"thr={r.throttle:.2f} level={r.level.name}")
    r2 = c.check(make_pred(ctrl_steer=0.9, wpspd_mps=[30] * 9),
                 base_state(speed=4.0), timestamp=t0 + 0.1)
    check("低速大弯不刹车（有下限）", r2.throttle >= 0.0,
          f"thr={r2.throttle:.2f}")


def test_model_e2e():
    print("[模型端到端]")
    import torch
    from model_v3 import DrivingNetV3
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = DrivingNetV3(n_line_outputs=3, frame_stack=3,
                         n_waypoints=9, n_slip_outputs=6).to(device).eval()

    legacy = os.path.join(ROOT, "data", "models", "run", "model_30.pt")
    if os.path.isfile(legacy):
        check("原版权重存在", True, legacy)
        res = model.load_original_weights(legacy, device=device)
        bad_missing = [k for k in res["missing"] if not k.startswith(("cbam.", "vla."))]
        check("原版权重完整加载", res["ok"] and not bad_missing and not res["unexpected"],
              f"missing={len(res['missing'])} unexpected={len(res['unexpected'])}")
    elif os.environ.get("CI") == "true":
        print("  [SKIP] CI 环境不含本地原版权重 model_30.pt")
    else:
        check("原版权重存在", False, legacy)

    img = torch.rand(1, 9, 180, 320, device=device)
    state = torch.tensor([[0.3, 0.0, 0.0]], device=device)
    with torch.no_grad():
        out = model(img, state)
    check("前向输出 (1,40)", tuple(out.shape) == (1, 40))
    check("前向输出有限", bool(torch.isfinite(out).all()))

    with torch.no_grad():
        emb = model.precompute_command_embeddings()
        out_vla = model(img, state, lang_emb=emb[0:1])
    check("FiLM 零初始化下与原版输出一致",
          bool(torch.equal(out, out_vla)) or bool(torch.allclose(out, out_vla, atol=1e-7)))

    model.train()
    opt = torch.optim.Adam([
        {"params": [p for n, p in model.named_parameters()
                    if p.requires_grad and not n.startswith(("cbam.", "vla."))], "lr": 1e-4},
        {"params": [p for n, p in model.named_parameters()
                    if p.requires_grad and n.startswith(("cbam.", "vla."))], "lr": 1e-3},
    ])
    target = torch.zeros(1, 40, device=device)
    loss = (model(img, state, command_idx=torch.tensor([1], device=device)) - target).abs().mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
    g_cbam = model.cbam[0].gate.grad
    g_film = model.vla.film.mlp[-1].weight.grad
    check("CBAM/FiLM 梯度正常", g_cbam is not None and g_film is not None)

    model.eval()
    grad_cam = GradCAM(model, model.conv[7], head="line")
    with torch.no_grad():
        heat = grad_cam.heatmap(
            torch.rand(1, 9, 180, 320, device=device),
            torch.tensor([[0.3, 0.0, 0.0]], device=device))
    check("Grad-CAM 热度图尺寸", heat.shape == (180, 320))
    check("Grad-CAM 数值范围", 0.0 <= float(heat.min()) <= float(heat.max()) <= 1.0)
    # 回归: 同一 lang_emb 反复调用 heatmap 不得报"二次 backward"
    emb2 = model.precompute_command_embeddings()
    try:
        for _ in range(3):
            h2 = grad_cam.heatmap(
                torch.rand(1, 9, 180, 320, device=device),
                torch.tensor([[0.3, 0.0, 0.0]], device=device),
                lang_emb=emb2[0:1])
        check("Grad-CAM 重复调用不报错", h2.shape == (180, 320))
    except Exception as e:
        check("Grad-CAM 重复调用不报错", False, str(e)[:120])


def main():
    only_unit = "--unit" in sys.argv
    test_commands()
    test_gain()
    test_blue_line()
    test_smoother()
    test_safety()
    test_pipeline()
    test_attention_viz()
    test_car_danger()
    test_speed_consistency()
    test_cruise_floor()
    if not only_unit:
        try:
            test_model_e2e()
        except ImportError as e:
            print(f"[跳过] torch 不可用: {e}")
    print(f"\n结果: {PASS} passed / {FAIL} failed")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
