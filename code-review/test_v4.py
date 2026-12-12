# -*- coding: utf-8 -*-
"""V4 系统测试：VLA 交叉注意力 / 多候选轨迹头 / 轻量世界模型 / 安全风险场 / 模型端到端。

运行:
  D:\\anaconda\\envs\\forza-visionai\\python.exe code-review\\test_v4.py
"""

import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "forza-visionai-research")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from vla_attention_v4 import VLAV4Module
from trajectory_head_v4 import CandidateTrajectoryHead, trajectory_matching_loss
from world_model_v4 import WorldModelV4, next_feature_loss
from safety_field_v4 import SafetyFieldV4, SafetyFieldConfig
from model_v4 import DrivingNetV4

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


def test_vla_attention():
    print("[V4 VLA 交叉注意力]")
    m = VLAV4Module(feature_dim=256, lang_dim=64).eval()
    tok = torch.randn(2, 16, 256)
    lang = torch.randn(2, 64)
    delta, attn = m(tok, lang)
    check("delta 形状 (2,256)", tuple(delta.shape) == (2, 256))
    check("注意力形状 (2,16)", tuple(attn.shape) == (2, 16))
    check("注意力归一化", bool(torch.allclose(attn.sum(dim=1), torch.ones(2), atol=1e-5)))
    check("gate=0 时 delta 为 0", bool(torch.all(delta == 0.0)))
    m.gate.data.fill_(1.0)
    nn.init.normal_(m.out_proj.weight, std=0.02)
    nn.init.normal_(m.out_proj.bias, std=0.02)
    delta2, _ = m(tok, lang)
    check("gate=1 时输出变化", bool(torch.any(delta2 != 0.0)))
    m.eval()
    t0 = time.perf_counter()
    for _ in range(10):
        with torch.no_grad():
            m(tok, lang)
    dt = (time.perf_counter() - t0) / 10 * 1000
    tol_ms = 10.0 if os.environ.get("CI") == "true" else 1.0
    check(f"单次前向 <{tol_ms:.0f}ms", dt < tol_ms, f"{dt:.3f}ms")


def test_trajectory_head():
    print("[V4 多候选轨迹头]")
    head = CandidateTrajectoryHead(feature_dim=256, state_dim=3,
                                   n_candidates=8, n_points=9, wp_dim=2)
    feat = torch.randn(4, 256)
    state = torch.randn(4, 3)
    traj, conf = head(feat, state)
    check("轨迹形状 (4,8,9,2)", tuple(traj.shape) == (4, 8, 9, 2))
    check("置信度形状 (4,8)", tuple(conf.shape) == (4, 8))
    check("初始轨迹接近 0（近似直行）",
          bool(torch.abs(traj).max() < 0.03),
          f"max={float(torch.abs(traj).detach().max()):.4f}")
    check("零初始化置信度 0（均匀）", bool(torch.all(conf == 0.0)))

    torch.manual_seed(0)
    gt = torch.randn(4, 9, 2) * 0.1
    mask = torch.ones(4, 1)
    pred = torch.randn(4, 8, 9, 2) * 0.1
    pred[:, 2] = gt.clone()  # 候选 2 完美
    conf0 = torch.zeros(4, 8)
    conf0[:, 2] = 3.0
    loss, d = trajectory_matching_loss(pred, gt, mask, conf0)
    check("匹配损失有限", bool(torch.isfinite(loss)))
    check("完美候选距离最小", bool(torch.all(d[:, 2] < d[:, 3])))
    opt = torch.optim.SGD(head.parameters(), lr=0.1)
    for _ in range(3):
        opt.zero_grad()
        t, c = head(feat, state)
        lo, _ = trajectory_matching_loss(t, gt, mask, c)
        lo.backward()
        opt.step()
    t2, c2 = head(feat, state)
    check("训练后轨迹非全零", bool(torch.any(t2 != 0.0)))


def test_world_model():
    print("[V4 轻量世界模型]")
    wm = WorldModelV4(feature_dim=256, action_dim=2, lang_dim=64, hidden=64)
    z = torch.randn(3, 256)
    a = torch.randn(3, 2)
    lang = torch.randn(3, 64)
    p0 = wm(z, a, lang)
    check("预测形状 (3,256)", tuple(p0.shape) == (3, 256))
    check("gate=0 持续预测（恒等）", bool(torch.allclose(p0, z, atol=1e-6)))
    wm.gate.data.fill_(1.0)
    p1 = wm(z, a, lang)
    check("gate=1 后输出变化", bool(torch.any(p1 != p0)))
    zn = torch.randn(3, 256, requires_grad=False)
    loss = next_feature_loss(p1, zn)
    check("自监督损失标量", loss.dim() == 0 and loss.item() >= 0)
    loss.backward()
    check("世界模型梯度存在", wm.gru.weight_ih.grad is not None)
    check("目标 stop-grad（目标无 requires_grad）",
          not zn.requires_grad)


def test_safety_field():
    print("[V4 安全风险场]")
    sf = SafetyFieldV4()
    fwd = np.linspace(4.0, 60.0, 9)
    straight = np.stack([np.zeros(9), fwd], axis=1)
    # 半径 150m 的缓和圆弧：§49 调参后抓地上限 15 m/s^2，45m/s 时 a_lat≈13.5 < 15，
    # 属可正常过弯范围，不应误刹（正是修复"刹车率高"的语义）
    curvy = np.stack([150.0 * (1.0 - np.cos(fwd / 150.0)), fwd], axis=1)
    # 半径 80m 的急弯：45m/s 时 a_lat≈25 > 15 超抓地极限，应判危险并刹车
    tight = np.stack([80.0 * (1.0 - np.cos(fwd / 80.0)), fwd], axis=1)
    far = np.stack([np.full(9, 6.0), fwd], axis=1)
    conf = np.zeros(3)
    risks, details = sf.score_trajectories(
        np.stack([straight, curvy, far]), conf, speed=30.0)
    check("直行风险最低", risks[0] < risks[1] and risks[0] < risks[2],
          f"risks={risks.tolist()}")
    # 同一急弯，高速风险应显著高于低速（动能速度门控）
    risks_lo, _ = sf.score_trajectories(
        np.stack([tight, tight]), conf[:2], speed=30.0)
    risks_hi, _ = sf.score_trajectories(
        np.stack([tight, tight]), conf[:2], speed=45.0)
    check("高速急弯风险高", risks_hi[0] > risks_lo[0],
          f"lo={risks_lo[0]:.3f} hi={risks_hi[0]:.3f}")
    check("横向 6m 出走廊风险高", risks[2] > 0.5, f"{risks[2]:.3f}")
    sel = sf.select_safest(np.stack([straight, curvy]), conf, speed=30.0)
    check("选择最安全轨迹", sel["idx"] == 0, f"idx={sel['idx']}")
    check("直行轨迹转向接近 0", abs(sel["steer_traj"]) < 1e-6)
    sel_brake = sf.select_safest(
        np.stack([tight, tight]), conf[:2], speed=45.0)
    check("急弯超抓地触发刹车", sel_brake["brake"],
          f"risk={sel_brake['risk']:.3f}")
    sel_low = sf.select_safest(
        np.stack([tight, tight]), conf[:2], speed=5.0)
    check("低速急弯不触发刹车", not sel_low["brake"],
          f"risk={sel_low['risk']:.3f}")


def test_safety_robustness():
    print("[V4 安全风险场健壮性]")
    sf = SafetyFieldV4()
    fwd = np.linspace(4.0, 60.0, 9)
    straight = np.stack([np.zeros(9), fwd], axis=1)

    risks, details = sf.score_trajectories(
        np.stack([straight]), np.array([np.nan]), speed=np.nan)
    check("NaN 置信度/速度不产生 NaN 风险",
          bool(np.isfinite(risks).all()), f"{risks.tolist()}")

    sel = sf.select_safest(
        np.stack([straight]), np.array([np.inf, -np.inf]), speed=0.0)
    check("Inf 置信度兜底", np.isfinite(sel["risk"]) and -1.0 <= sel["steer_traj"] <= 1.0)

    sel_empty = sf.select_safest(
        np.empty((0, 9, 2)), np.empty(0), speed=10.0)
    check("空轨迹视为高风险并刹车",
          sel_empty["brake"] and sel_empty["risk"] >= 0.8
          and sel_empty["idx"] == -1)

    bad = np.stack([np.full((9, 2), np.nan)])
    risks2, _ = sf.score_trajectories(bad, np.zeros(1), speed=30.0)
    check("全 NaN 轨迹风险兜底为 1",
          bool(np.isfinite(risks2).all()) and risks2[0] >= 0.8,
          f"{risks2.tolist()}")


def test_rollout_risk():
    print("[V4 世界模型 rollout 风险]")
    m = DrivingNetV4(n_line_outputs=3, frame_stack=3,
                     n_waypoints=9, n_slip_outputs=6)
    m.eval()
    sf = SafetyFieldV4()
    z0 = torch.randn(1, 256)
    action = torch.zeros(1, 2)
    state = torch.tensor([[0.3, 0.0, 0.0]])
    r = sf.rollout_risk(m, z0, action, state, speed=20.0, steps=3)
    check("rollout 返回键完整",
          {"max_risk", "last_risk", "step_risks", "best_steers", "danger"}
          <= set(r.keys()))
    check("step_risks 长度 3", len(r["step_risks"]) == 3)
    check("风险在 0~1", 0.0 <= r["max_risk"] <= 1.0)
    check("best_steers 有界", all(-1.0 <= s <= 1.0 for s in r["best_steers"]))


def test_model_v4_e2e():
    print("[V4 模型端到端]")
    from model_v3 import DrivingNetV3
    device = "cuda" if torch.cuda.is_available() else "cpu"
    m4 = DrivingNetV4(n_line_outputs=3, frame_stack=3,
                      n_waypoints=9, n_slip_outputs=6).to(device).eval()
    m3 = DrivingNetV3(n_line_outputs=3, frame_stack=3,
                      n_waypoints=9, n_slip_outputs=6).to(device).eval()

    legacy = os.path.join(ROOT, "data", "models", "run", "model_30.pt")
    if os.path.isfile(legacy):
        check("原版权重存在", True, legacy)
        res = m4.load_original_weights(legacy, device=device)
        m3.load_original_weights(legacy, device=device)
        allowed = ("cbam.", "vla.", "vla_attn.", "candidate_head.",
                   "world_model.", "token_proj.")
        bad_missing = [k for k in res["missing"] if not k.startswith(allowed)]
        check("原版权重完整加载（V4 新增模块除外）",
              res["ok"] and not bad_missing and not res["unexpected"],
              f"missing={len(res['missing'])} unexpected={len(res['unexpected'])}")
    elif os.environ.get("CI") == "true":
        print("  [SKIP] CI 环境不含本地原版权重 model_30.pt")
    else:
        check("原版权重存在", False, legacy)

    img = torch.rand(1, 9, 180, 320, device=device)
    state = torch.tensor([[0.3, 0.0, 0.0]], device=device)
    with torch.no_grad():
        out = m4(img, state)
    check("前向输出 (1,40)", tuple(out.shape) == (1, 40))
    check("前向输出有限", bool(torch.isfinite(out).all()))

    with torch.no_grad():
        out_aux, aux = m4(img, state, return_aux=True)
    check("aux 输出一致", bool(torch.equal(out, out_aux)))
    check("aux.fc1 (1,256)", tuple(aux["fc1"].shape) == (1, 256))
    check("aux.tokens (1,16,256)", tuple(aux["tokens"].shape) == (1, 16, 256))
    check("aux.traj (1,8,9,2)", tuple(aux["traj"].shape) == (1, 8, 9, 2))
    check("aux.conf (1,8)", tuple(aux["conf"].shape) == (1, 8))

    # 新模块恒等：把 m3 的共享参数复制到 m4，lang 场景下输出应与 m3 一致
    with torch.no_grad():
        for name, p in m4.named_parameters():
            if name in dict(m3.named_parameters()):
                p.data.copy_(m3.state_dict()[name].to(p.device))
        emb3 = m3.precompute_command_embeddings()
        emb4 = m4.precompute_command_embeddings()
        o3 = m3(img, state, lang_emb=emb3[0:1])
        o4 = m4(img, state, lang_emb=emb4[0:1])
    check("VLA 恒等（与 V3 同参同输出）",
          bool(torch.allclose(o3, o4, atol=1e-6)),
          f"max={float((o3-o4).abs().max()):.2e}")

    # 训练梯度冒烟（主损失 + 候选轨迹匹配 + 世界模型自监督）
    m4.train()
    opt = torch.optim.Adam([
        {"params": [p for n, p in m4.named_parameters()
                    if p.requires_grad and n.startswith(
                        ("vla_attn.", "candidate_head.", "world_model.",
                         "token_proj."))], "lr": 1e-3},
        {"params": [p for n, p in m4.named_parameters()
                    if p.requires_grad and not n.startswith(
                        ("vla_attn.", "candidate_head.", "world_model.",
                         "token_proj."))], "lr": 1e-4},
    ])
    target = torch.zeros(1, 40, device=device)
    pred, aux = m4(img, state, command_idx=torch.tensor([1], device=device),
                   return_aux=True)
    loss = (pred - target).abs().mean()
    traj_loss, _ = trajectory_matching_loss(
        aux["traj"], torch.zeros(1, 9, 2, device=device),
        torch.ones(1, 1, device=device), aux["conf"])
    z1, _, _ = m4.forward_features(
        img, command_idx=torch.tensor([1], device=device))
    wm_loss = m4.world_loss(
        z1, torch.zeros(1, 2, device=device), z1,
        lang_emb=m4.precompute_command_embeddings()[1:2])
    loss = loss + 0.1 * traj_loss + 0.1 * wm_loss
    opt.zero_grad()
    loss.backward()
    opt.step()
    g = m4.vla_attn.gate.grad
    g_traj = m4.candidate_head.traj_out.weight.grad
    g_wm = m4.world_model.gate.grad
    check("V4 新模块梯度正常",
          g is not None and g_traj is not None and g_wm is not None)

    # 世界模型自监督链路
    z1, _, _ = m4.forward_features(img)
    wl = m4.world_loss(z1, torch.zeros(1, 2, device=device), z1)
    check("世界模型自监督损失标量", wl.dim() == 0 and wl.item() >= 0)

    # 延迟冒烟（CUDA 目标 <20ms，容差放宽到 80ms 避免环境抖动）
    if device == "cuda":
        m4.eval()
        for _ in range(3):
            with torch.no_grad():
                m4(img, state, return_aux=True)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(20):
            with torch.no_grad():
                m4(img, state, return_aux=True)
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / 20 * 1000
        tol = 300.0 if os.environ.get("FORZA_OA_PARALLEL") == "1" else 80.0
        check("CUDA 前向+aux <80ms", dt < tol, f"{dt:.2f}ms (tol={tol:.0f})")


def main():
    test_vla_attention()
    test_trajectory_head()
    test_world_model()
    test_safety_field()
    test_safety_robustness()
    test_rollout_risk()
    try:
        test_model_v4_e2e()
    except ImportError as e:
        print(f"[跳过] torch 不可用: {e}")
    print(f"\n结果: {PASS} passed / {FAIL} failed")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
