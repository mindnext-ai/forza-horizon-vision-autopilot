# -*- coding: utf-8 -*-
"""V4 安全风险场：为每条候选轨迹打分，选“最安全”而非“最高置信度”。

设计（2026-08-11）：
  - 借鉴华为 WEWA 车端 World Action 的“安全风险场”（动能/势能/风险）思想，
    把“撞墙、压线、失控”变成可量化的轨迹风险：
      1) 横向偏离风险：近场 |lat| 越大越危险（越靠近墙/护栏）；
      2) 曲率-速度风险：a_lat = v^2*kappa 超过抓地极限即失控；
      3) 置信度风险：低置信度轨迹降权；
      4) 车辆接近风险：YOLO danger_score 全局叠加；
      5) 世界模型 rollout 风险：未来 5 步最优路径都危险 -> 提前刹车。
  - 控制层只执行最安全轨迹；全部超阈值 -> 减速/刹车。
"""

import copy
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch


@dataclass
class SafetyFieldConfig:
    max_lat_accel: float = 15.0          # m/s^2，FH4 运动车抓地上限（§36 记录 12~15，取上限）
    max_near_lat_m: float = 3.2          # 近场横向偏移超过该值视为高风险
    near_fwd_m: float = 14.0             # 近场范围（前几个航点）
    min_curve_radius_m: float = 5.0
    corridor_half_width_m: float = 4.5   # 出走廊视为高风险
    lat_weight: float = 0.50             # 近场横向偏移（贴墙/压线主信号，权重最高）
    curv_weight: float = 0.25            # 横向加速度超抓地（次要，避免正常过弯误判）
    conf_weight: float = 0.0             # 置信度当前为均匀噪声（v4traj 验证损失 0.52 未校准），关闭
    corr_weight: float = 0.15            # 出走廊硬约束（原硬编码 0.1，配置化）
    danger_weight: float = 0.0   # 车辆接近风险不再叠加进轨迹风险评分（避免与 drive_v4 car-brake 双重惩罚）；改为下方 danger_brake_threshold 硬触发
    danger_brake_threshold: float = 0.7  # 危险度超过该值直接刹车（与 car-brake 紧急制动阈值一致）
    rollout_weight: float = 0.10         # 未来预判（次要，世界模型 rollout 噪声较大）
    speed_gate_ref: float = 25.0   # 动能速度门控参考速度 (m/s)
    speed_gate_power: float = 1.5  # 动能门控指数（温和，curv 已含 v²，避免重复计速）
    brake_risk_threshold: float = 0.60   # 归一化后标度：贴墙+超抓地等多分量叠加才触发刹车
    brake_gain: float = 0.6
    steer_from_traj_gain: float = 1.2
    steer_from_traj_fwd_m: float = 8.0
    max_risk: float = 1.0

    @classmethod
    def for_calibrated_multimodal(cls, conf_weight: float = 0.08) -> "SafetyFieldConfig":
        """返回启用多模态校准置信度权重 Preset（默认配置保持 conf_weight=0.0 兼容旧权重）。"""
        return cls(conf_weight=float(conf_weight))


def _finite(x: float, fallback: float = 0.0) -> float:
    return float(x) if np.isfinite(x) else fallback


def _curvature_lat_accel(pts: np.ndarray, speed: float) -> Tuple[float, float]:
    """轨迹点 (T,2) lat/fwd -> (最大横向加速度, 最小转弯半径)。

    用近场航点的二次多项式拟合求曲率，替代三点外接圆公式：
    三点外接圆在稀疏航点（间距 8~19m）下噪声大，高速时任何正常弯道都会把
    a_lat 顶到饱和（curv_risk 恒为 1），是"频繁误刹"的主因之一。
    多项式拟合更稳健，且只看近场（当前车辆即将经历的曲率）。
    速度 0 时加速度为 0。
    """
    a_max = 0.0
    r_min = float("inf")
    pts = np.asarray(pts, dtype=np.float64)
    if len(pts) < 3:
        return a_max, r_min
    # 只用近场（前向 40m 内）的点，间距小、噪声低
    near = pts[pts[:, 1] <= 40.0]
    if len(near) < 3:
        near = pts
    if len(near) < 3:
        return a_max, r_min
    y = near[:, 1]
    x = near[:, 0]
    try:
        a, b, _ = np.polyfit(y, x, 2)
    except Exception:
        return a_max, r_min
    # 曲率 kappa(y) = 2|a| / (1 + (2a*y + b)^2)^1.5，取近场范围内最大值
    ys = np.linspace(float(y.min()), float(y.max()), 6)
    slope = 2.0 * a * ys + b
    kappas = 2.0 * abs(a) / (1.0 + slope * slope) ** 1.5
    kappa = float(np.max(kappas))
    if np.isfinite(kappa) and kappa > 1e-6:
        r_min = 1.0 / kappa
        a_max = speed * speed * kappa
    return a_max, r_min


class SafetyFieldV4:
    """候选轨迹安全评分器（纯 CPU/numpy，<0.1ms 量级）。"""

    def __init__(self, config: SafetyFieldConfig = None):
        self.cfg = config or SafetyFieldConfig()

    def score_trajectories(self, trajs_m: np.ndarray, conf_logits: np.ndarray,
                           speed: float, danger_score: float = 0.0,
                           rollout_risk: float = 0.0,
                           wp_valid: float = 1.0) -> Tuple[np.ndarray, List[Dict]]:
        """trajs_m: (K,T,2) 米制 lat/fwd；conf_logits: (K,)。
        返回 (risks 0~1, details 列表)。"""
        trajs_m = np.asarray(trajs_m, dtype=np.float64)
        conf_logits = np.asarray(conf_logits, dtype=np.float64)
        speed = _finite(speed)
        danger_score = _finite(danger_score)
        rollout_risk = _finite(rollout_risk)
        wp_valid = _finite(wp_valid, 1.0)
        cfg = self.cfg
        risks = []
        details = []
        conf_logits = np.nan_to_num(conf_logits, nan=0.0, posinf=0.0, neginf=0.0)
        # 动能速度门控：高速时同样的横向偏移后果更严重（EDRF 等效质量 M∝v^β）。
        # 温和处理：仅放大近场横向偏离 lat_risk，corr_risk（压线硬约束）与 curv_risk
        # （已含 v²）不再叠加，避免与用户"降刹车率"诉求冲突。
        speed_gate = float(np.clip(
            (speed / max(cfg.speed_gate_ref, 1e-3)) ** cfg.speed_gate_power,
            1.0, 2.0))
        # 与训练的 cross_entropy 对齐：对 K 条候选做 softmax 归一化得到匹配概率。
        # 此前用逐条 sigmoid 会把 logits 当独立二分类，导致多条候选同时"高置信"
        # （校准错误，conf_risk 系统性偏高，推高误刹）。
        if conf_logits.size == 0:
            conf_p = conf_logits
        else:
            z = conf_logits - float(np.max(conf_logits))
            e = np.exp(z)
            conf_p = e / (float(e.sum()) + 1e-9)
        for k in range(len(trajs_m)):
            pts = trajs_m[k]
            near = pts[(pts[:, 1] > 0.0) & (pts[:, 1] <= cfg.near_fwd_m)]
            lat = float(np.nan_to_num(
                near[:, 0].mean() if len(near) else pts[0, 0], nan=0.0))
            lat_risk = float(np.clip(abs(lat) / cfg.max_near_lat_m, 0.0, 1.0))
            a_lat, r_min = _curvature_lat_accel(pts, speed)
            curv_risk = float(np.clip(a_lat / max(cfg.max_lat_accel, 1e-3),
                                      0.0, 1.0))
            # 走廊约束：仅评估近场（远点横向偏移随弧距天然增大，全弧长取 max
            # 会在任何弯道恒饱和、不携带信息）
            corr_lat = near[:, 0] if len(near) else pts[:, 0]
            corr_risk = float(np.clip(
                np.max(np.abs(corr_lat)) / cfg.corridor_half_width_m,
                0.0, 1.0))
            conf_risk = float(np.clip(1.0 - conf_p[k], 0.0, 1.0))
            # 动能门控只叠加到近场横向偏离（curv 已含 v²、corr 为压线硬约束，不再重复）
            lat_risk = float(np.clip(lat_risk * speed_gate, 0.0, 1.0))
            risk = (cfg.lat_weight * lat_risk
                    + cfg.curv_weight * curv_risk
                    + cfg.conf_weight * conf_risk
                    + cfg.rollout_weight * rollout_risk
                    + cfg.corr_weight * corr_risk)
            if not np.isfinite(risk):
                risk = cfg.max_risk
            risk = float(np.clip(risk, 0.0, cfg.max_risk))
            if wp_valid < 0.5:
                risk = min(cfg.max_risk, risk + 0.2)
            risks.append(risk)
            details.append({
                "lat_m": round(lat, 3),
                "lat_risk": round(lat_risk, 3),
                "a_lat": round(a_lat, 2),
                "curv_risk": round(curv_risk, 3),
                "corr_risk": round(corr_risk, 3),
                "conf": round(float(conf_p[k]), 3),
                "conf_risk": round(conf_risk, 3),
                "risk": round(risk, 3),
            })
        return np.asarray(risks, dtype=np.float64), details

    def select_safest(self, trajs_m: np.ndarray, conf_logits: np.ndarray,
                      speed: float, danger_score: float = 0.0,
                      rollout_risk: float = 0.0,
                      wp_valid: float = 1.0) -> Dict:
        """返回 {"idx", "risk", "risks", "brake", "steer_traj", "details"}。
        steer_traj 为从最安全轨迹推导的转向（有界 [-1,1]），NaN 时回退 0。"""
        risks, details = self.score_trajectories(
            trajs_m, conf_logits, speed, danger_score, rollout_risk, wp_valid)
        if len(risks) == 0:
            # 无轨迹 = 无安全路径，直接视为高风险并刹车
            return {
                "idx": -1, "risk": 1.0, "risks": [],
                "brake": True, "steer_traj": 0.0, "details": [],
            }
        idx = int(np.nanargmin(risks)) if len(risks) else 0
        risk = float(risks[idx]) if len(risks) else 0.0
        # 硬触发：横向加速度超过抓地极限（curv_risk 饱和）时，即使混合风险未达
        # 阈值也强制刹车 —— 这是物理硬约束，不能靠软阈值把"即将失控"平均掉。
        curv_hard = (details[idx]["curv_risk"] >= 1.0 - 1e-6) if len(details) else False
        # 车辆接近硬触发：危险度超阈值直接刹车（不污染轨迹风险评分，规避双重惩罚）
        danger_hard = _finite(danger_score) >= self.cfg.danger_brake_threshold
        brake = risk >= self.cfg.brake_risk_threshold or curv_hard or danger_hard
        pts = np.asarray(trajs_m, dtype=np.float64)[idx]
        near = pts[(pts[:, 1] > 0.0) & (pts[:, 1] <= self.cfg.steer_from_traj_fwd_m)]
        lat = float(near[0, 0]) if len(near) else 0.0
        fwd = float(near[0, 1]) if len(near) else self.cfg.steer_from_traj_fwd_m
        steer_traj = float(np.clip(
            -self.cfg.steer_from_traj_gain * lat / max(fwd, 4.0), -1.0, 1.0))
        return {
            "idx": idx, "risk": risk, "risks": risks.tolist(),
            "brake": brake, "steer_traj": steer_traj,
            "details": details,
        }

    @torch.no_grad()
    def rollout_risk(self, model, z0: torch.Tensor, action: torch.Tensor,
                     state: torch.Tensor, speed: float,
                     traj_scale: float = 50.0,
                     danger_score: float = 0.0, steps: int = 5,
                     lang_emb: torch.Tensor = None) -> Dict:
        """世界模型 rollout：预测未来 z -> 解码未来轨迹 -> 评分，返回最坏风险。
        全部未来最优路径都危险 -> 提前刹车（防撞墙的核心预判）。
        lang_emb 透传给候选头，保证 rollout 预测的轨迹与当前指令条件一致。"""
        cfg = self.cfg
        z = z0
        h = None
        step_risks = []
        best_steers = []
        for _ in range(steps):
            traj, conf = model.candidate_head(z, state, lang_emb=lang_emb)
            trajs_m = traj[0].detach().cpu().numpy() * traj_scale
            conf_np = conf[0].detach().cpu().numpy()
            sel = self.select_safest(
                trajs_m, conf_np, speed, danger_score=danger_score,
                wp_valid=1.0)
            step_risks.append(sel["risk"])
            best_steers.append(sel["steer_traj"])
            # 携带 GRU 隐状态，做成真正的递归 rollout（此前每步隐状态都归零）
            z, h = model.world_model.step(z, action, h=h)
        max_risk = float(np.max(step_risks)) if step_risks else 0.0
        # 首个超阈值步（0-based）：危险越早出现，刹车应越强（RIA 的"最早危险步"思想）
        t_danger = -1
        for t, r in enumerate(step_risks):
            if r >= cfg.brake_risk_threshold:
                t_danger = t
                break
        return {
            "max_risk": max_risk,
            "last_risk": float(step_risks[-1]) if step_risks else 0.0,
            "step_risks": [round(float(x), 3) for x in step_risks],
            "best_steers": [round(float(x), 3) for x in best_steers],
            "danger": max_risk >= cfg.brake_risk_threshold,
            "t_danger": t_danger,
        }


class _RolloutModel:
    """AsyncRolloutWorker 专用的轻量模型壳：仅拷贝 candidate_head 与 world_model，
    完全脱离主模型 conv 上的 forward hooks。"""

    def __init__(self, model, device):
        self.candidate_head = copy.deepcopy(model.candidate_head).to(device).eval()
        self.world_model = copy.deepcopy(model.world_model).to(device).eval()
        for p in self.candidate_head.parameters():
            p.requires_grad_(False)
        for p in self.world_model.parameters():
            p.requires_grad_(False)


class AsyncRolloutWorker:
    """快慢异步解耦的世界模型 rollout 后台工作线程（5~10Hz 慢路径）。

    主控制环（30Hz）通过 submit() 投递最新单帧潜特征与动作（只保留最新一帧，不积压），
    并通过 get_latest() 非阻塞读取最新预判风险；超过 max_age_s 未更新自动衰减为 0。
    """

    def __init__(self, safety_field: SafetyFieldV4, model, device,
                 hz: float = 10.0, steps: int = 5,
                 traj_scale: float = 50.0, max_age_s: float = 0.5):
        self.safety_field = safety_field
        self._rm = _RolloutModel(model, device)
        self.hz = max(1.0, float(hz))
        self.steps = max(0, int(steps))
        self.traj_scale = float(traj_scale)
        self.max_age_s = max(0.05, float(max_age_s))
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._pending = None
        self._latest = {
            "max_risk": 0.0, "t_danger": -1,
            "ts": 0.0, "latency_ms": 0.0, "runs": 0,
        }
        self._thread: Optional[threading.Thread] = None

    def start(self):
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 2.0) -> bool:
        self._stop.set()
        self._wake.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout)
            if self._thread.is_alive():
                print(f"[V4] 警告: 异步 rollout 线程在 {timeout:.1f}s 内未退出")
                return False
        return True

    def submit(self, z0: torch.Tensor, action: torch.Tensor, state: torch.Tensor,
               speed: float, danger_score: float = 0.0,
               lang_emb: Optional[torch.Tensor] = None,
               submit_ts: Optional[float] = None):
        if self.steps <= 0:
            return
        ts_in = time.monotonic() if submit_ts is None else float(submit_ts)
        job = (
            z0.detach(),
            action.detach(),
            state.detach(),
            float(speed),
            float(danger_score),
            lang_emb.detach() if lang_emb is not None else None,
            ts_in,
        )
        with self._lock:
            self._pending = job
        self._wake.set()

    def get_latest(self, now: Optional[float] = None) -> Tuple[float, int, bool]:
        now_ts = time.monotonic() if now is None else float(now)
        with self._lock:
            ts = self._latest["ts"]
            if ts <= 0.0 or (now_ts - ts) > self.max_age_s:
                return 0.0, -1, True
            return float(self._latest["max_risk"]), int(self._latest["t_danger"]), False

    def stats(self) -> Dict:
        with self._lock:
            return dict(self._latest)

    def _loop(self):
        interval = 1.0 / self.hz
        while not self._stop.is_set():
            self._wake.wait(timeout=0.1)
            if self._stop.is_set():
                break
            with self._lock:
                job = self._pending
                self._pending = None
                self._wake.clear()
            if job is None:
                continue
            z0, action, state, speed, danger_score, lang_emb, ts_in = job
            t0 = time.perf_counter()
            try:
                rr = self.safety_field.rollout_risk(
                    self._rm, z0, action, state, speed,
                    traj_scale=self.traj_scale, danger_score=danger_score,
                    steps=self.steps, lang_emb=lang_emb)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                with self._lock:
                    self._latest = {
                        "max_risk": float(rr["max_risk"]),
                        "t_danger": int(rr.get("t_danger", -1)),
                        "ts": ts_in,
                        "latency_ms": round(dt_ms, 3),
                        "runs": int(self._latest["runs"]) + 1,
                    }
            except Exception as e:
                print(f"[V4] 异步 rollout 失败: {e}")
            rem = interval - (time.perf_counter() - t0)
            if rem > 0:
                self._stop.wait(rem)
