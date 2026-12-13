# -*- coding: utf-8 -*-
"""P3-3 V5 未来可行驶走廊安全风险场（继承 SafetyFieldV4，零破坏增量增强）。

与 V4 差异:
  - V4 用固定静态直道走廊 |lat| > 4.5m 惩罚，导致高速过急弯（合理大横向弧线）易误触发出走廊刹车；
  - SafetyFieldV5 支持输入由 CorridorWorldModelV5 预测出的弯曲未来走廊
    (corridor_center_m, corridor_half_w_m) 作为路径偏移先验，基于相对偏差评价出界风险；
    注意：自监督 V5 走廊源自录制航点与曲率/偏线启发式半宽，不等同于语义级路缘分割边界；
  - 若未传入预测走廊（None），无缝退回 SafetyFieldV4.select_safest() 行为；
  - 若预测走廊长度短于候选轨迹航点数，绝不静默截断，保守返回高风险 1.0。
"""

from typing import Dict, Optional, Tuple

import numpy as np

from safety_field_v4 import (
    SafetyFieldConfig,
    SafetyFieldV4,
    _curvature_lat_accel,
    _finite,
)


class SafetyFieldV5(SafetyFieldV4):
    """支持预测弯曲未来走廊的安全风险场（返回字段与 SafetyFieldV4.select_safest 完全一致）。"""

    def __init__(self, cfg: SafetyFieldConfig = None):
        super().__init__(cfg)

    def corridor_violation_risk(
        self,
        pts_m: np.ndarray,
        center_lat_m: np.ndarray,
        half_width_m: np.ndarray,
    ) -> float:
        """按预测弯曲走廊计算相对出界风险（[0, 1]）：贴合弯道走廊中心不惩罚，出界线性增大。"""
        if pts_m is None or len(pts_m) == 0:
            return 1.0
        pts = np.asarray(pts_m, dtype=np.float64)
        c = np.asarray(center_lat_m, dtype=np.float64).reshape(-1)
        hw = np.asarray(half_width_m, dtype=np.float64).reshape(-1)
        n = len(pts)
        # 走廊预测必须完整覆盖候选轨迹的所有航点；短走廊不得静默跳过后段风险
        if len(c) < n or len(hw) < n or not (
            np.all(np.isfinite(pts))
            and np.all(np.isfinite(c[:n]))
            and np.all(np.isfinite(hw[:n]))
        ):
            return 1.0
        half_w = np.maximum(hw[:n], 1.0)
        excess = np.maximum(0.0, np.abs(pts[:, 0] - c[:n]) - half_w)
        rel = excess / half_w
        return float(np.clip(np.max(rel), 0.0, 1.0))

    def score_trajectories_with_corridor(
        self,
        trajs_m: np.ndarray,
        conf_logits: np.ndarray,
        speed: float,
        corridor_center_m: Optional[np.ndarray] = None,
        corridor_half_w_m: Optional[np.ndarray] = None,
        danger_score: float = 0.0,
        rollout_risk: float = 0.0,
        wp_valid: float = 1.0,
    ) -> Tuple[np.ndarray, list]:
        if corridor_center_m is None or corridor_half_w_m is None:
            return super().score_trajectories(
                trajs_m, conf_logits, speed, danger_score, rollout_risk, wp_valid
            )

        trajs_m = np.asarray(trajs_m, dtype=np.float64)
        conf_logits = np.nan_to_num(
            np.asarray(conf_logits, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0
        )
        c_lat = np.asarray(corridor_center_m, dtype=np.float64).reshape(-1)
        hw_m = np.asarray(corridor_half_w_m, dtype=np.float64).reshape(-1)
        speed = _finite(speed)
        rollout_risk = _finite(rollout_risk)
        wp_valid = _finite(wp_valid, 1.0)
        cfg = self.cfg

        speed_gate = float(np.clip(
            (speed / max(cfg.speed_gate_ref, 1e-3)) ** cfg.speed_gate_power, 1.0, 2.0
        ))
        if conf_logits.size == 0:
            conf_p = conf_logits
        else:
            z = conf_logits - float(np.max(conf_logits))
            e = np.exp(z)
            conf_p = e / (float(e.sum()) + 1e-9)

        risks, details = [], []
        for k in range(len(trajs_m)):
            pts = trajs_m[k]
            n = len(pts)
            if n == 0 or len(c_lat) < n or len(hw_m) < n:
                rel_lat = 0.0
                lat_risk = 1.0
            else:
                near_mask = (pts[:, 1] > 0.0) & (pts[:, 1] <= cfg.near_fwd_m)
                if np.any(near_mask):
                    ego_lat = float(np.nan_to_num(pts[near_mask, 0].mean(), nan=0.0))
                    rel_lat = float(np.nan_to_num(
                        (pts[:, 0] - c_lat[:n])[near_mask].mean(), nan=0.0
                    ))
                else:
                    ego_lat = float(np.nan_to_num(pts[0, 0], nan=0.0))
                    rel_lat = float(np.nan_to_num(pts[0, 0] - c_lat[0], nan=0.0))
                # 弯道时以走廊中心减缓误偏惩罚；直道时不受走廊中心估计噪声反向放大 lat_risk
                eff_lat = min(abs(ego_lat), abs(rel_lat))
                lat_risk = float(np.clip(eff_lat / cfg.max_near_lat_m, 0.0, 1.0))
                lat_risk = float(np.clip(lat_risk * speed_gate, 0.0, 1.0))

            a_lat, _r_min = _curvature_lat_accel(pts, speed)
            curv_risk = float(np.clip(a_lat / max(cfg.max_lat_accel, 1e-3), 0.0, 1.0))
            corr_risk = self.corridor_violation_risk(pts, c_lat, hw_m)
            conf_risk = float(np.clip(1.0 - (conf_p[k] if k < len(conf_p) else 0.0), 0.0, 1.0))

            risk = (
                cfg.lat_weight * lat_risk
                + cfg.curv_weight * curv_risk
                + cfg.conf_weight * conf_risk
                + cfg.rollout_weight * rollout_risk
                + cfg.corr_weight * corr_risk
            )
            if not np.isfinite(risk):
                risk = cfg.max_risk
            risk = float(np.clip(risk, 0.0, cfg.max_risk))
            if wp_valid < 0.5:
                risk = min(cfg.max_risk, risk + 0.2)
            risks.append(risk)
            details.append({
                "rel_lat_m": round(rel_lat, 3),
                "lat_risk": round(lat_risk, 3),
                "a_lat": round(a_lat, 2),
                "curv_risk": round(curv_risk, 3),
                "corr_risk": round(corr_risk, 3),
                "conf": round(float(conf_p[k]) if k < len(conf_p) else 0.0, 3),
                "conf_risk": round(conf_risk, 3),
                "risk": round(risk, 3),
            })
        return np.asarray(risks, dtype=np.float64), details

    def score_with_future_corridor(
        self,
        trajs: np.ndarray,
        conf: np.ndarray,
        speed: float,
        corridor_center_m: Optional[np.ndarray] = None,
        corridor_half_w_m: Optional[np.ndarray] = None,
        danger_score: float = 0.0,
        rollout_risk: float = 0.0,
        wp_valid: float = 1.0,
    ) -> Dict:
        """结合 WoTE-lite 预测未来走廊为 K 条候选轨迹打分并返回与 select_safest 同构决策字典。"""
        if corridor_center_m is None or corridor_half_w_m is None:
            return super().select_safest(
                trajs, conf, speed, danger_score=danger_score,
                rollout_risk=rollout_risk, wp_valid=wp_valid,
            )

        risks, details = self.score_trajectories_with_corridor(
            trajs, conf, speed, corridor_center_m, corridor_half_w_m,
            danger_score=danger_score, rollout_risk=rollout_risk, wp_valid=wp_valid,
        )
        if len(risks) == 0:
            return {
                "idx": -1, "risk": 1.0, "risks": [],
                "brake": True, "steer_traj": 0.0, "details": [],
            }
        idx = int(np.nanargmin(risks))
        risk = float(risks[idx])
        curv_hard = (details[idx]["curv_risk"] >= 1.0 - 1e-6) if details else False
        danger_hard = _finite(danger_score) >= self.cfg.danger_brake_threshold
        brake = risk >= self.cfg.brake_risk_threshold or curv_hard or danger_hard
        pts = np.asarray(trajs, dtype=np.float64)[idx]
        near = pts[(pts[:, 1] > 0.0) & (pts[:, 1] <= self.cfg.steer_from_traj_fwd_m)]
        lat = float(near[0, 0]) if len(near) else 0.0
        fwd = float(near[0, 1]) if len(near) else self.cfg.steer_from_traj_fwd_m
        steer_traj = float(np.clip(
            -self.cfg.steer_from_traj_gain * lat / max(fwd, 4.0), -1.0, 1.0
        ))
        return {
            "idx": idx, "risk": risk, "risks": risks.tolist(),
            "brake": brake, "steer_traj": steer_traj,
            "details": details,
        }
