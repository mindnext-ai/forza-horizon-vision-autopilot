# -*- coding: utf-8 -*-
"""P4-3 V5 快慢双环实时驾驶编排器（Think 5Hz / Act 30Hz）。

设计来源:
  docs/plans/2026-08-14-v5-low-latency-design.md §P0-2 & §P0-1
架构职责:
  - SlowPlannerV5 (Think ~5Hz 后台线程):
      非阻塞接收主循环最新帧潜特征 z0 / 动作 / 候选轨迹 / 置信度 / 车速，
      在后台执行 CorridorWorldModelV5.rollout_corridor() + SafetyFieldV5.score_with_future_corridor()，
      产出带时间戳的未来走廊与安全规划快照（含生命周期锁、请求代次防乱序、非 OOM 异常保活、
      超时衰减防粘滞与 CUDA OOM 自动降级）。
  - FastActorV5 (Act 30Hz 同步执行器):
      零阻塞读取 SlowPlannerV5 最新规划快照；对过期(stale)快照先跳过 EMA 与刹车锁存更新，
      仅对有效新鲜计划做 EMA 平滑、迟滞制动与转向冲突约束，保证主控 30Hz 环不被世界模型拖慢。
"""

import argparse
import copy
import threading
import time
from typing import Dict, Optional, Tuple

import numpy as np
import torch

from ckpt_utils import load_checkpoint_state_dict
from corridor_world_v5 import CorridorHeadV5, CorridorWorldModelV5
from safety_field_v4 import SafetyFieldConfig
from safety_field_v5 import SafetyFieldV5


class SlowPlannerV5:
    """5Hz 慢思考后台规划器：异步推演未来走廊与多模态轨迹安全评分。"""

    def __init__(
        self,
        safety_field: SafetyFieldV5,
        corridor_wm: CorridorWorldModelV5,
        device="cpu",
        hz: float = 5.0,
        steps: int = 3,
        max_age_s: float = 0.5,
    ):
        self.safety_field = safety_field
        # 仅复制轻量 world_model + corridor_head，避免与主线程共享 hook/图
        self.corridor_wm = copy.deepcopy(corridor_wm).to(device).eval()
        for p in self.corridor_wm.parameters():
            p.requires_grad_(False)
        self.device = torch.device(device)
        self.hz = max(0.5, float(hz))
        self.steps = max(1, int(steps))
        self.max_age_s = max(0.05, float(max_age_s))

        self._lifecycle_lock = threading.Lock()
        self._lock = threading.Lock()
        self._event = threading.Event()
        self._stop = False
        self._pending = None
        self._submit_gen = 0
        self._latest: Optional[Dict] = None
        self._thread: Optional[threading.Thread] = None
        self.oom_fallbacks = 0
        self.worker_errors = 0
        self.last_error: Optional[str] = None

    def start(self):
        with self._lifecycle_lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop = False
            self._event.clear()
            self._thread = threading.Thread(
                target=self._worker_loop, name="SlowPlannerV5", daemon=True
            )
            self._thread.start()

    def stop(self, timeout: float = 2.0) -> bool:
        with self._lifecycle_lock:
            self._stop = True
            self._event.set()
            th = self._thread
            if th is None:
                return True
            th.join(timeout=timeout)
            stopped = not th.is_alive()
            if stopped:
                self._thread = None
            return stopped

    def submit(
        self,
        z0: torch.Tensor,
        action: torch.Tensor,
        trajs_m: np.ndarray,
        conf_np: np.ndarray,
        speed: float,
        danger_score: float = 0.0,
        wp_valid: float = 1.0,
        lang_emb: Optional[torch.Tensor] = None,
    ):
        """非阻塞提交最新规划请求（克隆张量快照并递增代次，绝不积压队列）。"""
        with self._lock:
            self._submit_gen += 1
            gen = self._submit_gen
            self._pending = {
                "gen": gen,
                "ts": time.perf_counter(),
                "z0": z0.detach().clone().to(self.device),
                "action": action.detach().clone().to(self.device),
                "trajs_m": np.asarray(trajs_m, dtype=np.float32).copy(),
                "conf_np": np.asarray(conf_np, dtype=np.float32).copy(),
                "speed": float(speed),
                "danger_score": float(danger_score),
                "wp_valid": float(wp_valid),
                "lang_emb": (
                    lang_emb.detach().clone().to(self.device)
                    if lang_emb is not None
                    else None
                ),
            }
        self._event.set()

    def _run_once(self, req: Dict) -> Dict:
        t0 = time.perf_counter()
        z0 = req["z0"]
        act = req["action"].unsqueeze(0).expand(self.steps, -1, -1)
        try:
            with torch.no_grad():
                c_seq, hw_seq = self.corridor_wm.rollout_corridor(
                    z0, act, lang_emb=req["lang_emb"]
                )
            c_np = c_seq[0, 0].detach().cpu().numpy()
            hw_np = hw_seq[0, 0].detach().cpu().numpy()
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                self.oom_fallbacks += 1
                c_np = hw_np = None
            else:
                raise
        sel = self.safety_field.score_with_future_corridor(
            req["trajs_m"],
            req["conf_np"],
            req["speed"],
            corridor_center_m=c_np,
            corridor_half_w_m=hw_np,
            danger_score=req["danger_score"],
            wp_valid=req["wp_valid"],
        )
        return {
            "gen": req["gen"],
            "ts": req["ts"],
            "done_ts": time.perf_counter(),
            "latency_ms": (time.perf_counter() - t0) * 1000.0,
            "idx": sel["idx"],
            "risk": float(sel["risk"]),
            "brake": bool(sel["brake"]),
            "steer_traj": float(sel["steer_traj"]),
            "corridor_center_m": c_np,
            "corridor_half_w_m": hw_np,
        }

    def _worker_loop(self):
        period = 1.0 / self.hz
        while not self._stop:
            self._event.wait(timeout=period)
            self._event.clear()
            if self._stop:
                break
            with self._lock:
                req = self._pending
                self._pending = None
            if req is None:
                continue
            try:
                res = self._run_once(req)
            except Exception as exc:
                self.worker_errors += 1
                self.last_error = f"{type(exc).__name__}: {exc}"
                print(f"[SlowPlannerV5] 推理异常（已保活继续）: {self.last_error}")
                continue
            if res["ts"] + self.max_age_s < time.perf_counter():
                continue
            with self._lock:
                # 若推理期间已有更新一代请求提交或排队，丢弃旧帧结果防止乱序覆盖
                if res["gen"] < self._submit_gen or self._pending is not None:
                    continue
                self._latest = res
            dt = time.perf_counter() - res["done_ts"]
            if dt < period and not self._stop:
                time.sleep(min(period - dt, period))

    def get_plan(self, now: Optional[float] = None) -> Dict:
        """读取最新规划结果；若尚未就绪或超过 max_age_s，则安全衰减并标记 stale=True。"""
        now_t = time.perf_counter() if now is None else float(now)
        with self._lock:
            snap = None if self._latest is None else dict(self._latest)
        if snap is None:
            return {
                "idx": -1,
                "risk": 0.0,
                "brake": False,
                "steer_traj": 0.0,
                "stale": True,
                "latency_ms": 0.0,
            }
        age = max(0.0, now_t - snap["ts"])
        if age > self.max_age_s:
            decay = max(0.0, 1.0 - (age - self.max_age_s) / self.max_age_s)
            snap["risk"] = float(snap["risk"] * decay)
            snap["brake"] = False
            snap["stale"] = True
        else:
            snap["stale"] = False
        return snap


class FastActorV5:
    """30Hz 快执行器：对慢环规划结果做低通平滑、迟滞刹车与转向冲突约束。"""

    def __init__(
        self,
        ema_alpha: float = 0.45,
        brake_threshold: float = 0.60,
        brake_hysteresis: float = 0.08,
        min_brake_speed: float = 5.0,
        steer_blend: float = 0.0,
    ):
        self.ema_alpha = float(np.clip(ema_alpha, 0.05, 1.0))
        self.brake_threshold = float(brake_threshold)
        self.brake_hysteresis = float(brake_hysteresis)
        self.min_brake_speed = float(min_brake_speed)
        self.steer_blend = float(np.clip(steer_blend, 0.0, 1.0))
        self._ema_risk = 0.0
        self._ema_steer = 0.0
        self._brake_on = False

    def apply(
        self,
        steer_wanted: float,
        throttle_wanted: float,
        speed: float,
        plan: Dict,
    ) -> Tuple[float, float, Dict]:
        throttle_out = float(throttle_wanted)
        steer_out = float(steer_wanted)
        is_stale = bool(plan.get("stale", False))
        # 过期快照不得预热 EMA 或刹车锁存器，防止旧高风险粘滞到下一新鲜帧
        if is_stale:
            self._brake_on = False
            self._ema_risk = max(0.0, self._ema_risk * (1.0 - self.ema_alpha))
            return steer_out, throttle_out, {
                "ema_risk": round(self._ema_risk, 4),
                "ema_steer_traj": round(self._ema_steer, 4),
                "brake_on": False,
                "intervened": False,
                "stale": True,
            }

        risk_raw = float(plan.get("risk", 0.0))
        steer_raw = float(plan.get("steer_traj", 0.0))
        a = self.ema_alpha
        self._ema_risk = a * risk_raw + (1.0 - a) * self._ema_risk
        self._ema_steer = a * steer_raw + (1.0 - a) * self._ema_steer

        if speed <= self.min_brake_speed:
            self._brake_on = False
        elif bool(plan.get("brake", False)) or self._ema_risk >= self.brake_threshold:
            self._brake_on = True
        elif self._ema_risk < self.brake_threshold - self.brake_hysteresis:
            self._brake_on = False

        intervened = False
        if self._brake_on:
            throttle_out = min(throttle_out, -0.35)
            intervened = True
        elif self.steer_blend > 0.0:
            if self._ema_steer * steer_out < 0.0 and abs(self._ema_steer) > 0.05:
                steer_out = float(np.clip(
                    (1.0 - self.steer_blend) * steer_out + self.steer_blend * self._ema_steer,
                    -1.0, 1.0,
                ))
        return steer_out, throttle_out, {
            "ema_risk": round(self._ema_risk, 4),
            "ema_steer_traj": round(self._ema_steer, 4),
            "brake_on": self._brake_on,
            "intervened": intervened,
            "stale": False,
        }


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="V5 Think-5Hz / Act-30Hz 双环实时驾驶")
    p.add_argument("--model-dir", default="../data/models/run_p3_multimodal")
    p.add_argument("--v5-corridor-ckpt", default="../data/models/run_v5_corridor/corridor_head_v5.pt")
    p.add_argument("--v4-conf-weight", type=float, default=0.08)
    p.add_argument("--telemetry-ip", default="127.0.0.1",
                   help="遥测监听地址（默认仅本机回环 127.0.0.1；跨机转发时显式指定）")
    p.add_argument("--think-hz", type=float, default=5.0)
    p.add_argument("--act-hz", type=float, default=30.0)
    p.add_argument("--rollout-steps", type=int, default=3)
    p.add_argument("--max-age", type=float, default=0.5)
    p.add_argument("--dry-run", action="store_true",
                   help="离线冒烟检查双环组件构造与 1 步前向（不打开游戏窗口）")
    return p.parse_args(argv)


def main():
    args = parse_args()
    if args.dry_run:
        import os
        from model_v4 import DrivingNetV4
        sf = SafetyFieldV5(SafetyFieldConfig.for_calibrated_multimodal(args.v4_conf_weight))
        ch = CorridorHeadV5()
        if args.v5_corridor_ckpt and os.path.isfile(args.v5_corridor_ckpt):
            ch.load_state_dict(load_checkpoint_state_dict(args.v5_corridor_ckpt), strict=True)
        m = DrivingNetV4(n_line_outputs=3, frame_stack=3, n_waypoints=9, n_slip_outputs=6).eval()
        cwm = CorridorWorldModelV5(m.world_model, ch)
        planner = SlowPlannerV5(sf, cwm, hz=args.think_hz, steps=args.rollout_steps, max_age_s=args.max_age)
        actor = FastActorV5()
        planner.start()
        planner.submit(
            torch.zeros(1, 256), torch.zeros(1, 2),
            np.zeros((8, 9, 2), dtype=np.float32), np.zeros(8, dtype=np.float32),
            speed=20.0,
        )
        time.sleep(0.05)
        plan = planner.get_plan()
        s_out, t_out, info = actor.apply(0.0, 0.3, 20.0, plan)
        planner.stop()
        print(f"[drive_v5 dry-run] steer={s_out:.3f} thr={t_out:.3f} info={info}")
        return 0

    import drive_v4
    if drive_v4.keyboard is None or drive_v4.WindowsCapture is None:
        raise RuntimeError("实时驾驶模式需要安装 keyboard 与 windows-capture（仅支持 Windows）；可用 --dry-run 做离线验证")
    import sys
    sys.argv = [
        "drive_v4.py",
        "--model-dir", args.model_dir,
        "--telemetry-ip", args.telemetry_ip,
        "--v5-corridor-ckpt", args.v5_corridor_ckpt,
        "--v4-conf-weight", str(args.v4_conf_weight),
        "--v4-rollout-hz", str(args.think_hz),
        "--v4-rollout-steps", str(args.rollout_steps),
        "--rollout-max-age", str(args.max_age),
        "--control-hz", str(args.act_hz),
        "--v5-dual-loop",
    ]
    return drive_v4.main()


if __name__ == "__main__":
    raise SystemExit(main())
