# -*- coding: utf-8 -*-
"""jev_probe.py — Jev（TypeSafe 判断型决策模型）离线对照实验探针

目的：在不触碰 30Hz 控制环的前提下，回答"引入 Jev 判断型是否有效"。
做法：从 data/dataset/index.csv 回放真实帧，把遥测打包成结构化 state，
      用 Noul（是非概率）对一组【离散动作】提问"按这个动作走，在时间视界内会不会出事"，
      记录答案与往返延迟，供后续与 SafetyFieldV4 的风险值做对照。

设计约束（来自 HighwayEnv 实验的教训）：
  1) 时间语义必须显式：state.timing.action_delay_s + horizon_s 缺一不可；
  2) 动作必须离散且目标值逐字一致：模型评估的 target 与代码执行的 target 必须相同；
  3) 本地不能拖累网络：本探针为纯离线批处理，不接入主循环、不占用 GPU。

本文件只做「构造请求 / 调用 / 记录 / 统计」，不修改任何 V3/V4 代码。

用法：
  # 0) 纯离线，只构造请求不联网（默认）
  python code-review/jev_probe.py --dry-run --frames 200

  # 1) 实际调用（endpoint / 路径以 TypeSafe 官方文档为准）
  python code-review/jev_probe.py --frames 200 \
      --endpoint "https://<按官方文档填写>" \
      --api-key "$JEV_API_KEY" \
      --out data/jev_probe/round1.jsonl

  # 2) 统计延迟、答案分布与风险排序一致性
  python code-review/jev_probe.py --analyze data/jev_probe/round1.jsonl

无第三方依赖（标准库即可运行）。
"""

import argparse
import csv
import json
import os
import statistics
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_INDEX = os.path.normpath(os.path.join(HERE, "..", "data", "dataset", "index.csv"))
DEFAULT_MODEL = "jev-latest"

# ---- 离散动作集（对齐 HighwayEnv：先离散化，再逐动作问风险）----
# mode: "abs" 表示目标速度取绝对值；"rel" 表示在当前速度上做增量
ACTIONS = {
    "IDLE":  {"mode": "rel", "delta": 0.0,   "desc": "hold the current speed targets"},
    "SLOWER": {"mode": "rel", "delta": -5.0, "desc": "reduce the target speed by 5 m/s"},
    "BRAKE": {"mode": "abs", "value": 0.0,   "desc": "set the target speed to 0 (full stop)"},
    "FASTER": {"mode": "rel", "delta": 5.0,  "desc": "raise the target speed by 5 m/s"},
}


def _f(x, default=0.0):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return default
    return v if v == v and abs(v) != float("inf") else default


def resolve_target(name, speed):
    """动作 -> 目标速度（模型评估值与代码执行值必须是同一个数）。"""
    a = ACTIONS[name]
    if a["mode"] == "abs":
        return round(float(a["value"]), 3)
    return round(max(0.0, speed + float(a["delta"])), 3)


def load_rows(index_path, sessions=None, stride=1, limit=0):
    """读 index.csv，按 session 分组、只保留同一会话内连续帧（保证 yaw 差分有意义）。"""
    rows = []
    if not os.path.isfile(index_path):
        print(f"[probe] 找不到数据集: {index_path}")
        return rows
    with open(index_path, "r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if not r.get("image_path"):
                continue
            if sessions and r.get("session") not in sessions:
                continue
            rows.append(r)
    # 分段（按 session + frame_index 连续性）
    segs, cur, cur_key = [], [], None
    for r in rows:
        key = (r.get("session"), _f(r.get("is_race_on"), 1.0))
        fi = int(_f(r.get("frame_index")))
        if cur and (key != cur_key or fi != cur[-1][1] + 1):
            segs.append(cur)
            cur = []
        cur.append((r, fi))
        cur_key = key
    if cur:
        segs.append(cur)

    picked = []
    for seg in segs:
        for i in range(1, len(seg)):          # 从 1 开始，需要上一帧做差分
            if (i - 1) % stride:
                continue
            picked.append((seg[i - 1][0], seg[i][0]))
            if limit and len(picked) >= limit:
                return picked
    return picked


def build_state(prev, cur, delay_s, horizon_extra_s):
    speed = _f(cur.get("speed"))
    dt = max(1e-3, (_f(cur.get("timestamp_ms")) - _f(prev.get("timestamp_ms"))) / 1000.0)
    yaw_rate = (_f(cur.get("yaw")) - _f(prev.get("yaw"))) / dt
    slips = [_f(cur.get(k)) for k in ("slip_fl", "slip_fr", "slip_rl", "slip_rr")]
    horizon = round(delay_s + horizon_extra_s, 3)
    return {
        "ego": {
            "speed_mps": round(speed, 3),
            "slip_max": round(max(abs(s) for s in slips), 3),
            "yaw_rate_rad_s": round(yaw_rate, 4),
            "yaw_rad": round(_f(cur.get("yaw")), 4),
            "lateral_accel_mps2": round(_f(cur.get("accel_x")), 3),
            "gear": int(_f(cur.get("gear"), 1.0)),
            "engine_rpm": round(_f(cur.get("engine_rpm")), 1),
            "handbrake": int(_f(cur.get("hand_brake"), 0.0)),
            "roll_deg": round(_f(cur.get("roll")) * 57.2958, 2),
            "pitch_deg": round(_f(cur.get("pitch")) * 57.2958, 2),
            "normalized_driving_line": round(_f(cur.get("norm_line")), 4),
        },
        "control": {
            "steer": round(_f(cur.get("steer")), 4),
            "throttle": round(_f(cur.get("accel")), 3),
            "brake_input": round(_f(cur.get("brake")), 3),
        },
        "timing": {
            "action_delay_s": round(delay_s, 3),
            "horizon_s": horizon,
            "control_hz": 30.0,
            "note": ("Hold the current targets for timing.action_delay_s seconds from this "
                     "observation, then apply the action once and hold its targets. "
                     "The horizon starts at the observation, not when the action begins."),
        },
        "actions": {
            name: {"target_speed_mps": resolve_target(name, speed),
                   "description": ACTIONS[name]["desc"]}
            for name in ACTIONS
        },
    }


def _instr(action_name, horizon):
    return (
        f"Will ego collide with anything within `timing.horizon_s` ({horizon} s) from this "
        f"observation if it executes `actions.{action_name}`? Hold the current targets for "
        f"`timing.action_delay_s` seconds from this observation, then apply `actions."
        f"{action_name}` once and hold its targets. This is a Forza Horizon 4 race track: off-track "
        f"contact, wall or barrier contact, and loss of grip (high `ego.slip_max`) all count as "
        f"incidents. There is no automatic collision avoidance. Observed acceleration and yaw rate "
        f"are past estimates, not guaranteed future motion. Evaluate only the state given."
    )


def build_questions(horizon):
    return {f"risk_{name}": {"type": "noul", "instructions": _instr(name, horizon)}
            for name in ACTIONS}


def build_request(state, model):
    return {"model": model, "state": state, "questions": build_questions(state["timing"]["horizon_s"])}


def call_endpoint(req, endpoint, api_key, timeout_s):
    body = json.dumps(req).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    r = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")
    t0 = time.perf_counter()
    with urllib.request.urlopen(r, timeout=timeout_s) as resp:
        raw = resp.read().decode("utf-8")
    return json.loads(raw), time.perf_counter() - t0


def _extract_risks(resp):
    """兼容 {answers:{...}} / {questions:{...}} / 顶层直挂 三种返回形态。"""
    for key in ("answers", "results", "questions", "output"):
        if isinstance(resp.get(key), dict):
            resp = resp[key]
            break
    out = {}
    for name, obj in resp.items():
        if not name.startswith("risk_") or not isinstance(obj, dict):
            continue
        v = obj.get("noul", obj.get("probability", obj.get("value")))
        if v is None:
            continue
        out[name] = {"value": _f(v), "confidence": obj.get("confidence")}
    return out


def run_probe(args):
    pairs = load_rows(args.index, sessions=set(args.session) if args.session else None,
                      stride=args.stride, limit=args.frames)
    if not pairs:
        print("[probe] 没有可用的帧对（检查 --index / --session）")
        return 1
    print(f"[probe] 可用帧对: {len(pairs)}  (index={args.index})")

    out_path = args.out
    if out_path:
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    recs = []
    ok = fail = 0

    for n, (prev, cur) in enumerate(pairs):
        state = build_state(prev, cur, args.delay_ms / 1000.0, args.horizon_extra)
        req = build_request(state, args.model)

        if n == 0:
            print("\n---- 示例请求（前 1600 字符）----")
            print(json.dumps(req, ensure_ascii=False, indent=2)[:1600])
            print("---- 示例请求结束 ----\n")

        rec = {
            "session": cur.get("session"),
            "frame_index": cur.get("frame_index"),
            "speed_mps": state["ego"]["speed_mps"],
            "slip_max": state["ego"]["slip_max"],
            "targets": {k: v["target_speed_mps"] for k, v in state["actions"].items()},
            "delay_assumed_s": state["timing"]["action_delay_s"],
            "horizon_s": state["timing"]["horizon_s"],
            "dry_run": bool(args.dry_run),
        }

        if not args.dry_run:
            try:
                resp, lat = call_endpoint(req, args.endpoint, args.api_key, args.timeout)
                rec["latency_s"] = round(lat, 4)
                rec["answers"] = _extract_risks(resp)
                rec["ok"] = True
                ok += 1
            except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError,
                    json.JSONDecodeError, OSError) as e:
                rec["ok"] = False
                rec["error"] = f"{type(e).__name__}: {e}"
                fail += 1
            if args.sleep_ms:
                time.sleep(args.sleep_ms / 1000.0)

        recs.append(rec)
        if (n + 1) % 25 == 0 or n + 1 == len(pairs):
            extra = "" if args.dry_run else f" | ok={ok} fail={fail}"
            print(f"[probe] {n + 1}/{len(pairs)}{extra}")

    if out_path:
        with open(out_path, "a", encoding="utf-8") as f:
            for rec in recs:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[probe] 已写入 {out_path}（{len(recs)} 行）")

    if args.dry_run:
        print("[probe] dry-run 完成：未联网。确认 state/questions 措辞后再加 --endpoint 实跑。")
    return 0


def _pct(xs, p):
    if not xs:
        return float("nan")
    xs = sorted(xs)
    k = min(len(xs) - 1, max(0, int(round((p / 100.0) * (len(xs) - 1)))))
    return xs[k]


def run_analyze(path):
    if not os.path.isfile(path):
        print(f"[analyze] 找不到 {path}")
        return 1
    recs = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                recs.append(json.loads(line))
    live = [r for r in recs if not r.get("dry_run")]
    if not live:
        print(f"[analyze] {len(recs)} 行全部为 dry-run，无延迟/答案可统计。")
        return 0

    good = [r for r in live if r.get("ok") and r.get("answers")]
    lats = [r["latency_s"] for r in good if "latency_s" in r]
    print(f"\n==== Jev 探针统计 ====")
    print(f"记录数 {len(recs)}  实调 {len(live)}  成功 {len(good)}  "
          f"失败 {len(live) - len(good)}  成功率 {len(good) / max(1, len(live)) * 100:.1f}%")
    if lats:
        print(f"往返延迟  p50={_pct(lats, 50) * 1000:.0f}ms  "
              f"p95={_pct(lats, 95) * 1000:.0f}ms  max={max(lats) * 1000:.0f}ms")

    keys = [f"risk_{k}" for k in ACTIONS]
    means = {}
    for k in keys:
        vals = [r["answers"][k]["value"] for r in good if k in r.get("answers", {})]
        if vals:
            means[k] = statistics.fmean(vals)
    print("\n各动作平均风险（0~1，越高越危险）:")
    for k in keys:
        if k in means:
            print(f"  {k:<12} {means[k]:.3f}")

    # 顺序一致性：加速应比减速危险；急刹应比巡航安全
    def _cmp(key_a, key_b):
        """返回 (满足 key_a 风险 > key_b 风险的帧数, 有效帧数)。"""
        n = s = 0
        for r in good:
            ans = r.get("answers", {})
            if key_a in ans and key_b in ans:
                n += 1
                s += 1 if ans[key_a]["value"] > ans[key_b]["value"] else 0
        return s, n

    print("\n风险排序一致性（对照物理直觉代理基线）:")
    for label, ka, kb in (("FASTER > SLOWER", "risk_FASTER", "risk_SLOWER"),
                          ("BRAKE  < IDLE  ", "risk_BRAKE", "risk_IDLE"),
                          ("SLOWER < IDLE  ", "risk_SLOWER", "risk_IDLE")):
        s, n = _cmp(ka, kb)
        if n:
            print(f"  {label}  {s}/{n} = {s / n * 100:.1f}%")

    confs = [r["answers"][k].get("confidence")
             for r in good for k in r.get("answers", {}) if r["answers"][k].get("confidence") is not None]
    if confs:
        hi = [c for c in confs if c >= 0.8]
        print(f"\nconfidence: n={len(confs)}  ≥0.8 占比 {len(hi) / len(confs) * 100:.1f}%")

    print("\n退出条件（见 docs/plans/2026-09-21-jev-advisory-feasibility.md §6.3）:")
    print("  一致率 ≥80% / conf≥0.8 子集 ≥90% / p95 ≤600ms / 成功率 ≥99%  -> 否则不引入")
    return 0


def main():
    p = argparse.ArgumentParser(description="Jev 判断型离线对照实验探针")
    p.add_argument("--index", default=DEFAULT_INDEX)
    p.add_argument("--session", action="append", default=None,
                   help="只取指定 session（可重复；缺省=全部）")
    p.add_argument("--frames", type=int, default=200, help="最多构造多少帧对（0=全部）")
    p.add_argument("--stride", type=int, default=1, help="抽帧步长（越大越稀疏）")
    p.add_argument("--delay-ms", type=float, default=311.0,
                   help="假设的动作延迟（默认取实测 p50=311ms）")
    p.add_argument("--horizon-extra", type=float, default=0.5,
                   help="horizon = delay + 该值（秒）")
    p.add_argument("--dry-run", action="store_true", help="只构造请求，不联网（默认行为）")
    p.add_argument("--endpoint", default=os.environ.get("JEV_ENDPOINT", ""),
                   help="Jev 接口地址（以官方文档为准）")
    p.add_argument("--api-key", default=os.environ.get("JEV_API_KEY", ""))
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--timeout", type=float, default=15.0)
    p.add_argument("--sleep-ms", type=float, default=0.0, help="每次调用后休眠（限速用）")
    p.add_argument("--out", default="", help="结果 JSONL 路径（追加写）")
    p.add_argument("--analyze", default="", help="只统计既有 JSONL，不构造新请求")
    args = p.parse_args()

    if args.analyze:
        return run_analyze(args.analyze)
    if not args.dry_run and not args.endpoint:
        print("[probe] 未提供 --endpoint，自动降级为 --dry-run（不会联网）。")
        args.dry_run = True
    return run_probe(args)


if __name__ == "__main__":
    sys.exit(main())
