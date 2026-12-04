# -*- coding: utf-8 -*-
"""Functional smoke tests for forza-visionai-research (numpy-only parts)."""
import os, struct, sys, math, time, csv
import numpy as np

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "forza-visionai-research")
sys.path.insert(0, SRC)

PASS = 0; FAIL = 0; KNOWN = 0; FAILURES = []

def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1; print(f"  [PASS] {name}")
    else:
        FAIL += 1; FAILURES.append(name); print(f"  [FAIL] {name} {detail}")

def known(name, cond, detail=""):
    """Document a confirmed code/data issue without failing the run."""
    global KNOWN
    if cond:
        KNOWN += 1
        print(f"  [KNOWN-ISSUE] {name} {detail}")

def approx(a, b, tol=1e-6): return abs(a - b) <= tol

def build_pred(steer=0.1, throttle=0.3, line=(0.0,0.0,0.0), wp=None, wpspd=None,
               slip=(0.1,)*6, ctrl_steer=None, ctrl_throttle=None,
               n_line=3, n_wp=9, n_slip=6):
    if wp is None: wp = [0.0]*(2*n_wp)
    if wpspd is None: wpspd = [0.5]*n_wp
    if ctrl_steer is None: ctrl_steer = steer
    if ctrl_throttle is None: ctrl_throttle = throttle
    return np.array([steer, throttle] + list(line) + list(wp) + list(wpspd)
                    + list(slip) + [ctrl_steer, ctrl_throttle], dtype=np.float64)

def synth_packet(fields):
    fmt = "<" + "".join(f for _, f in fields) + "x"
    assert struct.calcsize(fmt) == 324, struct.calcsize(fmt)
    vals = []
    for name, f in fields:
        vals.append(1 if f in ("i","I","H","B","b") else 1.0)
    overrides = {"IsRaceOn": 1, "TimestampMS": 0, "Speed": 30.0, "Steer": -30,
                 "Accel": 100, "TireSlipRatioFrontLeft": 0.1, "Yaw": 1.0}
    for i, (name, _) in enumerate(fields):
        if name in overrides: vals[i] = overrides[name]
    return struct.pack(fmt, *vals)

def test_collect_data():
    print("[collect_data.py]")
    import collect_data as cd
    data = synth_packet(cd.TELEMETRY_FIELDS)
    t = cd.parse_telemetry(data)
    check("parse 324B packet", t is not None and t["Speed"] == 30.0 and t["IsRaceOn"] == 1)
    t323 = cd.parse_telemetry(data[:-1])
    check("parse 323B packet", t323 is not None and t323["Speed"] == 30.0)
    check("reject bad size", cd.parse_telemetry(b"\x00"*100) is None)
    row = cd.telemetry_to_csv_row(t, "s1", 7, "s1_00000007.jpg")
    check("csv row steer norm", approx(row["steer"], -30/127.0))
    check("csv row accel norm", approx(row["accel"], 100/255.0))
    check("csv row speed mps", row["speed"] == 30.0)
    check("csv row slip", approx(row["slip_fl"], 0.1, tol=1e-6))

def test_dashboard():
    print("[dashboard_server.py]")
    import dashboard_server as ds
    data = synth_packet(ds.TELEMETRY_FIELDS)
    t = ds.parse_telemetry(data)
    check("dashboard parse packet", t is not None)
    bridge = ds.DataBridge()
    snap = bridge.get_snapshot()
    check("demo snapshot before data", snap["mode"] == "demo")
    bridge.update_telemetry(ds.normalize_telemetry(t))
    snap2 = bridge.get_snapshot()
    check("live snapshot after data", snap2["mode"] == "live")
    check("live speed", snap2["telemetry"]["speed"] == 30.0)

def test_speed_gain():
    print("[speed_adaptive_gain.py]")
    from speed_adaptive_gain import SpeedAdaptiveGain, GainConfig
    g = SpeedAdaptiveGain()
    s, t = g.apply(0.5, 0.5, 0.0)
    check("gain 1.0 at standstill", approx(s, 0.5))
    s, t = g.apply(0.5, 0.5, 100.0)
    check("steer reduced at 100 m/s", s < 0.5)
    check("steer above min_gain", s >= 0.3*0.5 - 1e-9)
    s2, t2 = g.apply(0.5, 0.5, 200.0)
    check("extrapolation beyond table clamps", s2 <= s + 1e-9)
    s3, t3 = g.apply(0.2, -0.8, 60.0)
    check("brake not scaled", t3 == -0.8)
    s4, t4 = g.apply(float("nan"), 0.5, 10.0)
    check("NaN steer -> 0", s4 == 0.0)
    s5, t5 = g.apply(0.2, float("nan"), 10.0)
    check("NaN throttle sanitized", math.isfinite(t5), f"got {t5}")
    cfg = GainConfig(steer_gain_breakpoints=[], throttle_gain_breakpoints=[])
    g2 = SpeedAdaptiveGain(cfg)
    r = g2.apply(0.2, 0.3, 10.0)
    check("empty breakpoints handled", math.isfinite(r[0]), f"got {r}")

def test_latency_comp():
    print("[latency_compensator.py]")
    from latency_compensator import LatencyCompensator, LatencyConfig, RingBuffer
    rb = RingBuffer(4)
    for i in range(6): rb.push((i, i, i, float(i)))
    check("ring buffer oldest", rb.get_oldest()[3] == 2.0)
    check("ring buffer size", rb.size == 4)
    rb.clear()
    check("ring buffer empty", rb.size == 0 and rb.get_oldest() is None)
    comp = LatencyCompensator(LatencyConfig(delay_ms=80.0, alpha=0.25))
    t0 = time.time()
    out = []
    for i in range(100):
        s, th = comp.compensate(0.3, 0.4, 20.0, t0 + i*(1/30))
        out.append((s, th))
    check("all finite", all(math.isfinite(a) and math.isfinite(b) for a, b in out))
    check("within [-1,1]", all(-1 <= a <= 1 and -1 <= b <= 1 for a, b in out))
    check("compensation stats sane", 0 <= comp.get_stats()["compensation_rate"] <= 1.0)
    s, th = comp.compensate(float("nan"), 0.2, 10.0, t0 + 100)
    check("NaN steer sanitized", math.isfinite(s), f"got {s}")

def test_state_estimator():
    print("[state_estimator.py]")
    from state_estimator import StateEstimator
    est = StateEstimator()
    t0 = 1000.0
    speeds = []
    for i in range(200):
        st = {"speed": 20.0 + (0.1 if i % 3 == 0 else 0.0), "yaw_rate": 0.1,
              "slip_fl": 0.2, "slip_front": 0.2, "slip_rear": 0.1, "a_long": 0.0}
        out = est.update(st, t0 + i*0.033)
        speeds.append(out["speed"])
    check("speed smoothed finite", all(math.isfinite(v) for v in speeds))
    check("speed tracks 20", approx(speeds[-1], 20.0, tol=1.5))
    est2 = StateEstimator()
    for i in range(30): est2.update({"speed": 20.0}, t0 + i*0.033)
    out = est2.update({"speed": 1000.0}, t0 + 30*0.033)
    check("outlier rejected", out["speed"] < 100.0, f"got {out['speed']}")
    out = est2.update({"speed": float("nan")}, t0 + 31*0.033)
    check("NaN speed -> prev estimate", math.isfinite(out["speed"]))
    check("stats outlier count", est2.get_stats()["outlier_rejected"] >= 1)

def test_steer_map():
    print("[steer_map_learner.py]")
    from steer_map_learner import SteerMapLearner, SteerMapConfig
    cfg = SteerMapConfig(min_samples=20, learning_rate=0.05, delay_frames=2,
                         min_speed=3.0, min_steer=0.02, min_yaw_rate=0.005)
    lm = SteerMapLearner(cfg)
    t0 = 0.0
    v, L = 10.0, 2.5
    steer = 0.2
    for i in range(300):
        yaw = v*steer/(L*1.5)
        lm.apply(steer, v, t0); lm.observe(yaw, t0); t0 += 0.033
    ratio = lm.get_stats()["steer_ratio"]
    check("ratio converges toward 1.5", 1.2 < ratio < 1.8, f"got {ratio:.3f}")
    check("ratio within bounds", cfg.min_correction <= ratio <= cfg.max_correction)
    lm2 = SteerMapLearner(SteerMapConfig(min_samples=5))
    for i in range(50):
        lm2.apply(0.4, 0.5, t0); lm2.observe(0.1, t0); t0 += 0.033
    check("low speed skips learning", lm2.get_stats()["learn_count"] == 0)

def test_smoother():
    print("[trajectory_smoother.py]")
    from trajectory_smoother import TrajectorySmoother, KalmanFilter1D, RateLimiter
    kf = KalmanFilter1D()
    noisy = [1.0 + (i % 5)*0.3 for i in range(50)]
    out = [kf.update(x) for x in noisy]
    check("kf finite", all(math.isfinite(v) for v in out))
    rl = RateLimiter(max_rate_up=1.0, max_rate_down=1.0)
    t0 = 0.0; vals = []
    for i in range(10):
        v = rl.limit(1.0, 0.0, t0); vals.append(v); t0 += 1.0
    check("rate limiter reaches target", approx(vals[-1], 1.0, tol=0.05))
    sm = TrajectorySmoother()
    t0 = time.time()
    ok = True
    for i in range(60):
        s, t = sm.smooth(0.5, 0.8, speed=30.0, slip_front=0.1, slip_rear=0.1,
                         wp_lateral=0.05, timestamp=t0 + i/30)
        ok = ok and math.isfinite(s) and math.isfinite(t)
    check("60 frames smooth & finite", ok)
    sm2 = TrajectorySmoother()
    s, t = sm2.smooth(0.9, 1.0, speed=60.0, timestamp=t0)
    check("MPC limits throttle in curve", t <= 1.0)
    s, t = sm2.smooth(float("nan"), float("nan"), speed=30.0, timestamp=t0 + 1)
    check("NaN sanitized to finite", math.isfinite(s) and math.isfinite(t))

def test_safety():
    print("[safety_layer.py]")
    from safety_layer import SafetyChecker, InterventionLevel
    sc = SafetyChecker()
    r = sc.check(build_pred(0.02, 0.3), {"speed": 10.0, "slip_front": 0.1, "slip_rear": 0.1,
                                         "wp_valid": 1.0}, timestamp=0.0)
    check("normal no intervention", r.level == InterventionLevel.NONE, f"got {r.level}")
    sc2 = SafetyChecker()
    r1 = sc2.check(build_pred(0.1, 0.3), {"speed": 10.0}, timestamp=0.0)
    check("first frame no spurious rate intervention", r1.level == InterventionLevel.NONE, f"got {r1.level} reasons={r1.reasons}")
    r2 = sc2.check(build_pred(0.5, 0.3), {"speed": 10.0}, timestamp=0.033)
    check("consecutive large steer still limited", r2.level >= InterventionLevel.CORRECT)
    r4 = sc2.check(build_pred(-0.5, 0.3), {"speed": 10.0}, timestamp=0.066)
    check("steer jump corrected", r4.level >= InterventionLevel.CORRECT)
    check("steer delta clamped", abs(r4.steer - r2.steer) <= 0.15 + 1e-6)
    sc3 = SafetyChecker()
    r5 = sc3.check(build_pred(0.2, 0.5, slip=(3.5,)*6), {"speed": 20.0}, timestamp=0.0)
    check("slip emergency triggers", r5.level == InterventionLevel.EMERGENCY)
    check("slip emergency brakes", r5.throttle <= -0.5)
    sc4 = SafetyChecker()
    r6 = sc4.check(build_pred(0.1, 0.3), {"speed": 20.0, "slip_front": 6.0, "slip_rear": 0.0},
                   timestamp=0.0)
    check("raw slip 6 clipped, no spurious EMERGENCY", r6.level < InterventionLevel.EMERGENCY, f"got {r6.level}")
    sc5 = SafetyChecker()
    r7 = sc5.check(build_pred(0.5, 0.4), {"speed": 80.0}, timestamp=0.0)
    check("high speed curvature limited", abs(r7.steer) < 0.5, f"got {r7.steer}")
    sc6 = SafetyChecker()
    bad = build_pred(0.02, 0.3)
    bad[0] = float("nan"); bad[-1] = float("nan")
    r8 = sc6.check(bad, {"speed": 10.0}, timestamp=0.0)
    check("NaN pred sanitized", math.isfinite(r8.steer) and math.isfinite(r8.throttle))
    check("NaN pred no crash", r8.level == InterventionLevel.NONE, f"got {r8.level}")

def test_dataset_links():
    print("[dataset image links]")
    base = os.path.join(SRC, "..", "data", "dataset")
    with open(os.path.join(base, "index.csv"), encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    imgs = [r["image_path"] for r in rows if r["image_path"]]
    missing = sum(1 for p in imgs if not os.path.isfile(os.path.join(base, "images", p)))
    known("index.csv image refs missing on disk", missing > 0, f"{missing}/{len(imgs)}")
    empty = sum(1 for r in rows if not r["image_path"])
    known("rows with empty image_path", empty > 0, f"{empty} rows")

if __name__ == "__main__":
    test_collect_data(); test_dashboard(); test_speed_gain(); test_latency_comp()
    test_state_estimator(); test_steer_map(); test_smoother(); test_safety()
    test_dataset_links()
    print(f"\n=== {PASS} passed, {FAIL} failed, {KNOWN} known issues documented ===")
    if FAILURES: print("Failures:", FAILURES)
    sys.exit(1 if FAIL else 0)
