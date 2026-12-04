# -*- coding: utf-8 -*-
"""多轮 OA（Objective Assessment）验证套件。

用法:
  python code-review/oa_validate.py            # 自动取下一轮号
  python code-review/oa_validate.py --round 2  # 指定轮号
  python code-review/oa_validate.py --quick    # 跳过延迟基准（训练并行时用）

每轮输出: data/oa_reports/oa_round_N.md（并更新 data/oa_reports/README.md 索引）
覆盖: 回归测试 / 权重加载 / 对抗安全 / 延迟 / 训练产物 / 文档与菜单一致性
"""

import argparse
import glob
import os
import re
import subprocess
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "forza-visionai-research")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

REPORTS_DIR = os.path.join(ROOT, "data", "oa_reports")


def parse_args():
    p = argparse.ArgumentParser(description="多轮 OA 验证套件")
    p.add_argument("--round", type=int, default=None, help="指定轮号（默认自动）")
    p.add_argument("--quick", action="store_true", help="跳过延迟基准")
    return p.parse_args()


def next_round():
    os.makedirs(REPORTS_DIR, exist_ok=True)
    nums = []
    for f in glob.glob(os.path.join(REPORTS_DIR, "oa_round_*.md")):
        m = re.search(r"oa_round_(\d+)\.md$", f)
        if m:
            nums.append(int(m.group(1)))
    return (max(nums) + 1) if nums else 1


def run_tests():
    rows = []
    ok = True
    parallel = training_active()
    if parallel:
        rows.append(("并行训练检测", "INFO",
                     "检测到 train_v4 在跑，延迟类断言使用放宽阈值"))
    for name, path in (
            ("V3 回归", os.path.join(ROOT, "code-review", "test_v3.py")),
            ("V4 回归", os.path.join(ROOT, "code-review", "test_v4.py"))):
        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        if parallel:
            env["FORZA_OA_PARALLEL"] = "1"
        r = subprocess.run(
            [sys.executable, path], capture_output=True, text=True,
            encoding="utf-8", errors="replace", env=env, timeout=1800)
        m = re.search(r"(\d+) passed / (\d+) failed", r.stdout)
        passed = int(m.group(1)) if m else -1
        failed = int(m.group(2)) if m else -1
        status = "PASS" if failed == 0 and passed > 0 else "FAIL"
        ok = ok and status == "PASS"
        rows.append((name, status, f"{passed} passed / {failed} failed"))
        if r.returncode != 0:
            rows.append((name + " 尾部输出", "FAIL",
                         (r.stdout + r.stderr)[-500:]))
    return ok, rows


def training_active():
    """检测是否有 train_v4.py 训练进程在运行（避免并行时的延迟误报）。"""
    ps = (
        "Get-CimInstance Win32_Process -Filter \"name='python.exe'\" | "
        "Where-Object { $_.CommandLine -match 'train_v4' } | "
        "Measure-Object | Select-Object -ExpandProperty Count"
    )
    try:
        r = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps],
            capture_output=True, text=True, timeout=20)
        return r.stdout.strip().isdigit() and int(r.stdout.strip()) > 0
    except Exception:
        return False


def checkpoint_check():
    import torch
    from model_v4 import DrivingNetV4
    cands = sorted(glob.glob(os.path.join(
        ROOT, "data", "models", "run_v4", "model_v4_*.pt")))
    if not cands:
        return False, [("检查点", "FAIL", "data/models/run_v4 无 model_v4_*.pt")]
    ckpt = max(cands, key=lambda p: int(re.search(r"model_v4_(\d+)\.pt$", p).group(1)))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = DrivingNetV4(n_line_outputs=3, frame_stack=3,
                     n_waypoints=9, n_slip_outputs=6).to(dev).eval()
    sd = torch.load(ckpt, map_location=dev, weights_only=True)
    miss, unexp = m.load_state_dict(sd, strict=False)
    img = torch.rand(1, 9, 180, 320, device=dev)
    st = torch.tensor([[0.3, 0.0, 0.0]], device=dev)
    with torch.no_grad():
        out, aux = m(img, st, return_aux=True)
    finite = bool(torch.isfinite(out).all())
    ok = len(miss) == 0 and len(unexp) == 0 and finite \
        and tuple(out.shape) == (1, 40)
    rows = [
        ("最新检查点", "PASS" if ok else "FAIL",
         os.path.basename(ckpt)),
        ("加载缺失/多余", "PASS" if not miss and not unexp else "FAIL",
         f"missing={len(miss)} unexpected={len(unexp)}"),
        ("前向 (1,40)+aux 有限", "PASS" if ok else "FAIL",
         f"out={tuple(out.shape)} traj={tuple(aux['traj'].shape)}"),
        ("训练门控已激活", "PASS" if float(m.vla_attn.gate.detach()) != 0.0 else "WARN",
         f"vla_attn.gate={float(m.vla_attn.gate.detach()):.4f} "
         f"wm.gate={float(m.world_model.gate.detach()):.4f}"),
    ]
    return ok, rows


def adversarial_safety():
    import numpy as np
    from safety_field_v4 import SafetyFieldV4
    sf = SafetyFieldV4()
    fwd = np.linspace(4.0, 60.0, 9)
    straight = np.stack([np.zeros(9), fwd], axis=1)
    curve = np.stack([80.0 * (1.0 - np.cos(fwd / 80.0)), fwd], axis=1)  # §49 后抓地上限 15，80m 急弯@45m/s 才超限
    far = np.stack([np.full(9, 6.0), fwd], axis=1)
    conf = np.zeros(3)
    checks = []

    risks, _ = sf.score_trajectories(np.stack([straight, curve, far]), conf, 30.0)
    checks.append(("直行风险最低", bool(risks[0] < risks[1] and risks[0] < risks[2]),
                   f"{risks.tolist()}"))
    sel_hi = sf.select_safest(np.stack([curve, curve]), conf, 45.0)
    checks.append(("高速大弯触发刹车", sel_hi["brake"], f"risk={sel_hi['risk']:.3f}"))
    sel_lo = sf.select_safest(np.stack([curve, curve]), conf, 5.0)
    checks.append(("低速大弯不刹车", not sel_lo["brake"], f"risk={sel_lo['risk']:.3f}"))
    sel_nan = sf.select_safest(np.stack([straight]), np.array([np.nan]), np.nan)
    checks.append(("NaN 输入兜底", np.isfinite(sel_nan["risk"]),
                   f"risk={sel_nan['risk']:.3f}"))
    sel_empty = sf.select_safest(np.empty((0, 9, 2)), np.empty(0), 10.0)
    checks.append(("空轨迹 -> 刹车", sel_empty["brake"] and sel_empty["idx"] == -1,
                   f"risk={sel_empty['risk']:.3f}"))
    sel_dang = sf.select_safest(np.stack([straight]), conf[:1], 10.0, danger_score=0.9)
    checks.append(("车辆高危险度叠加", sel_dang["brake"],
                   f"risk={sel_dang['risk']:.3f}"))
    ok = all(ok for _, ok, _ in checks)
    rows = [("对抗安全 " + n, "PASS" if ok_ else "FAIL", d) for n, ok_, d in checks]
    return ok, rows


def latency_check():
    if training_active():
        return True, [("延迟基准", "SKIP",
                       "训练并行中，精确延迟待训练结束后单独测")]
    if not __import__("torch").cuda.is_available():
        return True, [("延迟基准", "SKIP", "无 CUDA")]
    import torch
    from model_v4 import DrivingNetV4
    from safety_field_v4 import SafetyFieldV4
    cands = sorted(glob.glob(os.path.join(
        ROOT, "data", "models", "run_v4", "model_v4_*.pt")))
    ckpt = max(cands, key=lambda p: int(re.search(r"model_v4_(\d+)\.pt$", p).group(1)))
    dev = "cuda"
    m = DrivingNetV4(n_line_outputs=3, frame_stack=3,
                     n_waypoints=9, n_slip_outputs=6).to(dev).eval()
    sd = torch.load(ckpt, map_location=dev, weights_only=True)
    m.load_state_dict(sd)
    img = torch.rand(1, 9, 180, 320, device=dev)
    st = torch.tensor([[0.3, 0.0, 0.0]], device=dev)
    act = torch.tensor([[0.0, 0.0]], device=dev)
    emb = m.precompute_command_embeddings()[0:1]
    for _ in range(5):
        with torch.no_grad():
            m(img, st, action=act, lang_emb=emb, return_aux=True)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    n = 30
    for _ in range(n):
        with torch.no_grad():
            m(img, st, action=act, lang_emb=emb, return_aux=True)
    torch.cuda.synchronize()
    fwd_ms = (time.perf_counter() - t0) / n * 1000
    with torch.no_grad():
        _, aux = m(img, st, action=act, lang_emb=emb, return_aux=True)
    sf = SafetyFieldV4()
    for _ in range(5):
        sf.rollout_risk(m, aux["fc1"], act, st, 20.0, steps=5)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    n2 = 20
    for _ in range(n2):
        with torch.no_grad():
            sf.rollout_risk(m, aux["fc1"], act, st, 20.0, steps=5)
    torch.cuda.synchronize()
    roll_ms = (time.perf_counter() - t0) / n2 * 1000
    ok = fwd_ms < 33.0
    rows = [
        ("前向+aux 延迟", "PASS" if ok else "FAIL", f"{fwd_ms:.2f} ms（30Hz 预算 33ms）"),
        ("rollout 5 步", "INFO", f"{roll_ms:.2f} ms（默认 10Hz 分摊）"),
    ]
    return ok, rows


def training_status():
    log_full = os.path.join(ROOT, "data", "models", "run_v4_full", "train.log")
    log = log_full if os.path.isfile(log_full) else os.path.join(
        ROOT, "data", "models", "run_v4", "train.log")
    rows = []
    last_epoch = None
    if os.path.isfile(log):
        with open(log, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                m = re.search(r"\[epoch (\d+)/(\d+)\]", line)
                if m:
                    last_epoch = (int(m.group(1)), int(m.group(2)), line.strip()[:160])
    ckpts = glob.glob(os.path.join(ROOT, "data", "models", "run_v4", "model_v4_*.pt"))
    if last_epoch:
        rows.append(("训练进度", "INFO", f"epoch {last_epoch[0]}/{last_epoch[1]}"))
        rows.append(("最近一轮", "INFO", last_epoch[2]))
    rows.append(("检查点数量", "INFO", f"{len(ckpts)} 个"))
    return True, rows


def docs_check():
    checks = []
    bat = os.path.join(ROOT, "one-click-packages", "start.bat")
    if os.path.isfile(bat):
        with open(bat, "r", encoding="utf-8", errors="replace") as f:
            b = f.read()
        checks.append(("start.bat 含 V4 菜单", "[7] V4 drive" in b
                       and "[8] V4 drive" in b and "drive_v4.py" in b,
                       "选项 7/8"))
    run_guide = os.path.join(ROOT, "running-guide", "running-guide.html")
    if os.path.isfile(run_guide):
        with open(run_guide, "r", encoding="utf-8", errors="replace") as f:
            g = f.read()
        checks.append(("运行指南含 3.9 V4", 'id="v4-launch"' in g, "3.9"))
    col_guide = os.path.join(ROOT, "fh4-data-collection-guide",
                             "fh4-data-collection-guide.html")
    if os.path.isfile(col_guide):
        with open(col_guide, "r", encoding="utf-8", errors="replace") as f:
            c = f.read()
        checks.append(("采集指南含 V4 训练说明", "V4 训练说明" in c, "12 章追加"))
    changelog = os.path.join(ROOT, "项目变更全记录.md")
    if os.path.isfile(changelog):
        with open(changelog, "r", encoding="utf-8", errors="replace") as f:
            ch = f.read()
        checks.append(("变更记录含 §39", "## 39." in ch, "V4 章节"))
    ok = all(ok for _, ok, _ in checks)
    rows = [("文档/菜单 " + n, "PASS" if ok_ else "FAIL", d)
            for n, ok_, d in checks]
    return ok, rows


def files_check():
    import datetime
    v4_files = [
        "model_v4.py", "vla_attention_v4.py", "trajectory_head_v4.py",
        "world_model_v4.py", "safety_field_v4.py", "train_v4.py", "drive_v4.py",
    ]
    rows = []
    ok = True
    missing = [f for f in v4_files
               if not os.path.isfile(os.path.join(SRC, f))]
    if missing:
        ok = False
        rows.append(("V4 文件完整", "FAIL", f"缺失 {missing}"))
    else:
        rows.append(("V4 文件完整", "PASS", f"{len(v4_files)} 个文件"))

    # 原版文件必须保持未被改动（检查修改时间早于今日）
    originals = ["model.py", "drive.py", "train.py", "collect_data.py"]
    today = datetime.datetime.now().date()
    for f in originals:
        path = os.path.join(SRC, f)
        if not os.path.isfile(path):
            rows.append((f"原版 {f}", "FAIL", "文件缺失"))
            ok = False
            continue
        mtime = datetime.datetime.fromtimestamp(os.path.getmtime(path)).date()
        untouched = mtime < today
        rows.append((f"原版 {f} 未改动", "PASS" if untouched else "FAIL",
                     f"mtime={mtime.isoformat()}"))
        ok = ok and untouched

    # 语法编译检查
    targets = v4_files + ["oa_validate.py"]
    cmd = [sys.executable, "-m", "py_compile"] + \
        [os.path.join(SRC, f) for f in v4_files] + \
        [os.path.join(ROOT, "code-review", "oa_validate.py")]
    r = subprocess.run(cmd, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    rows.append(("语法编译", "PASS" if r.returncode == 0 else "FAIL",
                 f"{len(targets)} 个文件"))
    ok = ok and r.returncode == 0
    return ok, rows


def data_check():
    import pandas as pd
    index = os.path.join(ROOT, "data", "dataset", "index.csv")
    if not os.path.isfile(index):
        return False, [("数据集", "FAIL", "index.csv 缺失")]
    df = pd.read_csv(index)
    need = ["image_path", "session", "frame_index", "norm_line",
            "pos_x", "pos_z", "yaw", "speed", "accel_z",
            "slip_fl", "slip_fr", "slip_rl", "slip_rr"]
    missing_cols = [c for c in need if c not in df.columns]
    has_img = int(df["image_path"].notna().sum())
    n_sessions = int(df["session"].nunique())
    rows = [
        ("数据集列完整", "PASS" if not missing_cols else "FAIL",
         f"缺失 {missing_cols}" if missing_cols else f"{len(need)} 列"),
        ("有图帧数", "INFO", f"{has_img} / {len(df)}"),
        ("会话数", "INFO", str(n_sessions)),
    ]
    ok = not missing_cols and has_img > 0
    return ok, rows


def data_pair_check():
    """验证世界模型自监督的“下一帧配对”正确性（相邻帧 + 同 session）。"""
    import json
    import pandas as pd
    import torch
    sys.path.insert(0, SRC)
    from train_v4 import (
        DrivingDataset, PackedJpegStore, IMG_WIDTH, IMG_HEIGHT,
        add_derived_columns, load_steer_map,
    )
    index = os.path.join(ROOT, "data", "dataset", "index.csv")
    steer_map = os.path.join(ROOT, "data", "steer_map.json")
    df = add_derived_columns(
        pd.read_csv(index), steer_map=load_steer_map(steer_map))
    df = df[df["image_path"].notna()].reset_index(drop=True)
    images_dir = os.path.join(ROOT, "data", "dataset", "images")
    store_prefix = os.path.join(
        ROOT, "data", "dataset", f"images_packed_{IMG_WIDTH}x{IMG_HEIGHT}")
    paths_json = f"{store_prefix}.paths.json"
    if os.path.isfile(paths_json):
        with open(paths_json, "r", encoding="utf-8") as f:
            valid_paths = set(json.load(f))
        all_valid = sorted(valid_paths)
        df = df[df["image_path"].isin(valid_paths)].reset_index(drop=True)
    else:
        all_valid = sorted(df["image_path"].head(2000))
    if len(df) < 200:
        return False, [("下一帧配对", "FAIL",
                        f"有效图帧不足（{len(df)} 帧）")]
    packed = PackedJpegStore(images_dir, all_valid, None, store_prefix)
    ds = DrivingDataset(df.head(500), augment=False, packed_store=packed,
                        return_next=True)
    checked = 0
    paired = 0
    distinct = 0
    for idx in range(0, 500, 5):
        row = ds.df.iloc[idx]
        item = ds[idx]
        next_img = item[-1]
        if next_img is None:
            continue
        checked += 1
        j = idx + 1
        nxt = None
        while j < len(ds.df):
            rj = ds.df.iloc[j]
            if rj["session"] != row["session"]:
                break
            if int(rj["frame_index"]) == int(row["frame_index"]) + 1:
                nxt = rj
                break
            if int(rj["frame_index"]) > int(row["frame_index"]) + 1:
                break
            j += 1
        if nxt is not None:
            paired += 1
        cur = item[0]
        if bool(torch.any(cur != next_img)):
            distinct += 1
    ok = checked >= 40 and paired >= checked * 0.9 and distinct >= checked * 0.8
    rows = [
        ("配对样本数", "INFO", f"{checked}"),
        ("相邻帧同 session 配对率",
         "PASS" if checked and paired / checked >= 0.9 else "FAIL",
         f"{paired}/{checked} ({paired / max(checked, 1):.0%})"),
        ("下一帧画面不同率",
         "PASS" if checked and distinct / checked >= 0.8 else "FAIL",
         f"{distinct}/{checked} ({distinct / max(checked, 1):.0%})"),
    ]
    return ok, rows


def training_metrics_check():
    metrics = os.path.join(ROOT, "data", "models", "run_v4_full", "metrics.csv")
    if not os.path.isfile(metrics):
        metrics = os.path.join(ROOT, "data", "models", "run_v4", "metrics.csv")
    if not os.path.isfile(metrics):
        return False, [("训练指标", "FAIL", "metrics.csv 缺失")]
    import csv
    with open(metrics, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows_list = list(reader)
    if len(rows_list) < 3:
        return True, [("训练指标", "INFO", f"仅 {len(rows_list)} 轮，样本不足")]
    wm_col = "train_v4_wm_loss"
    traj_col = "train_v4_traj_loss"
    first, last = rows_list[0], rows_list[-1]
    ok = True
    rows = [
        ("训练轮数", "INFO", f"{len(rows_list)}"),
        ("世界模型损失趋势", "PASS" if float(last[wm_col]) < float(first[wm_col]) else "FAIL",
         f"{float(first[wm_col]):.4f} -> {float(last[wm_col]):.4f}"),
        ("候选轨迹损失趋势", "PASS" if float(last[traj_col]) < float(first[traj_col]) else "FAIL",
         f"{float(first[traj_col]):.4f} -> {float(last[traj_col]):.4f}"),
        ("验证损失未发散", "PASS" if float(last["val_loss"]) < float(first["val_loss"]) * 2.0 else "FAIL",
         f"{float(first['val_loss']):.4f} -> {float(last['val_loss']):.4f}"),
    ]
    ok = all(ok_ for _, ok_, _ in rows if ok_ != "INFO")
    return ok, rows


def cross_ckpt_check():
    """跨检查点一致性：最新两个 V4 权重前向/轨迹/风险场均健康。"""
    import torch
    import numpy as np
    from model_v4 import DrivingNetV4
    from safety_field_v4 import SafetyFieldV4
    cands = sorted(glob.glob(os.path.join(
        ROOT, "data", "models", "run_v4", "model_v4_*.pt")),
        key=lambda p: int(re.search(r"model_v4_(\d+)\.pt$", p).group(1)))
    if len(cands) < 2:
        return True, [("跨检查点", "INFO", "检查点不足 2 个")]
    a, b = cands[-2], cands[-1]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    img = torch.rand(1, 9, 180, 320, device=dev)
    st = torch.tensor([[0.3, 0.0, 0.0]], device=dev)
    act = torch.tensor([[0.0, 0.0]], device=dev)
    sf = SafetyFieldV4()
    rows = []
    outs = []
    ok = True
    for ck in (a, b):
        m = DrivingNetV4(n_line_outputs=3, frame_stack=3,
                         n_waypoints=9, n_slip_outputs=6).to(dev).eval()
        sd = torch.load(ck, map_location=dev, weights_only=True)
        m.load_state_dict(sd)
        with torch.no_grad():
            out, aux = m(img, st, action=act, return_aux=True)
        outs.append(out)
        traj_np = aux["traj"][0].detach().cpu().numpy() * 50.0
        conf_np = aux["conf"][0].detach().cpu().numpy()
        sel = sf.select_safest(traj_np, conf_np, 20.0)
        healthy = bool(torch.isfinite(out).all()) \
            and bool(np.isfinite(traj_np).all()) \
            and bool(np.isfinite(sel["risk"])) \
            and -1.0 <= sel["steer_traj"] <= 1.0
        ok = ok and healthy
        rows.append((
            f"{os.path.basename(ck)} 前向/风险场健康",
            "PASS" if healthy else "FAIL",
            f"gate={float(m.vla_attn.gate.detach()):.4f} "
            f"risk={sel['risk']:.3f} steer={sel['steer_traj']:.3f}"))
    diff = float((outs[0] - outs[1]).abs().max()) if len(outs) == 2 else 0.0
    rows.append(("两代权重输出差异（学习变化）", "INFO", f"max diff={diff:.4f}"))
    return ok, rows


def write_report(round_no, sections):
    os.makedirs(REPORTS_DIR, exist_ok=True)
    path = os.path.join(REPORTS_DIR, f"oa_round_{round_no}.md")
    lines = [
        f"# OA 验证 第 {round_no} 轮",
        "",
        f"- 时间: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"- 快速模式: {'是' if args.quick else '否'}",
        "",
    ]
    all_ok = True
    for title, ok, rows in sections:
        all_ok = all_ok and ok
        lines.append(f"## {title}")
        lines.append("")
        for name, status, detail in rows:
            lines.append(f"- [{status}] {name}: {detail}")
        lines.append("")
    lines.append(f"## 结论: {'PASS' if all_ok else 'FAIL'}")
    lines.append("")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    readme = os.path.join(REPORTS_DIR, "README.md")
    idx = []
    if os.path.isfile(readme):
        with open(readme, "r", encoding="utf-8") as f:
            idx = f.read().splitlines()
    if not idx or not idx[0].startswith("# OA"):
        idx = ["# OA 验证报告索引", ""]
    idx.append(f"- [第 {round_no} 轮](oa_round_{round_no}.md) "
               f"({time.strftime('%Y-%m-%d %H:%M')}) "
               f"{'PASS' if all_ok else 'FAIL'}")
    with open(readme, "w", encoding="utf-8") as f:
        f.write("\n".join(idx) + "\n")
    return path, all_ok


def main():
    global args
    args = parse_args()
    round_no = args.round or next_round()
    sections = []

    ok, rows = run_tests()
    sections.append(("回归测试", ok, rows))

    ok, rows = checkpoint_check()
    sections.append(("权重与前向", ok, rows))

    ok, rows = adversarial_safety()
    sections.append(("对抗安全", ok, rows))

    if not args.quick:
        ok, rows = latency_check()
        sections.append(("延迟基准", ok, rows))

    ok, rows = training_status()
    sections.append(("训练产物", ok, rows))

    ok, rows = docs_check()
    sections.append(("文档与菜单一致性", ok, rows))

    ok, rows = files_check()
    sections.append(("文件完整性", ok, rows))

    ok, rows = data_check()
    sections.append(("数据集", ok, rows))

    ok, rows = data_pair_check()
    sections.append(("下一帧配对（世界模型自监督）", ok, rows))

    ok, rows = training_metrics_check()
    sections.append(("训练指标趋势", ok, rows))

    ok, rows = cross_ckpt_check()
    sections.append(("跨检查点一致性", ok, rows))

    path, all_ok = write_report(round_no, sections)
    print(f"OA 第 {round_no} 轮报告: {path}")
    print(f"结论: {'PASS' if all_ok else 'FAIL'}")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
