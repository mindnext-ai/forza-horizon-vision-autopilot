# -*- coding: utf-8 -*-
"""P2 训练管线、并发状态服务、多库混合与水平 FOV 统一回归测试。

运行:
    python code-review/test_p2_training_and_fov.py
"""

import argparse
import gc
import json
import math
import os
import pickle
import sys
import tempfile
import threading
import time
import urllib.request

import cv2
import numpy as np
import pandas as pd
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "forza-visionai-research")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import depth_v4
import drivable_v4
import eval_p2_calibration
import train_depth_v4
import train_fh6
import train_v4 as t4
from model_v4 import DrivingNetV4
from vehicle_geometry import box_to_ground, focal_length_px

PASS = 0
FAIL = 0
SKIP = 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  [OK] {name}")
    else:
        FAIL += 1
        print(f"  [FAIL] {name} {detail}")


def _write_dummy_packed_dataset(root_dir, session_name, n_rows=20, dt_ms=16,
                                  use_clean_csv=False, include_dirty=False,
                                  color=(40, 120, 200)):
    os.makedirs(root_dir, exist_ok=True)
    imgs_rel = []
    rows = []
    cols = [
        "session", "frame_index", "image_path", "steer", "accel", "brake",
        "norm_line", "pos_x", "pos_z", "yaw", "speed", "accel_z",
        "slip_fl", "slip_fr", "slip_rl", "slip_rr", "timestamp_ms",
    ]
    n_tot = n_rows
    unique_paths = []
    encoded_blobs = []
    for i in range(n_tot):
        rel = f"{session_name}/f_{i:04d}.jpg"
        imgs_rel.append(rel)
        unique_paths.append(rel)
        img = np.full((180, 320, 3), color, dtype=np.uint8)
        cv2.putText(img, str(i), (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        assert ok
        encoded_blobs.append(buf.tobytes())
        rows.append({
            "session": session_name,
            "frame_index": i,
            "image_path": rel,
            "steer": float(np.sin(i * 0.2) * 0.3),
            "accel": 0.6,
            "brake": 0.0,
            "norm_line": float(np.sin(i * 0.1) * 0.2),
            "pos_x": 0.0,
            "pos_z": float(i * 0.5),
            "yaw": 0.0,
            "speed": 30.0,
            "accel_z": 0.2,
            "slip_fl": 0.1, "slip_fr": 0.1, "slip_rl": 0.1, "slip_rr": 0.1,
            "timestamp_ms": 1000 + i * dt_ms,
        })
    if include_dirty:
        # 故意注入一个在 train_fh6 之前已知的 dirty session（通过 sessions json 标注）
        os.makedirs(os.path.join(root_dir, "sessions"), exist_ok=True)
        with open(os.path.join(root_dir, "sessions", "dirty_seg.json"), "w", encoding="utf-8") as f:
            json.dump({"driver": "user", "wp_dirty": True}, f)
        rel = "dirty_seg/f_0000.jpg"
        unique_paths.append(rel)
        img = np.full((180, 320, 3), (10, 10, 10), dtype=np.uint8)
        _, buf = cv2.imencode(".jpg", img)
        encoded_blobs.append(buf.tobytes())
        for j in range(5):
            rows.append({
                "session": "dirty_seg",
                "frame_index": j,
                "image_path": rel,
                "steer": 0.0, "accel": 0.0, "brake": 0.0, "norm_line": 0.0,
                "pos_x": 0.0, "pos_z": float(j), "yaw": 0.0, "speed": 10.0,
                "accel_z": 0.0, "slip_fl": 0.0, "slip_fr": 0.0, "slip_rl": 0.0,
                "slip_rr": 0.0, "timestamp_ms": 5000 + j * dt_ms,
            })

    df = pd.DataFrame(rows, columns=cols)
    df.to_csv(os.path.join(root_dir, "index.csv"), index=False)
    if use_clean_csv:
        df_clean = df.iloc[:max(5, n_tot - 2)].copy()
        df_clean.to_csv(os.path.join(root_dir, "index_clean.csv"), index=False)

    prefix = os.path.join(root_dir, f"images_packed_{t4.IMG_WIDTH}x{t4.IMG_HEIGHT}")
    offsets = np.zeros(len(encoded_blobs) + 1, dtype=np.int64)
    with open(f"{prefix}.bin", "wb") as bf:
        for i, blob in enumerate(encoded_blobs):
            bf.write(blob)
            offsets[i + 1] = offsets[i] + len(blob)
    np.save(f"{prefix}.offsets.npy", offsets)
    with open(f"{prefix}.paths.json", "w", encoding="utf-8") as pf:
        json.dump(sorted_or_raw := unique_paths, pf)
    _ = sorted_or_raw


def test_p2_1_status_server_and_ui():
    print("[P2-1] StatusServer 并发安全与监控 UI 数值修正")
    check("PAGE 不再把 val_steer_mae 乘以 8",
          "val_steer_mae*8" not in train_fh6.PAGE and "val_steer_mae.toFixed(4)" in train_fh6.PAGE)

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        state = train_fh6.RunState(td, deadline=None, total_steps_est=100)
        srv = train_fh6.StatusServer(state, 0)
        srv.start()
        try:
            base_url = f"http://127.0.0.1:{srv.port}"
            # 验证 GET 不写盘：删除 status.json 后仅调用 GET /api/status 与 /
            os.remove(state.status_path)
            with urllib.request.urlopen(f"{base_url}/api/status", timeout=3) as r:
                snap = json.loads(r.read().decode("utf-8"))
            with urllib.request.urlopen(f"{base_url}/", timeout=3) as r:
                html = r.read().decode("utf-8")
            check("GET /api/status 不写盘且返回合法快照",
                  not os.path.exists(state.status_path) and snap["phase"] == "init")
            check("GET / 返回监控页 HTML", "V4 多场景训练监控" in html)

            # 并发高频 update + 并发 GET，各 30 次无竞态无异常且观测到动态进度更新
            errors = []
            steps_seen = []
            seen_lock = threading.Lock()

            def writer():
                try:
                    for step in range(1, 41):
                        state.update(phase="training", epoch=1, step=step,
                                     train_loss=round(1.0 / step, 4),
                                     val_steer_mae=0.1234)
                        time.sleep(0.002)
                except Exception as exc:
                    errors.append(f"writer: {exc}")

            def reader():
                try:
                    for _ in range(30):
                        with urllib.request.urlopen(f"{base_url}/api/status", timeout=3) as resp:
                            if resp.status != 200:
                                errors.append(f"status={resp.status}")
                            data = json.loads(resp.read().decode("utf-8"))
                            if "phase" not in data:
                                errors.append("missing phase")
                            with seen_lock:
                                steps_seen.append(int(data.get("step") or 0))
                except Exception as exc:
                    errors.append(f"reader: {exc}")

            t_w = threading.Thread(target=writer)
            t_r1 = threading.Thread(target=reader)
            t_r2 = threading.Thread(target=reader)
            t_w.start()
            t_r1.start()
            t_r2.start()
            t_w.join(timeout=10)
            t_r1.join(timeout=10)
            t_r2.join(timeout=10)
            with urllib.request.urlopen(f"{base_url}/api/status", timeout=3) as r:
                final_snap = json.loads(r.read().decode("utf-8"))
            check("并发写状态与 HTTP GET 轮询零竞态", not errors, str(errors))
            check("并发与终态快照观测到最新步数/数值更新",
                  any(s > 0 for s in steps_seen)
                  and final_snap.get("step") == 40
                  and final_snap.get("phase") == "training"
                  and abs(float(final_snap.get("val_steer_mae", 0.0)) - 0.1234) < 1e-6,
                  f"max_seen={max(steps_seen) if steps_seen else None}, final={final_snap}")

            # 原子保存权重且不留 .tmp；目录独占锁防并发冲突
            dummy_m = torch.nn.Linear(4, 2)
            ckpt_p = state.save_model(dummy_m, "atomic_test.pt")
            tmp_left = [fn for fn in os.listdir(td) if ".tmp" in fn]
            sd_loaded = torch.load(ckpt_p, map_location="cpu", weights_only=True)
            check("RunState.save_model 原子保存且无 .tmp 残留",
                  os.path.isfile(ckpt_p) and not tmp_left and "weight" in sd_loaded)
        finally:
            srv.stop()

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td_lock:
        lock1 = train_fh6.OutputDirLock(td_lock)
        second_blocked = False
        try:
            train_fh6.OutputDirLock(td_lock)
        except RuntimeError:
            second_blocked = True
        finally:
            lock1.release()
        lock2 = train_fh6.OutputDirLock(td_lock)
        lock2.release()
        check("OutputDirLock 阻止同目录二次并发启动并在释放后可重入", second_blocked)


def test_p2_2_packed_store_and_multi_dataset():
    print("[P2-2] 只读打包库复用、多库路由、混合采样与 backbone 冻结")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        d60 = os.path.join(td, "ds_60")
        d20 = os.path.join(td, "ds_20")
        _write_dummy_packed_dataset(
            d60, "sess60", n_rows=20, dt_ms=16, use_clean_csv=True, include_dirty=True,
            color=(30, 60, 220))
        _write_dummy_packed_dataset(
            d20, "sess20", n_rows=20, dt_ms=47, use_clean_csv=False, include_dirty=False,
            color=(220, 60, 30))

        bin60 = os.path.join(d60, f"images_packed_{t4.IMG_WIDTH}x{t4.IMG_HEIGHT}.bin")
        mtime_before = os.path.getmtime(bin60)

        b60 = train_fh6.load_dataset_bundle(
            d60, index_file="auto", val_frac=0.2, gap_frac=0.05,
            drop_dirty=True, ds_tag="ds60")
        b20 = train_fh6.load_dataset_bundle(
            d20, index_file="auto", val_frac=0.2, gap_frac=0.05,
            drop_dirty=True, ds_tag="ds20")

        mtime_after = os.path.getmtime(bin60)
        check("ReadOnlyPackedStore 不修改原 .bin mtime", mtime_after == mtime_before)
        check("auto 优先选用 index_clean.csv",
              os.path.basename(b60["index_path"]) == "index_clean.csv")
        check("60fps 与 20fps 各自独立实测帧率与 stride",
              abs(b60["fps"] - 62.5) < 1.0 and b60["stride_frames"] == 6
              and abs(b20["fps"] - 21.28) < 1.0 and b20["stride_frames"] == 2,
              f"b60=({b60['fps']:.2f},{b60['stride_frames']}), b20=({b20['fps']:.2f},{b20['stride_frames']})")
        check("自动过滤 wp_dirty 会话",
              all("dirty_seg" not in s for s in b60["train_df"]["session"].unique()))

        multi = train_fh6.MultiPackedStore({"ds60": b60["store"], "ds20": b20["store"]})
        roundtrip = pickle.loads(pickle.dumps(multi))
        im60 = roundtrip.get(b60["train_df"].iloc[0]["image_path"])
        im20 = roundtrip.get(b20["train_df"].iloc[0]["image_path"])
        # BGR (30,60,220) -> PackedStore.get() 返回 RGB [220,60,30] (R>B)
        # BGR (220,60,30) -> PackedStore.get() 返回 RGB [30,60,220] (B>R)
        check("MultiPackedStore 路由与 pickle 往返正常",
              im60.shape == (180, 320, 3) and im20.shape == (180, 320, 3)
              and im60[90, 160, 0] > im60[90, 160, 2]
              and im20[90, 160, 2] > im20[90, 160, 0],
              f"px60={im60[90,160].tolist()} px20={im20[90,160].tolist()}")

        sw = train_fh6.build_balanced_sample_weights(
            [b60["train_df"], b20["train_df"]], [1.0, 3.0])
        n0 = len(b60["train_df"])
        m0, m1 = float(sw[:n0].sum()), float(sw[n0:].sum())
        check("build_balanced_sample_weights 质量比匹配 1:3",
              abs(m1 / max(m0, 1e-12) - 3.0) < 1e-6,
              f"m0={m0:.4f}, m1={m1:.4f}")
        for st in (b60["store"], b20["store"], *roundtrip.stores.values()):
            if getattr(st, "_blob", None) is not None and getattr(st._blob, "_mmap", None) is not None:
                st._blob._mmap.close()
                st._blob = None
        del roundtrip, multi, b60, b20
        gc.collect()

        # 过期 index_clean.csv (index.csv mtime 更新) 自动回退 index.csv
        raw_csv_60 = os.path.join(d60, "index.csv")
        clean_csv_60 = os.path.join(d60, "index_clean.csv")
        t_clean = os.path.getmtime(clean_csv_60)
        os.utime(raw_csv_60, (t_clean + 5.0, t_clean + 5.0))
        check("过期 index_clean.csv 在 3 个解析器中均告警回退 index.csv",
              os.path.basename(train_fh6.resolve_index_path(d60, "auto")) == "index.csv"
              and os.path.basename(train_depth_v4.resolve_index_path(d60, "auto")) == "index.csv"
              and os.path.basename(drivable_v4.resolve_index_path(d60, "auto")) == "index.csv")

        # 损坏/截断 .bin 时 ReadOnlyPackedStore 抛出 ValueError
        with open(bin60, "r+b") as bf:
            bf.truncate(max(1, os.path.getsize(bin60) - 8))
        bad_pack_rejected = False
        try:
            train_fh6.ReadOnlyPackedStore(os.path.join(d60, f"images_packed_{t4.IMG_WIDTH}x{t4.IMG_HEIGHT}"))
        except ValueError:
            bad_pack_rejected = True
        check("ReadOnlyPackedStore 截断损坏文件时拒绝加载并抛 ValueError", bad_pack_rejected)

        # frame_index 缺帧时 align_temporal_columns_by_frame_index 精确对齐而不行级错位
        # 对 20fps 数据集 (stride=2, line_f0=round(0.5*21.28)=11)：保留除 frame_index=4 外的行
        raw_df20 = pd.read_csv(os.path.join(d20, "index.csv"))
        gapped_df = raw_df20[raw_df20["frame_index"] != 4].reset_index(drop=True)
        gapped_df["throttle"] = gapped_df["accel"] - gapped_df["brake"]
        gapped_df["slip_front"] = 0.0
        gapped_df["slip_rear"] = 0.0
        aligned = train_fh6.align_temporal_columns_by_frame_index(gapped_df, fps=21.28)
        row_fi5 = aligned[aligned["frame_index"] == 5].iloc[0]
        row_fi6 = aligned[aligned["frame_index"] == 6].iloc[0]
        check("删去离散帧后 prev_throttle 与 stack_path_1 按 frame_index 精确对齐/回退",
              float(row_fi5["prev_throttle"]) == 0.0
              and row_fi6["stack_path_1"] == row_fi6["image_path"],
              f"fi5_prev={row_fi5['prev_throttle']}, fi6_stack1={row_fi6['stack_path_1']}")

    model = DrivingNetV4(n_line_outputs=3, frame_stack=3, n_waypoints=9, n_slip_outputs=6)
    n_tog = train_fh6.set_backbone_frozen(model, True)
    conv_frozen = all(not p.requires_grad for n, p in model.named_parameters() if n.startswith("conv."))
    head_active = any(p.requires_grad for n, p in model.named_parameters() if not n.startswith("conv."))
    check("set_backbone_frozen(True) 仅冻结 conv.*", n_tog > 0 and conv_frozen and head_active)

    bn0 = next(m for m in model.conv.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm))
    rm_before = bn0.running_mean.clone()
    model.train(True)  # 模拟 run_epoch 的 model.train(True)
    with torch.no_grad():
        model(torch.randn(2, 9, 180, 320), torch.zeros(2, 3))
    bn_locked = bool(torch.equal(bn0.running_mean, rm_before))
    check("冻结期间即使调用 model.train(True) 仍锁定 BatchNorm running stats", bn_locked)

    train_fh6.set_backbone_frozen(model, False)
    conv_unfrozen = all(p.requires_grad for n, p in model.named_parameters() if n.startswith("conv."))
    model.train(True)
    with torch.no_grad():
        model(torch.randn(2, 9, 180, 320), torch.zeros(2, 3))
    bn_updated = not bool(torch.equal(bn0.running_mean, rm_before))
    check("set_backbone_frozen(False) 完整解冻 conv.* 并恢复 BN 更新",
          conv_unfrozen and bn_updated)


def test_p2_3_horizontal_fov_and_pick_ckpt():
    print("[P2-3] depth_v4 水平 FOV 几何对齐与安全检查点选择")
    cam = dict(depth_v4.DEFAULT_CAM)
    W, H = 320, 180
    fx, fy, cx, cy = depth_v4._intrinsics(H, W, cam)
    f_expected = focal_length_px(cam, W)
    check("_intrinsics 焦距与 vehicle_geometry.focal_length_px 一致",
          abs(fx - f_expected) < 1e-6 and abs(fy - f_expected) < 1e-6 and cx == 160.0 and cy == 90.0,
          f"fx={fx:.4f} expected={f_expected:.4f}")

    rays, _ = depth_v4.pixel_rays(H, W, cam, torch.device("cpu"))
    rays_np = rays.numpy()
    max_err = 0.0
    checked_pts = 0
    for v in (75, 95, 115, 135):
        for u in (80, 160, 240):
            vg = box_to_ground(float(u), float(v), cam, W, H)
            assert vg is not None
            ray_y = float(rays_np[1, v, u])
            ray_z = float(rays_np[2, v, u])
            t = -cam["cam_height"] / ray_y
            fwd_depth = t * ray_z - cam["cam_back"]
            err = abs(fwd_depth - vg[1])
            max_err = max(max_err, err)
            checked_pts += 1
    check("pixel_rays 地面反投影与 box_to_ground 误差 < 1e-3m",
          checked_pts == 12 and max_err < 1e-3, f"max_err={max_err:.6f}m")

    bad_fov_rejected = True
    for bad in (0.0, 180.0, float("nan")):
        try:
            depth_v4._intrinsics(H, W, {**cam, "cam_fov_deg": bad})
            bad_fov_rejected = False
        except ValueError:
            pass
    check("非法 FOV 抛出 ValueError", bad_fov_rejected)

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        for fn in ("model_v4_best.pt", "model_v4_stopped.pt", "model_v4_2.pt", "model_v4_10.pt"):
            with open(os.path.join(td, fn), "wb") as f:
                f.write(b"x")
        p1 = train_depth_v4.pick_model_file(td, None)
        p2 = drivable_v4.pick_model_file(td, None)
        check("pick_model_file 选出最大数字 epoch 且不被 best/stopped 干扰",
              os.path.basename(p1) == "model_v4_10.pt" and os.path.basename(p2) == "model_v4_10.pt",
              f"got {(os.path.basename(p1), os.path.basename(p2))}")

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td2:
            with open(os.path.join(td2, "model_v4_best.pt"), "wb") as f:
                f.write(b"x")
            check("仅含 best 检查点时安全回退 model_v4_best.pt",
                  os.path.basename(train_depth_v4.pick_model_file(td2, None)) == "model_v4_best.pt"
                  and os.path.basename(drivable_v4.pick_model_file(td2, None)) == "model_v4_best.pt")

    # drivable_v4 非法/全留出 val_sessions 保护
    df_split = pd.DataFrame({
        "session": ["s1"] * 10 + ["s2"] * 10,
        "frame_index": list(range(10)) + list(range(10)),
    })
    bad_missing = bad_all = False
    try:
        drivable_v4.split_train_val_df(df_split, val_sessions_str="nonexistent")
    except ValueError:
        bad_missing = True
    try:
        drivable_v4.split_train_val_df(df_split, val_sessions_str="s1,s2")
    except ValueError:
        bad_all = True
    check("drivable_v4.split_train_val_df 拒绝不存在或全留出会话", bad_missing and bad_all)

    # eval_p2_calibration 双向 KL 区分与样本内归一化相关性
    conf_t = torch.tensor([[3.0, 0.0, -1.0], [1.0, 2.0, -2.0]], dtype=torch.float32)
    d_t = torch.tensor([[0.1, 1.5, 3.0], [1.0, 0.2, 4.0]], dtype=torch.float32)
    cal = eval_p2_calibration.compute_calibration_metrics(
        conf_t, d_t, [1.0, 1.0], top1_m=0.5, mean_m=1.5, oracle_m=0.4)
    check("eval_p2_calibration 区分双向 KL 且样本内归一化 Spearman=1.0",
          "kl_q_to_p_t2" in cal and "kl_p_to_q_t2" in cal
          and cal["kl_q_to_p_t2"] != cal["kl_p_to_q_t2"]
          and cal["within_sample_norm_spearman"] > 0.99,
          f"cal={cal}")


def test_p2_4_retrained_heads_smoke(require_weights=False):
    global SKIP
    print("[P2-4] 重训后水平 FOV 辅助头元数据与前向冒烟")
    depth_pt = os.path.join(ROOT, "data", "models", "run_depth", "depth_head.pt")
    depth_meta_p = os.path.join(ROOT, "data", "models", "run_depth", "depth_train_meta.json")
    driv_pt = os.path.join(ROOT, "data", "models", "run_drivable", "drivable_head.pt")
    driv_meta_p = os.path.join(ROOT, "data", "models", "run_drivable", "drivable_train_meta.json")

    if not (os.path.isfile(depth_pt) and os.path.isfile(depth_meta_p)
            and os.path.isfile(driv_pt) and os.path.isfile(driv_meta_p)):
        if require_weights:
            check("重训后 P2 辅助头权重与元数据存在", False, "缺少必需权重或元数据")
        else:
            SKIP += 1
            print("  [SKIP] 尚未生成完整 P2 辅助头权重/元数据（传入 --require-weights 可强制失败）")
        return

    with open(depth_meta_p, encoding="utf-8") as f:
        dm = json.load(f)
    with open(driv_meta_p, encoding="utf-8") as f:
        drm = json.load(f)
    check("depth_train_meta.json 标记水平 FOV 且含验证光度损失",
          dm.get("fov_mode") == "horizontal" and dm.get("val_photometric_loss") is not None)
    check("drivable_train_meta.json 标记水平 FOV 且正式训练 >=4000 步",
          drm.get("fov_mode") == "horizontal" and int(drm.get("steps", 0)) >= 4000)

    x = torch.zeros(1, 9, 180, 320)
    st = torch.zeros(1, 3)

    m_d = depth_v4.DrivingNetV4Depth(n_line_outputs=3, frame_stack=3, n_waypoints=9, n_slip_outputs=6).eval()
    m_d.depth_head.load_state_dict(torch.load(depth_pt, map_location="cpu", weights_only=True))
    with torch.no_grad():
        m_d(x, st)
        inv = m_d.predict_invdepth()
    check("新 depth_head.pt 推理输出有限且在 [0,1]",
          bool(torch.isfinite(inv).all()) and float(inv.min()) >= 0.0 and float(inv.max()) <= 1.0)

    m_dr = drivable_v4.DrivingNetV4Drivable(n_line_outputs=3, frame_stack=3, n_waypoints=9, n_slip_outputs=6).eval()
    m_dr.drivable_head.load_state_dict(torch.load(driv_pt, map_location="cpu", weights_only=True))
    with torch.no_grad():
        m_dr(x, st)
        lg = m_dr.predict_logits()
    check("新 drivable_head.pt 推理输出有限且形状正确",
          bool(torch.isfinite(lg).all()) and tuple(lg.shape) == (1, 1, 24, 40),
          f"shape={tuple(lg.shape)}")


def main():
    p = argparse.ArgumentParser(description="P2 专项回归测试")
    p.add_argument("--require-weights", action="store_true",
                   help="若缺少重训后的辅助头权重/元数据则直接判 FAIL（等价 REQUIRE_P2_WEIGHTS=1）")
    args = p.parse_args()
    req = args.require_weights or os.environ.get("REQUIRE_P2_WEIGHTS") == "1"

    test_p2_1_status_server_and_ui()
    test_p2_2_packed_store_and_multi_dataset()
    test_p2_3_horizontal_fov_and_pick_ckpt()
    test_p2_4_retrained_heads_smoke(require_weights=req)
    print(f"\nP2 测试总计: {PASS} 通过, {SKIP} 跳过, {FAIL} 失败")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
