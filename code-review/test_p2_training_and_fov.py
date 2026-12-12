# -*- coding: utf-8 -*-
"""P2 训练管线、并发状态服务、多库混合与水平 FOV 统一回归测试。

运行:
    python code-review/test_p2_training_and_fov.py
"""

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
import train_depth_v4
import train_fh6
import train_v4 as t4
from model_v4 import DrivingNetV4
from vehicle_geometry import box_to_ground, focal_length_px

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

            # 并发高频 update + 并发 GET，各 30 次无竞态无异常
            errors = []
            stop_ev = threading.Event()

            def writer():
                try:
                    for step in range(1, 41):
                        state.update(phase="training", epoch=1, step=step,
                                     train_loss=round(1.0 / step, 4),
                                     val_steer_mae=0.1234)
                        time.sleep(0.002)
                except Exception as exc:
                    errors.append(f"writer: {exc}")
                finally:
                    stop_ev.set()

            def reader():
                try:
                    for _ in range(30):
                        with urllib.request.urlopen(f"{base_url}/api/status", timeout=3) as resp:
                            if resp.status != 200:
                                errors.append(f"status={resp.status}")
                            data = json.loads(resp.read().decode("utf-8"))
                            if "phase" not in data:
                                errors.append("missing phase")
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
            check("并发写状态与 HTTP GET 轮询零竞态", not errors, str(errors))
        finally:
            srv.stop()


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

    model = DrivingNetV4(n_line_outputs=3, frame_stack=3, n_waypoints=9, n_slip_outputs=6)
    n_tog = train_fh6.set_backbone_frozen(model, True)
    conv_frozen = all(not p.requires_grad for n, p in model.named_parameters() if n.startswith("conv."))
    head_active = any(p.requires_grad for n, p in model.named_parameters() if not n.startswith("conv."))
    check("set_backbone_frozen(True) 仅冻结 conv.*", n_tog > 0 and conv_frozen and head_active)
    train_fh6.set_backbone_frozen(model, False)
    conv_unfrozen = all(p.requires_grad for n, p in model.named_parameters() if n.startswith("conv."))
    check("set_backbone_frozen(False) 完整解冻 conv.*", conv_unfrozen)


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

        with tempfile.TemporaryDirectory() as td2:
            with open(os.path.join(td2, "model_v4_best.pt"), "wb") as f:
                f.write(b"x")
            check("仅含 best 检查点时安全回退 model_v4_best.pt",
                  os.path.basename(train_depth_v4.pick_model_file(td2, None)) == "model_v4_best.pt"
                  and os.path.basename(drivable_v4.pick_model_file(td2, None)) == "model_v4_best.pt")


def test_p2_4_retrained_heads_smoke():
    print("[P2-4] 重训后水平 FOV 辅助头元数据与前向冒烟")
    depth_pt = os.path.join(ROOT, "data", "models", "run_depth", "depth_head.pt")
    depth_meta_p = os.path.join(ROOT, "data", "models", "run_depth", "depth_train_meta.json")
    driv_pt = os.path.join(ROOT, "data", "models", "run_drivable", "drivable_head.pt")
    driv_meta_p = os.path.join(ROOT, "data", "models", "run_drivable", "drivable_train_meta.json")

    if not (os.path.isfile(depth_pt) and os.path.isfile(depth_meta_p)
            and os.path.isfile(driv_pt) and os.path.isfile(driv_meta_p)):
        print("  [SKIP] 尚未生成完整 P2 辅助头权重/元数据")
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
    test_p2_1_status_server_and_ui()
    test_p2_2_packed_store_and_multi_dataset()
    test_p2_3_horizontal_fov_and_pick_ckpt()
    test_p2_4_retrained_heads_smoke()
    print(f"\nP2 测试总计: {PASS} 通过, {FAIL} 失败")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
