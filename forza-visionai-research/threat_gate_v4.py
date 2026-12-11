# -*- coding: utf-8 -*-
"""P1b 米制威胁闸门：把 YOLO 框经单目反投影得到的 (fwd, lat) 估算距离，
转成确定性的安全规则——不再依赖图像空间的 danger_score 代理。

危险判定（保守起点，需实测调参）：
    EMERGENCY: 同车道前方 fwd < brake_dist  -> 强制刹车 (throttle <= -0.7)
    SLOW:      同车道前方 fwd < slow_dist   -> 收油 (throttle <= 0.15)
    同车道 = |lat| <= lat_window（约一个车位居中）
距离来自 vehicle_geometry 的地平面反投影（估算非实测，可用区间约 2~60m），
近于 2m / 远于 60m / 地平线区的框不参与闸门（该区间几何不可信）。
"""

import math
from dataclasses import replace

import numpy as np

from vehicle_geometry import estimate_vehicles, MAX_ESTIMATED_DISTANCE_M

DEPTH_MIN_M = 2.0
DEPTH_MAX_M = 100.0


def box_depth_forward(box, invdepth_map, cam_calib,
                      img_w: int = 320, img_h: int = 180):
    """从 DepthHead 逆深度图中提取目标框核心区域的车前估算距离 (m)。

    使用框内中下核心区域（避开边缘背景与车顶天空），按 depth_v4 口径反算深度
    并扣除 cam_back。无效或天空饱和时返回 None。
    """
    if invdepth_map is None:
        return None
    arr = np.asarray(invdepth_map, dtype=np.float32)
    if arr.ndim != 2 or arr.size == 0:
        return None
    try:
        x1, y1, x2, y2 = (float(box[0]), float(box[1]),
                          float(box[2]), float(box[3]))
    except Exception:
        return None
    dh, dw = arr.shape
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    cx0 = x1 + 0.20 * bw
    cx1 = x2 - 0.20 * bw
    cy0 = y1 + 0.35 * bh
    cy1 = y2 - 0.10 * bh
    ix0 = int(np.clip(math.floor(cx0 * dw / max(img_w, 1)), 0, dw - 1))
    ix1 = int(np.clip(math.ceil(cx1 * dw / max(img_w, 1)), ix0 + 1, dw))
    iy0 = int(np.clip(math.floor(cy0 * dh / max(img_h, 1)), 0, dh - 1))
    iy1 = int(np.clip(math.ceil(cy1 * dh / max(img_h, 1)), iy0 + 1, dh))
    patch = arr[iy0:iy1, ix0:ix1]
    finite = patch[np.isfinite(patch)]
    if finite.size == 0:
        return None
    a_med = float(np.clip(np.median(finite), 0.0, 1.0))
    d_cam = 1.0 / (a_med * (1.0 / DEPTH_MIN_M - 1.0 / DEPTH_MAX_M)
                   + 1.0 / DEPTH_MAX_M)
    cam_back = float((cam_calib or {}).get("cam_back", 6.5))
    fwd_depth = d_cam - cam_back
    if (not math.isfinite(fwd_depth)
            or fwd_depth <= 0.0
            or fwd_depth >= DEPTH_MAX_M - cam_back - 1.0):
        return None
    return float(fwd_depth)


def fuse_forward_distance(fwd_geom: float, fwd_depth,
                          depth_weight: float = 0.35,
                          max_ratio: float = 2.5):
    """融合地平面反投影距离与单目深度头距离，返回 (fused_m, source)。

    分歧过大（ratio > max_ratio）时采取安全保守策略：取二者更近距离
    ("fused_conservative")，避免偏远深度压低近车告警，同时保留上坡近车前拉能力。
    """
    fwd_geom = float(fwd_geom)
    if (fwd_depth is None
            or not math.isfinite(depth_weight)
            or depth_weight <= 0.0
            or not math.isfinite(fwd_depth)):
        return fwd_geom, "geom"
    fwd_depth = float(fwd_depth)
    w = float(np.clip(depth_weight, 0.0, 1.0))
    ratio = max(fwd_geom, fwd_depth) / max(min(fwd_geom, fwd_depth), 0.5)
    if ratio <= max_ratio:
        return (1.0 - w) * fwd_geom + w * fwd_depth, "fused"
    return min(fwd_geom, fwd_depth), "fused_conservative"


class ThreatGate:
    def __init__(self, brake_dist=12.0, slow_dist=22.0, lat_window=2.6,
                 min_fwd=2.0, max_fwd=None, depth_weight=0.35):
        dw = float(depth_weight)
        if not math.isfinite(dw) or not (0.0 <= dw <= 1.0):
            raise ValueError(
                f"depth_weight 须为 [0.0, 1.0] 内有限浮点数，收到: {depth_weight!r}")
        self.brake_dist = brake_dist
        self.slow_dist = slow_dist
        self.lat_window = lat_window
        self.min_fwd = min_fwd
        self.max_fwd = max_fwd or MAX_ESTIMATED_DISTANCE_M
        self.depth_weight = dw

    def evaluate(self, boxes, cam_calib, vehicles=None, invdepth=None):
        """boxes: [(x1,y1,x2,y2,conf,cls), ...] -> (dict, nearest)

        vehicles: 可选，调用方已算好的 estimate_vehicles 结果（避免每帧重复反投影）。
        invdepth: 可选，DepthHead 输出的 2D 逆深度图 (H_d, W_d)，与地平面反投影融合。
        level: "NONE" / "SLOW" / "EMERGENCY"
        """
        level, nearest, n_inlane = "NONE", None, 0
        nearest_fwd = -1.0
        nearest_geom = -1.0
        nearest_depth = None
        nearest_src = "none"
        est_list = vehicles if vehicles is not None else estimate_vehicles(boxes, cam_calib)
        for v in est_list:
            if abs(v.lat) > self.lat_window:
                continue
            fwd_d = (box_depth_forward(v.box, invdepth, cam_calib)
                     if (invdepth is not None and self.depth_weight > 0.0)
                     else None)
            fwd_eff, src = fuse_forward_distance(
                v.fwd, fwd_d, depth_weight=self.depth_weight)
            # 安全底线：若几何距离已进入减速/制动区，不允许偏远深度清除安全门槛
            if v.fwd < self.brake_dist and fwd_eff >= self.brake_dist:
                fwd_eff, src = float(v.fwd), "geom_safety_floor"
            elif v.fwd < self.slow_dist and fwd_eff >= self.slow_dist:
                fwd_eff, src = float(v.fwd), "geom_safety_floor"
            if not (self.min_fwd <= fwd_eff <= self.max_fwd):
                continue
            n_inlane += 1
            if nearest is None or fwd_eff < nearest_fwd:
                nearest = v
                nearest_fwd = fwd_eff
                nearest_geom = float(v.fwd)
                nearest_depth = fwd_d
                nearest_src = src
        if nearest is not None:
            if nearest_fwd < self.brake_dist:
                level = "EMERGENCY"
            elif nearest_fwd < self.slow_dist:
                level = "SLOW"
        nearest_out = (
            replace(nearest, fwd=float(nearest_fwd),
                    distance=float(math.hypot(nearest.lat, nearest_fwd)))
            if nearest is not None else None
        )
        return {
            "level": level,
            "fwd": float(nearest_fwd) if nearest is not None else -1.0,
            "lat": float(nearest.lat) if nearest is not None else 0.0,
            "conf": float(nearest.conf) if nearest is not None else 0.0,
            "n_inlane": n_inlane,
            "fwd_geom": float(nearest_geom) if nearest is not None else -1.0,
            "fwd_depth": float(nearest_depth) if nearest_depth is not None else -1.0,
            "fwd_source": nearest_src if nearest is not None else "none",
        }, nearest_out
