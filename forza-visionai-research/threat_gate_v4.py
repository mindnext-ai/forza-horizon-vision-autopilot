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

from vehicle_geometry import estimate_vehicles, MAX_ESTIMATED_DISTANCE_M


class ThreatGate:
    def __init__(self, brake_dist=12.0, slow_dist=22.0, lat_window=2.6,
                 min_fwd=2.0, max_fwd=None):
        self.brake_dist = brake_dist
        self.slow_dist = slow_dist
        self.lat_window = lat_window
        self.min_fwd = min_fwd
        self.max_fwd = max_fwd or MAX_ESTIMATED_DISTANCE_M

    def evaluate(self, boxes, cam_calib, vehicles=None):
        """boxes: [(x1,y1,x2,y2,conf,cls), ...] -> (dict, nearest)

        vehicles: 可选，调用方已算好的 estimate_vehicles 结果（避免每帧重复反投影）。
        level: "NONE" / "SLOW" / "EMERGENCY"
        """
        level, nearest, n_inlane = "NONE", None, 0
        est_list = vehicles if vehicles is not None else estimate_vehicles(boxes, cam_calib)
        for v in est_list:
            if not (self.min_fwd <= v.fwd <= self.max_fwd):
                continue
            if abs(v.lat) > self.lat_window:
                continue
            n_inlane += 1
            if nearest is None or v.fwd < nearest.fwd:
                nearest = v
        if nearest is not None:
            if nearest.fwd < self.brake_dist:
                level = "EMERGENCY"
            elif nearest.fwd < self.slow_dist:
                level = "SLOW"
        return {
            "level": level,
            "fwd": float(nearest.fwd) if nearest else -1.0,
            "lat": float(nearest.lat) if nearest else 0.0,
            "conf": float(nearest.conf) if nearest else 0.0,
            "n_inlane": n_inlane,
        }, nearest
