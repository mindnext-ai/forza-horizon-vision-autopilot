# -*- coding: utf-8 -*-
"""单目测距与 3D 定位：把 YOLO 的 2D 检测框换算成车体坐标系下的位置。

**这是估算，不是测量。** 必须把前提写清楚，否则用的人会把估计当成实测：

  1. 用针孔相机模型，结合**游戏内固定 chase cam** 的已知几何：
     相机在车后上方，俯角固定，FOV 来自实际游戏截图标定
     （`data/overlay_cam.json` 的 cam_height / cam_back / cam_pitch_deg / cam_fov_deg）。
  2. 由检测框**底边**（车轮接地线）反投影到地面，得到纵向距离 `fwd`；
     由框中心横向位置反投影得到横向偏移 `lat`。
  3. 用**已知参照物**（本车宽 1.9m、车道约 3.5m）估计目标宽度，
     从而给出尺寸——这是假设，不是测量。

已知误差来源（画面上会标注为"估算"）：
  * 目标实际尺寸未知（卡车/摩托差异很大）；
  * 车辆腾空、上下坡时底边不在地平面上，纵向距离会偏；
  * 相机参数是离线标定的常量，游戏切换视角（车内/引擎盖）后不再成立。

**可用距离区间（重要，实测过）**：
游戏是第三人称 chase cam，相机在车后约 6.5~7m、高 3~4m。
画面底部对应的是**相机正下方偏后**的地面，也就是自车车体底下甚至车后 ——
所以接地线越靠近画面底部，反投影出的纵向距离就越小，甚至会变成负数。
以默认参数实测：

    y=179（画面最底） -> fwd ≈ -1.4m   （在自车后方，无意义）
    y=149             -> fwd ≈ +0.5m   （几乎贴到车头）
    y=137             -> fwd ≈ +1.7m   ┐
    y= 95             -> fwd ≈ +10.8m  ├ 可用区间
    y= 65             -> fwd ≈ +57m    ┘
    y= 59             -> fwd ≈ +125m   （已接近地平线，误差爆炸）
    y<=53             -> None          （射线朝上，打不到地面）

即：**只有中远距离（约 2~60m）的目标能给出可信的纵向距离**；
更近的目标要么落在自车周围、要么根本不在画面里（第三人称看不到紧贴车头的车）。
这是单目 + 固定追尾视角的物理限制，不是实现缺陷，界面上会如实标注。
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass

#: 默认相机参数：与 drive_v4 的 TrajectoryOverlay 默认值 / overlay_cam.json 一致。
#: 注意：depth_v4.py 与 drivable_v4.py 暂保留历史垂直 FOV 口径以兼容已训练 8000 步的
#: depth_head.pt 权重，计划在 P2 重训辅助头时统一为水平 FOV。
DEFAULT_CAM = {
    "cam_height": 2.8,      # 相机离地高度（米）
    "cam_back": 6.5,        # 相机在车后多远（米）
    "cam_pitch_deg": 8.0,   # 俯角（度）
    "cam_fov_deg": 75.0,    # 水平视场角（度），与 drive_v4 TrajectoryOverlay._project 一致
}

#: 图像尺寸（与 drive_v4 训练/推理一致）
IMG_W, IMG_H = 320, 180

#: 车轮接地线在框内的比例：检测框底边通常略低于轮胎接地点
GROUND_LINE_RATIO = 0.98

#: 估算用的典型车辆宽度（米），仅用于给出一个合理的尺寸
TYPICAL_VEHICLE_WIDTH_M = 1.85

#: 距离上限：超过这个距离的估算不可信，直接丢弃
MAX_ESTIMATED_DISTANCE_M = 120.0

#: 横向偏移上限（米），超过说明是侧方目标/误检
MAX_LATERAL_M = 30.0

#: 允许反投影的最靠上（最远）的一行，以图像高度比例表示。
#: chase cam 俯角很小：画面里只有靠下的一条带子落在地面上，
#: 再往上射线就朝上（打到天空）或距离暴涨到没有意义。
#: 默认相机实测：y/H >= 0.36（y>=65）的部分才解出 0.5~60m 的合理距离，
#: 所以这里卡在 0.36 —— 比它更靠上的框直接判为"地平线区，不可解"。
#: 注意这个方向：**数值越小代表越靠画面顶部（越远）**。
MIN_GROUND_PIXEL_RATIO = 0.36

#: 纵向距离的可用下限（米）。低于它说明目标已经在自车车体范围内，
#: 第三人称视角下这种"紧贴车头的车"本来就不该出现在画面里，
#: 反投影出的小距离/负距离是几何假象，直接丢弃。
MIN_USABLE_FORWARD_M = 1.5


CAM_BOUNDS = {
    "cam_height": (0.1, 50.0),
    "cam_back": (0.0, 50.0),
    "cam_pitch_deg": (-85.0, 85.0),
    "cam_fov_deg": (5.0, 175.0),
}


def validate_cam_calib(camera: dict, strict: bool = False) -> dict:
    """校验相机标定参数的有限性与物理有效范围。

    strict=True 时对越界或非有限值抛 ValueError（用于显式 CLI 传参）；
    strict=False 时回退到 DEFAULT_CAM 对应默认值（用于读取外部 JSON 标定文件）。
    """
    out = dict(DEFAULT_CAM)
    for key, (lo, hi) in CAM_BOUNDS.items():
        if key not in camera:
            continue
        raw = camera[key]
        try:
            val = float(raw)
        except (TypeError, ValueError) as exc:
            if strict:
                raise ValueError(f"相机参数 {key} 无法解析为数值: {raw!r}") from exc
            continue
        if not math.isfinite(val) or not (lo <= val <= hi):
            if strict:
                raise ValueError(f"相机参数 {key}={val} 越界，需在 [{lo}, {hi}] 内")
            continue
        out[key] = val
    return out


def load_camera(path: str = "") -> dict:
    """读取标定相机参数；缺失、损坏或字段越界时安全回退默认值。"""
    cam = dict(DEFAULT_CAM)
    if path and os.path.isfile(path):
        try:
            with open(path, "r", encoding="utf-8") as handle:
                saved = json.load(handle)
            if isinstance(saved, dict):
                return validate_cam_calib(saved, strict=False)
        except Exception:
            pass
    return cam


def focal_length_px(camera: dict, img_w: int = IMG_W) -> float:
    """按水平 FOV 计算像素焦距（与 drive_v4 TrajectoryOverlay._project 一致）。
    FOV 非法（<=0 或 >=180）时返回 0.0，避免除零。"""
    try:
        fov = float(camera["cam_fov_deg"])
    except (KeyError, TypeError, ValueError):
        return 0.0
    if not math.isfinite(fov) or not (0.0 < fov < 180.0):
        return 0.0
    tan_half = math.tan(math.radians(fov) / 2.0)
    if tan_half <= 1e-9:
        return 0.0
    return (img_w / 2.0) / tan_half


def box_to_ground(fx_px: float, fy_px: float, camera: dict,
                  img_w: int = IMG_W, img_h: int = IMG_H):
    """把图像上的一个像素点反投影到地平面，返回 (lat, fwd) 米；不可解时 None。

    针孔模型 + 相机俯角（水平 FOV 口径，与 TrajectoryOverlay._project 互逆）：
      f  = (W/2) / tan(fov/2)               焦距（像素）
      从主点算偏移: dx = fx - W/2, dy = fy - H/2
      相机坐标系方向（前 = 视线方向，向下为俯角 tilt）
      地面在相机下方 h 米处。
    """
    f = focal_length_px(camera, img_w)
    if f <= 1e-6:
        return None

    dx = fx_px - img_w / 2.0
    dy = fy_px - img_h / 2.0

    # 该像素对应射线的方向（相机系：x 右，y 下，z 前）
    rx, ry, rz = dx, dy, f

    # 相机系 -> 世界系（X 右，Y 前，Z 上）：相机向下俯了 tilt 角。
    # 纯向前看是 (0, 0, 1)；俯下 tilt 后前方分量要往下走，
    # 因此 Z 分量为 -sin(tilt)、且"画面上方"（ry<0）对应更抬高：
    #     wy = rz*cos(tilt) - ry*sin(tilt)
    #     wz = -rz*sin(tilt) - ry*cos(tilt)
    # 校验：倾斜角为 0 时，画面底部（ry>0）的 wz<0，能打到地面 —— 符合直觉。
    tilt = math.radians(camera["cam_pitch_deg"])
    cos_t, sin_t = math.cos(tilt), math.sin(tilt)
    wx = rx
    wy = rz * cos_t - ry * sin_t
    wz = -rz * sin_t - ry * cos_t

    if wz >= -1e-6:
        # 射线不向下，永远打不到地面（画面上方/地平线以上）
        return None

    # 相机位置：车后 cam_back、高 cam_height
    h = camera["cam_height"]
    t = -h / wz                      # 走到 z=0 平面所需的参数
    if t <= 0:
        return None
    lat = t * wx
    fwd = t * wy - camera["cam_back"]
    return lat, fwd


@dataclass
class EstimatedVehicle:
    """一个由 2D 框估算出来的周围车辆。"""

    lat: float
    fwd: float
    distance: float
    width_m: float
    conf: float
    cls_name: str
    box: tuple
    closeness: float

    def as_dict(self) -> dict:
        return {
            "lat": round(self.lat, 2),
            "fwd": round(self.fwd, 2),
            "distance": round(self.distance, 2),
            "width_m": round(self.width_m, 2),
            "conf": round(self.conf, 3),
            "cls": self.cls_name,
            "box": [round(float(v), 1) for v in self.box],
            "closeness": round(self.closeness, 3),
        }


def estimate_vehicles(boxes, camera: dict, img_w: int = IMG_W,
                      img_h: int = IMG_H,
                      min_distance: float = MIN_USABLE_FORWARD_M
                      ) -> list[EstimatedVehicle]:
    """把 YOLO 检测框列表转成车体坐标系下的估算位置。

    boxes 元素格式: (x1, y1, x2, y2, conf, cls_name)
    返回按距离从近到远排序的列表；无法定位的框直接丢弃（不猜）。
    """
    out: list[EstimatedVehicle] = []
    if not boxes:
        return out

    for box in boxes:
        try:
            x1, y1, x2, y2, conf, cls_name = box[:6]
        except Exception:
            continue

        bw = max(1.0, float(x2) - float(x1))
        bh = max(1.0, float(y2) - float(y1))
        cx = (float(x1) + float(x2)) / 2.0
        # 用底边略上一点的位置当接地线
        ground_y = float(y1) + bh * GROUND_LINE_RATIO

        # 太靠近画面上方的框落在"地平线区"，反投影距离会爆掉，直接判为不可解
        if ground_y < img_h * MIN_GROUND_PIXEL_RATIO:
            continue

        center = box_to_ground(cx, ground_y, camera, img_w, img_h)
        if center is None:
            continue
        lat, fwd = center

        if not (math.isfinite(lat) and math.isfinite(fwd)):
            continue
        if fwd <= min_distance or fwd > MAX_ESTIMATED_DISTANCE_M:
            continue
        if abs(lat) > MAX_LATERAL_M:
            continue

        # 由框宽反推目标宽度（用同一深度的像素尺度）
        f = focal_length_px(camera, img_w)
        width_m = TYPICAL_VEHICLE_WIDTH_M
        if f > 1e-6:
            try:
                depth = max(1.0, math.hypot(fwd + camera["cam_back"], camera["cam_height"]))
                width_m = float(np_clip(bw * depth / f, 0.4, 6.0))
            except Exception:
                pass

        # 接近度沿用 detector_v3 的口径：框越高越靠近
        size_ratio = min(bh / max(img_h, 1), 1.0)
        closeness = float(np_clip((size_ratio - 0.10) / 0.45, 0.0, 1.0))

        out.append(EstimatedVehicle(
            lat=float(lat), fwd=float(fwd),
            distance=float(math.hypot(lat, fwd)),
            width_m=width_m, conf=float(conf), cls_name=str(cls_name),
            box=(float(x1), float(y1), float(x2), float(y2)),
            closeness=closeness))

    out.sort(key=lambda v: v.distance)
    return out


def np_clip(value: float, lo: float, hi: float) -> float:
    return lo if value < lo else (hi if value > hi else value)
