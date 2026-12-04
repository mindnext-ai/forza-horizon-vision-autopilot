# -*- coding: utf-8 -*-
"""V3 车辆检测与危险度蒙版：YOLOv8n + 高斯模糊 绿/黄/红 光晕。

工作方式：
  - CarDetector 封装 ultralytics YOLOv8n（COCO 预训练），只保留车辆类
    （car/motorcycle/bus/truck），在捕获帧上做目标检测。
  - danger_heatmap()：把每个车辆框按"接近程度"（框大小 + 纵向位置）
    画成椭圆光斑并做高斯模糊，得到 0~1 危险度图；
    再经 colorize_heatmap 映射为 绿(远/低危) → 黄 → 红(近/高危)，
    低危险区域透明，危险区域呈柔和红色光晕。
  - danger_score()：全图危险度 0~1，供安全层做"前方有车"自动减速。

依赖：ultralytics（可选；未安装时检测自动关闭，不影响驾驶）。
"""

import os

import numpy as np
import cv2

VEHICLE_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
DEFAULT_WEIGHTS = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "data", "models", "yolov8n.pt")


class CarDetector:
    """YOLOv8n 车辆检测器（懒加载，未装 ultralytics 时可用性为 False）。"""

    def __init__(self, weights=DEFAULT_WEIGHTS, device="cuda", conf=0.35):
        self.weights = weights
        self.device = device
        self.conf = conf
        self.model = None
        try:
            from ultralytics import YOLO
            self.model = YOLO(weights)
        except Exception as e:
            print(f"[V3] 车辆检测不可用（未安装 ultralytics 或权重缺失）: {e}")

    def available(self) -> bool:
        return self.model is not None

    def detect(self, bgr: np.ndarray) -> list:
        """返回车辆框 [(x1, y1, x2, y2, conf, cls_name), ...]。"""
        if self.model is None or bgr is None or bgr.size == 0:
            return []
        try:
            r = self.model.predict(
                bgr, imgsz=320, verbose=False, device=self.device,
                conf=self.conf, classes=list(VEHICLE_CLASSES))
        except Exception as e:
            print(f"[V3] 检测失败: {e}")
            return []
        out = []
        if r and len(r[0].boxes):
            for box in r[0].boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                cls = int(box.cls[0])
                out.append((float(x1), float(y1), float(x2), float(y2),
                            float(box.conf[0]), VEHICLE_CLASSES.get(cls, "car")))
        return out


def _closeness(x1, y1, x2, y2, h):
    """接近度 0~1：框越大且越靠画面下方 = 越近。"""
    bh = max(float(y2 - y1), 8.0)
    size_ratio = min(bh / max(h, 1), 1.0)
    closeness = float(np.clip((size_ratio - 0.10) / 0.45, 0.0, 1.0))
    cy = (float(y1) + float(y2)) / 2.0
    vertical = float(np.clip((cy / max(h, 1) - 0.30) / 0.50, 0.0, 1.0))
    return float(np.clip(0.55 * closeness + 0.45 * vertical, 0.0, 1.0))


def danger_heatmap(h: int, w: int, detections: list,
                   blur: float = 35.0) -> np.ndarray:
    """车辆框 -> 高斯模糊危险度图 (H, W) float32 [0,1]。"""
    risk = np.zeros((h, w), dtype=np.float32)
    if not detections:
        return risk
    for x1, y1, x2, y2, conf, _cls in detections:
        d = _closeness(x1, y1, x2, y2, h)
        if d <= 0.05:
            continue
        bw = max(float(x2 - x1), 12.0)
        bh = max(float(y2 - y1), 12.0)
        cx, cy = (float(x1) + float(x2)) / 2.0, (float(y1) + float(y2)) / 2.0
        cv2.ellipse(risk, (int(cx), int(cy)),
                    (int(bw * 0.9), int(bh * 0.9)), 0, 0, 360, float(d * conf), -1)
    if blur > 1.0:
        risk = cv2.GaussianBlur(risk, (0, 0), blur)
    return np.clip(risk, 0.0, 1.0)


def danger_score(detections: list, h: int = 180) -> float:
    """全图危险度 0~1（各车接近度 x 置信度 取最大）。"""
    s = 0.0
    for x1, y1, x2, y2, conf, _cls in detections:
        s = max(s, _closeness(x1, y1, x2, y2, h) * float(conf))
    return float(s)


def danger_color(score: float) -> tuple:
    """危险度 -> RGB：低=绿，中=黄/橙，高=红。"""
    if score >= 0.70:
        return (255, 0, 0)
    if score >= 0.45:
        return (255, 140, 0)
    if score >= 0.25:
        return (255, 255, 0)
    return (0, 255, 0)


def box_color(x1, y1, x2, y2, conf, h=180) -> tuple:
    """单个车辆框的危险色（接近度 x 置信度）。"""
    return danger_color(_closeness(x1, y1, x2, y2, h) * float(conf))
