# -*- coding: utf-8 -*-
"""V3 注意力与车道线可视化：Grad-CAM 热度图 + 蓝色引导线检测 + 风险配色 + 车道走廊。

说明：
  - Grad-CAM：对模型 line 头（决定转向的感知头）做梯度热力图，
    输出 0~1 热度图，映射为 绿(低关注) → 黄 → 红(高关注)。
  - 蓝色引导线检测：游戏开启"行驶路线=全程"时路面有蓝色引导线，
    用 HSV 颜色阈值在捕获帧上检测并提取折线，画到叠加层作为"车道线蒙版"。
  - 车道走廊：围绕模型预测航点生成左右两条虚拟边界线（半宽 2m），
    叠加层按安全等级着色，提示车辆应保持在走廊中间。
  - 碰撞风险色：由安全管道干预等级映射 绿/黄/橙/红。

注意：真正的"检测到前方车辆→红色蒙版"需要目标检测模型（如 YOLO），
本模块不做车辆检测；风险色来自安全管道（滑移/超速/曲率/低置信度等）。
"""

import numpy as np
import cv2
import torch

# 安全等级 -> RGB 风险色（绿 -> 黄 -> 橙 -> 红）
RISK_COLORS = {
    0: (0, 255, 0),      # NONE       绿
    1: (255, 255, 0),    # CORRECT    黄
    2: (255, 140, 0),    # SLOW_DOWN  橙
    3: (255, 0, 0),      # EMERGENCY  红
}


def risk_color(level) -> tuple:
    """干预等级 -> RGB 颜色。"""
    return RISK_COLORS.get(int(level), (0, 255, 0))


def colorize_heatmap(heat: np.ndarray) -> np.ndarray:
    """0~1 热度图 -> BGR 绿黄红渐变图（RGB 顺序返回）。"""
    h, w = heat.shape
    # OpenCV HSV 色相范围 0~179: 60=绿, 30=黄, 0=红
    hue = np.clip((1.0 - heat) * 60.0, 0, 60).astype(np.uint8)
    hsv = np.zeros((h, w, 3), dtype=np.uint8)
    hsv[..., 0] = hue
    hsv[..., 1] = 255
    hsv[..., 2] = 255
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return bgr[..., ::-1]  # BGR -> RGB


class GradCAM:
    """对模型指定卷积层做 Grad-CAM 热度图。"""

    def __init__(self, model, layer, head="line"):
        self.model = model
        self.head = head
        self.activation = None
        self.gradient = None
        self._fwd_hook = layer.register_forward_hook(self._capture_fwd)
        self._bwd_hook = layer.register_full_backward_hook(self._capture_bwd)

    def _capture_fwd(self, _m, _i, out):
        self.activation = out.detach()

    def _capture_bwd(self, _m, _gi, gout):
        self.gradient = gout[0].detach()

    @torch.enable_grad()
    def heatmap(self, image: torch.Tensor, state: torch.Tensor,
                lang_emb=None, img_size=(320, 180)) -> np.ndarray:
        """返回 0~1 热度图 (H, W)。"""
        self.activation = self.gradient = None
        self.model.eval()
        # 共享的 lang_emb 首次 backward 后其计算图会被释放，后续调用会报
        # "backward through the graph a second time"；可视化不需要语言分支的
        # 梯度，detach 后每次调用都是独立图。
        if lang_emb is not None:
            lang_emb = lang_emb.detach()
        pred = self.model(image, state, lang_emb=lang_emb)
        n_line = self.model.n_line_outputs
        if self.head == "line":
            score = pred[:, 2:2 + n_line].abs().sum()
        elif self.head == "wpspeed":
            base = 2 + n_line + 2 * self.model.n_waypoints
            score = pred[:, base:base + self.model.n_waypoints].abs().sum()
        else:  # steer BC 头（也依赖 fc1 视觉特征）
            score = pred[:, 0].abs().sum()
        self.model.zero_grad(set_to_none=True)
        score.backward()
        if self.activation is None or self.gradient is None:
            return np.zeros(img_size, dtype=np.float32)
        weights = self.gradient.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * self.activation).sum(dim=1, keepdim=True))
        cam = cam[0, 0].detach().cpu().numpy()
        lo, hi = float(cam.min()), float(cam.max())
        if hi - lo < 1e-8:
            return np.zeros(img_size, dtype=np.float32)
        cam = (cam - lo) / (hi - lo)
        return cv2.resize(cam, img_size, interpolation=cv2.INTER_LINEAR)


def detect_blue_line(bgr: np.ndarray,
                     band=8, min_pixels=3, min_total=30) -> np.ndarray | None:
    """在 BGR 帧中检测游戏蓝色引导线，返回屏幕坐标折线 [(x, y), ...]。

    思路：HSV 蓝色阈值 → 形态学去噪 → 按行带取质心列。
    找不到线时返回 None。
    """
    if bgr is None or bgr.size == 0:
        return None
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (95, 120, 120), (135, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    ys, xs = np.nonzero(mask)
    if len(xs) < min_total:
        return None
    h = bgr.shape[0]
    pts = []
    for y0 in range(0, h, band):
        sel = (ys >= y0) & (ys < y0 + band)
        n = int(sel.sum())
        if n >= min_pixels:
            pts.append((int(round(float(xs[sel].mean()))),
                        int(min(y0 + band // 2, h - 1))))
    return np.asarray(pts, dtype=np.float64) if len(pts) >= 3 else None


def lane_corridor(wps, half_width=2.0):
    """围绕预测航点生成左右车道边界（地面系 lat/fwd）。

    wps: [(lat, fwd), ...]；返回 (left, right)，各为 [(lat, fwd), ...]。
    """
    left = [(lat - half_width, fwd) for lat, fwd in wps]
    right = [(lat + half_width, fwd) for lat, fwd in wps]
    return left, right
