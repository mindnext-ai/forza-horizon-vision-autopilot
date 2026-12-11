# -*- coding: utf-8 -*-
"""运行时多画面面板布局（P2/P1a 可视化落地 + SR 环视）。

布局规则
--------
合成面为游戏窗口分辨率（在 320×180 透明层放大后叠加）：
  - **中央固定空位**（x∈[34%,66%], y∈[26%,74%]）保留给游戏画面，
    面板几何保证永不与其相交；
  - 每个启用的功能模块占用一个卡片式面板，未启用不显示；
  - 槽位按启用数量动态分配（顺序：左下 → 右下 → 左上 → 右上 → 顶中 → 底中），
    当前模块集最多 4 个，四角足够。

模块 → 画面映射（动态启用判定）
------------------------------
  sr        SR 环视俯视图（自车/航点/候选轨迹/他车测距点）  --no-sr 关闭
  attention 注意力热力图（V4 空间注意力）                    --no-heatmap 联动
  depth     深度信息（run_depth/depth_head.pt 存在即自动启用）
  drivable  可行驶区域（run_drivable/drivable_head.pt 存在即自动启用）
  --panels sr,depth,drivable 可显式指定子集；--no-panels 全关。

数据缺失（尚未推理/无他车）时面板渲染占位画面，布局保持稳定。
"""

import os

import cv2
import numpy as np

PANEL_KEYS = ["sr", "attention", "depth", "drivable"]
SLOT_ORDER = ["BL", "BR", "TL", "TR", "TC", "BC"]
TITLES = {
    "sr": "SR SURROUND",
    "attention": "ATTENTION",
    "depth": "DEPTH",
    "drivable": "DRIVABLE",
}
ACCENTS = {
    "sr": (85, 255, 0),          # BGR 绿
    "attention": (255, 196, 0),  # 青
    "depth": (255, 160, 20),     # 橙
    "drivable": (180, 105, 255), # 粉紫
}

# 中央空位（比例）
HOLE_X0, HOLE_X1 = 0.34, 0.66
HOLE_Y0, HOLE_Y1 = 0.26, 0.74
CARD_W, CARD_H = 0.235, 0.315
MARGIN = 0.012

# 预计算深度面板静态 JET 色标（避免每帧在渲染中调用 60 次 applyColorMap）
_DEPTH_COLORBAR = np.broadcast_to(
    cv2.applyColorMap(
        np.linspace(0, 255, 60, dtype=np.uint8).reshape(1, 60),
        cv2.COLORMAP_JET,
    ),
    (10, 60, 3),
).copy()


def slot_rect(key, W, H):
    """槽位 → (x, y, w, h) 像素矩形，保证与中央空位不相交。"""
    cw, ch = int(W * CARD_W), int(H * CARD_H)
    m = int(W * MARGIN)
    if key == "BL":
        return (m, H - ch - m, cw, ch)
    if key == "BR":
        return (W - cw - m, H - ch - m, cw, ch)
    if key == "TL":
        return (m, m, cw, ch)
    if key == "TR":
        return (W - cw - m, m, cw, ch)
    if key == "TC":
        return ((W - cw) // 2, m, cw, min(ch, int(H * HOLE_Y0) - m - 4))
    if key == "BC":
        return ((W - cw) // 2, H - m - min(ch, int(H * (1 - HOLE_Y1)) - m - 4),
                cw, min(ch, int(H * (1 - HOLE_Y1)) - m - 4))
    raise KeyError(key)


def resolve_enabled(cfg, depth_ready, drivable_ready):
    """动态启用判定 → 有序 key 列表（顺序即槽位分配顺序）。"""
    if cfg.get("no_panels"):
        return []
    if cfg.get("panels"):
        want = [k.strip() for k in cfg["panels"].split(",") if k.strip()]
    else:
        want = list(PANEL_KEYS)
        if cfg.get("no_sr") and "sr" in want:
            want.remove("sr")
        if cfg.get("no_heatmap") and "attention" in want:
            want.remove("attention")
    out = []
    for k in PANEL_KEYS:
        if k not in want:
            continue
        if k == "depth" and not depth_ready:
            continue
        if k == "drivable" and not drivable_ready:
            continue
        out.append(k)
    return out


# ---------------- 渲染器（返回 BGR 内容图）----------------

def _placeholder(W, H, text):
    img = np.full((H, W, 3), (28, 24, 18), np.uint8)
    cv2.putText(img, text, (W // 2 - len(text) * 5, H // 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 160, 160), 1, cv2.LINE_AA)
    return img


def render_sr(snapshot, W=292, H=158):
    """SR 环视俯视图：自车 + 航点路径 + 候选轨迹 + 他车测距点。"""
    img = np.full((H, W, 3), (24, 20, 16), np.uint8)
    cx, ground = W // 2, H - 16
    fwd_max = 90.0
    sy = (H - 30) / fwd_max
    sx = (W / 2 - 8) / 32.0

    def P(lat, fwd):
        return (int(cx + lat * sx), int(ground - fwd * sy))

    # 距离环
    for r in (10, 20, 30, 50, 70):
        y = ground - int(r * sy)
        if y < 8:
            break
        half = int(min(r * sx, W / 2 - 6))
        cv2.ellipse(img, (cx, ground), (half, int(r * sy)), 0, 180, 360,
                    (60, 52, 42), 1, cv2.LINE_AA)
        cv2.putText(img, f"{r}m", (cx + half + 2, ground - int(r * sy) + 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.3, (110, 100, 88), 1, cv2.LINE_AA)
    cv2.line(img, (cx, 8), (cx, ground), (60, 52, 42), 1)

    # 候选轨迹（灰）+ 选中（绿）
    cands = snapshot.get("overlay_trajs")
    idx = snapshot.get("overlay_traj_idx", -1)
    has_cands = cands is not None and len(cands) > 0
    if has_cands:
        for ci, traj in enumerate(cands):
            pts = [P(float(t[0]), float(t[1])) for t in traj]
            col = (0, 255, 120) if ci == int(idx) else (120, 120, 120)
            if len(pts) >= 2:
                cv2.polylines(img, [np.array(pts)], False, col,
                              2 if ci == int(idx) else 1, cv2.LINE_AA)
    # 预测航点路径（亮绿）
    wps = snapshot.get("overlay_wps")
    has_wps = wps is not None and len(wps) > 0
    if has_wps:
        pts = [P(float(t[0]), float(t[1])) for t in wps]
        if len(pts) >= 2:
            cv2.polylines(img, [np.array(pts)], False, (85, 255, 0), 2, cv2.LINE_AA)
    # 他车测距点（单目反投影）
    cars = snapshot.get("cars_est")
    for v in (cars if cars is not None else ()):
        lat, fwd = float(v.get("lat", 0)), float(v.get("fwd", 0))
        if fwd <= 0:
            continue
        px, py = P(lat, fwd)
        d = float(v.get("closeness", 0))
        col = (0, 0, 255) if d > 0.7 else (0, 160, 255) if d > 0.4 else (0, 200, 0)
        cv2.circle(img, (px, py), 4, col, -1, cv2.LINE_AA)
        cv2.putText(img, f"{fwd:.0f}m", (px + 5, py + 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.3, col, 1, cv2.LINE_AA)
    # 自车
    tri = np.array([[cx - 7, ground + 10], [cx + 7, ground + 10], [cx, ground - 4]])
    cv2.fillPoly(img, [tri], (85, 255, 0))
    if not has_wps and not has_cands:
        cv2.putText(img, "waiting for drive data", (34, H // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1, cv2.LINE_AA)
    return img


def render_attention(attn, W=292, H=158):
    if attn is None:
        return _placeholder(W, H, "waiting for inference")
    up = cv2.resize(np.asarray(attn, dtype=np.float32), (W, H),
                    interpolation=cv2.INTER_LINEAR)
    up = (up - up.min()) / max(up.max() - up.min(), 1e-6)
    heat = cv2.applyColorMap((up * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    # 4x4 网格线（注意力气胞）
    for i in range(1, 4):
        cv2.line(heat, (i * W // 4, 0), (i * W // 4, H), (30, 30, 30), 1)
        cv2.line(heat, (0, i * H // 4), (W, i * H // 4), (30, 30, 30), 1)
    return heat


def render_depth(invdepth, W=292, H=158):
    if invdepth is None:
        return _placeholder(W, H, "waiting for inference")
    a = np.asarray(invdepth, dtype=np.float32)
    lo, hi = np.percentile(a, 2), np.percentile(a, 98)
    a8 = (np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)
    img = cv2.applyColorMap(cv2.resize(a8, (W, H),
                                       interpolation=cv2.INTER_LINEAR),
                            cv2.COLORMAP_JET)
    # 近→远色标（使用预计算静态常量）
    img[H - 16: H - 6, W - 70: W - 10] = _DEPTH_COLORBAR
    cv2.putText(img, "near", (W - 70, H - 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(img, "far", (W - 26, H - 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def render_drivable(frame_bgr, prob, W=292, H=158):
    if prob is None:
        return _placeholder(W, H, "waiting for inference")
    base = cv2.resize(frame_bgr, (W, H)) if frame_bgr is not None \
        else np.full((H, W, 3), (40, 38, 34), np.uint8)
    mask = cv2.resize((prob * 255).astype(np.uint8), (W, H))
    m = mask > 128
    base[m] = (0.45 * base[m] + np.array([0, 180, 0]) * 0.55).astype(np.uint8)
    edge = cv2.Canny(mask, 80, 160)
    base[edge > 0] = (0, 255, 255)
    return base


# ---------------- 卡片合成 ----------------


def draw_panels(bgra, panels):
    """把 [(key,title,content)] 画到放大后的 BGRA 合成面（原位修改）。"""
    H, W = bgra.shape[:2]
    n = len(panels)
    if n == 0:
        return []
    slots = [slot_rect(k, W, H) for k in SLOT_ORDER[:n]]
    drawn = []
    for (key, title, content), (x, y, w, h) in zip(panels, slots):
        title_h = max(16, int(h * 0.11))
        # 卡片底（近不透明深色）
        bgra[y:y + h, x:x + w, :3] = (
            bgra[y:y + h, x:x + w, :3].astype(np.float32) * 0.10
            + np.array([16, 22, 17], np.float32) * 0.90).astype(np.uint8)
        bgra[y:y + h, x:x + w, 3] = 235
        # 边框（模块强调色）
        acc = ACCENTS[key]
        border = np.zeros((h, w), np.uint8)
        cv2.rectangle(border, (0, 0), (w - 1, h - 1), 255, 2)
        bgra[y:y + h, x:x + w, :3] = np.where(
            border[..., None] > 0, np.array(acc, np.uint8),
            bgra[y:y + h, x:x + w, :3])
        bgra[y:y + h, x:x + w, 3] = np.maximum(
            bgra[y:y + h, x:x + w, 3], border)
        # 标题条
        bgra[y:y + title_h, x:x + w, :3] = (14, 12, 10)
        bgra[y:y + title_h, x:x + w, 3] = 245
        cv2.putText(bgra, title, (x + 6, y + title_h - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, acc, 1, cv2.LINE_AA)
        # 内容区
        cy0, cy1 = y + title_h, y + h - 2
        cx0, cx1 = x + 2, x + w - 2
        ch, cw = cy1 - cy0, cx1 - cx0
        if ch <= 4 or cw <= 4:
            continue
        content_rs = cv2.resize(content, (cw, ch),
                                interpolation=cv2.INTER_LINEAR)
        bgra[cy0:cy1, cx0:cx1, :3] = content_rs
        bgra[cy0:cy1, cx0:cx1, 3] = 255
        drawn.append(key)
    return drawn


def build_snap_panels(cfg, aux_vis, snap):
    """按启用判定组装 [(key, title, content_bgr)]（数据缺失渲染占位画面）。"""
    depth_ready = bool(aux_vis and aux_vis.depth_ready)
    drivable_ready = bool(aux_vis and aux_vis.drivable_ready)
    out = []
    for k in resolve_enabled(cfg, depth_ready, drivable_ready):
        if k == "sr":
            content = render_sr(snap)
        elif k == "attention":
            content = render_attention(snap.get("v4_attn_heat"))
        elif k == "depth":
            content = render_depth(snap.get("depth_rgb"))
        elif k == "drivable":
            content = render_drivable(snap.get("last_frame_bgr"),
                                      snap.get("drivable_prob"))
        else:
            continue
        out.append((k, TITLES[k], content))
    return out


# ---------------- 辅助头运行时挂载 ----------------


class AuxVis:
    """深度/可行驶辅助头运行时计算（复用主模型 conv[7] 特征，约 +1~2ms）。"""

    def __init__(self, model, device, depth_w, drivable_w):
        import torch
        self.torch = torch
        self.device = device
        self.model = model
        self.depth_head = None
        self.drivable_head = None
        self.depth_bgr = None
        self.drivable_prob = None
        self._feat = None
        model.conv[7].register_forward_hook(self._grab)
        if depth_w and os.path.isfile(depth_w):
            try:
                from depth_v4 import DepthHead
                dh = DepthHead()
                dh.load_state_dict(
                    torch.load(depth_w, map_location=device, weights_only=True))
                dh.to(device).eval()
                self.depth_head = dh
                print("[面板] 深度头已挂载:", depth_w)
            except Exception as e:
                print(f"[面板] 深度头加载失败: {e}")
        if drivable_w and os.path.isfile(drivable_w):
            try:
                from drivable_v4 import DrivableHead
                dh2 = DrivableHead()
                dh2.load_state_dict(
                    torch.load(drivable_w, map_location=device, weights_only=True))
                dh2.to(device).eval()
                self.drivable_head = dh2
                print("[面板] 可行驶区域头已挂载:", drivable_w)
            except Exception as e:
                print(f"[面板] 可行驶区域头加载失败: {e}")

    def _grab(self, _m, _i, output):
        self._feat = output.detach()

    @property
    def depth_ready(self):
        return self.depth_head is not None

    @property
    def drivable_ready(self):
        return self.drivable_head is not None

    def compute(self):
        """主 forward 之后调用；产物为面板渲染器可直接使用的 numpy。"""
        if self._feat is None:
            return
        with self.torch.no_grad():
            if self.depth_head is not None:
                a = self.depth_head(self._feat)[0, 0].float().cpu().numpy()
                self.depth_bgr = a
            if self.drivable_head is not None:
                lg = self.drivable_head(self._feat)[0, 0].float().cpu().numpy()
                self.drivable_prob = 1.0 / (1.0 + np.exp(-lg))
