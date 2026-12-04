# -*- coding: utf-8 -*-
"""纯软件 3D 渲染器：不用 OpenGL，靠透视投影 + 深度排序画出车辆周围环境。

为什么不用 PyOpenGL/ModernGL：
  这个工具要能拷到任何 Windows 电脑并打包成 exe，多一个约 100MB 的图形依赖
  就多一个装不上的理由；而本场景的元素数量很少（几十条线段 + 十几个多边形），
  用 Tkinter 画布按画家算法排序完全够跑 30Hz。

坐标系（与 drive_v4 的 overlay 投影一致，右手系）：
    +x = 车辆右侧（米）
    +y = 车辆前方（米）
    +z = 向上（米）
    原点 = 车辆后轴中心的地面投影

—— 关于"画什么"的诚实约定（重要）——
系统当前是端到端 RGB → 控制量，除了遥测/模型输出/2D 检测计数，
没有空间感知。所以渲染层分三种线型，一眼能看出数据可信度：
    solid  实测/模型输出     （遥测、模型航点）—— 实线
    dashed 由已知量外推      （引导线换算、预测走廊）—— 虚线
    ghost  示意，非本次数据  （自车网格、地面刻度）—— 暗色细线
凡是没有数据的（他车位置、候选轨迹），只在图例里说明缺什么，
绝不画成看起来确定的东西。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

# ---------------------------------------------------------------- 配色

BG = "#0b0e14"
GROUND = "#141a22"
GRID = "#1d2530"
GRID_MAJOR = "#2a3442"
TEXT = "#d2dae4"
TEXT_DIM = "#7b8695"
EGO = "#eef3f9"
EGO_ACCENT = "#ffa62b"
PATH_MAIN = "#4ec97a"
PATH_CAND = "#5b8dd6"
CORRIDOR = "#3d5a44"
LANE_LINE = "#4fc3f7"
DANGER = "#ef5350"
WARN = "#ffa62b"
GHOST = "#39414c"
CAR_EST = "#63b8c9"      # 周围车辆（估算）

#: HUD 用色
HUD_PANEL = "#0f141b"
HUD_LINE = "#2b3542"
HUD_DIM = "#8b96a5"

#: 画布字体：中文必须走雅黑，等宽字体（Consolas）没有 CJK 字形，
#: 交给 Tk 回退会得到忽大忽小、基线不齐的难看结果。
FONT_MONO = "Consolas"
FONT_CJK = "Microsoft YaHei UI"


def font_for(text: str, size: int, bold: bool = False):
    """按内容挑字体：含中文用雅黑，纯数字/英文用等宽（对齐好看）。"""
    if any(ord(ch) > 0x2E80 for ch in text):
        return (FONT_CJK, size, "bold") if bold else (FONT_CJK, size)
    return (FONT_MONO, size, "bold") if bold else (FONT_MONO, size)


def _blend_hex(base: str, other: str, t: float) -> str:
    """在两个 #rrggbb 之间线性插值（t=0 取 base）。"""
    t = 0.0 if t < 0 else (1.0 if t > 1 else t)
    try:
        b = tuple(int(base[i:i + 2], 16) for i in (1, 3, 5))
        o = tuple(int(other[i:i + 2], 16) for i in (1, 3, 5))
        mix = tuple(int(round(b[i] + (o[i] - b[i]) * t)) for i in range(3))
        return "#%02x%02x%02x" % mix
    except Exception:
        return base

#: 线型语义
STYLE_MEASURED = "solid"
STYLE_INFERRED = "dashed"
STYLE_HINT = "ghost"

DASH_PATTERN = (6, 4)


# ---------------------------------------------------------------- 数学

def normalize2(dx: float, dy: float) -> tuple[float, float]:
    """二维单位化。"""
    length = math.hypot(dx, dy)
    if length < 1e-9:
        return 0.0, 0.0
    return dx / length, dy / length


def normalize(dx: float, dy: float, dz: float = 0.0):
    length = math.sqrt(dx * dx + dy * dy + dz * dz)
    if length < 1e-9:
        return 0.0, 0.0, 0.0
    return dx / length, dy / length, dz / length


def cross(ax, ay, az, bx, by, bz):
    return (ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx)


def dot(ax, ay, az, bx, by, bz):
    return ax * bx + ay * by + az * bz


@dataclass
class Camera:
    """围绕自车的第三人称跟随相机（偏航/俯仰/距离可调）。

    默认参数是**数值解出来的**，不是拍的：在 1360x840 下穷举候选，
    要求自车 8 个角点全部在画面内、纵向落在画面 54%~74% 高度（下三分之一）、
    横向居中（偏差 <6%），并且 60m 处的地面点仍可见。
    """

    yaw_deg: float = 22.0        # 水平环绕角（带一点角度更有立体感）
    pitch_deg: float = 26.0      # 俯视角（向下看为正）
    distance: float = 17.0       # 相机到自车的距离（米）
    height: float = 4.2          # 相机高度（米）
    fov_deg: float = 55.0        # 垂直视场角
    target_forward: float = 5.0  # 注视点前移量（米）

    def eye(self) -> tuple[float, float, float]:
        yaw = math.radians(self.yaw_deg)
        pitch = math.radians(self.pitch_deg)
        horiz = self.distance * math.cos(pitch)
        return (horiz * math.sin(yaw),
                -horiz * math.cos(yaw),
                self.height + self.distance * math.sin(pitch))

    def target(self) -> tuple[float, float, float]:
        return (0.0, self.target_forward, 0.9)


class Projector:
    """世界坐标 -> 屏幕像素 的透视投影，带近平面裁剪。"""

    NEAR = 0.6

    def __init__(self, camera: Camera, width: int, height: int, margin: float = 8.0):
        self.camera = camera
        self.width = max(32, int(width))
        self.height = max(32, int(height))
        self.margin = margin

        ex, ey, ez = camera.eye()
        tx, ty, tz = camera.target()
        fx, fy, fz = normalize(tx - ex, ty - ey, tz - ez)
        # 右向量 = forward × up(0,0,1)
        rx, ry, rz = normalize(*cross(fx, fy, fz, 0.0, 0.0, 1.0))
        # 上向量 = right × forward
        ux, uy, uz = cross(rx, ry, rz, fx, fy, fz)

        self.eye = (ex, ey, ez)
        self.fwd = (fx, fy, fz)
        self.right = (rx, ry, rz)
        self.up = (ux, uy, uz)

        self.focal = (self.height / 2.0) / math.tan(
            math.radians(max(5.0, min(120.0, camera.fov_deg))) / 2.0)
        self.cx = self.width / 2.0
        self.cy = self.height / 2.0

    def to_camera(self, x: float, y: float, z: float):
        """世界坐标 -> 相机坐标 (xc 右, yc 上, zc 前)。"""
        dx = x - self.eye[0]
        dy = y - self.eye[1]
        dz = z - self.eye[2]
        xc = dot(dx, dy, dz, *self.right)
        yc = dot(dx, dy, dz, *self.up)
        zc = dot(dx, dy, dz, *self.fwd)
        return xc, yc, zc

    def project(self, x: float, y: float, z: float):
        """投影到屏幕像素；在近平面之后就返回 None。"""
        xc, yc, zc = self.to_camera(x, y, z)
        if zc <= self.NEAR:
            return None
        scale = self.focal / zc
        return (self.cx + xc * scale, self.cy - yc * scale, zc)

    def clip_segment(self, p0, p1):
        """把线段裁到近平面之前，返回两个世界点或 None。"""
        x0, y0, z0 = p0
        x1, y1, z1 = p1
        c0 = self.to_camera(x0, y0, z0)[2]
        c1 = self.to_camera(x1, y1, z1)[2]
        near = self.NEAR
        if c0 <= near and c1 <= near:
            return None
        if c0 > near and c1 > near:
            return p0, p1
        t = (near - c0) / (c1 - c0)
        ix = x0 + (x1 - x0) * t
        iy = y0 + (y1 - y0) * t
        iz = z0 + (z1 - z0) * t
        return (p0, (ix, iy, iz)) if c0 > near else ((ix, iy, iz), p1)


# ---------------------------------------------------------------- 图元

class Canvas3D:
    """收集 3D 图元、按深度排序后提交给 Tkinter 画布。

    画家算法：远的先画。对这套"地面网格 + 线条 + 少量多边形"的场景足够；
    不追求处理互相穿插的实体，因为我们本来也不渲染实体网格。
    """

    def __init__(self, canvas, projector: Projector):
        self.canvas = canvas
        self.proj = projector
        self._items: list[tuple[float, callable]] = []
        self._tags: set[str] = set()

    # ---- 提交图元（z 为深度，越小越先画）----

    def _add(self, depth: float, draw):
        self._items.append((depth, draw))

    def line(self, p0, p1, color, width=2.0, style=STYLE_MEASURED,
             tags=("scene",), glow: float = 0.0):
        """画一条 3D 线段。

        glow>0 时在主线下方叠两层"越来越宽、越来越暗"的同色描边，
        模拟泛光。Tkinter 没有 alpha，只能用混合到背景色的近似，
        但对线条类元素效果足够，且比位图模糊便宜得多。
        """
        clipped = self.proj.clip_segment(p0, p1)
        if clipped is None:
            return
        a = self.proj.project(*clipped[0])
        b = self.proj.project(*clipped[1])
        if a is None or b is None:
            return
        depth = max(a[2], b[2])

        def draw(a=a, b=b):
            if style == STYLE_HINT:
                width_use, dash = max(1.0, width * 0.7), ()
            elif style == STYLE_INFERRED:
                width_use, dash = width, DASH_PATTERN
            else:
                width_use, dash = width, ()
            if glow > 0:
                for extra, mix in ((3.2 * glow, 0.82), (1.7 * glow, 0.58)):
                    self.canvas.create_line(
                        a[0], a[1], b[0], b[1],
                        fill=_blend_hex(color, BG, mix),
                        width=width_use + extra, dash=dash,
                        capstyle="round", tags=tags)
            self.canvas.create_line(a[0], a[1], b[0], b[1], fill=color,
                                    width=width_use, dash=dash,
                                    capstyle="round", tags=tags)

        self._add(depth, draw)

    def polyline(self, points, color, width=2.5, style=STYLE_MEASURED,
                 tags=("scene",), glow: float = 0.0):
        for i in range(1, len(points)):
            self.line(points[i - 1], points[i], color, width, style, tags,
                      glow=glow)

    def polygon(self, points, fill, outline="", stipple="gray50",
                tags=("scene",)):
        """半透明感的多边形：Tkinter 没有 alpha，用网纹近似。"""
        projected = []
        depths = []
        for p in points:
            got = self.proj.project(*p)
            if got is None:
                return          # 有任何顶点在相机后面就整块跳过，避免畸形填充
            projected.append(got)
            depths.append(got[2])
        if len(projected) < 3:
            return
        flat = [c for pt in projected for c in (pt[0], pt[1])]
        depth = sum(depths) / len(depths)

        def draw(flat=flat, fill=fill, outline=outline):
            self.canvas.create_polygon(flat, fill=fill, outline=outline or fill,
                                       width=1, stipple=stipple, tags=tags)

        self._add(depth, draw)

    def dot(self, p, color, radius=3.0, tags=("scene",)):
        got = self.proj.project(*p)
        if got is None:
            return
        x, y, depth = got

        def draw():
            self.canvas.create_oval(x - radius, y - radius, x + radius,
                                    y + radius, fill=color, outline="",
                                    tags=tags)

        self._add(depth, draw)

    def label(self, p, text, color=TEXT, size=9, tags=("scene",),
              bold: bool = False):
        got = self.proj.project(*p)
        if got is None:
            return
        x, y, depth = got
        chosen = font_for(str(text), size, bold)

        def draw():
            self.canvas.create_text(x, y, text=text, fill=color,
                                    font=chosen, tags=tags)

        self._add(depth + 0.5, draw)   # 标签永远画在同位置几何体之上

    # ---- 提交 ----

    def flush(self) -> None:
        self._items.sort(key=lambda item: -item[0])   # 远 -> 近
        for _depth, draw in self._items:
            try:
                draw()
            except Exception:
                pass
        self._items.clear()


# ---------------------------------------------------------------- 场景绘制

def project_candidates(c3d: Canvas3D, candidates, chosen_idx=-1,
                       color=PATH_CAND, chosen_color=PATH_MAIN):
    """K 条候选轨迹。

    线宽与亮度按置信度（softmax 概率）区分；被安全场选中的那条高亮。
    注意：候选轨迹来自模型输出，属**实测**层，所以用实线。
    """
    for idx, item in enumerate(candidates):
        if isinstance(item, dict):
            pts = item.get("points") or []
            conf = float(item.get("conf", 0.0))
            risk = float(item.get("risk", -1.0))
        else:
            pts, conf, risk = item, 0.0, -1.0
        if not pts or len(pts) < 2:
            continue

        active = idx == chosen_idx
        if active:
            col, width = chosen_color, 3.2
        else:
            # 置信度低 -> 更细更暗
            col = _blend_hex(color, "#3b4a5c", 1.0 - min(max(conf, 0.0), 1.0))
            width = max(1.0, 1.0 + min(max(conf, 0.0), 1.0) * 1.6)
        c3d.polyline([(float(a), float(b), 0.30) for a, b in pts], col, width,
                     STYLE_MEASURED, glow=1.2 if active else 0.0)

        # 终点标置信度百分比，便于判读"模型更倾向哪条"
        if len(pts) >= 2:
            end = pts[len(pts) // 2]
            tag = f"{conf * 100:.0f}%"
            if risk >= 0:
                tag += f" r{risk:.2f}"
            c3d.label((float(end[0]), float(end[1]), 0.9), tag,
                      chosen_color if active else TEXT_DIM, 7)


def project_estimated_vehicles(c3d: Canvas3D, vehicles,
                               color=CAR_EST, max_show: int = 12):
    """周围车辆：由 2D 框单目测距估算出的位置。

    **一律用虚线 + 空心框**，与实测/模型输出区分开——这些坐标是推出来的。
    车辆朝向未知（单目无法判断），因此统一画成轴对齐的方块。
    """
    for index, item in enumerate(vehicles[:max_show]):
        lat = float(item.get("lat", 0.0))
        fwd = float(item.get("fwd", 0.0))
        conf = float(item.get("conf", 0.0))
        dist = float(item.get("distance") or math.hypot(lat, fwd))
        width = float(item.get("width_m") or 1.85)
        length = max(2.0, width * 2.4)
        closeness = float(item.get("closeness") or 0.0)

        # 越近越偏红，越远越偏青
        col = _blend_hex(color, DANGER, min(1.0, max(closeness, dist < 12) * 1.0))
        half_w, half_l = width / 2.0, length / 2.0
        low = [(lat - half_w, fwd - half_l, 0.0), (lat + half_w, fwd - half_l, 0.0),
               (lat + half_w, fwd + half_l, 0.0), (lat - half_w, fwd + half_l, 0.0)]
        high = [(x, y, 1.35) for x, y, _z in low]

        for i in range(4):
            c3d.line(low[i], low[(i + 1) % 4], col, 1.7, STYLE_INFERRED,
                     glow=0.7)
            c3d.line(high[i], high[(i + 1) % 4], col, 1.7, STYLE_INFERRED,
                     glow=0.5)
            c3d.line(low[i], high[i], col, 1.2, STYLE_INFERRED)

        c3d.label((lat, fwd, 1.9), f"{dist:.0f}m {conf * 100:.0f}%", col, 7)


def project_ground_grid(c3d: Canvas3D, extent_m: float = 60.0,
                        step: float = 5.0, lateral: float = 20.0):
    """地面刻度网格（示意用，属于 ghost 层）。"""
    y = 0.0
    while y <= extent_m + 1e-6:
        major = abs(y % 10.0) < 1e-6 or abs(y % 10.0 - 10.0) < 1e-6
        color = GRID_MAJOR if major else GRID
        c3d.line((-lateral, y, 0.0), (lateral, y, 0.0), color,
                 1.4 if major else 1.0, STYLE_HINT)
        if major and y > 0:
            c3d.label((-lateral - 1.2, y, 0.0), f"{int(y)}m", TEXT_DIM, 7)
        y += step

    x = -lateral
    while x <= lateral + 1e-6:
        major = abs(x % 10.0) < 1e-6
        c3d.line((x, 0.0, 0.0), (x, extent_m, 0.0),
                 GRID_MAJOR if major else GRID, 1.4 if major else 1.0,
                 STYLE_HINT)
        x += step


def project_corridor(c3d: Canvas3D, points, half_width: float,
                     color=CORRIDOR):
    """沿轨迹生成左右边线并填充（由模型轨迹外推 -> dashed）。"""
    if len(points) < 2:
        return
    left, right = [], []
    for i, (lat, fwd) in enumerate(points):
        # 用相邻点估计切向，再取法向
        if i == 0:
            tx, ty = points[1][0] - lat, points[1][1] - fwd
        elif i == len(points) - 1:
            tx, ty = lat - points[i - 1][0], fwd - points[i - 1][1]
        else:
            tx = points[i + 1][0] - points[i - 1][0]
            ty = points[i + 1][1] - points[i - 1][1]
        nx, ny = normalize2(-ty, tx)
        left.append((lat + nx * half_width, fwd + ny * half_width, 0.02))
        right.append((lat - nx * half_width, fwd - ny * half_width, 0.02))

    for i in range(1, len(left)):
        c3d.polygon([left[i - 1], left[i], right[i], right[i - 1]],
                    fill=color, outline="", stipple="gray25")
    c3d.polyline(left, color, 1.6, STYLE_INFERRED)
    c3d.polyline(right, color, 1.6, STYLE_INFERRED)


def project_vehicle(c3d: Canvas3D, x: float = 0.0, y: float = 0.0,
                    heading_deg: float = 0.0, length: float = 4.4,
                    width: float = 1.9, height: float = 1.3,
                    color=EGO, filled=True):
    """自车：画出真实尺寸的 3D 长方体线框 + 车顶填充。

    位置/尺寸是车辆固有属性（真实），姿态来自遥测转向（真实），
    所以属于 measured 层。
    """
    half_l, half_w = length / 2.0, width / 2.0
    # 车体局部坐标（y 向前为正）-> 世界
    h = math.radians(heading_deg)
    cos_h, sin_h = math.cos(h), math.sin(h)

    def local(lx, ly, lz):
        wx = x + lx * cos_h + ly * sin_h
        wy = y - lx * sin_h + ly * cos_h
        return (wx, wy, lz)

    corners_low = [local(-half_w, -half_l, 0.0), local(half_w, -half_l, 0.0),
                   local(half_w, half_l, 0.0), local(-half_w, half_l, 0.0)]
    corners_high = [(cx, cy, height) for cx, cy, _cz in corners_low]

    if filled:
        c3d.polygon(corners_high, fill=color, outline="", stipple="gray75")
    # 底部轮廓
    for i in range(4):
        c3d.line(corners_low[i], corners_low[(i + 1) % 4], color, 2.2,
                 glow=1.0)
    # 顶部轮廓
    for i in range(4):
        c3d.line(corners_high[i], corners_high[(i + 1) % 4], color, 2.2,
                 glow=0.8)
    # 立柱
    for i in range(4):
        c3d.line(corners_low[i], corners_high[i], color, 1.4)
    # 车头方向标记
    nose = local(0.0, half_l + 1.1, 0.35)
    c3d.line(local(0.0, half_l, 0.35), nose, EGO_ACCENT, 3.0, glow=1.0)


def project_waypoints(c3d: Canvas3D, points, speeds, color=PATH_MAIN,
                      show_speed=False):
    """模型预测轨迹：实线 + 航点圆点 + 可选速度标注。"""
    if not points:
        return
    pts3 = [(lat, fwd, 0.35) for lat, fwd in points]
    c3d.polyline(pts3, color, 3.0, STYLE_MEASURED, glow=1.0)
    for i, p in enumerate(pts3):
        c3d.dot(p, color, 3.2 if i else 4.6)
        if show_speed and i < len(speeds):
            c3d.label((p[0], p[1], 1.7), f"{speeds[i]:.0f}", TEXT_DIM, 7)


def project_lane_line(c3d: Canvas3D, points, color=LANE_LINE):
    """游戏引导线：横向是估计换算出来的，所以用虚线。"""
    if len(points) < 2:
        return
    c3d.polyline([(lat, fwd, 0.25) for lat, fwd in points], color, 2.2,
                 STYLE_INFERRED)


def project_candidates(c3d: Canvas3D, candidates, chosen_idx=-1,
                       color=PATH_CAND, chosen_color=PATH_MAIN):
    """K 条候选轨迹（payload 提供时才画）。"""
    for idx, item in enumerate(candidates):
        pts = item.get("points") if isinstance(item, dict) else item
        if not pts or len(pts) < 2:
            continue
        conf = float(item.get("conf", 0.0)) if isinstance(item, dict) else 0.0
        active = idx == chosen_idx
        col = chosen_color if active else color
        width = 3.0 if active else max(1.2, 1.2 + conf * 1.8)
        c3d.polyline([(float(a), float(b), 0.3) for a, b in pts], col, width,
                     STYLE_MEASURED)
