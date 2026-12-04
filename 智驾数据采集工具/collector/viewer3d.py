# -*- coding: utf-8 -*-
"""3D 实时环境可视化 —— 展示智驾车辆周围的环境与运行状态。

数据来自 drive_v4 的广播接口（`--broadcast`），本程序**不改动主项目代码**：

    终端 A:  python drive_v4.py --broadcast          # 打开广播
    终端 B:  python main.py --3d                     # 打开 3D 界面

界面设计：
  * 3D 视图占满窗口，**关键信息用 HUD 直接叠在画面上**（速度、安全等级、
    指令、踏板、延迟），不用侧头去看侧栏；
  * 右侧是可折叠的「数据来源」表 —— **明确标出每一项是真测量、外推，
    还是估算**。这是本程序存在的前提：端到端 RGB→控制量没有空间感知，
    界面必须让人一眼分清"看到的"和"推出来的"。

操作：
    左键拖动 = 环绕旋转；滚轮 = 缩放；右键拖动 = 调整俯仰
    R 复位视角   G 网格   W 速度标注   H HUD开关   Tab 侧栏开关   Esc 退出
"""

from __future__ import annotations

import math
import time
import tkinter as tk
from tkinter import ttk

from .datasource3d import BroadcastClient, SceneBuilder
from .render3d import (BG, CAR_EST, DANGER, EGO_ACCENT, GHOST, GRID,
                       GRID_MAJOR, GROUND, HUD_DIM, HUD_LINE, HUD_PANEL,
                       LANE_LINE, PATH_MAIN, TEXT, TEXT_DIM, WARN, Camera,
                       Canvas3D, Projector, font_for, project_candidates,
                       project_corridor, project_estimated_vehicles,
                       project_ground_grid, project_lane_line,
                       project_vehicle, project_waypoints)

REFRESH_MS = 33          # 约 30Hz

FONT_UI = ("Microsoft YaHei UI", 9)
FONT_LABEL = ("Microsoft YaHei UI", 9)
FONT_VALUE = ("Consolas", 10, "bold")
FONT_TITLE = ("Microsoft YaHei UI", 12, "bold")

PANEL = "#111721"
PANEL_HI = "#182231"
BORDER = "#243040"

#: HUD 参考分辨率：其他窗口尺寸按这个比例缩放，保证大屏/小屏观感一致
HUD_BASE_W, HUD_BASE_H = 1280.0, 720.0


def _enable_dpi_awareness() -> None:
    """让界面在高分屏上不糊、坐标不乱。

    不开的话：Windows 会把进程当成 DPI 不感知，系统对窗口做位图拉伸，
    结果是画面发虚；而且 Tk 报的坐标（逻辑像素）与实际屏幕像素不一致，
    任何"按窗口坐标截图/对齐"的操作都会整体偏移。
    """
    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


class Hud:
    """把关键信息直接画在 3D 画面上。

    全部用屏幕坐标绘制，**不参与深度排序**（在场景 flush 之后叠加），
    否则 HUD 会被当成 3D 元素参与画家算法，出现被前景图形遮住的怪现象。
    """

    def __init__(self, canvas: tk.Canvas):
        self.canvas = canvas
        self.scale = 1.0

    # ---- 基础图元 ----

    def _rect(self, x0, y0, x1, y1, fill=HUD_PANEL, outline=HUD_LINE):
        self.canvas.create_rectangle(x0, y0, x1, y1, fill=fill,
                                     outline=outline, width=1, tags=("hud",))

    def _text(self, x, y, text, color=TEXT, size=10, bold=False, anchor="nw"):
        self.canvas.create_text(x, y, text=text, fill=color,
                                font=font_for(str(text), size, bold),
                                anchor=anchor, tags=("hud",))

    def _bar(self, x, y, w, h, value, color, track="#1b2431"):
        value = 0.0 if value < 0 else (1.0 if value > 1 else value)
        self.canvas.create_rectangle(x, y, x + w, y + h, fill=track,
                                     outline="", tags=("hud",))
        if value > 0:
            self.canvas.create_rectangle(x, y, x + w * value, y + h,
                                         fill=color, outline="", tags=("hud",))

    def _steer(self, x, y, w, h, value):
        value = -1.0 if value < -1 else (1.0 if value > 1 else value)
        self.canvas.create_rectangle(x, y, x + w, y + h, fill="#1b2431",
                                     outline="", tags=("hud",))
        center = x + w / 2.0
        self.canvas.create_line(center, y, center, y + h, fill=HUD_DIM,
                                tags=("hud",))
        offset = (w / 2.0) * value
        color = EGO_ACCENT if value >= 0 else LANE_LINE
        self.canvas.create_rectangle(min(center, center + offset), y + 1,
                                     max(center, center + offset), y + h - 1,
                                     fill=color, outline="", tags=("hud",))

    # ---- 主绘制 ----

    def draw(self, width: int, height: int, ego: dict, stats: dict,
             scene: dict, connected: bool, fps: float,
             extra: dict | None = None) -> None:
        self.scale = max(0.72, min(1.6, min(width / HUD_BASE_W,
                                            height / HUD_BASE_H)))
        s = self.scale
        pad = int(14 * s)
        extra = extra or {}

        speed = float(ego.get("speed") or 0.0)

        # ---------- 左上：速度 ----------
        bw, bh = int(212 * s), int(110 * s)
        self._rect(pad, pad, pad + bw, pad + bh)
        self._text(pad + int(14 * s), pad + int(6 * s), "速度",
                   HUD_DIM, int(10 * s))
        self._text(pad + int(12 * s), pad + int(20 * s), f"{speed * 3.6:.0f}",
                   EGO_ACCENT, int(34 * s), bold=True)
        self._text(pad + int(86 * s), pad + int(42 * s), "km/h",
                   HUD_DIM, int(11 * s))
        self._text(pad + int(12 * s), pad + int(72 * s),
                   f"{speed:.1f} m/s   挡位 {ego.get('gear', '-')}",
                   TEXT_DIM, int(10 * s))

        # ---------- 右上：状态 / 指令 / 安全 ----------
        lines = [
            ("运行", "AI 接管中" if ego.get("enabled") else "观察模式",
             PATH_MAIN if ego.get("enabled") else TEXT_DIM),
            ("安全", str(ego.get("safety_level") or "--"),
             self._safety_color(str(ego.get("safety_level") or ""))),
            ("指令", (str(ego.get("command") or "-"))[:20], TEXT),
            ("航点", "有效" if ego.get("wp_valid") else "无效",
             PATH_MAIN if ego.get("wp_valid") else DANGER),
        ]
        rw, rh = int(248 * s), int(22 * s) * len(lines) + int(18 * s)
        rx = width - pad - rw
        self._rect(rx, pad, width - pad, pad + rh)
        for i, (label, value, color) in enumerate(lines):
            y = pad + int(10 * s) + i * int(22 * s)
            self._text(rx + int(12 * s), y, label, HUD_DIM, int(10 * s))
            self._text(rx + int(52 * s), y, value, color, int(10 * s),
                       bold=True)

        # ---------- 左下：踏板与转向 ----------
        pw, ph = int(232 * s), int(88 * s)
        py = height - pad - ph
        self._rect(pad, py, pad + pw, height - pad)
        for i, (name, key, color) in enumerate(
                (("油门", "throttle", PATH_MAIN), ("刹车", "brake", DANGER))):
            y = py + int(12 * s) + i * int(26 * s)
            self._text(pad + int(12 * s), y, name, HUD_DIM, int(10 * s))
            self._bar(pad + int(52 * s), y + int(2 * s), int(112 * s),
                      int(11 * s), float(ego.get(key) or 0.0), color)
            self._text(pad + int(172 * s), y, f"{float(ego.get(key) or 0.0):.2f}",
                       TEXT_DIM, int(10 * s))
        y = py + int(12 * s) + 2 * int(26 * s)
        self._text(pad + int(12 * s), y, "转向", HUD_DIM, int(10 * s))
        self._steer(pad + int(52 * s), y + int(1 * s), int(112 * s),
                    int(13 * s), float(ego.get("steer") or 0.0))
        self._text(pad + int(172 * s), y, f"{float(ego.get('steer') or 0.0):+.2f}",
                   TEXT_DIM, int(10 * s))

        # ---------- 右下：性能与连接 ----------
        items = [
            ("渲染", f"{fps:.0f} FPS", TEXT_DIM),
            ("管线", f"{float(ego.get('pipeline_ms') or 0.0):.1f} ms", TEXT_DIM),
            ("遥测", self._age(stats.get("age", -1.0)), TEXT_DIM),
            ("数据源", "已连接" if connected else "未连接",
             PATH_MAIN if connected else DANGER),
        ]
        cw = int(196 * s)
        ch = int(22 * s) * len(items) + int(16 * s)
        cx, cy = width - pad - cw, height - pad - ch
        self._rect(cx, cy, width - pad, height - pad)
        for i, (label, value, color) in enumerate(items):
            y = cy + int(8 * s) + i * int(22 * s)
            self._text(cx + int(12 * s), y, label, HUD_DIM, int(10 * s))
            self._text(width - pad - int(12 * s), y, value, color,
                       int(10 * s), bold=True, anchor="ne")

        # ---------- 顶部中央：告警 ----------
        alerts = []
        if not connected:
            alerts.append(("未连接到 drive_v4 广播", DANGER))
        danger = float(ego.get("danger_score") or 0.0)
        if danger >= 0.45:
            alerts.append((f"前方车辆危险度 {danger:.2f}", DANGER))
        if not ego.get("wp_valid"):
            alerts.append(("航点无效（模型输出不可信）", WARN))
        car = SceneBuilder.find(scene, "car")
        if car is not None and car.data.get("items"):
            alerts.append((f"估算到 {len(car.data['items'])} 辆车"
                           f"（位置为估算）", CAR_EST))
        for i, (text, color) in enumerate(alerts[:3]):
            self._text(width // 2, pad + i * int(20 * s), text, color,
                       int(11 * s), bold=True, anchor="n")

        # ---------- 底部中央：图例 ----------
        legend = ("实线 实测/模型输出    虚线 外推/估算    "
                  "H HUD   Tab 侧栏   R 复位   G 网格   W 速度")
        self._text(width // 2, height - pad - int(2 * s), legend,
                   HUD_DIM, int(9 * s), anchor="s")

    @staticmethod
    def _safety_color(level: str) -> str:
        upper = level.upper()
        if "EMERG" in upper or "BRAKE" in upper or "DANGER" in upper:
            return DANGER
        if "WARN" in upper or "SLOW" in upper or "CAUTION" in upper:
            return WARN
        if not level or level == "--":
            return TEXT_DIM
        return PATH_MAIN

    @staticmethod
    def _age(age: float) -> str:
        if age is None or age < 0:
            return "-"
        return f"{age * 1000:.0f} ms"


class SourceTable:
    """数据来源表：每一项都标注来源与性质。

    三列严格分工（项目 / 来源 / 性质），不能把"来源"塞进项目那一列 ——
    列宽不够时两者会叠在一起，读起来是一串粘连的字。
    """

    ROWS = [
        ("自车位置", "遥测", "实测", PATH_MAIN),
        ("自车朝向", "遥测", "实测", PATH_MAIN),
        ("预测轨迹", "模型", "实测", PATH_MAIN),
        ("候选轨迹", "模型", "实测", PATH_MAIN),
        ("预测走廊", "外推", "外推", WARN),
        ("游戏引导线", "换算", "外推", WARN),
        ("周围车辆", "单目测距", "估算", CAR_EST),
        ("地面网格", "参照", "示意", TEXT_DIM),
    ]

    def __init__(self, master):
        self.frame = ttk.LabelFrame(master, text="数据来源",
                                    style="Card.TLabelframe", padding=6)
        self.frame.columnconfigure(1, weight=1)
        for col, (text, anchor) in enumerate(
                (("项目", "w"), ("来源", "e"), ("性质", "e"))):
            ttk.Label(self.frame, text=text, style="Dim.TLabel").grid(
                row=0, column=col + 1, sticky=anchor,
                padx=(4, 4), pady=(0, 3))

        self.cells = []
        for i, (name, source, kind, color) in enumerate(self.ROWS, start=1):
            # 色点 + 名称：比纯文字更快分辨"哪一类"
            tk.Label(self.frame, text="●", bg=PANEL, fg=color,
                     font=("Microsoft YaHei UI", 7)).grid(
                row=i, column=0, sticky="w", padx=(2, 0))
            ttk.Label(self.frame, text=name, style="Dim.TLabel").grid(
                row=i, column=1, sticky="w")
            ttk.Label(self.frame, text=source, style="Dim.TLabel",
                      font=("Microsoft YaHei UI", 8)).grid(
                row=i, column=2, sticky="e", padx=(2, 4))
            label = tk.Label(self.frame, text=kind, bg=PANEL, fg=color,
                             font=("Microsoft YaHei UI", 9, "bold"))
            label.grid(row=i, column=3, sticky="e", padx=(2, 4))
            self.cells.append(label)

    def update_state(self, scene: dict) -> None:
        cand = SceneBuilder.find(scene, "candidate")
        if cand is not None and not cand.data.get("available"):
            self.cells[3].configure(text="无数据", fg=DANGER)
        car = SceneBuilder.find(scene, "car")
        if car is not None and not car.data.get("items"):
            self.cells[6].configure(text="无目标", fg=TEXT_DIM)


class Viewer3D(tk.Tk):
    def __init__(self, host: str = "127.0.0.1", port: int = 8777,
                 use_stream: bool = True, replay_dir: str = ""):
        super().__init__()
        self.title("MindNext 智驾 · 3D 环境实时可视化")
        self.configure(bg=BG)
        # 窗口尺寸自适应屏幕：1366x768 的笔记本上 840 高会超出屏幕，
        # 底部 HUD 直接被切掉（主项目 §30 踩过同样的坑）。
        screen_w = self.winfo_screenwidth()
        screen_h = self.winfo_screenheight()
        win_w = max(940, min(1360, screen_w - 80))
        win_h = max(600, min(840, screen_h - 110))
        pos_x = max(0, (screen_w - win_w) // 2)
        pos_y = max(0, (screen_h - win_h) // 3)
        self.geometry(f"{win_w}x{win_h}+{pos_x}+{pos_y}")
        self.minsize(900, 600)

        self.camera = Camera()
        self.client = BroadcastClient(host, port, use_stream=use_stream)
        self.builder = SceneBuilder(replay_dir=replay_dir)
        self._scene: dict = {}
        self._show_grid = True
        self._show_speed = True
        self._show_hud = True
        self._show_panel = True
        self._closing = False
        self._closed = False
        self._drag = None
        self._fps_times: list[float] = []
        self._after_id = None

        self._init_style()
        self._build_ui()
        self._bind_events()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        self.client.start()
        # 必须保存 after 句柄：否则这个初始回调永远取消不掉，
        # 窗口销毁后 Tcl 仍会触发它并打印 invalid command name ..._tick
        self._after_id = self.after(REFRESH_MS, self._tick)

    # ------------------------------------------------------------ 样式

    def _init_style(self) -> None:
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure(".", background=PANEL, foreground=TEXT, font=FONT_UI)
        style.configure("TFrame", background=PANEL)
        style.configure("Root.TFrame", background=BG)
        style.configure("TLabel", background=PANEL, foreground=TEXT,
                        font=FONT_LABEL)
        style.configure("Dim.TLabel", background=PANEL, foreground=TEXT_DIM,
                        font=FONT_LABEL)
        style.configure("Card.TLabelframe", background=PANEL, foreground=EGO_ACCENT,
                        borderwidth=1, relief="solid")
        style.configure("Card.TLabelframe.Label", background=PANEL,
                        foreground=EGO_ACCENT, font=FONT_LABEL)
        style.configure("TButton", background=PANEL_HI, foreground=TEXT,
                        borderwidth=1, padding=4)
        style.map("TButton", background=[("active", "#22304a")])

    # ------------------------------------------------------------ 布局

    def _build_ui(self) -> None:
        # 3D 视图最大化：侧栏只占固定窄宽度，且可折叠
        self.body = ttk.Frame(self, style="Root.TFrame")
        self.body.pack(fill="both", expand=True)
        self.body.columnconfigure(0, weight=1)
        self.body.columnconfigure(1, weight=0)
        self.body.rowconfigure(0, weight=1)

        self.canvas = tk.Canvas(self.body, bg=BG, highlightthickness=0, bd=0)
        self.canvas.grid(row=0, column=0, sticky="nsew")

        self.side = ttk.Frame(self.body, style="Root.TFrame", width=296)
        self.side.grid(row=0, column=1, sticky="ns", padx=(8, 10), pady=10)
        self.side.grid_propagate(False)

        header = ttk.Frame(self.side, style="TFrame")
        header.pack(fill="x")
        self.conn_label = tk.Label(header, text="连接中", bg=PANEL_HI,
                                   fg=TEXT_DIM,
                                   font=("Microsoft YaHei UI", 9, "bold"),
                                   padx=8, pady=3)
        self.conn_label.pack(side="left")
        ttk.Button(header, text="收起", width=6,
                   command=self._toggle_panel).pack(side="right")

        self.source_table = SourceTable(self.side)
        self.source_table.frame.pack(fill="x", pady=(8, 0))

        hint = ttk.LabelFrame(self.side, text="操作", style="Card.TLabelframe",
                              padding=6)
        hint.pack(fill="x", pady=(8, 0))
        tk.Label(hint, text=("左键拖动  环绕旋转\n滚轮      缩放\n"
                             "右键拖动  调整俯仰\n\n"
                             "R 复位视角    G 网格\n"
                             "W 速度标注    H HUD\n"
                             "Tab 收起侧栏   Esc 退出"),
                 bg=PANEL, fg=TEXT_DIM, justify="left",
                 font=("Microsoft YaHei UI", 9)).pack(anchor="w")

        # 侧栏收起后的悬浮按钮
        self.show_panel_btn = tk.Button(
            self.canvas, text="‹ 面板", command=self._toggle_panel,
            bg=PANEL_HI, fg=TEXT_DIM, activebackground="#22304a",
            activeforeground=TEXT, relief="flat", bd=0,
            font=("Microsoft YaHei UI", 9), padx=6, pady=2)

        self.hud = Hud(self.canvas)

    # ------------------------------------------------------------ 交互

    def _bind_events(self) -> None:
        c = self.canvas
        c.bind("<ButtonPress-1>", lambda e: self._start_drag("orbit", e))
        c.bind("<B1-Motion>", self._on_drag)
        c.bind("<ButtonRelease-1>", lambda e: self._end_drag())
        c.bind("<ButtonPress-3>", lambda e: self._start_drag("pitch", e))
        c.bind("<B3-Motion>", self._on_drag)
        c.bind("<ButtonRelease-3>", lambda e: self._end_drag())
        c.bind("<MouseWheel>", self._on_wheel)

        for key, action in (("<r>", self._reset_view), ("<R>", self._reset_view),
                            ("<g>", self._toggle_grid), ("<G>", self._toggle_grid),
                            ("<w>", self._toggle_speed), ("<W>", self._toggle_speed),
                            ("<h>", self._toggle_hud), ("<H>", self._toggle_hud),
                            ("<Tab>", self._toggle_panel),
                            ("<Escape>", lambda e: self._on_close())):
            self.bind(key, action)

    def _start_drag(self, mode, event):
        self._drag = (mode, event.x, event.y,
                      self.camera.yaw_deg, self.camera.pitch_deg)

    def _on_drag(self, event):
        if not self._drag:
            return
        mode, x0, y0, yaw0, pitch0 = self._drag
        if mode == "orbit":
            self.camera.yaw_deg = yaw0 + (event.x - x0) * 0.4
        else:
            self.camera.pitch_deg = max(-5.0, min(80.0,
                                                  pitch0 + (event.y - y0) * 0.3))

    def _end_drag(self):
        self._drag = None

    def _on_wheel(self, event):
        step = 1.12 if event.delta > 0 else 1 / 1.12
        self.camera.distance = max(4.0, min(60.0, self.camera.distance * step))

    def _reset_view(self, _event=None):
        self.camera = Camera()

    def _toggle_grid(self, _event=None):
        self._show_grid = not self._show_grid
        return "break"

    def _toggle_speed(self, _event=None):
        self._show_speed = not self._show_speed
        return "break"

    def _toggle_hud(self, _event=None):
        self._show_hud = not self._show_hud
        return "break"

    def _toggle_panel(self, _event=None):
        self._show_panel = not self._show_panel
        if self._show_panel:
            self.side.grid()
            self.show_panel_btn.place_forget()
        else:
            self.side.grid_remove()
            self.show_panel_btn.place(x=10, y=10)
        return "break"

    # ------------------------------------------------------------ 主循环

    def _tick(self) -> None:
        self._after_id = None
        # `_closed` 在 destroy() 之前就置位，是唯一可靠的判断依据：
        # 窗口正在销毁时 winfo_exists() 仍可能为真。
        if self._closing or self._closed or not self.winfo_exists():
            return
        payload = self.client.snapshot()
        self._scene = self.builder.build(payload)

        self._draw()
        self._update_side(payload)
        if self._closing or self._closed:
            return
        try:
            self._after_id = self.after(REFRESH_MS, self._tick)
        except tk.TclError:
            self._after_id = None

    def _draw(self) -> None:
        canvas = self.canvas
        canvas.delete("all")
        width = max(320, canvas.winfo_width())
        height = max(180, canvas.winfo_height())

        self._draw_backdrop(width, height)

        projector = Projector(self.camera, width, height)
        c3d = Canvas3D(canvas, projector)

        scene = self._scene
        by_kind = {e.kind: e for e in scene.get("elements", [])}

        if self._show_grid:
            project_ground_grid(c3d)

        corridor = by_kind.get("corridor")
        if corridor:
            project_corridor(c3d, corridor.data["points"],
                             corridor.data["half_width"])

        cand = by_kind.get("candidate")
        if cand and cand.data.get("available"):
            project_candidates(c3d, cand.data["items"],
                               cand.data.get("chosen_idx", -1))

        car = by_kind.get("car")
        if car and car.data.get("items"):
            project_estimated_vehicles(c3d, car.data["items"])

        lane = by_kind.get("lane_line")
        if lane:
            project_lane_line(c3d, lane.data["points"])

        ego = scene.get("ego") or {}
        heading = -float(ego.get("steer", 0.0)) * 28.0
        project_vehicle(c3d, 0.0, 0.0, heading)

        wp = by_kind.get("waypoint")
        if wp:
            project_waypoints(c3d, wp.data["points"], wp.data["speeds"],
                              show_speed=self._show_speed)

        c3d.flush()

        if not scene.get("valid"):
            self._draw_waiting(width, height)

        if self._show_hud:
            self.hud.draw(width, height, ego, self.client.stats(), scene,
                          self.client.connected, self._fps())

    def _draw_backdrop(self, width: int, height: int) -> None:
        """背景层次：上方近黑、地平线附近稍亮，给画面一个"深度感"。

        Tkinter 没有渐变，用几十条水平细带模拟，一次性画在几何体下面。
        成本很低（~40 个矩形），但视觉上比纯黑底好很多。
        """
        horizon = int(height * 0.46)
        bands = 36
        for i in range(bands):
            t = i / max(1, bands - 1)
            y0 = int(horizon * t)
            y1 = int(horizon * (i + 1) / bands) + 1
            # 越靠地平线越亮一点
            mix = 0.0 + 0.55 * t
            color = _mix(BG, "#16202c", mix)
            self.canvas.create_rectangle(0, y0, width, y1, fill=color,
                                         outline="", tags=("bg",))
        self.canvas.create_rectangle(0, horizon, width, height, fill="#080a0e",
                                     outline="", tags=("bg",))
        # 地平线高光
        self.canvas.create_line(0, horizon, width, horizon,
                                fill="#1b2734", width=1, tags=("bg",))

    def _draw_waiting(self, width: int, height: int) -> None:
        """没有数据时的占位提示。

        刻意**不**用 hud 标签：用户按 H 关掉 HUD 时也应该能看到
        "为什么没画面"，而不是对着一片空白发呆。
        """
        self.canvas.create_text(
            width // 2, height // 2 - 12,
            text="等待 drive_v4 广播数据…", fill="#4a5563",
            font=font_for("等待", 15, True), tags=("waiting",))
        self.canvas.create_text(
            width // 2, height // 2 + 22,
            text=f"先运行:  python drive_v4.py --broadcast\n"
                 f"当前监听: {self.client.host}:{self.client.port}",
            fill="#39424e", font=font_for("先运行 python", 10),
            justify="center", tags=("waiting",))

    def _fps(self) -> float:
        now = time.time()
        self._fps_times.append(now)
        self._fps_times = [t for t in self._fps_times if now - t < 1.0]
        return float(len(self._fps_times))

    def _update_side(self, payload: dict) -> None:
        if self.client.connected:
            self.conn_label.configure(text="已连接", bg="#12301f", fg=PATH_MAIN)
        else:
            self.conn_label.configure(text="未连接", bg="#3a1c1e", fg=DANGER)
        self.source_table.update_state(self._scene)

    # ------------------------------------------------------------ 关闭

    def _on_close(self) -> None:
        """关闭窗口。

        `_closed` 必须在 destroy() **之前**置位：after 回调可能在
        destroy 的瞬间仍在队列里，此时 winfo_exists() 还能返回真，
        回调就会继续给自己排下一次，最终在窗口消失后触发
        `invalid command name ..._tick`。
        """
        self._closing = True
        self._closed = True
        if self._after_id is not None:
            try:
                self.after_cancel(self._after_id)
            except Exception:
                pass
            self._after_id = None
        try:
            self.client.stop()
        except Exception:
            pass
        try:
            self.destroy()
        except Exception:
            pass

    def destroy(self):
        # 兜底：任何路径销毁窗口都置位，杜绝残留回调
        self._closed = True
        try:
            super().destroy()
        except Exception:
            pass


def _mix(base: str, other: str, t: float) -> str:
    """颜色插值（t=0 取 base）。"""
    t = 0.0 if t < 0 else (1.0 if t > 1 else t)
    try:
        b = tuple(int(base[i:i + 2], 16) for i in (1, 3, 5))
        o = tuple(int(other[i:i + 2], 16) for i in (1, 3, 5))
        return "#%02x%02x%02x" % tuple(
            int(round(b[i] + (o[i] - b[i]) * t)) for i in range(3))
    except Exception:
        return base


def run_viewer(host: str = "127.0.0.1", port: int = 8777,
               use_stream: bool = True, replay_dir: str = "") -> int:
    _enable_dpi_awareness()
    from .paths import is_frozen
    if is_frozen():
        import multiprocessing
        multiprocessing.freeze_support()
    try:
        app = Viewer3D(host, port, use_stream, replay_dir)
    except Exception as exc:
        print(f"[错误] 3D 界面启动失败: {exc}")
        return 2
    app.mainloop()
    return 0
