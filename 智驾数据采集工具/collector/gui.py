# -*- coding: utf-8 -*-
"""图形界面（tkinter，Python 自带，不需要额外 GUI 依赖）。

界面布局：

    ┌──────────────────────────────────────────────────────────────┐
    │ 标题 + 状态徽章                                              │
    ├───────────────┬──────────────────────────┬───────────────────┤
    │ 采集设置      │ 实时画面预览             │ 采集统计          │
    │ 窗口/会话/    │ (320x180 放大)           │ 实时遥测          │
    │ 目录/帧率     │                          │ 速度/油门/刹车/转向│
    │ [开始][停止]  │                          │ 数据集 / 远程查看 │
    ├───────────────┴──────────────────────────┴───────────────────┤
    │ 运行日志                                                     │
    └──────────────────────────────────────────────────────────────┘

所有控制动作都走 CollectorService —— 网页远程界面用的是同一个实例，
所以手机和电脑上看到的状态、操作的结果永远一致。
"""

from __future__ import annotations

import os
import queue
import secrets
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from . import __version__
from .branding import APP_NAME, PUBLISHER, credit
from .paths import resolve_dir, save_config
from .service import CollectorService
from .webui import WebDashboard

# 配色：石墨底 + 暖色强调，避开蓝紫"AI 风"
BG = "#14161a"
PANEL = "#1c1f25"
PANEL_HI = "#242830"
FG = "#e6e8ec"
FG_DIM = "#9aa1ad"
ACCENT = "#ffa62b"
GREEN = "#4ec97a"
RED = "#ef5350"
CYAN = "#4fc3f7"

FONT_UI = ("Microsoft YaHei UI", 9)
FONT_LABEL = ("Microsoft YaHei UI", 9)
FONT_VALUE = ("Consolas", 10, "bold")
FONT_BIG = ("Consolas", 22, "bold")
FONT_TITLE = ("Microsoft YaHei UI", 12, "bold")


def _enable_dpi_awareness() -> None:
    """让界面在高分屏上不糊。"""
    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


class Bar(tk.Canvas):
    """横向数值条（油门/刹车）。"""

    def __init__(self, master, color=GREEN, height=12, **kwargs):
        super().__init__(master, height=height, bg=PANEL, highlightthickness=0,
                         bd=0, **kwargs)
        self._color = color
        self._value = 0.0
        self.bind("<Configure>", lambda _e: self._redraw())

    def set(self, value: float) -> None:
        value = 0.0 if value < 0 else (1.0 if value > 1 else value)
        if abs(value - self._value) > 0.004:
            self._value = value
            self._redraw()

    def _redraw(self) -> None:
        self.delete("all")
        width = max(1, self.winfo_width())
        height = max(1, self.winfo_height())
        self.create_rectangle(0, 0, width, height, fill=PANEL_HI, outline="")
        filled = int(width * self._value)
        if filled > 0:
            self.create_rectangle(0, 0, filled, height, fill=self._color,
                                  outline="")


class SteerBar(tk.Canvas):
    """以中心为零点的转向条。"""

    def __init__(self, master, height=14, **kwargs):
        super().__init__(master, height=height, bg=PANEL, highlightthickness=0,
                         bd=0, **kwargs)
        self._value = 0.0
        self.bind("<Configure>", lambda _e: self._redraw())

    def set(self, value: float) -> None:
        value = -1.0 if value < -1 else (1.0 if value > 1 else value)
        if abs(value - self._value) > 0.004:
            self._value = value
            self._redraw()

    def _redraw(self) -> None:
        self.delete("all")
        width = max(2, self.winfo_width())
        height = max(2, self.winfo_height())
        self.create_rectangle(0, 0, width, height, fill=PANEL_HI, outline="")
        center = width / 2.0
        self.create_line(center, 0, center, height, fill=FG_DIM)
        offset = center * self._value
        color = ACCENT if self._value >= 0 else CYAN
        self.create_rectangle(min(center, center + offset), 1,
                              max(center, center + offset), height - 1,
                              fill=color, outline="")


class StatRow:
    """一行「标签: 值」控件。"""

    def __init__(self, master, row: int, label: str, initial: str = "-",
                 value_font=FONT_VALUE, value_color=FG):
        self.label = ttk.Label(master, text=label, style="Dim.TLabel")
        self.value = ttk.Label(master, text=initial, font=value_font,
                               foreground=value_color, background=PANEL)
        self.label.grid(row=row, column=0, sticky="w", padx=(8, 4), pady=1)
        self.value.grid(row=row, column=1, sticky="e", padx=(4, 8), pady=1)

    def set(self, text: str) -> None:
        self.value.configure(text=text)


class CollectorApp(tk.Tk):
    def __init__(self, cfg: dict, config_path: str = ""):
        super().__init__()
        self.cfg = dict(cfg)
        self.config_file = config_path
        self.service = CollectorService(self.cfg, log=self._log_threadsafe)
        self.web: WebDashboard | None = None

        self._log_queue: queue.Queue = queue.Queue()
        self._photo = None
        self._closing = False
        self._closed = False
        self._after_id = None
        self._doctor_running = False
        self._windows: list = []
        self._tick_interval = max(40, int(self.cfg.get("ui_refresh_ms", 100)))

        self.title(f"{APP_NAME} v{__version__}")
        self.configure(bg=BG)
        self.geometry("1200x800")
        self.minsize(1060, 700)

        self._init_style()
        self._build_ui()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        self._refresh_windows(initial=True)
        self._update_buttons()
        self._log(f"工具目录: {os.path.dirname(os.path.dirname(os.path.abspath(__file__)))}")
        self._log(f"输出目录: {self.service.dataset_dir()}")
        self._log("提示：先在游戏里开启「数据输出 / Data Out」，端口与本工具一致，"
                  "然后点「开始采集」。")
        if self.cfg.get("web_autostart"):
            self.after(400, self._toggle_web)
        # 保存 after 句柄：否则这个初始回调永远取消不掉，窗口销毁后
        # Tcl 仍会触发它并打印 invalid command name ..._tick
        self._after_id = self.after(self._tick_interval, self._tick)

    # ------------------------------------------------------------ 样式

    def _init_style(self) -> None:
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure(".", background=PANEL, foreground=FG, font=FONT_UI)
        style.configure("TFrame", background=PANEL)
        style.configure("Root.TFrame", background=BG)
        style.configure("TLabel", background=PANEL, foreground=FG, font=FONT_LABEL)
        style.configure("Dim.TLabel", background=PANEL, foreground=FG_DIM,
                        font=FONT_LABEL)
        style.configure("Title.TLabel", background=BG, foreground=FG,
                        font=FONT_TITLE)
        style.configure("Card.TLabelframe", background=PANEL, foreground=ACCENT,
                        borderwidth=1, relief="solid")
        style.configure("Card.TLabelframe.Label", background=PANEL,
                        foreground=ACCENT, font=FONT_LABEL)
        style.configure("TButton", background=PANEL_HI, foreground=FG,
                        borderwidth=1, padding=6)
        style.map("TButton",
                  background=[("active", "#333a45"), ("disabled", "#1a1d22")],
                  foreground=[("disabled", "#5a616c")])
        style.configure("Accent.TButton", background=ACCENT, foreground="#14161a",
                        font=("Microsoft YaHei UI", 10, "bold"), padding=8)
        style.map("Accent.TButton",
                  background=[("active", "#ffb84d"), ("disabled", "#4a3a1c")],
                  foreground=[("disabled", "#8a8a8a")])
        style.configure("Stop.TButton", background="#3a2326", foreground="#ff9a95",
                        font=("Microsoft YaHei UI", 10, "bold"), padding=8)
        style.map("Stop.TButton", background=[("active", "#543235")])
        style.configure("TCheckbutton", background=PANEL, foreground=FG)
        style.map("TCheckbutton", background=[("active", PANEL)])
        style.configure("TRadiobutton", background=PANEL, foreground=FG)
        style.map("TRadiobutton", background=[("active", PANEL)])
        style.configure("TEntry", fieldbackground=PANEL_HI, foreground=FG,
                        insertcolor=FG)
        style.configure("TCombobox", fieldbackground=PANEL_HI, foreground=FG,
                        background=PANEL_HI, arrowcolor=FG)
        style.configure("TSpinbox", fieldbackground=PANEL_HI, foreground=FG,
                        arrowcolor=FG)

    # ------------------------------------------------------------ 布局

    def _build_ui(self) -> None:
        header = ttk.Frame(self, style="Root.TFrame")
        header.pack(fill="x", padx=12, pady=(10, 6))
        ttk.Label(header, text=f"{APP_NAME}  v{__version__}",
                  style="Title.TLabel").pack(side="left")
        ttk.Label(header, text=f"by {PUBLISHER}", style="Dim.TLabel").pack(
            side="left", padx=(8, 0), pady=(4, 0))
        self.badge = tk.Label(header, text=" 空闲 ", bg=PANEL_HI, fg=FG_DIM,
                              font=("Microsoft YaHei UI", 10, "bold"),
                              padx=10, pady=2)
        self.badge.pack(side="right")

        body = ttk.Frame(self, style="Root.TFrame")
        body.pack(fill="both", expand=True, padx=12)
        body.columnconfigure(0, weight=0)
        body.columnconfigure(1, weight=1)
        body.columnconfigure(2, weight=0)
        body.rowconfigure(0, weight=1)

        self._build_controls(body)
        self._build_preview(body)
        self._build_stats(body)
        self._build_log()
        self._build_footer()

    def _build_footer(self) -> None:
        """底部品牌行。"""
        bar = ttk.Frame(self, style="Root.TFrame")
        bar.pack(fill="x", padx=14, pady=(0, 8))
        ttk.Label(bar, text=credit(), style="Dim.TLabel").pack(side="left")
        self.footer_info = ttk.Label(bar, text="", style="Dim.TLabel")
        self.footer_info.pack(side="right")

    def _card(self, master, title: str) -> ttk.LabelFrame:
        return ttk.LabelFrame(master, text=title, style="Card.TLabelframe",
                              padding=8)

    def _build_controls(self, master) -> None:
        card = self._card(master, "采集设置")
        card.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        card.columnconfigure(1, weight=1)
        row = 0

        ttk.Label(card, text="游戏窗口", style="Dim.TLabel").grid(
            row=row, column=0, sticky="w", pady=(2, 0))
        row += 1
        self.window_box = ttk.Combobox(card, width=30, state="readonly")
        self.window_box.grid(row=row, column=0, columnspan=2, sticky="ew", pady=2)
        row += 1
        buttons = ttk.Frame(card)
        buttons.grid(row=row, column=0, columnspan=2, sticky="ew", pady=(2, 8))
        ttk.Button(buttons, text="重新扫描", command=self._refresh_windows).pack(
            side="left")
        self.preview_btn = ttk.Button(buttons, text="预览画面",
                                      command=self._toggle_preview)
        self.preview_btn.pack(side="left", padx=6)
        row += 1

        ttk.Label(card, text="会话名称", style="Dim.TLabel").grid(
            row=row, column=0, sticky="w")
        row += 1
        self.session_var = tk.StringVar(
            value=str(self.cfg.get("session_prefix", "manual_lap")))
        ttk.Entry(card, textvariable=self.session_var).grid(
            row=row, column=0, columnspan=2, sticky="ew", pady=2)
        row += 1
        ttk.Label(card, text="（编号会自动递增，不会覆盖已有会话）",
                  style="Dim.TLabel").grid(row=row, column=0, columnspan=2,
                                           sticky="w")
        row += 1

        ttk.Label(card, text="驾驶员", style="Dim.TLabel").grid(
            row=row, column=0, columnspan=2, sticky="w", pady=(8, 0))
        row += 1
        self.driver_var = tk.StringVar(value=str(self.cfg.get("driver", "user")))
        driver_frame = ttk.Frame(card)
        driver_frame.grid(row=row, column=0, columnspan=2, sticky="w")
        ttk.Radiobutton(driver_frame, text="我自己开", value="user",
                        variable=self.driver_var).pack(side="left")
        ttk.Radiobutton(driver_frame, text="游戏 AI (安娜)", value="anna",
                        variable=self.driver_var).pack(side="left", padx=8)
        row += 1

        ttk.Label(card, text="输出目录", style="Dim.TLabel").grid(
            row=row, column=0, columnspan=2, sticky="w", pady=(8, 0))
        row += 1
        self.outdir_var = tk.StringVar(
            value=str(self.cfg.get("output_dir", "data/dataset")))
        outdir_frame = ttk.Frame(card)
        outdir_frame.grid(row=row, column=0, columnspan=2, sticky="ew", pady=2)
        outdir_frame.columnconfigure(0, weight=1)
        ttk.Entry(outdir_frame, textvariable=self.outdir_var).grid(
            row=0, column=0, sticky="ew")
        ttk.Button(outdir_frame, text="浏览", width=6,
                   command=self._browse_outdir).grid(row=0, column=1, padx=(4, 0))
        row += 1
        self.outdir_hint = ttk.Label(card, text="", style="Dim.TLabel",
                                     wraplength=260, justify="left")
        self.outdir_hint.grid(row=row, column=0, columnspan=2, sticky="w")
        self._update_outdir_hint()
        self.outdir_var.trace_add("write", lambda *_: self._update_outdir_hint())
        row += 1

        options = ttk.Frame(card)
        options.grid(row=row, column=0, columnspan=2, sticky="ew", pady=(8, 2))
        ttk.Label(options, text="目标帧率", style="Dim.TLabel").grid(
            row=0, column=0, sticky="w")
        self.fps_var = tk.IntVar(value=int(self.cfg.get("target_fps", 60)))
        ttk.Spinbox(options, from_=5, to=240, increment=5, width=6,
                    textvariable=self.fps_var).grid(row=0, column=1, sticky="w",
                                                    padx=4)
        self.saveimg_var = tk.BooleanVar(
            value=bool(self.cfg.get("save_images", True)))
        ttk.Checkbutton(options, text="保存画面", variable=self.saveimg_var).grid(
            row=1, column=0, columnspan=2, sticky="w", pady=(6, 0))
        row += 1

        actions = ttk.Frame(card)
        actions.grid(row=row, column=0, columnspan=2, sticky="ew", pady=(12, 2))
        actions.columnconfigure(0, weight=1)
        self.start_btn = ttk.Button(actions, text="开始采集",
                                    style="Accent.TButton", command=self._on_start)
        self.start_btn.grid(row=0, column=0, sticky="ew")
        self.stop_btn = ttk.Button(actions, text="停止并保存",
                                   style="Stop.TButton", command=self._on_stop)
        self.stop_btn.grid(row=1, column=0, sticky="ew", pady=(6, 0))
        row += 1

        tools = ttk.Frame(card)
        tools.grid(row=row, column=0, columnspan=2, sticky="ew", pady=(10, 2))
        tools.columnconfigure(0, weight=1)
        tools.columnconfigure(1, weight=1)
        ttk.Button(tools, text="环境诊断", command=self._on_doctor).grid(
            row=0, column=0, sticky="ew", padx=(0, 3))
        ttk.Button(tools, text="打开数据目录", command=self._open_outdir).grid(
            row=0, column=1, sticky="ew", padx=(3, 0))
        ttk.Button(tools, text="保存当前配置", command=self._save_settings).grid(
            row=1, column=0, columnspan=2, sticky="ew", pady=(6, 0))

    def _build_preview(self, master) -> None:
        card = self._card(master, "实时画面")
        card.grid(row=0, column=1, sticky="nsew", padx=8)
        card.rowconfigure(1, weight=1)
        card.columnconfigure(0, weight=1)

        self.preview_canvas = tk.Canvas(card, bg="#0c0e11", highlightthickness=1,
                                        highlightbackground=PANEL_HI)
        self.preview_canvas.grid(row=1, column=0, sticky="nsew")
        self.preview_canvas.bind("<Configure>",
                                 lambda _e: self._draw_placeholder())

        info = ttk.Frame(card)
        info.grid(row=2, column=0, sticky="ew", pady=(6, 0))
        self.preview_info = ttk.Label(info, text="未连接画面", style="Dim.TLabel")
        self.preview_info.pack(side="left")

        speed_frame = ttk.Frame(card)
        speed_frame.grid(row=3, column=0, sticky="ew", pady=(6, 0))
        self.speed_label = ttk.Label(speed_frame, text="0", font=FONT_BIG,
                                     foreground=ACCENT, background=PANEL)
        self.speed_label.pack(side="left")
        unit = ttk.Label(speed_frame, text=" km/h", style="Dim.TLabel")
        unit.pack(side="left", pady=(10, 0))
        self.ms_label = ttk.Label(speed_frame, text="0.0 m/s", style="Dim.TLabel")
        self.ms_label.pack(side="right", pady=(10, 0))

        bars = ttk.Frame(card)
        bars.grid(row=4, column=0, sticky="ew", pady=(6, 0))
        bars.columnconfigure(1, weight=1)
        ttk.Label(bars, text="油门", style="Dim.TLabel").grid(row=0, column=0,
                                                             sticky="w")
        self.throttle_bar = Bar(bars, color=GREEN)
        self.throttle_bar.grid(row=0, column=1, sticky="ew", padx=6, pady=2)
        ttk.Label(bars, text="刹车", style="Dim.TLabel").grid(row=1, column=0,
                                                             sticky="w")
        self.brake_bar = Bar(bars, color=RED)
        self.brake_bar.grid(row=1, column=1, sticky="ew", padx=6, pady=2)
        ttk.Label(bars, text="转向", style="Dim.TLabel").grid(row=2, column=0,
                                                             sticky="w")
        self.steer_bar = SteerBar(bars)
        self.steer_bar.grid(row=2, column=1, sticky="ew", padx=6, pady=2)

        self._draw_placeholder()

    def _build_stats(self, master) -> None:
        column = ttk.Frame(master, style="Root.TFrame")
        column.grid(row=0, column=2, sticky="nsew", padx=(8, 0))

        card = self._card(column, "采集统计")
        card.pack(fill="x")
        self.capture_rows = {}
        for index, (key, label) in enumerate([
                ("state", "状态"), ("session", "会话名"), ("frames", "已记录帧"),
                ("record_fps", "记录帧率"), ("capture_fps", "捕获帧率"),
                ("images", "已存图片"), ("dropped", "丢帧 / 错误"),
                ("source", "源分辨率"), ("elapsed", "已用时间")]):
            self.capture_rows[key] = StatRow(card, index, label)

        card2 = self._card(column, "实时遥测")
        card2.pack(fill="x", pady=(8, 0))
        self.telemetry_rows = {}
        for index, (key, label) in enumerate([
                ("speed", "速度"), ("steer", "转向"), ("throttle", "油门"),
                ("brake", "刹车"), ("gear", "挡位"), ("rpm", "转速"),
                ("norm_line", "引导线偏移"), ("lap", "圈数"),
                ("telem_age", "遥测延迟"), ("frame_age", "画面延迟")]):
            self.telemetry_rows[key] = StatRow(card2, index, label)

        card3 = self._card(column, "数据集")
        card3.pack(fill="x", pady=(8, 0))
        self.dataset_row = StatRow(card3, 0, "index.csv")
        self.dataset_row2 = StatRow(card3, 1, "images/")
        self.dataset_row3 = StatRow(card3, 2, "遥测专用")
        self._refresh_dataset_card()

        self._build_remote_card(column)

    def _build_remote_card(self, master) -> None:
        card = self._card(master, "远程查看（手机 / 平板）")
        card.pack(fill="x", pady=(8, 0))
        card.columnconfigure(0, weight=1)

        self.web_btn = ttk.Button(card, text="开启远程查看",
                                  command=self._toggle_web)
        self.web_btn.grid(row=0, column=0, sticky="ew")

        self.web_url_var = tk.StringVar(value="")
        self.web_entry = ttk.Entry(card, textvariable=self.web_url_var,
                                   state="readonly", font=("Consolas", 9))
        self.web_entry.grid(row=1, column=0, sticky="ew", pady=(6, 0))

        self.web_copy_btn = ttk.Button(card, text="复制网址", state="disabled",
                                       command=self._copy_web_url)
        self.web_copy_btn.grid(row=2, column=0, sticky="ew", pady=(6, 0))

        self.web_hint = ttk.Label(
            card, text="同一 Wi-Fi 下用手机浏览器打开该网址，\n"
                       "即可看实时画面并控制开始/停止。",
            style="Dim.TLabel", wraplength=260, justify="left")
        self.web_hint.grid(row=3, column=0, sticky="w", pady=(6, 0))

    def _build_log(self) -> None:
        card = self._card(self, "运行日志")
        card.pack(fill="both", expand=False, padx=12, pady=(8, 6))
        card.columnconfigure(0, weight=1)

        self.log_text = tk.Text(card, height=9, bg="#0f1114", fg=FG_DIM,
                                insertbackground=FG, font=("Consolas", 9),
                                wrap="word", relief="flat", state="disabled")
        self.log_text.grid(row=0, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(card, orient="vertical",
                               command=self.log_text.yview)
        scroll.grid(row=0, column=1, sticky="ns")
        self.log_text.configure(yscrollcommand=scroll.set)
        for tag, color in (("info", FG_DIM), ("ok", GREEN), ("warn", ACCENT),
                           ("err", RED)):
            self.log_text.tag_configure(tag, foreground=color)

    # ------------------------------------------------------------ 日志

    def _log_threadsafe(self, message: str) -> None:
        self._log_queue.put(message)

    def _log(self, message: str) -> None:
        stamp = time.strftime("%H:%M:%S")
        level = "info"
        if "[错误]" in message or "[失败]" in message:
            level = "err"
        elif "[警告]" in message:
            level = "warn"
        elif "[完成]" in message or "[通过]" in message or "[开始]" in message:
            level = "ok"
        self.log_text.configure(state="normal")
        self.log_text.insert("end", f"{stamp}  {message}\n", level)
        line_count = int(self.log_text.index("end-1c").split(".")[0])
        if line_count > 500:
            self.log_text.delete("1.0", f"{line_count - 500}.0")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def _drain_log(self) -> None:
        drained = 0
        while drained < 40:
            try:
                message = self._log_queue.get_nowait()
            except queue.Empty:
                break
            self._log(message)
            drained += 1

    # ------------------------------------------------------------ 远程查看

    def _toggle_web(self) -> None:
        if self.web is not None and self.web.running:
            self.web.stop()
            self.web = None
            self.web_btn.configure(text="开启远程查看")
            self.web_url_var.set("")
            self.web_copy_btn.configure(state="disabled")
            self._log("[远程] 已关闭网页远程查看")
            return

        cfg = self._collect_settings()
        token = str(cfg.get("web_token") or "").strip()
        if not token:
            # 随机口令：网址里带着它，复制粘贴即可，同网段别人打不开
            token = secrets.token_hex(3)
        try:
            port = int(cfg.get("web_port", 8777))
        except Exception:
            port = 8777

        dashboard = WebDashboard(self.service,
                                 host=str(cfg.get("web_host", "0.0.0.0")),
                                 port=port, token=token)
        ok, _url, message = dashboard.start()
        if not ok:
            self._log(f"[错误] 远程查看启动失败: {message}")
            messagebox.showerror("远程查看启动失败", message)
            return

        self.web = dashboard
        self.web_btn.configure(text="关闭远程查看")
        self.web_copy_btn.configure(state="normal")
        local_url = dashboard.url("127.0.0.1")
        self.web_url_var.set(local_url)
        for label, item in dashboard.urls():
            self._log(f"[远程] {label}: {item}")
        self._log("[远程] 同一 Wi-Fi 下用手机浏览器打开「局域网」网址即可；"
                  "首次可能要在防火墙提示里选「允许」。")
        if not str(cfg.get("web_token") or "").strip():
            self._log(f"[远程] 本次访问口令: {token}（网址里已带，直接复制网址即可）")

    def _copy_web_url(self) -> None:
        if self.web is None:
            return
        # 复制局域网地址：手机要用的就是它
        urls = self.web.urls()
        url = urls[-1][1] if urls else ""
        if not url:
            return
        try:
            self.clipboard_clear()
            self.clipboard_append(url)
            self.update()
            self.web_url_var.set(url)
            self._log(f"[远程] 已复制网址（手机用这个）: {url}")
        except Exception as exc:
            self._log(f"[错误] 复制失败: {exc}")

    # ------------------------------------------------------------ 窗口选择

    def _refresh_windows(self, initial: bool = False) -> None:
        self._windows = self.service.list_windows()
        labels = [w["label"] for w in self._windows]
        self.window_box.configure(values=labels)
        if labels:
            self.window_box.current(0)
            if not initial:
                self._log(f"[扫描] 找到 {len(labels)} 个游戏窗口，已选中：{labels[0]}")
        else:
            self.window_box.set("")
            if not initial:
                self._log("[扫描] 没有找到极限竞速系列窗口。"
                          "请确认游戏已启动并进入比赛；若窗口标题特殊，"
                          "可在 config.json 里手动填 window_title。")

    def _selected_window(self):
        index = self.window_box.current()
        if 0 <= index < len(self._windows):
            return self._windows[index]
        return None

    def _update_outdir_hint(self) -> None:
        try:
            path = resolve_dir(self.outdir_var.get())
            self.outdir_hint.configure(text=f"实际路径: {path}")
        except Exception:
            self.outdir_hint.configure(text="")

    def _browse_outdir(self) -> None:
        current = resolve_dir(self.outdir_var.get())
        chosen = filedialog.askdirectory(
            title="选择数据输出目录",
            initialdir=str(current) if current.is_dir() else str(current.parent))
        if chosen:
            self.outdir_var.set(chosen)

    def _open_outdir(self) -> None:
        path = resolve_dir(self.outdir_var.get())
        path.mkdir(parents=True, exist_ok=True)
        try:
            os.startfile(str(path))
        except Exception as exc:
            self._log(f"[错误] 无法打开目录: {exc}")

    def _refresh_dataset_card(self) -> None:
        summary = self.service.summary()
        self.dataset_row.set(f"{summary.get('index_rows', 0):,} 帧")
        self.dataset_row2.set(f"{summary.get('images_on_disk', 0):,} 张")
        only = summary.get("telemetry_only_rows", 0)
        self.dataset_row3.set(f"{only:,} 行" if only else "-")

    # ------------------------------------------------------------ 预览

    def _toggle_preview(self) -> None:
        if self.service.running:
            return
        if self.service.preview_on:
            self.service.stop_preview()
            self.preview_btn.configure(text="预览画面")
            self.preview_info.configure(text="未连接画面")
            self._draw_placeholder()
            return

        win = self._selected_window()
        if win is None:
            messagebox.showwarning("没有可预览的窗口",
                                   "没有找到游戏窗口。\n\n"
                                   "请先启动游戏并进入比赛，然后点「重新扫描」。")
            return
        ok, message = self.service.start_preview(win["title"], win["hwnd"])
        if not ok:
            self._log(f"[错误] 预览启动失败: {message}")
            messagebox.showerror("预览失败", message)
            return
        self.preview_btn.configure(text="停止预览")

    def _draw_placeholder(self) -> None:
        canvas = self.preview_canvas
        canvas.delete("all")
        width = canvas.winfo_width() or 640
        height = canvas.winfo_height() or 360
        canvas.create_text(width // 2, height // 2,
                           text="画面预览\n\n点「预览画面」或「开始采集」后显示",
                           fill="#4a515c", font=("Microsoft YaHei UI", 10),
                           justify="center")

    def _render_frame(self, frame) -> None:
        try:
            from PIL import Image, ImageTk
        except Exception:
            self.preview_info.configure(text="未安装 Pillow，无法显示预览")
            return
        try:
            canvas = self.preview_canvas
            width = max(64, canvas.winfo_width())
            height = max(36, canvas.winfo_height())
            source_h, source_w = frame.shape[:2]
            scale = min(width / source_w, height / source_h)
            target = (max(1, int(source_w * scale)), max(1, int(source_h * scale)))
            image = Image.fromarray(frame[:, :, ::-1])   # BGR -> RGB
            image = image.resize(target, Image.NEAREST)
            self._photo = ImageTk.PhotoImage(image)
            canvas.delete("all")
            canvas.create_image(width // 2, height // 2, image=self._photo)
        except Exception:
            pass

    # ------------------------------------------------------------ 主循环

    def _tick(self) -> None:
        self._after_id = None
        # `_closed` 在 destroy() 之前就置位，是唯一可靠的判断依据：
        # 窗口正在销毁时 winfo_exists() 仍可能返回真，回调会继续自排，
        # 最终在窗口消失后被 Tcl 触发，刷出 invalid command name ..._tick
        if self._closing or self._closed or not self.winfo_exists():
            return
        self._drain_log()

        frame = self.service.preview_frame()
        if frame is not None:
            self._render_frame(frame)
            age = self.service.preview_age()
            self.preview_info.configure(
                text=f"320x180  BGR   延迟 {age * 1000:.0f} ms"
                if age >= 0 else "320x180  BGR")
        elif self.service.preview_on or self.service.running:
            self.preview_info.configure(text="等待画面 ...")

        stats = self.service.stats()
        self._update_stats(stats)
        self._update_badge(stats)
        try:
            self.footer_info.configure(text=f"输出目录 {self.service.dataset_dir()}")
        except Exception:
            pass
        if self._closing or self._closed:
            return
        try:
            self._after_id = self.after(self._tick_interval, self._tick)
        except tk.TclError:
            self._after_id = None

    def _update_badge(self, stats: dict) -> None:
        state = stats.get("state", "idle")
        mapping = {
            "idle": (" 空闲 ", PANEL_HI, FG_DIM),
            "starting": (" 启动中 ", "#3a3320", ACCENT),
            "running": (" 采集中 ", "#1e3a26", GREEN),
            "stopping": (" 收尾中 ", "#3a3320", ACCENT),
            "stopped": (" 已停止 ", PANEL_HI, FG_DIM),
            "error": (" 出错 ", "#3a2326", RED),
        }
        text, bg, fg = mapping.get(state, (" 空闲 ", PANEL_HI, FG_DIM))
        if self.service.running and stats.get("frames", 0) and \
                stats.get("telemetry_age", 0) > 2.0:
            text, bg, fg = (" 等待遥测 ", "#3a3320", ACCENT)
        self.badge.configure(text=text, bg=bg, fg=fg)

    def _update_stats(self, stats: dict) -> None:
        rows = self.capture_rows
        rows["state"].set(stats.get("state_label", "-"))
        rows["session"].set(stats.get("session") or "-")
        rows["frames"].set(f"{stats.get('frames', 0):,}")
        rows["record_fps"].set(f"{stats.get('record_fps', 0):.1f}")
        rows["capture_fps"].set(f"{stats.get('capture_fps', 0):.1f}"
                                if stats.get("capture_captured") else "-")
        rows["images"].set(f"{stats.get('images_saved', 0):,}")
        rows["dropped"].set(f"{stats.get('image_queue_dropped', 0)} / "
                            f"{stats.get('capture_errors', 0)}")
        if stats.get("source_width"):
            rows["source"].set(f"{stats['source_width']}x{stats['source_height']}")
        else:
            rows["source"].set("-")
        rows["elapsed"].set(f"{stats.get('elapsed', 0):.0f} s")

        tele = self.telemetry_rows
        speed = stats.get("speed", 0.0)
        tele["speed"].set(f"{speed:.1f} m/s")
        tele["steer"].set(f"{stats.get('steer', 0.0):+.2f}")
        tele["throttle"].set(f"{stats.get('accel', 0.0):.2f}")
        tele["brake"].set(f"{stats.get('brake', 0.0):.2f}")
        tele["gear"].set(str(stats.get("gear", 0)))
        tele["rpm"].set(f"{stats.get('rpm', 0.0):.0f}")
        tele["norm_line"].set(f"{stats.get('norm_line', 0.0):+.2f}")
        tele["lap"].set(str(stats.get("lap", 0)))
        tele_age = stats.get("telemetry_age", -1)
        tele["telem_age"].set(f"{tele_age * 1000:.0f} ms" if tele_age >= 0 else "-")
        frame_age = stats.get("frame_age", -1)
        tele["frame_age"].set(f"{frame_age * 1000:.0f} ms" if frame_age >= 0 else "-")

        if self.service.running or self.service.preview_on:
            self.speed_label.configure(text=f"{speed * 3.6:.0f}")
            self.ms_label.configure(text=f"{speed:.1f} m/s")
            self.throttle_bar.set(stats.get("accel", 0.0))
            self.brake_bar.set(stats.get("brake", 0.0))
            self.steer_bar.set(stats.get("steer", 0.0))

    def _update_buttons(self) -> None:
        running = self.service.running
        self.start_btn.configure(state="disabled" if running else "normal")
        self.stop_btn.configure(state="normal" if running else "disabled")
        self.preview_btn.configure(state="disabled" if running else "normal")

    # ------------------------------------------------------------ 动作

    def _collect_settings(self) -> dict:
        cfg = dict(self.cfg)
        cfg["driver"] = self.driver_var.get()
        cfg["output_dir"] = self.outdir_var.get().strip() or "data/dataset"
        cfg["save_images"] = bool(self.saveimg_var.get())
        try:
            cfg["target_fps"] = int(self.fps_var.get())
        except Exception:
            cfg["target_fps"] = 60
        return cfg

    def _save_settings(self) -> None:
        cfg = self._collect_settings()
        self.cfg.update(cfg)
        self.service.update_config(cfg)
        try:
            path = save_config(self.cfg, self.config_file or None)
            self._log(f"[配置] 已保存到 {path}")
        except Exception as exc:
            self._log(f"[错误] 保存配置失败: {exc}")

    def _on_start(self) -> None:
        if self.service.running:
            return

        cfg = self._collect_settings()
        self.cfg.update(cfg)
        self.service.update_config(cfg)

        win = self._selected_window()
        if win is None:
            if not messagebox.askyesno(
                    "没有找到游戏窗口",
                    "没有识别到极限竞速系列窗口。\n\n"
                    "继续的话只会记录遥测数据，没有图像，训练时无法使用。\n\n"
                    "仍要继续吗？"):
                return
            window_title, window_hwnd = "", 0
        else:
            window_title, window_hwnd = win["title"], win["hwnd"]
            if win.get("minimized"):
                messagebox.showwarning(
                    "窗口已最小化",
                    "游戏窗口处于最小化状态，捕获不到画面。\n"
                    "请先把游戏窗口还原（建议用无边框窗口模式）。")

        ok, message = self.service.start_recording(
            session_name=self.session_var.get().strip(),
            window_title=window_title, window_hwnd=window_hwnd)
        if not ok:
            self._log(f"[错误] 启动失败: {message}")
            messagebox.showerror("启动失败", message)
            self._update_buttons()
            return
        self.session_var.set(message)
        self._log(f"[开始] 会话 {message} 采集中，驾驶即可自动记录。")
        self._update_buttons()

    def _on_stop(self) -> None:
        if not self.service.running:
            return
        self.stop_btn.configure(state="disabled")
        self._log("[停止] 正在保存数据 ...")

        def worker():
            summary = self.service.stop_recording()
            self.after(0, lambda: self._after_stop(summary))

        threading.Thread(target=worker, daemon=True, name="fh-stop").start()

    def _after_stop(self, summary: dict) -> None:
        self._update_buttons()
        self._refresh_dataset_card()
        self._draw_placeholder()
        self.preview_btn.configure(text="预览画面")
        self.speed_label.configure(text="0")
        self.ms_label.configure(text="0.0 m/s")
        self.throttle_bar.set(0)
        self.brake_bar.set(0)
        self.steer_bar.set(0)
        messagebox.showinfo(
            "采集完成",
            f"会话: {summary.get('session', '-')}\n"
            f"记录帧数: {summary.get('frames', 0):,}\n"
            f"保存图片: {summary.get('images_saved', 0):,}\n"
            f"写入 index.csv: {summary.get('merged_rows', 0):,} 行\n"
            f"平均帧率: {summary.get('average_fps', 0):.1f} FPS\n\n"
            f"输出目录:\n{summary.get('output_dir', '-')}")

    def _on_doctor(self) -> None:
        if self._doctor_running:
            return
        self._doctor_running = True
        self._log("[诊断] 开始环境自检（含 3 秒捕获实测）...")

        def worker():
            try:
                report, fail = self.service.doctor_text(deep=True)
            except Exception as exc:
                report = f"自检过程出错: {exc}"
                fail = 1
            self.after(0, lambda: self._after_doctor(report, fail))

        threading.Thread(target=worker, daemon=True, name="fh-doctor").start()

    def _after_doctor(self, report: str, fail: int) -> None:
        self._doctor_running = False
        for line in report.splitlines():
            self._log(line)
        if fail:
            messagebox.showwarning("自检发现失败项",
                                   f"有 {fail} 项失败，详见下方日志。\n"
                                   "请先解决后再开始采集。")
        else:
            messagebox.showinfo("自检通过", "所有检查通过，可以开始采集。")

    # ------------------------------------------------------------ 关闭

    def _on_close(self) -> None:
        if self.service.running:
            if not messagebox.askyesno(
                    "正在采集",
                    "正在采集数据。\n\n关闭前会先停止采集并保存已录制的数据。\n"
                    "确定要关闭吗？"):
                return
        self._closing = True
        self._closed = True
        # 先取消排队的刷新回调，再销毁窗口
        if self._after_id is not None:
            try:
                self.after_cancel(self._after_id)
            except Exception:
                pass
            self._after_id = None
        try:
            if self.web is not None:
                self.web.stop()
                self.web = None
        except Exception:
            pass
        try:
            if self.service.running:
                summary = self.service.stop_recording()
                self._log(f"[完成] 已保存 {summary.get('frames', 0):,} 帧 "
                          f"/ {summary.get('images_saved', 0):,} 张图")
        except Exception:
            pass
        try:
            self.service.shutdown()
        except Exception:
            pass
        self.destroy()

    def destroy(self):
        # 兜底：任何路径销毁窗口都置位，杜绝残留回调
        self._closed = True
        try:
            super().destroy()
        except Exception:
            pass


def run_gui(cfg: dict, config_path: str = "") -> int:
    _enable_dpi_awareness()
    try:
        app = CollectorApp(cfg, config_path)
    except Exception as exc:
        print(f"[错误] 图形界面启动失败: {exc}")
        return 2
    app.mainloop()
    return 0
