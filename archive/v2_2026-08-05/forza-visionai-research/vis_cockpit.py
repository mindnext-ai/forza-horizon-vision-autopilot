#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""驾驶舱多窗口可视化 (非 HTML, tkinter 原生多窗口)。
窗口:
  1. 驾驶舱: 速度表 / 方向盘 / 油门刹车踏板 / 状态条
  2. 路径预测: 候选路径 + 引导线 + 未来线预测 + 下一帧位置 + 下一步动作
  3. 时序曲线: 转向 / 油门 / 速度 滚动曲线 (最近 8 秒)
数据源: drive.py --broadcast 的 SSE (默认 http://127.0.0.1:8777/api/stream)
用法:   python vis_cockpit.py [--url http://127.0.0.1:8777/api/stream]
"""
import argparse
import atexit
import json
import math
import os
import subprocess
import sys
import threading
import time
import urllib.request
import tkinter as tk
from collections import deque

# ---------------- 配色: 石墨 + 暖色, 不用蓝紫 ----------------
BG = "#17191d"
PANEL = "#202329"
BORDER = "#2e323a"
TXT = "#f2efe9"
DIM = "#9aa0a8"
AMBER = "#f5a623"
ORANGE = "#e07b39"
GREEN = "#4caf6e"
RED = "#e5534b"
SLATE = "#7d8791"
GRID = "#2a2e34"
FONT = ("Microsoft YaHei UI", 10)
FONT_S = ("Microsoft YaHei UI", 9)
FONT_B = ("Microsoft YaHei UI", 12, "bold")
FONT_T = ("Microsoft YaHei UI", 16, "bold")
FONT_XL = ("Segoe UI", 30, "bold")
NUM = ("Consolas", 12, "bold")


def hex_c(rgb):
    return "#%02x%02x%02x" % tuple(int(c) for c in rgb)


def lerp(a, b, t):
    return tuple(a[i] + (b[i] - a[i]) * t for i in range(3))


def prob_color(t):
    t = max(0.0, min(1.0, t))
    if t < 0.5:
        c = lerp((92, 83, 70), (245, 166, 35), t / 0.5)
    else:
        c = lerp((245, 166, 35), (229, 83, 75), (t - 0.5) / 0.5)
    return hex_c(c)


def safety_color(name):
    n = str(name).upper()
    if "EMERG" in n or "CRIT" in n or "DANGER" in n:
        return RED
    if "WARN" in n or "CAUTION" in n:
        return AMBER
    return GREEN


def _pid_alive(pid):
    try:
        r = subprocess.run(["tasklist", "/fi", f"PID eq {pid}"],
                           capture_output=True, text=True, timeout=10)
        return f"{pid}" in r.stdout and "No tasks" not in r.stdout
    except Exception:
        return False


LOCK_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "..", "data", "vis_cockpit.lock")


def acquire_lock():
    """单实例锁: 已有存活实例时拒绝启动, 防止重复弹窗。"""
    if os.path.exists(LOCK_PATH):
        try:
            old_pid = int(open(LOCK_PATH, encoding="utf-8").read().strip())
            if _pid_alive(old_pid):
                print("[vis] 已有可视化实例在运行, 本实例自动退出 (防止重复弹窗)")
                return False
        except Exception:
            pass
    try:
        with open(LOCK_PATH, "w", encoding="utf-8") as f:
            f.write(str(os.getpid()))
        return True
    except Exception:
        return True


def release_lock():
    try:
        if os.path.exists(LOCK_PATH):
            with open(LOCK_PATH, encoding="utf-8") as f:
                if f.read().strip() == str(os.getpid()):
                    os.remove(LOCK_PATH)
    except Exception:
        pass


class SSEClient(threading.Thread):
    def __init__(self, url):
        super().__init__(daemon=True)
        self.url = url
        self.latest = {}
        self.alive = False

    def run(self):
        while True:
            try:
                with urllib.request.urlopen(self.url, timeout=5) as r:
                    self.alive = True
                    for raw in r:
                        line = raw.decode("utf-8", "replace").strip()
                        if line.startswith("data: "):
                            try:
                                self.latest = json.loads(line[6:])
                            except Exception:
                                pass
            except Exception:
                self.alive = False
            time.sleep(1.0)


class CockpitApp:
    def __init__(self, url):
        self.client = SSEClient(url)
        self.client.start()
        self.samples = {k: deque(maxlen=400) for k in ("steer", "throttle", "speed")}
        self._last_ts = None

        self.root = tk.Tk()
        self.root.title("Cockpit - 驾驶舱 (实时智驾)")
        self.root.configure(bg=BG)
        sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
        cw, ch = min(760, max(480, sw - 12)), min(640, max(420, sh - 12))
        pw, ph = min(980, max(520, sw - cw - 12)), ch
        tw, th = min(980, max(520, sw - cw - 12)), min(360, max(200, sh - ph - 12))
        self.root.geometry(f"{cw}x{ch}+0+0")
        self.cv = tk.Canvas(self.root, width=760, height=640, bg=BG, highlightthickness=0)
        self.cv.pack()

        self.win_path = tk.Toplevel(self.root)
        self.win_path.title("Path - 路径预测 (引导线/下一帧)")
        self.win_path.configure(bg=BG)
        self.win_path.geometry(f"{pw}x{ph}+{cw}+0")
        self.cv_path = tk.Canvas(self.win_path, width=980, height=640, bg=BG, highlightthickness=0)
        self.cv_path.pack()

        self.win_tl = tk.Toplevel(self.root)
        self.win_tl.title("Timeline - 时序曲线 (最近 8 秒)")
        self.win_tl.configure(bg=BG)
        self.win_tl.geometry(f"{tw}x{th}+{cw}+{ph}")
        self.cv_tl = tk.Canvas(self.win_tl, width=980, height=360, bg=BG, highlightthickness=0)
        self.cv_tl.pack()

        for w in (self.root, self.win_path, self.win_tl):
            w.protocol("WM_DELETE_WINDOW", self._quit)
        self.root.after(50, self._tick)

    def _quit(self):
        self.root.destroy()

    # ================= 窗口 1: 驾驶舱 =================
    def _draw_cockpit(self, snap):
        c = self.cv
        c.delete("all")
        W, H = 760, 640
        tele = snap.get("telemetry", {}) or {}
        pl = snap.get("pipeline", {}) or {}
        paths = snap.get("paths", {}) or {}
        acts = paths.get("actions", {}) or {}
        model = snap.get("model", {}) or {}

        speed = float(acts.get("speed", tele.get("speed", 0.0)))
        steer = float(acts.get("steer", 0.0))
        throttle = float(acts.get("throttle", 0.0))
        brake = float(acts.get("brake", 0.0))
        gear = tele.get("gear", 0)
        lap = tele.get("lap", 0)
        safety = pl.get("safety_level", "NORMAL")
        cmd = paths.get("command", "follow the racing line")
        norm_line = float(tele.get("norm_line", 0.0))
        latency = float(pl.get("latency_ms", 0.0))
        gpu = float(snap.get("gpu_util", 0.0))

        # 顶栏
        c.create_rectangle(0, 0, W, 56, fill=PANEL, outline="")
        c.create_text(16, 16, anchor="nw", text="实时智驾", fill=TXT, font=FONT_B)
        c.create_text(16, 38, anchor="nw", text=f"指令: {cmd}", fill=AMBER, font=FONT_S)
        ai = "AI 接管中" if acts else "等待接管"
        c.create_text(W - 16, 16, anchor="ne", text=ai, fill=GREEN if acts else DIM, font=FONT_B)
        c.create_text(W - 16, 38, anchor="ne", text=f"安全: {safety}", fill=safety_color(safety), font=FONT_S)
        if not self.client.alive:
            c.create_text(W // 2, 28, text="⚠ 未连接 drive.py 数据流", fill=RED, font=FONT_B)

        # 速度表
        cx, cy, R = 210, 300, 130
        c.create_oval(cx - R, cy - R, cx + R, cy + R, outline=BORDER, width=3)
        c.create_oval(cx - R + 14, cy - R + 14, cx + R - 14, cy + R - 14, outline=BORDER, width=1)
        for v in range(0, 81, 10):
            ang = math.radians(180 + 180 * v / 80.0)
            x1, y1 = cx + (R - 16) * math.cos(ang), cy + (R - 16) * math.sin(ang)
            x2, y2 = cx + (R - 26) * math.cos(ang), cy + (R - 26) * math.sin(ang)
            c.create_line(x1, y1, x2, y2, fill=DIM, width=2)
        ang = math.radians(180 + 180 * min(speed / 80.0, 1.0))
        nx = cx + (R - 46) * math.cos(ang)
        ny = cy + (R - 46) * math.sin(ang)
        c.create_line(cx, cy, nx, ny, fill=AMBER, width=5)
        c.create_oval(cx - 8, cy - 8, cx + 8, cy + 8, fill=AMBER, outline="")
        c.create_text(cx, cy + 40, text=f"{speed * 3.6:5.0f}", fill=TXT, font=FONT_XL)
        c.create_text(cx, cy + 76, text=f"{speed:5.1f} m/s", fill=DIM, font=NUM)
        c.create_text(cx, cy - R - 26, text="速度", fill=DIM, font=FONT_B)

        # 挡位/圈数
        c.create_text(60, 460, anchor="w", text=f"挡位  {gear}", fill=TXT, font=FONT_B)
        c.create_text(60, 486, anchor="w", text=f"圈数  {lap}", fill=TXT, font=FONT_B)
        c.create_text(60, 512, anchor="w", text=f"引导线偏移 {norm_line:+.2f}", fill=AMBER, font=FONT_B)
        c.create_text(60, 538, anchor="w", text=f"管线延迟 {latency:5.1f} ms", fill=DIM, font=FONT_S)
        c.create_text(60, 558, anchor="w", text=f"GPU {gpu:3.0f}%   连接 {'正常' if self.client.alive else '断开'}", fill=DIM, font=FONT_S)

        # 方向盘
        wcx, wcy, wr = 560, 270, 92
        angle = -float(steer) * math.radians(110)  # 负号: 左转时方向盘逆时针
        c.create_oval(wcx - wr - 10, wcy - wr - 10, wcx + wr + 10, wcy + wr + 10, outline=BORDER, width=2)
        c.create_oval(wcx - wr, wcy - wr, wcx + wr, wcy + wr, outline=TXT, width=14)
        c.create_oval(wcx - wr + 22, wcy - wr + 22, wcx + wr - 22, wcy + wr - 22, outline=BORDER, width=2)
        for spoke in (0, 120, 240):
            a = angle + math.radians(spoke)
            x1 = wcx + 22 * math.cos(a)
            y1 = wcy + 22 * math.sin(a)
            x2 = wcx + (wr - 8) * math.cos(a)
            y2 = wcy + (wr - 8) * math.sin(a)
            c.create_line(x1, y1, x2, y2, fill=TXT, width=10)
        c.create_oval(wcx - 16, wcy - 16, wcx + 16, wcy + 16, fill=AMBER, outline="")
        c.create_text(wcx, wcy + 130, text=f"转向 {steer:+.2f}", fill=AMBER, font=FONT_T)
        c.create_text(wcx, wcy - wr - 34, text="方向盘", fill=DIM, font=FONT_B)

        # 踏板
        for i, (label, val, color, x) in enumerate([("油门", throttle, GREEN, 500), ("刹车", brake, RED, 640)]):
            pw, ph, py0 = 92, 150, 440
            fill_h = max(0.0, min(1.0, val)) * (ph - 10)
            c.create_rectangle(x, py0, x + pw, py0 + ph, outline=BORDER, width=3, fill=PANEL)
            c.create_rectangle(x + 5, py0 + ph - 5 - fill_h, x + pw - 5, py0 + ph - 5,
                               fill=color, outline="")
            c.create_text(x + pw // 2, py0 + ph + 22, text=label, fill=TXT, font=FONT_B)
            c.create_text(x + pw // 2, py0 + ph + 44, text=f"{val:.2f}", fill=color, font=NUM)
        c.create_text(566, 412, text="踏板幅度 (0~1)", fill=DIM, font=FONT_S)

        # 模型下一帧预测 (右侧小面板)
        raw_s = float(model.get("raw_steer", 0.0))
        raw_t = float(model.get("raw_throttle", 0.0))
        line_off = model.get("line_offset", [0.0, 0.0, 0.0])
        c.create_rectangle(430, 20, W - 16, 56, outline=BORDER, width=1, fill=PANEL)
        c.create_text(438, 30, anchor="nw", text=f"模型预测  转向 {raw_s:+.2f}  油门 {raw_t:+.2f}", fill=ORANGE, font=FONT_S)
        c.create_text(438, 46, anchor="nw",
                      text=f"未来线 0/0.5/1.0s: {line_off[0]:+.2f} / {line_off[1]:+.2f} / {line_off[2]:+.2f}" if len(line_off) >= 3 else "",
                      fill=DIM, font=FONT_S)

    # ================= 窗口 2: 路径预测 =================
    def _draw_path(self, snap):
        c = self.cv_path
        c.delete("all")
        W, H = 980, 640
        tele = snap.get("telemetry", {}) or {}
        model = snap.get("model", {}) or {}
        paths = snap.get("paths", {}) or {}
        acts = paths.get("actions", {}) or {}
        data = paths.get("paths") or []
        probs = paths.get("probs") or []
        chosen = int(paths.get("chosen", -1))
        cmd = paths.get("command", "")

        cx, base_y = 330, 540
        scale = 5.5
        c.create_rectangle(0, 0, W, H, fill=BG, outline="")
        c.create_line(30, base_y, 620, base_y, fill=GRID, width=2)
        c.create_line(cx, 20, cx, base_y, fill=GRID, width=1)
        c.create_text(16, 14, anchor="nw", text="路径预测", fill=TXT, font=FONT_B)
        c.create_text(16, 40, anchor="nw", text=f"指令: {cmd}  候选 {len(data)} 条", fill=DIM, font=FONT_S)

        if data:
            p_max = max(probs) if probs else 1.0
            for i, path in enumerate(data):
                if i == chosen:
                    continue
                p = probs[i] if i < len(probs) else 0.0
                color = prob_color(p / max(p_max, 1e-9))
                pts = [(cx + lat * scale, base_y - fwd * scale) for lat, fwd in path]
                if len(pts) >= 2:
                    flat = [v for pt in pts for v in pt]
                    c.create_line(*flat, fill=color, width=2)
                lx, ly = pts[-1]
                c.create_text(min(max(lx, 45), 590), max(ly - 8, 18), text=f"{p:.0f}%", fill=color, font=FONT_S)
            if 0 <= chosen < len(data):
                pts = [(cx + lat * scale, base_y - fwd * scale) for lat, fwd in data[chosen]]
                if len(pts) >= 2:
                    flat = [v for pt in pts for v in pt]
                    c.create_line(*flat, fill=GREEN, width=4, smooth=True)
                p = probs[chosen] if chosen < len(probs) else 0.0
                lx, ly = pts[-1]
                c.create_text(min(max(lx, 70), 580), max(ly - 16, 12), text=f"已选 {p:.0f}%", fill=GREEN, font=FONT_B)
                # 下一帧位置: 沿已选路径前进 speed/30 米
                speed = float(acts.get("speed", tele.get("speed", 0.0)))
                target = max(1.0, speed / 30.0)
                px, py = pts[0]
                for lat, fwd in data[chosen]:
                    xx, yy = cx + lat * scale, base_y - fwd * scale
                    if fwd >= target:
                        px, py = xx, yy
                        break
                c.create_oval(px - 7, py - 7, px + 7, py + 7, fill=ORANGE, outline=TXT, width=2)
                c.create_text(px + 14, py - 14, text="下一帧", fill=ORANGE, font=FONT_B)

            # 引导线 (遥测 norm_line) + 未来线预测
            norm_line = float(tele.get("norm_line", 0.0))
            for fwd in (5, 10, 15, 20):
                xx = cx + norm_line * 8.0 * scale
                yy = base_y - fwd * scale
                c.create_oval(xx - 4, yy - 4, xx + 4, yy + 4, fill=AMBER, outline="")
            line_off = model.get("line_offset", [])
            if len(line_off) >= 3:
                speed = float(acts.get("speed", tele.get("speed", 0.0)))
                for k, off in enumerate(line_off):
                    fwd = min(85.0, speed * (0.0 if k == 0 else (0.5 if k == 1 else 1.0)))
                    xx = cx + float(off) * 8.0 * scale
                    yy = base_y - fwd * scale
                    c.create_rectangle(xx - 5, yy - 5, xx + 5, yy + 5, fill=ORANGE, outline=TXT, width=1)
                c.create_text(16, 64, anchor="nw", text=f"● 引导线(遥测)   ■ 未来线预测 0/0.5/1.0s", fill=DIM, font=FONT_S)

        c.create_polygon(cx, base_y - 10, cx - 11, base_y + 4, cx + 11, base_y + 4, fill=TXT, outline="")

        # 右侧: 下一步动作面板
        px0 = 660
        c.create_rectangle(px0 - 20, 80, W - 16, 560, outline=BORDER, width=2, fill=PANEL)
        c.create_text(px0 + 130, 100, text="下一步动作", fill=TXT, font=FONT_B)
        items = [
            ("转向", float(acts.get("steer", 0.0)), -1.0, 1.0, AMBER, 120),
            ("油门", float(acts.get("throttle", 0.0)), 0.0, 1.0, GREEN, 175),
            ("刹车", float(acts.get("brake", 0.0)), 0.0, 1.0, RED, 230),
        ]
        for name, val, vmin, vmax, color, y in items:
            c.create_text(px0, y, anchor="w", text=name, fill=TXT, font=FONT)
            x0, x1 = px0 + 60, W - 40
            c.create_rectangle(x0, y - 10, x1, y + 10, outline=BORDER, width=2)
            norm = max(0.0, min(1.0, (val - vmin) / (vmax - vmin)))
            if vmin < 0:
                mid = (x0 + x1) / 2
                if val >= 0:
                    c.create_rectangle(mid, y - 10, mid + norm * (x1 - mid), y + 10, fill=color, outline="")
                else:
                    c.create_rectangle(mid - norm * (mid - x0), y - 10, mid, y + 10, fill=color, outline="")
                c.create_line(mid, y - 10, mid, y + 10, fill=DIM)
            else:
                c.create_rectangle(x0, y - 10, x0 + norm * (x1 - x0), y + 10, fill=color, outline="")
            c.create_text(W - 16, y, anchor="e", text=f"{val:+.2f}", fill=color, font=NUM)

        speed = float(acts.get("speed", tele.get("speed", 0.0)))
        c.create_text(px0 + 130, 300, text=f"{speed:5.1f}", fill=TXT, font=("Segoe UI", 26, "bold"))
        c.create_text(px0 + 130, 334, text="m/s", fill=DIM, font=FONT)
        safety = snap.get("pipeline", {}).get("safety_level", "NORMAL")
        c.create_text(px0 + 130, 380, text=f"安全等级: {safety}", fill=safety_color(safety), font=FONT_B)
        if not self.client.alive:
            c.create_text(px0 + 130, 520, text="⚠ 未连接", fill=RED, font=FONT_B)

    # ================= 窗口 3: 时序曲线 =================
    def _draw_timeline(self, snap):
        c = self.cv_tl
        c.delete("all")
        W, H = 980, 360
        c.create_text(16, 12, anchor="nw", text="时序曲线 (最近 8 秒)", fill=TXT, font=FONT_B)
        paths = snap.get("paths", {}) or {}
        acts = paths.get("actions", {}) or {}
        tele = snap.get("telemetry", {}) or {}
        if acts:
            self.samples["steer"].append(float(acts.get("steer", 0.0)))
            self.samples["throttle"].append(float(acts.get("throttle", 0.0)))
            self.samples["speed"].append(float(acts.get("speed", tele.get("speed", 0.0))))
        rows = [
            ("转向", "steer", AMBER, -1.0, 1.0, 60),
            ("油门", "throttle", GREEN, 0.0, 1.0, 155),
            ("速度", "speed", TXT, 0.0, 80.0, 250),
        ]
        for name, key, color, vmin, vmax, y in rows:
            c.create_text(16, y - 26, anchor="w", text=name, fill=color, font=FONT_B)
            x0, x1 = 70, W - 20
            c.create_rectangle(x0, y - 18, x1, y + 18, outline=BORDER, width=1)
            c.create_line(x0, y, x1, y, fill=GRID)
            data = list(self.samples[key])
            if len(data) >= 2:
                n = len(data)
                step = (x1 - x0) / (n - 1)
                pts = []
                for i, v in enumerate(data):
                    px = x1 - (n - 1 - i) * step
                    norm = (v - vmin) / (vmax - vmin)
                    py = y + 18 - max(0.0, min(1.0, norm)) * 36
                    pts.append((px, py))
                flat = [p for pt in pts for p in pt]
                c.create_line(*flat, fill=color, width=2)
            cur = data[-1] if data else 0.0
            c.create_text(W - 20, y - 40, anchor="ne", text=f"{cur:+.2f}", fill=color, font=NUM)

    # ================= 主循环 =================
    def _tick(self):
        snap = self.client.latest
        self._draw_cockpit(snap)
        self._draw_path(snap)
        self._draw_timeline(snap)
        self.root.after(50, self._tick)

    def run(self):
        self.root.mainloop()


def main():
    if not acquire_lock():
        sys.exit(0)
    atexit.register(release_lock)
    p = argparse.ArgumentParser(description="驾驶舱多窗口可视化")
    p.add_argument("--url", default="http://127.0.0.1:8777/api/stream")
    args = p.parse_args()
    try:
        CockpitApp(args.url).run()
    finally:
        release_lock()


if __name__ == "__main__":
    main()
