#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""VLA 多窗口可视化 (理想 VLA 风格)。
订阅 drive.py --broadcast 的 SSE 数据流, 开启多个窗口:
  1. 路径候选: 多条候选轨迹 + 置信度百分比, 高亮实际选择路径
  2. 下一步动作: 转向/油门/刹车/速度/安全等级/指令
  3. 实时状态: 遥测明细

用法:
    python vis_vla.py [--url http://127.0.0.1:8777/api/stream]
"""
import argparse
import json
import threading
import time
import urllib.request
import tkinter as tk

LOW = (70, 110, 160)
MID = (255, 170, 60)
HIGH = (255, 70, 80)
GREEN = "#2ed573"
BG = "#10141c"
FG = "#e8ecf2"
DIM = "#8a93a6"
FONT = ("Microsoft YaHei UI", 10)
FONT_B = ("Microsoft YaHei UI", 12, "bold")
FONT_T = ("Microsoft YaHei UI", 14, "bold")


def lerp(a, b, t):
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


def prob_color(t):
    t = max(0.0, min(1.0, t))
    if t < 0.5:
        c = lerp(LOW, MID, t / 0.5)
    else:
        c = lerp(MID, HIGH, (t - 0.5) / 0.5)
    return "#%02x%02x%02x" % c


def parse_safety(name):
    n = str(name).upper()
    if "EMERG" in n or "CRIT" in n or "DANGER" in n:
        return "#ff4757"
    if "WARN" in n or "CAUTION" in n:
        return "#ff9f43"
    return "#2ed573"


class SSEClient(threading.Thread):
    """后台线程订阅 SSE, 保存最新快照。"""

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


class VLAVisApp:
    def __init__(self, url):
        self.client = SSEClient(url)
        self.client.start()

        self.root = tk.Tk()
        self.root.title("VLA 可视化 - 路径候选")
        self.root.configure(bg=BG)
        self.root.geometry("980x600+0+0")

        self.canvas_path = tk.Canvas(self.root, width=980, height=600, bg=BG,
                                     highlightthickness=0)
        self.canvas_path.pack(fill="both", expand=True)

        self.win_act = tk.Toplevel(self.root)
        self.win_act.title("VLA 可视化 - 下一步动作")
        self.win_act.configure(bg=BG)
        self.win_act.geometry("560x460+1000+0")
        self.canvas_act = tk.Canvas(self.win_act, width=560, height=460, bg=BG,
                                    highlightthickness=0)
        self.canvas_act.pack(fill="both", expand=True)

        self.win_st = tk.Toplevel(self.root)
        self.win_st.title("VLA 可视化 - 实时状态")
        self.win_st.configure(bg=BG)
        self.win_st.geometry("480x420+1000+480")
        self.txt_st = tk.Text(self.win_st, bg=BG, fg=FG, font=("Consolas", 10),
                              relief="flat", padx=12, pady=10, wrap="word")
        self.txt_st.pack(fill="both", expand=True)

        self.root.protocol("WM_DELETE_WINDOW", self._quit)
        self.win_act.protocol("WM_DELETE_WINDOW", self._quit)
        self.win_st.protocol("WM_DELETE_WINDOW", self._quit)

        self.root.after(66, self._tick)

    def _quit(self):
        self.root.destroy()

    # ---------------- 窗口 1: 路径候选 ----------------
    def _draw_paths(self, data):
        c = self.canvas_path
        c.delete("all")
        W, H = int(c["width"]), int(c["height"])
        cx, base_y = W // 2, H - 40
        scale = 5.5
        c.create_line(30, base_y, W - 30, base_y, fill="#222a36", width=2)
        c.create_line(cx, 20, cx, base_y, fill="#222a36", width=1)
        if not data or not data.get("paths"):
            c.create_text(cx, H // 2, text="等待候选路径数据... (drive.py 需 --broadcast)",
                          fill=DIM, font=FONT_B)
            return
        paths = data["paths"]
        probs = data.get("probs") or []
        chosen = int(data.get("chosen", -1))
        n = len(paths)
        p_max = max(probs) if probs else 1.0
        for i, path in enumerate(paths):
            if i == chosen:
                continue
            p = probs[i] if i < len(probs) else 0.0
            color = prob_color(p / max(p_max, 1e-9))
            pts = [(cx + lat * scale, base_y - fwd * scale) for lat, fwd in path]
            if len(pts) >= 2:
                flat = [v for pt in pts for v in pt]
                c.create_line(*flat, fill=color, width=2)
            lx, ly = pts[-1]
            c.create_text(min(max(lx, 45), W - 45), max(ly - 8, 18),
                          text=f"{p:.0f}%", fill=color, font=("Segoe UI", 9))
        if 0 <= chosen < len(paths):
            pts = [(cx + lat * scale, base_y - fwd * scale) for lat, fwd in paths[chosen]]
            if len(pts) >= 2:
                flat = [v for pt in pts for v in pt]
                c.create_line(*flat, fill=GREEN, width=4, smooth=True)
            p = probs[chosen] if chosen < len(probs) else 0.0
            lx, ly = pts[-1]
            c.create_text(min(max(lx, 70), W - 70), max(ly - 16, 12),
                          text=f"已选 {p:.0f}%", fill=GREEN, font=FONT_B)
        c.create_polygon(cx, base_y - 10, cx - 11, base_y + 4, cx + 11, base_y + 4,
                         fill="#4ea8ff", outline="")
        cmd = data.get("command", "")
        c.create_text(12, 12, anchor="nw",
                      text=f"VLA 路径候选 · {n} 条 · {cmd}", fill=FG, font=FONT_B)
        c.create_text(12, 40, anchor="nw",
                      text="横轴=横向偏移(m)  纵轴=前方距离(m)  绿线=当前实际选择",
                      fill=DIM, font=("Microsoft YaHei UI", 9))

    # ---------------- 窗口 2: 下一步动作 ----------------
    def _draw_actions(self, snap):
        c = self.canvas_act
        c.delete("all")
        W, H = int(c["width"]), int(c["height"])
        tele = snap.get("telemetry", {}) or {}
        pl = snap.get("pipeline", {}) or {}
        paths = snap.get("paths", {}) or {}
        acts = paths.get("actions", {}) or {}
        speed = acts.get("speed", tele.get("speed", 0.0))
        steer = float(acts.get("steer", 0.0))
        throttle = float(acts.get("throttle", 0.0))
        brake = float(acts.get("brake", 0.0))
        safety = pl.get("safety_level", "NORMAL")
        cmd = paths.get("command", "follow the racing line")

        c.create_text(W // 2, 24, text="下一步动作 (Next Actions)", fill=FG, font=FONT_T)
        c.create_text(W // 2, 50, text=f"指令: {cmd}", fill="#4ea8ff", font=FONT_B)

        # 转向条
        c.create_text(70, 100, anchor="e", text="转向", fill=FG, font=FONT)
        x0, x1, cy = 90, 470, 100
        c.create_rectangle(x0, cy - 14, x1, cy + 14, outline="#222a36", width=2)
        c.create_line((x0 + x1) / 2, cy - 14, (x0 + x1) / 2, cy + 14, fill="#4a5568")
        mx = (x0 + x1) / 2 + steer * (x1 - x0) / 2
        c.create_rectangle(mx - 5, cy - 20, mx + 5, cy + 20, fill="#4ea8ff", outline="")
        c.create_text(x0, cy + 30, text="-1", fill=DIM, font=("Consolas", 9))
        c.create_text((x0 + x1) / 2, cy + 30, text="0", fill=DIM, font=("Consolas", 9))
        c.create_text(x1, cy + 30, text="+1", fill=DIM, font=("Consolas", 9))
        c.create_text(W - 20, cy, anchor="e", text=f"{steer:+.2f}", fill="#4ea8ff", font=FONT_B)

        # 油门
        c.create_text(70, 170, anchor="e", text="油门", fill=FG, font=FONT)
        cy = 170
        c.create_rectangle(x0, cy - 12, x1, cy + 12, outline="#222a36", width=2)
        c.create_rectangle(x0, cy - 12, x0 + throttle * (x1 - x0), cy + 12,
                           fill="#2ed573", outline="")
        c.create_text(W - 20, cy, anchor="e", text=f"{throttle:.2f}", fill=GREEN, font=FONT_B)

        # 刹车
        c.create_text(70, 230, anchor="e", text="刹车", fill=FG, font=FONT)
        cy = 230
        c.create_rectangle(x0, cy - 12, x1, cy + 12, outline="#222a36", width=2)
        c.create_rectangle(x0, cy - 12, x0 + brake * (x1 - x0), cy + 12,
                           fill="#ff4757", outline="")
        c.create_text(W - 20, cy, anchor="e", text=f"{brake:.2f}", fill="#ff4757", font=FONT_B)

        # 速度
        c.create_text(W // 2, 300, text=f"{speed:5.1f} m/s", fill="#feca57", font=("Consolas", 22, "bold"))
        c.create_text(W // 2, 328, text=f"{speed * 3.6:5.1f} km/h", fill=DIM, font=("Consolas", 12))
        c.create_rectangle(120, 348, 440, 360, outline="#222a36", width=2)
        c.create_rectangle(120, 348, 120 + min(1.0, speed / 80.0) * 320, 360, fill="#feca57", outline="")

        # 安全等级
        c.create_text(W // 2, 400, text=f"安全等级: {safety}", fill=parse_safety(safety), font=FONT_B)

        if not self.client.alive:
            c.create_text(W // 2, H - 30, text="(未连接 drive.py 数据流)", fill="#ff4757", font=FONT)

    # ---------------- 窗口 3: 实时状态 ----------------
    def _draw_status(self, snap):
        tele = snap.get("telemetry", {}) or {}
        model = snap.get("model", {}) or {}
        pl = snap.get("pipeline", {}) or {}
        stats = snap.get("stats", {}) or {}
        lines = [
            f"速度      : {tele.get('speed', 0.0):6.1f} m/s",
            f"挡位      : {tele.get('gear', 0)}",
            f"圈数      : {tele.get('lap', 0)}",
            f"转向(遥测): {tele.get('steer', 0.0):+.3f}",
            f"油门(遥测): {tele.get('accel', 0.0):.3f}",
            f"刹车(遥测): {tele.get('brake', 0.0):.3f}",
            f"引导线偏移: {tele.get('norm_line', 0.0):+.3f}",
            "",
            f"模型 steer : {model.get('raw_steer', 0.0):+.3f}",
            f"模型 throttle: {model.get('raw_throttle', 0.0):+.3f}",
            f"线偏移预测: {str(model.get('line_offset', []))[:60]}",
            "",
            f"安全等级  : {pl.get('safety_level', 'NORMAL')}",
            f"管线延迟  : {pl.get('latency_ms', 0.0):5.1f} ms",
            f"GPU 占用  : {snap.get('gpu_util', 0.0):4.0f} %",
            "",
            f"数据模式  : {snap.get('mode', '-')}  连接: {'OK' if self.client.alive else '断开'}",
            f"时间戳    : {snap.get('timestamp', 0.0):.1f}",
        ]
        self.txt_st.delete("1.0", "end")
        self.txt_st.insert("1.0", "\n".join(lines))

    def _tick(self):
        snap = self.client.latest
        self._draw_paths(snap.get("paths", {}) or {})
        self._draw_actions(snap)
        self._draw_status(snap)
        self.root.after(66, self._tick)

    def run(self):
        self.root.mainloop()


def main():
    p = argparse.ArgumentParser(description="VLA 多窗口可视化")
    p.add_argument("--url", default="http://127.0.0.1:8777/api/stream")
    args = p.parse_args()
    VLAVisApp(args.url).run()


if __name__ == "__main__":
    main()
