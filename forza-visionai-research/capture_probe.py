#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""捕获帧率探针: 游戏运行中执行, 统计 windows-capture 实际投递帧率。

用法:
    python capture_probe.py --window-name "极限竞速：地平线 4" --seconds 10

输出: 源窗口分辨率、平均捕获 fps、队列丢弃/错误数。
注意: 需在游戏比赛画面下测试 (窗口化, 不要全屏独占)。
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from collect_data import ScreenCaptureProcess


def main():
    p = argparse.ArgumentParser(description="测量采集捕获帧率")
    p.add_argument("--window-name", default="极限竞速：地平线 4")
    p.add_argument("--seconds", type=float, default=10.0)
    args = p.parse_args()

    cap = ScreenCaptureProcess(args.window_name)
    cap.start()
    print(f"[probe] 等待捕获启动 (窗口: {args.window_name}) ...")
    time.sleep(2.0)

    # 预热 1 秒后开始计时
    drain_until = time.time() + 1.0
    while time.time() < drain_until:
        cap.get_frame()

    n_frames = 0
    t0 = time.perf_counter()
    t_end = t0 + args.seconds
    while time.perf_counter() < t_end:
        f = cap.get_frame()
        if f is not None:
            n_frames += 1
        time.sleep(0.001)
    elapsed = time.perf_counter() - t0

    stats = cap.get_stats()
    captured, dropped, errors, sw, sh = stats
    cap.stop()

    print()
    print("=" * 50)
    print(f"  源窗口分辨率 : {sw} x {sh}")
    print(f"  测试时长     : {elapsed:.1f}s")
    print(f"  主循环取到帧 : {n_frames}  ({n_frames / elapsed:.1f} fps)")
    print(f"  子进程投递帧 : {captured}  ({captured / elapsed:.1f} fps)")
    print(f"  队列丢弃     : {dropped}")
    print(f"  帧处理错误   : {errors}")
    print("=" * 50)
    if errors:
        print("[警告] 存在帧处理错误, 请查看终端上方 [capture] 报错")
    if captured / elapsed < 15:
        print("[警告] 捕获帧率偏低: 请确认游戏为窗口化模式、分辨率不超过 1920x1080")
    elif captured / elapsed >= 50:
        print("[OK] 捕获帧率充足 (>=50fps)")
    else:
        print("[提示] 捕获帧率一般, 若游戏本身低于 60fps 属正常")


if __name__ == "__main__":
    main()
