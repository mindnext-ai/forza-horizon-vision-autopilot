#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""MindNext 智驾数据采集工具 —— 统一入口。

    python main.py                  启动图形界面（默认）
    python main.py --web            手机/平板网页远程控制（无界面）
    python main.py --doctor         环境自检（换电脑后第一步就跑这个）
    python main.py --simulate       用模拟遥测验证整条链路，不需要游戏
    python main.py --record         无界面采集
    python main.py --help           查看全部参数

日常使用直接双击 run.bat；也可以双击 build_exe.bat 打成独立 exe。
发行商：MindNext。
"""

import multiprocessing
import os
import sys

_TOOL_DIR = os.path.dirname(os.path.abspath(__file__))

# 依赖装在工具目录下的 vendor/ 里（run.bat 用系统 Python 的 pip 装进去，
# 刻意不建 venv —— 某些 Windows 环境下 venv 里的 pip 会死循环）。
# 这里把它加进 sys.path，这样直接 `python main.py` 也能跑；
# 多进程 spawn 的子进程会继承父进程的 sys.path，所以捕获子进程同样能找到依赖。
# 打包成 exe 时依赖已经进包，这个目录不存在，跳过即可。
_VENDOR = os.path.join(_TOOL_DIR, "vendor")
if os.path.isdir(_VENDOR) and _VENDOR not in sys.path:
    sys.path.insert(0, _VENDOR)

# 保证无论从哪个工作目录启动，都能 import collector 包
if _TOOL_DIR not in sys.path:
    sys.path.insert(0, _TOOL_DIR)

from collector.cli import main  # noqa: E402

if __name__ == "__main__":
    # PyInstaller 打包后必须调用，否则多进程 spawn 会把整个程序再跑一遍
    multiprocessing.freeze_support()
    sys.exit(main())
