# -*- coding: utf-8 -*-
"""MindNext 智驾数据采集工具。

单一职责：从 Forza Horizon 系列游戏同时采集「游戏画面」与「UDP 遥测」，
输出与主项目 train_v3.py / train_v4.py 完全兼容的 index.csv 数据集。

本包不依赖主项目任何文件，可单独拷贝到任意 Windows 电脑运行，
也可以由 build_exe.py 打包成带 MindNext 版本信息的独立 exe。
"""

from .branding import APP_NAME, PUBLISHER, VERSION

__version__ = VERSION
__all__ = ["__version__", "APP_NAME", "PUBLISHER"]
