# -*- coding: utf-8 -*-
"""品牌与版本信息的**唯一来源**。

界面标题、网页页脚、命令行提示、文档、以及打包成 exe 时的版本信息资源
（CompanyName / ProductName …）全部从这里取值，避免出现"界面写了 A、
exe 属性里写了 B"这种对不上的情况。

打包脚本 `build_exe.py` 会 import 本文件来生成版本资源，
所以这里**不要**引入任何第三方依赖。
"""

from __future__ import annotations

# ---------------------------------------------------------------- 品牌

PUBLISHER = "MindNext"
PUBLISHER_CN = "MindNext"

APP_NAME = "MindNext 智驾数据采集工具"
APP_NAME_EN = "MindNext Driving Data Collector"
SHORT_NAME = "MindNext Collector"

#: 打包出来的可执行文件名（不含扩展名），必须与 build_exe.py 保持一致
EXE_NAME = "MindNextCollector"
#: 版本信息资源里的内部名
INTERNAL_NAME = "MindNextCollector"

VERSION = "1.1.0"
#: 四段式版本，供 Windows 版本资源使用
VERSION_TUPLE = tuple(([int(part) for part in VERSION.split(".")] + [0, 0, 0, 0])[:4])

COPYRIGHT = f"Copyright (C) 2026 {PUBLISHER}"
DESCRIPTION = "极限竞速系列 遥测 + 画面同步采集，输出可直接训练的数据集"
HOMEPAGE = ""

#: 版本资源的语言与代码页：0409 = en-US，1200 = Unicode（中文可正常写入）
VERSION_LANG_ID = "040904B0"


def version_string() -> str:
    return ".".join(str(part) for part in VERSION_TUPLE)


def title(extra: str = "") -> str:
    """窗口/页面标题。"""
    base = f"{APP_NAME} v{VERSION}"
    return f"{base} —— {extra}" if extra else base


def credit() -> str:
    """页脚/状态栏一行品牌信息（APP_NAME 已含品牌名，这里不再重复）。"""
    return f"{APP_NAME} v{VERSION}"


def publisher_line() -> str:
    """需要显式标注发行商的地方用这一行。"""
    return f"发行商 {PUBLISHER}"
