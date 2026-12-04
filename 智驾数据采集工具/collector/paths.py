# -*- coding: utf-8 -*-
"""工具根目录与配置管理。

可移植性要点：
  * 所有路径都以「工具文件夹」为基准解析，绝不写死盘符或用户名；
  * config.json 缺失时自动生成，用户可自由编辑；
  * 输出目录支持相对路径（相对工具文件夹）或绝对路径。
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

# ---------------------------------------------------------------- 默认配置

DEFAULT_CONFIG: dict = {
    # ---- 输出 ----
    # 相对路径 => 相对工具文件夹；也可填绝对路径（例如直接指向主项目 data/dataset）
    "output_dir": "data/dataset",
    # 可选：主项目根目录。填了以后采集结束可自动把新会话登记到 train_v3.py/train_v4.py
    "project_dir": "",

    # ---- 遥测 ----
    "telemetry_ip": "0.0.0.0",
    "telemetry_port": 5606,
    "require_race_on": True,      # 只在比赛中采集 (IsRaceOn == 1)
    "min_speed": 0.0,             # 低于该速度 (m/s) 不记录，0=不限制

    # ---- 画面捕获 ----
    "window_title": "",           # 留空 = 自动识别极限竞速系列窗口
    "save_images": True,
    "image_width": 320,
    "image_height": 180,
    "jpeg_quality": 90,
    "target_fps": 60,             # 采集帧率上限
    "capture_queue_size": 32,     # 捕获子进程 -> 主进程 的帧队列
    "image_queue_size": 256,      # 主进程 -> 存盘线程 的图片队列

    # ---- 会话 ----
    "session_prefix": "manual_lap",
    "session_start_index": 1,
    "driver": "user",             # user = 手动驾驶, anna = 游戏内置 AI

    # ---- 界面 ----
    "ui_refresh_ms": 100,

    # ---- 网页远程查看 ----
    "web_host": "0.0.0.0",        # 0.0.0.0 = 同一局域网都能访问
    "web_port": 8777,
    "web_token": "",              # 留空 = 每次启动随机生成访问口令
    "web_autostart": False,       # 打开界面时自动开启远程查看
}


def tool_root() -> Path:
    """工具根目录（config.json、data/ 都放这里）。

    打包成 exe 之后 `__file__` 指向 PyInstaller 解包出来的临时目录，
    如果照旧用它，配置和采集数据会被写进包里（甚至写到临时目录，
    退出即丢）。所以冻结运行时以 exe 所在目录为准。
    """
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def is_frozen() -> bool:
    """是否运行在打包后的 exe 里。"""
    return bool(getattr(sys, "frozen", False))


def bundle_root() -> Path:
    """PyInstaller 解包目录（未打包时就是工具根目录）。"""
    meipass = getattr(sys, "_MEIPASS", "")
    if meipass:
        return Path(meipass)
    return tool_root()


def config_path() -> Path:
    return tool_root() / "config.json"


def load_config(path: str | os.PathLike | None = None) -> dict:
    """读取 config.json，缺失的键用默认值补齐。"""
    p = Path(path) if path else config_path()
    cfg = dict(DEFAULT_CONFIG)
    if p.is_file():
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                for k, v in data.items():
                    if k in DEFAULT_CONFIG:
                        cfg[k] = v
                    # 允许额外自定义键，但记录未知键以便界面提示
                    else:
                        cfg.setdefault("_unknown_keys", []).append(k)
        except Exception as exc:  # 配置坏了不应该阻断采集
            sys.stderr.write(f"[配置] 读取 {p} 失败，改用默认配置: {exc}\n")
    return cfg


def save_config(cfg: dict, path: str | os.PathLike | None = None) -> Path:
    """写回 config.json（仅写出已知键，保持文件干净可读）。"""
    p = Path(path) if path else config_path()
    clean = {k: cfg[k] for k in DEFAULT_CONFIG if k in cfg}
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(clean, indent=2, ensure_ascii=False) + "\n",
                 encoding="utf-8")
    return p


def ensure_config_file() -> Path:
    """首次运行时生成默认配置文件。"""
    p = config_path()
    if not p.is_file():
        save_config(dict(DEFAULT_CONFIG), p)
    return p


def resolve_dir(value: str | os.PathLike) -> Path:
    """相对路径按工具文件夹解析，绝对路径原样返回。"""
    p = Path(value)
    if not p.is_absolute():
        p = tool_root() / p
    return p


class DatasetPaths:
    """数据集目录布局（与主项目 data/dataset 完全一致）。"""

    def __init__(self, dataset_dir: str | os.PathLike):
        self.dataset_dir = Path(dataset_dir).resolve()
        self.images_dir = self.dataset_dir / "images"
        self.sessions_dir = self.dataset_dir / "sessions"
        self.index_csv = self.dataset_dir / "index.csv"
        self.sessions_txt = self.dataset_dir / "sessions.txt"

    def create(self) -> None:
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self.sessions_dir.mkdir(parents=True, exist_ok=True)

    def __repr__(self) -> str:  # pragma: no cover - 调试用
        return f"DatasetPaths({self.dataset_dir})"


def dataset_paths(cfg: dict) -> DatasetPaths:
    return DatasetPaths(resolve_dir(cfg.get("output_dir", DEFAULT_CONFIG["output_dir"])))
