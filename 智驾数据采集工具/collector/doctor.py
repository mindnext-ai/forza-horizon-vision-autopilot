# -*- coding: utf-8 -*-
"""环境自检。

换电脑后最常见的问题都可以在这里一次性暴露出来：
  * Python 版本过低 / 缺依赖
  * 磁盘空间或目录权限不足（含中文路径写图失败）
  * 端口被占用或防火墙没放行
  * 游戏窗口没识别到、或窗口被最小化
  * 显卡/分辨率导致捕获帧率不达标

每一项返回 ok / warn / fail，fail 表示"现在开始采集一定拿不到好数据"。
"""

from __future__ import annotations

import os
import shutil
import socket
import sys
import time

import numpy as np

from .capture import FrameSource
from .dataset import dataset_summary, safe_imread, safe_imwrite
from .paths import DatasetPaths, dataset_paths, tool_root
from .window import detect_game_windows, resolve_window

OK = "ok"
WARN = "warn"
FAIL = "fail"
INFO = "info"

_LEVEL_LABEL = {OK: "[通过]", WARN: "[警告]", FAIL: "[失败]", INFO: "[信息]"}


class Check:
    __slots__ = ("level", "name", "detail")

    def __init__(self, level: str, name: str, detail: str = ""):
        self.level = level
        self.name = name
        self.detail = detail

    def format(self) -> str:
        line = f"{_LEVEL_LABEL.get(self.level, self.level)} {self.name}"
        if self.detail:
            line += f" —— {self.detail}"
        return line

    def to_dict(self) -> dict:
        return {"level": self.level, "name": self.name, "detail": self.detail}


# ---------------------------------------------------------------- 单项检查

def check_os() -> Check:
    if sys.platform != "win32":
        return Check(FAIL, "操作系统", "本工具的窗口捕获只支持 Windows")
    version = sys.getwindowsversion()
    build = int(getattr(version, "build", 0))
    name = f"Windows {version.major}.{version.minor} (build {build})"
    if build >= 22000:
        return Check(OK, "操作系统", f"{name} — Windows 11")
    if build >= 18362:
        return Check(OK, "操作系统", f"{name} — 满足 windows-capture 要求 (>=1903)")
    return Check(FAIL, "操作系统",
                 f"{name} — 版本过低，windows-capture 需要 Windows 10 1903 (build 18362) 以上")


def check_python() -> Check:
    info = sys.version.split()[0]
    if sys.version_info < (3, 9):
        return Check(FAIL, "Python 版本", f"{info} — 需要 3.9 或更高")
    if sys.version_info >= (3, 13):
        return Check(WARN, "Python 版本",
                     f"{info} — 可用，但部分依赖在该版本上轮子较少，"
                     "若安装依赖失败请改用 3.11/3.12")
    return Check(OK, "Python 版本", f"{info} ({'64 位' if sys.maxsize > 2**32 else '32 位'})")


def check_dependencies() -> list[Check]:
    checks: list[Check] = []
    modules = [
        ("numpy", "numpy", True),
        ("cv2", "opencv", True),
        ("windows_capture", "windows-capture", True),
        ("PIL", "Pillow（界面预览用，缺失时只是没有实时画面）", False),
    ]
    for module, label, required in modules:
        try:
            imported = __import__(module)
            version = getattr(imported, "__version__", "")
            checks.append(Check(OK, f"依赖 {label}", version or "已安装"))
        except Exception as exc:
            checks.append(Check(FAIL if required else WARN, f"依赖 {label}",
                                f"未安装或无法导入: {exc}"))
    return checks


def check_output_dir(paths: DatasetPaths) -> list[Check]:
    checks: list[Check] = []

    # 工具自身在中文路径下也要能工作（OpenCV 的经典坑）
    if any(ord(ch) > 127 for ch in str(tool_root())):
        checks.append(Check(INFO, "工具路径",
                            f"{tool_root()} —— 含非 ASCII 字符，"
                            "本工具已用 imencode 规避 OpenCV 中文路径问题"))

    try:
        paths.create()
        checks.append(Check(OK, "输出目录", str(paths.dataset_dir)))
    except Exception as exc:
        checks.append(Check(FAIL, "输出目录", f"无法创建 {paths.dataset_dir}: {exc}"))
        return checks

    probe = paths.images_dir / "_doctor_probe.jpg"
    image = np.zeros((180, 320, 3), dtype=np.uint8)
    image[:, :, 1] = 128
    ok, message = safe_imwrite(probe, image, 90)
    if not ok:
        checks.append(Check(FAIL, "图像写入测试", f"写入失败: {message}"))
    else:
        size = probe.stat().st_size if probe.is_file() else 0
        if size <= 0:
            checks.append(Check(FAIL, "图像写入测试", "文件大小为 0，路径权限可能有问题"))
        else:
            decoded = safe_imread(probe)
            if decoded is None or decoded.shape != (180, 320, 3):
                checks.append(Check(WARN, "图像写入测试",
                                    f"写入 {size} 字节但回读异常"))
            else:
                checks.append(Check(OK, "图像写入测试",
                                    f"写入并回读正常（{size:,} 字节）"))
        try:
            probe.unlink()
        except Exception:
            pass

    # 磁盘空间
    try:
        usage = shutil.disk_usage(str(paths.dataset_dir))
        free_gb = usage.free / (1024 ** 3)
        # 320x180 JPEG q90 实测约 5~7 KB/帧，按 60fps 上限估算
        per_hour_gb = 60 * 3600 * 6500 / (1024 ** 3)
        hours = free_gb / per_hour_gb if per_hour_gb > 0 else 0
        level = OK if free_gb >= 5 else (WARN if free_gb >= 1 else FAIL)
        checks.append(Check(level, "磁盘剩余空间",
                            f"{free_gb:.1f} GB 可用（60fps 采集约 {per_hour_gb:.1f} GB/小时，"
                            f"约可录 {hours:.1f} 小时）"))
    except Exception as exc:
        checks.append(Check(WARN, "磁盘剩余空间", f"无法读取: {exc}"))

    return checks


def check_udp_port(cfg: dict) -> Check:
    ip = str(cfg.get("telemetry_ip", "0.0.0.0"))
    port = int(cfg.get("telemetry_port", 5606))
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((ip, port))
        return Check(OK, "遥测端口", f"{ip}:{port} 可以监听")
    except OSError as exc:
        return Check(FAIL, "遥测端口",
                     f"{ip}:{port} 无法监听（{exc}）。"
                     "常见原因：已有采集/驾驶程序在跑，或端口被占用")
    finally:
        sock.close()


def check_windows(cfg: dict) -> Check:
    hint = str(cfg.get("window_title") or "").strip()
    hits = detect_game_windows()

    if hint:
        win = resolve_window(hint)
        if win is None:
            return Check(FAIL, "游戏窗口",
                         f"按标题 '{hint}' 没找到窗口。已发现 "
                         f"{len(hits)} 个极限竞速候选窗口，"
                         "建议把 config.json 的 window_title 清空改用自动识别")
        return Check(OK, "游戏窗口", f"{win.label}（按标题 '{hint}' 匹配，hwnd={win.hwnd}）")

    if not hits:
        # 游戏没开就来自检是完全正常的，所以这里只给警告，不算失败。
        # 真正要"修"的是环境（依赖/磁盘/端口），不是"你还没启动游戏"。
        return Check(WARN, "游戏窗口",
                     "未发现极限竞速系列窗口。如果游戏还没启动，这是正常的；"
                     "开始采集前请先启动游戏并进入比赛。"
                     "若标题很特殊，可在 config.json 里手动填 window_title")

    best = hits[0]
    detail = best.label
    level = OK
    if best.minimized:
        level = FAIL
        detail += " —— 窗口处于最小化状态，捕获不到画面（请还原窗口，"
        detail += "并建议用「无边框窗口」模式而不是独占全屏）"
    return Check(level, "游戏窗口", detail)


def check_capture(cfg: dict, seconds: float = 3.0) -> Check:
    """实测捕获帧率。这是唯一能证明"这台电脑真能采到图"的检查。"""
    hint = str(cfg.get("window_title") or "").strip()
    win = resolve_window(hint)
    if win is None:
        return Check(WARN, "捕获实测", "没有可用于测试的窗口，已跳过")

    try:
        source = FrameSource(
            window_title=win.title,
            window_hwnd=win.hwnd,
            size=(int(cfg.get("image_width", 320)), int(cfg.get("image_height", 180))),
            queue_size=32,
            minimum_update_interval=16,
        )
    except Exception as exc:
        return Check(FAIL, "捕获实测",
                     f"无法建立捕获进程: {exc}。"
                     "若提示通信通道被拒绝，请关闭安全软件的进程防护后重试")

    ok, message = source.start(timeout=8.0)
    if not ok:
        return Check(FAIL, "捕获实测", f"捕获启动失败: {message}")

    try:
        time.sleep(0.8)          # 预热
        t0 = time.perf_counter()
        seen = 0
        last = None
        while time.perf_counter() - t0 < seconds:
            frame = source.latest()
            if frame is not None and frame is not last:
                seen += 1
                last = frame
            time.sleep(0.002)
        elapsed = time.perf_counter() - t0
        stats = source.stats()
        capture_error = source.last_error()
    finally:
        source.stop()

    fps = seen / elapsed if elapsed > 0 else 0.0
    src = f"{stats['source_width']}x{stats['source_height']}"
    detail = (f"实测 {fps:.1f} fps（源窗口 {src}，"
              f"子进程投递 {stats['captured']} 帧，队列丢 {stats['queue_dropped']}，"
              f"错误 {stats['errors']}）")
    if capture_error:
        return Check(FAIL, "捕获实测", detail + f" —— 子进程报错: {capture_error}")
    if stats["errors"]:
        return Check(FAIL, "捕获实测", detail + " —— 有帧处理错误")
    if fps < 15:
        return Check(FAIL, "捕获实测",
                     detail + " —— 帧率过低。请把游戏改成窗口化/无边框窗口，"
                     "分辨率降到 1920x1080 以内；独占全屏通常捕获不到")
    if fps < 45:
        return Check(WARN, "捕获实测",
                     detail + " —— 帧率一般，若游戏本身低于 60fps 属正常")
    return Check(OK, "捕获实测", detail)


def check_vigem() -> Check:
    """采集不需要虚拟手柄，这里只做信息提示，避免用户误以为缺驱动不能采集。"""
    try:
        import winreg
        key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                             r"SYSTEM\CurrentControlSet\Services\ViGEmBus")
        winreg.CloseKey(key)
        return Check(INFO, "ViGEmBus 驱动", "已安装（采集用不到，训练后的自动驾驶才需要）")
    except Exception:
        return Check(INFO, "ViGEmBus 驱动",
                     "未安装 —— 采集阶段完全不需要，可以忽略")


def check_dataset(paths: DatasetPaths) -> Check:
    if not paths.index_csv.is_file():
        return Check(INFO, "现有数据集", "还没有 index.csv，这将是第一次采集")
    summary = dataset_summary(paths)
    return Check(INFO, "现有数据集",
                 f"{summary['index_rows']:,} 帧 / {len(summary['sessions'])} 个会话 / "
                 f"{summary['images_on_disk']:,} 张图")


# ---------------------------------------------------------------- 汇总

def run_checks(cfg: dict, deep: bool = True, capture_seconds: float = 3.0) -> list[Check]:
    """跑完整检查。deep=False 时跳过捕获实测（更快）。"""
    paths = dataset_paths(cfg)
    checks: list[Check] = []
    checks.append(check_os())
    checks.append(check_python())
    checks.extend(check_dependencies())
    checks.extend(check_output_dir(paths))
    checks.append(check_udp_port(cfg))
    checks.append(check_windows(cfg))
    if deep:
        checks.append(check_capture(cfg, seconds=capture_seconds))
    checks.append(check_vigem())
    checks.append(check_dataset(paths))
    return checks


def summarize(checks: list[Check]) -> tuple[int, int, int]:
    """返回 (通过数, 警告数, 失败数)。"""
    ok = sum(1 for c in checks if c.level == OK)
    warn = sum(1 for c in checks if c.level == WARN)
    fail = sum(1 for c in checks if c.level == FAIL)
    return ok, warn, fail


def format_report(checks: list[Check], cfg: dict | None = None) -> str:
    from .branding import APP_NAME, VERSION
    lines = ["=" * 64, f"  {APP_NAME} v{VERSION} —— 环境自检", "=" * 64]
    if cfg is not None:
        paths = dataset_paths(cfg)
        lines.append(f"  工具目录: {tool_root()}")
        lines.append(f"  输出目录: {paths.dataset_dir}")
        lines.append(f"  遥测端口: {cfg.get('telemetry_ip')}:{cfg.get('telemetry_port')}")
        lines.append("-" * 64)
    for check in checks:
        lines.append(check.format())

    ok, warn, fail = summarize(checks)
    lines.append("-" * 64)
    lines.append(f"  通过 {ok} 项 / 警告 {warn} 项 / 失败 {fail} 项")

    game_missing = any(c.level == WARN and c.name == "游戏窗口" for c in checks)
    capture_skipped = any(c.level == WARN and c.name == "捕获实测" for c in checks)

    if fail:
        lines.append("  存在失败项，请先按上面的提示解决再开始采集。")
    elif game_missing:
        lines.append("  环境本身没问题。")
        lines.append("  现在只差一步：启动游戏并进入比赛，然后回来点「开始采集」。")
        if capture_skipped:
            lines.append("  （游戏启动后可以再跑一次自检，就能实测到捕获帧率）")
    elif warn:
        lines.append("  可以开始采集，但建议留意警告项。")
    else:
        lines.append("  所有检查通过，可以开始采集。")
    lines.append("=" * 64)
    return "\n".join(lines)


def main_doctor(cfg: dict, deep: bool = True) -> int:
    checks = run_checks(cfg, deep=deep)
    print(format_report(checks, cfg))
    _, _, fail = summarize(checks)
    return min(fail, 255)
