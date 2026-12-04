# -*- coding: utf-8 -*-
"""命令行入口。

图形界面是默认入口，但所有功能都有对应的命令行开关 —— 这样在
没有图形环境的机器上（或者脚本化批量采集时）也能用同一条链路。
"""

from __future__ import annotations

import argparse
import csv
import glob
import os
import secrets
import sys
import time

from . import __version__
from .branding import APP_NAME, EXE_NAME, PUBLISHER, credit
from .dataset import (dataset_summary, format_summary, merge_session_file,
                      safe_imread, safe_imwrite)
from .doctor import format_report, run_checks, summarize
from .paths import (DEFAULT_CONFIG, bundle_root, dataset_paths,
                    ensure_config_file, is_frozen, load_config, resolve_dir,
                    save_config, tool_root)
from .recorder import Recorder
from .service import CollectorService
from .webui import WebDashboard, ascii_qr
from .window import all_windows_sorted, describe_detection, resolve_window


# ---------------------------------------------------------------- 工具

def force_utf8() -> None:
    """把标准输出切到 UTF-8 并改成行缓冲。

    中文 Windows 上 Python 默认用 GBK 输出，遇到 GBK 以外的字符
    （✓、框线、二维码方块）会直接抛 UnicodeEncodeError 把程序打断。

    行缓冲同样重要：输出被重定向到文件时 Python 默认整块缓冲，
    日志要等缓冲区满或进程退出才出现，`--web` 这种常驻模式看起来就像卡死了。
    """
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace",
                               line_buffering=True)
        except Exception:
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.kernel32.SetConsoleOutputCP(65001)
            ctypes.windll.kernel32.SetConsoleCP(65001)
        except Exception:
            pass


def banner(cfg: dict, title: str = "") -> None:
    paths = dataset_paths(cfg)
    print("=" * 64)
    print(f"  {APP_NAME} v{__version__}"
          + (f" —— {title}" if title else ""))
    print(f"  by {PUBLISHER}")
    print("=" * 64)
    print(f"  工具目录: {tool_root()}")
    print(f"  输出目录: {paths.dataset_dir}")
    print(f"  遥测端口: {cfg.get('telemetry_ip')}:{cfg.get('telemetry_port')}")
    print(f"  目标帧率: {cfg.get('target_fps')} FPS   保存图像: "
          f"{'是' if cfg.get('save_images') else '否'}")
    if is_frozen():
        print("  运行方式: 独立可执行文件")
    print("-" * 64)


# ---------------------------------------------------------------- 子命令

def cmd_list_windows(cfg: dict, _args) -> int:
    print("可见窗口（游戏窗口按可能性排序）：")
    for win in all_windows_sorted()[:30]:
        mark = "★" if win.matched else " "
        print(f" {mark} hwnd={win.hwnd:<10} {win.label}")
        if win.reasons:
            print(f"      评分 {win.score}: {'; '.join(win.reasons)}")
    print()
    print(describe_detection())
    return 0


def cmd_summary(cfg: dict, args) -> int:
    paths = dataset_paths(cfg)
    summary = dataset_summary(paths, verify_images=args.verify_images)
    print(f"数据集目录: {paths.dataset_dir}")
    print(format_summary(summary))
    return 0


def cmd_merge(cfg: dict, args) -> int:
    paths = dataset_paths(cfg)
    paths.create()
    files = sorted(glob.glob(str(paths.sessions_dir / "*.csv")))
    if not files:
        print(f"{paths.sessions_dir} 下没有待合并的单会话 CSV")
        return 0
    total = 0
    for path in files:
        rows, dropped, note = merge_session_file(paths, path, force=args.force)
        total += rows
        print(f"  {os.path.basename(path)}: {note}")
    print(f"共合并 {total} 行 -> {paths.index_csv}")
    return 0


def cmd_probe(cfg: dict, args) -> int:
    from .capture import FrameSource

    hint = args.window_title or str(cfg.get("window_title") or "")
    win = resolve_window(hint)
    if win is None:
        print("[失败] 没有找到游戏窗口。先运行 `--list-windows` 看看有哪些窗口。")
        return 2
    print(f"目标窗口: {win.label} (hwnd={win.hwnd})")

    try:
        source = FrameSource(window_title=win.title, window_hwnd=win.hwnd,
                             size=(int(cfg.get("image_width", 320)),
                                   int(cfg.get("image_height", 180))),
                             queue_size=32, minimum_update_interval=16)
    except Exception as exc:
        print(f"[失败] 无法建立捕获进程: {exc}")
        return 2
    ok, message = source.start(timeout=8.0)
    if not ok:
        print(f"[失败] 捕获启动失败: {message}")
        return 2
    try:
        print(f"预热 1 秒后开始计时 {args.seconds:.0f} 秒 ...")
        time.sleep(1.0)
        seen = 0
        last = None
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < args.seconds:
            frame = source.latest()
            if frame is not None and frame is not last:
                seen += 1
                last = frame
            time.sleep(0.001)
        elapsed = time.perf_counter() - t0
        stats = source.stats()
    finally:
        source.stop()

    fps = seen / elapsed if elapsed > 0 else 0.0
    print()
    print("=" * 52)
    print(f"  源窗口分辨率 : {stats['source_width']} x {stats['source_height']}")
    print(f"  测试时长     : {elapsed:.1f}s")
    print(f"  主循环取到帧 : {seen}  ({fps:.1f} fps)")
    print(f"  子进程投递帧 : {stats['captured']}")
    print(f"  队列丢弃     : {stats['queue_dropped']}")
    print(f"  帧处理错误   : {stats['errors']}")
    print("=" * 52)
    capture_error = source.last_error()
    if capture_error:
        print(f"[失败] 捕获子进程报错: {capture_error}")
        return 2
    if stats["errors"]:
        print("[警告] 存在帧处理错误，请查看上方 [capture] 报错")
    if fps < 15:
        print("[失败] 帧率过低：请把游戏改成窗口化/无边框窗口，"
              "分辨率降到 1920x1080 以内")
        return 2
    if fps < 45:
        print("[提示] 帧率一般，若游戏本身低于 60fps 属正常")
    else:
        print("[通过] 捕获帧率充足")
    return 0


def cmd_record(cfg: dict, args) -> int:
    banner(cfg, "命令行采集")
    win = resolve_window(args.window_title or str(cfg.get("window_title") or ""))
    if win is None:
        print("[警告] 没找到游戏窗口：本次将只记录遥测，没有图像。")
        print("       如果确实要连图像一起采，请先启动游戏，或指定 --window-title。")
        window_title, window_hwnd = "", 0
    else:
        window_title, window_hwnd = win.title, win.hwnd
        print(f"[窗口] {win.label}")

    recorder = Recorder(cfg)
    ok, message = recorder.start(session_name=args.session_name,
                                 window_title=window_title,
                                 window_hwnd=window_hwnd)
    if not ok:
        print(f"[失败] {message}")
        return 2

    print(f"[会话] {message}")
    print("[提示] 在游戏中正常驾驶即可自动采集，按 Ctrl+C 停止。")
    print()
    try:
        while recorder.running:
            time.sleep(1.0)
            stats = recorder.stats()
            print(f"  [{stats['frames']:6d} 帧] {stats['elapsed']:6.1f}s | "
                  f"FPS {stats['record_fps']:4.1f} | "
                  f"速度 {stats['speed']:5.1f} m/s | 转向 {stats['steer']:+.2f} | "
                  f"油门 {stats['accel']:.2f} 刹车 {stats['brake']:.2f} | "
                  f"图 {stats['images_saved']}"
                  + (f" | 捕获 {stats['capture_fps']:.1f}fps"
                     if stats["capture_captured"] else ""))
    except KeyboardInterrupt:
        print("\n[中断] 收到 Ctrl+C，正在保存 ...")
    finally:
        summary = recorder.stop()

    _print_summary(summary)
    return 0 if summary.get("frames") else 1


def cmd_simulate(cfg: dict, args) -> int:
    """无游戏验证整条链路：合成遥测 -> 采集 -> index.csv。"""
    from .simulator import SimulatedGame

    banner(cfg, "链路模拟（不需要游戏）")
    cfg = dict(cfg)
    if not args.with_images:
        cfg["save_images"] = False
    port = int(cfg.get("telemetry_port", 5606))

    window_title, window_hwnd = "", 0
    if args.with_images:
        win = resolve_window(args.window_title or str(cfg.get("window_title") or ""))
        if win is None:
            print("[失败] --with-images 需要先有游戏窗口")
            return 2
        window_title, window_hwnd = win.title, win.hwnd

    before = dataset_summary(dataset_paths(cfg))["index_rows"]

    recorder = Recorder(cfg)
    ok, message = recorder.start(session_name=args.session_name or "sim_test",
                                 window_title=window_title,
                                 window_hwnd=window_hwnd)
    if not ok:
        print(f"[失败] {message}")
        return 2
    print(f"[会话] {message}")

    game = SimulatedGame(ip="127.0.0.1", port=port, fps=float(cfg.get("target_fps", 60)))
    game.start()
    print(f"[模拟] 已向 127.0.0.1:{port} 发送合成遥测，持续 {args.seconds:.0f} 秒 ...")
    try:
        deadline = time.time() + args.seconds
        while time.time() < deadline and recorder.running:
            time.sleep(1.0)
            stats = recorder.stats()
            print(f"  [{stats['frames']:6d} 帧] FPS {stats['record_fps']:4.1f} | "
                  f"速度 {stats['speed']:5.1f} m/s | 转向 {stats['steer']:+.2f}")
    except KeyboardInterrupt:
        print("\n[中断] 正在收尾 ...")
    finally:
        game.stop()
        summary = recorder.stop(register_to_project=False)

    _print_summary(summary)

    # 成功判据：确实记录到了帧，并且这些帧落到了某个文件里
    # （有图像 -> index.csv；纯遥测 -> telemetry_only.csv）。
    paths = dataset_paths(cfg)
    after = dataset_summary(paths)["index_rows"]
    telemetry_rows = summary.get("telemetry_rows", 0)
    note = f"[核对] index.csv {before:,} -> {after:,} 行"
    if telemetry_rows:
        note += f"；telemetry_only.csv 新增 {telemetry_rows:,} 行"
    print(note)

    landed = after > before or telemetry_rows > 0
    if summary.get("frames", 0) > 0 and landed:
        print("[结果] 链路正常：遥测已成功解析并落库。")
        return 0
    print("[结果] 链路异常：没有数据落库，请检查上面的日志。")
    return 1


def cmd_view3d(cfg: dict, args) -> int:
    """3D 实时环境可视化（数据来自 drive_v4 的广播接口）。"""
    host = args.view_host or "127.0.0.1"
    port = args.view_port or 8777
    print("=" * 64)
    print(f"  {APP_NAME} v{__version__} —— 3D 环境实时可视化")
    print("=" * 64)
    print(f"  数据源: http://{host}:{port}/   （drive_v4 --broadcast）")
    print("  提示: 另开一个终端运行   python drive_v4.py --broadcast")
    print("        本界面不修改主项目代码，只读广播数据。")
    print("  说明: 这套系统是端到端 RGB→控制量，没有空间感知；")
    print("        界面上实线=实测/模型输出，虚线=外推，缺失项会明确标注。")
    print("=" * 64)
    from .viewer3d import run_viewer
    if args.replay:
        print(f"  离线回放: {args.replay}（读取 *.jsonl 里的候选轨迹与车辆估算）")
    return run_viewer(host, port, use_stream=not args.view_poll,
                      replay_dir=args.replay)


def cmd_web(cfg: dict, args) -> int:
    """无界面模式：只开网页远程查看，用手机/另一台电脑控制采集。"""
    banner(cfg, "网页远程查看（无界面）")

    token = "" if args.no_token else (str(cfg.get("web_token") or "").strip()
                                      or secrets.token_hex(3))
    host = args.web_host or str(cfg.get("web_host", "0.0.0.0"))
    port = args.web_port or int(cfg.get("web_port", 8777))

    service = CollectorService(cfg, log=lambda m: print(m, flush=True))
    dashboard = WebDashboard(service, host=host, port=port, token=token)
    ok, _url, message = dashboard.start()
    if not ok:
        print(f"[失败] {message}")
        print("       端口被占用时可用 --web-port 换一个端口。")
        return 2

    print(dashboard.banner())

    local_url = dashboard.url("127.0.0.1")
    lan_url = dashboard.urls()[-1][1]
    if args.web_qr:
        qr = ascii_qr(lan_url)
        if qr:
            print()
            print("  手机扫码直达（局域网地址）：")
            for line in qr.splitlines():
                print("   " + line)
        else:
            print()
            print("  [提示] 装了 qrcode 库就能在这里显示二维码：")
            print("         python -m pip install qrcode")

    if args.web_open:
        try:
            import webbrowser
            webbrowser.open(local_url)
            print(f"\n[浏览器] 已打开本机页面: {local_url}")
        except Exception as exc:
            print(f"[提示] 无法自动打开浏览器: {exc}")

    print()
    print("  在网页上可以看实时画面、实时遥测，并开始/停止采集。")
    print("  按 Ctrl+C 停止服务（正在采集的话会先保存数据）。")
    print()

    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\n[停止] 收到 Ctrl+C，正在收尾 ...")
    finally:
        try:
            if service.running:
                summary = service.stop_recording()
                _print_summary(summary)
        except Exception:
            pass
        dashboard.stop()
        service.shutdown()
    print("[完成] 网页服务已关闭。")
    return 0


def cmd_self_test(cfg: dict, args) -> int:
    """运行内置功能测试。

    源码运行时用工具目录下的 self_test.py；打包成 exe 后该文件被放进
    解包目录，从那里 import。两者都找不到时给出替代方案而不是崩掉。
    """
    for location in (tool_root(), bundle_root()):
        if str(location) not in sys.path:
            sys.path.insert(0, str(location))
    try:
        from self_test import run_all
    except Exception as exc:
        print("[跳过] 内置功能测试需要 self_test.py，当前环境里没有找到。")
        print(f"       原因: {exc}")
        print("       可以改用：--doctor（环境自检）或 --simulate（链路验证）")
        return 0
    return run_all(cfg, keep=args.keep, quick=args.quick)


def cmd_doctor(cfg: dict, args) -> int:
    checks = run_checks(cfg, deep=not args.quick, capture_seconds=args.seconds)
    print(format_report(checks, cfg))
    _, _, fail = summarize(checks)
    return min(fail, 255)


def cmd_config(cfg: dict, args) -> int:
    path = ensure_config_file()
    if args.reset:
        save_config(dict(DEFAULT_CONFIG), path)
        print(f"[配置] 已重置为默认值: {path}")
        return 0
    if args.set:
        for item in args.set:
            if "=" not in item:
                print(f"[跳过] 参数格式应为 key=value: {item}")
                continue
            key, _, raw = item.partition("=")
            key = key.strip()
            if key not in DEFAULT_CONFIG:
                print(f"[跳过] 未知配置项: {key}")
                continue
            cfg[key] = _coerce(raw, DEFAULT_CONFIG[key])
        save_config(cfg, path)
        print(f"[配置] 已写入 {path}")
        return 0
    print(f"配置文件: {path}")
    for key, value in cfg.items():
        if key.startswith("_"):
            continue
        print(f"  {key} = {value!r}")
    return 0


def _coerce(raw: str, reference):
    text = raw.strip()
    if isinstance(reference, bool):
        return text.lower() in ("1", "true", "yes", "on", "y")
    if isinstance(reference, int):
        try:
            return int(text)
        except ValueError:
            return reference
    if isinstance(reference, float):
        try:
            return float(text)
        except ValueError:
            return reference
    return text


def _print_summary(summary: dict) -> None:
    print()
    print("=" * 64)
    print("  采集结果")
    print("=" * 64)
    print(f"  会话名称: {summary.get('session', '-')}")
    print(f"  记录帧数: {summary.get('frames', 0):,}")
    print(f"  保存图片: {summary.get('images_saved', 0):,}")
    if summary.get("images_failed"):
        print(f"  图片失败: {summary['images_failed']:,}（检查磁盘空间/权限）")
    if summary.get("image_queue_dropped"):
        print(f"  队列丢弃: {summary['image_queue_dropped']:,}")
    print(f"  写入总表: {summary.get('merged_rows', 0):,} 行")
    if summary.get("telemetry_rows"):
        print(f"  遥测专用: {summary['telemetry_rows']:,} 行 -> telemetry_only.csv"
              "（未写入 index.csv）")
    print(f"  耗时    : {summary.get('elapsed', 0):.1f}s"
          f"（平均 {summary.get('average_fps', 0):.1f} FPS）")
    print(f"  输出目录: {summary.get('output_dir', '-')}")
    if summary.get("capture_error"):
        print(f"  捕获异常: {summary['capture_error']}")
    print("=" * 64)


# ---------------------------------------------------------------- 入口

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=EXE_NAME if is_frozen() else "main.py",
        description=f"{APP_NAME}（发行商：{PUBLISHER}）"
                    "—— 采集游戏画面 + 遥测，输出可直接训练的数据集",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"{credit()}\n不带参数运行 = 启动图形界面。",
    )
    parser.add_argument("--config", default="", help="指定配置文件（默认工具目录下 config.json）")
    parser.add_argument("--output-dir", default="", help="覆盖数据输出目录")
    parser.add_argument("--window-title", default="", help="指定游戏窗口标题（留空=自动识别）")
    parser.add_argument("--session-name", default="", help="指定会话名（默认自动递增）")
    parser.add_argument("--target-fps", type=int, default=0, help="覆盖目标采集帧率")
    parser.add_argument("--no-images", action="store_true", help="只采集遥测，不保存图像")

    group = parser.add_argument_group("运行模式（互斥，按顺序判断）")
    group.add_argument("--web", action="store_true",
                       help="只开网页远程查看（手机/平板看实时画面并控制采集）")
    group.add_argument("--3d", dest="view3d", action="store_true",
                       help="3D 实时环境可视化（读取 drive_v4 的 --broadcast）")
    group.add_argument("--doctor", action="store_true", help="环境自检")
    group.add_argument("--self-test", dest="self_test", action="store_true",
                       help="运行内置功能测试")
    group.add_argument("--simulate", action="store_true",
                       help="用模拟遥测验证整条链路（不需要游戏）")
    group.add_argument("--record", action="store_true", help="无界面采集")
    group.add_argument("--probe", action="store_true", help="测量捕获帧率")
    group.add_argument("--list-windows", action="store_true", help="列出可见窗口")
    group.add_argument("--summary", action="store_true", help="数据集概览")
    group.add_argument("--merge", action="store_true", help="合并单会话 CSV 到 index.csv")
    group.add_argument("--print-config", action="store_true", help="显示当前配置")
    group.add_argument("--set", action="append", default=[], metavar="key=value",
                       help="修改配置并保存，可重复")
    group.add_argument("--reset", action="store_true", help="配合 --print-config 重置配置")

    parser.add_argument("--gui", action="store_true", help="强制启动图形界面（默认行为）")
    parser.add_argument("--web-host", default="", help="网页服务监听地址（默认 0.0.0.0）")
    parser.add_argument("--web-port", type=int, default=0, help="网页服务端口（默认 8777）")
    parser.add_argument("--no-token", action="store_true",
                        help="网页服务不设访问口令（同网段任何人都能打开）")
    parser.add_argument("--no-qr", dest="web_qr", action="store_false", default=True,
                        help="不在终端显示二维码")
    parser.add_argument("--open", dest="web_open", action="store_true",
                        help="启动网页服务后自动用浏览器打开本机页面")
    parser.add_argument("--view-host", default="", help="3D 界面数据源地址（默认 127.0.0.1）")
    parser.add_argument("--view-port", type=int, default=0,
                        help="3D 界面数据源端口（默认 8777，与 drive_v4 一致）")
    parser.add_argument("--view-poll", action="store_true",
                        help="3D 界面改用快照轮询而非 SSE 流（默认用流）")
    parser.add_argument("--replay", default="", metavar="目录",
                        help="3D 界面离线回放目录（读取 drive_v4 --record-3d 的 jsonl）")
    parser.add_argument("--seconds", type=float, default=0.0,
                        help="--probe/--simulate/--doctor 的持续秒数")
    parser.add_argument("--with-images", action="store_true",
                        help="--simulate 时也采集真实画面（需要游戏窗口）")
    parser.add_argument("--quick", action="store_true", help="--doctor/--self-test 跳过耗时项")
    parser.add_argument("--keep", action="store_true", help="自检保留临时文件")
    parser.add_argument("--force", action="store_true", help="--merge 时忽略已登记检查")
    parser.add_argument("--verify-images", action="store_true",
                        help="--summary 时逐个检查图片是否存在")
    parser.add_argument("--version", action="version",
                        version=credit())
    return parser


def main(argv: list[str] | None = None) -> int:
    force_utf8()
    args = build_parser().parse_args(argv)

    ensure_config_file()
    cfg = load_config(args.config or None)

    # 命令行覆盖配置文件
    if args.output_dir:
        cfg["output_dir"] = args.output_dir
    if args.window_title:
        cfg["window_title"] = args.window_title
    if args.target_fps:
        cfg["target_fps"] = args.target_fps
    if args.no_images:
        cfg["save_images"] = False

    if not args.seconds:
        args.seconds = 3.0 if args.doctor else 10.0

    if args.self_test:
        return cmd_self_test(cfg, args)
    if args.doctor:
        return cmd_doctor(cfg, args)
    if args.web:
        return cmd_web(cfg, args)
    if args.view3d:
        return cmd_view3d(cfg, args)
    if args.simulate:
        return cmd_simulate(cfg, args)
    if args.record:
        return cmd_record(cfg, args)
    if args.probe:
        return cmd_probe(cfg, args)
    if args.list_windows:
        return cmd_list_windows(cfg, args)
    if args.summary:
        return cmd_summary(cfg, args)
    if args.merge:
        return cmd_merge(cfg, args)
    if args.print_config or args.set or args.reset:
        return cmd_config(cfg, args)

    # 默认：图形界面
    try:
        from .gui import run_gui
    except Exception as exc:
        print(f"[错误] 无法加载图形界面: {exc}")
        print("       可以改用命令行模式，例如: python main.py --record")
        return 2
    return run_gui(cfg, args.config or "")
