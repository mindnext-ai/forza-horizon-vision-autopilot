# -*- coding: utf-8 -*-
"""游戏画面捕获。

设计沿用了主项目 collect_data.py 里踩过坑之后的三条结论：

1. **必须在子进程里捕获**（2026-08-01 修复）
   windows-capture 在游戏高帧率下高频回调，回调里的 numpy/OpenCV 会长时间
   独占主进程 GIL，导致 UDP 遥测收不到、采集帧率暴跌到 1~3fps。
   放进子进程后主进程只从队列取小图，遥测完全不受影响。

2. **必须两段式缩放**（2026-08-03 修复）
   对只读 BGRA 帧直接 INTER_AREA 缩到 320x180，在 2K/4K 下单帧要 25~40ms，
   捕获线程跟不上游戏帧率。先 INTER_LINEAR 缩到 640x360，再 INTER_AREA
   缩到 320x180，单帧只要 0.3~0.5ms。

3. **必须 ascontiguousarray**（2026-08-01 修复）
   windows-capture 给的是只读、非连续内存视图，直接交给 cv2 会静默失败。
"""

from __future__ import annotations

import collections
import multiprocessing as mp
import sys
import threading
import time

import numpy as np

# 子进程状态码
_STATUS_READY = "ready"
_STATUS_ERROR = "error"
_STATUS_CLOSED = "closed"

# 这条报错最容易被误解成"代码坏了"，其实几乎都是环境问题，所以补一句指引。
_CAPTURE_HINT = (
    "（这不是程序 bug：Windows 的画面捕获接口在该环境下被拒绝。"
    "常见原因：程序运行在受限/沙箱目录、被安全软件拦截、或游戏处于独占全屏。"
    "把本程序放到普通本地目录（如 D:\\MindNextCollector）并以窗口化模式运行即可）"
)


def explain_capture_error(message: str) -> str:
    """给底层捕获报错补上人能看懂的排查方向。"""
    if "GraphicsCaptureItem" in message or "GraphicsCapture" in message:
        return message + _CAPTURE_HINT
    return message


def process_frame(frame_buffer, out_w: int, out_h: int):
    """把 windows-capture 的只读 BGRA 原始帧转成 out_w x out_h 的连续 BGR 数组。

    这是整个采集链路里最热的一段代码，做成纯函数是为了能脱离
    多进程直接测（多进程队列在受限环境下不可用）。

    两段式缩放（2026-08-03 修复）：直接对只读 BGRA 视图做 INTER_AREA
    缩到 320x180，在 2K/4K 下单帧要 25~40ms，捕获线程跟不上游戏帧率。
    先 INTER_LINEAR 到 2 倍尺寸、再 INTER_AREA 到目标，单帧只要 0.3~0.5ms。
    """
    import cv2

    mid = cv2.resize(frame_buffer, (out_w * 2, out_h * 2),
                     interpolation=cv2.INTER_LINEAR)
    small = cv2.resize(mid, (out_w, out_h), interpolation=cv2.INTER_AREA)
    # 必须复制成连续可写内存：windows-capture 给的是只读非连续视图，
    # 直接交给 cv2 编码会静默失败
    return np.ascontiguousarray(small[:, :, :3])


def _capture_worker(window_title, window_hwnd, out_w, out_h,
                    minimum_update_interval, frame_queue, stats, status_queue):
    """捕获子进程入口（必须是模块级函数，spawn 才能 pickle）。"""
    try:
        from windows_capture import InternalCaptureControl, WindowsCapture, Frame
    except BaseException as exc:  # 依赖缺失也要把原因回传主进程
        try:
            status_queue.put((_STATUS_ERROR, f"导入捕获依赖失败: {exc}"))
        except Exception:
            pass
        return

    kwargs = dict(
        cursor_capture=False,
        draw_border=False,
        minimum_update_interval=minimum_update_interval,
    )
    if window_hwnd:
        kwargs["window_hwnd"] = int(window_hwnd)
    elif window_title:
        kwargs["window_name"] = window_title
    else:
        try:
            status_queue.put((_STATUS_ERROR, "既没有窗口标题也没有窗口句柄"))
        except Exception:
            pass
        return

    try:
        cap = WindowsCapture(**kwargs)
    except BaseException as exc:
        try:
            status_queue.put((_STATUS_ERROR,
                              f"创建捕获对象失败: {explain_capture_error(str(exc))}"))
        except Exception:
            pass
        return

    @cap.event
    def on_frame_arrived(frame: Frame, capture_control: InternalCaptureControl):
        try:
            if stats is not None and stats[3] == 0:
                stats[3], stats[4] = int(frame.width), int(frame.height)
            small = process_frame(frame.frame_buffer, out_w, out_h)
            try:
                frame_queue.put_nowait(small)
                if stats is not None:
                    stats[0] += 1
            except Exception:
                if stats is not None:
                    stats[1] += 1        # 队列丢帧
        except Exception as exc:
            if stats is not None:
                stats[2] += 1            # 帧处理错误
                if stats[2] <= 3:
                    sys.stderr.write(f"[capture] 帧处理失败: {exc}\n")

    @cap.event
    def on_closed():
        try:
            status_queue.put((_STATUS_CLOSED, "窗口已关闭"))
        except Exception:
            pass

    try:
        status_queue.put((_STATUS_READY, "捕获已启动"))
    except Exception:
        pass

    try:
        cap.start()
    except BaseException as exc:
        message = str(exc)
        # Ctrl+C 会同时发给主进程和子进程，属正常关闭
        if isinstance(exc, KeyboardInterrupt) or "KeyboardInterrupt" in message:
            return
        message = explain_capture_error(message)
        try:
            status_queue.put((_STATUS_ERROR, f"捕获启动失败: {message}"))
        except Exception:
            sys.stderr.write(f"[capture] 捕获启动失败: {message}\n")


class CaptureProcess:
    """窗口捕获子进程的薄封装。"""

    def __init__(self, window_title: str = "", window_hwnd: int = 0,
                 size: tuple[int, int] = (320, 180), queue_size: int = 32,
                 minimum_update_interval: int = 16):
        self.window_title = window_title or ""
        self.window_hwnd = int(window_hwnd or 0)
        self.size = (int(size[0]), int(size[1]))
        self.queue_size = max(4, int(queue_size))
        self.minimum_update_interval = max(1, int(minimum_update_interval))

        self._ctx = mp.get_context("spawn")
        try:
            self._queue = self._ctx.Queue(maxsize=self.queue_size)
            self._status = self._ctx.Queue(maxsize=32)
        except Exception as exc:
            # Windows 上 multiprocessing 队列靠命名管道实现；安全软件或
            # 受限运行环境可能直接拒绝创建，这里换成能看懂的提示。
            raise RuntimeError(
                f"无法创建采集进程的通信通道: {exc}。"
                "常见原因：安全软件/沙箱拦截了进程间通信。"
                "可先关闭安全软件的进程防护，或改用"
                "「不保存画面」模式只采集遥测。") from exc
        # captured / queue_dropped / errors / src_w / src_h
        self._stats = self._ctx.Array("q", [0, 0, 0, 0, 0], lock=True)
        self._proc = None
        self._start_error = ""

    # ---------------------------------------------------------- 生命周期

    def start(self, timeout: float = 8.0) -> bool:
        """启动子进程并等待它报告就绪；返回是否成功。"""
        if self._proc is not None:
            return True
        self._proc = self._ctx.Process(
            target=_capture_worker,
            args=(self.window_title, self.window_hwnd, self.size[0], self.size[1],
                  self.minimum_update_interval, self._queue, self._stats, self._status),
            daemon=True,
            name="fh-capture",
        )
        self._proc.start()

        deadline = time.time() + max(0.5, timeout)
        while time.time() < deadline:
            if not self._proc.is_alive():
                # 子进程退出了，尽量取回原因
                message = self._drain_status()
                self._start_error = message or "捕获子进程异常退出"
                self._proc = None
                return False
            status = self._poll_status(timeout=0.2)
            if status is not None:
                kind, message = status
                if kind == _STATUS_READY:
                    return True
                if kind == _STATUS_ERROR:
                    self._start_error = message
                    self.stop()
                    return False
                if kind == _STATUS_CLOSED:
                    self._start_error = message
                    self.stop()
                    return False
        self._start_error = f"等待捕获就绪超时 ({timeout:.0f}s)"
        self.stop()
        return False

    def stop(self, join_timeout: float = 2.0) -> None:
        proc, self._proc = self._proc, None
        if proc is not None and proc.is_alive():
            proc.terminate()
            proc.join(timeout=join_timeout)
        try:
            while True:
                self._queue.get_nowait()
        except Exception:
            pass

    # ---------------------------------------------------------- 取帧 / 状态

    def get_frame(self):
        """取最新一帧（320x180 BGR）；队列空时返回 None。"""
        latest = None
        while True:
            try:
                latest = self._queue.get_nowait()
            except Exception:
                break
        return latest

    def stats(self) -> dict:
        return {
            "captured": int(self._stats[0]),
            "queue_dropped": int(self._stats[1]),
            "errors": int(self._stats[2]),
            "source_width": int(self._stats[3]),
            "source_height": int(self._stats[4]),
        }

    def is_alive(self) -> bool:
        return self._proc is not None and self._proc.is_alive()

    @property
    def start_error(self) -> str:
        return self._start_error

    def poll_events(self) -> list[tuple[str, str]]:
        """取出启动之后子进程上报的事件（错误 / 窗口关闭）。

        启动成功之后子进程仍可能出错（窗口被关、原生捕获失败等）。
        这些消息必须有人读走，否则现场只留下"一帧都没有"这种没有信息量的现象。
        """
        events: list[tuple[str, str]] = []
        try:
            while True:
                events.append(self._status.get_nowait())
        except Exception:
            pass
        return events

    # ---------------------------------------------------------- 内部

    def _poll_status(self, timeout: float):
        try:
            return self._status.get(timeout=timeout)
        except Exception:
            return None

    def _drain_status(self) -> str:
        message = ""
        try:
            while True:
                kind, text = self._status.get_nowait()
                if kind == _STATUS_ERROR:
                    message = text
        except Exception:
            pass
        return message


class FrameSource:
    """CaptureProcess + 后台泵线程 + 最新帧缓存。

    泵线程持续把子进程队列里的帧搬到 self._latest，让使用者
    （采集主循环 / 界面预览）随时能拿到"当前最新画面"而不会积压队列。
    """

    def __init__(self, window_title: str = "", window_hwnd: int = 0,
                 size: tuple[int, int] = (320, 180), queue_size: int = 32,
                 minimum_update_interval: int = 16):
        self._capture = CaptureProcess(
            window_title=window_title,
            window_hwnd=window_hwnd,
            size=size,
            queue_size=queue_size,
            minimum_update_interval=minimum_update_interval,
        )
        self._lock = threading.Lock()
        self._latest = None
        self._running = False
        self._pump = None
        self._frames_seen = 0
        self._last_frame_time = 0.0
        self._events: collections.deque = collections.deque(maxlen=20)
        self._last_error = ""

    def start(self, timeout: float = 8.0) -> tuple[bool, str]:
        ok = self._capture.start(timeout=timeout)
        if not ok:
            return False, self._capture.start_error
        self._running = True
        self._pump = threading.Thread(target=self._pump_loop, daemon=True,
                                      name="fh-capture-pump")
        self._pump.start()
        return True, ""

    def _pump_loop(self) -> None:
        while self._running:
            # 先收掉子进程上报的事件，别让失败原因烂在队列里
            for kind, message in self._capture.poll_events():
                if kind == _STATUS_READY:
                    continue
                with self._lock:
                    self._events.append((kind, message))
                    if kind in (_STATUS_ERROR, _STATUS_CLOSED):
                        self._last_error = message
            frame = self._capture.get_frame()
            if frame is not None:
                with self._lock:
                    self._latest = frame
                    self._frames_seen += 1
                    self._last_frame_time = time.time()
            else:
                time.sleep(0.001)

    def last_error(self) -> str:
        """捕获过程中的最近一次错误；空串表示没有。"""
        with self._lock:
            return self._last_error

    def events(self) -> list[tuple[str, str]]:
        with self._lock:
            return list(self._events)

    def latest(self):
        with self._lock:
            return self._latest

    def latest_age(self) -> float:
        """最新帧距现在多少秒；从未收到帧时返回 -1。"""
        with self._lock:
            if self._last_frame_time <= 0:
                return -1.0
            return time.time() - self._last_frame_time

    def stats(self) -> dict:
        stats = self._capture.stats()
        stats["alive"] = self._capture.is_alive()
        return stats

    def is_alive(self) -> bool:
        return self._running and self._capture.is_alive()

    def stop(self) -> None:
        self._running = False
        if self._pump is not None:
            self._pump.join(timeout=1.5)
            self._pump = None
        self._capture.stop()
        with self._lock:
            self._latest = None
