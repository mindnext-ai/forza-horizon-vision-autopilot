# -*- coding: utf-8 -*-
"""游戏窗口自动识别。

换一台电脑后，游戏的窗口标题可能完全不同：
    极限竞速：地平线 4 / 极限竞速:地平线5 / 极限竞速：地平线 6
    Forza Horizon 4 / Forza Horizon 5 / Forza Horizon 6
    ForzaHorizon4 / FORZA HORIZON 5 (Microsoft Store 版)

所以这里不写死标题，而是枚举系统里所有可见窗口，按关键字 + 代数打分，
挑出最可能是游戏的窗口，并把 HWND 交给 windows-capture
（用 HWND 捕获比用标题匹配可靠得多，标题里有全角/半角冒号也不会错）。
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import os
import re
import unicodedata
from dataclasses import dataclass, field

_user32 = ctypes.windll.user32

# 本工具自身窗口的标题关键字，避免把自己识别成游戏
_SELF_KEYWORDS = ("数据采集", "data collector", "visionai", "mindnext")

# 系列关键字 -> 代数
_GEN_PATTERNS = [
    (re.compile(r"forzahorizon(\d)"), lambda m: f"FH{m.group(1)}"),
    (re.compile(r"极限竞速地平线(\d)"), lambda m: f"FH{m.group(1)}"),
    (re.compile(r"地平线(\d)"), lambda m: f"FH{m.group(1)}"),
]
_SERIES_PATTERNS = [
    re.compile(r"forzahorizon"),
    re.compile(r"极限竞速"),
    re.compile(r"地平线"),
]


def normalize_title(title: str) -> str:
    """归一化标题：全角转半角、去掉空白与常见分隔符、转小写。

    '极限竞速：地平线 4' -> '极限竞速地平线4'
    'Forza Horizon 5'   -> 'forzahorizon5'
    """
    if not title:
        return ""
    text = unicodedata.normalize("NFKC", title).lower()
    for ch in (" ", "\t", ":", "-", "_", "·", ".", "™", "®"):
        text = text.replace(ch, "")
    return text.strip()


@dataclass
class WindowInfo:
    hwnd: int
    title: str
    pid: int = 0
    process: str = ""
    width: int = 0
    height: int = 0
    minimized: bool = False
    generation: str = ""
    score: int = 0
    matched: bool = False
    reasons: list[str] = field(default_factory=list)

    @property
    def label(self) -> str:
        gen = f" [{self.generation}]" if self.generation else ""
        size = f" ({self.width}x{self.height})" if self.width else ""
        flag = " ⚠最小化" if self.minimized else ""
        return f"{self.title}{gen}{size}{flag}"


# ---------------------------------------------------------------- 枚举

def _window_text(hwnd: int) -> str:
    length = _user32.GetWindowTextLengthW(hwnd)
    if length <= 0:
        return ""
    buf = ctypes.create_unicode_buffer(length + 1)
    _user32.GetWindowTextW(hwnd, buf, length + 1)
    return buf.value


def _process_name(pid: int) -> str:
    """用 QueryFullProcessImageNameW 取进程名（不需要额外依赖）。"""
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    kernel32 = ctypes.windll.kernel32
    handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        return ""
    try:
        size = wt.DWORD(1024)
        buf = ctypes.create_unicode_buffer(size.value)
        if kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
            return os.path.basename(buf.value)
    finally:
        kernel32.CloseHandle(handle)
    return ""


def _window_rect(hwnd: int) -> tuple[int, int]:
    rect = wt.RECT()
    if _user32.GetClientRect(hwnd, ctypes.byref(rect)):
        return int(rect.right - rect.left), int(rect.bottom - rect.top)
    return 0, 0


def enumerate_windows(include_untitled: bool = False) -> list[WindowInfo]:
    """枚举所有顶层窗口。"""
    results: list[WindowInfo] = []
    enum_proc = ctypes.WINFUNCTYPE(ctypes.c_bool, wt.HWND, wt.LPARAM)

    def _callback(hwnd, _lparam):
        if not _user32.IsWindowVisible(hwnd):
            return True
        title = _window_text(hwnd)
        if not title and not include_untitled:
            return True

        pid = wt.DWORD()
        _user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        width, height = _window_rect(hwnd)
        results.append(WindowInfo(
            hwnd=int(hwnd),
            title=title,
            pid=int(pid.value),
            process=_process_name(int(pid.value)),
            width=width,
            height=height,
            minimized=bool(_user32.IsIconic(hwnd)),
        ))
        return True

    _user32.EnumWindows(enum_proc(_callback), 0)
    return results


# ---------------------------------------------------------------- 识别

def classify(title: str) -> tuple[bool, str]:
    """判断标题是否属于极限竞速系列，并推断代数。"""
    norm = normalize_title(title)
    if not norm:
        return False, ""
    if any(k in norm for k in _SELF_KEYWORDS):
        return False, ""

    generation = ""
    for pattern, maker in _GEN_PATTERNS:
        m = pattern.search(norm)
        if m:
            generation = maker(m)
            break

    series_hit = any(p.search(norm) for p in _SERIES_PATTERNS)
    # 有代数但没命中系列关键字时，只在标题确实含 forza/极限竞速/地平线时才算命中
    return series_hit, generation


def score_window(win: WindowInfo) -> WindowInfo:
    """给窗口打分，分数越高越可能是当前正在跑的游戏。"""
    matched, generation = classify(win.title)
    norm = normalize_title(win.title)
    score = 0
    reasons: list[str] = []

    if matched:
        score += 100
        reasons.append("命中极限竞速系列关键字")
        if generation:
            score += 20
            reasons.append(f"识别代数 {generation}")
        if "forzahorizon" in norm:
            score += 10
            reasons.append("英文标题")
        if not win.minimized:
            score += 15
            reasons.append("窗口未最小化")
        if win.width >= 640 and win.height >= 360:
            score += 10
            reasons.append(f"客户区 {win.width}x{win.height}")
        else:
            score -= 10
            reasons.append("客户区偏小，可能是启动器/菜单")
        if re.search(r"forzahorizon\d", norm) or re.search(r"地平线\d", norm):
            score += 5

    win.matched = matched
    win.generation = generation
    win.score = score
    win.reasons = reasons
    return win


def detect_game_windows() -> list[WindowInfo]:
    """返回按可能性排序的游戏窗口列表（只含命中的）。"""
    scored = [score_window(w) for w in enumerate_windows()]
    hits = [w for w in scored if w.matched]
    hits.sort(key=lambda w: (-w.score, -w.width * w.height))
    return hits


def all_windows_sorted() -> list[WindowInfo]:
    """所有可见窗口，游戏窗口排最前（供用户手动选择）。"""
    scored = [score_window(w) for w in enumerate_windows()]
    scored.sort(key=lambda w: (-w.score, w.title.lower()))
    return scored


def resolve_window(title_hint: str = "") -> WindowInfo | None:
    """按用户给定的标题关键字或自动识别结果选出一个窗口。

    title_hint 为空 -> 自动识别；
    title_hint 非空 -> 先做包含匹配，匹配不到则精确判断是否系列窗口。
    """
    windows = all_windows_sorted()

    if title_hint:
        target = normalize_title(title_hint)
        # 1) 归一化后包含匹配（容忍全角冒号/空格差异）
        for win in windows:
            norm = normalize_title(win.title)
            if norm and (target in norm or norm in target):
                return score_window(win)
        # 2) 退化为子串匹配
        lowered = title_hint.lower()
        for win in windows:
            if lowered in win.title.lower():
                return score_window(win)
        return None

    hits = [w for w in windows if w.matched]
    return hits[0] if hits else None


def describe_detection() -> str:
    """生成一段可读的识别结果说明（诊断报告用）。"""
    hits = detect_game_windows()
    if not hits:
        return "未发现极限竞速系列窗口（请确认游戏已启动并进入比赛）"
    lines = [f"发现 {len(hits)} 个候选窗口："]
    for win in hits:
        lines.append(f"  - {win.label}  hwnd={win.hwnd} pid={win.pid} "
                     f"进程={win.process or '?'} 评分={win.score}")
    return "\n".join(lines)
