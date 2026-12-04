# -*- coding: utf-8 -*-
"""Windows 逐像素 Alpha 透明叠加层（UpdateLayeredWindow）。

与 tkinter "透明色键控" 不同：本模块让叠加窗口只显示"有内容的像素"，
其余像素完全透明，真实游戏画面直接透出；有内容处支持半透明（alpha）。

用法：
    show(hwnd, bgra_premult, x, y, w, h)
      bgra_premult: (h, w, 4) uint8，BGRA 且颜色已按 alpha 预乘。
"""

import ctypes
from ctypes import wintypes

import numpy as np

gdi32 = ctypes.windll.gdi32
user32 = ctypes.windll.user32

ULW_ALPHA = 0x00000002
AC_SRC_OVER = 0x00
AC_SRC_ALPHA = 0x01
DIB_RGB_COLORS = 0
BI_RGB = 0
WS_POPUP = 0x80000000
WS_VISIBLE = 0x10000000
WS_EX_LAYERED = 0x00080000
WS_EX_TRANSPARENT = 0x00000020
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_NOACTIVATE = 0x08000000
WS_EX_TOPMOST = 0x00000008


class BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD),
        ("biWidth", ctypes.c_long),
        ("biHeight", ctypes.c_long),
        ("biPlanes", wintypes.WORD),
        ("biBitCount", wintypes.WORD),
        ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD),
        ("biXPelsPerMeter", ctypes.c_long),
        ("biYPelsPerMeter", ctypes.c_long),
        ("biClrUsed", wintypes.DWORD),
        ("biClrImportant", wintypes.DWORD),
    ]


class BITMAPINFO(ctypes.Structure):
    _fields_ = [("bmiHeader", BITMAPINFOHEADER),
                ("bmiColors", wintypes.DWORD * 3)]


class BLENDFUNCTION(ctypes.Structure):
    _fields_ = [
        ("BlendOp", ctypes.c_byte),
        ("BlendFlags", ctypes.c_byte),
        ("SourceConstantAlpha", ctypes.c_byte),
        ("AlphaFormat", ctypes.c_byte),
    ]


gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
gdi32.CreateCompatibleDC.restype = wintypes.HDC
gdi32.CreateDIBSection.argtypes = [
    wintypes.HDC, ctypes.POINTER(BITMAPINFO), wintypes.UINT,
    ctypes.POINTER(ctypes.c_void_p), wintypes.HANDLE, wintypes.DWORD,
]
gdi32.CreateDIBSection.restype = wintypes.HBITMAP
gdi32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
gdi32.SelectObject.restype = wintypes.HGDIOBJ
gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
gdi32.DeleteDC.argtypes = [wintypes.HDC]
user32.GetDC.argtypes = [wintypes.HWND]
user32.GetDC.restype = wintypes.HDC
user32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
user32.UpdateLayeredWindow.argtypes = [
    wintypes.HWND, wintypes.HDC,
    ctypes.POINTER(wintypes.POINT), ctypes.POINTER(wintypes.SIZE),
    wintypes.HDC, ctypes.POINTER(wintypes.POINT), wintypes.DWORD,
    ctypes.POINTER(BLENDFUNCTION), wintypes.DWORD,
]
user32.UpdateLayeredWindow.restype = wintypes.BOOL
user32.CreateWindowExW.argtypes = [
    wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    wintypes.HWND, wintypes.HMENU, wintypes.HINSTANCE, wintypes.LPVOID,
]
user32.CreateWindowExW.restype = wintypes.HWND
user32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
user32.GetModuleHandleW.restype = wintypes.HMODULE
user32.DestroyWindow.argtypes = [wintypes.HWND]


def create_overlay_window(x=0, y=0, w=1, h=1):
    """创建纯 Win32 分层透明窗口（无 tkinter），返回 hwnd；失败返回 0。"""
    ex_style = (WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW
                | WS_EX_NOACTIVATE | WS_EX_TOPMOST)
    hinst = user32.GetModuleHandleW(None)
    return user32.CreateWindowExW(
        ex_style, "STATIC", None, WS_POPUP | WS_VISIBLE,
        x, y, w, h, None, None, hinst, None)


def destroy_overlay_window(hwnd):
    if hwnd:
        user32.DestroyWindow(hwnd)


def show(hwnd, bgra_premult, x, y, w, h):
    """把预乘 BGRA 图像画到 hwnd 上；其余区域保持透明。"""
    if hwnd == 0 or w <= 0 or h <= 0:
        return
    hdc_screen = user32.GetDC(0)
    hdc_mem = gdi32.CreateCompatibleDC(hdc_screen)
    bmi = BITMAPINFO()
    bmi.bmiHeader.biSize = ctypes.sizeof(BITMAPINFOHEADER)
    bmi.bmiHeader.biWidth = w
    bmi.bmiHeader.biHeight = -h  # 自顶向下
    bmi.bmiHeader.biPlanes = 1
    bmi.bmiHeader.biBitCount = 32
    bmi.bmiHeader.biCompression = BI_RGB
    bits = ctypes.c_void_p()
    hbmp = gdi32.CreateDIBSection(
        hdc_screen, ctypes.byref(bmi), DIB_RGB_COLORS,
        ctypes.byref(bits), None, 0)
    if not hbmp or not bits.value:
        gdi32.DeleteDC(hdc_mem)
        user32.ReleaseDC(0, hdc_screen)
        return
    gdi32.SelectObject(hdc_mem, hbmp)
    data = np.ascontiguousarray(bgra_premult, dtype=np.uint8)
    ctypes.memmove(bits.value, data.tobytes(), w * h * 4)
    bf = BLENDFUNCTION(AC_SRC_OVER, 0, 0, AC_SRC_ALPHA)
    pt_dst = wintypes.POINT(x, y)
    pt_src = wintypes.POINT(0, 0)
    sz = wintypes.SIZE(w, h)
    user32.UpdateLayeredWindow(
        hwnd, hdc_screen, ctypes.byref(pt_dst), ctypes.byref(sz),
        hdc_mem, ctypes.byref(pt_src), 0, ctypes.byref(bf), ULW_ALPHA)
    gdi32.DeleteObject(hbmp)
    gdi32.DeleteDC(hdc_mem)
    user32.ReleaseDC(0, hdc_screen)
