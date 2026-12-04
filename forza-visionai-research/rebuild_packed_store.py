# -*- coding: utf-8 -*-
"""重建打包图像库（data/dataset/images_packed_320x180.bin）。
仅使用 paths.json 中的有效路径（16+17+18，128,491 张），全部经训练校验可解码。
用法: python rebuild_packed_store.py
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_v4 import IMG_HEIGHT, IMG_WIDTH, PackedJpegStore


def main():
    base = os.path.normpath(os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "data", "dataset"))
    prefix = os.path.join(base, f"images_packed_{IMG_WIDTH}x{IMG_HEIGHT}")
    paths_json = f"{prefix}.paths.json"
    with open(paths_json, "r", encoding="utf-8") as f:
        paths = json.load(f)
    print(f"[rebuild] 有效路径 {len(paths)} 张，强制重建打包库")
    for ext in (".bin", ".offsets.npy"):
        p = f"{prefix}{ext}"
        if os.path.exists(p):
            os.remove(p)
            print(f"[rebuild] 已删除旧文件 {os.path.basename(p)}")
    store = PackedJpegStore(
        os.path.join(base, "images"), paths, None, prefix)
    # 触发一次读取校验（顺序读全部偏移，确认 blob 完整）
    n = 0
    for p in paths:
        img = store.get(p)
        if img is None or img.size == 0:
            raise SystemExit(f"[rebuild] 校验失败: {p}")
        n += 1
        if n % 20000 == 0:
            print(f"[rebuild] 校验 {n}/{len(paths)}")
    print(f"[rebuild] 完成并全量校验通过: {n} 张")


if __name__ == "__main__":
    main()
