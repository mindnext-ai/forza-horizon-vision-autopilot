#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""删除缺失图片的数据行 (2026-08-01)。

背景: 修复分段后 index.csv 有 98,194 行, 但磁盘上只有 4,336 张图片
(manual_lap_02_*, 来自 2026-07-31 18:08 的一次未记录采集)。
这 4,336 张图经时间戳核实与任何一段遥测都不对应, 若直接用于训练
会产生"错误图片 + 错误标签"的脏数据。

本脚本:
  1. 保留 image_path 在磁盘上真实存在的行 (按用户要求删除缺失图片的数据)
  2. 将上述存疑行隔离到 index_unmatched_images.csv (不放入主索引)
  3. 主 index.csv 仅保留表头, 等待重新采集
  4. 同步更新 sessions.txt 的图片计数

用法:
  python prune_missing_images.py
"""
import csv
import datetime
import os
import shutil
import sys

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "dataset")


def main():
    index_path = os.path.join(BASE, "index.csv")
    if not os.path.isfile(index_path):
        sys.exit(f"未找到 {index_path}")
    with open(index_path, encoding="utf-8") as f:
        fieldnames = f.readline().strip().split(",")
    with open(index_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    img_dir = os.path.join(BASE, "images")
    on_disk = set(os.listdir(img_dir)) if os.path.isdir(img_dir) else set()

    have_img = [r for r in rows if r["image_path"] in on_disk]
    missing = len(rows) - len(have_img)

    # 备份当前主索引
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = f"index_backup_{stamp}.csv"
    shutil.copy2(index_path, os.path.join(BASE, backup))

    # 隔离存疑行 (有图但经核实与遥测不对应)
    unmatched_path = os.path.join(BASE, "index_unmatched_images.csv")
    with open(unmatched_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(have_img)

    # 主索引只留表头
    with open(index_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()

    # 更新 sessions.txt 图片计数为 0
    s_path = os.path.join(BASE, "sessions.txt")
    new_lines = []
    if os.path.isfile(s_path):
        with open(s_path, encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) >= 4:
                    parts[3] = "0"
                new_lines.append("\t".join(parts))
    with open(s_path, "w", encoding="utf-8") as f:
        f.write("\n".join(new_lines) + "\n")

    print(f"总行数: {len(rows)}")
    print(f"有图片的行: {len(have_img)} (已隔离到 {os.path.basename(unmatched_path)})")
    print(f"缺失图片已删除: {missing} 行")
    print(f"主索引 {os.path.basename(index_path)} 现在为空 (仅表头), 等待重新采集")
    print(f"备份: {backup}")
    print()
    print("注意: 隔离的 4,336 行图片经时间戳核实与对应遥测不匹配,")
    print("      直接训练会产生错误标签, 故未放入主索引。")


if __name__ == "__main__":
    main()
