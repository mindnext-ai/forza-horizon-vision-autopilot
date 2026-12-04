#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""数据集分段修复工具 (2026-08-01)。

背景: 10 次采集被写入同一个 session 名 (manual_lap_01), frame_index 每次
从 0 重新计数, 导致 index.csv 出现大量重复 (session, frame_index) 键与
重复 image_path; 且有 4 行 image_path 为空 (采集时保存队列满被跳过)。

本脚本:
  1. 按 frame_index 重置检测采集段 (与 sessions.txt 计数一致, 共 10 段)
  2. 为每段分配唯一 session 名 (manual_lap_01 .. manual_lap_10, 保持原顺序)
  3. 重写 image_path 为 "<session>_<frame_index:08d>.jpg"
  4. 丢弃 image_path 为空的无效行
  5. 备份原始 index.csv / sessions.txt, 然后用修复结果覆盖
  6. 逐段报告磁盘图片覆盖情况, 并对"部分覆盖"的段给出安全提示

用法:
  python repair_dataset.py
"""
import csv
import datetime
import os
import shutil
import sys

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "dataset")


def load_sessions_txt(path):
    rows = []
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split("\t")
                if parts and parts[0]:
                    rows.append(parts)
    return rows


def main():
    index_path = os.path.join(BASE, "index.csv")
    if not os.path.isfile(index_path):
        sys.exit(f"未找到 {index_path}")
    with open(index_path, encoding="utf-8") as f:
        fieldnames = f.readline().strip().split(",")
    with open(index_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    # ---- 1. 按 frame_index 重置切分采集段 ----
    segs, cur, prev = [], [], -1
    for r in rows:
        fi = int(r["frame_index"])
        if fi < prev and cur:
            segs.append(cur)
            cur = []
        cur.append(r)
        prev = fi
    if cur:
        segs.append(cur)

    meta = load_sessions_txt(os.path.join(BASE, "sessions.txt"))
    if len(meta) != len(segs):
        print(f"[警告] 检测到 {len(segs)} 段, 但 sessions.txt 只有 {len(meta)} 条; 以检测结果为准")
    n = len(segs)
    new_names = [f"manual_lap_{i + 1:02d}" for i in range(n)]

    # ---- 2. 重写 session / image_path, 丢弃空图片行 ----
    out_rows = []
    dropped = 0
    for seg, name in zip(segs, new_names):
        for r in seg:
            if not r.get("image_path"):
                dropped += 1
                continue
            r["session"] = name
            fi = int(r["frame_index"])
            r["image_path"] = f"{name}_{fi:08d}.jpg"
            out_rows.append(r)

    # ---- 3. 备份并写入修复后的 index.csv / sessions.txt ----
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    for target, backup in ((index_path, f"index_backup_{stamp}.csv"),
                           (os.path.join(BASE, "sessions.txt"),
                            f"sessions_backup_{stamp}.txt")):
        if os.path.isfile(target):
            shutil.copy2(target, os.path.join(BASE, backup))
            print(f"[备份] {os.path.basename(target)} -> {backup}")

    with open(index_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(out_rows)

    s_path = os.path.join(BASE, "sessions.txt")
    with open(s_path, "w", encoding="utf-8") as f:
        for i, (seg, name) in enumerate(zip(segs, new_names)):
            m = meta[i] if i < len(meta) else None
            driver = m[1] if m and len(m) > 1 else "user"
            imgs = sum(1 for r in seg if r["image_path"])
            iso = m[4] if m and len(m) > 4 else datetime.datetime.now().isoformat()
            f.write(f"{name}\t{driver}\t{len(seg)}\t{imgs}\t{iso}\n")

    # ---- 4. 逐段图片覆盖报告 ----
    img_dir = os.path.join(BASE, "images")
    on_disk = set(os.listdir(img_dir)) if os.path.isdir(img_dir) else set()
    print(f"\n修复完成: {len(out_rows)} 行 (丢弃空图片行 {dropped} 行), 共 {n} 段")
    print(f"原始文件已备份 (index_backup_{stamp}.csv)")
    print("\n各段图片覆盖情况:")
    total_have = 0
    for i, (seg, name) in enumerate(zip(segs, new_names)):
        paths = [r["image_path"] for r in seg if r["image_path"]]
        have = sum(1 for p in paths if p in on_disk)
        total_have += have
        flag = ""
        if have == 0:
            flag = " [无图片]"
        elif have < len(paths):
            flag = f" [警告: 仅部分覆盖 {have}/{len(paths)}, 时间/数量与 sessions.txt 不符, 慎用]"
        print(f"  {name}: {len(paths)} 帧, 磁盘有 {have} 张{flag}")
    print(f"\n合计: 引用 {sum(len(seg) for seg in segs)} 帧, 磁盘已有 {total_have} 张")
    if total_have < sum(len(seg) for seg in segs):
        print("注意: 磁盘图片仅来自 2026-07-31 18:08 的一次未记录采集,")
        print("      与现有 10 段遥测不对应, 不能被用作训练图片。")
        print("      请重新采集 (collect_data.py) 或从备份恢复每段的图片后再训练。")


if __name__ == "__main__":
    main()
