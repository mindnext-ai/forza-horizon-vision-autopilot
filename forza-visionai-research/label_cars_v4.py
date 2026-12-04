# -*- coding: utf-8 -*-
"""P1b 半自动标注：用 COCO 预训练 YOLOv8n 给 FH4 帧预标注，输出 YOLO 训练目录。

产物:
    ../data/dataset_yolo/images/{train,val}/*.jpg
    ../data/dataset_yolo/labels/{train,val}/*.txt
    ../data/dataset_yolo/data.yaml
之后用 ultralytics 微调:
    yolo detect train data=../data/dataset_yolo/data.yaml model=yolov8n.pt \
        epochs=40 imgsz=320 batch=32 device=0 project=../data/models/run_yolo

用法:
    python label_cars_v4.py --n-frames 2000        # 预标注 2000 帧
    python label_cars_v4.py --sessions manual_lap_16,manual_lap_17
注意: 自动标签是**伪标签**，训练前建议抽查 30~50 张人工修正
（labels/*.txt 可直接用任何 YOLO 标注工具编辑）。
"""

import argparse
import os
import random
import sys

import cv2
import numpy as np
import pandas as pd
import torch

from calibrate_pixood import PackedReader
from detector_v3 import VEHICLE_CLASSES, DEFAULT_WEIGHTS

IMG_W, IMG_H = 320, 180
COCO_TO_YOLO = {2: 0, 3: 1, 5: 2, 7: 3}   # car, motorcycle, bus, truck
CLASS_NAMES = ["car", "motorcycle", "bus", "truck"]


def parse_args():
    p = argparse.ArgumentParser(description="P1b 半自动预标注")
    p.add_argument("--dataset-dir", default="../data/dataset")
    p.add_argument("--out-dir", default="../data/dataset_yolo")
    p.add_argument("--weights", default=DEFAULT_WEIGHTS)
    p.add_argument("--n-frames", type=int, default=2000)
    p.add_argument("--sessions", default="", help="逗号分隔，缺省全部")
    p.add_argument("--conf", type=float, default=0.40)
    p.add_argument("--val-sessions", default="", help="逗号分隔，缺省随机 15%")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def main():
    args = parse_args()
    from ultralytics import YOLO
    model = YOLO(args.weights)
    store = PackedReader(os.path.join(args.dataset_dir,
                                      f"images_packed_{IMG_W}x{IMG_H}"))
    df = pd.read_csv(os.path.join(args.dataset_dir, "index.csv"),
                     usecols=["session", "frame_index", "image_path"])
    df = df[df["image_path"].isin(store.idx)]
    if args.sessions:
        keep = set(args.sessions.split(","))
        df = df[df["session"].isin(keep)]
    df = df.sample(min(args.n_frames, len(df)),
                   random_state=args.seed).reset_index(drop=True)

    val_sessions = set(args.val_sessions.split(",")) if args.val_sessions else None
    rng = random.Random(args.seed)
    for sub in ("images/train", "labels/train", "images/val", "labels/val"):
        os.makedirs(os.path.join(args.out_dir, sub), exist_ok=True)

    n_img = n_box = 0
    for i, r in df.iterrows():
        img = store.get_rgb(r.image_path)                    # RGB
        bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        res = model.predict(bgr, imgsz=320, verbose=False,
                            device=args.device, conf=args.conf,
                            classes=list(VEHICLE_CLASSES))
        boxes = []
        if res and len(res[0].boxes):
            for b in res[0].boxes:
                x1, y1, x2, y2 = b.xyxy[0].tolist()
                coco_cls = int(b.cls[0])
                if coco_cls not in COCO_TO_YOLO:
                    continue
                cx = (x1 + x2) / 2 / IMG_W
                cy = (y1 + y2) / 2 / IMG_H
                w = (x2 - x1) / IMG_W
                h = (y2 - y1) / IMG_H
                boxes.append((COCO_TO_YOLO[coco_cls], cx, cy, w, h))
        is_val = (r.session in val_sessions) if val_sessions is not None \
            else (rng.random() < 0.15)
        split = "val" if is_val else "train"
        cv2.imwrite(os.path.join(args.out_dir, f"images/{split}", r.image_path),
                    bgr)
        with open(os.path.join(args.out_dir, f"labels/{split}",
                               r.image_path.replace(".jpg", ".txt")),
                  "w", encoding="utf-8") as f:
            for cls, cx, cy, w, h in boxes:
                f.write(f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")
        n_img += 1
        n_box += len(boxes)
        if (i + 1) % 100 == 0:
            print(f"[标注] {i+1}/{len(df)}  图像 {n_img}  框 {n_box}")

    with open(os.path.join(args.out_dir, "data.yaml"), "w",
              encoding="utf-8") as f:
        f.write(f"path: {os.path.abspath(args.out_dir)}\n"
                f"train: images/train\nval: images/val\n"
                f"nc: {len(CLASS_NAMES)}\nnames: {CLASS_NAMES}\n")
    print(f"\n[标注] 完成: {n_img} 图 / {n_box} 框 -> {args.out_dir}")
    print("[标注] 抽查修正后微调:")
    print(f"  yolo detect train data={os.path.abspath(args.out_dir)}/data.yaml "
          f"model={args.weights} epochs=40 imgsz=320 batch=32 device=0 "
          f"project=../data/models/run_yolo")


if __name__ == "__main__":
    sys.exit(main())
