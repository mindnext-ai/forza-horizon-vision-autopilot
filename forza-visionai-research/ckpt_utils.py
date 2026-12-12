# -*- coding: utf-8 -*-
"""公共索引解析、检查点安全选择与反序列化工具（从多脚本统一抽离）。"""

import glob
import hashlib
import json
import os
import re
import tempfile

import numpy as np
import torch


def file_sha256(path: str, chunk_size: int = 1 << 20) -> str:
    """计算文件 SHA-256 十六进制摘要。"""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def atomic_write_bytes(path: str, writer_fn):
    """使用 mkstemp(O_CREAT|O_EXCL) 在目标目录写入临时文件，fsync 并关闭句柄后原子替换。"""
    abs_path = os.path.abspath(path)
    parent = os.path.dirname(abs_path)
    os.makedirs(parent, exist_ok=True)
    base = os.path.basename(abs_path)
    fd, tmp_path = tempfile.mkstemp(dir=parent, prefix=f".{base}.", suffix=".tmp")
    closed = False
    try:
        with os.fdopen(fd, "wb") as f:
            writer_fn(f)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass
        closed = True
        os.replace(tmp_path, abs_path)
    except BaseException:
        if not closed:
            try:
                os.close(fd)
            except OSError:
                pass
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


def atomic_torch_save(obj, path: str):
    """安全原子保存 PyTorch 检查点。"""
    atomic_write_bytes(path, lambda f: torch.save(obj, f))


def atomic_json_save(obj, path: str):
    """安全原子保存 UTF-8 JSON 文件。"""
    payload = json.dumps(obj, ensure_ascii=False, indent=2).encode("utf-8")
    atomic_write_bytes(path, lambda f: f.write(payload))


def atomic_numpy_save(arr, path: str):
    """安全原子保存 NumPy .npy 数组。"""
    atomic_write_bytes(path, lambda f: np.save(f, arr))


def atomic_text_save(text_or_writer, path: str, encoding: str = "utf-8"):
    """安全原子保存文本或 CSV（接受 str 或 writer_fn(text_io)）。"""
    abs_path = os.path.abspath(path)
    parent = os.path.dirname(abs_path)
    os.makedirs(parent, exist_ok=True)
    base = os.path.basename(abs_path)
    fd, tmp_path = tempfile.mkstemp(dir=parent, prefix=f".{base}.", suffix=".tmp")
    closed = False
    try:
        with os.fdopen(fd, "w", encoding=encoding, newline="") as f:
            if callable(text_or_writer):
                text_or_writer(f)
            else:
                f.write(text_or_writer)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass
        closed = True
        os.replace(tmp_path, abs_path)
    except BaseException:
        if not closed:
            try:
                os.close(fd)
            except OSError:
                pass
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


def resolve_index_path(dataset_dir: str, index_file: str = "auto") -> str:
    """auto 模式下优先选用最新且非空的 index_clean.csv，若已过期或为空则告警回退 index.csv。"""
    if index_file == "auto":
        clean_path = os.path.join(dataset_dir, "index_clean.csv")
        raw_path = os.path.join(dataset_dir, "index.csv")
        if os.path.isfile(clean_path):
            clean_empty = os.path.getsize(clean_path) == 0
            stale = (
                os.path.isfile(raw_path)
                and os.path.getmtime(raw_path) > os.path.getmtime(clean_path)
            )
            if not clean_empty and not stale:
                return clean_path
            reason = "为空" if clean_empty else "早于 index.csv（可能已追加新帧）"
            print(
                f"[警告] {clean_path} {reason}，自动回退使用 {raw_path}；建议重跑 filter_ood_frames.py",
                flush=True,
            )
            if os.path.isfile(raw_path):
                return raw_path
            return clean_path
        return raw_path
    if os.path.isabs(index_file):
        return index_file
    return os.path.join(dataset_dir, index_file)


def select_checkpoint(model_dir: str, model_file: str = None):
    """从 model_dir 选出权重文件，返回 (ckpt_path_or_None, has_best_hint)。

    按 v4 -> v3 -> 原版顺序优先匹配带数字后缀的最大 epoch 权重；
    忽略 model_v4_best.pt / model_v4_stopped.pt 等非数字文件名，
    仅当目录中不存在数字编号权重时才回退到 best / stopped。
    """
    if model_file:
        return os.path.join(model_dir, model_file), False
    if not os.path.isdir(model_dir):
        return None, False
    files = [
        os.path.basename(p)
        for p in glob.glob(os.path.join(model_dir, "model*.pt"))
        if os.path.isfile(p)
    ]
    groups = [
        (r"^model_v4_(\d+)\.pt$", ["model_v4_best.pt", "model_v4_multimodal.pt", "model_v4_stopped.pt"]),
        (r"^model_v3_(\d+)\.pt$", ["model_v3_best.pt"]),
        (r"^model_(\d+)\.pt$", ["model_best.pt"]),
    ]
    for pat, fallbacks in groups:
        rx = re.compile(pat)
        numbered = []
        for fname in files:
            m = rx.match(fname)
            if m:
                numbered.append((int(m.group(1)), fname))
        if numbered:
            _, best_num_fname = max(numbered, key=lambda item: item[0])
            has_best = any(fb.endswith("_best.pt") and fb in files for fb in fallbacks)
            return os.path.join(model_dir, best_num_fname), has_best
        for fb in fallbacks:
            if fb in files:
                return os.path.join(model_dir, fb), False
    return None, False


def pick_model_file(model_dir: str, override: str = None) -> str:
    """辅助头训练脚本专用的 model_v4 检查点选择（无可用权重时抛出 SystemExit）。"""
    if override:
        return override if os.path.isabs(override) else os.path.join(model_dir, override)
    cands = glob.glob(os.path.join(model_dir, "model_v4_*.pt"))
    if not cands:
        raise SystemExit("无 model_v4_*.pt")
    numbered = []
    for p in cands:
        m = re.search(r"model_v4_(\d+)\.pt$", p)
        if m:
            numbered.append((int(m.group(1)), p))
    if numbered:
        return max(numbered, key=lambda x: x[0])[1]
    for fb in ("model_v4_best.pt", "model_v4_stopped.pt"):
        fb_path = os.path.join(model_dir, fb)
        if os.path.isfile(fb_path):
            return fb_path
    raise SystemExit("无可用的 model_v4 检查点")


def load_checkpoint_state_dict(ckpt_path: str, device="cpu",
                               allow_unsafe_pickle: bool = False) -> dict:
    """安全加载权重 state_dict：默认强制 weights_only=True，拒绝不安全 pickle 回退。"""
    try:
        sd = torch.load(ckpt_path, map_location=device, weights_only=True)
    except Exception as exc:
        if not allow_unsafe_pickle:
            raise RuntimeError(
                f"拒绝以非 weights_only 模式加载权重 {ckpt_path}；"
                f"若确认文件来源可信，请显式传入 --allow-unsafe-pickle"
            ) from exc
        print(f"[警告] 已显式开启 --allow-unsafe-pickle，回退 weights_only=False 加载: {ckpt_path}")
        sd = torch.load(ckpt_path, map_location=device, weights_only=False)
    if isinstance(sd, dict) and "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    if not isinstance(sd, dict):
        raise RuntimeError(f"权重文件内容不是有效的 state_dict 字典: {ckpt_path}")
    return sd
