# -*- coding: utf-8 -*-
"""数据集读写：会话管理、逐会话 CSV、index.csv 合并、图像安全落盘。

两台电脑之间搬数据的核心约定（与主项目 data/dataset 完全一致）：

    data/dataset/
        images/                      所有帧图，<session>_<frame:08d>.jpg
        index.csv                    训练脚本读的总表
        sessions.txt                 会话登记表，5 列制表符分隔
        sessions/<name>.csv          单会话 CSV（崩溃安全的中间产物）
        sessions/<name>.json         单会话元信息（帧率/窗口/配置快照）

崩溃安全设计：
采集过程中数据先写进 sessions/<name>.csv，正常停止时才追加到 index.csv。
即使断电/崩溃，单会话 CSV 仍在，可用 merge_session_file() 补进总表。
"""

from __future__ import annotations

import csv
import datetime
import json
import os
import re
import shutil
from pathlib import Path

import numpy as np

from .paths import DatasetPaths
from .telemetry import CSV_COLUMNS

_IMAGE_SUFFIX = ".jpg"


# ---------------------------------------------------------------- 图像 IO

def safe_imwrite(path: str | os.PathLike, image: np.ndarray, quality: int = 90) -> tuple[bool, str]:
    """写 JPEG 到任意路径（含中文路径）。

    为什么不用 cv2.imwrite：OpenCV 5.x 在 Windows 上遇到非 ASCII 路径会
    静默返回 False 并产生 0 字节文件（主项目 2026-08-01 的实测结论）。
    统一改成 imencode 编码到内存 + Python open() 落盘。
    """
    try:
        import cv2
    except Exception as exc:  # pragma: no cover
        return False, f"无法导入 cv2: {exc}"

    try:
        if not image.flags["C_CONTIGUOUS"]:
            image = np.ascontiguousarray(image)
        if image.dtype != np.uint8:
            image = image.astype(np.uint8)
        ok, buf = cv2.imencode(_IMAGE_SUFFIX, image,
                               [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
        if not ok:
            return False, "cv2.imencode 返回 False"
        with open(path, "wb") as handle:
            handle.write(buf.tobytes())
        return True, ""
    except Exception as exc:
        return False, str(exc)


def safe_imread(path: str | os.PathLike):
    """读图像，同样绕开非 ASCII 路径问题。"""
    try:
        import cv2
        with open(path, "rb") as handle:
            raw = handle.read()
        if not raw:
            return None
        return cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    except Exception:
        return None


# ---------------------------------------------------------------- 会话登记

def read_registry(paths: DatasetPaths) -> list[dict]:
    """读取 sessions.txt。每行: 名称 / 驾驶员 / 帧数 / 图片数 / 时间。"""
    entries: list[dict] = []
    if not paths.sessions_txt.is_file():
        return entries
    with open(paths.sessions_txt, "r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            if not parts or not parts[0].strip():
                continue
            entries.append({
                "session": parts[0].strip(),
                "driver": parts[1] if len(parts) > 1 else "",
                "frames": _to_int(parts[2]) if len(parts) > 2 else 0,
                "images": _to_int(parts[3]) if len(parts) > 3 else 0,
                "time": parts[4] if len(parts) > 4 else "",
            })
    return entries


def _to_int(text: str, default: int = 0) -> int:
    try:
        return int(str(text).strip())
    except Exception:
        return default


def registered_names(paths: DatasetPaths) -> set[str]:
    return {e["session"] for e in read_registry(paths)}


def used_session_names(paths: DatasetPaths, extra: set[str] | None = None) -> set[str]:
    """所有已占用（或即将占用）的会话名。

    除了 sessions.txt 和单会话 CSV，还会扫描 index.csv —— 这样即使
    sessions.txt 被删掉，也不会生成重名会话导致数据混在一起。
    """
    names = registered_names(paths)

    if paths.sessions_dir.is_dir():
        for path in paths.sessions_dir.glob("*.csv"):
            names.add(path.stem)

    if paths.index_csv.is_file():
        try:
            with open(paths.index_csv, "r", encoding="utf-8", errors="replace",
                      newline="") as handle:
                reader = csv.DictReader(handle)
                for row in reader:
                    value = (row.get("session") or "").strip()
                    if value:
                        names.add(value)
        except Exception:
            pass

    if extra:
        names |= set(extra)
    return names


def split_session_name(name: str) -> tuple[str, str, int] | None:
    """'manual_lap_01' -> ('manual_lap', '_', 1, 2)；不匹配返回 None。"""
    match = re.match(r"^(.+?)([-_]?)(\d{1,4})$", name)
    if not match:
        return None
    return match.group(1), match.group(2), int(match.group(3)), len(match.group(3))


def next_session_name(prefix: str, paths: DatasetPaths, start: int = 1,
                      extra: set[str] | None = None) -> str:
    """按 prefix 找下一个未被占用的会话名。

    编号位数跟随 prefix 的写法：prefix='manual_lap' + start=1 -> 'manual_lap_01'。
    若 prefix 本身已带编号（'manual_lap_01'），则沿用它的位数与起点。
    """
    width = 2
    split = split_session_name(prefix)
    if split is not None:
        base, sep, number, width = split
        name_template = f"{base}{sep}{{num:0{width}d}}"
        start = max(start, number)
        prefix = base
    else:
        sep = "_" if not prefix.endswith(("_", "-")) else ""
        name_template = f"{prefix}{sep}{{num:0{width}d}}"

    taken = used_session_names(paths, extra)
    number = max(1, int(start))
    while True:
        candidate = name_template.format(num=number)
        if candidate not in taken:
            return candidate
        number += 1
        if number > 9999:  # 理论上不可达，防御死循环
            raise RuntimeError("会话编号已用尽 (超过 9999)")


def append_registry_entry(paths: DatasetPaths, session: str, driver: str,
                          frames: int, images: int) -> None:
    """向 sessions.txt 追加一行（保持与历史文件相同的 5 列格式）。"""
    paths.dataset_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now().isoformat()
    with open(paths.sessions_txt, "a", encoding="utf-8", newline="") as handle:
        handle.write(f"{session}\t{driver}\t{frames}\t{images}\t{stamp}\n")


# ---------------------------------------------------------------- 单会话写入

class SessionWriter:
    """采集期间把行写进 sessions/<name>.csv，定期 flush 保证崩溃只丢极少数据。"""

    def __init__(self, paths: DatasetPaths, session: str, flush_every: int = 300):
        self.paths = paths
        self.session = session
        self.flush_every = max(1, int(flush_every))
        self.csv_path = paths.sessions_dir / f"{session}.csv"
        self.meta_path = paths.sessions_dir / f"{session}.json"
        self.rows_written = 0
        self._pending = 0
        self._handle = None
        self._writer = None

    def open(self) -> None:
        self.paths.create()
        # 同名会话重跑时先归档旧文件，绝不静默覆盖
        if self.csv_path.is_file():
            stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            backup = self.csv_path.with_suffix(f".{stamp}.bak.csv")
            shutil.move(str(self.csv_path), str(backup))
        self._handle = open(self.csv_path, "w", encoding="utf-8", newline="")
        self._writer = csv.DictWriter(self._handle, fieldnames=CSV_COLUMNS,
                                      extrasaction="ignore")
        self._writer.writeheader()
        self._handle.flush()

    def write_row(self, row: dict) -> None:
        if self._writer is None:
            self.open()
        self._writer.writerow(row)
        self.rows_written += 1
        self._pending += 1
        if self._pending >= self.flush_every:
            self.flush()

    def flush(self) -> None:
        if self._handle is not None:
            self._handle.flush()
            os.fsync(self._handle.fileno())
            self._pending = 0

    def close(self) -> None:
        if self._handle is not None:
            self.flush()
            self._handle.close()
            self._handle = None
            self._writer = None

    def write_meta(self, meta: dict) -> None:
        try:
            from .branding import APP_NAME, PUBLISHER, VERSION
            payload = dict(meta)
            payload.setdefault("session", self.session)
            payload.setdefault("tool", APP_NAME)
            payload.setdefault("publisher", PUBLISHER)
            payload.setdefault("tool_version", VERSION)
            self.meta_path.write_text(
                json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8")
        except Exception:
            pass


# ---------------------------------------------------------------- 合并进总表

TELEMETRY_ONLY_NAME = "telemetry_only.csv"


def _append_rows(target: Path, rows: list[dict]) -> None:
    need_header = not target.is_file() or target.stat().st_size == 0
    with open(target, "a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS,
                                extrasaction="ignore")
        if need_header:
            writer.writeheader()
        for row in rows:
            writer.writerow(row)


def merge_telemetry_only(paths: DatasetPaths, csv_path: str | os.PathLike,
                         force: bool = False) -> tuple[int, str]:
    """把「只采遥测、没有图像」的会话存到 telemetry_only.csv。

    故意**不**写进 index.csv：index.csv 是训练入口，必须每一行都有真实
    存在的图片，否则打包图像库时直接崩（主项目踩过这个坑）。
    遥测照样保留下来，供事后分析或生成安娜转向映射使用。

    返回 (写入行数, 说明)。幂等：会话已存在时跳过。
    """
    csv_path = Path(csv_path)
    if not csv_path.is_file():
        return 0, f"文件不存在: {csv_path}"

    session = csv_path.stem.split(".")[0]
    target = paths.dataset_dir / TELEMETRY_ONLY_NAME
    paths.dataset_dir.mkdir(parents=True, exist_ok=True)

    if target.is_file() and not force:
        try:
            with open(target, "r", encoding="utf-8", errors="replace",
                      newline="") as handle:
                existing = {(row.get("session") or "").strip()
                            for row in csv.DictReader(handle)}
            if session in existing:
                return 0, f"会话 '{session}' 已在 telemetry_only.csv 中，跳过"
        except Exception:
            pass

    rows: list[dict] = []
    with open(csv_path, "r", encoding="utf-8", errors="replace", newline="") as handle:
        for row in csv.DictReader(handle):
            if not row:
                continue
            if not (row.get("session") or "").strip():
                row["session"] = session
            rows.append(row)

    if not rows:
        return 0, "没有可写入的遥测行"

    _append_rows(target, rows)
    return len(rows), (f"已写入 {len(rows)} 行 -> {TELEMETRY_ONLY_NAME}"
                       f"（遥测专用数据不进 index.csv）")


def merge_session_file(paths: DatasetPaths, csv_path: str | os.PathLike,
                       force: bool = False,
                       verify_images: bool = True) -> tuple[int, int, str]:
    """把单会话 CSV 追加进 index.csv，并登记 sessions.txt。

    幂等：会话已在 sessions.txt 中时默认跳过。
    训练脚本会因为 index.csv 里引用不存在的图片而直接崩溃，所以这里
    **逐行校验图片是否真的落盘**，缺图的行剔除并计数后返回。

    返回 (追加行数, 缺图剔除行数, 处理说明)。
    """
    csv_path = Path(csv_path)
    if not csv_path.is_file():
        return 0, 0, f"文件不存在: {csv_path}"

    session = csv_path.stem
    # 归档文件形如 manual_lap_03.20260801_120000.bak.csv，取真正的会话名
    if "." in session:
        session = session.split(".")[0]

    if not force and session in registered_names(paths):
        return 0, 0, f"会话 '{session}' 已在 sessions.txt 中，跳过合并"

    rows: list[dict] = []
    dropped = 0
    with open(csv_path, "r", encoding="utf-8", errors="replace", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if not row:
                continue
            if not (row.get("session") or "").strip():
                row["session"] = session
            rel = (row.get("image_path") or "").strip()
            if not rel:
                dropped += 1
                continue
            if verify_images and not (paths.images_dir / rel).is_file():
                dropped += 1
                continue
            rows.append(row)

    if not rows:
        return 0, dropped, (f"没有可合并的有效行（{dropped} 行缺少图片文件），"
                            "已保留单会话 CSV 供人工排查")

    image_count = len(rows)
    paths.dataset_dir.mkdir(parents=True, exist_ok=True)
    _append_rows(paths.index_csv, rows)

    driver = ""
    meta_path = paths.sessions_dir / f"{session}.json"
    if meta_path.is_file():
        try:
            driver = json.loads(meta_path.read_text(encoding="utf-8")).get("driver", "")
        except Exception:
            pass

    append_registry_entry(paths, session, driver, len(rows), image_count)
    note = f"已合并 {len(rows)} 行 -> index.csv（会话 {session}）"
    if dropped:
        note += f"；剔除 {dropped} 行缺图数据"
    return len(rows), dropped, note


# ---------------------------------------------------------------- 数据集体检

def dataset_summary(paths: DatasetPaths, verify_images: bool = False,
                    limit: int = 0) -> dict:
    """统计数据集规模与缺图情况。

    verify_images=True 时会逐个检查图片文件是否存在（大表会慢，可用 limit 限制）。
    """
    summary = {
        "index_rows": 0,
        "telemetry_only_rows": 0,
        "sessions": {},
        "images_on_disk": 0,
        "index_csv": str(paths.index_csv),
        "exists": paths.index_csv.is_file(),
    }
    if paths.images_dir.is_dir():
        try:
            summary["images_on_disk"] = sum(
                1 for p in os.scandir(paths.images_dir) if p.is_file())
        except Exception:
            summary["images_on_disk"] = 0

    telemetry_csv = paths.dataset_dir / TELEMETRY_ONLY_NAME
    if telemetry_csv.is_file():
        try:
            with open(telemetry_csv, "r", encoding="utf-8", errors="replace",
                      newline="") as handle:
                summary["telemetry_only_rows"] = sum(
                    1 for _ in csv.DictReader(handle))
        except Exception:
            summary["telemetry_only_rows"] = 0

    if not paths.index_csv.is_file():
        return summary

    checked = 0
    with open(paths.index_csv, "r", encoding="utf-8", errors="replace", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            session = (row.get("session") or "?").strip()
            bucket = summary["sessions"].setdefault(
                session, {"frames": 0, "with_image": 0, "missing_image": 0})
            bucket["frames"] += 1
            summary["index_rows"] += 1
            rel = (row.get("image_path") or "").strip()
            if rel:
                bucket["with_image"] += 1
                if verify_images and (limit <= 0 or checked < limit):
                    checked += 1
                    if not (paths.images_dir / rel).is_file():
                        bucket["missing_image"] += 1
            else:
                bucket["missing_image"] += 1

    return summary


def format_summary(summary: dict) -> str:
    lines = [f"index.csv 总行数: {summary['index_rows']:,}",
             f"images/ 文件数 : {summary['images_on_disk']:,}"]
    if summary.get("telemetry_only_rows"):
        lines.append(f"telemetry_only.csv: {summary['telemetry_only_rows']:,} 行"
                     "（纯遥测会话，不参与训练）")
    if summary["sessions"]:
        lines.append("会话明细:")
        for name, bucket in sorted(summary["sessions"].items()):
            note = f"  {name:<22} 帧 {bucket['frames']:>7,}  有图 {bucket['with_image']:>7,}"
            if bucket["missing_image"]:
                note += f"  缺图 {bucket['missing_image']:,}"
            lines.append(note)
    return "\n".join(lines)


# ---------------------------------------------------------------- 与主项目对接

def register_session_in_project(project_dir: str | os.PathLike, session: str,
                                driver: str, wp_dirty: bool = False) -> list[str]:
    """把会话登记进主项目 train_v3.py / train_v4.py 的 SESSIONS 字典。

    主项目训练前会校验 session 是否已登记，未登记会直接 SystemExit。
    这里在 <project>/forza-visionai-research/train_v*.py 里插入一行，
    已经存在时跳过。返回被修改的文件列表。
    """
    project = Path(project_dir).expanduser()
    if not project.is_dir():
        return []

    candidates = [
        project / "train_v3.py",
        project / "train_v4.py",
        project / "forza-visionai-research" / "train_v3.py",
        project / "forza-visionai-research" / "train_v4.py",
    ]

    pattern = re.compile(r"(SESSIONS\s*=\s*\{)(.*?)(\n\s*\})", re.S)
    entry = f'    "{session}": ({driver.upper()}, {"True" if wp_dirty else "False"}),'
    changed: list[str] = []

    for path in candidates:
        if not path.is_file():
            continue
        try:
            content = path.read_text(encoding="utf-8")
        except Exception:
            continue
        match = pattern.search(content)
        if not match:
            continue
        if f'"{session}"' in match.group(2):
            continue
        new_content = (content[:match.end(2)] + "\n" + entry
                       + content[match.end(2):])
        try:
            path.write_text(new_content, encoding="utf-8")
            changed.append(str(path))
        except Exception:
            continue
    return changed
