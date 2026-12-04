# -*- coding: utf-8 -*-
"""真实 3D 数据源：从 drive_v4 的广播接口取车周信息。

**数据诚实性是本模块的核心设计约束。**
当前智驾系统是端到端 RGB → 控制量，除了以下三类，没有任何真正的空间感知：

  1. 遥测（UDP Data Out）—— 唯一真正来自"车辆周围"的物理量：
     位置、航向、速度、四轮滑移率、引擎状态。
     **注意：Forza 遥测不含其它车辆的位置**，所以周围车辆必须来自感知模块。
  2. 模型输出 —— 未来航点 `wp_lat/wp_fwd`（就是前视预测线）、
     K 条候选轨迹、注意力空间 token（存在但当前未在广播 payload 中）。
  3. 感知模块 —— YOLOv8n 只给 2D 检测框与"危险度"，
     **没有距离、没有 3D 位置**，payload 里只有 `danger_cars` 计数。

所以本模块只提供**能溯源**的数据，并且给每个元素标注置信度，
由 render3d 负责把"估出来的""没数据的"用不同画法区分开，
绝不把不存在的东西渲染成看起来很确定的样子。
"""

from __future__ import annotations

import json
import math
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field

# 引导线横向换算：norm_line 是 s8(-127..127)，代表车道内的横向归一化偏移。
# 取 6 米作为满偏横向宽度（约一条半车道），属于**工程估计值**，
# 渲染时会按"推测"样式绘制而不是实测样式。
LANE_HALF_WIDTH_M = 6.0

#: 没有更多信息时使用的车道半宽（米），仅用于画走廊
CORRIDOR_HALF_WIDTH_M = 1.9


@dataclass
class Element:
    """可视化的一个元素，带来源与置信度，供渲染层区分画法。"""

    kind: str                    # vehicle / waypoint / candidate / corridor / lane_line / car
    source: str                  # telemetry / model / perception / assumed
    confidence: str = "high"     # high / medium / low
    label: str = ""
    data: dict = field(default_factory=dict)

    @property
    def is_measured(self) -> bool:
        """是否来自真实测量（遥测或模型输出），而不是估计/假设。"""
        return self.source in ("telemetry", "model")


class BroadcastClient:
    """读取 drive_v4 广播的状态快照。

    两种模式：
      * 快照轮询 `http://host:port/api/state` —— 默认，简单且够用（30Hz 下延迟约 30ms）
      * SSE 流式   `http://host:port/stream`  —— 事件驱动，更省 CPU

    连不上不会抛异常，只是把 `connected` 置 False，界面显示"未连接"。
    """

    def __init__(self, host: str = "127.0.0.1", port: int = 8777,
                 use_stream: bool = True, timeout: float = 1.0):
        self.host = host
        self.port = int(port)
        self.use_stream = use_stream
        self.timeout = timeout

        self._state: dict = {}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._connected = False
        self._last_ok = 0.0
        self._last_error = ""
        self._recv_count = 0
        self._version = 0

    # ---------------------------------------------------------- 生命周期

    def start(self) -> None:
        if self._thread is not None:
            return
        target = self._stream_loop if self.use_stream else self._poll_loop
        self._thread = threading.Thread(target=target, daemon=True,
                                        name="fh-3d-source")
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    # ---------------------------------------------------------- 读取

    @property
    def connected(self) -> bool:
        """最近 2 秒内是否成功收到过数据。"""
        with self._lock:
            return self._is_connected_locked()

    def _is_connected_locked(self) -> bool:
        """调用方必须已持有 self._lock。

        stats() 也要用这个判断；如果它去调 connected 属性就会重复获取
        同一把非重入锁 -> 自死锁（这就是本模块曾出现的挂死原因）。
        """
        return self._connected and (time.time() - self._last_ok) < 2.0

    def stats(self) -> dict:
        with self._lock:
            return {
                "connected": self._is_connected_locked(),
                "recv_count": self._recv_count,
                "last_error": self._last_error,
                "age": (time.time() - self._last_ok) if self._last_ok else -1.0,
                "url": f"http://{self.host}:{self.port}/",
            }

    def snapshot(self) -> dict:
        with self._lock:
            return dict(self._state)

    # ---------------------------------------------------------- 内部

    def _store(self, payload: dict) -> None:
        with self._lock:
            self._state = payload
            self._connected = True
            self._last_ok = time.time()
            self._recv_count += 1
            self._version += 1

    def _note_error(self, message: str) -> None:
        with self._lock:
            self._last_error = message
            if time.time() - self._last_ok > 2.0:
                self._connected = False

    def _poll_loop(self) -> None:
        url = f"http://{self.host}:{self.port}/api/state"
        while not self._stop.is_set():
            try:
                with urllib.request.urlopen(url, timeout=self.timeout) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                if isinstance(payload, dict):
                    self._store(payload)
            except urllib.error.URLError as exc:
                self._note_error(f"连接失败: {exc.reason}")
            except Exception as exc:
                self._note_error(str(exc))
            self._stop.wait(1.0 / 30.0)

    def _stream_loop(self) -> None:
        url = f"http://{self.host}:{self.port}/stream"
        while not self._stop.is_set():
            try:
                with urllib.request.urlopen(url, timeout=5.0) as resp:
                    for raw in resp:
                        if self._stop.is_set():
                            return
                        line = raw.decode("utf-8", "replace").strip()
                        if not line.startswith("data:"):
                            continue
                        try:
                            payload = json.loads(line[5:].strip())
                        except Exception:
                            continue
                        if isinstance(payload, dict):
                            self._store(payload)
            except Exception as exc:
                self._note_error(str(exc))
                # SSE 断了就退回快照轮询，保证界面不会一直空白
                self._poll_loop()
                return


# ---------------------------------------------------------------- 场景构建

def _distance_to_last(wps: list[tuple[float, float]]) -> float:
    total = 0.0
    for i in range(1, len(wps)):
        total += math.hypot(wps[i][0] - wps[i - 1][0],
                            wps[i][1] - wps[i - 1][1])
    return total


class SceneBuilder:
    """把广播 payload 翻译成"车辆周围的 3D 场景"。

    坐标系（右手，与 drive_v4 的 overlay 投影保持一致）：
        +x = 车辆右侧（米）
        +y = 车辆前方（米）
        +z = 向上（米）
        原点 = 车辆**后轴中心**在地面的投影
    """

    def __init__(self, lane_half_width: float = CORRIDOR_HALF_WIDTH_M,
                 waypoint_stride: float = 0.0, replay_dir: str = ""):
        self.lane_half_width = lane_half_width
        self.waypoint_stride = waypoint_stride
        self._prev: dict = {}
        self._replay_dir = replay_dir
        self._replay_cand_cache: list = []
        self._replay_car_cache: list = []
        self._replay_loaded = False

    # ---------------------------------------------------------- 离线回放

    def _load_replay(self) -> None:
        """读取离线记录的候选轨迹 / 车辆估算。

        drive_v4 的 `--record-3d` 会把每帧的 candidates 与 cars_est 写进
        `data/cars_YYYYMMDD_HHMMSS.jsonl`。没有 GPU 或没接游戏时，
        用这些文件也能验证 3D 界面（`--3d --replay <目录>`）。
        """
        self._replay_loaded = True
        if not self._replay_dir:
            return
        try:
            from pathlib import Path
            files = sorted(Path(self._replay_dir).glob("*.jsonl"))
            if not files:
                return
            # 取最新的一份记录
            latest = files[-1]
            last_cands, last_cars = [], []
            with open(latest, "r", encoding="utf-8", errors="replace") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        item = json.loads(line)
                    except Exception:
                        continue
                    if item.get("candidates"):
                        last_cands = item["candidates"]
                    if item.get("cars_est"):
                        last_cars = item["cars_est"]
            self._replay_cand_cache = last_cands
            self._replay_car_cache = last_cars
        except Exception:
            pass

    def _replay_candidates(self) -> list:
        if not self._replay_loaded:
            self._load_replay()
        return self._replay_cand_cache

    def _replay_cars(self) -> list:
        if not self._replay_loaded:
            self._load_replay()
        return self._replay_car_cache

    # ---------------------------------------------------------- 主入口

    def build(self, payload: dict) -> dict:
        """返回场景字典（渲染层只认这个结构，与数据源解耦）。"""
        if not payload:
            return {"valid": False, "elements": [], "ego": None}

        elements: list[Element] = []
        speed = float(payload.get("speed") or 0.0)
        steer = float(payload.get("steer_act") or 0.0)
        line_act = float(payload.get("line_act") or 0.0)

        ego = {
            "speed": speed,
            "steer": steer,
            "throttle": float(payload.get("accel_act") or 0.0),
            "brake": float(payload.get("brake_act") or 0.0),
            "gear": payload.get("gear", 0),
            "rpm": float(payload.get("rpm") or 0.0),
            "rpm_max": float(payload.get("rpm_max") or 0.0),
            "line_act": line_act,
            "enabled": bool(payload.get("enabled")),
            "race_on": bool(payload.get("race_on")),
            "safety_level": payload.get("safety_level", "--"),
            "safety_reasons": payload.get("safety_reasons", []),
            "command": payload.get("command", ""),
            "danger_score": float(payload.get("danger_score") or 0.0),
            "pipeline_ms": float(payload.get("pipeline_ms") or 0.0),
            "wp_valid": bool(payload.get("wp_valid")),
        }

        # ---- 1) 模型预测的前视航点（真正的 3D 轨迹，来自模型）----
        lats = payload.get("wp_lat") or []
        fwds = payload.get("wp_fwd") or []
        spds = payload.get("wp_spd") or []
        waypoints: list[tuple[float, float]] = []
        for i in range(min(len(lats), len(fwds))):
            lat = float(lats[i])
            fwd = float(fwds[i])
            if not (math.isfinite(lat) and math.isfinite(fwd)):
                continue
            waypoints.append((lat, fwd))

        if waypoints:
            confidence = "high" if ego["wp_valid"] else "low"
            elements.append(Element(
                kind="waypoint", source="model",
                confidence=confidence,
                label="模型预测轨迹",
                data={
                    "points": waypoints,
                    "speeds": [float(s) for s in spds[:len(waypoints)]],
                    "distance": _distance_to_last(waypoints),
                }))
            # 由预测轨迹推出车道走廊：它表达"模型认为自己该走的通道边界"，
            # 是模型的输出外推，所以标成 medium 而不是 high
            elements.append(Element(
                kind="corridor", source="model", confidence="medium",
                label="预测走廊",
                data={"points": waypoints,
                      "half_width": self.lane_half_width}))

        # ---- 2) 游戏引导线（遥测，真实测量）----
        if abs(line_act) > 1e-6 and waypoints:
            # 把归一化横向偏移按估计比例投射到预测轨迹上
            line_pts = [(lat + line_act * LANE_HALF_WIDTH_M, fwd)
                        for lat, fwd in waypoints]
            elements.append(Element(
                kind="lane_line", source="telemetry", confidence="medium",
                label="游戏引导线（横向由估计比例换算）",
                data={"points": line_pts}))

        # ---- 3) 周围车辆 ----
        # drive_v4 现在会广播 cars_est：由 YOLO 2D 框 + 相机几何
        # 反投影到地面得到的**估算**位置（不是实测）。
        # 还有 data/cars_*.jsonl 离线导出的记录（回放时用）。
        cars = payload.get("cars_est")
        if not isinstance(cars, list) or not cars:
            cars = self._replay_cars()
        car_items = []
        if isinstance(cars, list):
            for item in cars:
                if not isinstance(item, dict):
                    continue
                try:
                    lat = float(item.get("lat"))
                    fwd = float(item.get("fwd"))
                except (TypeError, ValueError):
                    continue
                if not (math.isfinite(lat) and math.isfinite(fwd)):
                    continue
                car_items.append({
                    "lat": lat,
                    "fwd": fwd,
                    "distance": float(item.get("distance") or math.hypot(lat, fwd)),
                    "width_m": float(item.get("width_m") or 1.85),
                    "conf": float(item.get("conf") or 0.0),
                    "cls": str(item.get("cls") or "car"),
                    "closeness": float(item.get("closeness") or 0.0),
                })

        elements.append(Element(
            kind="car", source="perception",
            confidence="low" if car_items else "none",
            label="周围车辆（单目测距估算）",
            data={
                "items": car_items,
                "count": len(car_items) if car_items
                         else int(payload.get("danger_cars") or 0),
                "danger": ego["danger_score"],
                "estimated": True,
                "note": ("位置由 YOLO 2D 框 + 相机几何反投影估算，非实测；"
                         "目标尺寸/坡道/腾空都会带来误差")
                        if car_items else
                        "感知模块只输出 2D 框与危险度；"
                        "打开 --3d 时若 drive_v4 未广播 cars_est，则无位置",
            }))

        # ---- 4) 候选轨迹 ----
        # drive_v4 会广播 candidates（K 条轨迹 + softmax 置信度 + 安全风险）
        raw_cands = payload.get("candidates")
        if not isinstance(raw_cands, list) or not raw_cands:
            raw_cands = self._replay_candidates()
        has_candidates = bool(raw_cands)
        cand_items = []
        for item in (raw_cands or []):
            if not isinstance(item, dict):
                continue
            pts = []
            for point in (item.get("points") or []):
                try:
                    a, b = float(point[0]), float(point[1])
                except (TypeError, ValueError, IndexError):
                    continue
                if math.isfinite(a) and math.isfinite(b):
                    pts.append((a, b))
            if len(pts) < 2:
                continue
            cand_items.append({
                "points": pts,
                "conf": float(item.get("conf") or 0.0),
                "risk": float(item.get("risk", -1.0)),
            })

        elements.append(Element(
            kind="candidate", source="model",
            confidence="high" if cand_items else "none",
            label="候选轨迹（K 条）",
            data={
                "available": bool(cand_items),
                "items": cand_items,
                "chosen_idx": payload.get("traj_idx", -1),
                "risk": float(payload.get("traj_risk") or 0.0),
                "note": "" if cand_items else
                        "广播接口未提供 candidates 字段（需 drive_v4 广播该字段，"
                        "或打开 --record-3d 记录后回放）",
            }))

        return {
            "valid": bool(waypoints) or ego["race_on"],
            "ego": ego,
            "elements": elements,
            "ts": payload.get("t", 0.0),
        }

    # ---------------------------------------------------------- 便捷查询

    @staticmethod
    def find(scene: dict, kind: str) -> Element | None:
        for element in scene.get("elements", []):
            if element.kind == kind:
                return element
        return None
