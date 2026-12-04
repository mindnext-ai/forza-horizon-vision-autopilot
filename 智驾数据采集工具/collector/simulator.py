# -*- coding: utf-8 -*-
"""模拟驾驶遥测源。

**这是"能不能在新电脑上跑通"的关键验证工具**：不需要装游戏、不需要任何额外
依赖，就能往采集端口灌入合规的 Forza 遥测包，把
「UDP 收包 -> 解析 -> 帧率闸门 -> 配对 -> 写 CSV -> 合并 index.csv」
整条链路真实地跑一遍。

生成的驾驶数据不是随机噪声，而是一段有物理含义的巡航：速度按正弦起伏、
转向与曲率匹配、位置由航向积分得到，因此训练脚本检查的派生列
（航向变化、未来航点、norm_line 方差）都能通过。
"""

from __future__ import annotations

import math
import socket
import threading
import time

from .telemetry import build_packet


class SimulatedGame:
    """按固定频率往指定 UDP 端口发送合成遥测包。"""

    def __init__(self, ip: str = "127.0.0.1", port: int = 5606,
                 fps: float = 60.0, seed: int = 0):
        self.ip = ip
        self.port = int(port)
        self.fps = max(1.0, float(fps))
        self.seed = seed
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._sock: socket.socket | None = None
        self.sent = 0

    # ---------------------------------------------------------- 生命周期

    def start(self) -> None:
        if self._thread is not None:
            return
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True,
                                        name="fh-simulator")
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._sock is not None:
            try:
                self._sock.close()
            except Exception:
                pass
            self._sock = None

    # ---------------------------------------------------------- 生成

    def _loop(self) -> None:
        interval = 1.0 / self.fps
        started = time.perf_counter()
        next_send = started
        pos_x = 0.0
        pos_z = 0.0
        distance = 0.0

        while not self._stop.is_set():
            now = time.perf_counter()
            t = now - started
            if now < next_send:
                time.sleep(min(0.002, max(0.0, next_send - now)))
                continue
            next_send += interval
            if next_send < now - interval * 5:      # 落后太多就重新对齐
                next_send = now + interval

            try:
                packet, state = self._make_packet(t, pos_x, pos_z, distance)
                self._sock.sendto(packet, (self.ip, self.port))
                self.sent += 1
                pos_x, pos_z, distance = state
            except Exception:
                time.sleep(0.01)

    def _make_packet(self, t: float, pos_x: float, pos_z: float,
                     distance: float):
        # 一圈 40 秒的巡航：15~35 m/s 正弦起伏
        speed = 25.0 + 10.0 * math.sin(t * 2.0 * math.pi / 40.0)
        speed = max(6.0, speed)
        curvature = 0.012 * math.sin(t * 2.0 * math.pi / 13.0)
        yaw_rate = speed * curvature

        dt = 1.0 / self.fps
        yaw = yaw_rate * t
        heading = 0.6 * math.sin(t * 2.0 * math.pi / 17.0)
        pos_x += speed * math.sin(heading) * dt
        pos_z += speed * math.cos(heading) * dt
        distance += speed * dt

        steer = max(-127.0, min(127.0, 127.0 * curvature * 26.0))
        accel_cmd = 0.45 + 0.25 * math.sin(t * 2.0 * math.pi / 9.0 + 1.0)
        brake_cmd = 0.30 * max(0.0, -math.sin(t * 2.0 * math.pi / 9.0 + 1.0))
        norm_line = max(-127.0, min(127.0, -steer * 0.85))

        packet = build_packet(
            IsRaceOn=1,
            TimestampMS=int(t * 1000) & 0xFFFFFFFF,
            EngineMaxRpm=8000.0,
            EngineIdleRpm=900.0,
            CurrentEngineRpm=3000.0 + 3500.0 * abs(math.sin(t * 1.7)),
            AccelerationX=curvature * speed * speed,
            AccelerationY=0.0,
            AccelerationZ=0.6 * math.cos(t * 2.0),
            VelocityX=speed * math.sin(heading),
            VelocityY=0.0,
            VelocityZ=speed * math.cos(heading),
            AngularVelocityX=0.0,
            AngularVelocityY=yaw_rate,
            AngularVelocityZ=0.0,
            Yaw=yaw,
            Pitch=0.01 * math.sin(t * 3.0),
            Roll=0.02 * math.sin(t * 2.3),
            NormalizedSuspensionTravelFrontLeft=0.5,
            NormalizedSuspensionTravelFrontRight=0.5,
            NormalizedSuspensionTravelRearLeft=0.5,
            NormalizedSuspensionTravelRearRight=0.5,
            TireSlipRatioFrontLeft=0.02 * math.sin(t * 5.0),
            TireSlipRatioFrontRight=0.02 * math.cos(t * 5.0),
            TireSlipRatioRearLeft=0.015 * math.sin(t * 4.0),
            TireSlipRatioRearRight=0.015 * math.cos(t * 4.0),
            WheelRotationSpeedFrontLeft=speed * 8.0,
            WheelRotationSpeedFrontRight=speed * 8.0,
            WheelRotationSpeedRearLeft=speed * 8.0,
            WheelRotationSpeedRearRight=speed * 8.0,
            WheelInPuddleDepthFrontLeft=0.0,
            WheelInPuddleDepthFrontRight=0.0,
            WheelInPuddleDepthRearLeft=0.0,
            WheelInPuddleDepthRearRight=0.0,
            SurfaceRumbleFrontLeft=0.02,
            SurfaceRumbleFrontRight=0.02,
            SurfaceRumbleRearLeft=0.02,
            SurfaceRumbleRearRight=0.02,
            TireSlipAngleFrontLeft=0.01,
            TireSlipAngleFrontRight=0.01,
            TireSlipAngleRearLeft=0.01,
            TireSlipAngleRearRight=0.01,
            TireCombinedSlipFrontLeft=0.03,
            TireCombinedSlipFrontRight=0.03,
            TireCombinedSlipRearLeft=0.03,
            TireCombinedSlipRearRight=0.03,
            SuspensionTravelMetersFrontLeft=0.08,
            SuspensionTravelMetersFrontRight=0.08,
            SuspensionTravelMetersRearLeft=0.08,
            SuspensionTravelMetersRearRight=0.08,
            CarOrdinal=1234,
            CarClass=4,
            CarPerformanceIndex=800,
            DrivetrainType=1,
            NumCylinders=6,
            CarCategory=0,
            PositionX=pos_x,
            PositionY=0.0,
            PositionZ=pos_z,
            Speed=speed,
            Power=200.0,
            Torque=350.0,
            TireTempFrontLeft=90.0,
            TireTempFrontRight=90.0,
            TireTempRearLeft=88.0,
            TireTempRearRight=88.0,
            Boost=0.5,
            Fuel=0.7,
            DistanceTraveled=distance,
            BestLap=95.0,
            LastLap=96.5,
            CurrentLap=t % 120.0,
            CurrentRaceTime=t,
            LapNumber=1 + int(t // 120.0) % 3,
            RacePosition=3,
            Accel=max(0, min(255, int(accel_cmd * 255))),
            Brake=max(0, min(255, int(brake_cmd * 255))),
            Clutch=0,
            HandBrake=0,
            Gear=1 + min(6, int(speed / 7.0)),
            Steer=max(-128, min(127, int(steer))),
            NormalizedDrivingLine=max(-128, min(127, int(norm_line))),
            NormalizedAIBrakeDifference=0,
        )
        return packet, (pos_x, pos_z, distance)
