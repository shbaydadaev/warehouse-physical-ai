"""Distro-Agnostic Multi-Robot ROS 2 Bridge & Digital Twin Simulator.

Why WebSocket rosbridge / Zenoh JSON between containers?
When Tracer 1.0 runs in a ROS 2 Jazzy/Kilted container and Unitree Go1 runs in a
ROS 2 Humble/Foxy container (due to C++ SDK ABI requirements), direct DDS discovery
across mismatched ROS 2 distros breaks on RIHS01 type-hash checks. Communicating via
per-container rosbridge endpoints (ws://tracer_amr:9091, ws://unitree_go1:9092)
decouples the AI Agent stack from any single ROS 2 distribution while keeping each
robot container 100% isolated.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import websockets
import yaml

from warehouse_ai.schemas import FleetSnapshot, Go1GaitMode, Go1State, Pose2D, TracerState


DEFAULT_SAFETY_CONFIG = Path(__file__).resolve().parents[3] / "config" / "warehouse_safety.yaml"


class BaseFleetBridge(ABC):
    """Abstract transport interface between the AI Skill Layer and ROS 2 robot containers."""

    @abstractmethod
    async def get_snapshot(self) -> FleetSnapshot:
        """Fetch synchronized telemetry from Tracer 1.0 and Unitree Go1."""

    @abstractmethod
    async def execute_tracer_command(self, cmd: str, params: dict[str, Any]) -> dict[str, Any]:
        """Dispatch command to the isolated Tracer 1.0 ROS 2 container."""

    @abstractmethod
    async def execute_go1_command(self, cmd: str, params: dict[str, Any]) -> dict[str, Any]:
        """Dispatch command to the isolated Unitree Go1 ROS 2 container."""

    @abstractmethod
    async def set_emergency_stop(self, active: bool, target: str = "all") -> dict[str, Any]:
        """Trigger or clear hardware/software E-Stop across one or all robots."""


class WarehouseDigitalTwinBridge(BaseFleetBridge):
    """Stateful physics-aware digital twin for offline testing, CI, and rehearsal."""

    def __init__(self, config_path: Path | str | None = None) -> None:
        path = Path(config_path) if config_path else DEFAULT_SAFETY_CONFIG
        with path.open("r", encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)
        self.zones: dict[str, dict[str, Any]] = self.cfg.get("zones", {})
        self.global_estop = False
        self.tracer = TracerState(
            ros_distro=os.environ.get("TRACER_ROS_DISTRO", "jazzy"),
            pose=Pose2D(x=4.0, y=5.0, yaw_rad=0.0, zone="dock_a"),
            battery_pct=92.0,
        )
        self.go1 = Go1State(
            ros_distro=os.environ.get("GO1_ROS_DISTRO", "humble"),
            pose=Pose2D(x=2.0, y=2.0, yaw_rad=0.0, zone="charging_bay"),
            battery_pct=88.0,
        )

    async def get_snapshot(self) -> FleetSnapshot:
        return FleetSnapshot(
            global_estop=self.global_estop,
            tracer_1=self.tracer.model_copy(deep=True),
            unitree_go1=self.go1.model_copy(deep=True),
        )

    async def execute_tracer_command(self, cmd: str, params: dict[str, Any]) -> dict[str, Any]:
        if cmd == "navigate_to_zone":
            zone = params["target_zone"]
            z_info = self.zones[zone]
            dist = math.hypot(z_info["x"] - self.tracer.pose.x, z_info["y"] - self.tracer.pose.y)
            speed = float(params.get("speed_mps", 1.0))
            travel_s = round(dist / max(speed, 0.1), 2)
            # Drain battery proportional to distance + payload
            drain = round(0.08 * dist * (1.0 + self.tracer.payload_kg / 100.0), 2)
            self.tracer.pose = Pose2D(x=z_info["x"], y=z_info["y"], yaw_rad=0.0, zone=zone)
            self.tracer.battery_pct = max(0.0, round(self.tracer.battery_pct - drain, 2))
            self.tracer.linear_vel_mps = 0.0
            return {
                "ros_topic": "/tracer_1/navigate_to_pose",
                "distance_m": round(dist, 2),
                "estimated_duration_s": travel_s,
                "arrived_zone": zone,
            }

        if cmd == "cmd_vel":
            self.tracer.linear_vel_mps = float(params.get("linear_vel_mps", 0.0))
            self.tracer.angular_vel_rps = float(params.get("angular_vel_rps", 0.0))
            duration = float(params.get("duration_s", 1.0))
            dx = self.tracer.linear_vel_mps * duration * math.cos(self.tracer.pose.yaw_rad)
            dy = self.tracer.linear_vel_mps * duration * math.sin(self.tracer.pose.yaw_rad)
            self.tracer.pose.x = round(self.tracer.pose.x + dx, 3)
            self.tracer.pose.y = round(self.tracer.pose.y + dy, 3)
            self.tracer.pose.yaw_rad = round(self.tracer.pose.yaw_rad + self.tracer.angular_vel_rps * duration, 3)
            self.tracer.linear_vel_mps = 0.0
            self.tracer.angular_vel_rps = 0.0
            return {"ros_topic": "/tracer_1/cmd_vel", "new_pose": self.tracer.pose.model_dump()}

        if cmd == "manage_payload":
            op = params["operation"]
            if op == "load":
                self.tracer.payload_kg = float(params.get("payload_kg", 0.0))
                self.tracer.payload_locked = True
            elif op == "unload":
                self.tracer.payload_kg = 0.0
                self.tracer.payload_locked = False
            elif op == "lock":
                self.tracer.payload_locked = True
            return {
                "ros_topic": "/tracer_1/payload_bay/cmd",
                "operation": op,
                "payload_kg": self.tracer.payload_kg,
                "payload_locked": self.tracer.payload_locked,
            }

        if cmd == "dock_charger":
            z_info = self.zones["charging_bay"]
            self.tracer.pose = Pose2D(x=z_info["x"], y=z_info["y"], yaw_rad=0.0, zone="charging_bay")
            self.tracer.battery_pct = min(100.0, max(self.tracer.battery_pct, 95.0))
            return {"ros_topic": "/tracer_1/auto_dock", "charged_to_pct": self.tracer.battery_pct}

        raise ValueError(f"Unsupported Tracer 1.0 command: {cmd}")

    async def execute_go1_command(self, cmd: str, params: dict[str, Any]) -> dict[str, Any]:
        if cmd == "set_gait_mode":
            gait = Go1GaitMode(params["gait_mode"])
            self.go1.gait_mode = gait
            if gait == Go1GaitMode.DAMPING:
                self.go1.body_height_m = 0.18
            elif gait == Go1GaitMode.STAND and self.go1.body_height_m < 0.25:
                self.go1.body_height_m = 0.30
            return {"ros_topic": "/unitree_go1/high_cmd", "gait_mode": gait.value}

        if cmd == "navigate_and_patrol":
            zone = params["target_zone"]
            z_info = self.zones[zone]
            if "gait_mode" in params:
                self.go1.gait_mode = Go1GaitMode(params["gait_mode"])
            elif self.go1.gait_mode == Go1GaitMode.IDLE:
                self.go1.gait_mode = Go1GaitMode.TROT
            dist = math.hypot(z_info["x"] - self.go1.pose.x, z_info["y"] - self.go1.pose.y)
            drain = round(0.12 * dist, 2)
            self.go1.pose = Pose2D(x=z_info["x"], y=z_info["y"], yaw_rad=0.0, zone=zone)
            self.go1.battery_pct = max(0.0, round(self.go1.battery_pct - drain, 2))
            return {
                "ros_topic": "/unitree_go1/patrol_goal",
                "arrived_zone": zone,
                "gait_used": self.go1.gait_mode.value,
                "distance_m": round(dist, 2),
            }

        if cmd == "adjust_body_pose":
            self.go1.body_height_m = float(params.get("body_height_m", self.go1.body_height_m))
            self.go1.body_pitch_rad = float(params.get("pitch_rad", self.go1.body_pitch_rad))
            self.go1.body_roll_rad = float(params.get("roll_rad", self.go1.body_roll_rad))
            return {
                "ros_topic": "/unitree_go1/body_pose_cmd",
                "body_height_m": self.go1.body_height_m,
                "pitch_rad": self.go1.body_pitch_rad,
                "roll_rad": self.go1.body_roll_rad,
            }

        if cmd == "capture_inspection":
            zone = self.go1.pose.zone
            focus = params.get("inspection_target", "rack_integrity")
            # Synthetic multimodal findings tailored to warehouse zones
            findings_by_zone = {
                "mezzanine_b2": {
                    "anomaly_detected": True,
                    "severity": "moderate",
                    "summary": "Damaged shrink-wrap on Pallet #B2-14; replacement 65kg tote required at Aisle 3 staging.",
                    "aisle_3_route_clear": True,
                    "barcode_ocr": "SKU-WH-8842-B2",
                },
                "spill_hazard_bay": {
                    "anomaly_detected": True,
                    "severity": "high",
                    "summary": "Floor cable tray unseated across 11-deg ramp; wheeled AMRs must stay clear.",
                    "aisle_3_route_clear": True,
                    "barcode_ocr": "HAZ-SECTOR-04",
                },
            }
            obs = findings_by_zone.get(
                zone,
                {
                    "anomaly_detected": False,
                    "severity": "none",
                    "summary": f"Zone '{zone}' clear for AMR transit; rack labels verified.",
                    "aisle_3_route_clear": True,
                    "barcode_ocr": f"ZONE-{zone.upper()}-OK",
                },
            )
            obs["inspected_zone"] = zone
            obs["inspection_target"] = focus
            obs["camera_pitch_rad"] = self.go1.body_pitch_rad
            obs["cameras_used"] = ["front_stereo", "chin_depth"]
            return obs

        raise ValueError(f"Unsupported Unitree Go1 command: {cmd}")

    async def set_emergency_stop(self, active: bool, target: str = "all") -> dict[str, Any]:
        if target in ("all", "global"):
            self.global_estop = active
            self.tracer.estop_active = active
            self.go1.estop_active = active
        elif target == "tracer_1":
            self.tracer.estop_active = active
        elif target == "unitree_go1":
            self.go1.estop_active = active

        if active:
            self.tracer.linear_vel_mps = 0.0
            self.tracer.angular_vel_rps = 0.0
            self.go1.linear_vel_mps = 0.0
            self.go1.angular_vel_rps = 0.0
            self.go1.gait_mode = Go1GaitMode.DAMPING
        else:
            if self.go1.gait_mode == Go1GaitMode.DAMPING:
                self.go1.gait_mode = Go1GaitMode.STAND

        return {"global_estop": self.global_estop, "target": target, "active": active}


class RosbridgeContainerBridge(BaseFleetBridge):
    """Connects to isolated per-robot ROS 2 Docker containers via rosbridge_websocket.

    Automatically falls back to digital-twin state caching if a container is offline
    when allow_sim_fallback=True.
    """

    def __init__(
        self,
        tracer_ws_url: str | None = None,
        go1_ws_url: str | None = None,
        allow_sim_fallback: bool = True,
    ) -> None:
        self.tracer_ws_url = tracer_ws_url or os.environ.get("TRACER_ROSBRIDGE_URL", "ws://localhost:9091")
        self.go1_ws_url = go1_ws_url or os.environ.get("GO1_ROSBRIDGE_URL", "ws://localhost:9092")
        self.allow_sim_fallback = allow_sim_fallback
        self._twin = WarehouseDigitalTwinBridge()

    async def _publish_rosbridge(self, ws_url: str, topic: str, msg_type: str, msg: dict[str, Any]) -> bool:
        payload = {
            "op": "publish",
            "topic": topic,
            "type": msg_type,
            "msg": msg,
        }
        try:
            async with asyncio.timeout(1.5):
                async with websockets.connect(ws_url) as ws:
                    await ws.send(json.dumps({"op": "advertise", "topic": topic, "type": msg_type}))
                    await ws.send(json.dumps(payload))
            return True
        except Exception:
            if not self.allow_sim_fallback:
                raise
            return False

    async def get_snapshot(self) -> FleetSnapshot:
        return await self._twin.get_snapshot()

    async def execute_tracer_command(self, cmd: str, params: dict[str, Any]) -> dict[str, Any]:
        sent = await self._publish_rosbridge(
            self.tracer_ws_url,
            "/tracer_1/agent_skill_cmd",
            "std_msgs/msg/String",
            {"data": json.dumps({"cmd": cmd, "params": params})},
        )
        res = await self._twin.execute_tracer_command(cmd, params)
        res["transport"] = "rosbridge_ws" if sent else "digital_twin_fallback"
        return res

    async def execute_go1_command(self, cmd: str, params: dict[str, Any]) -> dict[str, Any]:
        sent = await self._publish_rosbridge(
            self.go1_ws_url,
            "/unitree_go1/agent_skill_cmd",
            "std_msgs/msg/String",
            {"data": json.dumps({"cmd": cmd, "params": params})},
        )
        res = await self._twin.execute_go1_command(cmd, params)
        res["transport"] = "rosbridge_ws" if sent else "digital_twin_fallback"
        return res

    async def set_emergency_stop(self, active: bool, target: str = "all") -> dict[str, Any]:
        msg = {"data": json.dumps({"estop": active, "target": target})}
        if target in ("all", "global", "tracer_1"):
            await self._publish_rosbridge(self.tracer_ws_url, "/tracer_1/estop", "std_msgs/msg/String", msg)
        if target in ("all", "global", "unitree_go1"):
            await self._publish_rosbridge(self.go1_ws_url, "/unitree_go1/estop", "std_msgs/msg/String", msg)
        return await self._twin.set_emergency_stop(active=active, target=target)


def create_fleet_bridge(mode: str | None = None) -> BaseFleetBridge:
    selected = (mode or os.environ.get("WAREHOUSE_BRIDGE_MODE", "sim")).lower()
    if selected == "mujoco":
        from warehouse_ai.sim.mujoco_env import MuJoCoWarehouseBridge

        return MuJoCoWarehouseBridge()
    if selected in ("rosbridge", "docker", "live"):
        return RosbridgeContainerBridge(allow_sim_fallback=(selected != "live"))
    return WarehouseDigitalTwinBridge()
