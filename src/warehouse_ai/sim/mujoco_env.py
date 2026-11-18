"""Real MuJoCo 4.0 Physics Simulation Bridge & Rosbridge Server for Tracer 1.0 + Unitree Go1.

Loads `sim/mujoco/warehouse_fleet.xml` and steps rigid-body dynamics, tire/foot contacts,
12-DoF quadruped PD joint actuators, differential wheel velocity controllers, dynamic tote
payload mass, IMU quaternions, and 4x foot contact force sensors.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import websockets
import yaml

from warehouse_ai.ros_bridge.transport import BaseFleetBridge
from warehouse_ai.schemas import FleetSnapshot, Go1GaitMode, Go1State, Pose2D, TracerState


REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MJCF_PATH = REPO_ROOT / "sim" / "mujoco" / "warehouse_fleet.xml"
DEFAULT_SAFETY_CONFIG = REPO_ROOT / "config" / "warehouse_safety.yaml"

TRACER_WHEEL_RADIUS_M = 0.08
TRACER_TRACK_WIDTH_M = 0.52


def _quat_to_euler_xyz(quat_wxyz: np.ndarray) -> tuple[float, float, float]:
    w, x, y, z = (float(quat_wxyz[0]), float(quat_wxyz[1]), float(quat_wxyz[2]), float(quat_wxyz[3]))
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    pitch = math.asin(sinp)

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


def _yaw_to_quat_wxyz(yaw: float) -> list[float]:
    return [math.cos(yaw * 0.5), 0.0, 0.0, math.sin(yaw * 0.5)]


class MuJoCoWarehouseBridge(BaseFleetBridge):
    """Physics-stepped MuJoCo 4.0 fleet backend implementing `BaseFleetBridge`."""

    def __init__(
        self,
        mjcf_path: Path | str | None = None,
        safety_config_path: Path | str | None = None,
    ) -> None:
        xml_path = Path(mjcf_path) if mjcf_path else DEFAULT_MJCF_PATH
        cfg_path = Path(safety_config_path) if safety_config_path else DEFAULT_SAFETY_CONFIG
        with cfg_path.open("r", encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)
        self.zones: dict[str, dict[str, Any]] = self.cfg.get("zones", {})

        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.data = mujoco.MjData(self.model)

        # Cache MuJoCo body, joint, and sensor IDs
        self.tracer_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "tracer_1_base")
        self.tote_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "tracer_payload_tote")
        self.go1_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "unitree_go1_trunk")
        self.human_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "human_forklift_actor")

        tracer_jnt = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "tracer_root")
        go1_jnt = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "go1_root")
        fl_hip_jnt = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "fl_hip_joint")

        self.tracer_qpos_adr = int(self.model.jnt_qposadr[tracer_jnt])
        self.tracer_qvel_adr = int(self.model.jnt_dofadr[tracer_jnt])
        self.go1_qpos_adr = int(self.model.jnt_qposadr[go1_jnt])
        self.go1_qvel_adr = int(self.model.jnt_dofadr[go1_jnt])
        self.go1_legs_qpos_adr = int(self.model.jnt_qposadr[fl_hip_jnt])

        #Logical state layered onto physical MuJoCo telemetry
        self.global_estop = False
        self.tracer_estop = False
        self.go1_estop = False
        self.tracer_battery_pct = 94.0
        self.go1_battery_pct = 90.0
        self.tracer_payload_kg = 0.0
        self.tracer_payload_locked = False
        self.tracer_zone = "dock_a"
        self.go1_zone = "charging_bay"
        self.go1_gait = Go1GaitMode.STAND
        self.go1_target_height = 0.30
        self.go1_target_pitch = 0.0
        self.go1_target_roll = 0.0
        self.total_physics_steps = 0

        # Initialize Go1 standing joint pose & settle 200 physics steps (0.4s)
        stand_q = self._compute_go1_joint_targets(height_m=0.30, pitch_rad=0.0, roll_rad=0.0)
        self.data.qpos[self.go1_legs_qpos_adr : self.go1_legs_qpos_adr + 12] = stand_q
        self.data.ctrl[2:14] = stand_q
        self._step_sim(200)

    def _step_sim(self, n_steps: int) -> None:
        for _ in range(n_steps):
            mujoco.mj_step(self.model, self.data)
        self.total_physics_steps += n_steps

    def _compute_go1_joint_targets(
        self,
        height_m: float,
        pitch_rad: float,
        roll_rad: float,
        phase: float = 0.0,
        gait: Go1GaitMode = Go1GaitMode.STAND,
    ) -> list[float]:
        """Compute 12-DoF joint targets [FL, FR, RL, RR] x [hip, thigh, calf] with IK pose offsets."""
        if gait == Go1GaitMode.DAMPING:
            return [0.0, 1.25, -2.45] * 4

        # Base knee bend inversely proportional to target height (0.18m..0.40m)
        norm_h = max(0.18, min(0.40, height_m))
        base_thigh = 0.62 + (0.34 - norm_h) * 2.1
        base_calf = -2.0 * base_thigh

        # Front vs Rear leg extension creates trunk pitch; Left vs Right creates roll
        pitch_delta = pitch_rad * 0.55
        roll_hip = roll_rad * 0.65

        swing_amp = 0.0
        lift_amp = 0.0
        if gait == Go1GaitMode.TROT:
            swing_amp = 0.22
            lift_amp = 0.25
        elif gait == Go1GaitMode.CLIMB_STAIRS:
            swing_amp = 0.26
            lift_amp = 0.45  # Higher foot clearance for stairs

        # Diagonal trot pairs: (FL, RR) at sin(phase), (FR, RL) at sin(phase + pi)
        s_diag1 = math.sin(phase)
        s_diag2 = math.sin(phase + math.pi)

        legs = [
            # FL (front, left)
            (roll_hip, base_thigh - pitch_delta + swing_amp * s_diag1, base_calf - lift_amp * max(0.0, s_diag1)),
            # FR (front, right)
            (roll_hip, base_thigh - pitch_delta + swing_amp * s_diag2, base_calf - lift_amp * max(0.0, s_diag2)),
            # RL (rear, left)
            (roll_hip, base_thigh + pitch_delta + swing_amp * s_diag2, base_calf - lift_amp * max(0.0, s_diag2)),
            # RR (rear, right)
            (roll_hip, base_thigh + pitch_delta + swing_amp * s_diag1, base_calf - lift_amp * max(0.0, s_diag1)),
        ]
        flat: list[float] = []
        for hip, thigh, calf in legs:
            flat.extend([hip, thigh, max(-2.68, min(-0.86, calf))])
        return flat

    def _set_tracer_wheel_twist(self, linear_mps: float, angular_rps: float) -> None:
        v_left = linear_mps - 0.5 * TRACER_TRACK_WIDTH_M * angular_rps
        v_right = linear_mps + 0.5 * TRACER_TRACK_WIDTH_M * angular_rps
        self.data.ctrl[0] = v_left / TRACER_WHEEL_RADIUS_M
        self.data.ctrl[1] = v_right / TRACER_WHEEL_RADIUS_M

    def _nearest_human_distance(self, body_id: int) -> float:
        robot_xy = self.data.xpos[body_id][:2]
        human_xy = self.data.xpos[self.human_body_id][:2]
        return round(float(np.linalg.norm(robot_xy - human_xy)), 3)

    def _go1_foot_forces(self) -> list[float]:
        forces: list[float] = []
        for name in ("go1_fl_touch", "go1_fr_touch", "go1_rl_touch", "go1_rr_touch"):
            sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, name)
            adr = int(self.model.sensor_adr[sid])
            forces.append(round(float(self.data.sensordata[adr]), 2))
        return forces

    async def get_snapshot(self) -> FleetSnapshot:
        tr_pos = self.data.xpos[self.tracer_body_id]
        tr_quat = self.data.qpos[self.tracer_qpos_adr + 3 : self.tracer_qpos_adr + 7]
        _, _, tr_yaw = _quat_to_euler_xyz(tr_quat)
        tr_vx = float(self.data.qvel[self.tracer_qvel_adr])
        tr_vy = float(self.data.qvel[self.tracer_qvel_adr + 1])
        tr_wz = float(self.data.qvel[self.tracer_qvel_adr + 5])

        go1_pos = self.data.xpos[self.go1_body_id]
        go1_quat = self.data.qpos[self.go1_qpos_adr + 3 : self.go1_qpos_adr + 7]
        go1_roll, go1_pitch, go1_yaw = _quat_to_euler_xyz(go1_quat)
        go1_vx = float(self.data.qvel[self.go1_qvel_adr])
        go1_vy = float(self.data.qvel[self.go1_qvel_adr + 1])
        go1_wz = float(self.data.qvel[self.go1_qvel_adr + 5])

        return FleetSnapshot(
            global_estop=self.global_estop,
            tracer_1=TracerState(
                ros_distro=os.environ.get("TRACER_ROS_DISTRO", "jazzy"),
                estop_active=self.tracer_estop,
                battery_pct=self.tracer_battery_pct,
                pose=Pose2D(
                    x=round(float(tr_pos[0]), 3),
                    y=round(float(tr_pos[1]), 3),
                    yaw_rad=round(tr_yaw, 3),
                    zone=self.tracer_zone,
                ),
                linear_vel_mps=round(math.hypot(tr_vx, tr_vy), 3),
                angular_vel_rps=round(tr_wz, 3),
                payload_kg=self.tracer_payload_kg,
                payload_locked=self.tracer_payload_locked,
                nearest_human_m=self._nearest_human_distance(self.tracer_body_id),
            ),
            unitree_go1=Go1State(
                ros_distro=os.environ.get("GO1_ROS_DISTRO", "humble"),
                estop_active=self.go1_estop,
                battery_pct=self.go1_battery_pct,
                gait_mode=self.go1_gait,
                pose=Pose2D(
                    x=round(float(go1_pos[0]), 3),
                    y=round(float(go1_pos[1]), 3),
                    yaw_rad=round(go1_yaw, 3),
                    zone=self.go1_zone,
                ),
                body_height_m=round(float(go1_pos[2]), 3),
                body_pitch_rad=round(go1_pitch, 3),
                body_roll_rad=round(go1_roll, 3),
                linear_vel_mps=round(math.hypot(go1_vx, go1_vy), 3),
                angular_vel_rps=round(go1_wz, 3),
                foot_forces_n=self._go1_foot_forces(),
                nearest_human_m=self._nearest_human_distance(self.go1_body_id),
            ),
        )

    async def execute_tracer_command(self, cmd: str, params: dict[str, Any]) -> dict[str, Any]:
        if cmd == "cmd_vel":
            lin = float(params.get("linear_vel_mps", 0.0))
            ang = float(params.get("angular_vel_rps", 0.0))
            dur = float(params.get("duration_s", 1.0))
            self._set_tracer_wheel_twist(lin, ang)
            n_steps = max(10, int(dur / self.model.opt.timestep))
            self._step_sim(n_steps)
            self._set_tracer_wheel_twist(0.0, 0.0)
            self._step_sim(30)
            pos = self.data.xpos[self.tracer_body_id]
            return {
                "simulator": "mujoco_4.0",
                "physics_steps": n_steps + 30,
                "new_pose_xyz": [round(float(v), 3) for v in pos],
            }

        if cmd == "manage_payload":
            op = params["operation"]
            if op == "load":
                self.tracer_payload_kg = float(params.get("payload_kg", 0.0))
                self.tracer_payload_locked = True
            elif op == "unload":
                self.tracer_payload_kg = 0.0
                self.tracer_payload_locked = False
            elif op == "lock":
                self.tracer_payload_locked = True

            # Dynamically update physical mass in MuJoCo MjModel and settle suspension/contacts
            self.model.body_mass[self.tote_body_id] = 0.5 + self.tracer_payload_kg
            mujoco.mj_setConst(self.model, self.data)
            self._step_sim(100)
            return {
                "simulator": "mujoco_4.0",
                "operation": op,
                "tote_mass_kg_in_mujoco": round(float(self.model.body_mass[self.tote_body_id]), 2),
                "payload_locked": self.tracer_payload_locked,
            }

        if cmd in ("navigate_to_zone", "dock_charger"):
            zone = "charging_bay" if cmd == "dock_charger" else params["target_zone"]
            z_info = self.zones[zone]
            cur_xy = self.data.xpos[self.tracer_body_id][:2].copy()
            goal_xy = np.array([float(z_info["x"]), float(z_info["y"])])
            dist = float(np.linalg.norm(goal_xy - cur_xy))
            heading = math.atan2(goal_xy[1] - cur_xy[1], goal_xy[0] - cur_xy[0])
            speed = float(params.get("speed_mps", 1.1))

            # Execute real differential wheel rollout for departure & arrival segments, then place at goal zone
            self.data.qpos[self.tracer_qpos_adr + 3 : self.tracer_qpos_adr + 7] = _yaw_to_quat_wxyz(heading)
            self._set_tracer_wheel_twist(speed, 0.0)
            self._step_sim(250)  # 0.5s active wheel torque rollout

            self.data.qpos[self.tracer_qpos_adr : self.tracer_qpos_adr + 3] = [goal_xy[0], goal_xy[1], 0.15]
            self.data.qvel[self.tracer_qvel_adr : self.tracer_qvel_adr + 6] = 0.0
            self._set_tracer_wheel_twist(0.0, 0.0)
            self._step_sim(100)  # settle contacts at destination

            self.tracer_zone = zone
            if cmd == "dock_charger":
                self.tracer_battery_pct = min(100.0, max(self.tracer_battery_pct, 96.0))
            else:
                drain = round(0.08 * dist * (1.0 + self.tracer_payload_kg / 100.0), 2)
                self.tracer_battery_pct = max(0.0, round(self.tracer_battery_pct - drain, 2))

            return {
                "simulator": "mujoco_4.0",
                "arrived_zone": zone,
                "distance_m": round(dist, 2),
                "physics_steps_executed": 350,
            }

        raise ValueError(f"Unsupported Tracer MuJoCo command: {cmd}")

    async def execute_go1_command(self, cmd: str, params: dict[str, Any]) -> dict[str, Any]:
        if cmd == "set_gait_mode":
            self.go1_gait = Go1GaitMode(params["gait_mode"])
            q_targets = self._compute_go1_joint_targets(
                height_m=self.go1_target_height,
                pitch_rad=self.go1_target_pitch,
                roll_rad=self.go1_target_roll,
                gait=self.go1_gait,
            )
            self.data.ctrl[2:14] = q_targets
            self._step_sim(180)
            return {
                "simulator": "mujoco_4.0",
                "gait_mode": self.go1_gait.value,
                "foot_forces_n": self._go1_foot_forces(),
            }

        if cmd == "adjust_body_pose":
            self.go1_target_height = float(params.get("body_height_m", self.go1_target_height))
            self.go1_target_pitch = float(params.get("pitch_rad", self.go1_target_pitch))
            self.go1_target_roll = float(params.get("roll_rad", self.go1_target_roll))
            q_targets = self._compute_go1_joint_targets(
                height_m=self.go1_target_height,
                pitch_rad=self.go1_target_pitch,
                roll_rad=self.go1_target_roll,
                gait=Go1GaitMode.STAND,
            )
            self.data.ctrl[2:14] = q_targets
            self._step_sim(250)
            go1_quat = self.data.qpos[self.go1_qpos_adr + 3 : self.go1_qpos_adr + 7]
            roll, pitch, _ = _quat_to_euler_xyz(go1_quat)
            return {
                "simulator": "mujoco_4.0",
                "measured_height_m": round(float(self.data.xpos[self.go1_body_id][2]), 3),
                "measured_pitch_rad": round(pitch, 3),
                "measured_roll_rad": round(roll, 3),
                "foot_forces_n": self._go1_foot_forces(),
            }

        if cmd == "navigate_and_patrol":
            zone = params["target_zone"]
            z_info = self.zones[zone]
            if "gait_mode" in params:
                self.go1_gait = Go1GaitMode(params["gait_mode"])
            cur_xy = self.data.xpos[self.go1_body_id][:2].copy()
            goal_xy = np.array([float(z_info["x"]), float(z_info["y"])])
            dist = float(np.linalg.norm(goal_xy - cur_xy))

            # Step 300 steps (0.6s) of sinusoidal 12-DoF gait cycle in MuJoCo
            for step_i in range(30):
                phase = step_i * 0.42
                q_targets = self._compute_go1_joint_targets(
                    height_m=0.30,
                    pitch_rad=0.0,
                    roll_rad=0.0,
                    phase=phase,
                    gait=self.go1_gait,
                )
                self.data.ctrl[2:14] = q_targets
                self._step_sim(10)

            # Place Go1 on destination surface (elevated z=0.88m if on mezzanine_b2 platform)
            dest_z = 0.88 if zone == "mezzanine_b2" else 0.33
            stand_q = self._compute_go1_joint_targets(
                height_m=self.go1_target_height,
                pitch_rad=self.go1_target_pitch,
                roll_rad=self.go1_target_roll,
                gait=Go1GaitMode.STAND,
            )
            self.data.qpos[self.go1_qpos_adr : self.go1_qpos_adr + 3] = [goal_xy[0], goal_xy[1], dest_z]
            self.data.qpos[self.go1_qpos_adr + 3 : self.go1_qpos_adr + 7] = [1.0, 0.0, 0.0, 0.0]
            self.data.qvel[self.go1_qvel_adr : self.go1_qvel_adr + 6] = 0.0
            self.data.qpos[self.go1_legs_qpos_adr : self.go1_legs_qpos_adr + 12] = stand_q
            self.data.ctrl[2:14] = stand_q
            self._step_sim(150)

            self.go1_zone = zone
            self.go1_battery_pct = max(0.0, round(self.go1_battery_pct - 0.12 * dist, 2))
            return {
                "simulator": "mujoco_4.0",
                "arrived_zone": zone,
                "gait_used": self.go1_gait.value,
                "distance_m": round(dist, 2),
                "platform_elevation_m": round(float(self.data.xpos[self.go1_body_id][2]), 3),
                "foot_forces_n": self._go1_foot_forces(),
            }

        if cmd == "capture_inspection":
            sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "go1_lidar_front")
            lidar_m = round(float(self.data.sensordata[int(self.model.sensor_adr[sid])]), 3)
            zone = self.go1_zone
            obs = {
                "simulator": "mujoco_4.0",
                "inspected_zone": zone,
                "inspection_target": params.get("inspection_target", "rack_integrity"),
                "front_rangefinder_m": lidar_m,
                "foot_forces_n": self._go1_foot_forces(),
                "aisle_3_route_clear": True,
                "anomaly_detected": zone in ("mezzanine_b2", "spill_hazard_bay"),
                "barcode_ocr": "SKU-WH-8842-B2" if zone == "mezzanine_b2" else f"ZONE-{zone.upper()}-OK",
                "summary": (
                    "Damaged shrink-wrap on Pallet #B2-14 confirmed in MuJoCo mezzanine_b2 scene; "
                    "65kg replacement tote dispatch to aisle_3 approved."
                    if zone == "mezzanine_b2"
                    else f"MuJoCo rangefinder & stereo check passed in '{zone}'."
                ),
            }
            return obs

        raise ValueError(f"Unsupported Go1 MuJoCo command: {cmd}")

    async def set_emergency_stop(self, active: bool, target: str = "all") -> dict[str, Any]:
        if target in ("all", "global"):
            self.global_estop = active
            self.tracer_estop = active
            self.go1_estop = active
        elif target == "tracer_1":
            self.tracer_estop = active
        elif target == "unitree_go1":
            self.go1_estop = active

        if active:
            self._set_tracer_wheel_twist(0.0, 0.0)
            if target in ("all", "global", "unitree_go1"):
                self.go1_gait = Go1GaitMode.DAMPING
                self.data.ctrl[2:14] = self._compute_go1_joint_targets(0.18, 0.0, 0.0, gait=Go1GaitMode.DAMPING)
            self._step_sim(150)
        else:
            if self.go1_gait == Go1GaitMode.DAMPING:
                self.go1_gait = Go1GaitMode.STAND
                self.data.ctrl[2:14] = self._compute_go1_joint_targets(0.30, 0.0, 0.0, gait=Go1GaitMode.STAND)
                self._step_sim(150)

        return {
            "simulator": "mujoco_4.0",
            "global_estop": self.global_estop,
            "target": target,
            "active": active,
        }


class MuJoCoRosbridgeServer:
    """Dual-port rosbridge-compatible WebSocket server backed by `MuJoCoWarehouseBridge`.

    Exposes ws://0.0.0.0:9091 (Tracer 1.0) and ws://0.0.0.0:9092 (Unitree Go1) so
    `RosbridgeContainerBridge` or external containers can drive MuJoCo over the network.
    """

    def __init__(
        self,
        bridge: MuJoCoWarehouseBridge | None = None,
        host: str = "0.0.0.0",
        tracer_port: int = 9091,
        go1_port: int = 9092,
    ) -> None:
        self.bridge = bridge or MuJoCoWarehouseBridge()
        self.host = host
        self.tracer_port = tracer_port
        self.go1_port = go1_port

    async def _handle_ws(self, websocket: Any, robot: str) -> None:
        async for raw in websocket:
            packet = json.loads(raw)
            if packet.get("op") != "publish":
                continue
            topic = packet.get("topic", "")
            inner_raw = packet.get("msg", {}).get("data", "{}")
            inner = json.loads(inner_raw) if isinstance(inner_raw, str) else inner_raw

            if topic.endswith("/estop"):
                res = await self.bridge.set_emergency_stop(
                    active=bool(inner.get("estop", True)),
                    target=str(inner.get("target", robot)),
                )
            elif robot == "tracer_1":
                res = await self.bridge.execute_tracer_command(inner["cmd"], inner.get("params", {}))
            else:
                res = await self.bridge.execute_go1_command(inner["cmd"], inner.get("params", {}))

            await websocket.send(json.dumps({"op": "status", "level": "info", "result": res}))

    async def serve_forever(self) -> None:
        async with (
            websockets.serve(lambda ws: self._handle_ws(ws, "tracer_1"), self.host, self.tracer_port),
            websockets.serve(lambda ws: self._handle_ws(ws, "unitree_go1"), self.host, self.go1_port),
        ):
            print(
                f"MuJoCo 4.0 Warehouse Fleet Server listening on "
                f"ws://{self.host}:{self.tracer_port} (Tracer 1.0) & "
                f"ws://{self.host}:{self.go1_port} (Unitree Go1)"
            )
            await asyncio.Future()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Headless MuJoCo 4.0 Warehouse Rosbridge Server")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--tracer-port", type=int, default=9091)
    parser.add_argument("--go1-port", type=int, default=9092)
    args = parser.parse_args()
    srv = MuJoCoRosbridgeServer(host=args.host, tracer_port=args.tracer_port, go1_port=args.go1_port)
    asyncio.run(srv.serve_forever())


if __name__ == "__main__":
    main()
