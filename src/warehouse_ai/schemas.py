"""Typed Pydantic schemas for telemetry, warehouse zones, safety guardrails, and skills."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


class RobotId(str, Enum):
    TRACER_1 = "tracer_1"
    UNITREE_GO1 = "unitree_go1"


class Go1GaitMode(str, Enum):
    IDLE = "idle"
    STAND = "stand"
    TROT = "trot"
    CLIMB_STAIRS = "climb_stairs"
    DAMPING = "damping"


class Pose2D(BaseModel):
    x: float = 0.0
    y: float = 0.0
    yaw_rad: float = 0.0
    zone: str = "charging_bay"


class TracerState(BaseModel):
    """Telemetry from Tracer 1.0 Warehouse AMR (CAN-bus ugv_sdk / tracer_ros2)."""

    robot_id: Literal["tracer_1"] = "tracer_1"
    ros_distro: str = "jazzy"
    connected: bool = True
    can_control_enabled: bool = True
    estop_active: bool = False
    battery_pct: float = Field(default=92.0, ge=0.0, le=100.0)
    motor_temp_c: float = 34.0
    pose: Pose2D = Field(default_factory=lambda: Pose2D(x=4.0, y=5.0, zone="dock_a"))
    linear_vel_mps: float = 0.0
    angular_vel_rps: float = 0.0
    payload_kg: float = 0.0
    payload_locked: bool = False
    nearest_human_m: float = 8.5
    fault_codes: list[str] = Field(default_factory=list)


class Go1State(BaseModel):
    """Telemetry from Unitree Go1 Quadruped (unitree_legged_sdk / unitree_ros2)."""

    robot_id: Literal["unitree_go1"] = "unitree_go1"
    ros_distro: str = "humble"
    connected: bool = True
    estop_active: bool = False
    battery_pct: float = Field(default=88.0, ge=0.0, le=100.0)
    motor_temp_c: float = 41.0
    gait_mode: Go1GaitMode = Go1GaitMode.STAND
    pose: Pose2D = Field(default_factory=lambda: Pose2D(x=2.0, y=2.0, zone="charging_bay"))
    body_height_m: float = 0.30
    body_pitch_rad: float = 0.0
    body_roll_rad: float = 0.0
    linear_vel_mps: float = 0.0
    angular_vel_rps: float = 0.0
    foot_forces_n: list[float] = Field(default_factory=lambda: [32.0, 31.5, 33.0, 32.5])
    nearest_human_m: float = 8.5
    active_cameras: list[str] = Field(
        default_factory=lambda: ["front_stereo", "chin_depth", "left_fisheye", "right_fisheye", "belly"]
    )


class FleetSnapshot(BaseModel):
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    global_estop: bool = False
    tracer_1: TracerState
    unitree_go1: Go1State


class RiskLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    BLOCKED = "blocked"


class SafetyVerdict(BaseModel):
    """Result of deterministic pre-execution safety verification."""

    approved: bool
    risk_level: RiskLevel
    robot_id: str
    action: str
    reason: str
    sanitized_params: dict[str, Any] = Field(default_factory=dict)
    violations: list[str] = Field(default_factory=list)
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class SkillExecutionResult(BaseModel):
    success: bool
    robot_id: str
    skill_name: str
    message: str
    safety_verdict: SafetyVerdict
    telemetry_after: dict[str, Any] = Field(default_factory=dict)
    observation_data: dict[str, Any] = Field(default_factory=dict)
