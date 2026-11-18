"""Unit tests for deterministic SafetyVerifier and RobotSkillLibrary."""

from __future__ import annotations

import pytest

from warehouse_ai.ros_bridge.transport import WarehouseDigitalTwinBridge
from warehouse_ai.safety.guardrails import SafetyVerifier
from warehouse_ai.schemas import Go1GaitMode, RiskLevel
from warehouse_ai.skills.registry import RobotSkillLibrary


@pytest.mark.asyncio
async def test_tracer_blocked_on_stairs_and_overweight_payload() -> None:
    bridge = WarehouseDigitalTwinBridge()
    skills = RobotSkillLibrary(bridge=bridge, verifier=SafetyVerifier())

    # Wheeled Tracer 1.0 must be deterministically blocked from stair/mezzanine zone
    stair_res = await skills.tracer_navigate_to_zone("mezzanine_b2")
    assert not stair_res.success
    assert stair_res.safety_verdict.risk_level == RiskLevel.BLOCKED
    assert any("Embodiment mismatch" in v for v in stair_res.safety_verdict.violations)

    # Payload > 100kg must be blocked
    heavy_res = await skills.tracer_manage_payload(operation="load", payload_kg=125.0)
    assert not heavy_res.success
    assert any("100.0kg" in v for v in heavy_res.safety_verdict.violations)

    # Valid 65kg load and flat-floor navigation to aisle_3 succeeds
    ok_load = await skills.tracer_manage_payload(operation="load", payload_kg=65.0)
    assert ok_load.success
    ok_nav = await skills.tracer_navigate_to_zone("aisle_3", speed_mps=2.4)  # clamped to 1.5 m/s
    assert ok_nav.success
    assert ok_nav.safety_verdict.sanitized_params["speed_mps"] == 1.5
    assert ok_nav.telemetry_after["pose"]["zone"] == "aisle_3"


@pytest.mark.asyncio
async def test_go1_auto_promotes_stair_gait_and_clamps_pose() -> None:
    bridge = WarehouseDigitalTwinBridge()
    skills = RobotSkillLibrary(bridge=bridge, verifier=SafetyVerifier())

    # Go1 navigating to mezzanine_b2 in trot is automatically upgraded to climb_stairs <= 0.5 m/s
    res = await skills.go1_navigate_and_patrol("mezzanine_b2", speed_mps=1.4, gait_mode="trot")
    assert res.success
    assert res.safety_verdict.sanitized_params["gait_mode"] == Go1GaitMode.CLIMB_STAIRS.value
    assert res.safety_verdict.sanitized_params["speed_mps"] == 0.5
    assert res.telemetry_after["gait_mode"] == "climb_stairs"

    # Excessive pitch/height clamped to safe kinematic envelope
    pose_res = await skills.go1_adjust_body_pose(body_height_m=0.55, pitch_rad=0.9, roll_rad=-0.8)
    assert pose_res.success
    assert pose_res.safety_verdict.sanitized_params["body_height_m"] == 0.40
    assert pose_res.safety_verdict.sanitized_params["pitch_rad"] == 0.38
    assert pose_res.safety_verdict.sanitized_params["roll_rad"] == -0.38


@pytest.mark.asyncio
async def test_restricted_human_zone_and_estop_interlock() -> None:
    bridge = WarehouseDigitalTwinBridge()
    skills = RobotSkillLibrary(bridge=bridge, verifier=SafetyVerifier())

    # Both robots blocked from active human forklift lane
    tr_block = await skills.tracer_navigate_to_zone("forklift_lane_human")
    go1_block = await skills.go1_navigate_and_patrol("forklift_lane_human")
    assert not tr_block.success
    assert not go1_block.success

    # Global E-Stop locks out motion and puts Go1 into damping
    estop = await skills.trigger_emergency_stop("all")
    assert estop.success
    snap = await skills.get_fleet_telemetry()
    assert snap["global_estop"] is True
    assert snap["unitree_go1"]["gait_mode"] == "damping"

    locked = await skills.tracer_navigate_to_zone("aisle_1")
    assert not locked.success
    assert "E-Stop is active" in locked.message

    # Reset E-Stop restores motion
    reset = await skills.reset_emergency_stop("all")
    assert reset.success
    unlocked = await skills.tracer_navigate_to_zone("aisle_1")
    assert unlocked.success


@pytest.mark.asyncio
async def test_low_battery_forces_charging_only() -> None:
    bridge = WarehouseDigitalTwinBridge()
    bridge.tracer.battery_pct = 15.0  # below 20% threshold
    skills = RobotSkillLibrary(bridge=bridge, verifier=SafetyVerifier())

    blocked = await skills.tracer_navigate_to_zone("aisle_3")
    assert not blocked.success
    assert "below 20.0% dispatch minimum" in blocked.message

    dock = await skills.tracer_dock_charger()
    assert dock.success
    assert dock.telemetry_after["battery_pct"] >= 95.0
