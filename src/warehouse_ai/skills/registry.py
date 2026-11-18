"""Unified Skill Library for Tracer 1.0 AMR and Unitree Go1 Quadruped.

Every mutating robot skill passes deterministically through `SafetyVerifier` before
touching `BaseFleetBridge`. Skills can be invoked directly by Python code, exposed
over the MCP Server, or converted into LangChain `StructuredTool` objects for LangGraph.
"""

from __future__ import annotations

from typing import Any, Literal

from langchain_core.tools import StructuredTool

from warehouse_ai.ros_bridge.transport import BaseFleetBridge, create_fleet_bridge
from warehouse_ai.safety.guardrails import SafetyVerifier
from warehouse_ai.schemas import SafetyVerdict, SkillExecutionResult


class RobotSkillLibrary:
    """High-level embodied primitives gated by deterministic safety guardrails."""

    def __init__(
        self,
        bridge: BaseFleetBridge | None = None,
        verifier: SafetyVerifier | None = None,
    ) -> None:
        self.bridge = bridge or create_fleet_bridge()
        self.verifier = verifier or SafetyVerifier()

    # ------------------------------------------------------------------
    # Read-only Fleet, Map & Plan Verification Skills
    # ------------------------------------------------------------------
    async def get_fleet_telemetry(self) -> dict[str, Any]:
        """Return synchronized state of Tracer 1.0 AMR and Unitree Go1 quadruped."""
        snap = await self.bridge.get_snapshot()
        return snap.model_dump()

    async def query_warehouse_zones(self) -> dict[str, Any]:
        """Return warehouse semantic zones, coordinates, slopes, and terrain types."""
        return self.verifier.get_zones()

    async def validate_action_plan(
        self,
        robot_id: Literal["tracer_1", "unitree_go1"],
        action: str,
        params: dict[str, Any],
    ) -> SafetyVerdict:
        """Dry-run a candidate robot action against the deterministic safety sandbox."""
        snap = await self.bridge.get_snapshot()
        return self.verifier.verify(robot_id=robot_id, action=action, params=params, snapshot=snap)

    # ------------------------------------------------------------------
    # Tracer 1.0 Warehouse AMR Skills (Wheeled Differential Base + Payload Bay)
    # ------------------------------------------------------------------
    async def tracer_navigate_to_zone(
        self,
        target_zone: str,
        speed_mps: float = 1.1,
    ) -> SkillExecutionResult:
        """Navigate Tracer 1.0 AMR to a flat warehouse zone via Nav2."""
        return await self._gated_tracer_exec(
            skill_name="tracer_navigate_to_zone",
            bridge_cmd="navigate_to_zone",
            params={"target_zone": target_zone, "speed_mps": speed_mps},
        )

    async def tracer_cmd_vel(
        self,
        linear_vel_mps: float,
        angular_vel_rps: float = 0.0,
        duration_s: float = 1.0,
    ) -> SkillExecutionResult:
        """Send bounded short-horizon velocity twist to Tracer 1.0 CAN controller."""
        return await self._gated_tracer_exec(
            skill_name="tracer_cmd_vel",
            bridge_cmd="cmd_vel",
            params={
                "linear_vel_mps": linear_vel_mps,
                "angular_vel_rps": angular_vel_rps,
                "duration_s": max(0.1, min(duration_s, 5.0)),
            },
        )

    async def tracer_manage_payload(
        self,
        operation: Literal["load", "unload", "lock"],
        payload_kg: float = 0.0,
    ) -> SkillExecutionResult:
        """Load, lock, or unload warehouse totes on Tracer 1.0 (max 100 kg)."""
        params: dict[str, Any] = {"operation": operation}
        if operation == "load":
            params["payload_kg"] = payload_kg
        return await self._gated_tracer_exec(
            skill_name="tracer_manage_payload",
            bridge_cmd="manage_payload",
            params=params,
        )

    async def tracer_dock_charger(self) -> SkillExecutionResult:
        """Return Tracer 1.0 autonomously to charging_bay and engage charger."""
        return await self._gated_tracer_exec(
            skill_name="tracer_dock_charger",
            bridge_cmd="dock_charger",
            params={"target_zone": "charging_bay"},
        )

    # ------------------------------------------------------------------
    # Unitree Go1 Quadruped Skills (Legged Locomotion + Active Vision)
    # ------------------------------------------------------------------
    async def go1_set_gait_mode(
        self,
        gait_mode: Literal["idle", "stand", "trot", "climb_stairs", "damping"],
    ) -> SkillExecutionResult:
        """Switch Unitree Go1 locomotion gait controller mode."""
        return await self._gated_go1_exec(
            skill_name="go1_set_gait_mode",
            bridge_cmd="set_gait_mode",
            params={"gait_mode": gait_mode},
        )

    async def go1_navigate_and_patrol(
        self,
        target_zone: str,
        speed_mps: float = 1.0,
        gait_mode: str = "trot",
    ) -> SkillExecutionResult:
        """Send Unitree Go1 to inspect a warehouse zone (supports stairs and uneven terrain)."""
        return await self._gated_go1_exec(
            skill_name="go1_navigate_and_patrol",
            bridge_cmd="navigate_and_patrol",
            params={"target_zone": target_zone, "speed_mps": speed_mps, "gait_mode": gait_mode},
        )

    async def go1_adjust_body_pose(
        self,
        body_height_m: float = 0.30,
        pitch_rad: float = 0.0,
        roll_rad: float = 0.0,
    ) -> SkillExecutionResult:
        """Adjust Unitree Go1 body height/pitch/roll for active-vision shelf inspection."""
        return await self._gated_go1_exec(
            skill_name="go1_adjust_body_pose",
            bridge_cmd="adjust_body_pose",
            params={
                "body_height_m": body_height_m,
                "pitch_rad": pitch_rad,
                "roll_rad": roll_rad,
            },
        )

    async def go1_capture_inspection(
        self,
        inspection_target: str = "rack_and_aisle_clearance",
    ) -> SkillExecutionResult:
        """Capture stereo/depth keyframes on Go1 and run VLM anomaly/OCR inspection."""
        return await self._gated_go1_exec(
            skill_name="go1_capture_inspection",
            bridge_cmd="capture_inspection",
            params={"inspection_target": inspection_target},
        )

    # ------------------------------------------------------------------
    # Emergency Stop Controls
    # ------------------------------------------------------------------
    async def trigger_emergency_stop(
        self,
        target: Literal["all", "tracer_1", "unitree_go1"] = "all",
    ) -> SkillExecutionResult:
        """Immediately halt robot motion and place Go1 into safe damping mode."""
        snap = await self.bridge.get_snapshot()
        robot_id = "tracer_1" if target == "tracer_1" else "unitree_go1"
        verdict = self.verifier.verify(robot_id, "trigger_emergency_stop", {"target": target}, snap)
        obs = await self.bridge.set_emergency_stop(active=True, target=target)
        after = await self.bridge.get_snapshot()
        return SkillExecutionResult(
            success=True,
            robot_id=target,
            skill_name="trigger_emergency_stop",
            message=f"Emergency stop engaged for '{target}'.",
            safety_verdict=verdict,
            telemetry_after=after.model_dump(),
            observation_data=obs,
        )

    async def reset_emergency_stop(
        self,
        target: Literal["all", "tracer_1", "unitree_go1"] = "all",
    ) -> SkillExecutionResult:
        """Clear E-Stop interlock after human operator confirms safe workspace."""
        snap = await self.bridge.get_snapshot()
        robot_id = "tracer_1" if target == "tracer_1" else "unitree_go1"
        verdict = self.verifier.verify(robot_id, "reset_emergency_stop", {"target": target}, snap)
        if not verdict.approved:
            return SkillExecutionResult(
                success=False,
                robot_id=target,
                skill_name="reset_emergency_stop",
                message=f"Blocked by safety verifier: {verdict.reason}",
                safety_verdict=verdict,
            )
        obs = await self.bridge.set_emergency_stop(active=False, target=target)
        after = await self.bridge.get_snapshot()
        return SkillExecutionResult(
            success=True,
            robot_id=target,
            skill_name="reset_emergency_stop",
            message=f"Emergency stop cleared for '{target}'.",
            safety_verdict=verdict,
            telemetry_after=after.model_dump(),
            observation_data=obs,
        )

    # ------------------------------------------------------------------
    # Internal Gated Execution Helpers & LangChain Export
    # ------------------------------------------------------------------
    async def _gated_tracer_exec(
        self,
        skill_name: str,
        bridge_cmd: str,
        params: dict[str, Any],
    ) -> SkillExecutionResult:
        snap = await self.bridge.get_snapshot()
        verdict = self.verifier.verify("tracer_1", skill_name, params, snap)
        if not verdict.approved:
            return SkillExecutionResult(
                success=False,
                robot_id="tracer_1",
                skill_name=skill_name,
                message=f"BLOCKED by SafetyVerifier: {verdict.reason}",
                safety_verdict=verdict,
                telemetry_after=snap.tracer_1.model_dump(),
            )
        obs = await self.bridge.execute_tracer_command(bridge_cmd, verdict.sanitized_params)
        after = await self.bridge.get_snapshot()
        return SkillExecutionResult(
            success=True,
            robot_id="tracer_1",
            skill_name=skill_name,
            message=f"Executed {skill_name} on Tracer 1.0 ({verdict.reason})",
            safety_verdict=verdict,
            telemetry_after=after.tracer_1.model_dump(),
            observation_data=obs,
        )

    async def _gated_go1_exec(
        self,
        skill_name: str,
        bridge_cmd: str,
        params: dict[str, Any],
    ) -> SkillExecutionResult:
        snap = await self.bridge.get_snapshot()
        verdict = self.verifier.verify("unitree_go1", skill_name, params, snap)
        if not verdict.approved:
            return SkillExecutionResult(
                success=False,
                robot_id="unitree_go1",
                skill_name=skill_name,
                message=f"BLOCKED by SafetyVerifier: {verdict.reason}",
                safety_verdict=verdict,
                telemetry_after=snap.unitree_go1.model_dump(),
            )
        obs = await self.bridge.execute_go1_command(bridge_cmd, verdict.sanitized_params)
        after = await self.bridge.get_snapshot()
        return SkillExecutionResult(
            success=True,
            robot_id="unitree_go1",
            skill_name=skill_name,
            message=f"Executed {skill_name} on Unitree Go1 ({verdict.reason})",
            safety_verdict=verdict,
            telemetry_after=after.unitree_go1.model_dump(),
            observation_data=obs,
        )

    def as_langchain_tools(
        self,
        scope: Literal["all", "tracer_1", "unitree_go1"] = "all",
    ) -> list[StructuredTool]:
        """Export skills as async LangChain StructuredTools for LangGraph agents."""
        common_fns = [self.get_fleet_telemetry, self.query_warehouse_zones, self.trigger_emergency_stop]
        tracer_fns = [
            self.tracer_navigate_to_zone,
            self.tracer_cmd_vel,
            self.tracer_manage_payload,
            self.tracer_dock_charger,
        ]
        go1_fns = [
            self.go1_set_gait_mode,
            self.go1_navigate_and_patrol,
            self.go1_adjust_body_pose,
            self.go1_capture_inspection,
        ]
        selected = list(common_fns)
        if scope in ("all", "tracer_1"):
            selected.extend(tracer_fns)
        if scope in ("all", "unitree_go1"):
            selected.extend(go1_fns)

        tools: list[StructuredTool] = []
        for fn in selected:
            tools.append(StructuredTool.from_function(coroutine=fn, name=fn.__name__, description=fn.__doc__ or ""))
        return tools
