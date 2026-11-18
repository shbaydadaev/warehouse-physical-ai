"""Model Context Protocol (MCP) Server for Tracer 1.0 AMR & Unitree Go1.

Exposes safety-verified robot skills and telemetry resources so any MCP client
(Claude Desktop, Claude Code, Cursor, OpenAI Agents, or LangGraph) can supervise
the heterogeneous warehouse fleet safely.
"""

from __future__ import annotations

import argparse
import json
from typing import Any, Literal

try:
    from mcp.server import MCPServer
except ImportError:  # pragma: no cover - fallback for mcp 1.x
    from mcp.server.fastmcp import FastMCP as MCPServer  # type: ignore[no-redef]

from warehouse_ai.skills.registry import RobotSkillLibrary


def build_mcp_server(skills: RobotSkillLibrary | None = None) -> MCPServer:
    lib = skills or RobotSkillLibrary()
    mcp = MCPServer(
        "warehouse-physical-ai",
        instructions=(
            "Safety-gated Physical AI MCP server controlling a warehouse fleet: "
            "Tracer 1.0 wheeled AMR (flat concrete heavy payload <=100kg) and "
            "Unitree Go1 quadruped (stairs/ramps/uneven inspection + active vision)."
        ),
    )

    @mcp.resource("warehouse://telemetry/fleet")
    async def fleet_telemetry_resource() -> str:
        """Live telemetry snapshot for Tracer 1.0 and Unitree Go1."""
        data = await lib.get_fleet_telemetry()
        return json.dumps(data, indent=2)

    @mcp.resource("warehouse://safety/audit-log")
    def safety_audit_resource() -> str:
        """Deterministic safety verifier audit log."""
        return json.dumps([v.model_dump() for v in lib.verifier.audit_log], indent=2)

    @mcp.tool()
    async def get_fleet_telemetry() -> dict[str, Any]:
        """Get synchronized battery, pose, gait, payload, and E-Stop state for Tracer 1.0 and Go1."""
        return await lib.get_fleet_telemetry()

    @mcp.tool()
    async def query_warehouse_zones() -> dict[str, Any]:
        """List warehouse semantic zones, coordinates, terrain types, slopes, and restrictions."""
        return await lib.query_warehouse_zones()

    @mcp.tool()
    async def validate_action_plan(
        robot_id: Literal["tracer_1", "unitree_go1"],
        action: str,
        params: dict[str, Any],
    ) -> dict[str, Any]:
        """Dry-run an action through the deterministic SafetyVerifier without moving hardware."""
        verdict = await lib.validate_action_plan(robot_id=robot_id, action=action, params=params)
        return verdict.model_dump()

    @mcp.tool()
    async def tracer_navigate_to_zone(target_zone: str, speed_mps: float = 1.1) -> dict[str, Any]:
        """Navigate Tracer 1.0 wheeled AMR to a flat warehouse zone (e.g. dock_a, aisle_1, aisle_3)."""
        res = await lib.tracer_navigate_to_zone(target_zone=target_zone, speed_mps=speed_mps)
        return res.model_dump()

    @mcp.tool()
    async def tracer_cmd_vel(
        linear_vel_mps: float,
        angular_vel_rps: float = 0.0,
        duration_s: float = 1.0,
    ) -> dict[str, Any]:
        """Send bounded velocity command to Tracer 1.0 CAN controller."""
        res = await lib.tracer_cmd_vel(
            linear_vel_mps=linear_vel_mps,
            angular_vel_rps=angular_vel_rps,
            duration_s=duration_s,
        )
        return res.model_dump()

    @mcp.tool()
    async def tracer_manage_payload(
        operation: Literal["load", "unload", "lock"],
        payload_kg: float = 0.0,
    ) -> dict[str, Any]:
        """Load, lock, or unload warehouse totes on Tracer 1.0 payload bay (max 100 kg)."""
        res = await lib.tracer_manage_payload(operation=operation, payload_kg=payload_kg)
        return res.model_dump()

    @mcp.tool()
    async def tracer_dock_charger() -> dict[str, Any]:
        """Send Tracer 1.0 AMR back to charging_bay for autonomous charging."""
        res = await lib.tracer_dock_charger()
        return res.model_dump()

    @mcp.tool()
    async def go1_set_gait_mode(
        gait_mode: Literal["idle", "stand", "trot", "climb_stairs", "damping"],
    ) -> dict[str, Any]:
        """Set Unitree Go1 quadruped gait mode."""
        res = await lib.go1_set_gait_mode(gait_mode=gait_mode)
        return res.model_dump()

    @mcp.tool()
    async def go1_navigate_and_patrol(
        target_zone: str,
        speed_mps: float = 1.0,
        gait_mode: str = "trot",
    ) -> dict[str, Any]:
        """Navigate Unitree Go1 quadruped to a zone (supports stairs_and_grating and uneven_debris)."""
        res = await lib.go1_navigate_and_patrol(
            target_zone=target_zone,
            speed_mps=speed_mps,
            gait_mode=gait_mode,
        )
        return res.model_dump()

    @mcp.tool()
    async def go1_adjust_body_pose(
        body_height_m: float = 0.30,
        pitch_rad: float = 0.0,
        roll_rad: float = 0.0,
    ) -> dict[str, Any]:
        """Pitch/elevate Unitree Go1 body for active-vision shelf or floor inspection."""
        res = await lib.go1_adjust_body_pose(
            body_height_m=body_height_m,
            pitch_rad=pitch_rad,
            roll_rad=roll_rad,
        )
        return res.model_dump()

    @mcp.tool()
    async def go1_capture_inspection(
        inspection_target: str = "rack_and_aisle_clearance",
    ) -> dict[str, Any]:
        """Capture stereo/depth images on Go1 and extract VLM anomaly + barcode OCR report."""
        res = await lib.go1_capture_inspection(inspection_target=inspection_target)
        return res.model_dump()

    @mcp.tool()
    async def trigger_emergency_stop(
        target: Literal["all", "tracer_1", "unitree_go1"] = "all",
    ) -> dict[str, Any]:
        """Trigger immediate hardware/software E-Stop across one or all robots."""
        res = await lib.trigger_emergency_stop(target=target)
        return res.model_dump()

    @mcp.tool()
    async def reset_emergency_stop(
        target: Literal["all", "tracer_1", "unitree_go1"] = "all",
    ) -> dict[str, Any]:
        """Clear E-Stop interlock when safe."""
        res = await lib.reset_emergency_stop(target=target)
        return res.model_dump()

    return mcp


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Warehouse Physical AI MCP Server")
    parser.add_argument(
        "--transport",
        choices=["stdio", "sse", "streamable-http"],
        default="stdio",
        help="MCP transport protocol",
    )
    args = parser.parse_args()
    server = build_mcp_server()
    server.run(transport=args.transport)


if __name__ == "__main__":
    main()
