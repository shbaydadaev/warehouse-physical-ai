"""Integration tests for MCP Server, HybridModelRouter, and LangGraph Orchestrator."""

from __future__ import annotations

import pytest

from warehouse_ai.mcp_server.server import build_mcp_server
from warehouse_ai.models.router import HybridModelRouter
from warehouse_ai.orchestrator.graph import build_warehouse_orchestrator
from warehouse_ai.skills.registry import RobotSkillLibrary


@pytest.mark.asyncio
async def test_mcp_server_exposes_all_fleet_tools() -> None:
    server = build_mcp_server()
    tools = await server.list_tools()
    tool_names = {t.name for t in tools}
    expected = {
        "get_fleet_telemetry",
        "query_warehouse_zones",
        "validate_action_plan",
        "tracer_navigate_to_zone",
        "tracer_cmd_vel",
        "tracer_manage_payload",
        "tracer_dock_charger",
        "go1_set_gait_mode",
        "go1_navigate_and_patrol",
        "go1_adjust_body_pose",
        "go1_capture_inspection",
        "trigger_emergency_stop",
        "reset_emergency_stop",
    }
    assert expected.issubset(tool_names)


def test_hybrid_model_router_cloud_open_weights_and_edge_profiles() -> None:
    router = HybridModelRouter()
    specs = router.list_specs()

    # Verify Cloud (Gemini, Claude, GPT), Workstation Open-Weights, and Jetson Edge profiles
    for key in (
        "gemini_robotics_er2_cloud",
        "gemini_4_carbon_cloud",
        "gemini_3_8_flash_cloud",
        "claude_opus_5_5_cloud",
        "claude_sonnet_5_5_cloud",
        "claude_fable_5_2_cloud",
        "gpt_6_2_astra_cloud",
        "gpt_6_2_sol_cloud",
        "gpt_4o_cloud",
        "qwen3_8_vl_local",
        "qwen3_8_flash_local",
        "deepseek_v4_pro_local",
        "glm_5_3_local",
        "kimi_k3_local",
        "llama_4_scout_local",
        "gemma_4_edge_moe",
        "gemma_4_e4b_nano",
    ):
        assert key in specs, f"Missing model profile: {key}"
        chat_model = router.build_chat_model(key)
        assert chat_model is not None

    planner_chain = [s.key for s in router.resolve_role_candidates("fleet_planner")]
    assert "deepseek_v4_pro_local" in planner_chain
    assert "claude_opus_5_5_cloud" in planner_chain
    assert "gpt_6_2_astra_cloud" in planner_chain
    assert "gemini_4_carbon_cloud" in planner_chain
    assert planner_chain[-1] == "gemma_4_edge_moe"

    vlm_chain = [s.key for s in router.resolve_role_candidates("perception_vlm")]
    assert "gemini_robotics_er2_cloud" in vlm_chain


@pytest.mark.asyncio
async def test_langgraph_multi_robot_warehouse_mission() -> None:
    skills = RobotSkillLibrary()
    router = HybridModelRouter()
    app = build_warehouse_orchestrator(skills=skills, router=router)

    state = await app.ainvoke(
        {
            "mission_prompt": (
                "Inspect mezzanine_b2 with Unitree Go1 for pallet damage and deliver "
                "a 65kg tote from dock_a to aisle_3 using Tracer 1.0."
            ),
            "execution_mode": "rehearsal",
        }
    )

    assert state["abort_mission"] is False
    assert state["go1_report"]["inspected_zone"] == "mezzanine_b2"
    assert state["go1_report"]["barcode_ocr"] == "SKU-WH-8842-B2"
    assert state["tracer_report"]["delivered_to"] == "aisle_3"
    assert state["tracer_report"]["payload_kg"] == 65.0
    assert len(state["blocked_attempts"]) == 1
    assert "COMPLETED_SUCCESSFULLY" in state["final_summary"]
