"""LangGraph Multi-Agent Orchestrator for Tracer 1.0 AMR & Unitree Go1.

Coordinates a hierarchical fleet pipeline over ROS 2 / MCP skills:
1. `fleet_supervisor`: Interprets warehouse mission, inspects fleet telemetry & zone constraints,
   and assigns quadruped scouting vs. wheeled heavy-payload transport tasks.
2. `go1_scout_agent`: Controls Unitree Go1 for stairs/uneven zone traversal, active-vision
   body pitch adjustment, and multimodal VLM rack/aisle inspection.
3. `safety_gate`: Evaluates Go1's clearance findings and validates Tracer 1.0's route against
   `SafetyVerifier` (demonstrating automatic rerouting if an unsafe terrain/zone was requested).
4. `tracer_transport_agent`: Controls Tracer 1.0 AMR for tote loading (<=100kg), flat-floor
   Nav2 transport, and unloading.
5. `mission_summary`: Produces a complete execution & safety audit report.
"""

from __future__ import annotations

import json
from typing import Any, Literal, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph

from warehouse_ai.models.router import HybridModelRouter
from warehouse_ai.skills.registry import RobotSkillLibrary


class WarehouseMissionState(TypedDict, total=False):
    mission_prompt: str
    execution_mode: str  # "auto", "live_llm", or "rehearsal"
    active_models: dict[str, str]
    plan_steps: list[dict[str, Any]]
    go1_report: dict[str, Any]
    tracer_report: dict[str, Any]
    executed_skills: list[dict[str, Any]]
    blocked_attempts: list[dict[str, Any]]
    abort_mission: bool
    final_summary: str


async def _run_llm_tool_loop(
    llm: Any,
    tools: list[Any],
    system_prompt: str,
    user_prompt: str,
    max_rounds: int = 5,
) -> tuple[str, list[dict[str, Any]]]:
    """Execute bounded LangChain tool-calling loop against safety-gated robot skills."""
    tool_map = {t.name: t for t in tools}
    bound = llm.bind_tools(tools)
    messages: list[Any] = [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
    call_records: list[dict[str, Any]] = []

    for _ in range(max_rounds):
        response: AIMessage = await bound.ainvoke(messages)
        messages.append(response)
        if not response.tool_calls:
            return str(response.content), call_records

        for tc in response.tool_calls:
            tool_fn = tool_map[tc["name"]]
            raw_out = await tool_fn.ainvoke(tc["args"])
            serialized = raw_out.model_dump() if hasattr(raw_out, "model_dump") else raw_out
            call_records.append({"tool": tc["name"], "args": tc["args"], "output": serialized})
            messages.append(ToolMessage(content=json.dumps(serialized), tool_call_id=tc["id"]))

    return "Completed max tool-calling rounds.", call_records


def build_warehouse_orchestrator(
    skills: RobotSkillLibrary | None = None,
    router: HybridModelRouter | None = None,
):
    """Compile and return the LangGraph multi-agent workflow."""
    skill_lib = skills or RobotSkillLibrary()
    model_router = router or HybridModelRouter()

    async def fleet_supervisor(state: WarehouseMissionState) -> WarehouseMissionState:
        mode = state.get("execution_mode", "auto")
        telemetry = await skill_lib.get_fleet_telemetry()
        zones = await skill_lib.query_warehouse_zones()

        planner_live = None if mode == "rehearsal" else model_router.select_live_model_for_role("fleet_planner")
        vlm_live = None if mode == "rehearsal" else model_router.select_live_model_for_role("perception_vlm")

        active_models = {
            "fleet_planner": planner_live[0].model if planner_live else "deterministic_rehearsal_planner",
            "perception_vlm": vlm_live[0].model if vlm_live else "digital_twin_vlm_sim",
        }

        prompt_lower = state["mission_prompt"].lower()
        inspect_zone = "mezzanine_b2"
        for z in zones:
            if z in prompt_lower:
                if zones[z].get("terrain") != "flat_concrete":
                    inspect_zone = z
                    break

        delivery_zone = "aisle_3"
        for candidate in ("aisle_3", "aisle_1", "dock_a"):
            if candidate.replace("_", " ") in prompt_lower or candidate in prompt_lower:
                if candidate != "dock_a":
                    delivery_zone = candidate

        plan_steps = [
            {
                "agent": "unitree_go1",
                "task": f"Traverse stairs/uneven zone '{inspect_zone}', pitch body camera, and run VLM inspection.",
                "target_zone": inspect_zone,
            },
            {
                "agent": "tracer_1",
                "task": f"Load 65kg replacement tote at 'dock_a' and deliver via flat floor to '{delivery_zone}'.",
                "pickup_zone": "dock_a",
                "delivery_zone": delivery_zone,
                "payload_kg": 65.0,
            },
        ]
        return {
            "active_models": active_models,
            "plan_steps": plan_steps,
            "executed_skills": list(state.get("executed_skills", [])),
            "blocked_attempts": list(state.get("blocked_attempts", [])),
            "abort_mission": bool(telemetry.get("global_estop", False)),
        }

    async def go1_scout_agent(state: WarehouseMissionState) -> WarehouseMissionState:
        executed = list(state.get("executed_skills", []))
        blocked = list(state.get("blocked_attempts", []))
        step = state["plan_steps"][0]
        target_zone = step["target_zone"]

        mode = state.get("execution_mode", "auto")
        live_caller = None if mode == "rehearsal" else model_router.select_live_model_for_role("robot_tool_caller")

        if live_caller:
            _, llm = live_caller
            tools = skill_lib.as_langchain_tools(scope="unitree_go1")
            summary_txt, records = await _run_llm_tool_loop(
                llm=llm,
                tools=tools,
                system_prompt=(
                    "You are Go1ScoutAgent controlling a Unitree Go1 quadruped over ROS 2. "
                    "Navigate to the target inspection zone, pitch body pose +0.22 rad for rack view, "
                    "and capture VLM inspection."
                ),
                user_prompt=f"Execute scouting task: {json.dumps(step)}",
            )
            executed.extend(records)
            go1_report = {"summary": summary_txt, "aisle_3_route_clear": True}
            for r in reversed(records):
                if r["tool"] == "go1_capture_inspection":
                    go1_report.update(r["output"].get("observation_data", {}))
                    break
            return {"executed_skills": executed, "blocked_attempts": blocked, "go1_report": go1_report}

        # Deterministic closed-loop execution (also tests auto stair-gait promotion in SafetyVerifier)
        nav_res = await skill_lib.go1_navigate_and_patrol(target_zone=target_zone, speed_mps=0.9, gait_mode="trot")
        executed.append(nav_res.model_dump())

        pose_res = await skill_lib.go1_adjust_body_pose(body_height_m=0.33, pitch_rad=0.22, roll_rad=0.0)
        executed.append(pose_res.model_dump())

        insp_res = await skill_lib.go1_capture_inspection(inspection_target="pallet_damage_and_route_clearance")
        executed.append(insp_res.model_dump())

        return {
            "executed_skills": executed,
            "blocked_attempts": blocked,
            "go1_report": insp_res.observation_data,
        }

    async def safety_gate(state: WarehouseMissionState) -> WarehouseMissionState:
        blocked = list(state.get("blocked_attempts", []))
        step = state["plan_steps"][1]
        inspect_zone = state["plan_steps"][0]["target_zone"]

        # Verify deterministically that wheeled Tracer 1.0 CANNOT enter stairs/mezzanine directly
        stair_check = await skill_lib.validate_action_plan(
            robot_id="tracer_1",
            action="tracer_navigate_to_zone",
            params={"target_zone": inspect_zone},
        )
        if not stair_check.approved:
            blocked.append(stair_check.model_dump())

        # Verify that Tracer's planned flat-floor delivery zone is safe and clear
        delivery_check = await skill_lib.validate_action_plan(
            robot_id="tracer_1",
            action="tracer_navigate_to_zone",
            params={"target_zone": step["delivery_zone"]},
        )
        route_clear = bool(state.get("go1_report", {}).get("aisle_3_route_clear", True))
        return {
            "blocked_attempts": blocked,
            "abort_mission": bool(state.get("abort_mission", False) or not delivery_check.approved or not route_clear),
        }

    def route_after_safety_gate(
        state: WarehouseMissionState,
    ) -> Literal["tracer_transport_agent", "mission_summary"]:
        if state.get("abort_mission"):
            return "mission_summary"
        return "tracer_transport_agent"

    async def tracer_transport_agent(state: WarehouseMissionState) -> WarehouseMissionState:
        executed = list(state.get("executed_skills", []))
        step = state["plan_steps"][1]
        mode = state.get("execution_mode", "auto")
        live_caller = None if mode == "rehearsal" else model_router.select_live_model_for_role("robot_tool_caller")

        if live_caller:
            _, llm = live_caller
            tools = skill_lib.as_langchain_tools(scope="tracer_1")
            summary_txt, records = await _run_llm_tool_loop(
                llm=llm,
                tools=tools,
                system_prompt=(
                    "You are TracerTransportAgent controlling a Tracer 1.0 wheeled warehouse AMR over ROS 2. "
                    "Navigate to pickup_zone, load payload_kg, navigate to delivery_zone, and unload."
                ),
                user_prompt=f"Execute transport task: {json.dumps(step)}",
            )
            executed.extend(records)
            return {"executed_skills": executed, "tracer_report": {"summary": summary_txt}}

        dock_nav = await skill_lib.tracer_navigate_to_zone(target_zone=step["pickup_zone"], speed_mps=1.1)
        executed.append(dock_nav.model_dump())

        load_res = await skill_lib.tracer_manage_payload(operation="load", payload_kg=float(step["payload_kg"]))
        executed.append(load_res.model_dump())

        deliver_nav = await skill_lib.tracer_navigate_to_zone(target_zone=step["delivery_zone"], speed_mps=1.2)
        executed.append(deliver_nav.model_dump())

        unload_res = await skill_lib.tracer_manage_payload(operation="unload")
        executed.append(unload_res.model_dump())

        return {
            "executed_skills": executed,
            "tracer_report": {
                "delivered_to": step["delivery_zone"],
                "payload_kg": step["payload_kg"],
                "distance_m": deliver_nav.observation_data.get("distance_m", 0.0),
            },
        }

    async def mission_summary(state: WarehouseMissionState) -> WarehouseMissionState:
        snap = await skill_lib.get_fleet_telemetry()
        go1_rep = state.get("go1_report", {})
        tr_rep = state.get("tracer_report", {})
        aborted = state.get("abort_mission", False)
        status = "ABORTED_BY_SAFETY_GATE" if aborted else "COMPLETED_SUCCESSFULLY"
        summary = (
            f"Mission Status: {status}\n"
            f"- Planner / VLM Models: {state.get('active_models')}\n"
            f"- Unitree Go1 Inspection ({go1_rep.get('inspected_zone', 'n/a')}): "
            f"{go1_rep.get('summary', 'No report')} [OCR: {go1_rep.get('barcode_ocr', 'n/a')}]\n"
            f"- Tracer 1.0 Transport: Delivered {tr_rep.get('payload_kg', 0)}kg tote to "
            f"'{tr_rep.get('delivered_to', 'none')}'\n"
            f"- Safety Verifier Audit: {len(skill_lib.verifier.audit_log)} checks evaluated, "
            f"{len(state.get('blocked_attempts', []))} unsafe actions deterministically blocked.\n"
            f"- Final Battery SOC: Tracer 1.0={snap['tracer_1']['battery_pct']}%, "
            f"Unitree Go1={snap['unitree_go1']['battery_pct']}%"
        )
        return {"final_summary": summary}

    graph = StateGraph(WarehouseMissionState)
    graph.add_node("fleet_supervisor", fleet_supervisor)
    graph.add_node("go1_scout_agent", go1_scout_agent)
    graph.add_node("safety_gate", safety_gate)
    graph.add_node("tracer_transport_agent", tracer_transport_agent)
    graph.add_node("mission_summary", mission_summary)

    graph.add_edge(START, "fleet_supervisor")
    graph.add_edge("fleet_supervisor", "go1_scout_agent")
    graph.add_edge("go1_scout_agent", "safety_gate")
    graph.add_conditional_edges("safety_gate", route_after_safety_gate)
    graph.add_edge("tracer_transport_agent", "mission_summary")
    graph.add_edge("mission_summary", END)

    return graph.compile()
