"""Command-line interface for running missions, physics sim, and inspecting hybrid models."""

from __future__ import annotations

import argparse
import asyncio
import json

from warehouse_ai.models.router import HybridModelRouter
from warehouse_ai.orchestrator.graph import build_warehouse_orchestrator
from warehouse_ai.ros_bridge.transport import create_fleet_bridge
from warehouse_ai.skills.registry import RobotSkillLibrary


DEFAULT_MISSION = (
    "Send Unitree Go1 up the stairs to inspect mezzanine_b2 for damaged pallets, "
    "verify aisle_3 clearance, and dispatch Tracer 1.0 with a 65kg replacement tote from dock_a to aisle_3."
)


async def _run_mission(prompt: str, mode: str, bridge_mode: str, as_json: bool) -> None:
    bridge = create_fleet_bridge(bridge_mode)
    skills = RobotSkillLibrary(bridge=bridge)
    router = HybridModelRouter()
    app = build_warehouse_orchestrator(skills=skills, router=router)
    final_state = await app.ainvoke({"mission_prompt": prompt, "execution_mode": mode})
    if as_json:
        print(json.dumps(final_state, indent=2))
    else:
        print("=" * 78)
        print(f"WAREHOUSE PHYSICAL AI — MULTI-ROBOT MISSION [bridge={bridge_mode}]")
        print("=" * 78)
        print(f"Mission Prompt: {prompt}\n")
        print(final_state["final_summary"])
        if hasattr(bridge, "total_physics_steps"):
            print(f"- MuJoCo 4.0 Rigid-Body Physics Steps Executed: {bridge.total_physics_steps}")
        print("=" * 78)


def _print_models() -> None:
    router = HybridModelRouter()
    print("Configured Cloud (Gemini / Claude / GPT) + Workstation vLLM + Jetson Edge Models:")
    print("-" * 78)
    for key, spec in router.list_specs().items():
        live = router.probe_local_endpoint(spec, timeout_s=0.3)
        status = "LIVE" if live else "OFFLINE/UNSET"
        print(f"[{status:13}] {key:26} -> {spec.model} ({spec.provider})")
        if spec.base_url:
            print(f"                endpoint: {spec.base_url}")
        if spec.notes:
            print(f"                notes:    {spec.notes}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Warehouse Physical AI Fleet Orchestrator CLI")
    sub = parser.add_subparsers(dest="command", required=False)

    run_p = sub.add_parser("mission", help="Run a multi-robot LangGraph warehouse mission")
    run_p.add_argument("--prompt", default=DEFAULT_MISSION, help="Natural language mission goal")
    run_p.add_argument(
        "--mode",
        choices=["auto", "live_llm", "rehearsal"],
        default="auto",
        help="Execution mode (auto probes configured LLM/VLM servers and falls back to rehearsal)",
    )
    run_p.add_argument(
        "--bridge",
        choices=["mujoco", "sim", "rosbridge", "live"],
        default="mujoco",
        help="Backend transport: real MuJoCo 4.0 physics ('mujoco'), fast digital twin ('sim'), or Docker rosbridge ('rosbridge')",
    )
    run_p.add_argument("--json", action="store_true", help="Output full LangGraph state as JSON")

    sub.add_parser("models", help="Inspect Gemini, Claude, GPT, vLLM, and Jetson Ollama endpoints")

    args = parser.parse_args()
    if args.command == "models":
        _print_models()
    else:
        prompt = getattr(args, "prompt", DEFAULT_MISSION)
        mode = getattr(args, "mode", "auto")
        bridge_mode = getattr(args, "bridge", "mujoco")
        as_json = getattr(args, "json", False)
        asyncio.run(_run_mission(prompt=prompt, mode=mode, bridge_mode=bridge_mode, as_json=as_json))


if __name__ == "__main__":
    main()
