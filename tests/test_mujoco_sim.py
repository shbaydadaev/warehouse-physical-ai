"""Physics simulation tests for MuJoCo 4.0 Warehouse Fleet, Rosbridge WS, and Isaac Lab cfg."""

from __future__ import annotations

import asyncio
import importlib.util
from pathlib import Path

import pytest

from warehouse_ai.models.router import HybridModelRouter
from warehouse_ai.orchestrator.graph import build_warehouse_orchestrator
from warehouse_ai.ros_bridge.transport import RosbridgeContainerBridge
from warehouse_ai.sim.mujoco_env import MuJoCoRosbridgeServer, MuJoCoWarehouseBridge
from warehouse_ai.skills.registry import RobotSkillLibrary


@pytest.mark.asyncio
async def test_mujoco_physics_standing_contacts_and_dynamic_payload() -> None:
    bridge = MuJoCoWarehouseBridge()
    snap = await bridge.get_snapshot()

    # Unitree Go1 stands on all 4 feet with positive ground contact forces in MuJoCo
    assert len(snap.unitree_go1.foot_forces_n) == 4
    assert sum(snap.unitree_go1.foot_forces_n) > 80.0
    assert 0.18 <= snap.unitree_go1.body_height_m <= 0.36

    # Tracer 1.0 wheel velocity command physically advances chassis X position
    x_before = snap.tracer_1.pose.x
    await bridge.execute_tracer_command("cmd_vel", {"linear_vel_mps": 1.0, "angular_vel_rps": 0.0, "duration_s": 0.6})
    snap_after = await bridge.get_snapshot()
    assert snap_after.tracer_1.pose.x > x_before + 0.15

    # Loading 65kg tote updates MjModel body_mass dynamically
    load_obs = await bridge.execute_tracer_command("manage_payload", {"operation": "load", "payload_kg": 65.0})
    assert load_obs["tote_mass_kg_in_mujoco"] == 65.5


@pytest.mark.asyncio
async def test_langgraph_end_to_end_over_real_mujoco_physics() -> None:
    bridge = MuJoCoWarehouseBridge()
    skills = RobotSkillLibrary(bridge=bridge)
    app = build_warehouse_orchestrator(skills=skills, router=HybridModelRouter())

    state = await app.ainvoke(
        {
            "mission_prompt": (
                "Send Unitree Go1 up the stairs to inspect mezzanine_b2 and dispatch "
                "Tracer 1.0 with a 65kg replacement tote from dock_a to aisle_3."
            ),
            "execution_mode": "rehearsal",
        }
    )

    assert state["abort_mission"] is False
    assert state["go1_report"]["simulator"] == "mujoco_4.0"
    assert state["go1_report"]["inspected_zone"] == "mezzanine_b2"
    assert state["tracer_report"]["delivered_to"] == "aisle_3"
    assert bridge.total_physics_steps > 1500


@pytest.mark.asyncio
async def test_mujoco_rosbridge_websocket_roundtrip() -> None:
    mj_bridge = MuJoCoWarehouseBridge()
    server = MuJoCoRosbridgeServer(bridge=mj_bridge, host="127.0.0.1", tracer_port=19191, go1_port=19192)
    srv_task = asyncio.create_task(server.serve_forever())
    await asyncio.sleep(0.15)

    try:
        ws_client = RosbridgeContainerBridge(
            tracer_ws_url="ws://127.0.0.1:19191",
            go1_ws_url="ws://127.0.0.1:19192",
            allow_sim_fallback=False,
        )
        tr_res = await ws_client.execute_tracer_command("manage_payload", {"operation": "load", "payload_kg": 40.0})
        go1_res = await ws_client.execute_go1_command("set_gait_mode", {"gait_mode": "trot"})
        assert tr_res["transport"] == "rosbridge_ws"
        assert go1_res["transport"] == "rosbridge_ws"
        assert mj_bridge.tracer_payload_kg == 40.0
    finally:
        srv_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await srv_task


def test_isaac_lab_config_exports_cleanly() -> None:
    import sys

    cfg_path = Path(__file__).resolve().parents[1] / "sim" / "isaac_lab" / "warehouse_fleet_env_cfg.py"
    spec = importlib.util.spec_from_file_location("warehouse_fleet_env_cfg", cfg_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    exported = mod.WarehouseIsaacLabConfig().to_isaaclab_dict()
    assert exported["scene"]["num_envs"] == 64
    assert "unitree_go1" in exported and "tracer_1" in exported
