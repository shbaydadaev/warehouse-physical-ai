"""NVIDIA Isaac Sim / Isaac Lab Multi-Robot Digital Twin & Synthetic Data Configuration.

Defines a unified warehouse scene (`WarehouseFleetSceneCfg`), domain randomization events
for overcoming real-world data scarcity (`SyntheticDomainRandCfg`), and heterogeneous
actuation groups for:
1. Unitree Go1 Quadruped (`UNITREE_GO1_CFG` 12-DoF implicit PD locomotion + RayCaster + TiledCamera)
2. Tracer 1.0 Warehouse AMR (differential wheel velocity articulation + dynamic payload mass randomization)

Run on an NVIDIA RTX / DGX workstation inside the official Isaac Lab container:
  ./isaaclab.sh -p sim/isaac_lab/warehouse_fleet_env_cfg.py --headless --num_envs 64
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class TracerIsaacArticulationSpec:
    prim_path: str = "{ENV_REGEX_NS}/Tracer_1"
    usd_path: str = "omniverse://localhost/NVIDIA/Assets/Robots/Agilex/Tracer/tracer_1.usd"
    wheel_joints: tuple[str, str] = ("left_wheel_joint", "right_wheel_joint")
    wheel_damping: float = 25.0
    max_wheel_vel_rad_s: float = 25.0
    payload_mass_rand_range_kg: tuple[float, float] = (0.0, 100.0)


@dataclass
class Go1IsaacArticulationSpec:
    prim_path: str = "{ENV_REGEX_NS}/Unitree_Go1"
    usd_path: str = "omniverse://localhost/NVIDIA/Assets/Isaac/4.5/Isaac/Robots/Unitree/Go1/go1.usd"
    joint_names_expr: tuple[str, ...] = (".*_hip_joint", ".*_thigh_joint", ".*_calf_joint")
    stiffness_kp: float = 40.0
    damping_kd: float = 1.0
    nominal_stand_pose: dict[str, float] = field(
        default_factory=lambda: {
            ".*L_hip_joint": 0.1,
            ".*R_hip_joint": -0.1,
            "F[L,R]_thigh_joint": 0.8,
            "R[L,R]_thigh_joint": 1.0,
            ".*_calf_joint": -1.5,
        }
    )


@dataclass
class SyntheticDomainRandSpec:
    """Synthetic Data Pipeline & Sim-to-Real Domain Randomization parameters."""

    floor_static_friction_range: tuple[float, float] = (0.55, 1.25)
    floor_dynamic_friction_range: tuple[float, float] = (0.45, 1.05)
    tracer_payload_mass_kg_range: tuple[float, float] = (0.0, 100.0)
    go1_base_com_offset_m_range: tuple[float, float] = (-0.03, 0.03)
    lighting_intensity_lux_range: tuple[float, float] = (400.0, 3500.0)
    rack_barcode_texture_randomization: bool = True
    camera_extrinsic_jitter_rad: float = 0.015


@dataclass
class WarehouseIsaacLabConfig:
    """Top-level configuration exportable to `isaaclab.envs.ManagerBasedRLEnvCfg`."""

    warehouse_usd: str = (
        "omniverse://localhost/NVIDIA/Assets/Isaac/4.5/Isaac/Environments/Simple_Warehouse/full_warehouse.usd"
    )
    decimation: int = 4
    physics_dt: float = 0.005  # 200 Hz PhysX 5 GPU rigid-body solver -> 50 Hz RL policy step
    num_envs: int = 64
    env_spacing_m: float = 65.0
    tracer: TracerIsaacArticulationSpec = field(default_factory=TracerIsaacArticulationSpec)
    unitree_go1: Go1IsaacArticulationSpec = field(default_factory=Go1IsaacArticulationSpec)
    domain_rand: SyntheticDomainRandSpec = field(default_factory=SyntheticDomainRandSpec)

    def to_isaaclab_dict(self) -> dict[str, Any]:
        return {
            "warehouse_usd": self.warehouse_usd,
            "sim": {"dt": self.physics_dt, "decimation": self.decimation, "device": "cuda:0"},
            "scene": {"num_envs": self.num_envs, "env_spacing": self.env_spacing_m},
            "tracer_1": self.tracer.__dict__,
            "unitree_go1": self.unitree_go1.__dict__,
            "synthetic_domain_randomization": self.domain_rand.__dict__,
        }


if __name__ == "__main__":
    import json

    cfg = WarehouseIsaacLabConfig()
    print(json.dumps(cfg.to_isaaclab_dict(), indent=2))
