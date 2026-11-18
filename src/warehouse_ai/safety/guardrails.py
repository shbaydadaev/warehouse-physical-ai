"""Deterministic Safety & Verification Layer (Pre-Execution Guardrail Sandbox).

Validates every proposed LLM/VLM/MCP robot action against:
1. Global & per-robot E-Stop interlocks and human proximity thresholds.
2. Battery state-of-charge (SOC) and motor thermal envelopes.
3. Warehouse 2D geofencing, keep-out zones, and human-occupied lanes.
4. Embodiment-specific terrain & slope rules (e.g., wheeled Tracer 1.0 blocked from
   stairs/uneven terrain >8 deg, while quadruped Unitree Go1 is permitted with stair gait).
5. Velocity, body-pose, and payload clamping/rejection.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from warehouse_ai.schemas import FleetSnapshot, Go1GaitMode, RiskLevel, SafetyVerdict


DEFAULT_SAFETY_CONFIG = Path(__file__).resolve().parents[3] / "config" / "warehouse_safety.yaml"


class SafetyVerifier:
    """Deterministic guardrail engine sitting between AI tool calls and ROS 2 execution."""

    def __init__(self, config_path: Path | str | None = None) -> None:
        path = Path(config_path) if config_path else DEFAULT_SAFETY_CONFIG
        with path.open("r", encoding="utf-8") as f:
            self.cfg: dict[str, Any] = yaml.safe_load(f)
        self.audit_log: list[SafetyVerdict] = []

    def get_zones(self) -> dict[str, Any]:
        return dict(self.cfg.get("zones", {}))

    def verify(
        self,
        robot_id: str,
        action: str,
        params: dict[str, Any],
        snapshot: FleetSnapshot,
    ) -> SafetyVerdict:
        violations: list[str] = []
        sanitized = dict(params)
        risk = RiskLevel.LOW

        # Allow emergency stops unconditionally
        if action in {"trigger_emergency_stop", "damping_stop"}:
            verdict = SafetyVerdict(
                approved=True,
                risk_level=RiskLevel.LOW,
                robot_id=robot_id,
                action=action,
                reason="Emergency stop commands are always permitted.",
                sanitized_params=sanitized,
            )
            self.audit_log.append(verdict)
            return verdict

        robot_cfg = self.cfg["robots"].get(robot_id)
        if not robot_cfg:
            return self._record_blocked(robot_id, action, sanitized, [f"Unknown robot_id '{robot_id}'."])

        robot_state = snapshot.tracer_1 if robot_id == "tracer_1" else snapshot.unitree_go1

        # 1. Global / local E-Stop check
        if snapshot.global_estop or robot_state.estop_active:
            if action != "reset_emergency_stop":
                violations.append("E-Stop is active; all motion and actuation skills are locked out.")

        # 2. Human proximity check
        min_human_dist = float(self.cfg.get("human_proximity_stop_m", 1.2))
        if robot_state.nearest_human_m < min_human_dist and action not in {"tracer_dock_charger", "go1_capture_inspection"}:
            violations.append(
                f"Human detected at {robot_state.nearest_human_m:.2f}m (< {min_human_dist:.2f}m safety buffer)."
            )

        # 3. Battery & thermal checks
        min_batt = float(self.cfg.get("min_dispatch_battery_pct", 20.0))
        is_charging_move = action == "tracer_dock_charger" or sanitized.get("target_zone") == "charging_bay"
        if robot_state.battery_pct < min_batt and not is_charging_move and action not in {"go1_capture_inspection"}:
            violations.append(
                f"Battery SOC {robot_state.battery_pct:.1f}% is below {min_batt:.1f}% dispatch minimum; must dock to charger."
            )

        max_temp = float(robot_cfg.get("max_motor_temp_c", 70.0))
        if robot_state.motor_temp_c > max_temp:
            violations.append(
                f"Motor temperature {robot_state.motor_temp_c:.1f}C exceeds thermal limit {max_temp:.1f}C."
            )

        # 4. Zone, geofence, and terrain compatibility checks
        if "target_zone" in sanitized:
            zone_name = str(sanitized["target_zone"])
            zones = self.cfg.get("zones", {})
            if zone_name not in zones:
                violations.append(f"Unknown warehouse zone '{zone_name}'. Valid zones: {sorted(zones.keys())}.")
            else:
                z = zones[zone_name]
                if z.get("restricted") or z.get("human_occupied"):
                    violations.append(
                        f"Zone '{zone_name}' is restricted / active human forklift lane ({z.get('description')})."
                    )
                terrain = z.get("terrain", "flat_concrete")
                if terrain not in robot_cfg.get("allowed_terrains", []):
                    violations.append(
                        f"Embodiment mismatch: {robot_id} ({robot_cfg['embodiment']}) cannot traverse terrain "
                        f"'{terrain}' in zone '{zone_name}'. Allowed: {robot_cfg['allowed_terrains']}."
                    )
                slope = float(z.get("slope_deg", 0.0))
                if slope > float(robot_cfg.get("max_slope_deg", 8.0)):
                    violations.append(
                        f"Slope {slope:.1f} deg in '{zone_name}' exceeds {robot_id} gradeability limit "
                        f"({robot_cfg['max_slope_deg']} deg)."
                    )
                # Auto-upgrade Go1 gait to climb_stairs if entering stairs_and_grating
                if robot_id == "unitree_go1" and terrain == "stairs_and_grating":
                    requested_gait = sanitized.get("gait_mode", snapshot.unitree_go1.gait_mode.value)
                    if requested_gait != Go1GaitMode.CLIMB_STAIRS.value:
                        sanitized["gait_mode"] = Go1GaitMode.CLIMB_STAIRS.value
                        sanitized["speed_mps"] = min(
                            float(sanitized.get("speed_mps", 0.45)),
                            float(robot_cfg.get("max_stair_vel_mps", 0.5)),
                        )
                        risk = RiskLevel.MEDIUM

        # Raw coordinate geofence check if (x, y) passed directly
        if "x" in sanitized and "y" in sanitized:
            bounds = self.cfg["warehouse_bounds"]
            x, y = float(sanitized["x"]), float(sanitized["y"])
            if not (bounds["x_min"] <= x <= bounds["x_max"] and bounds["y_min"] <= y <= bounds["y_max"]):
                violations.append(
                    f"Target ({x:.2f}, {y:.2f}) outside warehouse geofence "
                    f"[{bounds['x_min']}..{bounds['x_max']}, {bounds['y_min']}..{bounds['y_max']}]."
                )

        # 5. Embodiment-specific kinematic, payload, and pose checks
        if robot_id == "tracer_1":
            if "payload_kg" in sanitized:
                payload = float(sanitized["payload_kg"])
                max_payload = float(robot_cfg["max_payload_kg"])
                if payload < 0 or payload > max_payload:
                    violations.append(
                        f"Payload {payload:.1f}kg exceeds Tracer 1.0 rated limit of {max_payload:.1f}kg."
                    )
            if "linear_vel_mps" in sanitized or "speed_mps" in sanitized:
                key = "linear_vel_mps" if "linear_vel_mps" in sanitized else "speed_mps"
                max_v = float(robot_cfg["max_linear_vel_mps"])
                req_v = float(sanitized[key])
                if abs(req_v) > max_v:
                    sanitized[key] = max(-max_v, min(max_v, req_v))
                    risk = RiskLevel.MEDIUM
            if "angular_vel_rps" in sanitized:
                max_w = float(robot_cfg["max_angular_vel_rps"])
                req_w = float(sanitized["angular_vel_rps"])
                if abs(req_w) > max_w:
                    sanitized["angular_vel_rps"] = max(-max_w, min(max_w, req_w))
                    risk = RiskLevel.MEDIUM

        elif robot_id == "unitree_go1":
            if "gait_mode" in sanitized:
                gait = str(sanitized["gait_mode"])
                if gait not in robot_cfg["allowed_gaits"]:
                    violations.append(f"Invalid Go1 gait '{gait}'. Allowed: {robot_cfg['allowed_gaits']}.")
            if "speed_mps" in sanitized:
                gait = str(sanitized.get("gait_mode", snapshot.unitree_go1.gait_mode.value))
                max_v = (
                    float(robot_cfg["max_stair_vel_mps"])
                    if gait == Go1GaitMode.CLIMB_STAIRS.value
                    else float(robot_cfg["max_linear_vel_mps"])
                )
                req_v = float(sanitized["speed_mps"])
                if abs(req_v) > max_v:
                    sanitized["speed_mps"] = max(-max_v, min(max_v, req_v))
                    risk = RiskLevel.MEDIUM
            if "body_height_m" in sanitized:
                h_min, h_max = robot_cfg["body_height_range_m"]
                h = float(sanitized["body_height_m"])
                if not (h_min <= h <= h_max):
                    sanitized["body_height_m"] = max(h_min, min(h_max, h))
                    risk = RiskLevel.MEDIUM
            for tilt_key in ("pitch_rad", "roll_rad"):
                if tilt_key in sanitized:
                    max_tilt = float(robot_cfg["max_body_tilt_rad"])
                    val = float(sanitized[tilt_key])
                    if abs(val) > max_tilt:
                        sanitized[tilt_key] = max(-max_tilt, min(max_tilt, val))
                        risk = RiskLevel.MEDIUM

        if violations:
            return self._record_blocked(robot_id, action, sanitized, violations)

        reason = (
            "Approved with deterministic parameter clamping/adaptation."
            if sanitized != params
            else "Approved: all kinematic, terrain, battery, and safety constraints satisfied."
        )
        verdict = SafetyVerdict(
            approved=True,
            risk_level=risk,
            robot_id=robot_id,
            action=action,
            reason=reason,
            sanitized_params=sanitized,
        )
        self.audit_log.append(verdict)
        return verdict

    def _record_blocked(
        self,
        robot_id: str,
        action: str,
        sanitized: dict[str, Any],
        violations: list[str],
    ) -> SafetyVerdict:
        verdict = SafetyVerdict(
            approved=False,
            risk_level=RiskLevel.BLOCKED,
            robot_id=robot_id,
            action=action,
            reason="; ".join(violations),
            sanitized_params=sanitized,
            violations=violations,
        )
        self.audit_log.append(verdict)
        return verdict
