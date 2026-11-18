#!/usr/bin/env python3
"""ROS 2 Skill Bridge Node for Unitree Go1 Quadruped (Humble / Foxy / Jazzy).

Runs inside the isolated `unitree_go1` Docker container alongside `unitree_ros2_to_real`
(`unitree_legged_sdk` UDP bridge to 192.168.123.161) and `rosbridge_websocket` (port 9092).
Translates validated agent skill commands into Go1 gait modes, body Euler poses (for active
vision shelf inspection), and velocity/waypoint targets.
"""

from __future__ import annotations

import json
import os
from typing import Any

import rclpy
from geometry_msgs.msg import PoseStamped, Twist, Vector3
from rclpy.node import Node
from std_msgs.msg import String


GO1_GAIT_CODES = {
    "idle": 0,
    "stand": 1,
    "trot": 2,
    "climb_stairs": 3,
    "damping": 7,
}


class Go1SkillBridgeNode(Node):
    def __init__(self) -> None:
        super().__init__("go1_skill_bridge_node")
        self.ros_distro = os.environ.get("ROS_DISTRO", "humble")
        self.estop_active = False
        self.gait_mode = "stand"

        self.cmd_vel_pub = self.create_publisher(Twist, "/unitree_go1/cmd_vel", 10)
        self.body_euler_pub = self.create_publisher(Vector3, "/unitree_go1/body_euler", 10)
        self.high_mode_pub = self.create_publisher(String, "/unitree_go1/high_cmd_json", 10)
        self.goal_pub = self.create_publisher(PoseStamped, "/unitree_go1/goal_pose", 10)

        self.create_subscription(String, "/unitree_go1/agent_skill_cmd", self._on_skill_cmd, 10)
        self.create_subscription(String, "/unitree_go1/estop", self._on_estop, 10)

        self.get_logger().info(
            f"Unitree Go1 Skill Bridge online [ROS_DISTRO={self.ros_distro}, UDP=192.168.123.161]"
        )

    def _on_estop(self, msg: String) -> None:
        data = json.loads(msg.data)
        self.estop_active = bool(data.get("estop", True))
        if self.estop_active:
            self.gait_mode = "damping"
            self.cmd_vel_pub.publish(Twist())
            self._publish_high_mode("damping", body_height_m=0.18)
            self.get_logger().warn("E-STOP ENGAGED: Unitree Go1 switched to DAMPING mode (code 7)")

    def _publish_high_mode(self, gait: str, body_height_m: float = 0.30) -> None:
        msg = String()
        msg.data = json.dumps(
            {
                "mode_code": GO1_GAIT_CODES.get(gait, 1),
                "gait_name": gait,
                "body_height_m": body_height_m,
            }
        )
        self.high_mode_pub.publish(msg)

    def _on_skill_cmd(self, msg: String) -> None:
        if self.estop_active:
            self.get_logger().error("Rejected Go1 skill command while E-Stop is active.")
            return

        payload: dict[str, Any] = json.loads(msg.data)
        cmd = payload.get("cmd")
        params = payload.get("params", {})

        if cmd == "set_gait_mode":
            self.gait_mode = str(params.get("gait_mode", "stand"))
            self._publish_high_mode(self.gait_mode)
        elif cmd == "adjust_body_pose":
            euler = Vector3()
            euler.x = float(params.get("roll_rad", 0.0))
            euler.y = float(params.get("pitch_rad", 0.0))
            euler.z = 0.0
            self.body_euler_pub.publish(euler)
            self._publish_high_mode(self.gait_mode, float(params.get("body_height_m", 0.30)))
        elif cmd == "navigate_and_patrol":
            gait = str(params.get("gait_mode", "trot"))
            self.gait_mode = gait
            self._publish_high_mode(gait)
            goal = PoseStamped()
            goal.header.frame_id = "map"
            goal.header.stamp = self.get_clock().now().to_msg()
            self.goal_pub.publish(goal)
            self.get_logger().info(f"Go1 patrolling '{params.get('target_zone')}' in '{gait}' gait")


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = Go1SkillBridgeNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
