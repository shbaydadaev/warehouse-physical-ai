#!/usr/bin/env python3
"""ROS 2 Skill Bridge Node for Tracer 1.0 Warehouse AMR (Humble / Jazzy / Kilted / Rolling).

Runs inside the isolated `tracer_amr` Docker container alongside `tracer_ros2` (SocketCAN
`ugv_sdk`), `nav2_bringup`, and `rosbridge_websocket` (port 9091).
Subscribes to JSON skill dispatches on `/tracer_1/agent_skill_cmd` and `/tracer_1/estop`
and publishes standard `geometry_msgs/Twist`, `geometry_msgs/PoseStamped` (Nav2), and
payload interlock commands.
"""

from __future__ import annotations

import json
import os
from typing import Any

import rclpy
from geometry_msgs.msg import PoseStamped, Twist
from rclpy.node import Node
from std_msgs.msg import Bool, String


ZONE_WAYPOINTS = {
    "dock_a": (4.0, 5.0),
    "aisle_1": (18.0, 8.0),
    "aisle_3": (32.0, 16.0),
    "charging_bay": (2.0, 2.0),
}


class TracerSkillBridgeNode(Node):
    def __init__(self) -> None:
        super().__init__("tracer_skill_bridge_node")
        self.ros_distro = os.environ.get("ROS_DISTRO", "jazzy")
        self.estop_active = False

        self.cmd_vel_pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self.goal_pub = self.create_publisher(PoseStamped, "/goal_pose", 10)
        self.payload_pub = self.create_publisher(Bool, "/tracer_1/payload_lock", 10)
        self.telemetry_pub = self.create_publisher(String, "/tracer_1/telemetry_json", 10)

        self.create_subscription(String, "/tracer_1/agent_skill_cmd", self._on_skill_cmd, 10)
        self.create_subscription(String, "/tracer_1/estop", self._on_estop, 10)
        self.create_timer(1.0, self._publish_heartbeat)

        self.get_logger().info(
            f"Tracer 1.0 Skill Bridge online [ROS_DISTRO={self.ros_distro}, CAN=can0]"
        )

    def _on_estop(self, msg: String) -> None:
        data = json.loads(msg.data)
        self.estop_active = bool(data.get("estop", True))
        if self.estop_active:
            self.cmd_vel_pub.publish(Twist())
            self.get_logger().warn("E-STOP ENGAGED: Published zero Twist to Tracer 1.0 /cmd_vel")

    def _on_skill_cmd(self, msg: String) -> None:
        if self.estop_active:
            self.get_logger().error("Rejected skill command while E-Stop is active.")
            return

        payload: dict[str, Any] = json.loads(msg.data)
        cmd = payload.get("cmd")
        params = payload.get("params", {})

        if cmd == "cmd_vel":
            twist = Twist()
            twist.linear.x = float(params.get("linear_vel_mps", 0.0))
            twist.angular.z = float(params.get("angular_vel_rps", 0.0))
            self.cmd_vel_pub.publish(twist)
        elif cmd in ("navigate_to_zone", "dock_charger"):
            zone = params.get("target_zone", "charging_bay")
            x, y = ZONE_WAYPOINTS.get(zone, (2.0, 2.0))
            goal = PoseStamped()
            goal.header.frame_id = "map"
            goal.header.stamp = self.get_clock().now().to_msg()
            goal.pose.position.x = x
            goal.pose.position.y = y
            goal.pose.orientation.w = 1.0
            self.goal_pub.publish(goal)
            self.get_logger().info(f"Dispatched Nav2 goal '{zone}' ({x}, {y})")
        elif cmd == "manage_payload":
            lock_msg = Bool()
            lock_msg.data = params.get("operation") in ("load", "lock")
            self.payload_pub.publish(lock_msg)

    def _publish_heartbeat(self) -> None:
        out = String()
        out.data = json.dumps(
            {
                "robot_id": "tracer_1",
                "ros_distro": self.ros_distro,
                "estop_active": self.estop_active,
            }
        )
        self.telemetry_pub.publish(out)


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = TracerSkillBridgeNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
