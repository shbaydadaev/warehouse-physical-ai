"""ROS 2 Launch file bridging Gazebo Harmonic/Fortress topics for Tracer 1.0 & Unitree Go1.

Compatible across ROS 2 Humble, Jazzy, and Kilted via `ros_gz_bridge`.
Usage inside a ROS 2 + Gazebo container:
  ros2 launch sim/gazebo/ros2_gz_sim.launch.py
"""

from __future__ import annotations

from pathlib import Path

from launch import LaunchDescription
from launch.actions import ExecuteProcess
from launch_ros.actions import Node


WORLD_SDF = str(Path(__file__).resolve().parent / "warehouse_world.sdf")


def generate_launch_description() -> LaunchDescription:
    gz_sim = ExecuteProcess(
        cmd=["gz", "sim", "-r", "-s", WORLD_SDF],
        output="screen",
    )

    # Parameterized ros_gz_bridge mapping Gazebo transport topics <-> ROS 2 topics
    gz_bridge = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        name="warehouse_fleet_gz_bridge",
        arguments=[
            "/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock",
            "/tracer_1/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist",
            "/tracer_1/odom@nav_msgs/msg/Odometry[gz.msgs.Odometry",
            "/tracer_1/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan",
            "/unitree_go1/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist",
            "/unitree_go1/odom@nav_msgs/msg/Odometry[gz.msgs.Odometry",
            "/unitree_go1/imu@sensor_msgs/msg/Imu[gz.msgs.IMU",
            "/unitree_go1/front_stereo/image_raw@sensor_msgs/msg/Image[gz.msgs.Image",
        ],
        output="screen",
    )

    return LaunchDescription([gz_sim, gz_bridge])
