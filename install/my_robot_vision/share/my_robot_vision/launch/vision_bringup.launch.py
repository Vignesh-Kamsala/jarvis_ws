"""
vision_bringup.launch.py — One command to launch everything.

Includes:
  1. real_robot.launch.py (robot + camera + MoveIt2 + RViz)
  2. yolo_pick_node (YOLO detection + OpenCV window + /pick service)

Usage:
    ros2 launch my_robot_vision vision_bringup.launch.py

Then in another terminal:
    ros2 service call /pick std_srvs/srv/Trigger
"""

from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
import os


def generate_launch_description():

    # ── Include the full robot bringup ─────────────────────────────
    bringup_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(
                get_package_share_directory("my_robot_bringup"),
                "launch", "real_robot.launch.py",
            )
        ),
        # Pass through: camera enabled by default
        launch_arguments={"enable_camera": "true"}.items(),
    )

    # ── YOLO Vision + Pick Node (delayed 15s for RViz + MoveIt to fully load) ──
    yolo_node = TimerAction(
        period=15.0,
        actions=[
            Node(
                package="my_robot_vision",
                executable="yolo_pick_node",
                name="yolo_pick_node",
                output="screen",
            ),
        ],
    )

    return LaunchDescription([
        bringup_launch,
        yolo_node,
    ])
