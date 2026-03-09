"""
contour_trace_bringup.launch.py — Launch everything needed for contour tracing.

Includes:
  1. real_robot.launch.py  (robot + camera + MoveIt2 + RViz)
  2. contour_trace_node    (camera capture + IK + trajectory + RViz markers)

Usage:
  ros2 launch my_robot_vision contour_trace_bringup.launch.py
  ros2 launch my_robot_vision contour_trace_bringup.launch.py click:=true
  ros2 launch my_robot_vision contour_trace_bringup.launch.py simulate:=true
  ros2 launch my_robot_vision contour_trace_bringup.launch.py num_points:=30 speed:=0.3

Or run node separately (if real_robot.launch.py is already running):
  ros2 run my_robot_vision contour_trace_node --ros-args \\
      -p click:=true -p num_points:=25 -p draw_z:=0.05
"""

from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    TimerAction,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
import os


def generate_launch_description():

    # ── Arguments (forwarded to contour_trace_node as ROS params) ──
    args = [
        DeclareLaunchArgument("click",        default_value="false"),
        DeclareLaunchArgument("num_points",   default_value="25"),
        DeclareLaunchArgument("draw_z",       default_value="0.05"),
        DeclareLaunchArgument("place_x",      default_value="0.25"),
        DeclareLaunchArgument("place_y",      default_value="0.0"),
        DeclareLaunchArgument("scale",        default_value="1.0"),
        DeclareLaunchArgument("speed",        default_value="0.4"),
        DeclareLaunchArgument("max_gap_cm",   default_value="1.0"),
        DeclareLaunchArgument("ground_depth", default_value="0.70"),
        DeclareLaunchArgument("simulate",     default_value="false"),
    ]

    # ── Include the full robot bringup (robot + MoveIt + RViz + camera) ──
    bringup_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(
                get_package_share_directory("my_robot_bringup"),
                "launch", "real_robot.launch.py",
            )
        ),
        launch_arguments={"enable_camera": "true"}.items(),
    )

    # ── Contour trace node (delayed 15s for MoveIt2 + RViz to load) ──
    contour_node = TimerAction(
        period=15.0,
        actions=[
            Node(
                package="my_robot_vision",
                executable="contour_trace_node",
                name="contour_trace_node",
                output="screen",
                parameters=[{
                    "click":        LaunchConfiguration("click"),
                    "num_points":   LaunchConfiguration("num_points"),
                    "draw_z":       LaunchConfiguration("draw_z"),
                    "place_x":      LaunchConfiguration("place_x"),
                    "place_y":      LaunchConfiguration("place_y"),
                    "scale":        LaunchConfiguration("scale"),
                    "speed":        LaunchConfiguration("speed"),
                    "max_gap_cm":   LaunchConfiguration("max_gap_cm"),
                    "ground_depth": LaunchConfiguration("ground_depth"),
                    "simulate":     LaunchConfiguration("simulate"),
                }],
            ),
        ],
    )

    return LaunchDescription(args + [bringup_launch, contour_node])
