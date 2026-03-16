"""
real_robot.launch.py — Launch the physical robotic arm with MoveIt2 + RealSense.

Launches:
  1. robot_state_publisher   — TF from URDF (no sim time)
  2. pca9685_hardware_node   — servo driver (subscribes to trajectories, publishes joint_states)
  3. joint_feedback_controller — optional closed-loop correction from /joint_states
  4. MoveIt2 move_group      — motion planning (is_sim=false)
  5. RViz2                   — visualization
  6. RealSense camera        — depth + RGB (optional, enabled by default)

Usage:
  ros2 launch my_robot_bringup real_robot.launch.py
  ros2 launch my_robot_bringup real_robot.launch.py simulate:=true   # no hardware
  ros2 launch my_robot_bringup real_robot.launch.py enable_camera:=false  # no camera
"""

import os
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, TimerAction, IncludeLaunchDescription, SetEnvironmentVariable
from launch.conditions import IfCondition
from launch.substitutions import Command, LaunchConfiguration, PythonExpression
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from ament_index_python.packages import get_package_share_directory
from moveit_configs_utils import MoveItConfigsBuilder


def generate_launch_description():
    # ── Arguments ──────────────────────────────────────────────────
    simulate_arg = DeclareLaunchArgument(
        "simulate", default_value="false",
        description="Run in simulate mode (no I2C hardware)"
    )
    simulate = LaunchConfiguration("simulate")

    camera_arg = DeclareLaunchArgument(
        "enable_camera", default_value="true",
        description="Enable RealSense depth camera"
    )
    enable_camera = LaunchConfiguration("enable_camera")

    feedback_arg = DeclareLaunchArgument(
        "enable_feedback_control", default_value="true",
        description="Run joint feedback controller (/joint_states -> corrected arm trajectory)"
    )
    enable_feedback_control = LaunchConfiguration("enable_feedback_control")

    # ── Paths ──────────────────────────────────────────────────────
    desc_pkg = get_package_share_directory("my_robot_description")
    moveit_pkg = get_package_share_directory("my_robot_moveit")
    urdf_path = os.path.join(desc_pkg, "urdf", "my_robot.urdf.xacro")

    # ── Robot Description (URDF) ───────────────────────────────────
    # use_gazebo=false, use_rviz_sim=false → real hardware mode
    robot_description = ParameterValue(
        Command([
            "xacro ", urdf_path,
            " use_gazebo:=false",
            " use_rviz_sim:=false",
        ]),
        value_type=str,
    )

    # ── Robot State Publisher ──────────────────────────────────────
    rsp_node = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        parameters=[{
            "robot_description": robot_description,
            "use_sim_time": False,
        }],
    )

    # ── PCA9685 Hardware Driver ───────────────────────────────────
    hw_node = Node(
        package="robotic_arm_drivers",
        executable="pca9685_hardware_node",
        name="pca9685_hardware_node",
        output="screen",
        parameters=[{
            "simulate": simulate,
        }],
    )

    feedback_node = Node(
        package="robotic_arm_drivers",
        executable="joint_feedback_controller",
        name="joint_feedback_controller",
        output="screen",
        condition=IfCondition(enable_feedback_control),
        parameters=[{
            "joint_state_topic": "/joint_states",
            "target_topic": "/feedback_controller/target_joint_states",
            "command_topic": "/arm_controller/joint_trajectory",
            "controlled_joints": ["joint_1", "joint_2", "joint_3", "joint_4", "joint_5"],
            "control_rate_hz": 20.0,
            "kp": 0.7,
            "max_step_rad": 0.06,
            "deadband_rad": 0.01,
            "command_time_from_start": 0.12,
        }],
    )

    # ── RealSense D435 Camera ─────────────────────────────────────
    # depth_camera.xacro defines ground_link → camera_link in the URDF.
    # The RealSense node publishes camera_link → sensor optical frames.
    camera_node = Node(
        package="realsense2_camera",
        executable="realsense2_camera_node",
        name="realsense2_camera",
        output="screen",
        condition=IfCondition(enable_camera),
        parameters=[{
            # Stream configuration
            "enable_color": True,
            "enable_depth": True,
            "enable_infra1": False,
            "enable_infra2": False,
            "rgb_camera.color_profile": "640x480x90",
            "depth_module.depth_profile": "640x480x90",
            # Pointcloud
            "pointcloud.enable": True,
            # Alignment
            "align_depth.enable": True,
            # TF — RealSense publishes camera_link → sensor frames
            "camera_name": "camera",
            "publish_odom_tf": False,
        }],
    )

    # ── MoveIt2 ───────────────────────────────────────────────────
    moveit_config = (
        MoveItConfigsBuilder("my_robot", package_name="my_robot_moveit")
        .robot_description(
            file_path=urdf_path,
            mappings={
                "use_gazebo": "false",
                "use_rviz_sim": "false",
            },
        )
        .robot_description_semantic(file_path="config/my_robot.srdf")
        .trajectory_execution(file_path="config/moveit_controllers.yaml")
        .to_moveit_configs()
    )

    move_group_node = Node(
        package="moveit_ros_move_group",
        executable="move_group",
        output="screen",
        parameters=[
            moveit_config.to_dict(),
            {"use_sim_time": False},
            {"publish_robot_description_semantic": True},
            # Force OMPL as default: it has Fix-Start-State-Bounds adapter,
            # so minor servo drift (0.01 rad) at startup is corrected automatically.
            # CHOMP lacks this and fails hard with "Start state violates joint limits".
            {"default_planning_pipeline": "ompl"},
            {"move_group/planning_pipeline": "ompl"},
            # ── Servo tolerance: PCA9685 doesn't have encoders, so the
            # reported joint state can drift from MoveIt's expectation
            # after direct trajectory commands.  Default 0.01 is too tight.
            {"trajectory_execution.allowed_start_tolerance": 0.08},
            # Don't abort trajectories that take a bit longer on slow servos
            {"trajectory_execution.execution_duration_monitoring": False},
            # Allow more time for trajectory execution on hobby servos
            {"trajectory_execution.allowed_execution_duration_scaling": 2.0},
            # Smooth trajectory via time-optimal parameterization
            {"planning_pipelines.pipeline_names": ["ompl", "pilz_industrial_motion_planner"]},
        ],
        arguments=["--ros-args", "--log-level", "info"],
    )

    # ── RViz2 ─────────────────────────────────────────────────────
    # Use the full moveit.rviz so the MotionPlanning panel is visible.
    # Set LIBGL_ALWAYS_SOFTWARE below to prevent GPU segfaults on Jetson.
    rviz_config = os.path.join(moveit_pkg, "config", "moveit.rviz")

    rviz_node = Node(
        package="rviz2",
        executable="rviz2",
        name="rviz2",
        output="screen",
        arguments=["-d", rviz_config],
        respawn=True,
        respawn_delay=5.0,
        parameters=[
            moveit_config.robot_description,
            moveit_config.robot_description_semantic,
            moveit_config.robot_description_kinematics,
            moveit_config.joint_limits,
        ],
        additional_env={
            "LIBGL_ALWAYS_SOFTWARE": "1",   # prevent GPU-related segfaults on Jetson
        },
    )

    # ── Delay MoveIt until hardware node is up ─────────────────────
    delayed_moveit = TimerAction(
        period=3.0,
        actions=[move_group_node],
    )

    # RViz launched separately (8s) so move_group is fully ready
    # before the MotionPlanning plugin tries to connect.
    delayed_rviz = TimerAction(
        period=8.0,
        actions=[rviz_node],
    )

    # ── Use CycloneDDS to fix FastDDS action-server bug ────────────
    # FastDDS in ROS2 Humble has a known issue where Python action
    # server responses are misinterpreted by C++ action clients
    # (MoveIt's moveit_simple_controller_manager), causing
    # "unknown goal response" errors. CycloneDDS fixes this.
    set_rmw = SetEnvironmentVariable(
        name="RMW_IMPLEMENTATION",
        value="rmw_cyclonedds_cpp",
    )

    return LaunchDescription([
        set_rmw,
        simulate_arg,
        camera_arg,
        feedback_arg,
        rsp_node,
        hw_node,
        feedback_node,
        camera_node,
        delayed_moveit,
        delayed_rviz,
    ])
