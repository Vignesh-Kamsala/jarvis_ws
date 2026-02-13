"""
Display Launch File for my_robot
Launches robot_state_publisher, joint_state_publisher_gui, and RViz
for visualizing the robot model
"""

import os
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import Command, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    # Package share directory
    pkg_share = get_package_share_directory("my_robot_description")
    
    # URDF file path
    urdf_file = os.path.join(pkg_share, "urdf", "my_robot.urdf.xacro")
    
    # RViz config file
    rviz_config = os.path.join(pkg_share, "config", "display.rviz")
    
    # Process xacro file - wrap in ParameterValue with value_type=str
    robot_description_content = ParameterValue(
        Command([
            "xacro ", urdf_file,
            " use_gazebo:=false",
            " use_rviz_sim:=true"
        ]),
        value_type=str
    )
    
    robot_description = {"robot_description": robot_description_content}
    
    # Declare launch arguments
    use_gui = DeclareLaunchArgument(
        name="use_gui",
        default_value="true",
        description="Use joint_state_publisher_gui"
    )
    
    # Robot State Publisher - publishes robot description and TF
    robot_state_publisher = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        parameters=[robot_description],
        output="screen"
    )
    
    # Joint State Publisher GUI - allows manual joint manipulation
    joint_state_publisher_gui = Node(
        package="joint_state_publisher_gui",
        executable="joint_state_publisher_gui",
        output="screen"
    )
    
    # RViz2 for visualization - with pre-configured rviz config
    rviz = Node(
        package="rviz2",
        executable="rviz2",
        name="rviz2",
        arguments=["-d", rviz_config],
        output="screen",
    )
    
    return LaunchDescription([
        use_gui,
        robot_state_publisher,
        joint_state_publisher_gui,
        rviz,
    ])
