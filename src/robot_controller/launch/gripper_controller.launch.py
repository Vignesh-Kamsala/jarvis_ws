import os
from launch import LaunchDescription
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():

    # Launch Joint State Publisher GUI
    # Remapped to publish to /joint_commands so it doesn't conflict with actual /joint_states
    # The gripper_controller.py will read from this topic and send commands to controllers
    joint_state_publisher_gui_node = Node(
        package="joint_state_publisher_gui",
        executable="joint_state_publisher_gui",
        remappings=[
            ("/joint_states", "/joint_commands"),
        ]
    )

    # Launch the custom python gripper controller
    gripper_control_node = Node(
        package="robot_controller",
        executable="gripper_controller.py"
    )

    # Launch the pose manager (save/load joint poses)
    pose_manager_node = Node(
        package="robot_controller",
        executable="pose_manager.py"
    )

    return LaunchDescription(
        [
            joint_state_publisher_gui_node,
            gripper_control_node,
            pose_manager_node
        ]
    )
