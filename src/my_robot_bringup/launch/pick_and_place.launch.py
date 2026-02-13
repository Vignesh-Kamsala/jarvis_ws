import os
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, TimerAction
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
from launch.launch_description_sources import PythonLaunchDescriptionSource


def generate_launch_description():

    # ------------------- Gazebo -------------------
    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(
                get_package_share_directory("my_robot_description"),
                "launch",
                "gazebo.launch.py"
            )
        )
    )

    # ------------------- MoveIt -------------------
    moveit = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(
                get_package_share_directory("my_robot_moveit"),
                "launch",
                "moveit.launch.py"
            )
        ),
        launch_arguments={"is_sim": "true"}.items()
    )

    # ------------------- Vision Node -------------------
    # Delay vision node to allow Gazebo camera to start
    vision_node = TimerAction(
        period=5.0,
        actions=[
            Node(
                package="my_robot_vision",
                executable="color_detector",
                name="color_detector",
                output="screen"
            )
        ]
    )

    # ------------------- Pick and Place Node -------------------
    # Delay to allow MoveIt and vision to initialize
    pick_and_place_node = TimerAction(
        period=10.0,
        actions=[
            Node(
                package="pymoveit2",
                executable="pick_and_place.py",
                name="pick_and_place",
                output="screen",
                parameters=[
                    {"target_color": "R"}  # Change to "G" or "B" as needed
                ]
            )
        ]
    )

    return LaunchDescription([
        gazebo,
        moveit,
        vision_node,
        # Uncomment below to auto-start pick and place
        # pick_and_place_node,
    ])
