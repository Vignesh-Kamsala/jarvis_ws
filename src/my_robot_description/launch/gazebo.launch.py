import os
from os import pathsep
from pathlib import Path
from ament_index_python.packages import get_package_share_directory

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, SetEnvironmentVariable, TimerAction
from launch.substitutions import Command, LaunchConfiguration, PathJoinSubstitution, PythonExpression
from launch.launch_description_sources import PythonLaunchDescriptionSource

from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    my_robot_description = get_package_share_directory("my_robot_description")

    model_arg = DeclareLaunchArgument(
        name="model", default_value=os.path.join(
                my_robot_description, "urdf", "my_robot.urdf.xacro"
            ),
        description="Absolute path to robot urdf file"
    )

    world_name_arg = DeclareLaunchArgument(name="world_name", default_value="color_world")

    world_path = PathJoinSubstitution([
            my_robot_description,
            "worlds",
            PythonExpression(expression=["'", LaunchConfiguration("world_name"), "'", " + '.sdf'"])
        ]
    )

    # Calculate model path for Gazebo to find meshes
    # Assumes workspace structure: src/my_robot_description
    # We need to point to the directory containing 'my_robot_description' so package://my_robot_description works
    model_path = str(Path(my_robot_description).parent.resolve())
    # Add models directory for model:// URIs (like AWS RoboMaker models)
    models_path = os.path.join(my_robot_description, 'models')
    # Combine paths with pathsep
    combined_model_path = model_path + pathsep + models_path

    gazebo_resource_path = SetEnvironmentVariable(
        "GZ_SIM_RESOURCE_PATH",
        combined_model_path
        )

    # Process URDF with xacro
    robot_description = ParameterValue(Command([
            "xacro ",
            LaunchConfiguration("model"),
            " use_gazebo:=true",
            " use_rviz_sim:=false"
        ]),
        value_type=str
    )

    robot_state_publisher_node = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        parameters=[{"robot_description": robot_description,
                     "use_sim_time": True}]
    )

    # Launch Gazebo
    gazebo = IncludeLaunchDescription(
                PythonLaunchDescriptionSource([os.path.join(
                    get_package_share_directory("ros_gz_sim"), "launch"), "/gz_sim.launch.py"]),
                launch_arguments={
                    "gz_args": PythonExpression(["'-v 4 -r ", world_path, "'"])
                }.items()
             )

    # Spawn Entity
    gz_spawn_entity = Node(
        package="ros_gz_sim",
        executable="create",
        output="screen",
        arguments=[
            "-topic", "robot_description",
            "-name", "my_robot",
            "-x", "0.54",   # Compensate joint_1 X offset so base_link centers at X=0.6
            "-y", "0.44",   # Compensate joint_1 Y offset so base_link centers at Y=0.3
            "-z", "0.0",    # Spider legs sit on 5cm plate (mesh bottom ≈ Z=0.055)
            "-R", "0.0", 
            "-P", "0.0",
            "-Y", "0.0",
        ],
    )

    # Bridge for Clock and Camera Info
    gz_ros2_bridge = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        arguments=[
            "/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock",
            "/camera/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo"
        ],
    )

    # Bridge for Image (requires ros_gz_image package)
    ros_gz_image_bridge = Node(
        package="ros_gz_image",
        executable="image_bridge",
        arguments=["/camera/image_raw"]
    )

    # Spawn Controllers (Delayed to ensure Gazebo is ready)
    spawn_jsb = Node(
        package='controller_manager',
        executable='spawner',
        arguments=['joint_state_broadcaster', '--controller-manager', '/controller_manager'],
        output='screen'
    )

    spawn_arm = Node(
        package='controller_manager',
        executable='spawner',
        arguments=['arm_controller', '--controller-manager', '/controller_manager'],
        output='screen'
    )

    spawn_gripper = Node(
        package='controller_manager',
        executable='spawner',
        arguments=['gripper_controller', '--controller-manager', '/controller_manager'],
        output='screen'
    )

    spawn_left_gear = Node(
        package='controller_manager',
        executable='spawner',
        arguments=['left_gear_controller', '--controller-manager', '/controller_manager'],
        output='screen'
    )

    # Mimic joint publisher: syncs left_gear_joint to joint_6
    mimic_joint_node = Node(
        package='robot_controller',
        executable='mimic_joint_publisher.py',
        name='mimic_joint_publisher',
        output='screen'
    )

    # Delay spawners to ensure Gazebo/Control system is ready
    delayed_spawners = TimerAction(
        period=10.0,
        actions=[spawn_jsb, spawn_arm, spawn_gripper, spawn_left_gear, mimic_joint_node]
    )

    return LaunchDescription([
        model_arg,
        world_name_arg,
        gazebo_resource_path,
        robot_state_publisher_node,
        gazebo,
        gz_spawn_entity,
        gz_ros2_bridge,
        ros_gz_image_bridge,
        delayed_spawners
    ])
