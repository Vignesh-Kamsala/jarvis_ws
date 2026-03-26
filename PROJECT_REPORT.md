# Autonomous Color Sorting Robot: Research Project Documentation

## 1. Abstract
This project presents a fully autonomous, 6-Degrees-Of-Freedom (6-DOF) robotic system capable of identifying, localizing, picking, and sorting objects based on their color. Utilizing ROS 2 (Robot Operating System), Gazebo simulation, OpenCV for computer vision, and MoveIt 2 for motion planning, the resulting framework provides a highly robust, modular, and scalable solution for automated sorting tasks. The system utilizes custom analytical Inverse Kinematics (IK) to ensure top-down grasping and integrates a state machine for retry-based pick-and-place operations.

## 2. System Overview
The system is designed to simulate a factory automation scenario where colored objects (Red, Green, Blue) appear on a working surface. An overhead depth camera observes the workspace, detects the objects, and calculates their 3D coordinates. The robotic arm then navigates to the target, picks it up using a parallel-jaw gripper, and places it into a designated bin matching the object's color.

The workflow follows a State Machine approach:
**HOME → Detect → Hover → Descend → Close Gripper → Lift → Verify Pick → Move to Bin → Drop → HOME**

## 3. Software Architecture (ROS 2 Packages)
The workspace follows a highly modular ROS 2 architecture, divided into specific functional packages:

### 3.1. `my_robot_description`
Contains the physical definitions of the robot.
- Uses **URDF** and **Xacro** to define links, joints, and physical properties (inertia, collision, visuals) for the 6-DOF arm and gripper.
- Integrates Gazebo plugins for sensor simulation (depth camera) and `ros2_control` hardware interfaces.

### 3.2. `robot_controller` & `my_robot_moveit`
These packages handle the motion control pipeline.
- **`robot_controller`**: Defines the `JointTrajectoryController` parameters for the arm and the position controller for the gripper.
- **`my_robot_moveit`**: Automatically generated and tuned package utilizing the MoveIt 2 framework. It encapsulates motion planning, obstacle avoidance (via planning scene), and Inverse Kinematics (IK) solvers.

### 3.3. `my_robot_vision`
Contains the computer vision pipeline (`color_detector.py`).
- **Image Processing**: Subscribes to `/camera/image_raw`. Uses OpenCV to convert the image to HSV color space and apply masks for Red, Green, and Blue objects.
- **Localization**: Extracts object centroids and converts pixel coordinates (u, v) into a 3D ray using camera intrinsic parameters (Pinhole Camera Model).
- **Coordinate Transformation**: Uses `tf2_ros` to look up the transform between the camera optical frame (`camera_link_optical`) and the robot's base frame (`ground_link`), projecting the 3D ray onto the known working surface height to determine the exact pick target.
- Publishes results to `/color_coordinates`.

### 3.4. `pymoveit2`
Contains the core task execution and behavior logic (`go_to_point.py`).
- Acts as the central intelligence node.
- Subscribes to the visual target coordinates.
- **Analytical IK**: While MoveIt 2 handles path planning, `go_to_point.py` implements a custom 2-link analytic IK solver combined with a binary search approach to ensure the gripper maintains a minimum tilt (preferably strictly vertically downward) during the grasp.
- **Task Execution**: Implements multiple sorting modes (`sort_one`, `sort_all`, `sort_all_colors`).
- **Direct Gripper Control**: Bypasses generic trajectory planners for the gripper to ensure fast, unhindered actuation by directly publishing to `/gripper_controller/joint_trajectory`.

### 3.5. `my_robot_bringup`
The central launch package. 
- `pick_and_place.launch.py` brings up all components in a synchronized manner using `TimerAction` to prevent initialization races (e.g., waiting for Gazebo camera to initialize before starting the vision node).

## 4. Methodology & Key Algorithms

### 4.1. Visual Localization
The visual system leverages HSV color filtering to be robust against lighting changes. To stabilize coordinates, the system collects a sequence of readings (e.g., 15 samples) and averages them, or performs basic nearest-neighbor clustering to isolate distinct objects of the same color. 

### 4.2. Constrained Motion Planning
Standard numeric IK solvers often result in unpredictable wrist orientations. For pick-and-place tasks involving flat surfaces, a strict top-down grasp is optimal. The script utilizes geometric IK based on the robot's known link lengths (A1, A2, A3) to calculate exactly the base yaw and wrist pitch required to reach a specific `(x, y, z)` target while constraining the end-effector to point downwards.

### 4.3. Closed-Loop Pick Verification
After lifting an object, the robot returns to the HOME position and utilizes the camera to passively verify the success of the pick. If the target color is still detected at the original pick location, the system registers a failed grasp and retries the pick action up to a maximum number of attempts, dynamically re-localizing the object if it was shifted during the failed attempt.

## 5. Usage & Deployment

### Build Instructions
```bash
colcon build --symlink-install
source install/setup.bash
```

### Launching the Simulation Environment
To start the robotic simulation, MoveIt 2, and the vision system:
```bash
ros2 launch my_robot_bringup pick_and_place.launch.py
```

### Running the Autonomous Sorting
In a new terminal (after sourcing), launch the primary execution script:
```bash
# To sort all objects of all colors autonomously:
ros2 run pymoveit2 go_to_point.py --ros-args -p mode:="sort_all_colors"

# To sort all objects of a specific color (e.g., Red):
ros2 run pymoveit2 go_to_point.py --ros-args -p color:="red" -p mode:="sort_all"

# To pick a single object of a specific color:
ros2 run pymoveit2 go_to_point.py --ros-args -p color:="blue" -p mode:="sort_one"
```

## 6. Conclusion
This project successfully demonstrates the integration of complex subsystems into a cohesive robotic unit. By combining the strengths of classical ROS tools (MoveIt 2, TF2) with custom algorithms (Analytic IK, closed-loop verification), the robot achieves precise, reliable autonomous color sorting operations within its environment.
