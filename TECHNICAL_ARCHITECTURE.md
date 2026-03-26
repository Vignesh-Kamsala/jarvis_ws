# Technical Architecture & Deep Dive Report

This document supplements the `PROJECT_REPORT.md` by providing a rigorous technical breakdown of the system's runtime architecture, ROS 2 topics, nodes, and intricate file-level logic.

## 1. System Communication Flowchart

The following flowchart outlines the data progression from the simulated camera sensor to the physical robotic movement.

```mermaid
graph TD
    %% Sensors & Vision
    Cam[Gazebo Camera Plugin] -->|/camera/image_raw| CD(color_detector Node)
    TF[TF2 Broadcasters] -->|/tf, /tf_static| CD
    
    %% Decision Making
    CD -->|/color_coordinates| GTP(go_to_point / pick_and_place Node)
    
    %% Planning & Execution
    GTP -->|Analytic Target Joints| M2(move_group Node)
    M2 -->|/arm_controller/joint_trajectory| ARM[Arm Hardware Interface]
    
    %% Direct Actuation
    GTP -->|/gripper_controller/joint_trajectory| GRIP[Gripper Hardware Interface]
    
    %% Real world
    ARM --> Sim[Gazebo Simulation / Robot]
    GRIP --> Sim
```

## 2. Nodes and Topics Overview

### 2.1 Essential ROS 2 Nodes
- **`/color_detector`**: The vision processing node. It converts raw camera feeds into actionable 3D targets using OpenCV and geometric projection.
- **`/go_to_point`** (or pick_and_place): The central state machine. It handles multi-box sorting orchestrations, analytic inverse kinematics, and verification loops.
- **`/move_group`**: The core MoveIt 2 node. While `go_to_point` calculates the target angles for grasping, `move_group` calculates the collision-free trajectory to travel between HOME, hover points, and the drop bins.
- **`/robot_state_publisher`**: Reads the `arm.xacro` URDF and publishes the static transforms of the robot (base, shoulder, links).
- **`/joint_state_broadcaster`**: Reads the live simulation data and publishes the current state of every moving joint in the arm.

### 2.2 Critical ROS 2 Topics
- **`/camera/image_raw`** (`sensor_msgs/Image`): High-definition image stream originating from the depth camera plugin in Gazebo.
- **`/color_coordinates`** (`std_msgs/String`): Published by the vision node. Formatted as `"Color, X, Y, Z"` (e.g., `"R, 0.420, 0.120, 0.05"`). Subscribed to by the state machine via an isolated multi-threaded listener to prevent MoveIt 2 blocking.
- **`/joint_states`** (`sensor_msgs/JointState`): Real-time positions, velocities, and efforts of all 6-DOF joints and gripper gears.
- **`/gripper_controller/joint_trajectory`** (`trajectory_msgs/JointTrajectory`): Utilized for rapid, direct-drive actuation of the parallel-jaw gripper without utilizing MoveIt 2's intensive motion planners.

---

## 3. Deep Dive: Key File Explanations

### 3.1 `my_robot_bringup/launch/pick_and_place.launch.py`
This is the master orchestration script. It handles the intricate timing of bringing up multiple ROS 2 subsystems.
- **Node Sequencing**: It utilizes `TimerAction` to purposefully delay the start of nodes. MoveIt 2 and Gazebo are launched immediately. The `color_detector` node is delayed by 5 seconds to ensure the simulated camera is fully initialized in Gazebo. Finally, the main `pick_and_place` logic node is delayed by 10 seconds to guarantee that both the vision system is publishing coordinates and MoveIt 2 is ready to accept trajectories.
- **Modularity**: It heavily utilizes `IncludeLaunchDescription` to modularly call the underlying launch files (`gazebo.launch.py` and `moveit.launch.py`), keeping the top-level bringup file strictly dedicated to high-level system orchestration.

### 3.2 `my_robot_vision/color_detector.py`
This node acts as the sensory cortex of the robot.
- **Image Processing**: A callback function triggers every time an image frame is received. It converts the BGR image to HSV format, applying specifically tuned color boundary masks for Red, Green, and Blue objects. Minimal filtering techniques like binary erosion and dilation are performed to remove visual noise.
- **3D Projection**: The script calculates the object's pixel centroid (`cx_pix`, `cy_pix`). Using the simulated camera's fixed intrinsic parameters (`fx`, `fy`), it geometrically projects the 2D centroid into a 3D ray originating from the optical lens.
- **Dynamic TF Translation**: Given that the camera's optical frame is strictly relative to the camera chassis, the script uses `tf2_ros.Buffer` to lookup the real-time geometric transform between `camera_link_optical` and the global `ground_link`. A simple matrix multiplication translates the camera-relative object ray into absolute world-space coordinates.

### 3.3 `pymoveit2/examples/go_to_point.py`
The "brain" of the operation. It interfaces with MoveIt 2 but operates entirely autonomously based on vision.
- **State Machine Core**: Loops through individual pick operations utilizing a robust retry mechanism (`MAX_PICK_RETRIES`). The sequence heavily relies on sequential blocking actions: `Open Gripper -> Hover -> Descend -> Close Gripper -> Lift -> Verify -> Drop in Bin`.
- **Custom Analytic IK System (`compute_joints`)**: MoveIt 2 planners focus on collision avoidance and generic path planning, but they cannot inherently guarantee that a generic robotic wrist will forcefully stay strictly vertical (pointing straight down) during a top-down grasp. To solve this, the script bypasses MoveIt's numeric IK for grasp approaches. It calculates an exact analytical 2-link trigonometric solution (`_solve_2link`) combined with a binary search to find the minimal tilt angle necessary to reach points at the edge of the manipulator's workspace, mathematically enforcing a perfect downward grasp.
- **Direct Gripper Trajectories (`gripper_move`)**: Instead of routing simple open/close commands through MoveIt 2's slow collision-checking phase, the script rapidly actuates the gripper by formatting and publishing raw `JointTrajectory` messages directly to `/gripper_controller/joint_trajectory`.
- **Closed-Loop Visual Feedback (`check_still_present`)**: After lifting an object, it commands a return to a neutral `HOME` position. It then queries the visual `ColorListener` thread to see if the target color is still detected on the table at the pick location. If visual confirmation indicates the block was dropped or missed, it re-localizes and attempts again.

### 3.4 `my_robot_description/urdf/arm.xacro`
Defines the physical characteristics of the mechanical arm using XML Macros (Xacro).
- **Kinematic Chain**: Composed of sequentially attached links (`ground_link`, `base_link`, `shoulder_link`, `elbow_link`, `wrist_roll_link`, and `wrist_pitch_link`). The joints connecting them restrict motion to isolated rotational limits (`lower`, `upper`, `velocity`, `effort`), formulating the 6-DOF bounds.
- **Parallel-Jaw Gripper Mechanism**: Contains a `right_gear_link` driven directly by a joint motor (`joint_6`), and a free-spinning `left_gear_link`. The left gear is driven via a `<mimic>` tag tied to `joint_6`, multiplying the movement by exactly 1.0. When joint 6 rotates by $x$ radians, the left gear mechanically mirrors the rotation, driving rack-and-pinion jaws together symmetrically.
- **Physics Properties**: Every functional link contains explicitly defined `<inertial>` tags mapping the component's exact mass and 3D inertia tensor. The `<collision>` mesh tags restrict the MoveIt 2 path planner and the Gazebo physics engine, while `<visual>` tags map external 3D geometries for HD rendering in RViz and Gazebo.
