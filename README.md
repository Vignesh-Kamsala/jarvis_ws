# Autonomous Color Sorting Robot

![Robot Demonstration](jarvis.gif)

## 📖 Overview
This repository contains a fully autonomous, 6-Degrees-Of-Freedom (6-DOF) robotic system designed for color-based pick-and-place sorting operations. Leveraging ROS 2, Gazebo simulation, MoveIt 2, and OpenCV, this system detects Red, Green, and Blue objects on a workspace, calculates their 3D coordinates, and autonomously sorts them into designated bins.

The robot features a custom analytical Inverse Kinematics (IK) solver to enforce strict top-down grasping, bypassing standard numeric IK collision algorithms to ensure a perfect vertical approach. It also utilizes a robust retry-based state machine that uses active visual feedback to confirm successful grasps.

## 🗂️ Project Structure
The workspace is highly modularized into distinct ROS 2 packages:
- **`my_robot_bringup`**: Master orchestration launch files (`pick_and_place.launch.py`).
- **`my_robot_description`**: URDF/Xacro models of the 6-DOF arm, definitions for the parallel-jaw gripper, and Gazebo plugins.
- **`my_robot_moveit`**: Automatically generated MoveIt 2 configuration, including kinematics, joint limits, and SRDF collision matrices.
- **`my_robot_vision`**: OpenCV-based vision node (`color_detector.py`) that handles HSV filtering, centroid calculation, and real-time TF2 pixel-to-world 3D projection.
- **`robot_controller`**: Hardware interfaces and `ros2_control` parameters for the `JointTrajectoryController`.
- **`pymoveit2`**: The core application logic (`go_to_point.py`). Acts as the intelligent state machine, managing MoveIt 2 motions, vision subscriptions, analytic IK, and direct gripper actuation.

---

## ⚙️ Prerequisites
- **ROS 2** (Humble)
- **Gazebo / Ignition** (Compatible with your ROS 2 distro)
- **MoveIt 2** (`sudo apt install ros-<distro>-moveit`)
- **Python Dependencies**: OpenCV (`opencv-python`), Transform3D (`transforms3d`)

---

## 🚀 Installation & Build

1. Clone this repository into your ROS 2 workspace (e.g., `~/jarvis_ws/src`).
2. Install rosdep dependencies constraint to your workspace:
   ```bash
   rosdep install --from-paths src --ignore-src -r -y
   ```
3. Build the workspace using Colcon:
   ```bash
   cd ~/jarvis_ws
   colcon build --symlink-install
   ```
4. Source the setup file:
   ```bash
   source install/setup.bash
   ```

---

## 🎮 Usage 

### 1. Launch the Simulation Environment
Open a terminal, source your workspace, and launch the primary bringup file. This will sequentially initialize Gazebo, MoveIt 2, and the vision system:
```bash
ros2 launch my_robot_bringup pick_and_place.launch.py
```

### 2. Run the Autonomous Sorting Operations
Open a **second terminal**, source the workspace, and launch the primary execution script. The behavior is controlled via ROS parameters.

**Sort ALL objects autonomously:**
```bash
ros2 run pymoveit2 go_to_point.py --ros-args -p mode:="sort_all_colors"
```

**Sort all objects of a single color (e.g., Red):**
```bash
ros2 run pymoveit2 go_to_point.py --ros-args -p color:="red" -p mode:="sort_all"
```

**Pick a single object of a specific color:**
```bash
ros2 run pymoveit2 go_to_point.py --ros-args -p color:="blue" -p mode:="sort_one"
```

*(Available colors: `red`, `green`, `blue`)*

---

## 📚 Advanced Documentation
For an in-depth dive into the exact visual-localization mathematical models, customized IK logic, and specific ROS 2 internal node mappings, please refer to the advanced reports included in this repository:
- `PROJECT_REPORT.md`
- `TECHNICAL_ARCHITECTURE.md`

## 📄 License
MIT License
