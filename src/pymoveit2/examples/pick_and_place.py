#!/usr/bin/env python3
"""
Pick and place node for my_robot using IK-based positioning.
Uses detected coordinates from vision to move the arm to the target,
then grips and drops the object.

ros2 run pymoveit2 pick_and_place.py --ros-args -p target_color:=R
ros2 run pymoveit2 pick_and_place.py --ros-args -p target_color:=G
ros2 run pymoveit2 pick_and_place.py --ros-args -p target_color:=B

"""

from threading import Thread
import time
import rclpy
from rclpy.node import Node
from rclpy.callback_groups import ReentrantCallbackGroup
from std_msgs.msg import String
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from builtin_interfaces.msg import Duration

from pymoveit2 import MoveIt2
from pymoveit2.robots import my_robot

import math


class PickAndPlace(Node):
    def __init__(self):
        super().__init__("pick_and_place")

        # Parameters
        self.declare_parameter("target_color", "R")
        self.target_color = self.get_parameter("target_color").value.upper()

        # Flags
        self.already_moved = False
        self.target_coords = None

        self.callback_group = ReentrantCallbackGroup()

        # Arm MoveIt2 interface (5-DOF arm as per SRDF)
        self.moveit2 = MoveIt2(
            node=self,
            joint_names=my_robot.joint_names(),
            base_link_name=my_robot.base_link_name(),
            end_effector_name=my_robot.end_effector_name(),
            group_name=my_robot.MOVE_GROUP_ARM,
            callback_group=self.callback_group,
        )

        # Set velocity & acceleration
        self.moveit2.max_velocity = 0.1
        self.moveit2.max_acceleration = 0.1

        # Direct gripper control via JointTrajectory
        # Only joint_6 — left_gear_joint follows via mimic_joint_publisher node
        self.gripper_pub = self.create_publisher(
            JointTrajectory,
            '/gripper_controller/joint_trajectory',
            10
        )

        # Subscriber for detected color coordinates
        self.sub = self.create_subscription(
            String, "/color_coordinates", self.coords_callback, 10
        )
        self.get_logger().info(f"Waiting for {self.target_color} from /color_coordinates...")

        # Predefined joint positions for 5-DOF arm (in radians)
        # [joint_1, joint_2, joint_3, joint_4, joint_5]
        self.start_joints = [0.0, 0.0, 0.0, 0.0, 0.0]

        # Home position - arm slightly bent forward, ready to work
        self.home_joints = [0.0, math.radians(-45.0), math.radians(45.0), 0.0, 0.0]

        # Drop position - rotate base to opposite side
        self.drop_joints = [math.radians(180.0), math.radians(-45.0), math.radians(45.0), 0.0, 0.0]

        # Gripper-down orientation quaternion (xyzw)
        # For 5-DOF arm, use very loose orientation tolerance
        self.gripper_down_quat = [0.0, 0.707, 0.0, 0.707]

        # Height offsets
        self.approach_height = 0.08  # 8cm above target for approach
        self.grasp_height = 0.02     # 2cm above ground for grasp (half box height ~5cm)

        # Move to start joint configuration
        self.get_logger().info("Moving to start position...")
        self.moveit2.move_to_configuration(self.start_joints)
        self.moveit2.wait_until_executed()
        self.get_logger().info("At start position. Waiting for color detection...")

    def send_gripper_command(self, position: float, duration_sec: float = 1.0):
        """Send gripper position command via JointTrajectory.

        Only controls joint_6. The left_gear_joint follows automatically
        via the mimic_joint_publisher node.
        """
        msg = JointTrajectory()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.joint_names = ['joint_6']

        point = JointTrajectoryPoint()
        point.positions = [position]
        point.velocities = [0.0]
        point.time_from_start = Duration(sec=int(duration_sec), nanosec=int((duration_sec % 1) * 1e9))

        msg.points = [point]
        self.gripper_pub.publish(msg)

    def open_gripper(self):
        """Open gripper by setting joint_6 to positive value."""
        self.get_logger().info("Opening gripper...")
        self.send_gripper_command(0.7)  # Open position
        time.sleep(1.5)  # Wait for gripper to open

    def close_gripper(self):
        """Close gripper by setting joint_6 to zero."""
        self.get_logger().info("Closing gripper...")
        self.send_gripper_command(0.0)  # Closed position
        time.sleep(1.5)  # Wait for gripper to close

    def move_to_position(self, x, y, z, label="target"):
        """Move the end effector to a Cartesian position using IK.

        Uses loose orientation tolerance since this is a 5-DOF arm.
        """
        self.get_logger().info(f"Moving to {label}: [{x:.3f}, {y:.3f}, {z:.3f}]")
        self.moveit2.move_to_pose(
            position=[x, y, z],
            quat_xyzw=self.gripper_down_quat,
            tolerance_position=0.005,
            tolerance_orientation=3.14,   # Very loose - 5-DOF can't fully constrain orientation
            weight_position=1.0,
            weight_orientation=0.0,       # Don't weight orientation at all for 5-DOF
        )
        self.moveit2.wait_until_executed()

    def coords_callback(self, msg):
        if self.already_moved:
            return

        try:
            color_id, x, y, z = msg.data.split(",")
            color_id = color_id.strip().upper()

            if color_id == self.target_color:
                tx, ty, tz = float(x), float(y), float(z)
                self.get_logger().info(
                    f"Target {self.target_color} detected at: "
                    f"[{tx:.3f}, {ty:.3f}, {tz:.3f}]"
                )
                self.already_moved = True

                # --- Pick-and-place sequence ---

                # 1. Move to home position
                self.get_logger().info("Moving to home position...")
                self.moveit2.move_to_configuration(self.home_joints)
                self.moveit2.wait_until_executed()

                # 2. Open gripper before approaching
                self.open_gripper()

                # 3. Approach: move above the target
                self.move_to_position(tx, ty, tz + self.approach_height, f"approach above {color_id}")

                # 4. Lower to grasp position
                self.move_to_position(tx, ty, tz, f"grasp {color_id}")

                # 5. Close gripper to grasp
                self.close_gripper()

                # 6. Lift object
                self.move_to_position(tx, ty, tz + self.approach_height, "lift")

                # 7. Return to home (safe transit)
                self.get_logger().info("Returning to home...")
                self.moveit2.move_to_configuration(self.home_joints)
                self.moveit2.wait_until_executed()

                # 8. Move to drop position
                self.get_logger().info("Moving to drop position...")
                self.moveit2.move_to_configuration(self.drop_joints)
                self.moveit2.wait_until_executed()

                # 9. Open gripper to release
                self.open_gripper()

                # 10. Return to start position
                self.get_logger().info("Returning to start position...")
                self.moveit2.move_to_configuration(self.start_joints)
                self.moveit2.wait_until_executed()

                self.get_logger().info("Pick-and-place sequence complete!")
                rclpy.shutdown()

        except Exception as e:
            self.get_logger().error(f"Error in pick-and-place: {e}")


def main():
    rclpy.init()
    node = PickAndPlace()

    executor = rclpy.executors.MultiThreadedExecutor(2)
    executor.add_node(node)
    executor_thread = Thread(target=executor.spin, daemon=True)
    executor_thread.start()

    try:
        executor_thread.join()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
