#!/usr/bin/env python3
"""
joint_feedback_controller.py

Closed-loop joint controller:
  - subscribes to current joint feedback from /joint_states
  - subscribes to desired joint targets (JointState)
  - publishes incremental corrected JointTrajectory commands

This provides a simple proportional feedback loop that can adjust motion
continuously in real time.
"""

from typing import Dict, List

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from builtin_interfaces.msg import Duration


DEFAULT_CONTROLLED_JOINTS = [
    "joint_1",
    "joint_2",
    "joint_3",
    "joint_4",
    "joint_5",
]


class JointFeedbackController(Node):
    def __init__(self) -> None:
        super().__init__("joint_feedback_controller")

        # Topics
        self.declare_parameter("joint_state_topic", "/joint_states")
        self.declare_parameter("target_topic", "/feedback_controller/target_joint_states")
        self.declare_parameter("command_topic", "/arm_controller/joint_trajectory")

        # Control parameters
        self.declare_parameter("controlled_joints", DEFAULT_CONTROLLED_JOINTS)
        self.declare_parameter("control_rate_hz", 20.0)
        self.declare_parameter("kp", 0.7)
        self.declare_parameter("max_step_rad", 0.06)
        self.declare_parameter("deadband_rad", 0.01)
        self.declare_parameter("command_time_from_start", 0.12)
        self.declare_parameter("log_debug", False)

        self.joint_state_topic = self.get_parameter("joint_state_topic").value
        self.target_topic = self.get_parameter("target_topic").value
        self.command_topic = self.get_parameter("command_topic").value

        self.controlled_joints: List[str] = list(
            self.get_parameter("controlled_joints").value
        )
        self.control_rate_hz = float(self.get_parameter("control_rate_hz").value)
        self.kp = float(self.get_parameter("kp").value)
        self.max_step_rad = float(self.get_parameter("max_step_rad").value)
        self.deadband_rad = float(self.get_parameter("deadband_rad").value)
        self.command_time_from_start = float(
            self.get_parameter("command_time_from_start").value
        )
        self.log_debug = bool(self.get_parameter("log_debug").value)

        self.current_positions: Dict[str, float] = {}
        self.target_positions: Dict[str, float] = {}
        self._last_debug_sec = -1

        self.js_sub = self.create_subscription(
            JointState, self.joint_state_topic, self._joint_state_cb, 20
        )
        self.target_sub = self.create_subscription(
            JointState, self.target_topic, self._target_cb, 20
        )
        self.traj_pub = self.create_publisher(JointTrajectory, self.command_topic, 20)

        period = 1.0 / max(self.control_rate_hz, 1.0)
        self.control_timer = self.create_timer(period, self._control_tick)

        self.get_logger().info("joint_feedback_controller ready")
        self.get_logger().info(f"  feedback topic: {self.joint_state_topic}")
        self.get_logger().info(f"  target topic:   {self.target_topic}")
        self.get_logger().info(f"  command topic:  {self.command_topic}")
        self.get_logger().info(f"  joints:         {self.controlled_joints}")
        self.get_logger().info(
            "  gains:          "
            f"kp={self.kp:.3f}, max_step={self.max_step_rad:.3f} rad, "
            f"deadband={self.deadband_rad:.3f} rad"
        )

    def _joint_state_cb(self, msg: JointState) -> None:
        for i, name in enumerate(msg.name):
            if i < len(msg.position):
                self.current_positions[name] = float(msg.position[i])

    def _target_cb(self, msg: JointState) -> None:
        if not msg.position:
            return

        if msg.name:
            name_to_pos = {
                name: float(msg.position[i])
                for i, name in enumerate(msg.name)
                if i < len(msg.position)
            }
            for j in self.controlled_joints:
                if j in name_to_pos:
                    self.target_positions[j] = name_to_pos[j]
        elif len(msg.position) >= len(self.controlled_joints):
            for i, j in enumerate(self.controlled_joints):
                self.target_positions[j] = float(msg.position[i])
        else:
            self.get_logger().warn(
                "Target JointState has no names and not enough position values"
            )

    def _control_tick(self) -> None:
        if not self.target_positions:
            return

        next_positions: List[float] = []
        errors: List[float] = []
        active_joints: List[str] = []

        for joint in self.controlled_joints:
            if joint not in self.current_positions:
                return
            if joint not in self.target_positions:
                self.target_positions[joint] = self.current_positions[joint]

            current = self.current_positions[joint]
            target = self.target_positions[joint]
            error = target - current

            if abs(error) <= self.deadband_rad:
                step = error
            else:
                step = self.kp * error
                if step > self.max_step_rad:
                    step = self.max_step_rad
                elif step < -self.max_step_rad:
                    step = -self.max_step_rad

            next_positions.append(current + step)
            errors.append(error)
            active_joints.append(joint)

        if not active_joints:
            return

        if max(abs(e) for e in errors) <= self.deadband_rad:
            return

        cmd = JointTrajectory()
        cmd.header.stamp = self.get_clock().now().to_msg()
        cmd.joint_names = active_joints

        point = JointTrajectoryPoint()
        point.positions = next_positions
        point.time_from_start = Duration(
            sec=int(self.command_time_from_start),
            nanosec=int((self.command_time_from_start % 1.0) * 1e9),
        )
        cmd.points = [point]

        self.traj_pub.publish(cmd)

        if self.log_debug:
            sec = self.get_clock().now().seconds_nanoseconds()[0]
            if sec != self._last_debug_sec:
                self._last_debug_sec = sec
                err_txt = ", ".join(
                    [f"{j}:{e:+.3f}" for j, e in zip(active_joints, errors)]
                )
                self.get_logger().info(f"errors(rad): {err_txt}")


def main(args=None) -> None:
    rclpy.init(args=args)
    node = JointFeedbackController()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
