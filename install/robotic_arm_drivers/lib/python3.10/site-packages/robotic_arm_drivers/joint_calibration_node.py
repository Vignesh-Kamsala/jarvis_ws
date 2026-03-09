#!/usr/bin/env python3
"""
joint_calibration_node.py — Utility node for live servo calibration.

Provides interactive services to move individual joints and report
pulse/angle values, making it easy to calibrate servo parameters
without editing config files.
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import String

from robotic_arm_drivers.servo_config import (
    SERVO_CONFIG,
    JOINT_CHANNEL_MAP,
    DEFAULT_I2C_BUS,
    DEFAULT_I2C_ADDRESS,
    DEFAULT_PWM_FREQUENCY,
    angle_to_pulse,
    pulse_to_angle,
)


class JointCalibrationNode(Node):
    """
    Interactive calibration utility for servo parameters.

    Subscribes to /joint_states and provides a command interface
    via the ~/command topic to move individual joints and read
    their pulse/angle values.

    Commands (publish String to ~/command):
        "move <joint_name> <angle_rad>"   — move a joint to an angle
        "pulse <joint_name> <pulse>"      — move a joint to a raw pulse
        "read"                            — print all current positions
        "home"                            — return all joints to home
        "info <joint_name>"               — print calibration info
    """

    def __init__(self):
        super().__init__("joint_calibration_node")

        self.declare_parameter("simulate", False)
        self.simulate = self.get_parameter("simulate").value

        # Hardware (optional — can also work by publishing to the HW node)
        self.pca = None
        if not self.simulate:
            try:
                from robotic_arm_drivers.pca9685_driver import PCA9685
                self.pca = PCA9685(
                    bus=DEFAULT_I2C_BUS,
                    address=DEFAULT_I2C_ADDRESS,
                    frequency=DEFAULT_PWM_FREQUENCY,
                )
                self.get_logger().info("PCA9685 connected for direct calibration")
            except Exception as e:
                self.get_logger().warn(f"PCA9685 not available: {e}")
                self.get_logger().info("Operating in read-only mode")

        # Current positions from /joint_states
        self.current_positions = {}

        # Subscribers
        self.js_sub = self.create_subscription(
            JointState, "/joint_states", self._js_cb, 10
        )
        self.cmd_sub = self.create_subscription(
            String, "~/command", self._command_cb, 10
        )

        self.get_logger().info("Joint Calibration Node ready")
        self.get_logger().info("Send commands to ~/command topic:")
        self.get_logger().info("  move <joint> <angle_rad>")
        self.get_logger().info("  pulse <joint> <pulse_value>")
        self.get_logger().info("  read")
        self.get_logger().info("  home")
        self.get_logger().info("  info <joint>")

    def _js_cb(self, msg: JointState):
        """Track current joint positions."""
        for i, name in enumerate(msg.name):
            if i < len(msg.position):
                self.current_positions[name] = msg.position[i]

    def _command_cb(self, msg: String):
        """Handle calibration commands."""
        parts = msg.data.strip().split()
        if not parts:
            return

        cmd = parts[0].lower()

        if cmd == "read":
            self._print_all_positions()
        elif cmd == "home":
            self._go_home()
        elif cmd == "move" and len(parts) >= 3:
            self._move_angle(parts[1], float(parts[2]))
        elif cmd == "pulse" and len(parts) >= 3:
            self._move_pulse(parts[1], int(parts[2]))
        elif cmd == "info" and len(parts) >= 2:
            self._print_info(parts[1])
        else:
            self.get_logger().warn(f"Unknown command: {msg.data}")

    def _print_all_positions(self):
        """Print current positions of all joints."""
        self.get_logger().info("── Current Joint Positions ──")
        for name in sorted(SERVO_CONFIG.keys()):
            angle = self.current_positions.get(name, 0.0)
            pulse = angle_to_pulse(name, angle)
            self.get_logger().info(
                f"  {name:12s}: angle={angle:+7.3f} rad  pulse={pulse:4d}"
            )

    def _move_angle(self, joint_name: str, angle_rad: float):
        """Move a specific joint to the given angle (radians)."""
        if joint_name not in SERVO_CONFIG:
            self.get_logger().error(f"Unknown joint: {joint_name}")
            return

        pulse = angle_to_pulse(joint_name, angle_rad)
        self.get_logger().info(
            f"Moving {joint_name} to {angle_rad:.3f} rad → pulse {pulse}"
        )

        if self.pca:
            ch = JOINT_CHANNEL_MAP[joint_name]
            self.pca.set_pwm(ch, pulse)

    def _move_pulse(self, joint_name: str, pulse: int):
        """Move a specific joint to the given raw pulse value."""
        if joint_name not in SERVO_CONFIG:
            self.get_logger().error(f"Unknown joint: {joint_name}")
            return

        cfg = SERVO_CONFIG[joint_name]
        lo, hi = cfg["limits"]
        pulse = max(lo, min(hi, pulse))
        angle = pulse_to_angle(joint_name, pulse)

        self.get_logger().info(
            f"Moving {joint_name} to pulse {pulse} → {angle:.3f} rad"
        )

        if self.pca:
            ch = JOINT_CHANNEL_MAP[joint_name]
            self.pca.set_pwm(ch, pulse)

    def _go_home(self):
        """Return all joints to home position."""
        self.get_logger().info("Returning all joints to HOME position")
        for name, cfg in SERVO_CONFIG.items():
            if self.pca:
                ch = JOINT_CHANNEL_MAP[name]
                self.pca.set_pwm(ch, cfg["home_pulse"])

    def _print_info(self, joint_name: str):
        """Print calibration info for a specific joint."""
        if joint_name not in SERVO_CONFIG:
            self.get_logger().error(f"Unknown joint: {joint_name}")
            return

        cfg = SERVO_CONFIG[joint_name]
        ch = JOINT_CHANNEL_MAP[joint_name]
        self.get_logger().info(f"── {joint_name} Calibration ──")
        self.get_logger().info(f"  Channel:    {ch}")
        self.get_logger().info(f"  Home pulse: {cfg['home_pulse']}")
        self.get_logger().info(f"  Home angle: {cfg['home_angle']:.4f} rad")
        self.get_logger().info(f"  PPR:        {cfg['ppr']:.2f}")
        self.get_logger().info(f"  Direction:  {cfg['direction']}")
        self.get_logger().info(f"  Limits:     [{cfg['limits'][0]}, {cfg['limits'][1]}]")

    def destroy_node(self):
        if self.pca:
            self.pca.shutdown()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = JointCalibrationNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
