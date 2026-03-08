#!/usr/bin/env python3
"""
test_known_position.py — Command the arm to a known physical position.

This bypasses ALL camera/IK math and directly sends joint angles computed
from the URDF. If the physical arm matches RViz for this command, the
servo mapping is correct and the problem is in the camera coordinate math.

Usage:
    python3 test_known_position.py

Requires: ROS2 environment sourced + pca9685_hardware_node + move_group running.
"""

import rclpy
from rclpy.node import Node
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from builtin_interfaces.msg import Duration
from robotic_arm_drivers.servo_config import angle_to_pulse, SERVO_CONFIG
import math
import time

# Test positions: known joint angles and what they SHOULD look like physically
TEST_POSITIONS = [
    {
        "name": "HOME",
        "joints": [0.0, 0.0, 0.0, 0.0, 0.0],
        "description": "All joints at zero — arm should be straight up",
    },
    {
        "name": "BASE LEFT 45°",
        "joints": [math.radians(45), 0.0, 0.0, 0.0, 0.0],
        "description": "Base rotated 45° — arm should point to the LEFT (when facing the arm)",
    },
    {
        "name": "BASE RIGHT 45°",
        "joints": [math.radians(-45), 0.0, 0.0, 0.0, 0.0],
        "description": "Base rotated -45° — arm should point to the RIGHT",
    },
    {
        "name": "SHOULDER FORWARD 30°",
        "joints": [0.0, math.radians(30), 0.0, 0.0, 0.0],
        "description": "Shoulder tilted 30° — arm should lean FORWARD",
    },
    {
        "name": "REACH FORWARD",
        "joints": [0.0, math.radians(60), math.radians(-60), 0.0, math.radians(0)],
        "description": "Arm reaching forward ~20cm straight ahead — should extend horizontally",
    },
]


class PositionTester(Node):
    def __init__(self):
        super().__init__("known_position_tester")
        self.pub = self.create_publisher(
            JointTrajectory, "/arm_controller/joint_trajectory", 10
        )
        time.sleep(1.0)

    def send(self, positions_rad, duration_sec=3.0):
        msg = JointTrajectory()
        msg.joint_names = ["joint_1", "joint_2", "joint_3", "joint_4", "joint_5"]
        pt = JointTrajectoryPoint()
        pt.positions = positions_rad
        pt.time_from_start = Duration(sec=int(duration_sec), nanosec=0)
        msg.points = [pt]
        self.pub.publish(msg)


def main():
    rclpy.init()
    tester = PositionTester()

    print("\n" + "=" * 70)
    print("  KNOWN POSITION TEST")
    print("=" * 70)
    print("\nThis sends EXACT joint angles (bypassing IK/camera).")
    print("Compare the PHYSICAL arm position to what RViz shows.\n")

    for i, pos in enumerate(TEST_POSITIONS):
        print("-" * 70)
        print(f"\n  TEST {i+1}/{len(TEST_POSITIONS)}: {pos['name']}")
        print(f"  Joints (deg): {[f'{math.degrees(j):.1f}°' for j in pos['joints']]}")
        print(f"  EXPECTED: {pos['description']}")
        
        # Show pulse values
        joint_names = ["joint_1", "joint_2", "joint_3", "joint_4", "joint_5"]
        for j, (name, angle) in enumerate(zip(joint_names, pos["joints"])):
            pulse = angle_to_pulse(name, angle)
            cfg = SERVO_CONFIG[name]
            print(f"    {name}: angle={math.degrees(angle):+7.1f}° → pulse={pulse} "
                  f"(home={cfg['home_pulse']}, dir={cfg['direction']:+d})")

        input("\n  Press ENTER to move...")
        tester.send(pos["joints"])
        time.sleep(3.5)

        answer = input("  Does the physical arm match RViz? (y/n/skip): ").strip().lower()
        if answer == 'n':
            detail = input("  What's wrong? (describe briefly): ").strip()
            print(f"  → MISMATCH noted: {detail}")

    print("\n" + "=" * 70)
    print("  Returning to HOME...")
    tester.send([0.0, 0.0, 0.0, 0.0, 0.0])
    time.sleep(3.0)
    print("  ✓ Done!")
    print("=" * 70)

    tester.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
