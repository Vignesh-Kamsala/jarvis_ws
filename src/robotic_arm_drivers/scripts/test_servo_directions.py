#!/usr/bin/env python3
"""
test_servo_directions.py — Systematic Per-Joint Direction Verification

This script tests EACH joint individually by commanding a small positive
angle (+15 degrees) and asking the user to confirm whether the physical
servo moved in the correct direction.

Usage:
    python3 test_servo_directions.py

Requires: ROS2 environment sourced + pca9685_hardware_node running.
"""

import rclpy
from rclpy.node import Node
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from builtin_interfaces.msg import Duration
import math
import time

JOINTS = [
    {
        "name": "joint_1",
        "description": "BASE ROTATION (Z-axis)",
        "test_angle_deg": 15.0,
        "expected": "The base should rotate to the LEFT (counter-clockwise when viewed from above)",
    },
    {
        "name": "joint_2", 
        "description": "SHOULDER (Y-axis)",
        "test_angle_deg": 15.0,
        "expected": "The shoulder should tilt FORWARD (arm leans away from base, toward the table)",
    },
    {
        "name": "joint_3",
        "description": "ELBOW (Y-axis)", 
        "test_angle_deg": 15.0,
        "expected": "The elbow should bend DOWNWARD (forearm drops toward the table)",
    },
    {
        "name": "joint_4",
        "description": "WRIST ROLL (Z-axis)",
        "test_angle_deg": 30.0,
        "expected": "The wrist should ROTATE counter-clockwise (when looking at the gripper from above)",
    },
    {
        "name": "joint_5",
        "description": "WRIST PITCH (Y-axis)",
        "test_angle_deg": 15.0,
        "expected": "The wrist should tilt DOWNWARD (gripper points more toward the floor)",
    },
]


class ServoTester(Node):
    def __init__(self):
        super().__init__("servo_direction_tester")
        self.arm_pub = self.create_publisher(
            JointTrajectory, "/arm_controller/joint_trajectory", 10
        )
        self.grip_pub = self.create_publisher(
            JointTrajectory, "/gripper_controller/joint_trajectory", 10
        )
        time.sleep(1.0)  # Wait for publishers to connect

    def send_arm_joints(self, positions_rad, duration_sec=2.0):
        """Send a trajectory with all 5 arm joint positions."""
        msg = JointTrajectory()
        msg.joint_names = ["joint_1", "joint_2", "joint_3", "joint_4", "joint_5"]
        pt = JointTrajectoryPoint()
        pt.positions = positions_rad
        pt.time_from_start = Duration(sec=int(duration_sec), nanosec=0)
        msg.points = [pt]
        self.arm_pub.publish(msg)

    def go_home(self):
        """Move all joints to 0 (home position)."""
        self.send_arm_joints([0.0, 0.0, 0.0, 0.0, 0.0], duration_sec=2.0)
        time.sleep(2.5)

    def test_single_joint(self, joint_index, angle_rad):
        """Move a single joint to the test angle, keeping others at 0."""
        positions = [0.0, 0.0, 0.0, 0.0, 0.0]
        positions[joint_index] = angle_rad
        self.send_arm_joints(positions, duration_sec=2.0)
        time.sleep(2.5)


def main():
    rclpy.init()
    tester = ServoTester()

    print("\n" + "=" * 70)
    print("  SYSTEMATIC SERVO DIRECTION TEST")
    print("=" * 70)
    print("\nThis will test each joint one at a time.")
    print("For each joint, I will command a POSITIVE angle (+15°).")
    print("You tell me if the physical arm moved in the CORRECT direction.\n")
    print("First, moving all joints to HOME (0,0,0,0,0)...")

    tester.go_home()
    print("✓ Home position reached.\n")

    results = {}

    for i, joint in enumerate(JOINTS):
        print("-" * 70)
        print(f"\n  TEST {i+1}/5: {joint['description']} ({joint['name']})")
        print(f"  Angle: +{joint['test_angle_deg']}°")
        print(f"  EXPECTED: {joint['expected']}")
        print()

        input("  Press ENTER to move this joint...")
        
        angle_rad = math.radians(joint["test_angle_deg"])
        tester.test_single_joint(i, angle_rad)

        print(f"\n  Did {joint['name']} move in the CORRECT direction?")
        print(f"  (i.e., did it do: {joint['expected']})")
        
        while True:
            answer = input("  Type 'y' (correct) or 'n' (opposite) or 's' (didn't move): ").strip().lower()
            if answer in ('y', 'n', 's'):
                break
            print("  Please type y, n, or s")

        results[joint["name"]] = answer

        print(f"\n  Returning {joint['name']} to HOME...")
        tester.go_home()

    # Summary
    print("\n" + "=" * 70)
    print("  RESULTS SUMMARY")
    print("=" * 70)
    
    for joint in JOINTS:
        name = joint["name"]
        r = results[name]
        if r == 'y':
            status = "✓ CORRECT"
        elif r == 'n':
            status = "✗ INVERTED — needs direction flip!"
        else:
            status = "? DID NOT MOVE — check wiring/limits"
        print(f"  {name} ({joint['description']}): {status}")

    # Print the recommended servo_config changes
    inverted = [name for name, r in results.items() if r == 'n']
    if inverted:
        print(f"\n  JOINTS THAT NEED DIRECTION FLIP: {inverted}")
        print("  → Multiply the 'direction' value by -1 for these joints in servo_config.py")
    else:
        print("\n  ✓ All joints are correctly mapped!")

    print()
    tester.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
