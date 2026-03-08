#!/usr/bin/env python3
"""
draw_square.py — Command the robot arm to trace a precise square.

Uses the proven analytical IK and sends joint trajectories directly.
This verifies coordinate accuracy by tracing a physical shape.

Usage:
    python3 draw_square.py

The arm will trace a 10cm x 10cm square at a given height.
"""

import rclpy
from rclpy.node import Node
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from builtin_interfaces.msg import Duration
import math
import time

# ═══════════════════════════════════════════════════════════════
# ARM GEOMETRY (from arm.xacro)
# ═══════════════════════════════════════════════════════════════
A1 = 0.15
A2 = 0.114
A3 = 0.05
LINK2 = A2 + A3
MAX_REACH = A1 + LINK2
J1_X, J1_Y, J1_Z = 0.06284, -0.14312, 0.1598
J2_DX, J2_DY, J2_DZ = -0.0206, 0.00492, 0.09216
SHOULDER_Z = J1_Z + J2_DZ
GRIPPER_OFFSET = 0.145
MIN_Z_SAFE = 0.005


def _j1_and_planar(fx, fy):
    dx = fx - J1_X
    dy = fy - (J1_Y + J2_DY)
    j1 = math.atan2(-dy, dx)
    R = math.sqrt(dx*dx + dy*dy) - abs(J2_DX)
    return j1, max(R, 0.0)


def _solve_2link(R, Z):
    d2 = R*R + Z*Z
    d = math.sqrt(d2)
    if d > A1 + LINK2 or d < abs(A1 - LINK2):
        return None
    cos3 = (d2 - A1*A1 - LINK2*LINK2) / (2*A1*LINK2)
    cos3 = max(-1.0, min(1.0, cos3))
    for sign in (+1, -1):
        j3 = sign * math.acos(cos3)
        k1 = A1 + LINK2*math.cos(j3)
        k2 = LINK2*math.sin(j3)
        j2 = math.atan2(Z, R) - math.atan2(k2, k1)
        if -2.0 <= j2 <= 2.0 and -1.8 <= j3 <= 1.8:
            return j2, j3
    return None


def compute_joints(fx, fy, fz):
    fz = max(fz, MIN_Z_SAFE)
    j1, R_target = _j1_and_planar(fx, fy)
    # Try gripper-down
    R_wp = R_target
    Z_wp = fz + GRIPPER_OFFSET
    Zrel = Z_wp - SHOULDER_Z
    d = math.sqrt(R_wp**2 + Zrel**2)
    if d <= MAX_REACH:
        sol = _solve_2link(R_wp, Zrel)
        if sol:
            j2, j3 = sol
            j5 = math.pi - j2 - j3
            if -3.14159 <= j5 <= 3.14159:
                return [j1, j2, j3, 0.0, j5]
    # Binary search for best tilt
    theta_lo, theta_hi = math.radians(45), math.pi
    for _ in range(60):
        theta_mid = (theta_lo + theta_hi) / 2.0
        R_wp = R_target - GRIPPER_OFFSET * math.sin(theta_mid)
        Z_wp = fz - GRIPPER_OFFSET * math.cos(theta_mid)
        Zrel = Z_wp - SHOULDER_Z
        d = math.sqrt(R_wp**2 + Zrel**2)
        if d <= MAX_REACH and R_wp >= 0:
            theta_lo = theta_mid
        else:
            theta_hi = theta_mid
    theta = theta_lo
    R_wp = R_target - GRIPPER_OFFSET * math.sin(theta)
    Z_wp = fz - GRIPPER_OFFSET * math.cos(theta)
    Zrel = Z_wp - SHOULDER_Z
    sol = _solve_2link(R_wp, Zrel)
    if sol is None:
        return None
    j2, j3 = sol
    j5 = theta - j2 - j3
    if not (-3.14159 <= j5 <= 3.14159):
        return None
    return [j1, j2, j3, 0.0, j5]


class SquareDrawer(Node):
    def __init__(self):
        super().__init__("square_drawer")
        self.pub = self.create_publisher(
            JointTrajectory, "/arm_controller/joint_trajectory", 10)
        time.sleep(1.0)

    def move_to(self, x, y, z, duration=2.0):
        joints = compute_joints(x, y, z)
        if joints is None:
            self.get_logger().error(f"IK FAILED for ({x:.3f}, {y:.3f}, {z:.3f})")
            return False
        msg = JointTrajectory()
        msg.joint_names = ["joint_1", "joint_2", "joint_3", "joint_4", "joint_5"]
        pt = JointTrajectoryPoint()
        pt.positions = joints
        pt.time_from_start = Duration(sec=int(duration), nanosec=int((duration % 1) * 1e9))
        msg.points = [pt]
        self.pub.publish(msg)
        time.sleep(duration + 0.5)
        return True

    def go_home(self):
        msg = JointTrajectory()
        msg.joint_names = ["joint_1", "joint_2", "joint_3", "joint_4", "joint_5"]
        pt = JointTrajectoryPoint()
        pt.positions = [0.0, 0.0, 0.0, 0.0, 0.0]
        pt.time_from_start = Duration(sec=2, nanosec=0)
        msg.points = [pt]
        self.pub.publish(msg)
        time.sleep(2.5)


def main():
    rclpy.init()
    drawer = SquareDrawer()

    print("\n" + "=" * 60)
    print("  DRAW A SQUARE — Coordinate Accuracy Test")
    print("=" * 60)

    # Configuration
    print("\n  The arm will trace a square on the table.")
    print("  Enter the CENTER of the square (in cm from robot base).")
    
    try:
        cx = float(input("  Center X (forward, cm) [default 20]: ").strip() or "20") / 100.0
        cy = float(input("  Center Y (left+/right-, cm) [default 0]: ").strip() or "0") / 100.0
        size = float(input("  Square side length (cm) [default 10]: ").strip() or "10") / 100.0
        height = float(input("  Height above table (cm) [default 3]: ").strip() or "3") / 100.0
    except ValueError:
        print("Invalid input, using defaults")
        cx, cy, size, height = 0.20, 0.0, 0.10, 0.03

    half = size / 2.0

    # Square corners (counter-clockwise)
    corners = [
        (cx - half, cy - half, height),  # Front-Right
        (cx + half, cy - half, height),  # Back-Right
        (cx + half, cy + half, height),  # Back-Left
        (cx - half, cy + half, height),  # Front-Left
    ]

    labels = ["Front-Right", "Back-Right", "Back-Left", "Front-Left"]

    print(f"\n  Square center: ({cx*100:.0f}, {cy*100:.0f}) cm")
    print(f"  Side length: {size*100:.0f} cm")
    print(f"  Height: {height*100:.0f} cm")
    print(f"  Corners:")
    for i, ((x, y, z), label) in enumerate(zip(corners, labels)):
        print(f"    {i+1}. {label}: ({x*100:.1f}, {y*100:.1f}, {z*100:.1f}) cm")

    input("\n  Press ENTER to start drawing...")

    # Move to home first
    print("\n  Moving to HOME...")
    drawer.go_home()

    # Lift to safe height first
    print("  Lifting to start height...")
    start = corners[0]
    drawer.move_to(start[0], start[1], start[2] + 0.05, duration=2.0)

    # Trace the square (3 loops for verification)
    num_loops = 3
    for loop in range(num_loops):
        print(f"\n  --- Loop {loop+1}/{num_loops} ---")
        for i, ((x, y, z), label) in enumerate(zip(corners, labels)):
            print(f"  → Corner {i+1}: {label} ({x*100:.1f}, {y*100:.1f}) cm")
            drawer.move_to(x, y, z, duration=1.5)

        # Close the square
        print(f"  → Back to Corner 1: {labels[0]}")
        drawer.move_to(corners[0][0], corners[0][1], corners[0][2], duration=1.5)

    # Return home
    print("\n  Lifting...")
    drawer.move_to(corners[0][0], corners[0][1], corners[0][2] + 0.05, duration=1.5)
    print("  Returning HOME...")
    drawer.go_home()

    print("\n" + "=" * 60)
    print("  ✓ Square complete!")
    print("  Check: Did the arm trace a clean, even square?")
    print("  If one side is longer/shorter, the PPR for that axis needs tuning.")
    print("=" * 60)

    drawer.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
