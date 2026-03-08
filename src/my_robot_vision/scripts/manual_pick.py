#!/usr/bin/env python3
"""
manual_pick.py — Test robot pick at MANUALLY entered world coordinates.

Bypasses the camera entirely. Use this to verify IK and arm movement.

Usage:
  # Direct coordinates:
  python3 manual_pick.py 0.25 -0.05 0.05

  # Interactive mode (type coords one by one):
  python3 manual_pick.py

Coordinate system (ground_link frame):
  X = forward from robot base  (+X = further from robot)
  Y = left/right               (+Y = robot's LEFT, -Y = robot's RIGHT)
  Z = height above table       (0 = table, 0.05 = 5cm above)

Joint_1 rotation center is at X=0.063, Y=-0.143 from ground_link.
Arm max reach from J1: ~0.314m
"""

import sys
import time
import math
import threading
import rclpy
from rclpy.node import Node
from rclpy.executors import MultiThreadedExecutor
from rclpy.callback_groups import ReentrantCallbackGroup

sys.path.insert(0, "/home/smal/Pictures/robotic-hand/jarvis_ws/install/pymoveit2/lib/python3/dist-packages")
from pymoveit2 import MoveIt2

# ─── ARM CONFIG ────────────────────────────────────────────────────
ARM_JOINT_NAMES = ["joint_1", "joint_2", "joint_3", "joint_4", "joint_5"]
GRIPPER_JOINTS  = ["joint_6"]
ARM_BASE_LINK   = "ground_link"
ARM_EE_LINK     = "wrist_pitch_link"
ARM_GROUP       = "arm"
HOME_JOINTS     = [0.0, 0.0, 0.0, 0.0, 0.0]
GRIPPER_OPEN    = [0.0]
GRIPPER_CLOSE   = [0.27296]

# ─── ARM GEOMETRY ──────────────────────────────────────────────────
J1_X, J1_Y, J1_Z = 0.06284, -0.14312, 0.1598
J2_DX, J2_DY     = -0.0206, 0.00492
J2_DZ             = 0.09216
A1                = 0.15
A2                = 0.114
A3                = 0.05
LINK2             = A2 + A3
MAX_REACH         = A1 + LINK2           # 0.314m (to wrist_pitch)
SHOULDER_Z        = J1_Z + J2_DZ        # ~0.252m
LATERAL_Y         = 0.048
GRIPPER_OFFSET    = 0.145
HOVER_EXTRA       = 0.10
MIN_Z_SAFE        = 0.002

# joint_1 physical limits (from URDF: lower=-0.900, upper=0.800)
J1_MIN = -0.900   # rad  (CW limit)
J1_MAX =  0.800   # rad  (CCW limit)


# ─── IK ────────────────────────────────────────────────────────────

def _j1_and_planar(fx, fy):
    raw_dx  = fx - J1_X
    raw_dy  = fy - J1_Y
    j1_geo  = math.atan2(raw_dy, raw_dx)
    adj_x   = fx + LATERAL_Y * math.sin(j1_geo)
    adj_y   = fy - LATERAL_Y * math.cos(j1_geo)
    j1_geo  = math.atan2(adj_y - J1_Y, adj_x - J1_X)
    sh_x    = J1_X + math.cos(j1_geo) * J2_DX - math.sin(j1_geo) * J2_DY
    sh_y    = J1_Y + math.sin(j1_geo) * J2_DX + math.cos(j1_geo) * J2_DY
    dx      = adj_x - sh_x
    dy      = adj_y - sh_y
    R       = math.sqrt(dx*dx + dy*dy)
    # Negate: joint_1 axis is '0 0 -1' → positive = CW; atan2 is CCW-positive
    return -j1_geo, R


def _solve_2link(R2, Z2):
    d_sq     = R2*R2 + Z2*Z2
    cos_j3   = (d_sq - A1*A1 - LINK2*LINK2) / (2.0*A1*LINK2)
    if abs(cos_j3) > 1.0:
        return None
    cos_j3 = max(-1.0, min(1.0, cos_j3))
    for sign in (1, -1):
        j3 = sign * math.acos(cos_j3)
        k1 = A1 + LINK2 * math.cos(j3)
        k2 = LINK2 * math.sin(j3)
        j2 = math.atan2(R2, Z2) - math.atan2(k2, k1)
        if -3.14159 <= j2 <= 3.14159 and -3.14159 <= j3 <= 3.14159:
            return j2, j3
    return None


def compute_joints(fx, fy, fz):
    fz = max(fz, MIN_Z_SAFE)
    j1, R_target = _j1_and_planar(fx, fy)

    # ── Check J1 joint limits ─────────────────────────────────────
    if not (J1_MIN <= j1 <= J1_MAX):
        print(f"  ✗ J1={math.degrees(j1):.1f}° OUT OF LIMITS "
              f"[{math.degrees(J1_MIN):.1f}° to {math.degrees(J1_MAX):.1f}°]")
        print(f"    Tip: X must be POSITIVE (in front of robot). "
              f"  Arm Y workspace ≈ [-0.40, +0.15] in world frame.")
        return None

    # Try gripper-down first
    R_wp  = R_target
    Z_wp  = fz + GRIPPER_OFFSET
    Zrel  = Z_wp - SHOULDER_Z
    d_val = math.sqrt(R_wp*R_wp + Zrel*Zrel)
    if d_val <= MAX_REACH:
        sol = _solve_2link(R_wp, Zrel)
        if sol:
            j2, j3 = sol
            j5 = math.pi - j2 - j3
            if -3.14159 <= j5 <= 3.14159:
                joints = [j1, j2, j3, 0.0, j5]
                _print_fk(joints, fx, fy, fz)
                return joints

    # Binary search for best tilt
    theta_lo, theta_hi = math.radians(45), math.pi
    for _ in range(60):
        theta_mid = (theta_lo + theta_hi) / 2.0
        R_wp  = R_target - GRIPPER_OFFSET * math.sin(theta_mid)
        Z_wp  = fz       - GRIPPER_OFFSET * math.cos(theta_mid)
        Zrel  = Z_wp - SHOULDER_Z
        d_val = math.sqrt(R_wp*R_wp + Zrel*Zrel)
        if d_val <= MAX_REACH and R_wp >= 0:
            theta_lo = theta_mid
        else:
            theta_hi = theta_mid

    theta = theta_lo
    R_wp  = R_target - GRIPPER_OFFSET * math.sin(theta)
    Z_wp  = fz       - GRIPPER_OFFSET * math.cos(theta)
    Zrel  = Z_wp - SHOULDER_Z
    sol   = _solve_2link(R_wp, Zrel)
    if sol is None:
        dist = math.sqrt((fx-J1_X)**2 + (fy-J1_Y)**2)
        print(f"  ✗ UNREACHABLE — radial dist from J1 = {dist:.3f}m (max {MAX_REACH:.3f}m)")
        return None

    j2, j3 = sol
    j5 = theta - j2 - j3
    if not (-3.14159 <= j5 <= 3.14159):
        print(f"  ✗ J5 out of limits")
        return None

    tilt = abs(math.degrees(math.pi - theta))
    joints = [j1, j2, j3, 0.0, j5]
    _print_fk(joints, fx, fy, fz)
    print(f"  tilt={tilt:.1f}° from vertical")
    return joints


def _print_fk(joints, target_x, target_y, target_z):
    """Forward kinematics: compute where the fingertip actually ends up."""
    j1, j2, j3, j4, j5 = joints
    # Physical j1 is CW-positive (axis 0 0 -1), so world rotation is -j1 (CCW)
    c1, s1 = math.cos(-j1), math.sin(-j1)

    # J1 position in world
    px, py, pz = J1_X, J1_Y, J1_Z

    # After J2: shoulder = J1 + rotated(J2_DX, J2_DY, J2_DZ)
    sh_x = px + c1*J2_DX - s1*J2_DY
    sh_y = py + s1*J2_DX + c1*J2_DY
    sh_z = pz + J2_DZ

    # Arm extends in the arm plane: angle from vertical = j2
    # Elbow position after j2 (rotation about local Y)
    arm_angle = j2  # from vertical
    el_x = sh_x + c1*A1*math.sin(arm_angle)
    el_y = sh_y + s1*A1*math.sin(arm_angle)
    el_z = sh_z + A1*math.cos(arm_angle)

    # After j3: wrist_roll
    arm_angle_2 = j2 + j3
    wr_x = el_x + c1*(A2+A3)*math.sin(arm_angle_2) + c1*0.028*(-math.cos(arm_angle_2))
    wr_y = el_y + s1*(A2+A3)*math.sin(arm_angle_2) + s1*0.028*(-math.cos(arm_angle_2))
    wr_z = el_z + (A2+A3)*math.cos(arm_angle_2)     - 0.028*math.sin(arm_angle_2)

    # After j5 (gripper pitch) + gripper offset
    arm_angle_5 = j2 + j3 + j5
    tip_x = wr_x + c1*GRIPPER_OFFSET*math.sin(arm_angle_5)
    tip_y = wr_y + s1*GRIPPER_OFFSET*math.sin(arm_angle_5)
    tip_z = wr_z + GRIPPER_OFFSET*math.cos(arm_angle_5)

    err_x = tip_x - target_x
    err_y = tip_y - target_y
    err_z = tip_z - target_z
    err   = math.sqrt(err_x**2 + err_y**2 + err_z**2)

    print(f"  ✓ j1={math.degrees(j1):+.1f}° j2={math.degrees(j2):+.1f}° "
          f"j3={math.degrees(j3):+.1f}° j5={math.degrees(j5):+.1f}°")
    print(f"  FK tip: ({tip_x:.3f}, {tip_y:.3f}, {tip_z:.3f}) "
          f"→ error={err*100:.1f}cm from target")


# ─── PICK ──────────────────────────────────────────────────────────

def do_pick(arm, grip, x, y, z):
    pick_z  = max(z, 0.0)
    hover_z = pick_z + HOVER_EXTRA

    grasp_j = compute_joints(x, y, pick_z)
    hover_j = compute_joints(x, y, hover_z)

    if grasp_j is None:
        print("Aborting — IK failed.")
        return

    print("\n--- PICK SEQUENCE ---")
    print("1/6 Open gripper")
    grip.move_to_configuration(GRIPPER_OPEN);  grip.wait_until_executed();  time.sleep(0.3)

    if hover_j:
        print("2/6 Hover")
        arm.move_to_configuration(hover_j);    arm.wait_until_executed();   time.sleep(0.5)

    print("3/6 Descend")
    arm.move_to_configuration(grasp_j);        arm.wait_until_executed();   time.sleep(0.5)

    print("4/6 Close gripper")
    grip.move_to_configuration(GRIPPER_CLOSE); grip.wait_until_executed();  time.sleep(0.5)

    if hover_j:
        print("5/6 Lift")
        arm.move_to_configuration(hover_j);    arm.wait_until_executed();   time.sleep(0.3)

    print("6/6 Home")
    arm.move_to_configuration(HOME_JOINTS);    arm.wait_until_executed()
    print("Done ✓\n")


# ─── MAIN ──────────────────────────────────────────────────────────

def main():
    rclpy.init()
    node = Node("manual_pick")
    cb   = ReentrantCallbackGroup()

    arm = MoveIt2(node=node, joint_names=ARM_JOINT_NAMES,
                  base_link_name=ARM_BASE_LINK, end_effector_name=ARM_EE_LINK,
                  group_name=ARM_GROUP, callback_group=cb)
    grip = MoveIt2(node=node, joint_names=GRIPPER_JOINTS,
                   base_link_name=ARM_BASE_LINK, end_effector_name=ARM_EE_LINK,
                   group_name="gripper", callback_group=cb)

    arm.max_velocity = 0.4;  arm.max_acceleration = 0.4
    grip.max_velocity = 0.5; arm.allowed_planning_time = 5.0

    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    spin_t = threading.Thread(target=executor.spin, daemon=True)
    spin_t.start()
    time.sleep(1.5)   # wait for action clients
    print("MoveIt2 ready ✓")

    def print_workspace():
        print("\n  Coordinate reference (ground_link frame):")
        print("    +X = FORWARD (further from robot base)")
        print("    -X = BACKWARD")
        print("    +Y = LEFT of robot")
        print("    -Y = RIGHT of robot")
        print(f"   J1 center: ({J1_X:.3f}, {J1_Y:.3f})")
        print(f"   Max reach: {MAX_REACH:.3f}m from J1")
        print()

    # --- CLI mode: python3 manual_pick.py X Y Z ---
    if len(sys.argv) == 4:
        try:
            x, y, z = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
            print(f"\nTarget: X={x:.3f}  Y={y:.3f}  Z={z:.3f}")
            print_workspace()
            do_pick(arm, grip, x, y, z)
        except ValueError:
            print("Usage: manual_pick.py <X> <Y> <Z>")
        rclpy.shutdown(); return

    # --- Interactive mode ---
    print_workspace()
    print("Type: X Y Z  (e.g. '0.25 -0.05 0.05')  |  'home' to go home  |  'q' to quit\n")

    while rclpy.ok():
        try:
            raw = input(">>> ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            break

        if raw == 'q':
            break
        if raw == 'home':
            print("Going home...")
            arm.move_to_configuration(HOME_JOINTS);  arm.wait_until_executed()
            continue
        if raw == 'open':
            grip.move_to_configuration(GRIPPER_OPEN);   grip.wait_until_executed()
            continue
        if raw == 'close':
            grip.move_to_configuration(GRIPPER_CLOSE);  grip.wait_until_executed()
            continue

        parts = raw.split()
        if len(parts) != 3:
            print("  Enter: X Y Z  (metres) or 'home' / 'q'")
            continue
        try:
            x, y, z = float(parts[0]), float(parts[1]), float(parts[2])
        except ValueError:
            print("  Numbers only please")
            continue

        print(f"\n  Target: X={x:.3f}m  Y={y:.3f}m  Z={z:.3f}m")
        lr   = "LEFT (+Y)" if y > J1_Y else "RIGHT (-Y)"
        fb   = "FORWARD" if x > J1_X else "BACK"
        dist = math.sqrt((x-J1_X)**2 + (y-J1_Y)**2)
        print(f"  Direction: {fb} / {lr}")
        print(f"  Radial dist from J1: {dist:.3f}m  (max {MAX_REACH:.3f}m)")
        do_pick(arm, grip, x, y, z)

    rclpy.shutdown()
    spin_t.join(timeout=2.0)


if __name__ == "__main__":
    main()
