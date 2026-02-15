#!/usr/bin/env python3
"""
Go-To-Point v6.1 — Minimum-Tilt Analytical IK (corrected geometry)

Places the gripper FINGERTIP at the target with minimum tilt from vertical.
  - If the target is within "gripper-down" reach: tilt = 0 deg (perfect).
  - If farther: finds the MINIMUM tilt (typically < 5 deg) needed.
  - No MoveIt position-only fallback — every move uses explicit joint goals.

Geometry model:
  Wrist_pitch origin is positioned by a 2-link chain:
    Link1 = A1 (shoulder→elbow), Link2 = A2+A3 (elbow→wrist_pitch)
  J5 controls gripper orientation but does NOT move wrist_pitch origin.
  Fingertip = wrist_pitch + GRIPPER_OFFSET in the gripper direction.
  theta = J2+J3+J5 = total pitch angle (pi = gripper DOWN).

Flow:  Open Gripper -> Hover -> Descend -> Close Gripper -> Lift

Usage:
  ros2 run pymoveit2 go_to_point.py --ros-args -p position:="[0.007, 0.205, 0.025]"
"""

from threading import Thread
import rclpy
from rclpy.node import Node
from rclpy.callback_groups import ReentrantCallbackGroup
import math
import time

from pymoveit2 import MoveIt2
from pymoveit2.robots import my_robot


# =============================================================
# ARM GEOMETRY  (from URDF arm.xacro, all in metres)
# =============================================================
J1_X, J1_Y, J1_Z = 0.06284, -0.14312, 0.1598   # J1 origin in ground_link
J2_DX, J2_DY, J2_DZ = -0.0206, 0.00492, 0.09216 # J2 offset in base_link
A1     = 0.1846      # shoulder -> elbow
A2     = 0.144       # elbow -> wrist_roll
A3     = 0.0422      # wrist_roll -> wrist_pitch
LINK2  = A2 + A3     # Combined second link = 0.1862 m
MAX_REACH = A1 + LINK2                           # 0.3708 m
SHOULDER_Z = J1_Z + J2_DZ                        # ~0.252 m
LATERAL_Y  = 0.028 + 0.02                        # cumulative Y offsets
GRIPPER_OFFSET = 0.15                             # wrist_pitch -> fingertip


# =============================================================
# ANALYTICAL IK — minimum tilt to reach any target
# =============================================================

def _j1_and_planar(fx, fy):
    """Compute J1 (base yaw) and radial distance R from shoulder to target."""
    raw_dx = fx - J1_X
    raw_dy = fy - J1_Y
    j1_est = math.atan2(raw_dy, raw_dx)

    # Correct for lateral wrist offset
    adj_x = fx + LATERAL_Y * math.sin(j1_est)
    adj_y = fy - LATERAL_Y * math.cos(j1_est)
    j1 = math.atan2(adj_y - J1_Y, adj_x - J1_X)

    # Shoulder position in ground_link
    sh_x = J1_X + math.cos(j1) * J2_DX - math.sin(j1) * J2_DY
    sh_y = J1_Y + math.sin(j1) * J2_DX + math.cos(j1) * J2_DY

    dx = adj_x - sh_x
    dy = adj_y - sh_y
    R = math.sqrt(dx * dx + dy * dy)
    return j1, R


def _solve_2link(R2, Z2):
    """Solve 2-link IK (A1, LINK2) for wrist_pitch at (R2, Z2).
    Returns (j2, j3) or None."""
    d_sq = R2 * R2 + Z2 * Z2
    cos_j3 = (d_sq - A1 * A1 - LINK2 * LINK2) / (2.0 * A1 * LINK2)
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


def compute_joints(fx, fy, fz, logger=None):
    """
    Compute [j1, j2, j3, j4, j5] to place FINGERTIP at (fx, fy, fz)
    with the MINIMUM tilt from vertical.

    theta = J2 + J3 + J5 = total pitch angle.
      theta = pi   -> gripper perfectly DOWN  (0 deg tilt)
      theta < pi   -> gripper tilted forward

    Wrist_pitch position (2-link chain, J4=0):
      R_wp = A1*sin(J2) + LINK2*sin(J2+J3)
      Z_wp = SHOULDER_Z + A1*cos(J2) + LINK2*cos(J2+J3)

    Fingertip = wrist + GRIPPER_OFFSET in gripper direction:
      R_finger = R_wp + GRIPPER_OFFSET * sin(theta)
      Z_finger = Z_wp + GRIPPER_OFFSET * cos(theta)

    Given (R_finger, Z_finger) = (R_target, fz), solve for wrist:
      R_wp = R_target - GRIPPER_OFFSET * sin(theta)
      Z_wp = fz - GRIPPER_OFFSET * cos(theta)

    Binary-search theta from pi downward for minimum tilt.

    Returns (joints, tilt_deg) or (None, None) if unreachable.
    """
    j1, R_target = _j1_and_planar(fx, fy)

    # --- Try strict gripper-down first (theta = pi) ---
    # sin(pi) = 0, cos(pi) = -1
    R_wp = R_target
    Z_wp = fz + GRIPPER_OFFSET   # fz - GRIPPER_OFFSET * cos(pi) = fz + GO
    Zrel = Z_wp - SHOULDER_Z
    d = math.sqrt(R_wp * R_wp + Zrel * Zrel)

    if d <= MAX_REACH:
        sol = _solve_2link(R_wp, Zrel)
        if sol is not None:
            j2, j3 = sol
            j5 = math.pi - j2 - j3
            if -3.14159 <= j5 <= 3.14159:
                joints = [j1, j2, j3, 0.0, j5]
                if logger:
                    logger.info("  IK: GRIPPER DOWN (0 deg tilt)")
                    _log_joints(joints, logger)
                return joints, 0.0

    # --- Binary search: find maximum theta (minimum tilt) ---
    theta_lo = math.radians(45)  # floor: 135 deg tilt (extreme)
    theta_hi = math.pi           # ceiling: 0 deg tilt

    for _ in range(60):
        theta_mid = (theta_lo + theta_hi) / 2.0
        R_wp = R_target - GRIPPER_OFFSET * math.sin(theta_mid)
        Z_wp = fz - GRIPPER_OFFSET * math.cos(theta_mid)
        Zrel = Z_wp - SHOULDER_Z
        d = math.sqrt(R_wp * R_wp + Zrel * Zrel)
        if d <= MAX_REACH and R_wp >= 0:
            theta_lo = theta_mid   # reachable → try closer to pi
        else:
            theta_hi = theta_mid   # not reachable → tilt more

    theta = theta_lo
    R_wp = R_target - GRIPPER_OFFSET * math.sin(theta)
    Z_wp = fz - GRIPPER_OFFSET * math.cos(theta)
    Zrel = Z_wp - SHOULDER_Z
    sol = _solve_2link(R_wp, Zrel)

    if sol is None:
        if logger:
            logger.error(f"  IK: UNREACHABLE (R={R_target:.3f} m, max={MAX_REACH:.3f} m)")
        return None, None

    j2, j3 = sol
    j5 = theta - j2 - j3
    if not (-3.14159 <= j5 <= 3.14159):
        if logger:
            logger.error(f"  IK: J5 out of limits ({math.degrees(j5):.1f} deg)")
        return None, None

    tilt_deg = abs(math.degrees(math.pi - theta))
    joints = [j1, j2, j3, 0.0, j5]
    if logger:
        if tilt_deg < 1.0:
            logger.info(f"  IK: GRIPPER DOWN (<1 deg tilt)")
        else:
            logger.info(f"  IK: {tilt_deg:.1f} deg tilt from vertical (min possible)")
        _log_joints(joints, logger)
    return joints, tilt_deg


def _log_joints(joints, logger):
    names = ['J1', 'J2', 'J3', 'J4', 'J5']
    parts = [f"{n}={math.degrees(j):+.1f}" for n, j in zip(names, joints)]
    logger.info(f"  Joints: {', '.join(parts)}")


# =============================================================
# MAIN
# =============================================================

def main():
    rclpy.init()
    node = Node("go_to_point")
    node.declare_parameter("position", [0.007, 0.205, 0.025])

    callback_group = ReentrantCallbackGroup()

    moveit2_arm = MoveIt2(
        node=node,
        joint_names=my_robot.joint_names(),
        base_link_name=my_robot.base_link_name(),
        end_effector_name=my_robot.end_effector_name(),
        group_name=my_robot.MOVE_GROUP_ARM,
        callback_group=callback_group,
    )
    moveit2_gripper = MoveIt2(
        node=node,
        joint_names=["joint_6"],
        base_link_name=my_robot.base_link_name(),
        end_effector_name=my_robot.end_effector_name(),
        group_name="gripper",
        callback_group=callback_group,
    )

    executor = rclpy.executors.MultiThreadedExecutor(3)
    executor.add_node(node)
    executor_thread = Thread(target=executor.spin, daemon=True, args=())
    executor_thread.start()
    node.create_rate(1.0).sleep()

    moveit2_arm.max_velocity = 0.4
    moveit2_arm.max_acceleration = 0.4
    moveit2_arm.allowed_planning_time = 5.0
    moveit2_arm.num_planning_attempts = 10
    moveit2_gripper.max_velocity = 0.5

    # ---------------------------------------------------------
    # PREPARE TARGET
    # ---------------------------------------------------------
    pos = node.get_parameter("position").get_parameter_value().double_array_value
    obj_x, obj_y, obj_z = pos[0], pos[1], pos[2]

    node.get_logger().info("=" * 55)
    node.get_logger().info(f"  Object      : [{obj_x:.3f}, {obj_y:.3f}, {obj_z:.3f}]")
    node.get_logger().info(f"  Gripper len : {GRIPPER_OFFSET} m")
    node.get_logger().info(f"  Max reach   : {MAX_REACH:.4f} m  (Link1={A1}, Link2={LINK2:.4f})")
    node.get_logger().info("=" * 55)

    # ---------------------------------------------------------
    # COMPUTE IK  (fingertip targets — IK handles wrist offset)
    # ---------------------------------------------------------
    HOVER_EXTRA = 0.10  # 10 cm above object

    node.get_logger().info("Computing IK (grasp — fingertip at object)...")
    grasp_joints, grasp_tilt = compute_joints(
        obj_x, obj_y, obj_z, node.get_logger())

    node.get_logger().info("Computing IK (hover — fingertip 10cm above)...")
    hover_joints, hover_tilt = compute_joints(
        obj_x, obj_y, obj_z + HOVER_EXTRA, node.get_logger())

    if grasp_joints is None:
        node.get_logger().error("Target is completely unreachable! Aborting.")
        rclpy.shutdown()
        executor_thread.join()
        exit(1)

    # =========================================================
    # STEP 1 : OPEN GRIPPER
    # =========================================================
    node.get_logger().info("STEP 1: Opening gripper...")
    moveit2_gripper.move_to_configuration([0.0])
    moveit2_gripper.wait_until_executed()

    # =========================================================
    # STEP 2 : HOVER above target
    # =========================================================
    if hover_joints:
        node.get_logger().info("STEP 2: Hovering above target...")
        moveit2_arm.move_to_configuration(hover_joints)
        moveit2_arm.wait_until_executed()
        time.sleep(0.5)

    # =========================================================
    # STEP 3 : DESCEND to grasp
    # =========================================================
    node.get_logger().info("STEP 3: Descending to grasp...")
    moveit2_arm.move_to_configuration(grasp_joints)
    moveit2_arm.wait_until_executed()
    time.sleep(0.5)

    # =========================================================
    # DEBUG : verify final joint state
    # =========================================================
    js = moveit2_arm.joint_state
    if js:
        j2v = j3v = j5v = None
        for name, val in zip(js.name, js.position):
            if name in ('joint_1', 'joint_2', 'joint_3', 'joint_4', 'joint_5'):
                node.get_logger().info(f"  {name}: {math.degrees(val):+.1f} deg")
            if name == 'joint_2': j2v = val
            elif name == 'joint_3': j3v = val
            elif name == 'joint_5': j5v = val
        if j2v is not None and j3v is not None and j5v is not None:
            tilt = abs(math.degrees((j2v + j3v + j5v) - math.pi))
            node.get_logger().info(f"  Gripper tilt from vertical: {tilt:.1f} deg")

    # =========================================================
    # STEP 4 : CLOSE GRIPPER
    # =========================================================
    node.get_logger().info("STEP 4: Closing gripper...")
    moveit2_gripper.move_to_configuration([0.25])
    moveit2_gripper.wait_until_executed()

    # =========================================================
    # STEP 5 : LIFT
    # =========================================================
    if hover_joints:
        node.get_logger().info("STEP 5: Lifting...")
        moveit2_arm.move_to_configuration(hover_joints)
        moveit2_arm.wait_until_executed()
        time.sleep(0.5)

    # =========================================================
    # STEP 6 : GO TO HOME POSITION
    # =========================================================
    HOME_JOINTS = [0.0, 0.0, 0.0, 0.0, 0.0]
    node.get_logger().info("STEP 6: Moving to HOME position...")
    moveit2_arm.move_to_configuration(HOME_JOINTS)
    moveit2_arm.wait_until_executed()
    time.sleep(0.5)

    # =========================================================
    # STEP 7 : MOVE TO DROP POSITION
    # =========================================================
    DROP_JOINTS = [-1.65185, 1.51048, -0.32673, -0.0754, 0.22619]
    node.get_logger().info("STEP 7: Moving to DROP position...")
    moveit2_arm.move_to_configuration(DROP_JOINTS)
    moveit2_arm.wait_until_executed()
    time.sleep(0.5)

    # =========================================================
    # STEP 8 : OPEN GRIPPER TO DROP
    # =========================================================
    node.get_logger().info("STEP 8: Opening gripper to drop...")
    time.sleep(1.0)  # Let arm fully settle before gripper release
    for attempt in range(3):
        moveit2_gripper.move_to_configuration([0.0])
        moveit2_gripper.wait_until_executed()
        # Check if gripper opened
        js = moveit2_gripper.joint_state
        if js:
            for name, val in zip(js.name, js.position):
                if name == 'joint_6' and abs(val) < 0.05:
                    break
            else:
                node.get_logger().warn(f"  Gripper open attempt {attempt+1} may have failed, retrying...")
                time.sleep(0.5)
                continue
        break

    # =========================================================
    # STEP 9 : RETURN HOME
    # =========================================================
    node.get_logger().info("STEP 9: Returning to HOME...")
    moveit2_arm.move_to_configuration(HOME_JOINTS)
    moveit2_arm.wait_until_executed()

    node.get_logger().info("Done — pick and place complete!")
    rclpy.shutdown()
    executor_thread.join()
    exit(0)


if __name__ == "__main__":
    main()
