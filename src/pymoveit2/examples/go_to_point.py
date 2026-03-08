#!/usr/bin/env python3
"""
Go-To-Point v7.0 — Color-Based Pick & Place with Gripper Feedback

Two modes:
  1) Color mode (preferred):
     ros2 run pymoveit2 go_to_point.py --ros-args -p color:="red"
     Subscribes to /color_coordinates, averages detections, picks that color.

  2) Coordinate mode (fallback):
     ros2 run pymoveit2 go_to_point.py --ros-args -p position:="[0.007, 0.205, 0.025]"

Gripper Feedback Loop:
  After closing gripper + lifting, the arm moves to HOME so the camera has a
  clear view, then checks /color_coordinates.  If the target color is STILL
  detected at the original pick location (within tolerance), the grasp failed
  and the robot retries up to MAX_PICK_RETRIES times.

Flow:
  Open → Hover → Descend → Close → Lift → HOME → Verify Pick
  (if failed: retry from Hover)
  → DROP → Release → HOME
"""

from threading import Thread, Lock
import rclpy
from rclpy.node import Node
from rclpy.callback_groups import ReentrantCallbackGroup
from std_msgs.msg import String
import math
import time

from pymoveit2 import MoveIt2
from pymoveit2.robots import my_robot

import sys
sys.path.append("/home/smal/Pictures/robotic-hand")
try:
    from vision.kinematics_interpolator import KinematicsInterpolator
    kin_interp = KinematicsInterpolator()
except ImportError as e:
    print(f"Warning: could not load KinematicsInterpolator: {e}")
    kin_interp = None

# =============================================================
# CONFIGURATION
# =============================================================
MAX_PICK_RETRIES = 3          # how many grasp attempts before giving up
COLOR_SAMPLES    = 8          # readings to average for initial localization
COLOR_TIMEOUT    = 10.0       # seconds to wait for color detections
VERIFY_WAIT      = 2.0        # seconds to watch camera after lifting
VERIFY_TOLERANCE = 0.04       # metres — if color reappears within this, grasp failed
HOVER_EXTRA      = 0.10       # 10 cm above object

# Camera-to-world calibration offset (metres).  Adjust if the camera
# projection consistently lands a few cm off from the real box position.
CALIB_OFFSET_X   = 0.0
CALIB_OFFSET_Y   = -0.02      # camera reports +2cm Y error
CALIB_OFFSET_Z   = 0.0

COLOR_MAP = {
    "red":   "R",
    "green": "G",
    "blue":  "B",
    "r":     "R",
    "g":     "G",
    "b":     "B",
}


# =============================================================
# ARM GEOMETRY  (from URDF arm.xacro, all in metres)
# =============================================================
J1_X, J1_Y, J1_Z = 0.06284, -0.14312, 0.1598   # J1 origin in ground_link
J2_DX, J2_DY, J2_DZ = -0.0206, 0.00492, 0.09216 # J2 offset in base_link
A1     = 0.15        # shoulder -> elbow
A2     = 0.114       # elbow -> wrist_roll
A3     = 0.05        # wrist_roll -> wrist_pitch
LINK2  = A2 + A3     # Combined second link = 0.164 m
MAX_REACH = A1 + LINK2                           # 0.314 m
SHOULDER_Z = J1_Z + J2_DZ                        # ~0.252 m
LATERAL_Y  = 0.028 + 0.02                        # cumulative Y offsets
GRIPPER_OFFSET = 0.145                            # wrist_pitch -> fingertip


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
    
    # Negate j1 because joint_1 axis is '0 0 -1' (CW-positive)
    return -j1, R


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


def empirical_x(fx):
    """
    Transforms desired physical X to commanded mathematical X to overcome
    severe forward kinematics scaling divergence observed on the physical robot.
    Observation: commanded=30cm reaches 15cm. commanded=35cm reaches 27cm.
    Line maps actual reached X to commanded X.
    """
    if fx < 0.10:
        return fx + 0.15
    return (5.0 / 12.0) * fx + 0.2375

def compute_joints(fx, fy, fz, logger=None):
    """
    Compute [j1, j2, j3, j4, j5] to place FINGERTIP at (fx, fy, fz)
    with the MINIMUM tilt from vertical.
    Returns (joints, tilt_deg) or (None, None) if unreachable.
    """
    
    # --- 1. Try ML Interpolator (if user trained it) ---
    if kin_interp is not None and kin_interp.is_ready:
        j = kin_interp.get_joints(fx, fy, fz, roll=0.0)
        if j is not None:
            if logger:
                logger.info(f"  [IK-ML] Used Custom Trained IK for target ({fx:.3f}, {fy:.3f}, {fz:.3f})m")
            return j, 0.0

    # --- 2. Fall back to analytical IK ---
    original_fx = fx
    fx = empirical_x(fx)
    if logger:
        logger.info(f"  [X-CORRECT] empirical remap: {original_fx:.3f}m -> IK Target {fx:.3f}m")

    j1, R_target = _j1_and_planar(fx, fy)

    # --- Try strict gripper-down first (theta = pi) ---
    R_wp = R_target
    Z_wp = fz + GRIPPER_OFFSET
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
    theta_lo = math.radians(45)
    theta_hi = math.pi

    for _ in range(60):
        theta_mid = (theta_lo + theta_hi) / 2.0
        R_wp = R_target - GRIPPER_OFFSET * math.sin(theta_mid)
        Z_wp = fz - GRIPPER_OFFSET * math.cos(theta_mid)
        Zrel = Z_wp - SHOULDER_Z
        d = math.sqrt(R_wp * R_wp + Zrel * Zrel)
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
# COLOR COORDINATE LISTENER
# =============================================================

class ColorListener:
    """Thread-safe collector for /color_coordinates messages.
    Uses its OWN dedicated node + SingleThreadedExecutor so it is never
    blocked by the MoveIt2 action-client traffic on the main executor."""

    def __init__(self, target_color_id):
        self._color_id = target_color_id   # "R", "G", or "B"
        self._lock = Lock()
        self._samples = []                  # list of (x, y, z)
        self._latest = None                 # most recent detection
        self._active = True

        # Dedicated node + executor
        self._node = Node("color_listener")
        self._sub = self._node.create_subscription(
            String, '/color_coordinates', self._cb, 10)
        self._executor = rclpy.executors.SingleThreadedExecutor()
        self._executor.add_node(self._node)
        self._spin_thread = Thread(target=self._executor.spin, daemon=True)
        self._spin_thread.start()

    def _cb(self, msg):
        if not self._active:
            return
        # Format: "R,0.420,0.420,0.025"
        parts = msg.data.split(',')
        if len(parts) != 4:
            return
        cid = parts[0].strip()
        if cid != self._color_id:
            return
        try:
            x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
        except ValueError:
            return
        with self._lock:
            self._samples.append((x, y, z))
            self._latest = (x, y, z)

    def wait_for_samples(self, n, timeout):
        """Block until n samples collected or timeout (seconds). Returns True if enough."""
        t0 = time.time()
        while time.time() - t0 < timeout:
            with self._lock:
                if len(self._samples) >= n:
                    return True
            time.sleep(0.1)
        with self._lock:
            return len(self._samples) > 0   # at least 1 is usable

    def average_position(self):
        """Return averaged (x, y, z) from collected samples, or None."""
        with self._lock:
            if not self._samples:
                return None
            xs = [s[0] for s in self._samples]
            ys = [s[1] for s in self._samples]
            zs = [s[2] for s in self._samples]
            return (sum(xs)/len(xs), sum(ys)/len(ys), sum(zs)/len(zs))

    def clear(self):
        """Reset sample buffer (used before verification)."""
        with self._lock:
            self._samples.clear()
            self._latest = None

    def check_still_present(self, orig_x, orig_y, tolerance, duration):
        """
        Watch for `duration` seconds.  If the color is detected within
        `tolerance` of (orig_x, orig_y), the object is still there → return True.
        If NOT detected → object was picked → return False.
        """
        self.clear()
        t0 = time.time()
        while time.time() - t0 < duration:
            with self._lock:
                for (x, y, z) in self._samples:
                    dist = math.sqrt((x - orig_x)**2 + (y - orig_y)**2)
                    if dist < tolerance:
                        return True   # still there!
            time.sleep(0.1)
        return False   # not detected → picked successfully

    def sample_count(self):
        with self._lock:
            return len(self._samples)

    def destroy(self):
        self._active = False
        self._executor.shutdown()
        self._node.destroy_subscription(self._sub)
        self._node.destroy_node()


# =============================================================
# MAIN
# =============================================================

def main():
    rclpy.init()
    node = Node("go_to_point")

    # Parameters
    node.declare_parameter("color", "")
    node.declare_parameter("position", [0.0, 0.0, 0.0])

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

    executor = rclpy.executors.MultiThreadedExecutor(5)
    executor.add_node(node)
    executor_thread = Thread(target=executor.spin, daemon=True, args=())
    executor_thread.start()
    node.create_rate(1.0).sleep()

    moveit2_arm.max_velocity = 0.4
    moveit2_arm.max_acceleration = 0.4
    moveit2_arm.allowed_planning_time = 5.0
    moveit2_arm.num_planning_attempts = 10
    moveit2_gripper.max_velocity = 0.5

    HOME_JOINTS = [0.0, 0.0, 0.0, 0.0, 0.0]
    DROP_JOINTS = [-1.65185, 1.51048, -0.32673, -0.0754, 0.22619]

    # ---------------------------------------------------------
    # RESOLVE TARGET — color mode or coordinate mode
    # ---------------------------------------------------------
    color_param = node.get_parameter("color").get_parameter_value().string_value.strip().lower()
    color_listener = None

    if color_param and color_param in COLOR_MAP:
        color_id = COLOR_MAP[color_param]
        color_name = {"R": "RED", "G": "GREEN", "B": "BLUE"}[color_id]

        node.get_logger().info("=" * 55)
        node.get_logger().info(f"  MODE  : COLOR PICK — {color_name}")
        node.get_logger().info(f"  Waiting for {COLOR_SAMPLES} detections on /color_coordinates ...")
        node.get_logger().info("=" * 55)

        # Make sure arm is at home so it doesn't block camera view
        node.get_logger().info("Moving to HOME for clear camera view...")
        moveit2_arm.move_to_configuration(HOME_JOINTS)
        moveit2_arm.wait_until_executed()
        time.sleep(1.0)

        color_listener = ColorListener(color_id)

        if not color_listener.wait_for_samples(COLOR_SAMPLES, COLOR_TIMEOUT):
            node.get_logger().error(
                f"Could not detect {color_name} box! "
                f"(got {color_listener.sample_count()} detections in {COLOR_TIMEOUT}s)")
            node.get_logger().error("Make sure color_detector is running:")
            node.get_logger().error("  ros2 run my_robot_vision color_detector")
            rclpy.shutdown()
            executor_thread.join()
            exit(1)

        pos = color_listener.average_position()
        raw_x, raw_y, raw_z = pos
        obj_x = raw_x + CALIB_OFFSET_X
        obj_y = raw_y + CALIB_OFFSET_Y
        obj_z = raw_z + CALIB_OFFSET_Z
        node.get_logger().info(
            f"  Detected {color_name} at [{raw_x:.3f}, {raw_y:.3f}, {raw_z:.3f}] "
            f"({color_listener.sample_count()} samples)")
        if CALIB_OFFSET_X != 0 or CALIB_OFFSET_Y != 0 or CALIB_OFFSET_Z != 0:
            node.get_logger().info(
                f"  After calibration: [{obj_x:.3f}, {obj_y:.3f}, {obj_z:.3f}]")

    elif color_param:
        node.get_logger().error(
            f"Unknown color '{color_param}'. Use: red, green, blue")
        rclpy.shutdown()
        executor_thread.join()
        exit(1)
    else:
        # Coordinate mode (legacy)
        pos = node.get_parameter("position").get_parameter_value().double_array_value
        if len(pos) < 3 or (pos[0] == 0.0 and pos[1] == 0.0 and pos[2] == 0.0):
            node.get_logger().error(
                "No target specified! Use:\n"
                "  ros2 run pymoveit2 go_to_point.py --ros-args -p color:=\"red\"\n"
                "  ros2 run pymoveit2 go_to_point.py --ros-args -p position:=\"[x, y, z]\"")
            rclpy.shutdown()
            executor_thread.join()
            exit(1)
        obj_x, obj_y, obj_z = pos[0], pos[1], pos[2]

    node.get_logger().info("=" * 55)
    node.get_logger().info(f"  Target      : [{obj_x:.3f}, {obj_y:.3f}, {obj_z:.3f}]")
    node.get_logger().info(f"  Gripper len : {GRIPPER_OFFSET} m")
    node.get_logger().info(f"  Max reach   : {MAX_REACH:.4f} m  (Link1={A1}, Link2={LINK2:.4f})")
    node.get_logger().info("=" * 55)

    # ---------------------------------------------------------
    # COMPUTE IK
    # ---------------------------------------------------------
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

    # =============================================================
    # PICK WITH FEEDBACK LOOP
    # =============================================================
    GRIPPER_GRIPPED_THRESH = 0.10   # joint_6 < this → object is being held
    GRIPPER_MISSED_THRESH  = 0.20   # joint_6 > this → gripper closed empty
    pick_success = False

    for attempt in range(1, MAX_PICK_RETRIES + 1):
        node.get_logger().info(f"{'='*55}")
        node.get_logger().info(f"  PICK ATTEMPT {attempt}/{MAX_PICK_RETRIES}")
        node.get_logger().info(f"{'='*55}")

        # ----- STEP 1 : OPEN GRIPPER -----
        node.get_logger().info("STEP 1: Opening gripper...")
        moveit2_gripper.move_to_configuration([0.0])
        moveit2_gripper.wait_until_executed()
        time.sleep(0.3)

        # ----- STEP 2 : HOVER -----
        if hover_joints:
            node.get_logger().info("STEP 2: Hovering above target...")
            moveit2_arm.move_to_configuration(hover_joints)
            moveit2_arm.wait_until_executed()
            time.sleep(0.5)

        # ----- STEP 3 : DESCEND -----
        node.get_logger().info("STEP 3: Descending to grasp...")
        moveit2_arm.move_to_configuration(grasp_joints)
        moveit2_arm.wait_until_executed()
        time.sleep(0.5)

        # ----- DEBUG : verify joint state -----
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

        # ----- STEP 4 : CLOSE GRIPPER -----
        node.get_logger().info("STEP 4: Closing gripper...")
        moveit2_gripper.move_to_configuration([0.25])
        moveit2_gripper.wait_until_executed()
        time.sleep(0.5)

        # ----- GRIPPER FEEDBACK CHECK -----
        js = moveit2_gripper.joint_state
        gripper_pos = None
        if js:
            for name, val in zip(js.name, js.position):
                if name == 'joint_6':
                    gripper_pos = val
                    break

        if gripper_pos is not None:
            node.get_logger().info(f"  Gripper joint_6 = {gripper_pos:.4f} rad "
                                   f"(commanded 0.25)")

            if gripper_pos < GRIPPER_GRIPPED_THRESH:
                # ---- OBJECT GRIPPED! Proceed directly to drop ----
                node.get_logger().info(
                    f"  GRIPPED! (joint_6={gripper_pos:.4f} < {GRIPPER_GRIPPED_THRESH})")
                pick_success = True

                # STEP 5 : LIFT
                if hover_joints:
                    node.get_logger().info("STEP 5: Lifting...")
                    moveit2_arm.move_to_configuration(hover_joints)
                    moveit2_arm.wait_until_executed()
                    time.sleep(0.5)
                break   # exit retry loop → proceed to drop

            elif gripper_pos >= GRIPPER_MISSED_THRESH:
                # ---- MISSED — gripper closed empty ----
                node.get_logger().warn(
                    f"  MISSED! (joint_6={gripper_pos:.4f} >= {GRIPPER_MISSED_THRESH})")

                if color_listener and attempt < MAX_PICK_RETRIES:
                    # Go HOME and re-detect position (box may have shifted)
                    node.get_logger().info("  Going HOME to re-detect object position...")
                    moveit2_arm.move_to_configuration(HOME_JOINTS)
                    moveit2_arm.wait_until_executed()
                    time.sleep(1.0)

                    # Camera check: is the box still there?
                    color_listener.clear()
                    time.sleep(VERIFY_WAIT)
                    new_pos = color_listener.average_position()
                    if new_pos:
                        new_x, new_y, new_z = new_pos
                        shift = math.sqrt((new_x - obj_x)**2 + (new_y - obj_y)**2)
                        if shift > 0.005:
                            node.get_logger().info(
                                f"  Box shifted {shift*100:.1f}cm → "
                                f"re-targeting [{new_x:.3f}, {new_y:.3f}, {new_z:.3f}]")
                            obj_x, obj_y, obj_z = new_x, new_y, new_z
                            grasp_joints, _ = compute_joints(obj_x, obj_y, obj_z, node.get_logger())
                            hover_joints, _ = compute_joints(obj_x, obj_y, obj_z + HOVER_EXTRA, node.get_logger())
                            if grasp_joints is None:
                                node.get_logger().error("New position unreachable!")
                                break

                    node.get_logger().info("  Retrying pick...")
                    continue
                elif attempt < MAX_PICK_RETRIES:
                    node.get_logger().info("  Retrying pick...")
                    continue
            else:
                # Ambiguous zone — try lifting anyway
                node.get_logger().info(
                    f"  Ambiguous grip (joint_6={gripper_pos:.4f}) — attempting lift...")
                pick_success = True
                if hover_joints:
                    node.get_logger().info("STEP 5: Lifting...")
                    moveit2_arm.move_to_configuration(hover_joints)
                    moveit2_arm.wait_until_executed()
                    time.sleep(0.5)
                break
        else:
            # No joint state available — proceed anyway
            node.get_logger().warn("  Could not read gripper position — proceeding...")
            pick_success = True
            if hover_joints:
                node.get_logger().info("STEP 5: Lifting...")
                moveit2_arm.move_to_configuration(hover_joints)
                moveit2_arm.wait_until_executed()
                time.sleep(0.5)
            break

    if not pick_success:
        node.get_logger().error(
            f"Pick failed after {MAX_PICK_RETRIES} attempts! Returning HOME.")
        moveit2_arm.move_to_configuration(HOME_JOINTS)
        moveit2_arm.wait_until_executed()
        if color_listener:
            color_listener.destroy()
        rclpy.shutdown()
        executor_thread.join()
        exit(1)

    # =========================================================
    # STEP 6 : MOVE TO DROP POSITION (straight from lift)
    # =========================================================
    node.get_logger().info("STEP 6: Moving to DROP position...")
    moveit2_arm.move_to_configuration(DROP_JOINTS)
    moveit2_arm.wait_until_executed()
    time.sleep(0.5)

    # =========================================================
    # STEP 7 : OPEN GRIPPER TO DROP
    # =========================================================
    node.get_logger().info("STEP 7: Opening gripper to drop...")
    time.sleep(1.0)
    for drop_attempt in range(3):
        moveit2_gripper.move_to_configuration([0.0])
        moveit2_gripper.wait_until_executed()
        js = moveit2_gripper.joint_state
        if js:
            for name, val in zip(js.name, js.position):
                if name == 'joint_6' and abs(val) < 0.05:
                    break
            else:
                node.get_logger().warn(
                    f"  Gripper open attempt {drop_attempt+1} may have failed, retrying...")
                time.sleep(0.5)
                continue
        break

    # =========================================================
    # STEP 8 : RETURN HOME
    # =========================================================
    node.get_logger().info("STEP 8: Returning to HOME...")
    moveit2_arm.move_to_configuration(HOME_JOINTS)
    moveit2_arm.wait_until_executed()

    node.get_logger().info("=" * 55)
    node.get_logger().info("  PICK AND PLACE COMPLETE!")
    node.get_logger().info("=" * 55)

    if color_listener:
        color_listener.destroy()
    rclpy.shutdown()
    executor_thread.join()
    exit(0)


if __name__ == "__main__":
    main()
