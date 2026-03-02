#!/usr/bin/env python3
"""
Go-To-Point v9.0 — Color Sorting Pick & Place

Modes:
  1) Sort ONE box of a specific color into its matching bin:
     ros2 run pymoveit2 go_to_point.py --ros-args -p color:="red" -p mode:="sort_one"

  2) Sort ALL boxes of a specific color into its matching bin:
     ros2 run pymoveit2 go_to_point.py --ros-args -p color:="red" -p mode:="sort_all"

  3) Sort ALL boxes of ALL colors (R, G, B) into matching bins:
     ros2 run pymoveit2 go_to_point.py --ros-args -p mode:="sort_all_colors"

  4) Default (color given, no mode) — same as sort_one:
     ros2 run pymoveit2 go_to_point.py --ros-args -p color:="red"

  5) Coordinate mode (fallback):
     ros2 run pymoveit2 go_to_point.py --ros-args -p position:="[0.007, 0.205, 0.025]"

Bin positions (world frame, on base plate):
  GREEN → (0.38, -0.25)    RED → (0.60, -0.25)    BLUE → (0.82, -0.25)

Flow per box:
  HOME → Detect → Hover → Descend → Close → Lift → Move to Bin → Drop → HOME
  (with gripper feedback retry loop)
"""

from threading import Thread, Lock
import rclpy
from rclpy.node import Node
from rclpy.callback_groups import ReentrantCallbackGroup
from std_msgs.msg import String
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from builtin_interfaces.msg import Duration
import math
import time

from pymoveit2 import MoveIt2
from pymoveit2.robots import my_robot


# =============================================================
# DIRECT GRIPPER CONTROL  (bypasses MoveIt2 collision checking)
# =============================================================
_gripper_pub = None
_gripper_joint_state_getter = None  # callable returning JointState

def _init_gripper(node):
    """Create a direct publisher to the gripper_controller."""
    global _gripper_pub
    _gripper_pub = node.create_publisher(
        JointTrajectory,
        '/gripper_controller/joint_trajectory',
        10)

def gripper_move(position, duration_sec=0.5):
    """Send gripper to `position` (rad) via direct trajectory command.
    0.0 = open,  0.25 = closed."""
    msg = JointTrajectory()
    msg.joint_names = ['joint_6']
    pt = JointTrajectoryPoint()
    pt.positions = [float(position)]
    pt.time_from_start = Duration(sec=int(duration_sec), nanosec=int((duration_sec % 1) * 1e9))
    msg.points = [pt]
    _gripper_pub.publish(msg)

def gripper_open(wait=0.5):
    """Open gripper and wait."""
    gripper_move(0.0)
    time.sleep(wait)

def gripper_close(wait=0.8):
    """Close gripper and wait."""
    gripper_move(0.25)
    time.sleep(wait)

def gripper_read(moveit2_arm):
    """Read current joint_6 position from joint states."""
    js = moveit2_arm.joint_state
    if js:
        for name, val in zip(js.name, js.position):
            if name == 'joint_6':
                return val
    return None


# =============================================================
# CONFIGURATION
# =============================================================
MAX_PICK_RETRIES = 3          # how many grasp attempts before giving up
COLOR_SAMPLES    = 15         # readings for initial localization (more = better accuracy)
COLOR_TIMEOUT    = 10.0       # seconds to wait for color detections
VERIFY_WAIT      = 2.0        # seconds to watch camera after lifting
VERIFY_TOLERANCE = 0.04       # metres — if color reappears within this, grasp failed
HOVER_EXTRA      = 0.10       # 10 cm above object
EXPECTED_SURFACE_Z = 0.065    # box mid-height (plate 0.05 + box half 0.016) — fallback
Z_SANE_MIN       = -0.05      # anything below this is TF garbage
Z_SANE_MAX       = 0.50       # anything above this is TF garbage

# Camera-to-world calibration offset (metres).
CALIB_OFFSET_X   = 0.0
CALIB_OFFSET_Y   = -0.015     # gripper lands ~1.5cm too far in +Y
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
# TRASH BIN POSITIONS  (ground_link frame)
# World positions: GREEN(0.38, -0.25) RED(0.60, -0.25) BLUE(0.82, -0.25)
# Robot spawn in world: (0.54, 0.44, 0.0)
# =============================================================
ROBOT_SPAWN_X = 0.54
ROBOT_SPAWN_Y = 0.44
# Manually calibrated drop joint angles (from pose_manager slider tuning)
BIN_DROP_JOINTS = {
    "R": [-1.4954, 1.37602, 0.0, 0.0, 0.0],   # red_bin_drop_1
    "G": [-1.96664, 1.37602, 0.0, 0.0, 0.0],   # green_bin_drop_1
    "B": [-1.22522, 1.37602, 0.0, 0.0, 0.0],   # blue_bin_drop_1
}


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
    Returns (joints, tilt_deg) or (None, None) if unreachable.
    """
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
        # Accept all X,Y samples — Z is unreliable from TF back-projection
        # so we force Z to known surface height later in pick logic.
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

    def get_nearest_new(self, exclude_positions=None, min_dist=0.03):
        """Return the averaged position of the best cluster,
        excluding already-picked positions (list of (x,y))."""
        with self._lock:
            if not self._samples:
                return None
            # Group into clusters via simple nearest-neighbor
            clusters = []
            for s in self._samples:
                placed = False
                for c in clusters:
                    cx = sum(p[0] for p in c) / len(c)
                    cy = sum(p[1] for p in c) / len(c)
                    if math.sqrt((s[0]-cx)**2 + (s[1]-cy)**2) < 0.03:
                        c.append(s)
                        placed = True
                        break
                if not placed:
                    clusters.append([s])

            # Filter out already-picked positions
            valid_clusters = []
            for c in clusters:
                cx = sum(p[0] for p in c) / len(c)
                cy = sum(p[1] for p in c) / len(c)
                cz = sum(p[2] for p in c) / len(c)
                if exclude_positions:
                    too_close = False
                    for (ex, ey) in exclude_positions:
                        if math.sqrt((cx-ex)**2 + (cy-ey)**2) < min_dist:
                            too_close = True
                            break
                    if too_close:
                        continue
                valid_clusters.append((cx, cy, cz, len(c)))

            if not valid_clusters:
                return None
            # Return cluster with most samples (most confident)
            valid_clusters.sort(key=lambda c: c[3], reverse=True)
            return (valid_clusters[0][0], valid_clusters[0][1], valid_clusters[0][2])

    def clear(self):
        """Reset sample buffer."""
        with self._lock:
            self._samples.clear()
            self._latest = None

    def check_still_present(self, orig_x, orig_y, tolerance, duration):
        """Watch for `duration` seconds.  Returns True if color still detected
        near (orig_x, orig_y)."""
        self.clear()
        t0 = time.time()
        while time.time() - t0 < duration:
            with self._lock:
                for (x, y, z) in self._samples:
                    dist = math.sqrt((x - orig_x)**2 + (y - orig_y)**2)
                    if dist < tolerance:
                        return True   # still there!
            time.sleep(0.1)
        return False   # not detected = picked

    def sample_count(self):
        with self._lock:
            return len(self._samples)

    def destroy(self):
        self._active = False
        self._executor.shutdown()
        self._node.destroy_subscription(self._sub)
        self._node.destroy_node()


# =============================================================
# PICK-ONE-BOX  (reusable function)
# =============================================================

def pick_and_place_one(node, moveit2_arm, color_listener,
                       color_id, color_name, HOME_JOINTS, logger,
                       exclude_positions=None):
    """
    Detect one box, pick it, drop it in the matching bin.
    If the bin is beyond arm reach, drop at the farthest reachable
    point along the direction toward the bin.
    Returns (success: bool, pick_xy: tuple or None).
    """
    drop_joints = BIN_DROP_JOINTS[color_id]
    logger.info(f"Using calibrated drop joints for {color_name} bin: "
                f"J1={math.degrees(drop_joints[0]):+.1f}, J2={math.degrees(drop_joints[1]):+.1f}")

    # --- Detect box position ---
    logger.info(f"Waiting for {COLOR_SAMPLES} {color_name} detections...")
    color_listener.clear()
    if not color_listener.wait_for_samples(COLOR_SAMPLES, COLOR_TIMEOUT):
        logger.warn(f"  Only got {color_listener.sample_count()} detections")
        if color_listener.sample_count() == 0:
            logger.error(f"  No {color_name} boxes detected!")
            return False, None

    # Always use clustering to pick ONE specific box — never average
    # all visible boxes of this color (which gives a useless centroid)
    pos = color_listener.get_nearest_new(exclude_positions)

    if pos is None:
        logger.error(f"  No new {color_name} box found (all may be picked already)")
        return False, None

    raw_x, raw_y, raw_z = pos
    obj_x = raw_x + CALIB_OFFSET_X
    obj_y = raw_y + CALIB_OFFSET_Y
    # Always use known surface Z — TF back-projection Z is unreliable
    obj_z = EXPECTED_SURFACE_Z
    logger.info(f"  Detected {color_name} at [{raw_x:.3f}, {raw_y:.3f}, {raw_z:.3f}] "
                f"({color_listener.sample_count()} samples)")
    logger.info(f"  Using known surface Z={obj_z:.3f} (raw Z={raw_z:.3f})")

    if CALIB_OFFSET_X != 0 or CALIB_OFFSET_Y != 0 or CALIB_OFFSET_Z != 0:
        logger.info(f"  After calibration: [{obj_x:.3f}, {obj_y:.3f}, {obj_z:.3f}]")

    # --- Compute pick IK ---
    logger.info("Computing IK for grasp...")
    grasp_joints, grasp_tilt = compute_joints(obj_x, obj_y, obj_z, logger)
    logger.info("Computing IK for hover...")
    hover_joints, hover_tilt = compute_joints(obj_x, obj_y, obj_z + HOVER_EXTRA, logger)

    if grasp_joints is None:
        logger.error("Target is unreachable!")
        return False, None

    # ==========================================================
    # PICK — close gripper, lift, verify visually
    # ==========================================================
    # Gripper joint_6 feedback via direct trajectory is unreliable
    # (always reads ~0.0), so skip feedback checks entirely.
    # Instead: close → lift → go HOME → check if box is still visible.
    pick_success = False

    for attempt in range(1, MAX_PICK_RETRIES + 1):
        logger.info(f"{'='*55}")
        logger.info(f"  PICK ATTEMPT {attempt}/{MAX_PICK_RETRIES}")
        logger.info(f"{'='*55}")

        # STEP 1 : OPEN GRIPPER
        logger.info("STEP 1: Opening gripper...")
        gripper_open(0.5)

        # STEP 2 : HOVER
        if hover_joints:
            logger.info("STEP 2: Hovering above target...")
            moveit2_arm.move_to_configuration(hover_joints)
            moveit2_arm.wait_until_executed()
            time.sleep(0.5)

        # STEP 3 : DESCEND
        logger.info("STEP 3: Descending to grasp...")
        moveit2_arm.move_to_configuration(grasp_joints)
        moveit2_arm.wait_until_executed()
        time.sleep(0.5)

        # STEP 4 : CLOSE GRIPPER  (direct trajectory — no collision check)
        logger.info("STEP 4: Closing gripper...")
        gripper_close(1.0)  # extra wait for close to complete

        # STEP 5 : LIFT
        logger.info("STEP 5: Lifting...")
        if hover_joints:
            moveit2_arm.move_to_configuration(hover_joints)
            moveit2_arm.wait_until_executed()
            time.sleep(0.5)

        # STEP 6 : GO HOME & VERIFY visually
        logger.info("STEP 6: Going HOME to verify pick...")
        moveit2_arm.move_to_configuration(HOME_JOINTS)
        moveit2_arm.wait_until_executed()
        time.sleep(1.0)

        # Check if box is still at the pick location
        color_listener.clear()
        time.sleep(VERIFY_WAIT)
        still_there = color_listener.check_still_present(
            obj_x - CALIB_OFFSET_X, obj_y - CALIB_OFFSET_Y,
            VERIFY_TOLERANCE, 1.5)

        if not still_there:
            logger.info("  Box no longer detected at pick location — PICK SUCCEEDED!")
            pick_success = True
            break
        else:
            logger.warn(f"  Box still detected at pick location — pick may have failed")
            if attempt < MAX_PICK_RETRIES:
                logger.info("  Re-detecting for next attempt...")
                color_listener.clear()
                time.sleep(1.0)
                new_pos = color_listener.get_nearest_new()
                if new_pos:
                    new_x, new_y, new_z = new_pos
                    new_x += CALIB_OFFSET_X
                    new_y += CALIB_OFFSET_Y
                    shift = math.sqrt((new_x - obj_x)**2 + (new_y - obj_y)**2)
                    logger.info(f"  Re-detected at [{new_x:.3f}, {new_y:.3f}] (shift {shift*100:.1f}cm)")
                    obj_x, obj_y = new_x, new_y
                    obj_z = EXPECTED_SURFACE_Z
                    grasp_joints, _ = compute_joints(obj_x, obj_y, obj_z, logger)
                    hover_joints, _ = compute_joints(obj_x, obj_y, obj_z + HOVER_EXTRA, logger)
                    if grasp_joints is None:
                        logger.error("New position unreachable!")
                        break
            continue

    if not pick_success:
        logger.error(f"Pick failed after {MAX_PICK_RETRIES} attempts!")
        return False, None

    # ==========================================================
    # DROP IN BIN  (already at HOME from verification step)
    # ==========================================================
    logger.info(f"STEP 7: Moving to {color_name} bin...")
    moveit2_arm.move_to_configuration(drop_joints)
    moveit2_arm.wait_until_executed()
    time.sleep(0.5)

    logger.info("STEP 8: Dropping...")
    gripper_open(0.6)

    # Return HOME
    logger.info("STEP 9: Returning HOME...")
    moveit2_arm.move_to_configuration(HOME_JOINTS)
    moveit2_arm.wait_until_executed()
    time.sleep(0.5)

    return True, (obj_x, obj_y)


# =============================================================
# MAIN
# =============================================================

def main():
    rclpy.init()
    node = Node("go_to_point")

    # Parameters
    node.declare_parameter("color", "")
    node.declare_parameter("position", [0.0, 0.0, 0.0])
    node.declare_parameter("mode", "")   # "", "sort_one", "sort_all"

    callback_group = ReentrantCallbackGroup()

    moveit2_arm = MoveIt2(
        node=node,
        joint_names=my_robot.joint_names(),
        base_link_name=my_robot.base_link_name(),
        end_effector_name=my_robot.end_effector_name(),
        group_name=my_robot.MOVE_GROUP_ARM,
        callback_group=callback_group,
    )
    # Direct gripper publisher (bypasses MoveIt2 collision checking)
    _init_gripper(node)

    executor = rclpy.executors.MultiThreadedExecutor(5)
    executor.add_node(node)
    executor_thread = Thread(target=executor.spin, daemon=True, args=())
    executor_thread.start()
    node.create_rate(1.0).sleep()

    moveit2_arm.max_velocity = 0.4
    moveit2_arm.max_acceleration = 0.4
    moveit2_arm.allowed_planning_time = 5.0
    moveit2_arm.num_planning_attempts = 10

    HOME_JOINTS = [0.0, 0.0, 0.0, 0.0, 0.0]
    DROP_JOINTS = [-1.65185, 1.51048, -0.32673, -0.0754, 0.22619]  # legacy fallback

    logger = node.get_logger()

    # ---------------------------------------------------------
    # RESOLVE MODE & TARGET
    # ---------------------------------------------------------
    color_param = node.get_parameter("color").get_parameter_value().string_value.strip().lower()
    mode_param = node.get_parameter("mode").get_parameter_value().string_value.strip().lower()

    # Default: if color given but no mode specified, use sort_one
    if not mode_param and color_param and color_param in COLOR_MAP:
        mode_param = "sort_one"

    # =====================================================
    # MODE: sort_one — Pick ONE box, drop in matching bin
    # =====================================================
    if mode_param == "sort_one" and color_param and color_param in COLOR_MAP:
        color_id = COLOR_MAP[color_param]
        color_name = {"R": "RED", "G": "GREEN", "B": "BLUE"}[color_id]

        logger.info("=" * 55)
        logger.info(f"  MODE  : SORT ONE — {color_name}")
        logger.info(f"  Bin   : {color_name} -> joints {BIN_DROP_JOINTS[color_id]}")
        logger.info("=" * 55)

        # Go HOME for clear camera view
        logger.info("Moving to HOME for clear camera view...")
        moveit2_arm.move_to_configuration(HOME_JOINTS)
        moveit2_arm.wait_until_executed()
        time.sleep(1.0)

        color_listener = ColorListener(color_id)
        success, _ = pick_and_place_one(
            node, moveit2_arm, color_listener,
            color_id, color_name, HOME_JOINTS, logger)

        logger.info("=" * 55)
        if success:
            logger.info(f"  SORT ONE COMPLETE — {color_name} box -> {color_name} bin!")
        else:
            logger.info(f"  SORT ONE FAILED — could not pick {color_name} box")
        logger.info("=" * 55)

        color_listener.destroy()
        rclpy.shutdown()
        executor_thread.join()
        exit(0 if success else 1)

    # =====================================================
    # MODE: sort_all — Pick ALL boxes of a color
    # =====================================================
    elif mode_param == "sort_all" and color_param and color_param in COLOR_MAP:
        color_id = COLOR_MAP[color_param]
        color_name = {"R": "RED", "G": "GREEN", "B": "BLUE"}[color_id]
        MAX_BOXES = 4  # we know there are 4 of each color

        logger.info("=" * 55)
        logger.info(f"  MODE  : SORT ALL — {color_name} (up to {MAX_BOXES} boxes)")
        logger.info(f"  Bin   : {color_name} -> joints {BIN_DROP_JOINTS[color_id]}")
        logger.info("=" * 55)

        # Go HOME for clear camera view
        logger.info("Moving to HOME for clear camera view...")
        moveit2_arm.move_to_configuration(HOME_JOINTS)
        moveit2_arm.wait_until_executed()
        time.sleep(1.0)

        color_listener = ColorListener(color_id)
        picked_positions = []
        successes = 0
        failures = 0

        for box_num in range(1, MAX_BOXES + 1):
            logger.info("")
            logger.info("#" * 55)
            logger.info(f"  BOX {box_num}/{MAX_BOXES} — {color_name}")
            logger.info("#" * 55)

            success, pick_xy = pick_and_place_one(
                node, moveit2_arm, color_listener,
                color_id, color_name, HOME_JOINTS, logger,
                exclude_positions=picked_positions)

            if success and pick_xy:
                picked_positions.append(pick_xy)
                successes += 1
                logger.info(f"  Box {box_num} sorted! ({successes}/{box_num})")
            else:
                failures += 1
                logger.warn(f"  Box {box_num} failed! ({failures} failures)")
                if failures >= 2:
                    logger.error("  Too many failures — stopping.")
                    break

            # Wait before next box
            if box_num < MAX_BOXES:
                logger.info("  Preparing for next box...")
                time.sleep(1.0)

        logger.info("")
        logger.info("=" * 55)
        logger.info(f"  SORT ALL COMPLETE — {color_name}")
        logger.info(f"  Sorted: {successes}/{successes + failures} boxes")
        logger.info("=" * 55)

        color_listener.destroy()
        rclpy.shutdown()
        executor_thread.join()
        exit(0 if successes > 0 else 1)

    # =====================================================
    # MODE: sort_all_colors — Sort ALL boxes of ALL colors
    # =====================================================
    elif mode_param == "sort_all_colors":
        MAX_BOXES = 4  # 4 boxes per color
        COLORS = [("R", "RED"), ("G", "GREEN"), ("B", "BLUE")]

        logger.info("=" * 55)
        logger.info(f"  MODE  : SORT ALL COLORS (up to {MAX_BOXES * 3} boxes)")
        for cid, cname in COLORS:
            logger.info(f"  Bin   : {cname} -> joints {BIN_DROP_JOINTS[cid]}")
        logger.info("=" * 55)

        # Go HOME for clear camera view
        logger.info("Moving to HOME for clear camera view...")
        moveit2_arm.move_to_configuration(HOME_JOINTS)
        moveit2_arm.wait_until_executed()
        time.sleep(1.0)

        total_successes = 0
        total_failures = 0

        for color_id, color_name in COLORS:
            logger.info("")
            logger.info("*" * 55)
            logger.info(f"  COLOR : {color_name}")
            logger.info("*" * 55)

            color_listener = ColorListener(color_id)
            picked_positions = []
            color_successes = 0
            color_failures = 0

            for box_num in range(1, MAX_BOXES + 1):
                logger.info("")
                logger.info("#" * 55)
                logger.info(f"  BOX {box_num}/{MAX_BOXES} — {color_name}")
                logger.info("#" * 55)

                success, pick_xy = pick_and_place_one(
                    node, moveit2_arm, color_listener,
                    color_id, color_name, HOME_JOINTS, logger,
                    exclude_positions=picked_positions)

                if success and pick_xy:
                    picked_positions.append(pick_xy)
                    color_successes += 1
                    logger.info(f"  Box {box_num} sorted! ({color_successes}/{box_num})")
                else:
                    color_failures += 1
                    logger.warn(f"  Box {box_num} failed! ({color_failures} failures)")
                    if color_failures >= 2:
                        logger.error(f"  Too many {color_name} failures — moving to next color.")
                        break

                # Wait before next box
                if box_num < MAX_BOXES:
                    logger.info("  Preparing for next box...")
                    time.sleep(1.0)

            total_successes += color_successes
            total_failures += color_failures
            color_listener.destroy()
            logger.info(f"  {color_name}: {color_successes}/{color_successes + color_failures} sorted")

        logger.info("")
        logger.info("=" * 55)
        logger.info(f"  SORT ALL COLORS COMPLETE")
        logger.info(f"  Total sorted: {total_successes}/{total_successes + total_failures} boxes")
        logger.info("=" * 55)

        rclpy.shutdown()
        executor_thread.join()
        exit(0 if total_successes > 0 else 1)

    elif color_param:
        logger.error(f"Unknown color '{color_param}'. Use: red, green, blue")
        rclpy.shutdown()
        executor_thread.join()
        exit(1)
    else:
        # Coordinate mode (legacy)
        pos = node.get_parameter("position").get_parameter_value().double_array_value
        if len(pos) < 3 or (pos[0] == 0.0 and pos[1] == 0.0 and pos[2] == 0.0):
            logger.error(
                "No target specified! Use:\n"
                "  ros2 run pymoveit2 go_to_point.py --ros-args -p color:=\"red\" -p mode:=\"sort_one\"\n"
                "  ros2 run pymoveit2 go_to_point.py --ros-args -p color:=\"red\" -p mode:=\"sort_all\"\n"
                "  ros2 run pymoveit2 go_to_point.py --ros-args -p mode:=\"sort_all_colors\"\n"
                "  ros2 run pymoveit2 go_to_point.py --ros-args -p color:=\"red\"\n"
                "  ros2 run pymoveit2 go_to_point.py --ros-args -p position:=\"[x, y, z]\"")
            rclpy.shutdown()
            executor_thread.join()
            exit(1)
        obj_x, obj_y, obj_z = pos[0], pos[1], pos[2]

        logger.info("=" * 55)
        logger.info(f"  MODE  : COORDINATE PICK")
        logger.info(f"  Target: [{obj_x:.3f}, {obj_y:.3f}, {obj_z:.3f}]")
        logger.info("=" * 55)

        grasp_joints, _ = compute_joints(obj_x, obj_y, obj_z, logger)
        hover_joints, _ = compute_joints(obj_x, obj_y, obj_z + HOVER_EXTRA, logger)

        if grasp_joints is None:
            logger.error("Target is unreachable!")
            rclpy.shutdown()
            executor_thread.join()
            exit(1)

        gripper_open(0.5)

        if hover_joints:
            moveit2_arm.move_to_configuration(hover_joints)
            moveit2_arm.wait_until_executed()
            time.sleep(0.5)

        moveit2_arm.move_to_configuration(grasp_joints)
        moveit2_arm.wait_until_executed()
        time.sleep(0.5)

        gripper_close(0.8)

        if hover_joints:
            moveit2_arm.move_to_configuration(hover_joints)
            moveit2_arm.wait_until_executed()
            time.sleep(0.5)

        moveit2_arm.move_to_configuration(DROP_JOINTS)
        moveit2_arm.wait_until_executed()
        time.sleep(0.5)

        gripper_open(0.6)

        moveit2_arm.move_to_configuration(HOME_JOINTS)
        moveit2_arm.wait_until_executed()

        logger.info("  COMPLETE!")
        rclpy.shutdown()
        executor_thread.join()
        exit(0)


if __name__ == "__main__":
    main()
