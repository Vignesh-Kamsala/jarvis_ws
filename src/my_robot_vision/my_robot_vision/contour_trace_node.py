#!/usr/bin/env python3
"""
contour_trace_node.py — ROS2 node for tracing contour shapes with a pen on
the robotic arm, using MoveIt2 for smooth trajectory execution and RViz
for visualisation.

Pen extends 3 cm below the gripper tip.  Gripper stays CLOSED at all times.

Workflow:
  1. Camera captures object contour (SAM segmentation).
  2. Contour placed in robot workspace at user-specified (place_x, place_y).
  3. Numerical IK solves joint angles for every waypoint.
  4. A single JointTrajectory is built (time-stamped) for all waypoints.
  5. RViz Marker published to preview the path.
  6. Trajectory executed through MoveIt2 → hardware node.
  7. Gripper kept closed, arm returns home at the end.

Launch (after real_robot.launch.py is running):
  ros2 run my_robot_vision contour_trace_node --ros-args \
      -p click:=true -p num_points:=25 -p draw_z:=0.05 \
      -p place_x:=0.25 -p place_y:=0.0 -p scale:=1.0 \
      -p speed:=0.4 -p simulate:=false
"""

import math
import os
import sys
import threading
import time

# Suppress Qt font warnings from OpenCV's Qt backend
os.environ.setdefault("QT_QPA_FONTDIR", "/usr/share/fonts")

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSDurabilityPolicy
from rclpy.action import ActionClient

from builtin_interfaces.msg import Duration
from sensor_msgs.msg import JointState, Image, CameraInfo
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from visualization_msgs.msg import Marker, MarkerArray
from geometry_msgs.msg import Point, Pose, PoseArray
from std_msgs.msg import ColorRGBA, Header
from std_srvs.srv import Trigger
from control_msgs.action import FollowJointTrajectory
from moveit_msgs.msg import DisplayTrajectory, RobotTrajectory, RobotState
from moveit_msgs.msg import CollisionObject, PlanningScene
from shape_msgs.msg import SolidPrimitive

from pymoveit2 import MoveIt2
from pymoveit2.robots import my_robot

sys.path.append("/home/smal/Pictures/robotic-hand")
try:
    from vision.kinematics_interpolator import KinematicsInterpolator
    kin_interp = KinematicsInterpolator()
except ImportError as e:
    print(f"Warning: could not load KinematicsInterpolator: {e}")
    kin_interp = None


# ═══════════════════════════════════════════════════════════════════════════════
# CONSTANTS  (mirrored from yolo_pick_node.py for consistent IK)
# ═══════════════════════════════════════════════════════════════════════════════

ARM_JOINT_NAMES = my_robot.joint_names()       # [joint_1 … joint_5]
GRIPPER_JOINTS = my_robot.gripper_joint_names()  # [joint_6]
ARM_BASE_LINK = my_robot.base_link_name()      # ground_link
ARM_EE_LINK = my_robot.end_effector_name()     # wrist_pitch_link
ARM_GROUP = "arm"
GRIPPER_CLOSE_RAD = 0.0   # MoveIt joint_6 = 0.0 → closed

PEN_EXTENSION_M = 0.03    # pen sticks out 3 cm below gripper tip
GRIPPER_OFFSET = 0.15     # wrist_pitch -> jaw tip (PHYSICAL: 15cm)
TOTAL_TIP_OFFSET = GRIPPER_OFFSET + PEN_EXTENSION_M


# ── Arm geometry (PHYSICAL measurements) ──────────────────────────────────
J1_X, J1_Y, J1_Z = 0.06284, -0.14312, 0.1598
J2_DX, J2_DY, J2_DZ = -0.0206, 0.00492, 0.09216
J3_DX, J3_DY, J3_DZ = 0.0, 0.0, 0.15
J4_DX, J4_DY, J4_DZ = 0.0, 0.028, 0.05
J5_DX, J5_DY, J5_DZ = -0.004, 0.02, 0.065
TIP_DX, TIP_DY, TIP_DZ = 0.0, 0.0, 0.145

TABLE_TOP_Z = 0.0553
SAFE_Z_CLEARANCE = 0.12                          # 12 cm clearance above table
SAFE_DRAW_Z = TABLE_TOP_Z + SAFE_Z_CLEARANCE     # 0.1753 m — minimum draw height
ARM_LINK_MIN_Z = TABLE_TOP_Z + 0.02
MIN_Z_SAFE = SAFE_DRAW_Z                          # IK never goes below safe height

A1     = 0.15        # shoulder -> elbow (PHYSICAL: 15cm)
A2     = 0.05        # elbow -> wrist_roll (PHYSICAL: 5cm)
A3     = 0.065       # wrist_roll -> wrist_pitch (PHYSICAL: 6.5cm)
LINK2  = A2 + A3     # Combined second link = 0.115 m (PHYSICAL: 11.5cm)
MAX_REACH = A1 + LINK2                           # 0.265 m
SHOULDER_Z = J1_Z + J2_DZ                        # ~0.252 m

# IK-specific joint limits — wider than physical measurements because
# the URDF arm link lengths don't perfectly match the physical robot.
# The URDF/MoveIt configs keep the strict physical limits for planning safety.
JOINT_LIMITS = {
    "joint_1": (-0.950, 0.800),
    "joint_2": (-1.945, 1.967),
    "joint_3": (-1.461, 1.300),   # allow some folding but not enough to hit base
    "joint_4": (-0.992, 1.890),
    "joint_5": (-1.400, 1.800),   # relaxed from 1.126 (pen-down orientation needs it)
}

# Comfortable home configuration (joints in radians)
HOME_JOINTS = [0.0, 0.0, 0.0, 0.0, 0.0]

# ── Calibrated corner joint values (from manual slider positioning) ────────
# Order matches SAM corner indices (0→1→2→3 traces the rectangle perimeter).
CALIB_CORNER_JOINTS = [
    [0.369, 1.203, 0.251, 0.0, 1.178],  # Corner 0: top-right
    [0.071, 1.147, 0.323, 0.0, 1.178],  # Corner 1: top-left
    [0.055, 0.681, 0.824, 0.0, 1.178],  # Corner 2: bottom-left
    [0.558, 0.793, 0.729, 0.0, 1.155],  # Corner 3: bottom-right
]
# Edge midpoints (from manual slider positioning at centre of each edge).
# Order: mid of C0→C1, C1→C2, C2→C3, C3→C0
CALIB_MIDPOINT_JOINTS = [
    [0.220, 1.138, 0.323, 0.0, 1.178],  # Mid 0→1: top edge
    [0.055, 0.886, 0.585, 0.0, 1.178],  # Mid 1→2: left edge
    [0.408, 0.727, 0.783, 0.0, 1.155],  # Mid 2→3: bottom edge
    [0.401, 0.923, 0.550, 0.0, 1.155],  # Mid 3→0: right edge
]
# Start/stop position: robot goes here before and after tracing
CALIB_START_JOINTS = [0.306, 1.231, 0.245, 0.0, 1.178]

# Reference camera-detected corners (robot-frame XYZ in metres) when
# calibration was performed.  Used to compute deltas when the object moves.
# These come from the SAM detection log during calibration.
CALIB_REF_CORNERS = [
    (0.324, -0.077, 0.434),  # Corner 0: top-right
    (0.324, -0.006, 0.421),  # Corner 1: top-left
    (0.253, -0.006, 0.419),  # Corner 2: bottom-left
    (0.250, -0.077, 0.433),  # Corner 3: bottom-right
]

# Time per waypoint — controls drawing speed
DEFAULT_TIME_PER_WAYPOINT = 0.5  # seconds between waypoints in the trajectory

# Minimum trajectory segment time to guarantee servo has time to move
MIN_SEGMENT_TIME = 0.15  # seconds — fast enough for smooth continuous motion


# ═══════════════════════════════════════════════════════════════════════════════
# FORWARD / INVERSE KINEMATICS  (same DH-chain as yolo_pick_node)
# ═══════════════════════════════════════════════════════════════════════════════

def _tx(x, y, z):
    return np.array([[1, 0, 0, x], [0, 1, 0, y], [0, 0, 1, z], [0, 0, 0, 1]], dtype=np.float64)

def _rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float64)

def _ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s, 0], [0, 1, 0, 0], [-s, 0, c, 0], [0, 0, 0, 1]], dtype=np.float64)

def _fk_tip(j1, j2, j3, j4, j5):
    T = np.eye(4, dtype=np.float64)
    T = T @ _tx(J1_X, J1_Y, J1_Z) @ _rz(j1)
    T = T @ _tx(J2_DX, J2_DY, J2_DZ) @ _ry(j2)
    T = T @ _tx(J3_DX, J3_DY, J3_DZ) @ _ry(j3)
    T = T @ _tx(J4_DX, J4_DY, J4_DZ) @ _rz(j4)
    T = T @ _tx(J5_DX, J5_DY, J5_DZ) @ _ry(j5)
    T = T @ _tx(TIP_DX, TIP_DY, TIP_DZ)
    return T[0:3, 3]

def _fk_jacobian(joints, eps=1e-5):
    """Numerical 3x5 Jacobian: d(tip XYZ) / d(joint angles)."""
    p0 = _fk_tip(*joints)
    J = np.zeros((3, 5))
    for i in range(5):
        jp = list(joints)
        jp[i] += eps
        J[:, i] = (_fk_tip(*jp) - p0) / eps
    return J


def _adjust_joints_for_delta(base_joints, delta_xyz, n_iters=5):
    """Nudge *base_joints* so the tip moves by *delta_xyz* (metres).

    Uses iterative Jacobian pseudo-inverse.  The FK model may be wrong in
    absolute terms, but its Jacobian captures local sensitivity accurately,
    so small Cartesian deltas (± a few cm) translate to correct joint deltas.
    """
    joints = list(base_joints)
    remaining = np.array(delta_xyz, dtype=np.float64)
    for _ in range(n_iters):
        if np.linalg.norm(remaining) < 1e-6:
            break
        J = _fk_jacobian(joints)
        dj = np.linalg.lstsq(J, remaining, rcond=None)[0]
        joints = [joints[k] + float(dj[k]) for k in range(5)]
        # Recompute remaining: desired tip = fk(base) + delta, actual = fk(new)
        actual_delta = _fk_tip(*joints) - _fk_tip(*base_joints)
        remaining = np.array(delta_xyz) - actual_delta
    return joints

def _fk_wrist_roll_z(j1, j2, j3):
    T = np.eye(4, dtype=np.float64)
    T = T @ _tx(J1_X, J1_Y, J1_Z) @ _rz(j1)
    T = T @ _tx(J2_DX, J2_DY, J2_DZ) @ _ry(j2)
    T = T @ _tx(J3_DX, J3_DY, J3_DZ) @ _ry(j3)
    T = T @ _tx(J4_DX, J4_DY, J4_DZ)
    return float(T[2, 3])

def _clip_joint(name, val):
    lo, hi = JOINT_LIMITS[name]
    return max(lo, min(hi, val))

def _solve_2link(R2, Z2):
    """Solve 2-link IK (A1, LINK2) for wrist_pitch at (R2, Z2). Returns (j2, j3) or None."""
    d_sq = R2 * R2 + Z2 * Z2
    cos_j3 = (d_sq - A1 * A1 - LINK2 * LINK2) / (2.0 * A1 * LINK2)
    if abs(cos_j3) > 1.0:
        return None
    cos_j3 = max(-1.0, min(1.0, cos_j3))

    # We want the elbow to bend UP (positive j3), similar to the 30/40 deg posture
    j3_up = math.acos(cos_j3)
    k1 = A1 + LINK2 * math.cos(j3_up)
    k2 = LINK2 * math.sin(j3_up)
    j2_up = math.atan2(R2, Z2) - math.atan2(k2, k1)
    
    if -3.14159 <= j2_up <= 3.14159 and -3.14159 <= j3_up <= 3.14159:
        return j2_up, j3_up

    # Fallback to elbow down
    j3_down = -math.acos(cos_j3)
    k1 = A1 + LINK2 * math.cos(j3_down)
    k2 = LINK2 * math.sin(j3_down)
    j2_down = math.atan2(R2, Z2) - math.atan2(k2, k1)
    
    if -3.14159 <= j2_down <= 3.14159 and -3.14159 <= j3_down <= 3.14159:
        return j2_down, j3_down

    return None

def compute_joints(fx, fy, fz, roll=0.0, max_err=0.05, logger=None):
    """Return [j1..j5] to place PEN TIP at (fx,fy,fz) pointing horizontally front."""
    fz = max(fz, MIN_Z_SAFE)
    j4 = _clip_joint("joint_4", math.radians(roll))
    
    # --- 1. Try ML Interpolator (if user trained it for ground pointing!) ---
    if kin_interp is not None and kin_interp.is_ready:
        j = kin_interp.get_joints(fx, fy, fz, roll=roll)
        if j is not None:
            if logger:
                logger.info(f"  [IK-ML] Used Custom Trained IK for target ({fx:.3f}, {fy:.3f}, {fz:.3f})m")
            return j

    # --- 2. Fall back to analytical IK ---
    
    # ── J1 from XY
    # J1 origin X/Y offset
    j1_dx = fx - J1_X
    j1_dy = fy - J1_Y
    # -J1 because joint 1 rotates -1 around Z according to URDF limits
    j1 = -math.atan2(j1_dy, j1_dx)
    
    # Planar distance to target from shoulder
    R_target = math.sqrt(j1_dx**2 + j1_dy**2)
    
    # Target wrist pitch horizontally forward (approx parallel to table, pointing out)
    # Forward horizontal means the tip is TOTAL_TIP_OFFSET strictly in +R (forward) from the wrist pitch joint.
    # Therefore, wrist pitch is AT (R_target - TOTAL_TIP_OFFSET, Z = fz)
    R_wp = R_target - TOTAL_TIP_OFFSET
    Z_wp = fz
    Zrel = Z_wp - SHOULDER_Z
    d = math.sqrt(R_wp * R_wp + Zrel * Zrel)

    if d > MAX_REACH:
        if logger: logger.error(f"  IK UNREACHABLE: reach {d:.3f} > {MAX_REACH:.3f} for target Z={fz:.3f}")
        return None

    sol = _solve_2link(R_wp, Zrel)
    if sol is None:
        if logger: logger.error(f"  IK UNREACHABLE: 2-link failed for target R={R_wp:.3f}, Zrel={Zrel:.3f}")
        return None
        
    j2, j3 = sol
    
    # For horizontal front, we want the wrist to point forward.
    # j2+j3 is the tilt of the forearm from vertical.
    # To point horizontal (pi/2 from vertical), j5 = (math.pi / 2.0) - (j2 + j3)
    j5 = (math.pi / 2.0) - (j2 + j3)
    
    # For pen drawing we also need to avoid self collisions and stay in limits
    j5 = _clip_joint("joint_5", j5)

    wrist_z = _fk_wrist_roll_z(j1, j2, j3)
    if wrist_z < ARM_LINK_MIN_Z:
        if logger:
            logger.info(f"  IK note: wrist low ({wrist_z:.3f} m) — accepting anyway")
            
    return [float(j1), float(j2), float(j3), float(j4), float(j5)]


def compute_joints_pen_down(fx, fy, fz, roll=0.0, logger=None, seed=None, locked_j5=None):
    """Numerical 3-DOF IK with FIXED j5 from physical calibration.

    Parameters:
      seed: optional [j1..j5] from a nearby solved point (speeds convergence)
      locked_j5: if provided, ONLY use this j5 value (no candidates sweep) for Z consistency
    """
    fz = max(fz, SAFE_DRAW_Z)
    j4 = _clip_joint("joint_4", math.radians(roll))
    target = np.array([fx, fy, fz])

    # --- 1. Try ML Interpolator first ---
    if kin_interp is not None and kin_interp.is_ready:
        j = kin_interp.get_joints(fx, fy, fz, roll=roll)
        if j is not None:
            if logger:
                logger.info(f"  [IK-ML] Pen-down: used trained IK for ({fx:.3f}, {fy:.3f}, {fz:.3f})m")
            return j

    # --- 2. Numerical IK (3-DOF: j1, j2, j3) with FIXED j5 ---
    # j5 = 1.1233 rad from physical calibration (both manual corners used this)
    CALIBRATED_J5 = 1.1233

    j1_dx = fx - J1_X
    j1_dy = fy - J1_Y
    j1_guess = -math.atan2(j1_dy, j1_dx)

    best_j = None
    best_err = float('inf')

    j1_lo, j1_hi = JOINT_LIMITS["joint_1"]
    j2_lo, j2_hi = JOINT_LIMITS["joint_2"]
    j3_lo, j3_hi = JOINT_LIMITS["joint_3"]

    j1_seeds = [j1_guess + d for d in [0.0, 0.15, -0.15, 0.3, -0.3, 0.45, -0.45]]
    if seed is not None:
        j1_seeds = [seed[0]] + j1_seeds

    # Bias j23 seeds toward manual-like configurations (j3 > j2)
    j23_seeds = [(0.5, 0.8), (0.6, 0.7), (0.4, 0.9), (0.55, 0.85),
                 (0.3, 1.0), (0.7, 0.6), (0.8, 0.5)]
    if seed is not None:
        j23_seeds = [(seed[1], seed[2])] + j23_seeds

    # If locked_j5 is specified, only use that value for Z consistency
    if locked_j5 is not None:
        j5_candidates = [locked_j5]
    else:
        j5_candidates = [CALIBRATED_J5, 1.10, 1.15, 1.08, 1.17, 1.05, 1.20, 1.00, 1.25]

    for j5 in j5_candidates:
        for j1_init in j1_seeds:
            for j2_init, j3_init in j23_seeds:
                j1, j2, j3 = j1_init, j2_init, j3_init

                for iteration in range(200):
                    tip = _fk_tip(j1, j2, j3, j4, j5)
                    error = target - tip
                    err_norm = np.linalg.norm(error)

                    if err_norm < best_err:
                        ok = (j1_lo - 0.01 <= j1 <= j1_hi + 0.01 and
                              j2_lo - 0.01 <= j2 <= j2_hi + 0.01 and
                              j3_lo - 0.01 <= j3 <= j3_hi + 0.01)
                        if ok:
                            best_err = err_norm
                            best_j = [float(j1), float(j2), float(j3), float(j4), float(j5)]

                    if err_norm < 0.001:  # 1mm
                        break

                    # 3×3 Numerical Jacobian: d(tip)/d(j1, j2, j3)
                    delta = 0.0005
                    tip_p1 = _fk_tip(j1 + delta, j2, j3, j4, j5)
                    tip_p2 = _fk_tip(j1, j2 + delta, j3, j4, j5)
                    tip_p3 = _fk_tip(j1, j2, j3 + delta, j4, j5)

                    J = np.column_stack([
                        (tip_p1 - tip) / delta,
                        (tip_p2 - tip) / delta,
                        (tip_p3 - tip) / delta
                    ])

                    # Damped least squares (Levenberg-Marquardt)
                    lam = 0.005
                    try:
                        step = J.T @ np.linalg.solve(J @ J.T + lam * np.eye(3), error)
                    except np.linalg.LinAlgError:
                        break

                    alpha = 0.6
                    j1 = max(j1_lo, min(j1_hi, j1 + step[0] * alpha))
                    j2 = max(j2_lo, min(j2_hi, j2 + step[1] * alpha))
                    j3 = max(j3_lo, min(j3_hi, j3 + step[2] * alpha))

                if best_err < 0.001:
                    break
            if best_err < 0.001:
                break
        if best_err < 0.001:
            break

    if best_j is not None and logger:
        tip_v = _fk_tip(*best_j)
        logger.info(f"  [IK-FixedJ5] err={best_err*100:.2f}cm j5={best_j[4]:.4f} "
                    f"j=[{', '.join(f'{v:.3f}' for v in best_j)}] "
                    f"tip=({tip_v[0]*100:.1f},{tip_v[1]*100:.1f},{tip_v[2]*100:.1f})cm")
    elif best_j is None and logger:
        logger.error(f"  IK PEN-DOWN UNREACHABLE for ({fx:.3f}, {fy:.3f}, {fz:.3f})")

    return best_j


# ═══════════════════════════════════════════════════════════════════════════════
# WRAPPER CLASSES — mimic pyrealsense2 interfaces for xyz_extractor / box_detector
# so we can feed numpy arrays from ROS topics instead of a live RS pipeline.
# ═══════════════════════════════════════════════════════════════════════════════

class DepthFrameWrapper:
    """Wraps a numpy depth array (float32, metres) to match the pyrealsense2
    depth-frame API used by box_detector._depth_mask and xyz_extractor."""

    def __init__(self, depth_metres: np.ndarray, depth_scale: float = 0.001):
        # Store depth in metres (float32, H×W)
        self._depth_m = depth_metres.astype(np.float32)
        self._depth_scale = depth_scale
        # _depth_mask calls get_data()*get_units(); store raw uint16 equivalent
        self._raw = (self._depth_m / self._depth_scale).astype(np.uint16)

    def get_data(self):
        return self._raw

    def get_units(self):
        return self._depth_scale

    def get_distance(self, x, y):
        h, w = self._depth_m.shape
        xi, yi = int(round(x)), int(round(y))
        if 0 <= xi < w and 0 <= yi < h:
            return float(self._depth_m[yi, xi])
        return 0.0

    def get_height(self):
        return self._depth_m.shape[0]

    def get_width(self):
        return self._depth_m.shape[1]


class IntrinsicsWrapper:
    """Creates a pyrealsense2-compatible intrinsics object from CameraInfo K-matrix.
    Falls back to a pure-Python deprojection if pyrealsense2 is not importable."""

    def __init__(self, fx, fy, ppx, ppy, width=640, height=480):
        self.fx = fx
        self.fy = fy
        self.ppx = ppx
        self.ppy = ppy
        self.width = width
        self.height = height
        self.coeffs = [0.0, 0.0, 0.0, 0.0, 0.0]
        self._rs_intr = None
        try:
            import pyrealsense2 as rs
            intr = rs.intrinsics()
            intr.width = width
            intr.height = height
            intr.fx = fx
            intr.fy = fy
            intr.ppx = ppx
            intr.ppy = ppy
            intr.model = rs.distortion.none
            intr.coeffs = [0.0, 0.0, 0.0, 0.0, 0.0]
            self._rs_intr = intr
        except Exception:
            pass

    def get_rs_intrinsics(self):
        """Return real pyrealsense2.intrinsics if available, else self."""
        return self._rs_intr if self._rs_intr is not None else self

    @staticmethod
    def deproject(intrinsics, pixel, depth):
        """Pure-Python equivalent of rs2_deproject_pixel_to_point."""
        x = (pixel[0] - intrinsics.ppx) / intrinsics.fx * depth
        y = (pixel[1] - intrinsics.ppy) / intrinsics.fy * depth
        z = depth
        return [x, y, z]


def _ensure_vision_path():
    """Add contour_plot_vison to sys.path (once) and return the directory."""
    candidates = [
        "/home/smal/Pictures/robotic-hand/jarvis_ws/contour_plot_vison",
        os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     "..", "..", "..", "..", "contour_plot_vison"),
        os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     "..", "..", "..", "..", "..", "contour_plot_vison"),
    ]
    for c in candidates:
        c = os.path.normpath(c)
        if os.path.isdir(c):
            if c not in sys.path:
                sys.path.insert(0, c)
            return c
    raise FileNotFoundError(
        f"Cannot find contour_plot_vison directory. Searched: {candidates}")


# ═══════════════════════════════════════════════════════════════════════════════
# CONTOUR PLACEMENT + INTERPOLATION  (same logic as contour_tracer.py)
# ═══════════════════════════════════════════════════════════════════════════════

def place_contour_in_robot_frame(points_cam, place_x, place_y, scale=1.0):
    """Map camera XY shape → robot (X,Y) centred at (place_x, place_y)."""
    pts = np.array(points_cam)
    cx, cy = pts[:, 0].mean(), pts[:, 1].mean()
    dx, dy = pts[:, 0] - cx, pts[:, 1] - cy
    robot_dx, robot_dy = -dy * scale, -dx * scale
    return [(float(place_x + rdx), float(place_y + rdy), 0.0)
            for rdx, rdy in zip(robot_dx, robot_dy)]


def interpolate_between(p1_joints, p2_joints, p1_xyz, p2_xyz, draw_z, max_gap_cm=1.0, locked_j5=None):
    """Interpolate between two calibrated waypoints.

    For tracing edges (XY gap > threshold): uses Jacobian correction
    from the **nearest endpoint** so the arm follows a straight line in
    PHYSICAL (camera-XYZ) space.  The FK model's Jacobian matches real
    physical sensitivity, so making FK-delta equal the desired physical
    delta produces physically straight segments.

    For positioning moves (same XY, different joints): pure joint LERP.
    """
    gap = math.hypot(p2_xyz[0] - p1_xyz[0], p2_xyz[1] - p1_xyz[1]) * 100
    joint_gap = max(abs(p2_joints[j] - p1_joints[j]) for j in range(5))
    use_correction = gap > max_gap_cm  # True for tracing edges
    if gap <= max_gap_cm and joint_gap > 0.05:
        gap = math.degrees(joint_gap)
    if gap <= max_gap_cm:
        return []
    n_steps = int(math.ceil(gap / max_gap_cm))

    interps = []
    for step in range(1, n_steps):
        t = step / n_steps
        lerped = [p1_joints[j] + t * (p2_joints[j] - p1_joints[j]) for j in range(5)]

        if use_correction:
            # Target: straight line in PHYSICAL space (camera XYZ)
            desired_xyz = np.array([
                p1_xyz[0] + t * (p2_xyz[0] - p1_xyz[0]),
                p1_xyz[1] + t * (p2_xyz[1] - p1_xyz[1]),
                p1_xyz[2] + t * (p2_xyz[2] - p1_xyz[2]),
            ])

            # Choose nearest endpoint as anchor (smaller delta = better accuracy)
            if t <= 0.5:
                anchor_joints, anchor_xyz = p1_joints, np.array(p1_xyz)
            else:
                anchor_joints, anchor_xyz = p2_joints, np.array(p2_xyz)

            delta = desired_xyz - anchor_xyz  # physical displacement wanted

            # Iterative Jacobian correction: make FK-delta match physical delta.
            # Because FK Jacobian ≈ physical Jacobian, the real tip moves by
            # the same amount.  5 iters for <0.001 cm accuracy.
            joints = list(anchor_joints)
            fk_anchor = _fk_tip(*anchor_joints)
            remaining = delta.copy()
            for _ in range(5):
                if np.linalg.norm(remaining) < 1e-6:
                    break
                J = _fk_jacobian(joints)
                dj = np.linalg.lstsq(J, remaining, rcond=None)[0]
                joints = [joints[k] + float(dj[k]) for k in range(5)]
                actual_fk_delta = _fk_tip(*joints) - fk_anchor
                remaining = delta - actual_fk_delta

            # Wrist roll must stay at zero (pen orientation)
            joints[3] = 0.0
            lerped = joints

        ix = p1_xyz[0] + t * (p2_xyz[0] - p1_xyz[0])
        iy = p1_xyz[1] + t * (p2_xyz[1] - p1_xyz[1])
        interps.append({"joints": lerped, "xyz": (ix, iy, draw_z)})
    return interps


# ═══════════════════════════════════════════════════════════════════════════════
# ROS2 NODE
# ═══════════════════════════════════════════════════════════════════════════════

class ContourTraceNode(Node):
    def __init__(self):
        super().__init__("contour_trace_node")
        self.get_logger().info("Contour Trace Node starting...")

        # ── Parameters ────────────────────────────────────────────
        self.declare_parameter("click", False)
        self.declare_parameter("num_points", 25)
        self.declare_parameter("draw_z", SAFE_DRAW_Z)  # default: table + 10cm
        self.declare_parameter("place_x", 0.25)
        self.declare_parameter("place_y", 0.0)
        self.declare_parameter("scale", 1.0)
        self.declare_parameter("speed", 0.4)
        self.declare_parameter("max_gap_cm", 1.0)
        self.declare_parameter("ground_depth", 0.70)
        self.declare_parameter("simulate", False)
        self.declare_parameter("physical_z_offset", 0.12)  # 12cm extra height for physical robot
        self.declare_parameter("use_external_corners", True)
        self.declare_parameter("edge_index", 0)  # which edge: 0=corner0→1, 1=1→2, 2=2→3, 3=3→0

        # ── External corner waypoints from /contour_corners ────────
        self._external_corners = None  # list of (x,y,z) in robot frame metres
        self._corners_lock = threading.Lock()
        self.create_subscription(
            PoseArray, "/contour_corners",
            self._corners_cb, 10)

        # ── Camera state (from ROS topics) ────────────────────────
        self._color_img = None
        self._depth_img = None   # float32, metres
        self._cam_intrinsics = None  # IntrinsicsWrapper
        self._cam_lock = threading.Lock()

        # ── Joint state tracking (Fix 1) ─────────────────────────
        self._current_joints = None  # latest [j1..j5] from /joint_states
        self._joint_lock = threading.Lock()
        self.create_subscription(
            JointState, "/joint_states",
            self._joint_state_cb, 10)

        # ── SAM detector (lazy init) ─────────────────────────────
        self._sam = None
        self._user_quit = False

        # ── Camera subscriptions ──────────────────────────────────
        qos_cam = QoSProfile(depth=1,
                             reliability=QoSReliabilityPolicy.RELIABLE,
                             durability=QoSDurabilityPolicy.VOLATILE)
        CAM = "/camera/realsense2_camera"

        self.create_subscription(
            CameraInfo, f"{CAM}/color/camera_info",
            self._info_cb, qos_cam)
        self.create_subscription(
            Image, f"{CAM}/color/image_raw",
            self._color_cb, qos_cam)
        self.create_subscription(
            Image, f"{CAM}/aligned_depth_to_color/image_raw",
            self._depth_cb, qos_cam)

        # ── MoveIt2 setup (separate node to avoid executor conflict) ──
        self._moveit_node = Node("contour_moveit")
        moveit_cb = ReentrantCallbackGroup()

        self._arm = MoveIt2(
            node=self._moveit_node,
            joint_names=ARM_JOINT_NAMES,
            base_link_name=ARM_BASE_LINK,
            end_effector_name=ARM_EE_LINK,
            group_name=ARM_GROUP,
            callback_group=moveit_cb,
        )
        self._grip = MoveIt2(
            node=self._moveit_node,
            joint_names=GRIPPER_JOINTS,
            base_link_name=ARM_BASE_LINK,
            end_effector_name=ARM_EE_LINK,
            group_name="gripper",
            callback_group=moveit_cb,
        )

        # Spin MoveIt2 node in background thread
        self._moveit_exec = MultiThreadedExecutor(num_threads=2)
        self._moveit_exec.add_node(self._moveit_node)

        def _spin():
            while rclpy.ok():
                try:
                    self._moveit_exec.spin_once(timeout_sec=0.1)
                except Exception:
                    pass

        self._spin_thread = threading.Thread(target=_spin, daemon=True)
        self._spin_thread.start()
        time.sleep(1.0)  # let action clients connect

        # Configure arm planner — moderate speed for precise tracing
        self._arm.max_velocity = 0.3
        self._arm.max_acceleration = 0.25
        self._arm.allowed_planning_time = 5.0
        self._arm.num_planning_attempts = 10

        self._grip.max_velocity = 0.4

        # ── Trajectory action client (for smooth execution) ──────
        self._traj_client = ActionClient(
            self, FollowJointTrajectory, "/arm_controller/follow_joint_trajectory")

        # ── Marker publisher for RViz path visualisation ──────────
        self._marker_pub = self.create_publisher(
            MarkerArray, "/contour_trace_markers", 10)

        # ── DisplayTrajectory publisher for RViz MotionPlanning display (Fix 7) ──
        self._display_traj_pub = self.create_publisher(
            DisplayTrajectory, "/display_planned_path", 10)

        # ── PlanningScene publisher for table collision object ─────
        self._planning_scene_pub = self._moveit_node.create_publisher(
            PlanningScene, "/planning_scene", 10)
        # Publish once after a short delay to let MoveIt subscribe
        # Table collision object disabled — it conflicts with robot's own table_link
        # Safe Z is already enforced in the IK (SAFE_DRAW_Z + physical_z_offset)
        # self._table_timer = self.create_timer(2.0, self._publish_table_collision)

        # ── Trigger service (alternative to auto-start) ───────────
        self._trace_srv = self.create_service(
            Trigger, "~/trace", self._trace_service_cb)

        self.get_logger().info("MoveIt2 ready.")
        self.get_logger().info(f"  Safe draw height: {SAFE_DRAW_Z:.3f}m (table={TABLE_TOP_Z:.3f} + {SAFE_Z_CLEARANCE:.2f})")
        self.get_logger().info("  (Or call: ros2 service call /contour_trace_node/trace std_srvs/srv/Trigger)")

    # ── Table collision object ─────────────────────────────────────

    def _publish_table_collision(self):
        """Publish a flat table collision object to MoveIt planning scene.
        Prevents trajectories from intersecting the table surface."""
        log = self.get_logger()
        try:
            co = CollisionObject()
            co.header.frame_id = "ground_link"
            co.header.stamp = self.get_clock().now().to_msg()
            co.id = "table"
            co.operation = CollisionObject.ADD

            # Table as a flat box: 1m x 1m x TABLE_TOP_Z thick
            table = SolidPrimitive()
            table.type = SolidPrimitive.BOX
            table.dimensions = [1.0, 1.0, TABLE_TOP_Z]  # x, y, z dimensions

            table_pose = Pose()
            table_pose.position.x = 0.25   # centered in front of arm
            table_pose.position.y = 0.0
            table_pose.position.z = TABLE_TOP_Z / 2.0  # center of the box
            table_pose.orientation.w = 1.0

            co.primitives.append(table)
            co.primitive_poses.append(table_pose)

            ps = PlanningScene()
            ps.world.collision_objects.append(co)
            ps.is_diff = True

            self._planning_scene_pub.publish(ps)
            log.info(f"Published table collision object at Z={TABLE_TOP_Z:.3f}m "
                     f"(safe draw height: {SAFE_DRAW_Z:.3f}m)")
            # Cancel timer — only need to publish once
            if hasattr(self, '_table_timer') and self._table_timer:
                self._table_timer.cancel()
        except Exception as e:
            log.warn(f"Could not publish table collision: {e}")

    # ── Joint state callback (Fix 1) ──────────────────────────────

    def _joint_state_cb(self, msg):
        """Track current arm joint positions from /joint_states."""
        try:
            joints = [None] * len(ARM_JOINT_NAMES)
            for i, name in enumerate(ARM_JOINT_NAMES):
                if name in msg.name:
                    idx = list(msg.name).index(name)
                    joints[i] = msg.position[idx]
            if all(j is not None for j in joints):
                with self._joint_lock:
                    self._current_joints = [float(j) for j in joints]
        except Exception:
            pass

    # ── External corners callback ─────────────────────────────────

    def _corners_cb(self, msg: PoseArray):
        """Receive 4 corner XYZ from contour_plot_vison and auto-trigger trace."""
        corners = []
        for pose in msg.poses:
            corners.append((pose.position.x, pose.position.y, pose.position.z))
        self.get_logger().info(f"Received {len(corners)} external corners from /contour_corners")
        for i, (x, y, z) in enumerate(corners):
            self.get_logger().info(f"  Corner {i}: ({x:.3f}, {y:.3f}, {z:.3f})m")

        with self._corners_lock:
            self._external_corners = corners

        # Auto-trigger trace with external corners
        if self.get_parameter("use_external_corners").value:
            t = threading.Thread(target=self._run_trace, daemon=True)
            t.start()

    # ── Camera callbacks ──────────────────────────────────────────

    def _info_cb(self, msg):
        if self._cam_intrinsics is None:
            K = msg.k
            self._cam_intrinsics = IntrinsicsWrapper(
                fx=K[0], fy=K[4], ppx=K[2], ppy=K[5],
                width=msg.width, height=msg.height)
            self.get_logger().info(
                f"Camera intrinsics: fx={K[0]:.1f} fy={K[4]:.1f} "
                f"cx={K[2]:.1f} cy={K[5]:.1f}")

    def _color_cb(self, msg):
        try:
            raw = np.frombuffer(msg.data, dtype=np.uint8)
            img = raw.reshape((msg.height, msg.width, 3)).copy()
            # RealSense ROS driver can publish rgb8 — convert to BGR for OpenCV
            if msg.encoding == "rgb8":
                img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            with self._cam_lock:
                self._color_img = img
        except Exception as e:
            self.get_logger().error(f"Color CB: {e}")

    def _depth_cb(self, msg):
        try:
            if msg.encoding in ("16UC1", "passthrough"):
                raw = np.frombuffer(msg.data, dtype=np.uint16)
                depth_mm = raw.reshape((msg.height, msg.width))
                with self._cam_lock:
                    self._depth_img = depth_mm.astype(np.float32) * 0.001
            elif msg.encoding == "32FC1":
                raw = np.frombuffer(msg.data, dtype=np.float32)
                with self._cam_lock:
                    self._depth_img = raw.reshape((msg.height, msg.width))
        except Exception as e:
            self.get_logger().error(f"Depth CB: {e}")

    # ── Camera-based contour capture (uses ROS topics, not direct RS) ──

    def _capture_contour_points(self, num_points=20, ground_depth=0.70, click_mode=False):
        """Show live camera feed — same approach as contour_plot_vison/main.py.

        Live view:  depth_mask highlights foreground objects (green outlines).
        On click:   SAM segments at click point → fit_rect_and_sample for
                    evenly-spaced edge points → project to 3D.

        Controls:
            Click  — SAM segment at cursor
            ENTER  — accept and start tracing
            c      — clear selection, re-click
            q/ESC  — abort
        """
        log = self.get_logger()
        vision_dir = _ensure_vision_path()
        from box_detector import _depth_mask
        from xyz_extractor import project_clean
        import pyrealsense2 as rs

        MIN_CONTOUR_AREA = 500

        # Wait for camera frames
        log.info("Waiting for camera frames from ROS topics...")
        deadline = time.time() + 10.0
        while time.time() < deadline:
            with self._cam_lock:
                have_frames = (self._color_img is not None
                               and self._depth_img is not None
                               and self._cam_intrinsics is not None)
            if have_frames:
                break
            time.sleep(0.1)

        if not have_frames:
            log.error("Timed out waiting for camera frames!")
            return None, None

        log.info("Camera frames received. Opening selection window...")
        intrinsics = self._cam_intrinsics.get_rs_intrinsics()

        new_click = [None]

        def mouse_cb(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN:
                new_click[0] = (x, y)

        win = "Contour Tracer"
        mouse_cb_set = False
        mouse_cb_retries = 0

        result_points = None
        result_centroid = None
        frozen_display = None

        try:
            while True:
                with self._cam_lock:
                    color_image = self._color_img.copy() if self._color_img is not None else None
                    depth_img = self._depth_img.copy() if self._depth_img is not None else None

                if color_image is None or depth_img is None:
                    time.sleep(0.03)
                    continue

                depth_frame = DepthFrameWrapper(depth_img)

                # ── Depth mask: same as main.py uses box_detector._depth_mask
                d_mask = _depth_mask(depth_frame, ground_depth)
                # Clean up
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
                d_mask = cv2.morphologyEx(d_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
                d_mask = cv2.morphologyEx(d_mask, cv2.MORPH_OPEN, kernel, iterations=1)

                contours, _ = cv2.findContours(
                    d_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                contours = [c for c in contours if cv2.contourArea(c) > MIN_CONTOUR_AREA]

                # ── Check for new click ───────────────────────────
                clicked = new_click[0]
                new_click[0] = None

                if clicked is not None:
                    cx, cy = clicked
                    log.info(f"Click at ({cx}, {cy}) — running SAM...")
                    result_points = None
                    result_centroid = None
                    frozen_display = None

                    # Show processing indicator
                    proc_img = color_image.copy()
                    cv2.circle(proc_img, (cx, cy), 8, (0, 255, 255), 2)
                    cv2.putText(proc_img, "Segmenting... please wait",
                                (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                                0.7, (0, 255, 255), 2)
                    cv2.imshow(win, proc_img)
                    cv2.waitKey(1)

                    # ── Lazy-load SAM (same as main.py) ───────────
                    if self._sam is None:
                        from sam_detector import SAMDetector
                        sam_model = os.path.join(vision_dir, "mobile_sam.pt")
                        if not os.path.isfile(sam_model):
                            sam_model = "/home/smal/Pictures/robotic-hand/models/mobile_sam.pt"
                        log.info(f"Loading SAM from {sam_model}...")
                        self._sam = SAMDetector(model_path=sam_model)

                    # ── SAM segment at click point ────────────────
                    sam_mask = self._sam.segment_at_point(color_image, cx, cy)
                    if sam_mask is None:
                        log.warn("SAM returned no mask. Try clicking again.")
                        continue

                    # ── fit_rect_and_sample: same as main.py ──────
                    rect_corners, sampled_2d = self._sam.fit_rect_and_sample(
                        sam_mask, num_points=num_points)

                    if not sampled_2d or len(sampled_2d) < 3:
                        log.warn("SAM could not sample enough points.")
                        continue

                    # ── Get box_result for 3D extraction ──────────
                    box_result = self._sam.get_box_result(sam_mask, color_image)
                    if box_result is None:
                        log.warn("SAM get_box_result failed.")
                        continue

                    # ── 3D extraction (same as main.py) ───────────
                    from xyz_extractor import extract_3d_box_data
                    box_3d = extract_3d_box_data(
                        box_result, depth_frame, intrinsics)

                    if box_3d is None or not box_3d.centroid_3d:
                        log.warn("3D extraction failed — no depth?")
                        continue

                    obj_depth = box_3d.centroid_3d[2]  # Z from centroid

                    # ── Project sampled 2D edge pts to 3D ─────────
                    pts_3d = project_clean(
                        depth_frame, sampled_2d, intrinsics,
                        obj_depth=obj_depth)

                    if len(pts_3d) < 3:
                        log.warn("Not enough 3D points projected.")
                        continue

                    # ── Use ALL 4 corners from box_3d ──────────────
                    # Same as contour_plot_vison/main.py: use box_3d.corners_3d
                    # which are already projected to 3D by extract_3d_box_data.
                    # Calibrated offsets (empirically tuned for this camera setup)
                    # NOTE: These are NOT the same as depth_camera.xacro position!
                    # The xacro values only affect RViz TF visualization.
                    # Recalibrated 2026-03-08 from 4 manual slider calibrations:
                    #   User reports image was 2cm bottom + 4.8cm right of actual
                    ROBOT_OFFSET_X_CM = -2.1    # horizontal (Y-axis): was -6.9, +4.8
                    ROBOT_OFFSET_Y_CM = 34.5    # forward (X-axis):  was 32.5, +2.0

                    if box_3d.corners_3d and len(box_3d.corners_3d) >= 4:
                        # Map to robot-frame (same mapping as main.py)
                        corners_robot = []
                        for c3d in box_3d.corners_3d:
                            rx = c3d[1] + ROBOT_OFFSET_Y_CM / 100.0  # X = distance from base
                            ry = -(c3d[0]) + ROBOT_OFFSET_X_CM / 100.0  # Y = horizontal offset
                            rz = c3d[2]  # Z = height
                            corners_robot.append([rx, ry, rz])
                        result_points = corners_robot
                    else:
                        log.warn("box_3d.corners_3d has fewer than 4 corners.")
                        continue

                    centroid_3d = list(box_3d.centroid_3d)
                    result_centroid = centroid_3d

                    # ── Build frozen overlay ──────────────────────
                    overlay = color_image.copy()
                    # Semi-transparent SAM mask (green tint)
                    mask_color = np.zeros_like(overlay)
                    mask_color[sam_mask > 127] = (0, 120, 0)
                    overlay = cv2.addWeighted(overlay, 1.0, mask_color, 0.3, 0)

                    # Draw SAM contour
                    sam_contours, _ = cv2.findContours(
                        sam_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(overlay, sam_contours, -1, (0, 255, 0), 2)

                    # Draw rect corners if available
                    if rect_corners is not None:
                        rc = np.int0(rect_corners)
                        cv2.drawContours(overlay, [rc], -1, (255, 0, 255), 2)

                    # Draw numbered sampled points
                    for j, pt in enumerate(sampled_2d):
                        cv2.circle(overlay, pt, 5, (0, 0, 255), -1)
                        cv2.putText(overlay, str(j), (pt[0]+6, pt[1]-6),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                                    (255, 255, 0), 1)

                    # Centroid
                    if box_result.centroid_2d:
                        cv2.circle(overlay, box_result.centroid_2d, 6,
                                   (255, 0, 0), -1)

                    # Dimensions text
                    if box_3d:
                        dim_text = (f"{box_3d.length:.1f}x{box_3d.width:.1f}cm  "
                                    f"d={obj_depth*100:.1f}cm")
                    else:
                        dim_text = f"d={obj_depth*100:.1f}cm"
                    cv2.putText(
                        overlay,
                        f"{len(result_points)} corners  {dim_text}  "
                        f"ENTER=trace  c=redo  q=quit",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (0, 255, 0), 2)
                    frozen_display = overlay

                    log.info(
                        f"SAM: {len(result_points)} corners, "
                        f"{box_3d.length:.1f}x{box_3d.width:.1f}cm, "
                        f"depth={obj_depth*100:.1f}cm")

                    # Print corner waypoints in robot frame
                    log.info(f"[ROBOT CORNERS] {len(result_points)} waypoints:")
                    for idx, p in enumerate(result_points):
                        log.info(f"  Corner {idx:2d} | "
                                 f"X={p[0]*100:6.1f}, Y={p[1]*100:6.1f}, Z={p[2]*100:6.1f} cm")

                # ── Decide what to show ───────────────────────────
                if frozen_display is not None:
                    display = frozen_display
                else:
                    display = color_image.copy()
                    # Draw depth-mask contours (same as main.py live view)
                    cv2.drawContours(display, contours, -1, (0, 255, 0), 1)
                    # Semi-transparent depth mask tint
                    dm_vis = np.zeros_like(display)
                    dm_vis[d_mask > 0] = (60, 30, 0)
                    display = cv2.addWeighted(display, 0.95, dm_vis, 0.05, 0)
                    cv2.putText(
                        display,
                        f"Click on object ({len(contours)} detected)",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 255, 255), 2)

                cv2.imshow(win, display)

                # Attach mouse callback after Qt realises the window
                if not mouse_cb_set:
                    cv2.waitKey(1)
                    try:
                        cv2.setMouseCallback(win, mouse_cb)
                        mouse_cb_set = True
                    except cv2.error:
                        mouse_cb_retries += 1
                        if mouse_cb_retries > 30:
                            log.error("Cannot attach mouse callback.")
                            return None, None

                key = cv2.waitKey(30) & 0xFF
                if key == 13 and result_points is not None:
                    break
                elif key == ord('c'):
                    result_points = None
                    result_centroid = None
                    frozen_display = None
                elif key in (ord('q'), 27):
                    result_points = None
                    self._user_quit = True
                    break

        finally:
            pass  # keep window open for next trace cycle

        return result_points, result_centroid

    def _trace_service_cb(self, req, resp):
        threading.Thread(target=self._run_trace, daemon=True).start()
        resp.success = True
        resp.message = "Trace started"
        return resp

    # ── Main pipeline ─────────────────────────────────────────────

    def _run_trace(self):
        """Main workflow thread: selection -> placement -> IK -> Execution."""
        log = self.get_logger()
        try:
            click = self.get_parameter("click").value
            num_points = self.get_parameter("num_points").value
            simulate = self.get_parameter("simulate").value
            draw_z = max(self.get_parameter("draw_z").value, SAFE_DRAW_Z)
            # Add physical offset when running on real robot (URDF model is taller)
            if not simulate:
                phys_offset = self.get_parameter("physical_z_offset").value
                draw_z += phys_offset
                log.info(f"Draw height: {draw_z:.3f}m (base={draw_z-phys_offset:.3f} + physical_offset={phys_offset:.3f})")
            else:
                log.info(f"Draw height: {draw_z:.3f}m (table={TABLE_TOP_Z:.3f} + {SAFE_Z_CLEARANCE:.2f} clearance)")
            place_x = self.get_parameter("place_x").value
            place_y = self.get_parameter("place_y").value
            scale = self.get_parameter("scale").value
            speed = self.get_parameter("speed").value
            max_gap = self.get_parameter("max_gap_cm").value
            ground_depth = self.get_parameter("ground_depth").value

            gripper_z = draw_z + PEN_EXTENSION_M

            # ── Check for external corners from /contour_corners ──────
            use_external = self.get_parameter("use_external_corners").value
            with self._corners_lock:
                ext_corners = list(self._external_corners) if self._external_corners else None

            if use_external and ext_corners:
                # ── Using external corners directly ────────────────────
                log.info("═══ PHASE 1+2: Using external corners from /contour_corners ═══")
                pts_robot = [(x, y, z) for x, y, z in ext_corners]
                log.info(f"Received {len(pts_robot)} corner waypoints (already in robot frame)")
                # Clear corners so we don't re-trace on next spin
                with self._corners_lock:
                    self._external_corners = None
            else:
                # ── 1. Capture contour from camera ─────────────────────
                log.info("═══ PHASE 1: Capturing contour from camera ═══")
                points_cam, centroid = self._capture_contour_points(
                    num_points=num_points, ground_depth=ground_depth, click_mode=click)

                if points_cam is None or len(points_cam) < 2:
                    log.error("Not enough contour points captured. Aborting.")
                    return

                log.info(f"Captured {len(points_cam)} contour points")

                # Corners are already mapped to robot frame by _capture_contour_points
                # (using same mapping as contour_plot_vison/main.py)
                log.info("═══ PHASE 2: Corners already in robot frame ═══")
                pts_robot = points_cam
                log.info(f"Using {len(pts_robot)} corner waypoints directly")

            log.info(f"Detected {len(pts_robot)} corners:")
            for i, (rx, ry, rz) in enumerate(pts_robot):
                log.info(f"  Corner {i}: X={rx*100:.1f}cm Y={ry*100:.1f}cm Z={rz*100:.1f}cm")

            # ── 3. Adapt calibrated joints to detected object position ──────
            log.info("═══ PHASE 3: Adapting calibrated joints to detected position ═══")
            n_corners = min(len(pts_robot), len(CALIB_CORNER_JOINTS))

            # Compute per-corner delta: (detected - reference) in robot frame
            corner_deltas = []
            for ci in range(n_corners):
                ref = CALIB_REF_CORNERS[ci]
                det = pts_robot[ci]
                dx = det[0] - ref[0]
                dy = det[1] - ref[1]
                dz = det[2] - ref[2]
                corner_deltas.append((dx, dy, dz))

            # Overall shift (centroid delta)
            avg_dx = sum(d[0] for d in corner_deltas) / n_corners
            avg_dy = sum(d[1] for d in corner_deltas) / n_corners
            avg_dz = sum(d[2] for d in corner_deltas) / n_corners
            shift_cm = math.sqrt(avg_dx**2 + avg_dy**2 + avg_dz**2) * 100
            log.info(f"  Object shift from reference: dX={avg_dx*100:+.1f}cm dY={avg_dy*100:+.1f}cm dZ={avg_dz*100:+.1f}cm (|{shift_cm:.1f}|cm)")

            # Adjust corner joints
            adj_corner_joints = []
            for ci in range(n_corners):
                if shift_cm < 0.5:
                    adj = list(CALIB_CORNER_JOINTS[ci])
                else:
                    adj = _adjust_joints_for_delta(CALIB_CORNER_JOINTS[ci], corner_deltas[ci])
                adj_corner_joints.append(adj)
                log.info(f"  Corner {ci}: delta=({corner_deltas[ci][0]*100:+.1f},{corner_deltas[ci][1]*100:+.1f},{corner_deltas[ci][2]*100:+.1f})cm joints={[round(j,3) for j in adj]}")

            # Adjust midpoint joints (delta = average of surrounding corners)
            adj_midpoint_joints = []
            for mi in range(n_corners):
                ci_a, ci_b = mi, (mi + 1) % n_corners
                mid_delta = tuple((corner_deltas[ci_a][k] + corner_deltas[ci_b][k]) / 2 for k in range(3))
                if shift_cm < 0.5:
                    adj = list(CALIB_MIDPOINT_JOINTS[mi])
                else:
                    adj = _adjust_joints_for_delta(CALIB_MIDPOINT_JOINTS[mi], mid_delta)
                adj_midpoint_joints.append(adj)
                log.info(f"  Mid {ci_a}→{ci_b}: delta=({mid_delta[0]*100:+.1f},{mid_delta[1]*100:+.1f},{mid_delta[2]*100:+.1f})cm joints={[round(j,3) for j in adj]}")

            # Adjust start joints (use centroid delta)
            centroid_delta = (avg_dx, avg_dy, avg_dz)
            if shift_cm < 0.5:
                adj_start = list(CALIB_START_JOINTS)
            else:
                adj_start = _adjust_joints_for_delta(CALIB_START_JOINTS, centroid_delta)
            log.info(f"  Start: adjusted joints={[round(j,3) for j in adj_start]}")

            # Build waypoints
            waypoints = []
            start_xyz = pts_robot[0]

            def _mid_xyz(ci_a, ci_b):
                a, b = pts_robot[ci_a % n_corners], pts_robot[ci_b % n_corners]
                return ((a[0]+b[0])/2, (a[1]+b[1])/2, (a[2]+b[2])/2)

            # 1) Move to staging position
            waypoints.append({"joints": adj_start, "xyz": start_xyz})
            log.info(f"  Start: joints={[round(j,3) for j in adj_start]}")

            # 2) Trace with quarter-points for accuracy:
            #    C0 → Q → M01 → Q → C1 → Q → M12 → Q → C2 → … → C0
            for ci in range(n_corners):
                ci_next = (ci + 1) % n_corners
                mid_xyz = _mid_xyz(ci, ci_next)

                # ── Corner ─────────────────────────────────────────
                waypoints.append({"joints": adj_corner_joints[ci], "xyz": pts_robot[ci]})

                # ── Quarter-point: halfway from corner to midpoint ──
                q1_xyz = tuple(0.5 * (pts_robot[ci][k] + mid_xyz[k]) for k in range(3))
                q1_delta = tuple(q1_xyz[k] - pts_robot[ci][k] for k in range(3))
                q1_joints = _adjust_joints_for_delta(adj_corner_joints[ci], q1_delta, n_iters=5)
                q1_joints[3] = 0.0  # keep wrist roll at zero
                waypoints.append({"joints": q1_joints, "xyz": q1_xyz})

                # ── Midpoint (manually calibrated) ─────────────────
                waypoints.append({"joints": adj_midpoint_joints[ci], "xyz": mid_xyz})

                # ── Quarter-point: halfway from midpoint to next corner
                q3_xyz = tuple(0.5 * (mid_xyz[k] + pts_robot[ci_next][k]) for k in range(3))
                q3_delta = tuple(q3_xyz[k] - pts_robot[ci_next][k] for k in range(3))
                q3_joints = _adjust_joints_for_delta(adj_corner_joints[ci_next], q3_delta, n_iters=5)
                q3_joints[3] = 0.0  # keep wrist roll at zero
                waypoints.append({"joints": q3_joints, "xyz": q3_xyz})

            # 3) Close the loop: return to C0
            waypoints.append({"joints": adj_corner_joints[0], "xyz": pts_robot[0]})
            log.info(f"  Close loop: back to Corner 0")

            # 4) Return to staging position, then home
            waypoints.append({"joints": adj_start, "xyz": start_xyz})
            log.info(f"  Return to start")
            waypoints.append({"joints": list(HOME_JOINTS), "xyz": start_xyz})
            log.info(f"  Return to HOME")

            locked_j5 = adj_corner_joints[0][4]
            log.info(f"Waypoints: start + {n_corners} corners + {n_corners} midpoints + {n_corners*2} quarter-pts + close + return = {len(waypoints)}")

            # ── 3b. Interpolate ALL segments smoothly ─────────────────
            # Waypoints: [START, C0, C1, C2, C3, C0, START]
            # Interpolate every pair for smooth tracing moves.
            original_count = len(waypoints)
            dense = [waypoints[0]]
            for i in range(len(waypoints) - 1):
                interps = interpolate_between(
                    waypoints[i]["joints"], waypoints[i + 1]["joints"],
                    waypoints[i]["xyz"], waypoints[i + 1]["xyz"],
                    draw_z, max_gap, locked_j5=locked_j5)
                dense.extend(interps)
                dense.append(waypoints[i + 1])

            waypoints = dense
            log.info(f"Interpolated: {original_count} → {len(waypoints)} waypoints")

            # ── 4. Publish RViz markers ───────────────────────────────
            log.info("═══ PHASE 4: Publishing RViz path markers ═══")
            self._publish_markers(waypoints)

            # ── 5. Execute ──────────────────────────────────────────
            log.info("═══ PHASE 5: Executing Movement ═══")

            # ── 5a. Close gripper (hold pen) ───────────────────────────
            log.info("Closing gripper to hold pen...")
            try:
                grip_traj = JointTrajectory()
                grip_traj.joint_names = ["joint_6"]
                grip_pt = JointTrajectoryPoint()
                grip_pt.positions = [GRIPPER_CLOSE_RAD]
                grip_pt.time_from_start = Duration(sec=1, nanosec=0)
                grip_traj.points.append(grip_pt)
                self._grip_traj_pub = self._moveit_node.create_publisher(
                    JointTrajectory, "gripper_controller/joint_trajectory", 10)
                time.sleep(0.5)  # wait for publisher to connect
                self._grip_traj_pub.publish(grip_traj)
                time.sleep(1.5)  # wait for gripper to close
                log.info("Gripper CLOSED ✓")
            except Exception as e:
                log.warn(f"Gripper close failed (continuing anyway): {e}")

            # ── 5a. Get current joint state (Fix 1/2) ─────────────────
            with self._joint_lock:
                start_joints = list(self._current_joints) if self._current_joints else None

            if start_joints is None:
                log.warn("No /joint_states received! Using HOME_JOINTS as fallback.")
                start_joints = list(HOME_JOINTS)
            else:
                log.info(f"Current joint state: {[f'{j:.3f}' for j in start_joints]}")

            # ── 5b. Build trajectory with lead-in ──────────────────────
            first_wp_joints = waypoints[0]["joints"]
            max_delta_to_start = max(abs(c - s) for c, s in zip(first_wp_joints, start_joints))
            log.info(f"Max joint delta to first WP: {max_delta_to_start:.3f} rad")

            # Compute lead-in time proportional to the joint delta (min 0.5s, max 3s)
            lead_in_time = max(0.5, min(3.0, max_delta_to_start * 2.0))
            if max_delta_to_start < 0.05:
                lead_in_time = 0.0  # already at first waypoint
                log.info("Already near first waypoint, no lead-in needed.")
            else:
                log.info(f"Using {lead_in_time:.1f}s trajectory lead-in to first waypoint.")

            # ── 5c. Build trajectory from current position ────────────
            base_time = max(0.15, DEFAULT_TIME_PER_WAYPOINT / max(0.1, speed))
            traj_msg = JointTrajectory()
            traj_msg.joint_names = list(ARM_JOINT_NAMES)

            # Start point: ACTUAL current position at t=0
            pt_start = JointTrajectoryPoint()
            pt_start.positions = start_joints
            pt_start.velocities = [0.0] * len(ARM_JOINT_NAMES)
            pt_start.time_from_start = Duration(sec=0, nanosec=0)
            traj_msg.points.append(pt_start)

            cumulative_time = lead_in_time

            DWELL_TIME = 1.5        # pause at C0 before tracing
            CORNER_DWELL = 0.5      # pause at each corner so servos settle
            MIDPOINT_DWELL = 0.2    # brief pause at each midpoint

            # Build sets of corner and midpoint joint positions for dwell detection
            corner_joint_set = set()
            for cj in adj_corner_joints:
                corner_joint_set.add(tuple(round(v, 3) for v in cj))
            midpoint_joint_set = set()
            for mj in adj_midpoint_joints:
                midpoint_joint_set.add(tuple(round(v, 3) for v in mj))
            start_joint_tuple = tuple(round(v, 3) for v in adj_start)

            # Find index of first C0 in dense waypoints (after START)
            c0_tuple = tuple(round(v, 3) for v in adj_corner_joints[0])
            first_c0_idx = None
            for wi, wp in enumerate(waypoints):
                if tuple(round(v, 3) for v in wp["joints"]) == c0_tuple and wi > 0:
                    first_c0_idx = wi
                    break

            for i in range(len(waypoints)):
                wp = waypoints[i]
                if i == 0:
                    prev = start_joints
                else:
                    prev = waypoints[i - 1]["joints"]
                curr = wp["joints"]
                max_delta = max(abs(c - p) for c, p in zip(curr, prev))
                dt = max(MIN_SEGMENT_TIME, base_time * max(0.3, max_delta / 0.15))
                cumulative_time += dt

                # Identify dwell waypoints (corners, midpoints, first/last)
                wp_tuple = tuple(round(v, 3) for v in wp["joints"])
                is_corner = wp_tuple in corner_joint_set and wp_tuple != start_joint_tuple
                is_midpoint = wp_tuple in midpoint_joint_set
                is_endpoint = (i == 0 or i == len(waypoints) - 1 or
                               wp_tuple == start_joint_tuple)

                pt = JointTrajectoryPoint()
                pt.positions = list(wp["joints"])
                # Only set zero velocity at dwell/endpoint waypoints;
                # intermediate points flow through smoothly.
                if is_corner or is_midpoint or is_endpoint or i == first_c0_idx:
                    pt.velocities = [0.0] * len(ARM_JOINT_NAMES)
                pt.time_from_start = Duration(
                    sec=int(cumulative_time),
                    nanosec=int((cumulative_time % 1) * 1e9))
                traj_msg.points.append(pt)

                # Dwell at C0 before tracing begins
                if i == first_c0_idx:
                    cumulative_time += DWELL_TIME
                    pt_dwell = JointTrajectoryPoint()
                    pt_dwell.positions = list(wp["joints"])
                    pt_dwell.velocities = [0.0] * len(ARM_JOINT_NAMES)
                    pt_dwell.time_from_start = Duration(
                        sec=int(cumulative_time),
                        nanosec=int((cumulative_time % 1) * 1e9))
                    traj_msg.points.append(pt_dwell)
                    log.info(f"  Dwelling {DWELL_TIME}s at Corner 0 before tracing")
                elif is_corner:
                    cumulative_time += CORNER_DWELL
                    pt_dwell = JointTrajectoryPoint()
                    pt_dwell.positions = list(wp["joints"])
                    pt_dwell.velocities = [0.0] * len(ARM_JOINT_NAMES)
                    pt_dwell.time_from_start = Duration(
                        sec=int(cumulative_time),
                        nanosec=int((cumulative_time % 1) * 1e9))
                    traj_msg.points.append(pt_dwell)
                    log.info(f"  Corner dwell {CORNER_DWELL}s at wp {i}")
                elif is_midpoint:
                    cumulative_time += MIDPOINT_DWELL
                    pt_dwell = JointTrajectoryPoint()
                    pt_dwell.positions = list(wp["joints"])
                    pt_dwell.velocities = [0.0] * len(ARM_JOINT_NAMES)
                    pt_dwell.time_from_start = Duration(
                        sec=int(cumulative_time),
                        nanosec=int((cumulative_time % 1) * 1e9))
                    traj_msg.points.append(pt_dwell)
                    log.info(f"  Midpoint dwell {MIDPOINT_DWELL}s at wp {i}")

            total_time = cumulative_time
            log.info(f"Trajectory: {len(traj_msg.points)} pts ({len(waypoints)} WPs + start), {total_time:.1f}s total")

            # ── 5d. Publish to /display_planned_path for RViz (Fix 7) ──
            try:
                disp_traj = DisplayTrajectory()
                disp_traj.model_id = "my_robot"
                robot_traj = RobotTrajectory()
                robot_traj.joint_trajectory = traj_msg
                disp_traj.trajectory.append(robot_traj)
                # Set trajectory_start as current state
                start_state = RobotState()
                js = JointState()
                js.name = list(ARM_JOINT_NAMES)
                js.position = start_joints
                start_state.joint_state = js
                disp_traj.trajectory_start = start_state
                self._display_traj_pub.publish(disp_traj)
                log.info("Published trajectory to /display_planned_path for RViz")
            except Exception as e:
                log.warn(f"Could not publish DisplayTrajectory: {e}")

            # ── 5e. Send trajectory via plain topic (avoids DDS action payload bug) ──
            if not hasattr(self, '_arm_traj_pub'):
                self._arm_traj_pub = self._moveit_node.create_publisher(
                    JointTrajectory, "/arm_controller/joint_trajectory", 10)
                time.sleep(0.5)

            log.info(f"Publishing trajectory: {len(traj_msg.points)} pts, "
                     f"joints={traj_msg.joint_names}, duration={total_time:.1f}s")
            self._arm_traj_pub.publish(traj_msg)

            # ── Track progress while waiting ──────────────────────────
            wp_times = []
            for pt in traj_msg.points:
                t = pt.time_from_start.sec + pt.time_from_start.nanosec * 1e-9
                wp_times.append(t)

            exec_start = time.time()
            last_wp_printed = -1

            while (time.time() - exec_start) < total_time + 2.0:
                elapsed = time.time() - exec_start
                current_wp = 0
                for wi, wt in enumerate(wp_times):
                    if elapsed < wt:
                        current_wp = wi
                        break
                else:
                    current_wp = len(wp_times) - 1

                if current_wp != last_wp_printed and current_wp > 0:
                    wp_idx = current_wp - 1
                    if wp_idx < len(waypoints):
                        xyz = waypoints[wp_idx]["xyz"]
                        log.info(
                            f"  → Moving to corner {wp_idx}/{len(waypoints)-1}: "
                            f"X={xyz[0]*100:.1f}cm Y={xyz[1]*100:.1f}cm Z={xyz[2]*100:.1f}cm "
                            f"(t={elapsed:.1f}s)")
                    last_wp_printed = current_wp
                time.sleep(0.3)

            log.info("═══ CONTOUR TRACE COMPLETE ═══")

        except Exception as e:
            log.error(f"Critical error in _run_trace thread: {e}")
            import traceback
            log.error(traceback.format_exc())

    # ── RViz marker publishing ────────────────────────────────────

    def _publish_markers(self, waypoints):
        """Publish LINE_STRIP + SPHERE_LIST markers for the contour path."""
        ma = MarkerArray()

        # 1. Line strip — the drawing path
        line = Marker()
        line.header.frame_id = ARM_BASE_LINK
        line.header.stamp = self.get_clock().now().to_msg()
        line.ns = "contour_path"
        line.id = 0
        line.type = Marker.LINE_STRIP
        line.action = Marker.ADD
        line.scale.x = 0.002  # line width 2 mm
        line.color = ColorRGBA(r=0.0, g=1.0, b=0.0, a=0.9)
        line.pose.orientation.w = 1.0

        for wp in waypoints:
            p = _fk_tip(*wp["joints"])
            line.points.append(Point(x=float(p[0]), y=float(p[1]), z=float(p[2])))
        ma.markers.append(line)

        # 2. Spheres at each original waypoint
        spheres = Marker()
        spheres.header.frame_id = ARM_BASE_LINK
        spheres.header.stamp = self.get_clock().now().to_msg()
        spheres.ns = "contour_waypoints"
        spheres.id = 1
        spheres.type = Marker.SPHERE_LIST
        spheres.action = Marker.ADD
        spheres.scale.x = 0.005
        spheres.scale.y = 0.005
        spheres.scale.z = 0.005
        spheres.color = ColorRGBA(r=1.0, g=0.0, b=0.0, a=1.0)
        spheres.pose.orientation.w = 1.0

        for wp in waypoints:
            p = _fk_tip(*wp["joints"])
            spheres.points.append(Point(x=float(p[0]), y=float(p[1]), z=float(p[2])))
        ma.markers.append(spheres)

        # 3. Start point (green sphere)
        start_m = Marker()
        start_m.header.frame_id = ARM_BASE_LINK
        start_m.header.stamp = self.get_clock().now().to_msg()
        start_m.ns = "contour_start"
        start_m.id = 2
        start_m.type = Marker.SPHERE
        start_m.action = Marker.ADD
        start_m.scale.x = 0.010
        start_m.scale.y = 0.010
        start_m.scale.z = 0.010
        start_m.color = ColorRGBA(r=0.0, g=1.0, b=0.0, a=1.0)
        start_m.pose.orientation.w = 1.0
        p0 = _fk_tip(*waypoints[0]["joints"])
        start_m.pose.position = Point(x=float(p0[0]), y=float(p0[1]), z=float(p0[2]))
        ma.markers.append(start_m)

        # 4. Text label
        txt = Marker()
        txt.header.frame_id = ARM_BASE_LINK
        txt.header.stamp = self.get_clock().now().to_msg()
        txt.ns = "contour_label"
        txt.id = 3
        txt.type = Marker.TEXT_VIEW_FACING
        txt.action = Marker.ADD
        txt.scale.z = 0.02
        txt.color = ColorRGBA(r=1.0, g=1.0, b=1.0, a=1.0)
        txt.pose.orientation.w = 1.0
        txt.pose.position = Point(x=float(p0[0]), y=float(p0[1]), z=float(p0[2]) + 0.05)
        txt.text = f"Contour: {len(waypoints)} pts"
        ma.markers.append(txt)

        self._marker_pub.publish(ma)
        self.get_logger().info(f"Published {len(ma.markers)} RViz markers on /contour_trace_markers")


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main(args=None):
    rclpy.init(args=args)
    node = ContourTraceNode()

    # Use a MultiThreadedExecutor so camera subscription callbacks keep
    # firing while the main thread runs the OpenCV window loop.
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)

    spin_thread = threading.Thread(
        target=executor.spin, daemon=True)
    spin_thread.start()

    try:
        time.sleep(2.0)          # let subscriptions connect

        # Loop: trace → return home → reopen camera for next click
        # Press q/ESC in the camera window or Ctrl+C to exit.
        node._user_quit = False
        while rclpy.ok() and not node._user_quit:
            node._run_trace()        # OpenCV window stays open between traces
            if node._user_quit:
                break
            print("\n=== Trace complete. Click on next object or press q to quit. ===\n")

        cv2.destroyAllWindows()
        print("\n=== Done. Shutting down. ===")
    except KeyboardInterrupt:
        cv2.destroyAllWindows()
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.shutdown()
        node.destroy_node()


if __name__ == "__main__":
    main()
