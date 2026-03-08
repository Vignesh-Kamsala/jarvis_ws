#!/usr/bin/env python3
"""
yolo_pick_node.py — YOLO11n Vision + Pick-and-Place for RealSense D435.

Shows live camera window with YOLO detections.
Continuously detects objects and displays them.
Call /pick to pick the best detected object.

Launch:  ros2 launch my_robot_vision vision_bringup.launch.py
Pick:    ros2 service call /pick std_srvs/srv/Trigger
"""

import os
import time
import math
import threading
import json
import numpy as np
import cv2

import rclpy
from rclpy.node import Node
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.qos import QoSProfile, QoSDurabilityPolicy, QoSReliabilityPolicy

from sensor_msgs.msg import Image, CameraInfo
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from builtin_interfaces.msg import Duration
from std_srvs.srv import Trigger
from cv_bridge import CvBridge

import tf2_ros
from tf2_ros import TransformException

import sys
import os
sys.path.append("/home/smal/Pictures/robotic-hand")
try:
    from vision.detector import ObjectDetector
    from vision.click_segment import ClickSegmenter
    VISION_AVAILABLE = True
except ImportError as e:
    VISION_AVAILABLE = False
    print(f"Vision import failed: {e}")

try:
    from vision.kinematics_interpolator import KinematicsInterpolator
    kin_interp = KinematicsInterpolator()
except ImportError as e:
    print(f"Warning: could not load KinematicsInterpolator: {e}")
    kin_interp = None

try:
    from vision.calibrated_pick_planner import CalibratedPickPlanner
    _calib_planner = CalibratedPickPlanner()
    if _calib_planner.is_ready:
        print(f"\u2705 CalibratedPickPlanner loaded: {_calib_planner.sample_count} samples, method={_calib_planner.method}")
    else:
        print("\u26a0 CalibratedPickPlanner loaded but has no calibration data yet.")
except ImportError as e:
    print(f"Warning: could not load CalibratedPickPlanner: {e}")
    _calib_planner = None

try:
    from vision.nn_correction import NNCorrectionModel
    _nn_correction = NNCorrectionModel()
    print(f"\u2705 NNCorrectionModel loaded: {_nn_correction.sample_count} feedback samples, ready={_nn_correction.is_ready}")
except ImportError as e:
    print(f"Warning: could not load NNCorrectionModel: {e}")
    _nn_correction = None

from pymoveit2 import MoveIt2

# ═════════════════════════════════════════════════════════════════════
# CONFIG
# ═════════════════════════════════════════════════════════════════════

ARM_JOINT_NAMES = ["joint_1", "joint_2", "joint_3", "joint_4", "joint_5"]
ARM_BASE_LINK = "ground_link"
ARM_EE_LINK = "wrist_pitch_link"
ARM_GROUP = "arm"
HOME_JOINTS = [0.0, 0.0, 0.0, 0.0, 0.0]
PRE_PICK_JOINTS = [0.0, 0.0, 0.0, 0.0, 0.0]  # do not force elbow bend before pick

GRIPPER_JOINTS = ["joint_6"]
GRIPPER_OPEN = [0.0]
GRIPPER_CLOSE = [0.52]     # full close (~pulse 279)

YOLO_PATHS = [
    "/home/smal/Pictures/robotic-hand/yolo11n.pt",
    "/home/smal/Pictures/robotic-hand/robotic_arm/yolo11n.pt",
]
YOLO_CONF = 0.5

MIN_DEPTH = 0.15
MAX_DEPTH = 1.20    # Camera is 37cm high, 31cm forward from base, looking straight down

APPROACH_Z = 0.08
PICK_Z = 0.005
RETREAT_Z = 0.15
HOVER_EXTRA = 0.10  # 10cm above object for hover/approach
TABLE_TOP_Z = 0.0553  # Must match table_link top in URDF/planning scene
MIN_Z_SAFE = TABLE_TOP_Z + 0.002  # absolute ground_link Z floor for IK targets

# Lock-and-verify pick settings
LOCK_SAMPLES = 5          # Number of YOLO readings to average for position lock
LOCK_INTERVAL = 0.5       # Seconds between lock samples
MAX_PICK_RETRIES = 1      # single attempt for deterministic OMPL behavior
VERIFY_WAIT = 2.0         # Seconds to wait after home before re-detecting
VERIFY_TOLERANCE = 0.04   # Metres — if object reappears within this, pick failed
XY_ALIGN_TOLERANCE = 0.012  # m, camera-based XY correction tolerance before descend
XY_ALIGN_MAX_ITERS = 0
CALIB_FILE = "/home/smal/Pictures/robotic-hand/camera_calibration.json"

# Camera origin in ground_link (meters) from robot geometry.
# Use fixed math mapping first; no learned correction.
CAM_ORIGIN_X = 0.31
CAM_ORIGIN_Y = 0.0
CAM_ORIGIN_Z = 0.495
CAM_Y_SIGN = 1.0   # camera-right (+x_cam) → robot LEFT (+Y)
INVERT_WORLD_Y = False  # keep camera-to-robot Y as calibrated (no extra mirroring)
USE_CALIB_XY_AFFINE = True   # use calibrated affine transform for better accuracy than geometric
AFFINE_Y_SIGN = 1.0          # affine Y sign is correct (verified after NN fix)
USE_TF_CAM_TO_ROBOT = False  # URDF camera is for sim; real hardware uses affine or geometric
USE_CLICK_CALIBRATION = False
CAM_OPTICAL_FRAME = "camera_link_optical"

# ── Y-axis fine-tune offset (metres) ─────────────────────────────
# Positive = shift LEFT, Negative = shift RIGHT
# Adjust this if the gripper consistently lands a few cm off to one side.
Y_OFFSET = 0.0   # symmetric offset applied to ALL targets
X_OFFSET = 0.0   # forward/back offset

# ── Asymmetric left/right correction ─────────────────────────────
# RIGHT side (Y<0) is already accurate — no extra correction needed.
# LEFT side (Y>0) is ~3cm short — add extra positive Y for left targets.
LEFT_Y_EXTRA  = 0.03   # extra +Y added ONLY when target is to the LEFT (Y>0)
RIGHT_Y_EXTRA = -0.03  # extra correction for RIGHT side (Y<0): shift target further right

# ── Neural Network learned correction ────────────────────────────
# When True, the NN correction model predicts [dx, dy] from user feedback
# and applies it on top of all other corrections. Learns via backpropagation.
USE_NN_CORRECTION = True   # enable NN-based XY correction from feedback
ASK_FEEDBACK_AFTER_PICK = True  # show feedback prompt in OpenCV window after each pick

# ── Safety bounds for camera-to-robot conversion ─────────────────
# Reject any camera reading outside these limits (prevents "yoga" moves).
# Values are in ground_link frame (metres).
SAFE_WORLD_X_MIN = 0.05   # minimum forward distance from robot base
SAFE_WORLD_X_MAX = 0.45   # maximum forward reach
SAFE_WORLD_Y_MIN = -0.30  # max RIGHT (negative Y)
SAFE_WORLD_Y_MAX = 0.30   # max LEFT (positive Y)
SAFE_WORLD_Z_MIN = 0.00   # below table is impossible
SAFE_WORLD_Z_MAX = 0.40   # above ~40cm means bad depth

# ── Calibrated (teach-by-demonstration) pick paths ──────────────────
# When True AND calibration data exists, the pick sequence uses
# interpolated joint paths from manual demonstrations instead of IK.
# Record calibration samples with: ros2 run robot_controller calibration_recorder
USE_CALIBRATED_PICK = True   # prefer calibrated paths over IK when available
CALIB_MAX_DISTANCE = 0.12    # max distance to nearest sample (m); beyond this, fall back to IK

# Default correction starts neutral; tune via /calibrate_workspace.
DEFAULT_CALIB_OFFSET_X = 0.0
DEFAULT_CALIB_OFFSET_Y = 0.0010
DEFAULT_CALIB_OFFSET_Z = 0.0
USE_EMPIRICAL_X_CORRECTION = False

# ═════════════════════════════════════════════════════════════════════
# DH-STYLE NUMERICAL IK (full kinematic chain, no empirical remap)
# ═════════════════════════════════════════════════════════════════════

# ARM GEOMETRY (from URDF arm.xacro, all in metres)
J1_X, J1_Y, J1_Z = 0.06284, -0.14312, 0.1598   # J1 origin in ground_link
J2_DX, J2_DY, J2_DZ = -0.0206, 0.00492, 0.09216 # J2 offset in base_link
A1     = 0.1846    # shoulder -> elbow (from URDF joint_3 Z)
A2     = 0.144     # elbow -> wrist_roll
A3     = 0.0422    # wrist_roll -> wrist_pitch
LINK2  = A2 + A3     # Combined second link = 0.1862 m
MAX_REACH = A1 + LINK2                           # 0.3708 m
SHOULDER_Z = J1_Z + J2_DZ                        # ~0.252 m
LATERAL_Y  = 0.0                                 # disable ad-hoc XY skew correction
GRIPPER_OFFSET = 0.145                           # wrist_pitch -> fingertip
IK_REACH_MARGIN = 0.015                          # allow small model/calibration mismatch (m)
USE_ML_IK = False
ALLOW_JOINT_FALLBACK = False
ELBOW_SAFE_MIN = -2.00
ELBOW_SAFE_MAX = 1.50
ARM_PIPELINE_ID = "pilz_industrial_motion_planner"
ARM_PLANNER_PTP = "PTP"
ARM_PLANNER_LIN = "LIN"
OMPL_PIPELINE_ID = "ompl"
OMPL_PLANNER_ID = ""  # empty => use MoveIt default OMPL planner for group
USE_DIRECT_IK_EXECUTION = False
ARM_DIRECT_MOVE_TIME = 4.0
ARM_DIRECT_MAX_STEP_RAD = 0.03  # smaller steps = smoother interpolation
ENABLE_DIRECT_TRAJ_FALLBACK = False  # keep arm motion inside OMPL planning context

# URDF joint-origin offsets used in FK chain
J3_DX, J3_DY, J3_DZ = 0.0, 0.0, 0.1846
J4_DX, J4_DY, J4_DZ = 0.0, 0.028, 0.144
J5_DX, J5_DY, J5_DZ = -0.004, 0.02, 0.0422
# FK chain ends at the GRIPPER FINGERTIP, not just wrist_pitch_link.
# Including the gripper length lets joint_5 (wrist pitch) tilt the gripper
# to extend effective reach — critical for far targets on the table.
# Gripper: joint_6 origin at 0.060m + jaw ~0.085m ≈ 0.145m below wrist_pitch.
TIP_DX, TIP_DY, TIP_DZ = 0.0, 0.0, 0.145  # wrist_pitch → jaw tip

# IK now targets the FINGERTIP at the object position.
# No manual wrist offset needed — the IK solver places the wrist above
# the object automatically by choosing appropriate joint angles.

# Match URDF/MoveIt joint limits to avoid planning-time clamping/failures
# joint_5 MUST allow enough range for the gripper to point downward
# (≈ -1.57 rad) when picking from the table.
# Physical servo limits (measured via slider on real robot)
JOINT_LIMITS = {
    "joint_1": (-0.900, 0.800),
    "joint_2": (-1.945, 1.967),
    "joint_3": (-1.461, 1.250),
    "joint_4": (-0.992, 1.890),
    "joint_5": (-1.400, 1.126),
}
IK_MAX_POS_ERR = 0.035  # reject IK if FK position error > 3.5 cm (near-max-reach tolerance)
IK_MAX_POS_ERR_DIRECT = 0.220  # direct-hardware mode allows model mismatch
SAFE_MAX_RADIUS = 0.42   # planar radius from J1; includes gripper reach (A1+LINK2+GRIP=0.459)
SAFE_MIN_RADIUS = 0.090

def _qmul(q1, q2):
    """Quaternion multiply in xyzw order."""
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return [
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    ]


def _qz(yaw):
    """Z-axis quaternion in xyzw order."""
    h = 0.5 * yaw
    return [0.0, 0.0, math.sin(h), math.cos(h)]


def _quat_candidates_for_target(x, y):
    """
    Build orientation candidates for pose IK.
    Base tool orientation is kept, and we sweep yaw to help IK on different sides.
    """
    base = [0.0, 0.7071068, 0.0, 0.7071068]
    # Bias first candidate to face roughly toward target azimuth from joint_1.
    az = math.atan2(y - J1_Y, x - J1_X)
    yaws = [az, az + math.pi * 0.5, az - math.pi * 0.5, az + math.pi]
    return [_qmul(_qz(a), base) for a in yaws]


def _tx(x, y, z):
    return np.array([[1.0, 0.0, 0.0, x],
                     [0.0, 1.0, 0.0, y],
                     [0.0, 0.0, 1.0, z],
                     [0.0, 0.0, 0.0, 1.0]], dtype=np.float64)


def _rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0, 0.0],
                     [s,  c, 0.0, 0.0],
                     [0.0, 0.0, 1.0, 0.0],
                     [0.0, 0.0, 0.0, 1.0]], dtype=np.float64)


def _ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[ c, 0.0, s, 0.0],
                     [0.0, 1.0, 0.0, 0.0],
                     [-s, 0.0, c, 0.0],
                     [0.0, 0.0, 0.0, 1.0]], dtype=np.float64)


# Minimum Z (in ground_link frame) that any arm link should stay above.
# Table top at Z=0.0553; add 2 cm safety margin for collision meshes.
ARM_LINK_MIN_Z = TABLE_TOP_Z + 0.02  # 0.0753


def _fk_tip(j1, j2, j3, j4, j5):
    """Forward kinematics to fingertip in ground_link frame."""
    T = np.eye(4, dtype=np.float64)
    T = T @ _tx(J1_X, J1_Y, J1_Z) @ _rz(j1)  # joint_1 axis is (0,0,1) per URDF
    T = T @ _tx(J2_DX, J2_DY, J2_DZ) @ _ry(j2)
    T = T @ _tx(J3_DX, J3_DY, J3_DZ) @ _ry(j3)
    T = T @ _tx(J4_DX, J4_DY, J4_DZ) @ _rz(j4)
    T = T @ _tx(J5_DX, J5_DY, J5_DZ) @ _ry(j5)
    T = T @ _tx(TIP_DX, TIP_DY, TIP_DZ)
    return T[0:3, 3]


def _fk_wrist_roll_z(j1, j2, j3):
    """Z-height of wrist_roll_link origin in ground_link frame (for table avoidance)."""
    T = np.eye(4, dtype=np.float64)
    T = T @ _tx(J1_X, J1_Y, J1_Z) @ _rz(j1)
    T = T @ _tx(J2_DX, J2_DY, J2_DZ) @ _ry(j2)
    T = T @ _tx(J3_DX, J3_DY, J3_DZ) @ _ry(j3)
    T = T @ _tx(J4_DX, J4_DY, J4_DZ)
    return float(T[2, 3])


def _clip_joint(name, val):
    lo, hi = JOINT_LIMITS[name]
    return max(lo, min(hi, val))


def _ik_numeric_position(fx, fy, fz, j4, logger=None):
    """Solve position IK by damped least-squares on [j1,j2,j3,j5]."""
    target = np.array([fx, fy, fz], dtype=np.float64)

    # Multiple seeds reduce local-minimum failures.
    j1_seed = _clip_joint("joint_1", math.atan2(fy - J1_Y, fx - J1_X))

    # Distance from J1 to target in XY-plane guides seed aggressiveness.
    r_target = math.hypot(fx - J1_X, fy - J1_Y)

    # Seeds for near/moderate targets (r < 0.25 m from J1)
    near_seeds = [
        np.array([j1_seed, 0.95, -0.65, -0.80], dtype=np.float64),
        np.array([j1_seed, 0.80, -0.55, -1.00], dtype=np.float64),
        np.array([j1_seed, 0.70, -0.45, -0.60], dtype=np.float64),
        np.array([j1_seed, 0.60, -0.35, -1.20], dtype=np.float64),
    ]
    # Seeds for far-reach targets (r > 0.22 m, arm extended + gripper pointing down)
    # j5 ~ -1.0 to -1.57 tilts the gripper downward toward the table.
    far_seeds = [
        np.array([j1_seed, 1.20, -0.40, -1.00], dtype=np.float64),
        np.array([j1_seed, 1.00, -0.60, -1.20], dtype=np.float64),
        np.array([j1_seed, 1.40, -0.20, -1.40], dtype=np.float64),
        np.array([j1_seed, 0.80, -0.80, -0.80], dtype=np.float64),
        np.array([j1_seed, 1.30, -0.30, -1.57], dtype=np.float64),
        np.array([j1_seed, 1.50, -0.10, -1.20], dtype=np.float64),
        np.array([j1_seed, 1.10, -0.50, -0.60], dtype=np.float64),
        np.array([j1_seed, 0.90, -0.70, -1.40], dtype=np.float64),
    ]
    if r_target > 0.28:
        seeds = far_seeds + near_seeds
    elif r_target > 0.22:
        seeds = near_seeds + far_seeds
    else:
        seeds = near_seeds

    best = None
    lam = 0.02  # smaller damping lets solver take larger steps
    eps = 1e-4

    for q in seeds:
        q = q.copy()
        for _ in range(250):
            p = _fk_tip(q[0], q[1], q[2], j4, q[3])
            err = target - p
            e = float(np.linalg.norm(err))
            # Soft cost: favor solutions with less extreme joint values
            # AND penalise configurations that bring the wrist near the table.
            shoulder_over = max(0.0, q[1] - 1.30)
            wrist_z = _fk_wrist_roll_z(q[0], q[1], q[2])
            table_pen = max(0.0, ARM_LINK_MIN_Z - wrist_z)  # positive if wrist too low
            score = (e
                     + 0.08 * shoulder_over * shoulder_over
                     + 0.004 * abs(q[2])
                     + 0.010 * abs(q[3])
                     + 2.0 * table_pen)
            if best is None or score < best[2]:
                best = (q.copy(), e, score)
            if e < 0.008 and wrist_z >= ARM_LINK_MIN_Z:  # 8 mm AND wrist above table
                return q, e

            # Numerical Jacobian (3x4)
            J = np.zeros((3, 4), dtype=np.float64)
            for i in range(4):
                dq = q.copy()
                dq[i] += eps
                pp = _fk_tip(dq[0], dq[1], dq[2], j4, dq[3])
                J[:, i] = (pp - p) / eps

            # Damped least-squares: dq = J^T (J J^T + λ²I)^-1 e
            A = J @ J.T + (lam * lam) * np.eye(3, dtype=np.float64)
            step = J.T @ np.linalg.solve(A, err)
            step = np.clip(step, -0.30, 0.30)
            q += step

            q[0] = _clip_joint("joint_1", q[0])
            q[1] = _clip_joint("joint_2", q[1])
            q[2] = _clip_joint("joint_3", q[2])
            q[3] = _clip_joint("joint_5", q[3])

    if best is None:
        return None
    return best[0], best[1]

def compute_joints(fx, fy, fz, logger=None, roll=0.0, max_pos_err=None):
    """Compute [j1,j2,j3,j4,j5] to place fingertip at (fx,fy,fz)."""

    # Optional ML IK (disabled by default for deterministic behavior)
    if USE_ML_IK and kin_interp is not None and kin_interp.is_ready:
        j = kin_interp.get_joints(fx, fy, fz, roll=roll)
        if j is not None:
            if logger:
                logger.info(f"  [IK-ML] Used Custom Trained IK for target ({fx:.3f}, {fy:.3f}, {fz:.3f})m")
            return j, 0.0

    if fz < MIN_Z_SAFE:
        if logger:
            logger.warn(f"  IK: Target Z={fz:.3f}m is BELOW FLOOR. Clamping to {MIN_Z_SAFE:.3f}m for safety.")
        fz = MIN_Z_SAFE

    j4 = _clip_joint("joint_4", math.radians(roll))
    sol = _ik_numeric_position(fx, fy, fz, j4, logger)
    if sol is None:
        if logger:
            logger.error(f"  IK: UNREACHABLE target=({fx:.3f}, {fy:.3f}, {fz:.3f})")
        return None, None

    q, e = sol
    if max_pos_err is None:
        max_pos_err = IK_MAX_POS_ERR
    if e > max_pos_err:
        if logger:
            logger.error(
                f"  IK: rejected high-error solution ({e*1000.0:.1f} mm) for target "
                f"({fx:.3f}, {fy:.3f}, {fz:.3f})"
            )
        return None, None
    joints = [float(q[0]), float(q[1]), float(q[2]), float(j4), float(q[3])]
    p = _fk_tip(joints[0], joints[1], joints[2], joints[3], joints[4])

    # Post-IK safety: reject if wrist_roll is below table + margin.
    wrist_z = _fk_wrist_roll_z(joints[0], joints[1], joints[2])
    if wrist_z < ARM_LINK_MIN_Z:
        if logger:
            logger.warn(
                f"  IK: rejected — wrist_roll Z={wrist_z:.3f}m is below table clearance "
                f"{ARM_LINK_MIN_Z:.3f}m (would collide with table)"
            )
        return None, None

    tilt_deg = 0.0
    if logger:
        logger.info(
            f"  IK(DH-num): err={e*1000.0:.1f}mm FK=({p[0]:.3f},{p[1]:.3f},{p[2]:.3f}) "
            f"wrist_z={wrist_z:.3f} "
            f"j=[{joints[0]:+.2f},{joints[1]:+.2f},{joints[2]:+.2f},{joints[3]:+.2f},{joints[4]:+.2f}]"
        )
    return joints, tilt_deg


# ═════════════════════════════════════════════════════════════════════
# NODE
# ═════════════════════════════════════════════════════════════════════

class YoloPickNode(Node):

    def __init__(self):
        super().__init__("yolo_pick_node")
        self.get_logger().info("YOLO Pick Node starting...")

        self.cb = ReentrantCallbackGroup()
        self.bridge = CvBridge()

        # State
        self._color_img = None
        self._depth_img = None
        self._intrinsics = None
        self._detections = []
        self._det_lock = threading.Lock()
        self._picking = False
        self._running = True
        self._click_point = None
        self._segment_overlay = None
        self._segment_overlay_time = 0.0
        self._pick_request = None    # Queued pick request (dict)
        self._pick_result = None     # Pick result (dict)

        # ── Feedback-learning state ──────────────────────────────
        self._feedback_pending = False      # True when waiting for user feedback
        self._feedback_target = None        # dict with rx,ry,rz,applied_dx,applied_dy,...
        self._nn_reset_confirm = False       # True while waiting for Y/N to confirm reset
        self._feedback_choice = None        # user's choice string (set by key press)
        self._feedback_step = 0             # 0=not active, 1=yes/no, 2=adjust arrows
        self._fb_dx_cm = 0.0               # X correction being dialed in (cm)
        self._fb_dy_cm = 0.0               # Y correction being dialed in (cm)
        self._feedback_error_cm = 2.0       # (legacy, kept for compat)
        self._last_pick_outcome_text = ""   # displayed on screen
        self._last_cam_base = (0.0, 0.0, 0.0)       # pre-correction position from _cam_to_robot
        self._last_cam_correction = (0.0, 0.0)       # applied NN/grid correction

        self._calib_scale_x = 1.0
        self._calib_scale_y = 1.0
        self._calib_scale_z = 1.0
        self._calib_offset_x = DEFAULT_CALIB_OFFSET_X
        self._calib_offset_y = DEFAULT_CALIB_OFFSET_Y
        self._calib_offset_z = DEFAULT_CALIB_OFFSET_Z
        self._xy_affine = None  # 2x4 calibration matrix — loaded by _load_calibration()

        # TF2
        self.tf_buf = tf2_ros.Buffer()
        self.tf_lis = tf2_ros.TransformListener(self.tf_buf, self)
        # Initialize the advanced ObjectDetector (loads lazily within detector.py)
        self._detector = None
        if VISION_AVAILABLE:
            model_path = None
            for p in YOLO_PATHS:
                if os.path.isfile(p):
                    model_path = p
                    break
            cfg = {"detection": {
                "confidence": YOLO_CONF,
                "min_depth": MIN_DEPTH,
                "max_depth": MAX_DEPTH,
                "model_path": model_path or "yolo11n.pt",
                "target_classes": [],
            }}
            self._detector = ObjectDetector(cfg, model_path=model_path)
            self._segmenter = ClickSegmenter()
            self.get_logger().info("Advanced ObjectDetector & ClickSegmenter initialized")
        else:
            self.get_logger().error("Vision module not available!")

        # QoS — RealSense publishes RELIABLE
        qos_cam = QoSProfile(depth=1,
                              reliability=QoSReliabilityPolicy.RELIABLE,
                              durability=QoSDurabilityPolicy.VOLATILE)

        CAM = "/camera/realsense2_camera"
        self.create_subscription(CameraInfo, f"{CAM}/color/camera_info",
                                 self._info_cb, qos_cam, callback_group=self.cb)
        self.create_subscription(Image, f"{CAM}/color/image_raw",
                                 self._color_cb, qos_cam, callback_group=self.cb)
        self.create_subscription(Image, f"{CAM}/aligned_depth_to_color/image_raw",
                                 self._depth_cb, qos_cam, callback_group=self.cb)
        self.create_subscription(Image, f"{CAM}/depth/image_rect_raw",
                                 self._depth_cb, qos_cam, callback_group=self.cb)

        # Also publish annotated image for RViz
        self._img_pub = self.create_publisher(Image, "/yolo_image", 1)

        # Services
        self._srv_pick = self.create_service(Trigger, "~/pick", self._pick_cb)
        self._srv_calib = self.create_service(Trigger, "~/calibrate_workspace", self._calibrate_cb)
        self._arm_traj_pub = self.create_publisher(JointTrajectory, "/arm_controller/joint_trajectory", 10)
        # NOTE: Do NOT publish to /joint_states — pca9685_hardware_node is the
        # sole authority at 50Hz.  A second publisher causes RViz oscillation.

        # MoveIt2 — lazy init (only when /pick is called, saves ~1GB RAM)
        self._arm = None
        self._grip = None

        # Environment training / Calibration state
        self._calibrating = False
        self._calib_samples = []
        self._surface_z = TABLE_TOP_Z

        # Load persisted click-calibration if available
        self._load_calibration()

        self.get_logger().info("YOLO Pick Node ready ✓")
        self.get_logger().info("  /pick — pick best detected object")
        self.get_logger().info("  /calibrate_workspace — start interactive calibration")

        # Start the display+detection in a separate thread
        # (keeps OpenCV window responsive without competing with ROS callbacks)
        self._cv_thread = threading.Thread(target=self._cv_loop, daemon=True)
        self._cv_thread.start()

    # ─── Callbacks ────────────────────────────────────────────────

    def _info_cb(self, msg):
        if self._intrinsics is None:
            K = msg.k
            self._intrinsics = {"fx": K[0], "fy": K[4],
                                "ppx": K[2], "ppy": K[5]}
            self.get_logger().info(
                f"Intrinsics: fx={K[0]:.1f} fy={K[4]:.1f} "
                f"cx={K[2]:.1f} cy={K[5]:.1f}")

    def _color_cb(self, msg):
        try:
            # Bypass cv_bridge to avoid numpy 2.x _ARRAY_API crashes
            raw = np.frombuffer(msg.data, dtype=np.uint8)
            self._color_img = raw.reshape((msg.height, msg.width, 3))
        except Exception as e:
            self.get_logger().error(f"Color CB Error: {e}")

    def _depth_cb(self, msg):
        try:
            if msg.encoding in ["16UC1", "passthrough"]:
                raw = np.frombuffer(msg.data, dtype=np.uint16)
                depth_mm = raw.reshape((msg.height, msg.width))
                self._depth_img = depth_mm.astype(np.float32) * 0.001
            elif msg.encoding == "32FC1":
                raw = np.frombuffer(msg.data, dtype=np.float32)
                self._depth_img = raw.reshape((msg.height, msg.width))
        except Exception as e:
            self.get_logger().error(f"Depth CB Error: {e}")

    def _calibrate_cb(self, req, resp):
        """Service to trigger interactive camera-to-robot calibration."""
        if getattr(self, '_calibrating', False):
            resp.success, resp.message = False, "Already calibrating"
            return resp
        
        self.get_logger().info("TRAINING: Place objects at EXACTLY (0.2m, 0.0m) straight ahead, and (0.2m, -0.2m) to the right.")
        self.get_logger().info("TRAINING: Click them in that sequence.")
        
        self._calib_samples = []
        self._calibrating = True
        
        resp.success = True
        resp.message = "Calibration started. Please click the 2 known points."
        return resp

    # ═════════════════════════════════════════════════════════════════
    # OpenCV loop — runs in its OWN thread (not a ROS timer)
    # This way cv2.imshow and cv2.waitKey work properly.
    # Runs at ~2 Hz to keep Jetson memory usage low.
    # ═════════════════════════════════════════════════════════════════

    def _on_mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            # The displayed image is horizontally flipped (mirror correction
            # for downward-looking camera).  Un-flip the x coordinate so
            # all internal processing uses original pixel positions.
            img_w = self._color_img.shape[1] if self._color_img is not None else 640
            orig_x = img_w - 1 - x
            self.get_logger().info(
                f"  [CLICK] display=({x},{y}) → unflip → original=({orig_x},{y}) "
                f"(img_w={img_w})"
            )
            self._click_point = (orig_x, y)

    # ── Feedback UI helpers ──────────────────────────────────────
    def _draw_feedback_ui(self, frame):
        """Draw the 2-step feedback prompt overlay.

        Step 1: "Did it pick correctly?  Y=Yes  N=No  S=Skip"
        Step 2: Visual compass with arrow keys to dial X/Y correction in cm.
        """
        h, w = frame.shape[:2]
        overlay = frame.copy()

        if self._feedback_step == 1:
            # ── STEP 1: Yes / No / Skip ─────────────────────────
            box_top, box_bot = h // 2 - 60, h // 2 + 60
            cv2.rectangle(overlay, (40, box_top), (w - 40, box_bot), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)

            cx = w // 2
            cv2.putText(frame, "Did it pick correctly?",
                        (cx - 170, box_top + 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)
            cv2.putText(frame, "[Y] = YES, correct!",
                        (cx - 150, box_top + 65),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.putText(frame, "[N] = NO, it missed",
                        (cx - 150, box_top + 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            cv2.putText(frame, "[S] = Skip",
                        (cx - 150, box_top + 115),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

        elif self._feedback_step == 2:
            # ── STEP 2: Arrow key adjustment ────────────────────
            box_top, box_bot = h // 2 - 130, h // 2 + 140
            cv2.rectangle(overlay, (30, box_top), (w - 30, box_bot), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)

            cx = w // 2
            y0 = box_top + 30

            cv2.putText(frame, "Where should it go instead?",
                        (cx - 195, y0),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            # Instruction
            cv2.putText(frame, "Use ARROW KEYS to adjust, ENTER to confirm",
                        (cx - 230, y0 + 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

            # ── Draw compass ────────────────────────────────────
            comp_cx, comp_cy = cx, y0 + 110
            rad = 60

            # Compass circle
            cv2.circle(frame, (comp_cx, comp_cy), rad, (100, 100, 100), 2)
            cv2.circle(frame, (comp_cx, comp_cy), 4, (255, 255, 255), -1)

            # Arrow indicator showing current correction
            # X is forward(+)/back(-) in robot frame = up/down on screen
            # Y is left(+)/right(-) in robot frame = left/right on screen
            scale = 8  # pixels per cm
            ax = int(-self._fb_dy_cm * scale)   # screen X ← robot -Y
            ay = int(-self._fb_dx_cm * scale)   # screen Y ← robot -X (up=forward)
            tip_x = comp_cx + ax
            tip_y = comp_cy + ay
            arrow_color = (0, 255, 0) if (abs(self._fb_dx_cm) > 0.1 or abs(self._fb_dy_cm) > 0.1) else (100, 100, 100)
            cv2.arrowedLine(frame, (comp_cx, comp_cy), (tip_x, tip_y),
                            arrow_color, 3, tipLength=0.3)

            # Direction labels on compass
            cv2.putText(frame, "FORWARD", (comp_cx - 35, comp_cy - rad - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 200, 0), 1)
            cv2.putText(frame, "BACK", (comp_cx - 20, comp_cy + rad + 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 200, 0), 1)
            cv2.putText(frame, "LEFT", (comp_cx - rad - 55, comp_cy + 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 200, 0), 1)
            cv2.putText(frame, "RIGHT", (comp_cx + rad + 10, comp_cy + 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 200, 0), 1)

            # ── Show current values ─────────────────────────────
            dx_str = f"X (fwd/back): {self._fb_dx_cm:+.1f} cm"
            dy_str = f"Y (left/right): {self._fb_dy_cm:+.1f} cm"
            x_color = (0, 255, 0) if abs(self._fb_dx_cm) > 0.1 else (150, 150, 150)
            y_color = (0, 255, 0) if abs(self._fb_dy_cm) > 0.1 else (150, 150, 150)

            cv2.putText(frame, dx_str, (cx - 120, comp_cy + rad + 45),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, x_color, 2)
            cv2.putText(frame, dy_str, (cx - 120, comp_cy + rad + 72),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, y_color, 2)

            # Key hints
            cv2.putText(frame, "Arrow UP/DOWN = X   Arrow LEFT/RIGHT = Y   Step=0.5cm",
                        (cx - 260, comp_cy + rad + 98),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (160, 160, 160), 1)
            cv2.putText(frame, "ENTER = Confirm    ESC = Cancel",
                        (cx - 150, comp_cy + rad + 118),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (160, 160, 160), 1)

    def _handle_feedback_key(self, key):
        """Process a keypress while feedback is pending (2-step flow)."""
        ch = chr(key).lower() if 32 <= key < 127 else ''

        # ── STEP 1: Yes / No / Skip ─────────────────────────────
        if self._feedback_step == 1:
            if ch == 'y':
                # Correct pick! Record the applied correction as the right one.
                self.get_logger().info("Feedback: CORRECT")
                if _nn_correction is not None and self._feedback_target is not None:
                    ft = self._feedback_target
                    # The correction already applied was exactly right.
                    # Record it as the total correction for this base position.
                    total_dx_cm = ft.get("applied_dx", 0.0) * 100.0
                    total_dy_cm = ft.get("applied_dy", 0.0) * 100.0
                    _nn_correction.record_feedback_direct(
                        ft["rx"], ft["ry"], ft["rz"],
                        total_dx_cm, total_dy_cm,
                        px=ft.get("px"), py=ft.get("py"),
                        depth=ft.get("depth"), joints=ft.get("joints")
                    )
                self._last_pick_outcome_text = "CORRECT"
                self._feedback_pending = False
                self._feedback_choice = 'correct'
                return
            elif ch == 'n':
                # Missed → go to step 2
                self._feedback_step = 2
                self._fb_dx_cm = 0.0
                self._fb_dy_cm = 0.0
                self.get_logger().info("Feedback: MISSED → use arrow keys to set correction")
                return
            elif ch == 's' or key == 27:  # S or ESC
                self.get_logger().info("Feedback skipped.")
                self._feedback_pending = False
                self._feedback_choice = 'skip'
                self._last_pick_outcome_text = "SKIPPED"
                return

        # ── STEP 2: Arrow key adjustment ────────────────────────
        elif self._feedback_step == 2:
            STEP = 0.5  # cm per arrow press

            # Arrow keys in OpenCV: 0=up, 1=down, 2=left, 3=right
            # But they come as special keys 82/84/81/83 on Linux
            if key == 82:    # UP arrow → more forward (+X)
                self._fb_dx_cm = min(self._fb_dx_cm + STEP, 10.0)
            elif key == 84:  # DOWN arrow → more backward (-X)
                self._fb_dx_cm = max(self._fb_dx_cm - STEP, -10.0)
            elif key == 81:  # LEFT arrow → more left (+Y)
                self._fb_dy_cm = min(self._fb_dy_cm + STEP, 10.0)
            elif key == 83:  # RIGHT arrow → more right (-Y)
                self._fb_dy_cm = max(self._fb_dy_cm - STEP, -10.0)
            elif key == 13 or key == 10:  # ENTER → confirm
                self.get_logger().info(
                    f"Feedback confirmed: dX={self._fb_dx_cm:+.1f}cm dY={self._fb_dy_cm:+.1f}cm"
                )
                if _nn_correction is not None and self._feedback_target is not None:
                    ft = self._feedback_target
                    # TOTAL correction = what was already applied + user's new delta.
                    # This is recorded against the BASE (pre-correction) position
                    # so the grid cell is consistent across attempts.
                    total_dx_cm = ft.get("applied_dx", 0.0) * 100.0 + self._fb_dx_cm
                    total_dy_cm = ft.get("applied_dy", 0.0) * 100.0 + self._fb_dy_cm
                    _nn_correction.record_feedback_direct(
                        ft["rx"], ft["ry"], ft["rz"],
                        total_dx_cm, total_dy_cm,
                        px=ft.get("px"), py=ft.get("py"),
                        depth=ft.get("depth"), joints=ft.get("joints")
                    )
                    self.get_logger().info(
                        f"NN total correction at base: dX={total_dx_cm:+.1f}cm dY={total_dy_cm:+.1f}cm "
                        f"(applied={ft.get('applied_dx',0)*100:+.1f}+{self._fb_dx_cm:+.1f}, "
                        f"{ft.get('applied_dy',0)*100:+.1f}+{self._fb_dy_cm:+.1f}) "
                        f"| samples: {_nn_correction.sample_count}"
                    )
                self._last_pick_outcome_text = (
                    f"dX={self._fb_dx_cm:+.1f} dY={self._fb_dy_cm:+.1f}cm"
                )
                self._feedback_pending = False
                self._feedback_choice = 'adjusted'
                return
            elif key == 27:  # ESC → cancel
                self.get_logger().info("Feedback cancelled.")
                self._feedback_pending = False
                self._feedback_choice = 'skip'
                self._last_pick_outcome_text = "CANCELLED"
                return
            elif ch == 'r':  # R → reset to 0,0
                self._fb_dx_cm = 0.0
                self._fb_dy_cm = 0.0

    def _handle_nn_reset_key(self, key):
        """Handle the D-key NN data reset flow (2-step confirmation)."""
        ch = chr(key).lower() if 32 <= key < 127 else ''

        if self._nn_reset_confirm:
            # Waiting for Y / N confirmation
            if ch == 'y':
                if _nn_correction is not None:
                    cleared = _nn_correction.reset()
                    self.get_logger().info(
                        f"NN DATA RESET: cleared {cleared} feedback samples, "
                        "grid, and weights. Starting fresh!")
                    self._last_pick_outcome_text = f"NN RESET ({cleared} samples cleared)"
                else:
                    self.get_logger().warn("No NN correction module loaded.")
                self._nn_reset_confirm = False
            elif ch == 'n' or key == 27:  # N or ESC
                self.get_logger().info("NN reset cancelled.")
                self._nn_reset_confirm = False
        else:
            # D key starts the confirmation
            if ch == 'd':
                count = _nn_correction.sample_count if _nn_correction else 0
                self.get_logger().info(
                    f"NN reset requested ({count} samples). "
                    "Press Y to confirm, N to cancel.")
                self._nn_reset_confirm = True

    def _draw_click_overlay(self, frame):
        """Draw last click world XYZ persistently on the frame.
        
        NOTE: frame is already horizontally flipped for display, so we
        mirror the stored pixel x-coordinate before drawing.
        """
        if not hasattr(self, '_last_click_info'):
            return
        info = self._last_click_info
        if time.time() - info['t'] > 10.0:
            return  # Fade after 10 seconds

        orig_px, py = info['pixel']
        rx, ry, rz = info['world']

        # Mirror x to match the flipped display frame
        img_w = frame.shape[1]
        px = img_w - 1 - orig_px

        # Draw white circle at click pixel
        cv2.circle(frame, (px, py), 8, (255, 255, 255), 2)
        cv2.circle(frame, (px, py), 2, (0, 255, 255), -1)

        # Build text lines
        dist_cm = math.sqrt(rx**2 + ry**2) * 100.0
        angle_deg = math.degrees(math.atan2(ry, rx))
        # Positive angle = LEFT, Negative angle = RIGHT (robot convention)
        if angle_deg > 1.0:
            dir_str = f"LEFT ({angle_deg:+.1f}°)"
        elif angle_deg < -1.0:
            dir_str = f"RIGHT ({angle_deg:+.1f}°)"
        else:
            dir_str = f"CENTER ({angle_deg:+.1f}°)"

        lines = [
            f"CLICK @ pixel ({px}, {py})",
            f"  X={rx:+.3f}m  Y={ry:+.3f}m  (Y+offset={Y_OFFSET:+.3f})",
            f"  Dist={dist_cm:.1f}cm  Dir: {dir_str}",
            f"  Z={rz:.3f}m  Depth={info['depth']:.3f}m",
        ]

        # Semi-transparent black box at bottom
        box_y = frame.shape[0] - 40 - len(lines) * 22
        cv2.rectangle(frame, (0, box_y - 8), (440, frame.shape[0] - 35), (0, 0, 0), -1)
        for i, line in enumerate(lines):
            color = (0, 255, 255) if i == 0 else (0, 255, 0)
            cv2.putText(frame, line, (8, box_y + i * 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)

        # Arrow from click to info box
        cv2.line(frame, (px, py), (8, box_y), (255, 255, 0), 1)

    def _cv_loop(self):
        """Dedicated thread for OpenCV display + YOLO detection."""
        cv2.namedWindow("YOLO Vision")
        cv2.setMouseCallback("YOLO Vision", self._on_mouse)
        
        while self._running and rclpy.ok():
            if self._color_img is None:
                # Show waiting screen
                blank = np.zeros((480, 640, 3), dtype=np.uint8)
                cv2.putText(blank, "Waiting for camera...", (100, 230),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 200, 255), 2)
                cv2.putText(blank, "Check RealSense USB connection", (80, 280),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (150, 150, 150), 1)
                cv2.imshow("YOLO Vision", blank)
                cv2.waitKey(500)
                continue

            frame = self._color_img.copy()

            # Handle interactive click-to-pick
            if self._click_point is not None and not self._picking:
                cx, cy = self._click_point
                self._click_point = None
                
                if getattr(self, '_segmenter', None) is None:
                    self.get_logger().warn("Click ignored: segmenter not initialized")
                elif self._depth_img is None:
                    self.get_logger().warn(
                        "Click ignored: NO DEPTH FRAMES from camera! "
                        "Check USB cable / replug RealSense.")
                elif self._intrinsics is None:
                    self.get_logger().warn("Click ignored: camera intrinsics not yet received")
                elif getattr(self, '_segmenter', None) is not None and self._depth_img is not None and self._intrinsics is not None:
                    try:
                        self.get_logger().info(f"Segmenting at ({cx}, {cy})...")
                        res = self._segmenter.segment_at_point(frame.copy(), cx, cy)
                        if res is not None:
                            # Cache the segmentation overlay for 3 seconds
                            self._segment_overlay = res.overlay.copy()
                            self._segment_overlay_time = time.time()
                            
                            px, py = res.center_px
                            
                            # Depth lookup: use a small region around the center of the
                            # mask (not the entire mask) for more accurate depth.
                            # This avoids edge depth artifacts and table-floor bleed.
                            mask_bool = res.mask > 0
                            h_img, w_img = self._depth_img.shape[:2]

                            # Create a tight 15x15 patch around the mask centroid
                            patch_r = 7
                            y_lo = max(0, py - patch_r)
                            y_hi = min(h_img, py + patch_r + 1)
                            x_lo = max(0, px - patch_r)
                            x_hi = min(w_img, px + patch_r + 1)
                            center_patch = self._depth_img[y_lo:y_hi, x_lo:x_hi]
                            center_mask = mask_bool[y_lo:y_hi, x_lo:x_hi]
                            depth_vals = center_patch[center_mask]

                            # Fallback to full mask if center patch has too few valid pixels
                            if len(depth_vals[
                                (depth_vals > MIN_DEPTH) & (depth_vals < MAX_DEPTH)
                            ]) < 5:
                                depth_vals = self._depth_img[mask_bool]

                            valid = depth_vals[(depth_vals > MIN_DEPTH) & (depth_vals < MAX_DEPTH)]
                            if len(valid) > 0:
                                d = float(np.median(valid))
                                K = self._intrinsics
                                x_cam = (px - K["ppx"]) * d / K["fx"]
                                y_cam = (py - K["ppy"]) * d / K["fy"]
                                self.get_logger().info(
                                    f"  [CLICK-DEBUG] orig_px=({px},{py}) ppx={K['ppx']:.1f} "
                                    f"fx={K['fx']:.1f} depth={d:.3f}m → "
                                    f"x_cam={x_cam:+.4f} y_cam={y_cam:+.4f}"
                                )
                                robot = self._cam_to_robot(x_cam, y_cam, d,
                                                           cam_px=px, cam_py=py)
                                
                                if robot is not None:
                                    rx, ry, rz = robot
                                    
                                    # ── Store for persistent XYZ overlay ──────
                                    self._last_click_info = {
                                        'pixel': (px, py),
                                        'world': (rx, ry, rz),
                                        'depth': d,
                                        't': time.time(),
                                    }
                                    # ─────────────────────────────────────────
                                else:
                                    self.get_logger().warn(
                                        "⚠ Camera reading rejected by safety bounds. "
                                        "Try clicking the center of the object.")

                                if robot is not None:
                                    rx, ry, rz = robot
                                    # Handle Calibration Clicks
                                    if self._calibrating:
                                        self._calib_samples.append({
                                            "cam": (px, py), 
                                            "depth": d,
                                            "robot": (rx, ry, rz),
                                            "raw_robot": self._cam_to_robot(x_cam, y_cam, d, apply_calib=False)
                                        })
                                        self.get_logger().info(f"Captured calibration point {len(self._calib_samples)}/2")
                                        if len(self._calib_samples) >= 2:
                                            self._finalize_calibration()
                                    else:
                                        # Normal Pick — store base (pre-correction) coords
                                        # so feedback is recorded against the right grid cell
                                        base = getattr(self, '_last_cam_base', (rx, ry, rz))
                                        corr = getattr(self, '_last_cam_correction', (0.0, 0.0))
                                        self._pick_request = {
                                            "x": rx, "y": ry, "z": rz, 
                                            "name": "ClickSegment",
                                            "roll": 0.0,
                                            "px": px, "py": py,
                                            "base_rx": base[0], "base_ry": base[1], "base_rz": base[2],
                                            "applied_dx": corr[0], "applied_dy": corr[1],
                                        }
                                        self._picking = True
                                        angle_deg = math.degrees(math.atan2(ry, rx))
                                        dist_cm = math.sqrt(rx**2 + ry**2) * 100
                                        lr = "LEFT" if angle_deg > 1 else ("RIGHT" if angle_deg < -1 else "CENTER")
                                        self.get_logger().info(
                                            f"🌟 [CLICK-TO-PICK] Depth={d:.3f}m | Tgt: [{rx:.3f}, {ry:.3f}, {rz:.3f}]m "
                                            f"| {dist_cm:.1f}cm {lr} ({angle_deg:+.1f}°)"
                                        )
                            else:
                                self.get_logger().warn("Invalid depth at segment centroid")
                    except Exception as e:
                        self.get_logger().error(f"Click pick failed: {e}")

            # Run vision detection (only if not currently picking)
            dets = []
            # YOLO AUTO-DETECTION temporarily DISABLED per user request (Segment ONLY)
            # if (self._detector is not None and self._intrinsics is not None
            #         and self._depth_img is not None and not self._picking):
            #     try:
            #         dets = self._detect(frame, self._depth_img)
            #     except Exception as e:
            #         self.get_logger().warn(f"Detection: {e}")

            with self._det_lock:
                self._detections = dets

            # ── Draw detections ──────────────────────────────────
            for i, det in enumerate(dets):
                x1, y1, x2, y2 = det["bbox"]
                rx, ry, rz = det["robot_xyz"]
                label = f"{det['name']} {det['conf']:.0%}"
                coords = f"[{rx:.3f}, {ry:.3f}, {rz:.3f}]m"

                # Green bounding box
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                # Label with green background
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.rectangle(frame, (x1, y1 - th - 10), (x1 + tw + 4, y1), (0, 180, 0), -1)
                cv2.putText(frame, label, (x1 + 2, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

                # 3D robot coordinates in yellow
                cv2.putText(frame, coords, (x1, y2 + 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

                # Center dot
                cx, cy = det["center"]
                cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)

            # ── Flip FIRST, then draw all overlays so text reads correctly ─
            # The downward-looking camera produces a horizontally mirrored
            # image.  Flip the raw frame (and segment overlay) before
            # drawing any text/UI so everything is readable.
            display_frame = cv2.flip(frame, 1)
            if self._segment_overlay is not None:
                if time.time() - self._segment_overlay_time < 3.0:
                    display_frame = cv2.flip(self._segment_overlay, 1)
                else:
                    self._segment_overlay = None

            # ── Draw flipped detection boxes ─────────────────────
            img_w = display_frame.shape[1]
            for i, det in enumerate(dets):
                x1, y1, x2, y2 = det["bbox"]
                # Mirror box x-coords to match the flipped frame
                fx1 = img_w - 1 - x2
                fx2 = img_w - 1 - x1
                rx, ry, rz = det["robot_xyz"]
                label = f"{det['name']} {det['conf']:.0%}"
                coords = f"[{rx:.3f}, {ry:.3f}, {rz:.3f}]m"
                cv2.rectangle(display_frame, (fx1, y1), (fx2, y2), (0, 255, 0), 2)
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.rectangle(display_frame, (fx1, y1 - th - 10), (fx1 + tw + 4, y1), (0, 180, 0), -1)
                cv2.putText(display_frame, label, (fx1 + 2, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                cv2.putText(display_frame, coords, (fx1, y2 + 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
                cx, cy = det["center"]
                cv2.circle(display_frame, (img_w - 1 - cx, cy), 5, (0, 0, 255), -1)

            # ── Draw click XYZ overlay ──────────────────────────
            self._draw_click_overlay(display_frame)

            # ── Feedback UI overlay (after pick) ─────────────────
            if self._feedback_pending and ASK_FEEDBACK_AFTER_PICK:
                self._draw_feedback_ui(display_frame)

            # ── Status bar ───────────────────────────────────────
            if self._feedback_pending and self._feedback_step == 1:
                status = "FEEDBACK: Y=Correct  N=Missed  S=Skip"
                color = (0, 255, 255)
            elif self._feedback_pending and self._feedback_step == 2:
                status = f"ADJUST: Arrow keys (+0.5cm)  dX={self._fb_dx_cm:+.1f}  dY={self._fb_dy_cm:+.1f}  ENTER=OK"
                color = (0, 200, 255)
            elif self._picking:
                status = ">>> PICKING... <<<"
                color = (0, 0, 255)
            elif dets:
                status = f"Detected: {len(dets)} objects | Click to grab"
                color = (0, 255, 0)
            else:
                nn_txt = ""
                if _nn_correction and _nn_correction.is_ready:
                    nn_txt = f" | NN:{_nn_correction.sample_count}s [D=Reset]"
                elif _nn_correction:
                    nn_txt = f" | NN:{_nn_correction.sample_count}s (learning) [D=Reset]"
                status = f"Scanning... Click any object to segment!{nn_txt}"
                color = (200, 200, 200)

            if self._last_pick_outcome_text:
                status += f" | Last: {self._last_pick_outcome_text}"

            if self._depth_img is None:
                status = "!! NO DEPTH - Replug RealSense USB !!"
                color = (0, 0, 255)
                # Draw large red warning in center of frame
                cv2.putText(display_frame, "NO DEPTH FRAMES", (100, 260),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
                cv2.putText(display_frame, "Replug RealSense USB cable", (80, 310),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 100, 255), 2)

            # ── NN reset confirmation banner ─────────────────────
            if self._nn_reset_confirm:
                status = "RESET NN DATA? Press Y=Yes N=Cancel"
                color = (0, 0, 255)

            cv2.rectangle(display_frame, (0, 0), (640, 40), (0, 0, 0), -1)
            cv2.putText(display_frame, status, (10, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

            # Show window
            cv2.imshow("YOLO Vision", display_frame)
            key = cv2.waitKey(30) & 0xFF  # 30ms to allow keyboard input

            # ── Handle feedback keyboard input ───────────────────
            if self._feedback_pending and key != 255:
                self._handle_feedback_key(key)

            # ── Handle NN reset hotkey (D) ───────────────────────
            elif not self._feedback_pending and not self._picking and key != 255:
                self._handle_nn_reset_key(key)

            # Also publish for RViz
            try:
                out_msg = Image()
                out_msg.header.stamp = self.get_clock().now().to_msg()
                out_msg.height = display_frame.shape[0]
                out_msg.width = display_frame.shape[1]
                out_msg.encoding = "bgr8"
                out_msg.is_bigendian = False
                out_msg.step = display_frame.shape[1] * 3
                out_msg.data = display_frame.tobytes()
                self._img_pub.publish(out_msg)
            except Exception as e:
                self.get_logger().error(f"Publish Error: {e}")

            # Process frames as fast as possible
            # (No artificial sleep throttle)

        cv2.destroyAllWindows()

    # ─── Detection ────────────────────────────────────────────────

    def _detect(self, color, depth):
        if not VISION_AVAILABLE or self._detector is None or self._intrinsics is None:
            return []
            
        K = self._intrinsics
        
        class DummyCam:
            def deproject_pixel(self, cx, cy, d):
                return ((cx - K["ppx"]) * d / K["fx"],
                        (cy - K["ppy"]) * d / K["fy"],
                        d)
                        
        # Use advanced depth-refinement detector
        try:
            obj_dets = self._detector.detect_with_depth_refinement(color, depth, DummyCam())
        except Exception as e:
            self.get_logger().error(f"Detector failed: {e}")
            return []
        
        dets = []
        for d in obj_dets:
            x_cam, y_cam, z_cam = d.position_camera
            robot = self._cam_to_robot(x_cam, y_cam, z_cam)
            if robot is None:
                continue
                
            dets.append({
                "name": d.class_name,
                "conf": d.confidence,
                "bbox": d.bbox,
                "center": tuple(d.center_px),
                "depth": d.depth_m,
                "robot_xyz": robot,
            })

        if dets:
            best = max(dets, key=lambda d: d["conf"])
            rx, ry, rz = best["robot_xyz"]
            self.get_logger().info(
                f"🌟 [NEW VISION] {len(dets)} obj | {best['name']} "
                f"({best['conf']:.0%}) → [{rx:.3f}, {ry:.3f}, {rz:.3f}]m [Depth: {best['depth']:.3f}m]")
            
            # --- Environment Training Logic ---
            # Calibration logic handled entirely in the Click-to-Pick block now.

            # Surface detection (Floor Plane)
            # Take a depth slice far from any objects to find the table
            self._detect_surface(depth)

        return dets

    def _detect_surface(self, depth):
        """Estimate the Z-height of the table surface using RANSAC-like median."""
        # Sample points in front of the arm base
        h, w = depth.shape
        roi = depth[h//2:h-50, w//4:3*w//4]
        valid = roi[(roi > MIN_DEPTH) & (roi < MAX_DEPTH)]
        if len(valid) > 100:
            avg_depth = np.median(valid)
            # Convert median depth to Z relative to base
            # For now, just track the floor depth drift
            self._surface_z = TABLE_TOP_Z # Placeholder for actual plane fit

    def _finalize_calibration(self):
        """Solve for extrinsic correction factor to align camera to robot."""
        self._calibrating = False
        if len(self._calib_samples) < 2:
            return
            
        p1 = self._calib_samples[0]["raw_robot"] # Expected (0.2, 0.0)
        p2 = self._calib_samples[1]["raw_robot"] # Expected (0.2, -0.2)
        
        # Ground truth: Point 1 is 20cm straight ahead. 
        # Point 2 is 20cm straight ahead, and 20cm to the right (-Y).
        gt1_x, gt1_y = 0.20, 0.0
        gt2_x, gt2_y = 0.20, -0.20
        
        # Calculate scaling differentials
        dx_meas = p1[0] - p2[0] # Should be ~0
        dy_meas = p1[1] - p2[1] # Should be ~+0.20
        
        if abs(dy_meas) > 0.01:
            self._calib_scale_y = (gt1_y - gt2_y) / dy_meas
            self._calib_scale_x = self._calib_scale_y  # Assume symmetric camera lens projection scaling
            
        # Offset calculation must happen AFTER applying the new scale to X
        self._calib_offset_y = gt1_y - (p1[1] * self._calib_scale_y)
        self._calib_offset_x = gt1_x - (p1[0] * self._calib_scale_x)
        # Keep current Z offset unless user explicitly calibrates Z with table fit
        self._calib_offset_z = self._calib_offset_z

        self.get_logger().info(
            f"TRAINING COMPLETE: X_off={self._calib_offset_x:.3f}, "
            f"Y_off={self._calib_offset_y:.3f}, Scale={self._calib_scale_y:.3f} ✓"
        )
        self._save_calibration()
        self._calib_samples.clear()

    def _cam_to_robot(self, x, y, z, apply_calib=True, cam_px=None, cam_py=None):
        """Convert camera optical frame coords → ground_link world coords.

        Physical camera orientation (verified by camera_calibration.json):
          Camera is mounted looking STRAIGHT DOWN with:
            - image-right (+x_opt)  →  robot LEFT  (+Y)
            - image-down  (+y_opt)  →  robot FORWARD (+X)
            - depth       (+z_opt)  →  world DOWN  (-Z)

        Geometric fallback (approximate):
            rx = CAM_ORIGIN_X + y_cam
            ry = CAM_ORIGIN_Y + x_cam
            rz = CAM_ORIGIN_Z - depth

        Affine calibration (preferred, ~0 error when available):
            [rx, ry] = T @ [x_cam, y_cam, depth, 1]

        Args:
          x: x in camera optical frame = (u - cx) * d / fx  (right in image)
          y: y in camera optical frame = (v - cy) * d / fy  (down in image)
          z: depth from camera to object (metres)
        Returns:
          (world_X, world_Y, world_Z) in ground_link frame, or None if invalid.
        """
        # 1) Preferred: TF-based conversion (camera optical frame -> ground_link)
        # Avoids manual sign mistakes and keeps real/sim transforms consistent.
        rx = ry = rz = None
        if USE_TF_CAM_TO_ROBOT:
            try:
                tfm = self.tf_buf.lookup_transform(
                    ARM_BASE_LINK, CAM_OPTICAL_FRAME, rclpy.time.Time()
                ).transform
                qx, qy, qz, qw = tfm.rotation.x, tfm.rotation.y, tfm.rotation.z, tfm.rotation.w

                # Quaternion -> rotation matrix
                r00 = 1.0 - 2.0 * (qy * qy + qz * qz)
                r01 = 2.0 * (qx * qy - qz * qw)
                r02 = 2.0 * (qx * qz + qy * qw)
                r10 = 2.0 * (qx * qy + qz * qw)
                r11 = 1.0 - 2.0 * (qx * qx + qz * qz)
                r12 = 2.0 * (qy * qz - qx * qw)
                r20 = 2.0 * (qx * qz - qy * qw)
                r21 = 2.0 * (qy * qz + qx * qw)
                r22 = 1.0 - 2.0 * (qx * qx + qy * qy)

                rx = tfm.translation.x + (r00 * x + r01 * y + r02 * z)
                ry = tfm.translation.y + (r10 * x + r11 * y + r12 * z)
                rz = tfm.translation.z + (r20 * x + r21 * y + r22 * z)
            except TransformException:
                rx = ry = rz = None

        # 2) Fallback: calibrated affine mapping for XY + geometric Z
        if rx is None:
            if USE_CALIB_XY_AFFINE and self._xy_affine is not None:
                vec = np.array([x, y, z, 1.0], dtype=np.float64)
                rx = float(self._xy_affine[0] @ vec)
                ry = float(self._xy_affine[1] @ vec)
                ry *= AFFINE_Y_SIGN
                if INVERT_WORLD_Y:
                    ry = -ry
                self.get_logger().debug("  [CAM→ROBOT] using CALIBRATED AFFINE path")
            else:
                # 3) Last-resort geometric mapping
                rx = CAM_ORIGIN_X + y   # image-down (+y_cam) → robot +X (forward)
                ry = CAM_ORIGIN_Y + (CAM_Y_SIGN * x)  # cam-right (+x) → robot +Y (left)
                if INVERT_WORLD_Y:
                    ry = -ry
                self.get_logger().debug("  [CAM→ROBOT] using GEOMETRIC FALLBACK path")
            rz = CAM_ORIGIN_Z - z   # depth below camera

        # NOTE: INVERT_WORLD_Y is applied in both affine and geometric non-TF paths.

        # Apply learned correction (scale + bias) only when explicitly enabled
        if USE_CLICK_CALIBRATION and apply_calib:
            rx = (rx * self._calib_scale_x) + self._calib_offset_x
            ry = (ry * self._calib_scale_y) + self._calib_offset_y
            rz = (rz * self._calib_scale_z) + self._calib_offset_z

        # ── Apply manual fine-tune offsets ────────────────────────
        rx += X_OFFSET
        ry += Y_OFFSET

        # ── Asymmetric left/right correction ─────────────────────
        if ry > 0:
            ry += LEFT_Y_EXTRA   # LEFT side needs extra +Y
        elif ry < 0:
            ry += RIGHT_Y_EXTRA  # RIGHT side (0 = already good)

        # ── Neural Network learned correction ─────────────────────
        # Save the base position BEFORE NN/grid correction so feedback
        # can be recorded against it (avoids cell drift).
        base_rx, base_ry = rx, ry
        nn_dx, nn_dy = 0.0, 0.0
        if USE_NN_CORRECTION and _nn_correction is not None and _nn_correction.is_ready:
            nn_dx, nn_dy = _nn_correction.predict(rx, ry, rz,
                                            px=cam_px, py=cam_py, depth=z)
            if abs(nn_dx) > 0.001 or abs(nn_dy) > 0.001:
                self.get_logger().info(
                    f"  [NN] correction: dx={nn_dx:+.4f}m dy={nn_dy:+.4f}m "
                    f"(from {_nn_correction.sample_count} feedback samples)")
                rx += nn_dx
                ry += nn_dy

        rz = max(rz, TABLE_TOP_Z)  # clamp to planning-scene table top

        # ── Safety bounds: reject wild camera readings ───────────
        if not (SAFE_WORLD_X_MIN <= rx <= SAFE_WORLD_X_MAX):
            self.get_logger().warn(
                f"  [CAM→ROBOT] REJECTED: X={rx:.3f}m outside safe range "
                f"[{SAFE_WORLD_X_MIN}, {SAFE_WORLD_X_MAX}]. Bad camera reading?")
            return None
        if not (SAFE_WORLD_Y_MIN <= ry <= SAFE_WORLD_Y_MAX):
            self.get_logger().warn(
                f"  [CAM→ROBOT] REJECTED: Y={ry:.3f}m outside safe range "
                f"[{SAFE_WORLD_Y_MIN}, {SAFE_WORLD_Y_MAX}]. Bad camera reading?")
            return None
        if not (SAFE_WORLD_Z_MIN <= rz <= SAFE_WORLD_Z_MAX):
            self.get_logger().warn(
                f"  [CAM→ROBOT] REJECTED: Z={rz:.3f}m outside safe range "
                f"[{SAFE_WORLD_Z_MIN}, {SAFE_WORLD_Z_MAX}]. Bad depth reading?")
            return None

        self.get_logger().info(
            f"  [CAM→ROBOT] cam=({x:.3f},{y:.3f},{z:.3f}) → world=({rx:.3f},{ry:.3f},{rz:.3f})",
            throttle_duration_sec=0.5)
        # Store base (pre-NN) position and applied correction for feedback tracking
        self._last_cam_base = (base_rx, base_ry, rz)
        self._last_cam_correction = (nn_dx, nn_dy)
        return (rx, ry, rz)

    def _save_calibration(self):
        """Persist click-calibration parameters without overwriting unrelated data."""
        if not USE_CLICK_CALIBRATION:
            return
        payload = {}
        if os.path.isfile(CALIB_FILE):
            try:
                with open(CALIB_FILE, "r", encoding="utf-8") as f:
                    payload = json.load(f)
            except Exception:
                payload = {}

        payload["click_calibration"] = {
            "scale_x": self._calib_scale_x,
            "scale_y": self._calib_scale_y,
            "scale_z": self._calib_scale_z,
            "offset_x": self._calib_offset_x,
            "offset_y": self._calib_offset_y,
            "offset_z": self._calib_offset_z,
            "cam_origin_x": CAM_ORIGIN_X,
            "cam_origin_y": CAM_ORIGIN_Y,
            "cam_origin_z": CAM_ORIGIN_Z,
            "updated_unix": time.time(),
        }

        try:
            with open(CALIB_FILE, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
            self.get_logger().info(f"Saved click calibration to {CALIB_FILE}")
        except Exception as e:
            self.get_logger().warn(f"Failed to save calibration: {e}")

    def _load_calibration(self):
        """Load persisted calibration parameters.

        Always loads the XY affine transform from camera_calibration.json
        (independent of click-calibration). Click-calibration scale/offset
        is only loaded when USE_CLICK_CALIBRATION is True.
        """
        # 1) Always try to load the affine transform (works with USE_CALIB_XY_AFFINE)
        self._xy_affine = None
        if os.path.isfile(CALIB_FILE):
            try:
                with open(CALIB_FILE, "r", encoding="utf-8") as f:
                    payload = json.load(f)
                t = payload.get("transform")
                if isinstance(t, list) and len(t) == 2 and all(isinstance(r, list) and len(r) == 4 for r in t):
                    self._xy_affine = np.array(t, dtype=np.float64)
                    self.get_logger().info(
                        f"Loaded XY affine transform from {CALIB_FILE} "
                        f"(USE_CALIB_XY_AFFINE={USE_CALIB_XY_AFFINE})")
            except Exception as e:
                self.get_logger().warn(f"Failed to load affine transform: {e}")

        # 2) Click calibration (scale/offset)
        if not USE_CLICK_CALIBRATION:
            self._calib_scale_x = 1.0
            self._calib_scale_y = 1.0
            self._calib_scale_z = 1.0
            self._calib_offset_x = 0.0
            self._calib_offset_y = 0.0
            self._calib_offset_z = 0.0
            mode = "AFFINE" if self._xy_affine is not None else "GEOMETRIC FALLBACK"
            self.get_logger().info(f"Click calibration disabled: using {mode} camera mapping")
            return
        if not os.path.isfile(CALIB_FILE):
            return
        try:
            with open(CALIB_FILE, "r", encoding="utf-8") as f:
                payload = json.load(f)
            c = payload.get("click_calibration", {})
            self._calib_scale_x = float(c.get("scale_x", self._calib_scale_x))
            self._calib_scale_y = float(c.get("scale_y", self._calib_scale_y))
            self._calib_scale_z = float(c.get("scale_z", self._calib_scale_z))
            self._calib_offset_x = float(c.get("offset_x", self._calib_offset_x))
            self._calib_offset_y = float(c.get("offset_y", self._calib_offset_y))
            self._calib_offset_z = float(c.get("offset_z", self._calib_offset_z))

            self.get_logger().info(
                "Loaded click calibration: "
                f"s=({self._calib_scale_x:.3f},{self._calib_scale_y:.3f},{self._calib_scale_z:.3f}) "
                f"o=({self._calib_offset_x:.3f},{self._calib_offset_y:.3f},{self._calib_offset_z:.3f})"
            )
            if self._xy_affine is not None:
                self.get_logger().info("Loaded XY affine transform from calibration file")
        except Exception as e:
            self.get_logger().warn(f"Failed to load calibration: {e}")

    # ─── Pick Service ─────────────────────────────────────────────

    def _init_moveit(self):
        """Lazy-init MoveIt2 on a SEPARATE node (required by pymoveit2).

        pymoveit2.wait_until_executed() calls rclpy.spin_once(node),
        which conflicts if the node is already being spun.
        Solution: create a standalone Node for MoveIt2 with its own executor
        in a background thread — exactly like go_to_point.py does.
        """
        if self._arm is not None:
            return True
        try:
            self.get_logger().info("Initializing MoveIt2 (separate node)...")

            # Create a dedicated node for MoveIt2
            self._moveit_node = Node("yolo_moveit")
            moveit_cb = ReentrantCallbackGroup()

            self._arm = MoveIt2(
                node=self._moveit_node,
                joint_names=ARM_JOINT_NAMES,
                base_link_name=ARM_BASE_LINK,
                end_effector_name=ARM_EE_LINK,
                group_name=ARM_GROUP,
                callback_group=moveit_cb)

            self._grip = MoveIt2(
                node=self._moveit_node,
                joint_names=GRIPPER_JOINTS,
                base_link_name=ARM_BASE_LINK,
                end_effector_name=ARM_EE_LINK,
                group_name="gripper",
                callback_group=moveit_cb)

            # Spin this node in its own background thread.
            # Use only 2 threads to avoid the rclpy waitset race condition
            # ("wait set index for feedback subscription is out of bounds").
            self._moveit_executor = MultiThreadedExecutor(num_threads=2)
            self._moveit_executor.add_node(self._moveit_node)

            def _safe_spin():
                while rclpy.ok():
                    try:
                        self._moveit_executor.spin_once(timeout_sec=0.1)
                    except Exception as e:
                        self._moveit_node.get_logger().warn(
                            f"MoveIt executor glitch (ignored): {e}"
                        )

            self._moveit_spin = threading.Thread(
                target=_safe_spin, daemon=True)
            self._moveit_spin.start()

            # Wait for action clients to connect
            self._moveit_node.create_rate(1.0).sleep()
            time.sleep(1.0)

            self._arm.max_velocity = 0.3
            self._arm.max_acceleration = 0.25
            self._arm.allowed_planning_time = 5.0
            self._arm.num_planning_attempts = 10
            self._set_arm_ompl_context()
            self._grip.max_velocity = 0.4

            self.get_logger().info("MoveIt2 ready ✓")
            self.get_logger().info(
                f"Planning mode: pipeline={OMPL_PIPELINE_ID}, planner=default"
            )
            return True
        except Exception as e:
            self.get_logger().error(f"MoveIt2 init failed: {e}")
            return False

    def _set_arm_ompl_context(self):
        if self._arm is None:
            return
        self._arm.pipeline_id = OMPL_PIPELINE_ID
        self._arm.planner_id = OMPL_PLANNER_ID

    def _pick_cb(self, req, resp):
        """Service callback — just queues a pick request.
        The actual motion runs in a separate thread (see _pick_thread_loop)
        because pymoveit2.wait_until_executed() calls rclpy.spin_once()
        internally, which deadlocks if called from inside an executor callback.
        """
        if self._picking:
            resp.success, resp.message = False, "Already picking"
            return resp

        with self._det_lock:
            dets = list(self._detections)

        if not dets:
            resp.success, resp.message = False, "No objects detected"
            return resp

        best = max(dets, key=lambda d: d["conf"])
        
        # Extract camera coordinates
        x, y, z = best["robot_xyz"]
        name = best["name"]

        # Queue the pick for the pick thread
        self._pick_request = {"x": x, "y": y, "z": z, "name": name}
        self._pick_result = None
        self._picking = True

        # Wait for the pick thread to finish (up to 60s)
        t0 = time.time()
        while self._pick_result is None and (time.time() - t0) < 60.0:
            time.sleep(0.2)

        if self._pick_result is None:
            resp.success, resp.message = False, "Pick timed out"
        elif self._pick_result["ok"]:
            resp.success = True
            resp.message = f"Picked '{name}' → home ✓"
        else:
            resp.success = False
            resp.message = self._pick_result.get("msg", "Pick failed")

        self.get_logger().info("Pick service finished — Unlocking '_picking' state")
        self._picking = False
        return resp

    def _pick_thread_loop(self):
        """Runs in a dedicated thread. Watches for pick requests and
        executes them OUTSIDE the executor — so pymoveit2's
        rclpy.spin_once() doesn't deadlock."""
        while self._running and rclpy.ok():
            if self._pick_request is None:
                time.sleep(0.1)
                continue

            req = self._pick_request
            self._pick_request = None
            name = req["name"]

            try:
                # Lazy-init MoveIt2
                if not self._init_moveit():
                    self._pick_result = {"ok": False, "msg": "MoveIt2 init failed"}
                    continue

                ok = self._do_pick_with_retry(req)
                self._pick_result = {"ok": ok, "msg": f"Picked '{name}'" if ok else f"Failed '{name}'"}

                # ── Ask for NN feedback after pick ───────────────
                if ASK_FEEDBACK_AFTER_PICK and _nn_correction is not None:
                    # Capture joint angles at the moment right after pick
                    pick_joints = self._get_current_arm_joints() if hasattr(self, '_moveit2') and self._moveit2 else []
                    # Use the BASE (pre-NN-correction) position for feedback
                    # so corrections are stored in the correct grid cell.
                    # Also track how much correction was already applied.
                    self._feedback_target = {
                        "rx": req.get("base_rx", req["x"]),
                        "ry": req.get("base_ry", req["y"]),
                        "rz": req.get("base_rz", req["z"]),
                        "applied_dx": req.get("applied_dx", 0.0),
                        "applied_dy": req.get("applied_dy", 0.0),
                        "px": req.get("px", 0), "py": req.get("py", 0),
                        "depth": req.get("z", 0.0),
                        "joints": pick_joints,
                    }
                    self._feedback_choice = None
                    self._feedback_step = 1   # start at step 1: yes/no
                    self._fb_dx_cm = 0.0
                    self._fb_dy_cm = 0.0
                    self._feedback_pending = True
                    self.get_logger().info(
                        "Waiting for pick feedback: Y=correct, N=missed, S=skip"
                    )
                    # Block pick thread until user responds (CV loop handles key)
                    t0 = time.time()
                    while self._feedback_pending and (time.time() - t0 < 60.0):
                        time.sleep(0.2)
                    if self._feedback_pending:
                        self.get_logger().warn("Feedback timeout (60s). Skipping.")
                        self._feedback_pending = False

            except Exception as e:
                self.get_logger().error(f"Pick error: {e}")
                self._pick_result = {"ok": False, "msg": f"Error: {e}"}
            finally:
                # Always unlock picking state, even if IK failed
                self.get_logger().info("Thread pick attempt concluded — resetting state")
                self._picking = False

    def _do_pick_with_retry(self, req):
        """Pick using analytical IK with feedback loop to verify if object was actually picked."""
        px, py = req.get("px"), req.get("py")
        x, y, z, roll = req["x"], req["y"], req["z"], req.get("roll", 0.0)
        name = req["name"]

        GRIPPER_GRIPPED_THRESH = 0.10
        GRIPPER_MISSED_THRESH  = 0.20

        for attempt in range(1, MAX_PICK_RETRIES + 1):
            self.get_logger().info(f"==== PICK ATTEMPT {attempt}/{MAX_PICK_RETRIES} ====")
            # Always start from a known safe state to avoid base/table collisions.
            self._go_home_safe()
            self._go_pre_pick_safe()

            ok, gripper_pos, hover_joints = self._execute_pick_sequence(
                x, y, z, roll, px=req.get("px"), py=req.get("py")
            )
            if not ok:
                self.get_logger().error("Pick sequence aborted due to motion/planning failure.")
                self._go_home_safe()
                return False

            if gripper_pos is not None:
                self.get_logger().info(f"  Gripper joint_6 = {gripper_pos:.4f}")
                if gripper_pos < GRIPPER_GRIPPED_THRESH:
                    self.get_logger().info("  GRIPPED! Moving to drop...")
                    # Success
                    self._go_home_safe()
                    return True
                elif gripper_pos >= GRIPPER_MISSED_THRESH:
                    self.get_logger().warn("  MISSED! Gripper closed empty.")
                    # Return HOME to see camera
                    self._go_home_safe()
                    time.sleep(1.0)
                    
                    if attempt < MAX_PICK_RETRIES:
                        # Verify from camera
                        if px is not None and py is not None and getattr(self, '_segmenter', None) is not None and self._color_img is not None:
                            self.get_logger().info("  Verifying from camera...")
                            time.sleep(VERIFY_WAIT)
                            try:
                                res = self._segmenter.segment_at_point(self._color_img.copy(), px, py)
                                if res is not None:
                                    npx, npy = res.center_px
                                    K = self._intrinsics
                                    mask_bool = res.mask > 0
                                    depth_vals = self._depth_img[mask_bool]
                                    valid = depth_vals[(depth_vals > MIN_DEPTH) & (depth_vals < MAX_DEPTH)]
                                    if len(valid) > 0:
                                        d = float(np.median(valid))
                                        x_cam = (npx - K["ppx"]) * d / K["fx"]
                                        y_cam = (npy - K["ppy"]) * d / K["fy"]
                                        robot = self._cam_to_robot(x_cam, y_cam, d)
                                        if robot is not None:
                                            nx, ny, nz = robot
                                            shift = math.sqrt((nx - x)**2 + (ny - y)**2)
                                            if shift < VERIFY_TOLERANCE:
                                                self.get_logger().info(f"  Object still there! Shift: {shift*100:.1f}cm. Retargeting.")
                                                x, y, z, roll = nx, ny, nz, 0.0
                                                continue
                            except Exception as e:
                                self.get_logger().error(f"  Camera verify failed: {e}")
                                
                        self.get_logger().info("  Retrying at same position...")
                        continue
                else:
                    self.get_logger().info("  Ambiguous grip. Assuming success...")
                    self._go_home_safe()
                    return True
            else:
                self.get_logger().warn("  No gripper state. Treating as failure to avoid unsafe retries.")
                self._go_home_safe()
                return False
                
        self.get_logger().error("Pick failed after max retries.")
        self._go_home_safe()
        return False

    def _measure_robot_from_click(self, px, py):
        """Re-measure object 3D position from the current camera frame at click pixel."""
        if px is None or py is None:
            return None
        if self._intrinsics is None or self._depth_img is None or self._color_img is None:
            return None
        if getattr(self, "_segmenter", None) is None:
            return None

        try:
            res = self._segmenter.segment_at_point(self._color_img.copy(), int(px), int(py))
            if res is None:
                return None

            cx, cy = res.center_px
            mask_bool = res.mask > 0
            depth_vals = self._depth_img[mask_bool]
            valid = depth_vals[(depth_vals > MIN_DEPTH) & (depth_vals < MAX_DEPTH)]
            if len(valid) == 0:
                return None

            d = float(np.median(valid))
            K = self._intrinsics
            x_cam = (cx - K["ppx"]) * d / K["fx"]
            y_cam = (cy - K["ppy"]) * d / K["fy"]
            return self._cam_to_robot(x_cam, y_cam, d)
        except Exception as e:
            self.get_logger().warn(f"Re-measure from click failed: {e}")
            return None

    def _move_arm_pose(self, x, y, z, mode="PTP"):
        """OMPL-only pose planning with orientation retries for better IK success.
        NOTE: MoveIt controls wrist_pitch_link, but our IK targets the FINGERTIP.
        We must offset Z by TIP_DZ so OMPL sends the wrist to the correct height."""
        if USE_DIRECT_IK_EXECUTION:
            return self._move_arm_xyz(x, y, z, roll=0.0)

        # Offset: wrist should be TIP_DZ above the fingertip target (top-down approach).
        wrist_z = z + TIP_DZ
        self.get_logger().info(
            f"Pose fallback: fingertip target z={z:.3f} → wrist target z={wrist_z:.3f}")

        self._set_arm_ompl_context()
        # Try 3 orientations for better IK coverage.
        for qi, quat_xyzw in enumerate(_quat_candidates_for_target(x, y)[:3], start=1):
            time.sleep(0.3)  # settle between planning attempts
            self._arm.move_to_pose(
                position=[float(x), float(y), float(wrist_z)],
                quat_xyzw=quat_xyzw,
                cartesian=False,
                tolerance_position=0.025,
                tolerance_orientation=3.14,
            )
            if bool(self._arm.wait_until_executed()):
                if qi > 1:
                    self.get_logger().info(
                        f"Pose solved with pipeline={OMPL_PIPELINE_ID}, orientation candidate={qi}"
                    )
                time.sleep(0.3)
                return True
        return False

    def _send_arm_joint_target(self, joints, duration_s=ARM_DIRECT_MOVE_TIME):
        current = self._get_current_arm_joints()
        msg = JointTrajectory()
        msg.joint_names = ARM_JOINT_NAMES
        goal = [float(v) for v in joints]

        if current is None:
            # No live state: fallback to a single-point command.
            pt = JointTrajectoryPoint()
            pt.positions = goal
            pt.time_from_start = Duration(
                sec=int(duration_s), nanosec=int((duration_s % 1.0) * 1e9)
            )
            msg.points = [pt]
            n_pts = 1
        else:
            max_delta = max(abs(g - c) for g, c in zip(goal, current))
            # More waypoints for smoother motion (smaller step size)
            n_pts = max(10, min(80, int(math.ceil(max_delta / ARM_DIRECT_MAX_STEP_RAD))))
            # Guarantee minimum 2.5s + proportional to max joint travel
            total_time = max(duration_s, 2.5 + 1.5 * max_delta)
            for i in range(1, n_pts + 1):
                # S-curve profile: smooth acceleration and deceleration
                # Using smoothstep (3t²-2t³) instead of linear interpolation
                t_frac = float(i) / float(n_pts)
                a = t_frac * t_frac * (3.0 - 2.0 * t_frac)
                pt = JointTrajectoryPoint()
                pt.positions = [c + a * (g - c) for c, g in zip(current, goal)]
                t = total_time * t_frac
                pt.time_from_start = Duration(sec=int(t), nanosec=int((t % 1.0) * 1e9))
                msg.points.append(pt)
            duration_s = total_time

        self._arm_traj_pub.publish(msg)
        self.get_logger().info(
            f"Direct arm trajectory sent: {n_pts} point(s), duration={duration_s:.2f}s"
        )
        time.sleep(duration_s + 0.3)

        # Wait for pca9685_hardware_node to finish executing and update
        # its /joint_states publisher (it's the sole authority at 50Hz).
        time.sleep(0.5)
        return True

    def _get_current_arm_joints(self):
        js = self._arm.joint_state if self._arm is not None else None
        if js is None:
            return None
        pos_map = {n: p for n, p in zip(js.name, js.position)}
        if not all(j in pos_map for j in ARM_JOINT_NAMES):
            return None
        return [float(pos_map[j]) for j in ARM_JOINT_NAMES]

    def _go_home_safe(self):
        if USE_DIRECT_IK_EXECUTION:
            return self._send_arm_joint_target(HOME_JOINTS, duration_s=4.0)
        self._set_arm_ompl_context()
        time.sleep(0.5)  # let action server settle between goals
        self._arm.move_to_configuration(HOME_JOINTS)
        ok = bool(self._arm.wait_until_executed())
        time.sleep(0.5)
        if not ok:
            self.get_logger().warn("OMPL go-home failed; using direct trajectory fallback.")
            return self._send_arm_joint_target(HOME_JOINTS, duration_s=4.0)
        return True

    def _go_pre_pick_safe(self):
        if USE_DIRECT_IK_EXECUTION:
            return self._send_arm_joint_target(PRE_PICK_JOINTS, duration_s=3.5)
        self._set_arm_ompl_context()
        time.sleep(0.5)
        self._arm.move_to_configuration(PRE_PICK_JOINTS)
        ok = bool(self._arm.wait_until_executed())
        time.sleep(0.5)
        if not ok:
            self.get_logger().warn("OMPL go-pre-pick failed; using direct trajectory fallback.")
            return self._send_arm_joint_target(PRE_PICK_JOINTS, duration_s=3.5)
        return True

    def _move_arm_xyz(self, x, y, z, roll=0.0):
        """Move to XYZ; in direct mode use IK+joint_trajectory, otherwise planner pipeline."""
        if USE_DIRECT_IK_EXECUTION:
            j, _ = compute_joints(
                x, y, z, self.get_logger(), roll, max_pos_err=IK_MAX_POS_ERR_DIRECT
            )
            if j is None:
                return False
            if not (ELBOW_SAFE_MIN <= j[2] <= ELBOW_SAFE_MAX):
                self.get_logger().warn(
                    f"Rejecting IK direct move: elbow joint_3={j[2]:+.3f} outside safe range "
                    f"[{ELBOW_SAFE_MIN:+.3f}, {ELBOW_SAFE_MAX:+.3f}]"
                )
                return False
            return self._send_arm_joint_target(j)

        # OMPL joint-goal first: usually faster and more robust than pose-goal IK sampling.
        self._set_arm_ompl_context()
        j, _ = compute_joints(x, y, z, self.get_logger(), roll, max_pos_err=IK_MAX_POS_ERR)
        if j is not None and (ELBOW_SAFE_MIN <= j[2] <= ELBOW_SAFE_MAX):
            time.sleep(0.5)  # let action server settle between goals
            self._arm.move_to_configuration(j)
            if bool(self._arm.wait_until_executed()):
                time.sleep(0.5)  # settle after successful execution
                return True
            time.sleep(0.8)  # extra settle after failure before retry
            # Always fall back to direct trajectory when OMPL fails,
            # otherwise the arm gets stuck mid-sequence.
            self.get_logger().warn(
                "OMPL joint-goal failed; sending direct controller trajectory fallback."
            )
            return self._send_arm_joint_target(j)

        self.get_logger().warn(
            "Joint-goal IK path was not usable; trying OMPL pose planning fallback."
        )
        # Pose-goal fallback in OMPL mode.
        return self._move_arm_pose(x, y, z, mode="PTP")

    def _clamp_target_xy(self, x, y):
        """Project XY target to reachable annulus around joint_1."""
        dx = x - J1_X
        dy = y - J1_Y
        r = math.hypot(dx, dy)
        if r < 1e-6:
            return x, y
        if SAFE_MIN_RADIUS <= r <= SAFE_MAX_RADIUS:
            return x, y
        rc = min(max(r, SAFE_MIN_RADIUS), SAFE_MAX_RADIUS)
        s = rc / r
        xc = J1_X + dx * s
        yc = J1_Y + dy * s
        self.get_logger().warn(
            f"Target XY out of safe reach (r={r:.3f}m). Clamped to r={rc:.3f}m -> ({xc:.3f},{yc:.3f})"
        )
        return xc, yc

    def _execute_calibrated_pick(self, x, y, z, roll):
        """Execute pick using calibration-learned joint goals + OMPL motion planning.

        The calibration planner provides WHAT joint positions to reach
        (learned from demonstrations). OMPL plans HOW to get there
        (smooth, collision-free trajectories).

        Returns (ok, gripper_pos, retreat_info) — same contract as _execute_pick_sequence.
        """
        global _calib_planner
        if _calib_planner is None or not _calib_planner.is_ready:
            return None  # signal: calibration not available

        # Reload planner to pick up any new samples recorded during this session
        _calib_planner.reload()
        if not _calib_planner.is_ready:
            return None

        dist = _calib_planner.get_nearest_distance(x, y, z)
        if dist > CALIB_MAX_DISTANCE:
            self.get_logger().warn(
                f"Nearest calibration sample is {dist:.3f}m away (max {CALIB_MAX_DISTANCE}m). "
                f"Falling back to IK.")
            return None

        result = _calib_planner.plan_pick(x, y, z)
        if result is None:
            return None

        hover_joints, grasp_joints, retreat_joints = result
        self.get_logger().info(
            f"CALIBRATED PICK: nearest sample={dist:.3f}m, "
            f"method={_calib_planner.method}, samples={_calib_planner.sample_count}")
        self.get_logger().info(
            f"  Hover:  [{', '.join(f'{math.degrees(j):+.1f}' for j in hover_joints)}]")
        self.get_logger().info(
            f"  Grasp:  [{', '.join(f'{math.degrees(j):+.1f}' for j in grasp_joints)}]")
        self.get_logger().info(
            f"  Retreat:[{', '.join(f'{math.degrees(j):+.1f}' for j in retreat_joints)}]")

        # 1. Open gripper
        self.get_logger().info("1/5 Open gripper [CALIB+OMPL]")
        self._grip.move_to_configuration(GRIPPER_OPEN)
        self._grip.wait_until_executed()
        time.sleep(0.3)

        # 2. OMPL plan to HOVER (learned goal, planned path)
        self.get_logger().info("2/5 OMPL → Hover [CALIB+OMPL]")
        self._set_arm_ompl_context()
        self._arm.move_to_configuration(hover_joints)
        if not bool(self._arm.wait_until_executed()):
            self.get_logger().warn("OMPL hover plan failed; falling back to direct trajectory")
            if not self._send_arm_joint_target(hover_joints, duration_s=3.0):
                self.get_logger().error("Calibrated hover failed completely")
                return False, None, None
            time.sleep(3.3)
        else:
            time.sleep(0.3)

        # 3. Direct trajectory: Hover → Grasp (short descent, no OMPL needed)
        #    This is a small local move — direct interpolation is smoother and faster
        self.get_logger().info("3/5 Descend → Grasp [CALIB direct]")
        if not self._send_arm_joint_target(grasp_joints, duration_s=2.5):
            self.get_logger().error("Calibrated descent failed")
            return False, None, None
        time.sleep(2.8)

        # 4. Close gripper
        self.get_logger().info("4/5 Close gripper [CALIB+OMPL]")
        self._grip.move_to_configuration(GRIPPER_CLOSE)
        self._grip.wait_until_executed()
        time.sleep(0.5)

        gripper_pos = None
        js = self._grip.joint_state
        if js:
            for n, pt in zip(js.name, js.position):
                if n == 'joint_6':
                    gripper_pos = pt
                    break

        # 5. Direct trajectory: Grasp → Retreat (lift with object, keep it smooth)
        self.get_logger().info("5/5 Retreat [CALIB direct]")
        self._send_arm_joint_target(retreat_joints, duration_s=2.5)
        time.sleep(2.8)

        return True, gripper_pos, None

    def _execute_pick_sequence(self, x, y, z, roll, px=None, py=None):
        # ── Try calibrated (teach-by-demo) pick first ────────────────
        if USE_CALIBRATED_PICK:
            calib_result = self._execute_calibrated_pick(x, y, z, roll)
            if calib_result is not None:
                return calib_result
            self.get_logger().info("Calibrated pick not available; using IK pipeline.")

        # Keep a conservative floor so planner avoids table-contact goal regions.
        # 1.5cm above table top gives arm links clearance to avoid table collision.
        pick_z = max(z, TABLE_TOP_Z + 0.015)
        x, y = self._clamp_target_xy(x, y)

        # FK now includes the gripper offset (TIP_DZ=0.145), so the IK
        # targets the FINGERTIP at the object.  The wrist naturally ends up
        # ~14.5 cm above the object – no manual offset needed.
        hover_z = pick_z + 0.06  # fingertip 6 cm above object for safe hover

        self.get_logger().info(
            f"IK: pick_z={pick_z:.3f} hover_z={hover_z:.3f} "
            f"target [{x:.3f}, {y:.3f}] "
            f"({'FORWARD' if x > J1_X else 'BACK'} / {'LEFT+Y' if y > J1_Y else 'RIGHT-Y'})")

        # 1. Open gripper
        self.get_logger().info("1/5 Open gripper")
        self._grip.move_to_configuration(GRIPPER_OPEN)
        self._grip.wait_until_executed()
        time.sleep(0.3)

        # 2. Hover above object (fingertip 6-12 cm above object)
        # Only 2 heights to minimize time under load if planning fails.
        hover_ok = False
        for extra in (0.0, 0.06):
            hz = hover_z + extra
            self.get_logger().info(f"2/5 Hover above target @ fingertip_z={hz:.3f}m")
            if self._move_arm_xyz(x, y, hz, roll):
                hover_ok = True
                time.sleep(0.3)
                break
            self.get_logger().warn(f"Hover failed at z={hz:.3f}m, trying higher")

        if not hover_ok:
            self.get_logger().error("Hover motion failed at all heights")
            return False, None, None

        # 3. Descend to grasp position (fingertip at object surface)
        self.get_logger().info(f"3/5 Descend to grasp @ fingertip_z={pick_z:.3f}m")
        if not self._move_arm_xyz(x, y, pick_z, roll):
            self.get_logger().error("Descend to grasp failed")
            return False, None, (x, y, hover_z)
        time.sleep(0.25)

        # 4. Close gripper
        self.get_logger().info("4/5 Close gripper")
        self._grip.move_to_configuration(GRIPPER_CLOSE)
        self._grip.wait_until_executed()
        time.sleep(0.5)
        
        # Check feedback
        gripper_pos = None
        js = self._grip.joint_state
        if js:
            for n, pt in zip(js.name, js.position):
                if n == 'joint_6':
                    gripper_pos = pt
                    break

        # 5. Lift
        self.get_logger().info("5/5 Lift")
        retreat_z = hover_z + 0.04
        if not self._move_arm_xyz(x, y, retreat_z, roll):
            self.get_logger().error("Lift motion failed")
            return False, gripper_pos, (x, y, retreat_z)
        time.sleep(0.3)

        return True, gripper_pos, (x, y, retreat_z)


def main(args=None):
    rclpy.init(args=args)
    node = YoloPickNode()

    # Vision node executor — handles camera subs, service, timers
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()

    # Give ROS time to connect
    node.create_rate(1.0).sleep()

    # Pick thread loop runs on the main thread.
    # pymoveit2's wait_until_executed() spins the SEPARATE _moveit_node,
    # so there's no conflict with the vision executor.
    try:
        node._pick_thread_loop()
    except KeyboardInterrupt:
        pass
    finally:
        node._running = False
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()
        spin_thread.join(timeout=2.0)


if __name__ == "__main__":
    main()
