#!/usr/bin/env python3
"""
calibration_recorder.py — Teach-by-demonstration calibration for pick paths.

Workflow:
  1. Place an object at a known position in camera view.
  2. The node detects the object → gets its (x, y, z) in the robot frame.
  3. Use keyboard keys to jog the arm to the HOVER position → press "H" to record.
  4. Jog to the GRASP position → press "G" to record.
  5. Press "S" to save the sample.
  6. Repeat at different object distances / angles.
  7. Once you have ≥ 3 samples the interpolation engine can plan any pick.

Keyboard Controls:
  Joint select:  1-5 = arm joints,  6 = gripper
  Jog:           ← / → (or A / D)  = move selected joint -/+
  Speed:         ↑ / ↓ (or W / S)  = increase/decrease step size
  Record:        H = hover, G = grasp, R = retreat
  Actions:       Space = save sample, Delete = clear session
                 Home = go home, P = replay selected sample
                 D key = detect object (when no joint selected)

Data is saved to: ~/Pictures/robotic-hand/pick_calibration.json

Launch:
  ros2 run robot_controller calibration_recorder.py
  (requires pca9685_hardware_node + realsense running)
"""

import os
import json
import math
import time
import threading
import tkinter as tk
from tkinter import messagebox, ttk
from datetime import datetime

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState, Image, CameraInfo
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from builtin_interfaces.msg import Duration
from std_srvs.srv import Trigger
from cv_bridge import CvBridge

import numpy as np

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

# Import the trained planner for test picks
import sys
sys.path.insert(0, os.path.expanduser("~/Pictures/robotic-hand"))
try:
    from vision.calibrated_pick_planner import CalibratedPickPlanner
    HAS_PLANNER = True
except ImportError:
    HAS_PLANNER = False

# ═════════════════════════════════════════════════════════════════════
# CONFIG
# ═════════════════════════════════════════════════════════════════════

CALIB_FILE = os.path.expanduser("~/Pictures/robotic-hand/pick_calibration.json")

ARM_JOINTS = ["joint_1", "joint_2", "joint_3", "joint_4", "joint_5"]
GRIPPER_JOINT = "joint_6"
ALL_JOINTS = ARM_JOINTS + [GRIPPER_JOINT]

# Camera → robot geometric fallback (same as yolo_pick_node)
CAM_ORIGIN_X = 0.31
CAM_ORIGIN_Y = 0.0
CAM_ORIGIN_Z = 0.495

# Depth filter
MIN_DEPTH = 0.15
MAX_DEPTH = 1.20


class CalibrationRecorderNode(Node):
    """ROS2 node that listens to joint_states and camera for calibration recording."""

    def __init__(self):
        super().__init__("calibration_recorder")

        # ── State ────────────────────────────────────────────
        self.latest_joints = {}          # {joint_name: angle_rad}
        self.latest_joint_msg = None
        self.camera_intrinsics = None    # fx, fy, cx, cy
        self.latest_color = None         # np.ndarray BGR
        self.latest_depth = None         # np.ndarray float32 (metres)
        self._bridge = CvBridge()

        # Current recording session
        self.object_xyz = None           # (x, y, z) in robot frame
        self.object_pixel = None         # (u, v) in image
        self.hover_joints = None         # list[5] radians
        self.grasp_joints = None         # list[5] radians
        self.retreat_joints = None       # list[5] radians (optional)
        self.gripper_open_val = 0.0
        self.gripper_close_val = 0.52    # ~pulse 279 (near full close at 278)

        # Loaded calibration data
        self.samples = self._load_samples()

        # ── Subscribers ──────────────────────────────────────
        self.joint_sub = self.create_subscription(
            JointState, "/joint_states", self._joint_cb, 10)

        # RealSense topics
        self.color_sub = self.create_subscription(
            Image, "/camera/camera/color/image_raw", self._color_cb, 10)
        self.depth_sub = self.create_subscription(
            Image, "/camera/camera/aligned_depth_to_color/image_raw",
            self._depth_cb, 10)
        self.info_sub = self.create_subscription(
            CameraInfo, "/camera/camera/color/camera_info",
            self._info_cb, 10)

        # ── Publishers (for arm replay) ──────────────────────
        self.arm_pub = self.create_publisher(
            JointTrajectory, "/arm_controller/joint_trajectory", 10)
        self.grip_pub = self.create_publisher(
            JointTrajectory, "/gripper_controller/joint_trajectory", 10)

        # ── Service client for hardware home ──────────────────
        self.home_client = self.create_client(Trigger, "/pca9685_hardware_node/home")

        self.get_logger().info(f"CalibrationRecorder ready. Data file: {CALIB_FILE}")
        self.get_logger().info(f"Loaded {len(self.samples)} existing calibration samples.")

    # ── Callbacks ────────────────────────────────────────────

    def _joint_cb(self, msg: JointState):
        self.latest_joint_msg = msg
        for n, p in zip(msg.name, msg.position):
            self.latest_joints[n] = p

    def _color_cb(self, msg: Image):
        try:
            self.latest_color = self._bridge.imgmsg_to_cv2(msg, "bgr8")
        except Exception:
            pass

    def _depth_cb(self, msg: Image):
        try:
            raw = self._bridge.imgmsg_to_cv2(msg, "passthrough")
            if raw.dtype == np.uint16:
                self.latest_depth = raw.astype(np.float32) / 1000.0
            else:
                self.latest_depth = raw.astype(np.float32)
        except Exception:
            pass

    def _info_cb(self, msg: CameraInfo):
        if self.camera_intrinsics is None:
            self.camera_intrinsics = {
                "fx": msg.k[0], "fy": msg.k[4],
                "cx": msg.k[2], "cy": msg.k[5],
                "width": msg.width, "height": msg.height,
            }
            self.get_logger().info(
                f"Camera intrinsics: fx={msg.k[0]:.1f} fy={msg.k[4]:.1f} "
                f"cx={msg.k[2]:.1f} cy={msg.k[5]:.1f}")

    # ── Camera → Robot transform ─────────────────────────────

    def pixel_to_robot(self, u, v):
        """Convert pixel (u, v) + depth → robot (x, y, z)."""
        if self.latest_depth is None or self.camera_intrinsics is None:
            return None

        h, w = self.latest_depth.shape
        u_i, v_i = int(round(u)), int(round(v))
        if not (0 <= u_i < w and 0 <= v_i < h):
            return None

        # Median depth in 9×9 window for robustness
        r = 4
        y0, y1 = max(0, v_i - r), min(h, v_i + r + 1)
        x0, x1 = max(0, u_i - r), min(w, u_i + r + 1)
        patch = self.latest_depth[y0:y1, x0:x1]
        valid = patch[(patch > MIN_DEPTH) & (patch < MAX_DEPTH)]
        if len(valid) < 3:
            return None
        depth = float(np.median(valid))

        # Deproject to camera optical frame
        intr = self.camera_intrinsics
        x_cam = (u - intr["cx"]) * depth / intr["fx"]
        y_cam = (v - intr["cy"]) * depth / intr["fy"]

        # Geometric camera→robot (same as yolo_pick_node fallback)
        # Signs verified by camera_calibration.json:
        #   camera image-right (+x_cam) → robot LEFT  (+Y)
        #   camera image-down  (+y_cam) → robot FORWARD (+X)
        rx = CAM_ORIGIN_X + y_cam
        ry = CAM_ORIGIN_Y + x_cam
        rz = CAM_ORIGIN_Z - depth

        return (rx, ry, rz)

    def detect_center_object(self):
        """Get robot XYZ of the object closest to image center."""
        if self.latest_depth is None or self.camera_intrinsics is None:
            return None, None
        intr = self.camera_intrinsics
        cu, cv = intr["cx"], intr["cy"]
        result = self.pixel_to_robot(cu, cv)
        if result:
            return result, (int(cu), int(cv))
        return None, None

    # ── Joint reading ────────────────────────────────────────

    def get_arm_joints(self):
        """Return current arm joint positions as list[5]."""
        if not self.latest_joints:
            return None
        return [self.latest_joints.get(j, 0.0) for j in ARM_JOINTS]

    def get_gripper_joint(self):
        return self.latest_joints.get(GRIPPER_JOINT, 0.0)

    # ── Arm movement (replay) ────────────────────────────────

    def move_to_joints(self, joints_5, duration=2.0):
        """Send arm to the given 5-joint configuration via topic (single point, fast)."""
        msg = JointTrajectory()
        msg.joint_names = ARM_JOINTS
        pt = JointTrajectoryPoint()
        pt.positions = [float(j) for j in joints_5]
        pt.time_from_start = Duration(
            sec=int(duration),
            nanosec=int((duration % 1) * 1e9))
        msg.points.append(pt)
        self.arm_pub.publish(msg)

    def move_to_joints_smooth(self, joints_5, duration=3.0, steps=10):
        """
        Send a smooth multi-point trajectory from current position to target.
        The hardware node uses TrajectorySegment interpolation for ≥2 points,
        which gives smooth real-time motion instead of jumpy exponential approach.
        """
        current = self.get_arm_joints()
        if current is None:
            # fallback to single point
            self.move_to_joints(joints_5, duration)
            return

        msg = JointTrajectory()
        msg.joint_names = ARM_JOINTS

        for s in range(steps + 1):
            alpha = s / steps
            # Smooth acceleration/deceleration: cubic ease-in-out
            if alpha < 0.5:
                t_alpha = 4.0 * alpha * alpha * alpha
            else:
                t_alpha = 1.0 - (-2.0 * alpha + 2.0) ** 3 / 2.0

            pt = JointTrajectoryPoint()
            pt.positions = [
                float(current[i] + (joints_5[i] - current[i]) * t_alpha)
                for i in range(5)
            ]
            t = duration * (s / steps)
            pt.time_from_start = Duration(
                sec=int(t),
                nanosec=int((t % 1) * 1e9))
            msg.points.append(pt)

        self.arm_pub.publish(msg)

    def move_gripper(self, val, duration=1.0):
        """Send gripper to position via single-point topic (fast, for jogging)."""
        msg = JointTrajectory()
        msg.joint_names = [GRIPPER_JOINT]
        pt = JointTrajectoryPoint()
        pt.positions = [float(val)]
        pt.time_from_start = Duration(
            sec=int(duration),
            nanosec=int((duration % 1) * 1e9))
        msg.points.append(pt)
        self.grip_pub.publish(msg)

    def move_gripper_smooth(self, val, duration=1.5, steps=6):
        """Smooth multi-point gripper trajectory."""
        current = self.get_gripper_joint()

        msg = JointTrajectory()
        msg.joint_names = [GRIPPER_JOINT]

        for s in range(steps + 1):
            alpha = s / steps
            # Smooth ease
            if alpha < 0.5:
                t_alpha = 2.0 * alpha * alpha
            else:
                t_alpha = 1.0 - (-2.0 * alpha + 2.0) ** 2 / 2.0

            pt = JointTrajectoryPoint()
            pt.positions = [float(current + (val - current) * t_alpha)]
            t = duration * (s / steps)
            pt.time_from_start = Duration(
                sec=int(t),
                nanosec=int((t % 1) * 1e9))
            msg.points.append(pt)

        self.grip_pub.publish(msg)

    # ── Persistence ──────────────────────────────────────────

    def _load_samples(self):
        if os.path.exists(CALIB_FILE):
            try:
                with open(CALIB_FILE, "r") as f:
                    data = json.load(f)
                    if isinstance(data, list):
                        return data
            except Exception as e:
                self.get_logger().error(f"Failed to load {CALIB_FILE}: {e}")
        return []

    def save_samples(self):
        try:
            os.makedirs(os.path.dirname(CALIB_FILE), exist_ok=True)
            with open(CALIB_FILE, "w") as f:
                json.dump(self.samples, f, indent=2)
            self.get_logger().info(f"Saved {len(self.samples)} samples to {CALIB_FILE}")
        except Exception as e:
            self.get_logger().error(f"Failed to save: {e}")

    def add_sample(self, obj_xyz, hover_joints, grasp_joints, retreat_joints=None):
        """Add a calibration sample and save."""
        sample = {
            "timestamp": datetime.now().isoformat(),
            "object_xyz": list(obj_xyz),
            "object_distance": math.hypot(obj_xyz[0], obj_xyz[1]),
            "object_angle_deg": math.degrees(math.atan2(obj_xyz[1], obj_xyz[0])),
            "hover_joints": [round(j, 5) for j in hover_joints],
            "grasp_joints": [round(j, 5) for j in grasp_joints],
        }
        if retreat_joints:
            sample["retreat_joints"] = [round(j, 5) for j in retreat_joints]
        self.samples.append(sample)
        self.save_samples()
        return sample

    def delete_sample(self, index):
        if 0 <= index < len(self.samples):
            removed = self.samples.pop(index)
            self.save_samples()
            return removed
        return None


# ═════════════════════════════════════════════════════════════════════
#  KEYBOARD JOG CONFIG
# ═════════════════════════════════════════════════════════════════════

# Jog speed tiers (degrees/second) — user toggles with Up/Down arrows
JOG_SPEEDS_DEG_S = [5.0, 10.0, 20.0, 40.0, 60.0, 90.0]
DEFAULT_SPEED_IDX = 2   # start at 20°/s

# Timer interval for continuous jog (milliseconds)
JOG_INTERVAL_MS = 50    # 20 Hz → smooth motion
JOG_TRAJ_DURATION = 0.08  # trajectory duration per tick

# Joint labels for display  (7 = XY mode)
JOINT_LABELS = ["J1:Base", "J2:Shoulder", "J3:Elbow", "J4:WristRoll", "J5:WristPitch", "J6:Gripper", "XY:Reach"]


# ═════════════════════════════════════════════════════════════════════
#  GUI  (keyboard-driven)
# ═════════════════════════════════════════════════════════════════════

class CalibrationGUI:
    def __init__(self, node: CalibrationRecorderNode):
        self.node = node

        # Jog state
        self.selected_joint = 0        # 0-4 = arm joints, 5 = gripper, 6 = XY mode
        self.speed_idx = DEFAULT_SPEED_IDX
        self._jog_direction = 0        # -1, 0, +1
        self._jog_timer_id = None      # Tkinter after() ID
        self._jog_target = None        # target positions for smooth jog

        self.root = tk.Tk()
        self.root.title("Pick Calibration Recorder  [Keyboard Mode]")
        self.root.configure(bg="#1e1e2e")
        self.root.geometry("560x960")

        bg = "#1e1e2e"
        fg = "#cdd6f4"
        accent = "#89b4fa"
        green = "#a6e3a1"
        red = "#f38ba8"
        yellow = "#f9e2af"
        orange = "#fab387"
        surface = "#313244"
        font = ("Segoe UI", 10)
        font_bold = ("Segoe UI", 10, "bold")
        font_big = ("Segoe UI", 13, "bold")
        mono = ("Courier", 9)
        mono_sm = ("Courier", 8)
        btn_style = dict(font=font_bold, relief="flat", bd=0, padx=12, pady=6, cursor="hand2")

        # ── Title ────────────────────────────────────────────
        tk.Label(self.root, text="Pick Calibration Recorder",
                 font=font_big, bg=bg, fg=accent).pack(pady=(8, 2))

        # ── Keybindings help ─────────────────────────────────
        help_frame = tk.LabelFrame(self.root, text="Keyboard Controls",
                                   font=font_bold, bg=bg, fg=fg, bd=1)
        help_frame.pack(fill="x", padx=12, pady=4)

        help_text = (
            "═══ HOW TO SAVE ONE SAMPLE ═══\n"
            "  STEP 1: Type distance(cm) → click [Set Dist]\n"
            "  STEP 2: Jog arm to HOVER spot → press H\n"
            "  STEP 3: Jog arm to GRASP spot → press G\n"
            "  STEP 4: Press Enter to SAVE!\n"
            "  (repeat for different distances)\n"
            "──────────────────────────────\n"
            "  1-5  Select joint   6  Gripper  7  XY mode\n"
            "  Hold ← →  Smooth jog  (or A/D)\n"
            "  ↑ ↓  Change speed  (or W/S)\n"
            "  7: ←→ = left/right   ↑↓ = forward/back\n"
            "  R  Optional retreat   Home  Go home"
        )
        tk.Label(help_frame, text=help_text, font=mono_sm, bg=bg, fg="#a6adc8",
                 anchor="w", justify="left").pack(fill="x", padx=5, pady=3)

        # ── Joint jog panel ──────────────────────────────────
        jog_frame = tk.LabelFrame(self.root, text="Joint Jog",
                                  font=font_bold, bg=bg, fg=fg, bd=1)
        jog_frame.pack(fill="x", padx=12, pady=4)

        # Selected joint & step indicator
        self.jog_var = tk.StringVar()
        tk.Label(jog_frame, textvariable=self.jog_var, font=("Courier", 11, "bold"),
                 bg=bg, fg=yellow, anchor="w").pack(fill="x", padx=5, pady=2)

        # All joint values display
        self.joint_var = tk.StringVar(value="Waiting for /joint_states ...")
        tk.Label(jog_frame, textvariable=self.joint_var, font=mono_sm,
                 bg=bg, fg=fg, anchor="w", justify="left").pack(fill="x", padx=5, pady=2)

        self.camera_var = tk.StringVar(value="Waiting for camera ...")
        tk.Label(jog_frame, textvariable=self.camera_var, font=mono_sm,
                 bg=bg, fg="#a6adc8", anchor="w").pack(fill="x", padx=5, pady=1)

        # ── Object detection ─────────────────────────────────
        obj_frame = tk.LabelFrame(self.root, text="Step 1: Object Position",
                                  font=font_bold, bg=bg, fg=fg, bd=1)
        obj_frame.pack(fill="x", padx=12, pady=4)

        det_row = tk.Frame(obj_frame, bg=bg)
        det_row.pack(fill="x", padx=5, pady=3)

        tk.Button(det_row, text="Detect (0)", bg=accent, fg="#1e1e2e",
                  command=self.on_detect, **btn_style).pack(side="left", padx=2)

        for label_text in ["X:", "Y:", "Z:"]:
            tk.Label(det_row, text=label_text, font=font, bg=bg, fg=fg).pack(side="left", padx=(6, 0))
            entry = tk.Entry(det_row, width=7, font=font, bg=surface, fg=fg,
                             insertbackground=fg, relief="flat", bd=3)
            entry.pack(side="left", padx=2)
            if label_text == "X:":
                self.x_entry = entry
            elif label_text == "Y:":
                self.y_entry = entry
            else:
                self.z_entry = entry

        tk.Button(det_row, text="Set XYZ", bg=surface, fg=fg,
                  command=self.on_set_manual_xyz, **btn_style).pack(side="left", padx=3)

        # Quick distance + angle entry (no camera needed)
        dist_row = tk.Frame(obj_frame, bg=bg)
        dist_row.pack(fill="x", padx=5, pady=3)
        tk.Label(dist_row, text="Dist(cm):", font=font, bg=bg, fg=fg).pack(side="left")
        self.dist_entry = tk.Entry(dist_row, width=6, font=font, bg=surface, fg=fg,
                                   insertbackground=fg, relief="flat", bd=3)
        self.dist_entry.pack(side="left", padx=2)
        tk.Label(dist_row, text="Angle(°):", font=font, bg=bg, fg=fg).pack(side="left", padx=(6, 0))
        self.angle_entry = tk.Entry(dist_row, width=6, font=font, bg=surface, fg=fg,
                                    insertbackground=fg, relief="flat", bd=3)
        self.angle_entry.insert(0, "0")
        self.angle_entry.pack(side="left", padx=2)
        tk.Button(dist_row, text="Set Dist", bg=accent, fg="#1e1e2e",
                  command=self.on_set_distance, **btn_style).pack(side="left", padx=3)

        self.obj_var = tk.StringVar(value="No object detected yet")
        tk.Label(obj_frame, textvariable=self.obj_var, font=mono,
                 bg=bg, fg=green, anchor="w").pack(fill="x", padx=5, pady=2)

        # ── Waypoint recording ───────────────────────────────
        wp_frame = tk.LabelFrame(self.root, text="Step 2: Record Waypoints  (H / G / R keys)",
                                 font=font_bold, bg=bg, fg=fg, bd=1)
        wp_frame.pack(fill="x", padx=12, pady=4)

        btn_row = tk.Frame(wp_frame, bg=bg)
        btn_row.pack(fill="x", padx=5, pady=4)

        tk.Button(btn_row, text="[H] HOVER", bg=orange, fg="#1e1e2e",
                  command=self.on_record_hover, **btn_style
                  ).pack(side="left", expand=True, fill="x", padx=2)
        tk.Button(btn_row, text="[G] GRASP", bg=red, fg="#1e1e2e",
                  command=self.on_record_grasp, **btn_style
                  ).pack(side="left", expand=True, fill="x", padx=2)
        tk.Button(btn_row, text="[R] RETREAT", bg="#cba6f7", fg="#1e1e2e",
                  command=self.on_record_retreat, **btn_style
                  ).pack(side="left", expand=True, fill="x", padx=2)

        self.wp_var = tk.StringVar(value="Hover: --   Grasp: --   Retreat: --")
        tk.Label(wp_frame, textvariable=self.wp_var, font=mono,
                 bg=bg, fg=fg, anchor="w").pack(fill="x", padx=5, pady=2)

        # ── Save / Clear ─────────────────────────────────────
        save_frame = tk.Frame(self.root, bg=bg)
        save_frame.pack(fill="x", padx=12, pady=4)

        tk.Button(save_frame, text="[Enter] Save Sample", bg=green, fg="#1e1e2e",
                  command=self.on_save, **btn_style
                  ).pack(side="left", expand=True, fill="x", padx=2)
        tk.Button(save_frame, text="[Bksp] Clear", bg=yellow, fg="#1e1e2e",
                  command=self.on_clear, **btn_style
                  ).pack(side="left", expand=True, fill="x", padx=2)
        tk.Button(save_frame, text="[Home] Home", bg=surface, fg=fg,
                  command=self.on_home, **btn_style
                  ).pack(side="left", expand=True, fill="x", padx=2)

        # ── TEST PICK (use trained model) ─────────────────
        test_frame = tk.LabelFrame(self.root, text="Step 3: Test Pick (uses trained data)",
                                   font=font_bold, bg=bg, fg=fg, bd=1)
        test_frame.pack(fill="x", padx=12, pady=4)

        test_row = tk.Frame(test_frame, bg=bg)
        test_row.pack(fill="x", padx=5, pady=3)

        tk.Label(test_row, text="Dist(cm):", font=font, bg=bg, fg=fg).pack(side="left")
        self.test_dist_entry = tk.Entry(test_row, width=6, font=font, bg=surface, fg=fg,
                                        insertbackground=fg, relief="flat", bd=3)
        self.test_dist_entry.pack(side="left", padx=2)
        tk.Label(test_row, text="Angle(°):", font=font, bg=bg, fg=fg).pack(side="left", padx=(6, 0))
        self.test_angle_entry = tk.Entry(test_row, width=6, font=font, bg=surface, fg=fg,
                                         insertbackground=fg, relief="flat", bd=3)
        self.test_angle_entry.insert(0, "0")
        self.test_angle_entry.pack(side="left", padx=2)

        tk.Button(test_row, text="TEST PICK", bg="#a6e3a1", fg="#1e1e2e",
                  command=self.on_test_pick, **btn_style).pack(side="left", padx=6)

        self.test_var = tk.StringVar(value="Enter distance → click TEST PICK to try trained model")
        tk.Label(test_frame, textvariable=self.test_var, font=mono_sm,
                 bg=bg, fg="#a6adc8", anchor="w", wraplength=520, justify="left"
                 ).pack(fill="x", padx=5, pady=2)

        # ── Saved samples list ───────────────────────────────
        list_frame = tk.LabelFrame(self.root, text=f"Saved Samples ({len(self.node.samples)})",
                                   font=font_bold, bg=bg, fg=fg, bd=1)
        list_frame.pack(fill="both", expand=True, padx=12, pady=4)
        self.list_frame_widget = list_frame

        scrollbar = tk.Scrollbar(list_frame)
        scrollbar.pack(side="right", fill="y")

        self.sample_listbox = tk.Listbox(
            list_frame, font=mono_sm, bg="#181825", fg=fg,
            selectbackground=accent, selectforeground="#1e1e2e",
            relief="flat", bd=3, height=6,
            yscrollcommand=scrollbar.set)
        self.sample_listbox.pack(fill="both", expand=True)
        scrollbar.config(command=self.sample_listbox.yview)

        list_btn_row = tk.Frame(list_frame, bg=bg)
        list_btn_row.pack(fill="x", padx=3, pady=3)

        tk.Button(list_btn_row, text="[P] Replay", bg=accent, fg="#1e1e2e",
                  command=self.on_replay_selected, **btn_style
                  ).pack(side="left", expand=True, fill="x", padx=2)
        tk.Button(list_btn_row, text="Delete", bg=red, fg="#1e1e2e",
                  command=self.on_delete_selected, **btn_style
                  ).pack(side="left", expand=True, fill="x", padx=2)

        # ── Status bar ───────────────────────────────────────
        self.status_msg = tk.StringVar(value="STEP 1: Type distance in cm → click [Set Dist]")
        tk.Label(self.root, textvariable=self.status_msg, font=("Segoe UI", 8),
                 bg="#11111b", fg="#6c7086", anchor="w", padx=10, pady=3).pack(
            fill="x", side="bottom")

        self._refresh_list()
        self._update_jog_display()

        # ── Keyboard bindings ────────────────────────────────
        self.root.bind("<KeyPress>", self._on_key_press)
        self.root.bind("<KeyRelease>", self._on_key_release)
        # Click anywhere (not on Entry) to regain keyboard focus
        self.root.bind("<Button-1>", self._on_click_focus)
        # Ensure the root window gets keyboard focus
        self.root.focus_set()

    def _on_click_focus(self, event):
        """Return keyboard focus to root when clicking outside entry fields."""
        if not isinstance(event.widget, tk.Entry):
            self.root.focus_set()

    # ── Keyboard handler ─────────────────────────────────────

    def _on_key_press(self, event):
        """Handle key press events for jogging and recording."""
        # Skip if focus is in a text Entry widget (let user type normally)
        if isinstance(event.widget, tk.Entry):
            return

        key = event.keysym   # e.g. "Left", "Right", "Up", "Return", "a", "1"
        char = event.char    # printable char or '' for special keys

        # -- Jog left/right (arrow keys first — they have empty char) --
        if key == "Left":
            self._jog_start(-1)
            return
        if key == "Right":
            self._jog_start(+1)
            return

        # -- Up/Down: in XY mode = forward/back jog, else = speed change --
        if key == "Up":
            if self.selected_joint == 6:
                self._jog_start_xy_fb(+1)   # forward
            else:
                self.speed_idx = min(self.speed_idx + 1, len(JOG_SPEEDS_DEG_S) - 1)
                self._update_jog_display()
            return
        if key == "Down":
            if self.selected_joint == 6:
                self._jog_start_xy_fb(-1)   # backward
            else:
                self.speed_idx = max(self.speed_idx - 1, 0)
                self._update_jog_display()
            return

        # -- Save / clear (special keys) --
        if key == "Return":
            self.on_save()
            return
        if key == "BackSpace":
            self.on_clear()
            return
        if key == "Home":
            self.on_home()
            return

        # -- Everything below uses char — skip if empty --
        if not char:
            return

        # -- Joint selection: keys 1-7 --
        if char in "1234567":
            self._jog_stop()
            self.selected_joint = int(char) - 1
            self._update_jog_display()
            return

        # -- Jog with letter keys (WASD) --
        if char in ("a", "A"):
            self._jog_start(-1)
            return
        if char in ("d", "D"):
            self._jog_start(+1)
            return
        if char in ("w", "W"):
            if self.selected_joint == 6:
                self._jog_start_xy_fb(+1)   # forward
            else:
                self.speed_idx = min(self.speed_idx + 1, len(JOG_SPEEDS_DEG_S) - 1)
                self._update_jog_display()
            return
        if char in ("s", "S"):
            if self.selected_joint == 6:
                self._jog_start_xy_fb(-1)   # backward
            else:
                self.speed_idx = max(self.speed_idx - 1, 0)
                self._update_jog_display()
            return

        # -- Record waypoints --
        if char in ("h", "H"):
            self.on_record_hover()
            return
        if char in ("g", "G"):
            self.on_record_grasp()
            return
        if char in ("r", "R"):
            self.on_record_retreat()
            return

        # -- Detect object --
        if char == "0":
            self.on_detect()
            return

        # -- Replay selected --
        if char in ("p", "P"):
            self.on_replay_selected()
            return

    def _on_key_release(self, event):
        """Stop continuous jog when a jog key is released."""
        key = event.keysym
        char = event.char if event.char else ""
        if key in ("Left", "Right", "Up", "Down") or char.lower() in ("a", "d", "w", "s"):
            self._jog_stop()

    def _jog_start(self, direction):
        """Begin or update continuous jog in the given direction (-1 or +1).
        In XY mode (selected_joint==6): Left/Right = base rotation (J1)."""
        self._jog_direction = direction
        self._jog_axis = "lr"  # left-right (default)
        # If timer already running, just update direction (allows smooth reversal)
        if self._jog_timer_id is not None:
            return

        # Initialize target from current joint positions
        joints = self.node.get_arm_joints()
        if joints is None:
            self.status_msg.set("No joint_states — is pca9685_hardware_node running?")
            return

        if self.selected_joint == 6:
            # XY mode: target is all 5 joints
            self._jog_target = list(joints)
        elif self.selected_joint < 5:
            self._jog_target = list(joints)
        else:
            # Gripper (selected_joint == 5)
            self._jog_target = self.node.get_gripper_joint()

        # Start the continuous jog loop
        self._jog_tick()

    def _jog_start_xy_fb(self, direction):
        """Begin forward/back jog in XY mode (Up/Down or W/S)."""
        self._jog_direction = direction
        self._jog_axis = "fb"  # forward-back
        if self._jog_timer_id is not None:
            return

        joints = self.node.get_arm_joints()
        if joints is None:
            self.status_msg.set("No joint_states — is pca9685_hardware_node running?")
            return
        self._jog_target = list(joints)
        self._jog_tick()

    def _jog_tick(self):
        """One tick of continuous jog — called every JOG_INTERVAL_MS."""
        if self._jog_direction == 0:
            self._jog_timer_id = None
            return

        speed_deg = JOG_SPEEDS_DEG_S[self.speed_idx]
        step_rad = math.radians(speed_deg * JOG_INTERVAL_MS / 1000.0) * self._jog_direction
        axis = getattr(self, '_jog_axis', 'lr')

        if self.selected_joint == 6:
            # XY mode
            if isinstance(self._jog_target, list):
                if axis == "lr":
                    # Left/Right → rotate base (J1)
                    self._jog_target[0] += step_rad
                    arrow = "←" if self._jog_direction < 0 else "→"
                    self.status_msg.set(f"XY: Base {arrow}  speed={speed_deg:.0f}°/s")
                else:
                    # Forward/Back → extend/retract arm (J2 shoulder)
                    self._jog_target[1] += step_rad
                    arrow = "↑fwd" if self._jog_direction > 0 else "↓back"
                    self.status_msg.set(f"XY: Reach {arrow}  speed={speed_deg:.0f}°/s")
                self.node.move_to_joints(self._jog_target, duration=JOG_TRAJ_DURATION)
        elif self.selected_joint < 5:
            if isinstance(self._jog_target, list):
                self._jog_target[self.selected_joint] += step_rad
                self.node.move_to_joints(self._jog_target, duration=JOG_TRAJ_DURATION)
                jname = JOINT_LABELS[self.selected_joint]
                arrow = ">>>" if self._jog_direction > 0 else "<<<"
                self.status_msg.set(f"Jog {jname}  {arrow}  speed={speed_deg:.0f}°/s")
        else:
            # Gripper
            if isinstance(self._jog_target, (int, float)):
                self._jog_target += step_rad
                self._jog_target = max(0.0, min(0.52, self._jog_target))
                self.node.move_gripper(self._jog_target, duration=JOG_TRAJ_DURATION)
                arrow = ">>>" if self._jog_direction > 0 else "<<<"
                self.status_msg.set(f"Jog Gripper  {arrow}  speed={speed_deg:.0f}°/s")

        # Schedule next tick
        self._jog_timer_id = self.root.after(JOG_INTERVAL_MS, self._jog_tick)

    def _jog_stop(self):
        """Stop continuous jog immediately."""
        self._jog_direction = 0
        if self._jog_timer_id is not None:
            self.root.after_cancel(self._jog_timer_id)
            self._jog_timer_id = None
        self._jog_target = None
        self._update_jog_display()

    def _update_jog_display(self):
        speed_deg = JOG_SPEEDS_DEG_S[self.speed_idx]
        jname = JOINT_LABELS[min(self.selected_joint, len(JOINT_LABELS)-1)]
        # Build graphic: highlight selected mode
        parts = []
        for i, lbl in enumerate(JOINT_LABELS):
            if i == self.selected_joint:
                parts.append(f"[{i+1}:{lbl.split(':')[1]}]")
            else:
                parts.append(f" {i+1}:{lbl.split(':')[1]} ")
        bar = "  ".join(parts)
        if self.selected_joint == 6:
            self.jog_var.set(f"  {bar}   speed={speed_deg:.0f}°/s\n  ←→=left/right  ↑↓=forward/back  W/S=fwd/back")
        else:
            self.jog_var.set(f"  {bar}   speed={speed_deg:.0f}°/s")

    # ── Periodic updates ─────────────────────────────────────

    def _update_status(self):
        """Called every 100ms to refresh live displays."""
        joints = self.node.get_arm_joints()
        if joints:
            grip = self.node.get_gripper_joint()
            lines = []
            for i, j in enumerate(joints):
                marker = " >" if i == self.selected_joint else "  "
                lines.append(f"{marker} J{i+1}:{math.degrees(j):+7.2f}°")
            marker_g = " >" if self.selected_joint == 5 else "  "
            lines.append(f"{marker_g} G :{math.degrees(grip):+7.2f}°")
            self.joint_var.set("  ".join(lines))
        else:
            self.joint_var.set("Waiting for /joint_states ...")

        if self.node.latest_depth is not None and self.node.camera_intrinsics is not None:
            xyz, _ = self.node.detect_center_object()
            if xyz:
                self.camera_var.set(
                    f"Center: X={xyz[0]:.3f} Y={xyz[1]:.3f} Z={xyz[2]:.3f}m")
            else:
                self.camera_var.set("Camera active — no valid depth at center")
        else:
            self.camera_var.set("Waiting for camera ...")

        self.root.after(100, self._update_status)

    # ── Button / key handlers ────────────────────────────────

    def on_detect(self):
        xyz, pixel = self.node.detect_center_object()
        if xyz is None:
            self.status_msg.set("No valid depth at center — place object in camera view.")
            return
        self.node.object_xyz = xyz
        self.node.object_pixel = pixel
        self.x_entry.delete(0, tk.END)
        self.x_entry.insert(0, f"{xyz[0]:.4f}")
        self.y_entry.delete(0, tk.END)
        self.y_entry.insert(0, f"{xyz[1]:.4f}")
        self.z_entry.delete(0, tk.END)
        self.z_entry.insert(0, f"{xyz[2]:.4f}")
        dist = math.hypot(xyz[0], xyz[1])
        ang = math.degrees(math.atan2(xyz[1], xyz[0]))
        self.obj_var.set(
            f"X={xyz[0]:.3f} Y={xyz[1]:.3f} Z={xyz[2]:.3f}  "
            f"d={dist:.3f}m  a={ang:.1f}")
        self.status_msg.set("Object detected! Jog arm to HOVER, press H.")

    def on_set_manual_xyz(self):
        try:
            x = float(self.x_entry.get())
            y = float(self.y_entry.get())
            z = float(self.z_entry.get())
        except ValueError:
            self.status_msg.set("Enter valid numbers for X, Y, Z.")
            return
        self.node.object_xyz = (x, y, z)
        dist = math.hypot(x, y)
        ang = math.degrees(math.atan2(y, x))
        self.obj_var.set(
            f"(manual) X={x:.3f} Y={y:.3f} Z={z:.3f}  "
            f"d={dist:.3f}m  a={ang:.1f}")
        self.status_msg.set("Manual XYZ set! → STEP 2: Jog arm above object → press H")

    def on_set_distance(self):
        """Set object position from distance (cm) and angle (degrees)."""
        try:
            dist_cm = float(self.dist_entry.get())
            dist_m = dist_cm / 100.0
        except ValueError:
            self.status_msg.set("Enter valid distance in cm.")
            return
        try:
            angle_deg = float(self.angle_entry.get()) if self.angle_entry.get().strip() else 0.0
        except ValueError:
            self.status_msg.set("Enter valid angle in degrees.")
            return

        angle_rad = math.radians(angle_deg)
        x = dist_m * math.cos(angle_rad)
        y = dist_m * math.sin(angle_rad)
        z = 0.0

        self.node.object_xyz = (x, y, z)
        self.x_entry.delete(0, tk.END)
        self.x_entry.insert(0, f"{x:.4f}")
        self.y_entry.delete(0, tk.END)
        self.y_entry.insert(0, f"{y:.4f}")
        self.z_entry.delete(0, tk.END)
        self.z_entry.insert(0, f"{z:.4f}")
        self.obj_var.set(
            f"(manual) d={dist_m:.3f}m  a={angle_deg:.1f}°  "
            f"X={x:.3f} Y={y:.3f} Z={z:.3f}")
        self.status_msg.set("Distance set! → STEP 2: Jog arm above object → press H")

    def on_record_hover(self):
        joints = self.node.get_arm_joints()
        if joints is None:
            self.status_msg.set("No joint states available.")
            return
        self.node.hover_joints = list(joints)
        self._update_wp_status()
        self.status_msg.set(
            f"✓ HOVER recorded!  → STEP 3: Jog arm DOWN to grab the object → press G")

    def on_record_grasp(self):
        joints = self.node.get_arm_joints()
        if joints is None:
            self.status_msg.set("No joint states available.")
            return
        self.node.grasp_joints = list(joints)
        self._update_wp_status()
        self.status_msg.set(
            f"✓ GRASP recorded!  → STEP 4: Press Enter to SAVE!  (or R for retreat first)")

    def on_record_retreat(self):
        joints = self.node.get_arm_joints()
        if joints is None:
            self.status_msg.set("No joint states available.")
            return
        self.node.retreat_joints = list(joints)
        self._update_wp_status()
        self.status_msg.set("✓ RETREAT recorded! → Press Enter to SAVE!")

    def _update_wp_status(self):
        h = "OK" if self.node.hover_joints else "--"
        g = "OK" if self.node.grasp_joints else "--"
        r = "OK" if self.node.retreat_joints else "--"
        self.wp_var.set(f"Hover: {h}   Grasp: {g}   Retreat: {r}")

    def on_save(self):
        if self.node.object_xyz is None:
            self.status_msg.set("Detect object first! Press 0 or enter XYZ.")
            return
        if self.node.hover_joints is None or self.node.grasp_joints is None:
            self.status_msg.set("Record HOVER (H) and GRASP (G) first!")
            return

        # Warn if hover == grasp (common mistake)
        h = self.node.hover_joints
        g = self.node.grasp_joints
        if all(abs(h[i] - g[i]) < 0.01 for i in range(5)):
            if not messagebox.askyesno("Warning",
                    "HOVER and GRASP positions are almost identical!\n"
                    "(Did you forget to jog DOWN before pressing G?)\n\n"
                    "Save anyway?"):
                return

        sample = self.node.add_sample(
            self.node.object_xyz,
            self.node.hover_joints,
            self.node.grasp_joints,
            self.node.retreat_joints,
        )
        self._refresh_list()
        dist = sample["object_distance"]
        ang = sample["object_angle_deg"]
        self.status_msg.set(
            f"✓✓ SAVED! d={dist:.3f}m  ({len(self.node.samples)} total)  "
            f"→ STEP 1 again: enter next distance")
        self.on_clear()

    def on_clear(self):
        self.node.object_xyz = None
        self.node.object_pixel = None
        self.node.hover_joints = None
        self.node.grasp_joints = None
        self.node.retreat_joints = None
        self.obj_var.set("No object detected yet")
        self._update_wp_status()
        self.x_entry.delete(0, tk.END)
        self.y_entry.delete(0, tk.END)
        self.z_entry.delete(0, tk.END)
        self.dist_entry.delete(0, tk.END)
        self.angle_entry.delete(0, tk.END)
        self.angle_entry.insert(0, "0")
        self.status_msg.set("Cleared → STEP 1: Enter distance in cm → click [Set Dist]")

    def on_home(self):
        """Go to home position using the hardware home service (most reliable)."""
        if self.node.home_client.service_is_ready():
            req = Trigger.Request()
            self.node.home_client.call_async(req)
            self.status_msg.set("Going home via hardware service...")
        else:
            # Fallback: send trajectory
            self.node.move_to_joints_smooth([0.0, 0.0, 0.0, 0.0, 0.0], duration=4.0, steps=20)
            self.node.move_gripper_smooth(0.0, duration=1.5)
            self.status_msg.set("Going home (smooth fallback)...")

    # ── Grasp verification ───────────────────────────────────

    def _verify_grasp(self, orig_x, orig_y, orig_z):
        """Check if the object was picked by looking at the camera.

        After retreat, look at the depth image near the original object position.
        If the object is GONE (no surface at that distance), pick succeeded.
        If the object is STILL THERE, pick failed.

        Returns True (success), False (fail), None (can't determine).
        """
        if self.node.latest_depth is None or self.node.camera_intrinsics is None:
            return None  # no camera data

        # Give the arm time to clear the view
        time.sleep(0.5)

        # Try to detect an object at the original location
        # Re-check the center of the image for depth
        intr = self.node.camera_intrinsics
        cu, cv = int(intr["cx"]), int(intr["cy"])
        h, w = self.node.latest_depth.shape

        # Sample a patch around the center
        r = 15
        y0, y1 = max(0, cv - r), min(h, cv + r + 1)
        x0, x1 = max(0, cu - r), min(w, cu + r + 1)
        patch = self.node.latest_depth[y0:y1, x0:x1]
        valid = patch[(patch > MIN_DEPTH) & (patch < MAX_DEPTH)]

        if len(valid) < 5:
            return None  # can't determine

        depth_now = float(np.median(valid))

        # Convert current depth reading to distance from robot base
        # Original object was at (orig_x, orig_y) → distance orig_dist
        orig_dist = math.hypot(orig_x, orig_y)

        # Current depth → approximate distance using camera geometry
        # CAM_ORIGIN_Z - depth gives object Z (height) — if depth is similar 
        # to before, object is still there
        # We check if an object is within 3cm of the original distance
        current_robot_z = CAM_ORIGIN_Z - depth_now
        orig_robot_z = orig_z if orig_z != 0.0 else (CAM_ORIGIN_Z - 0.45)  # approx table height

        # If the depth reading at center is within 3cm of original, object still there
        if abs(current_robot_z - orig_robot_z) < 0.03:
            return False  # object still at same depth → pick failed
        else:
            return True  # depth changed significantly → object was picked up

    def on_test_pick(self):
        """Use the trained model to plan + execute a pick at the given distance/angle."""
        if not HAS_PLANNER:
            self.status_msg.set("ERROR: calibrated_pick_planner not found!")
            return
        if len(self.node.samples) < 1:
            self.status_msg.set("Need at least 1 sample first! Record some samples.")
            return

        # Parse distance and angle
        try:
            dist_cm = float(self.test_dist_entry.get())
            dist_m = dist_cm / 100.0
        except ValueError:
            self.status_msg.set("Enter distance in cm (e.g. 25)")
            return
        try:
            angle_deg = float(self.test_angle_entry.get()) if self.test_angle_entry.get().strip() else 0.0
        except ValueError:
            self.status_msg.set("Enter valid angle in degrees")
            return

        # Compute XYZ from distance + angle
        angle_rad = math.radians(angle_deg)
        x = dist_m * math.cos(angle_rad)
        y = dist_m * math.sin(angle_rad)
        z = 0.0

        # Load planner and plan
        planner = CalibratedPickPlanner()
        if not planner.is_ready:
            self.status_msg.set("Planner not ready. Need more samples.")
            return

        result = planner.plan_pick(x, y, z)
        if result is None:
            self.status_msg.set("Planner could not interpolate for this position.")
            return

        hover, grasp, retreat = result
        nearest_d = planner.get_nearest_distance(x, y, z)

        self.test_var.set(
            f"Planned for d={dist_cm:.0f}cm a={angle_deg:.0f}° "
            f"(nearest sample: {nearest_d*100:.1f}cm away)\n"
            f"Hover: [{', '.join(f'{math.degrees(v):.1f}°' for v in hover)}]\n"
            f"Grasp: [{', '.join(f'{math.degrees(v):.1f}°' for v in grasp)}]")

        # Execute the pick sequence in a background thread (SMOOTH)
        def _run_test():
            self.status_msg.set(f"TEST PICK: Opening gripper...")
            self.node.move_gripper_smooth(self.node.gripper_open_val, duration=1.5)
            time.sleep(2.0)

            self.status_msg.set(f"TEST PICK: Moving to HOVER...")
            self.node.move_to_joints_smooth(hover, duration=4.0, steps=20)
            time.sleep(4.5)

            self.status_msg.set(f"TEST PICK: Descending to GRASP...")
            self.node.move_to_joints_smooth(grasp, duration=3.5, steps=20)
            time.sleep(4.0)

            self.status_msg.set(f"TEST PICK: Closing gripper...")
            self.node.move_gripper_smooth(self.node.gripper_close_val, duration=2.0)
            time.sleep(2.5)

            self.status_msg.set(f"TEST PICK: Retreating...")
            self.node.move_to_joints_smooth(retreat, duration=3.5, steps=20)
            time.sleep(4.0)

            # Go HOME after pick
            self.status_msg.set(f"TEST PICK: Going home...")
            if self.node.home_client.service_is_ready():
                req = Trigger.Request()
                self.node.home_client.call_async(req)
                time.sleep(3.0)
            else:
                self.node.move_to_joints_smooth([0.0, 0.0, 0.0, 0.0, 0.0],
                                                duration=3.5, steps=20)
                time.sleep(4.0)
            # Open gripper at home
            self.node.move_gripper_smooth(self.node.gripper_open_val, duration=1.0)
            time.sleep(1.5)

            self.status_msg.set(
                f"TEST PICK DONE! d={dist_cm:.0f}cm a={angle_deg:.0f}°")

        threading.Thread(target=_run_test, daemon=True).start()

    def on_replay_selected(self):
        sel = self.sample_listbox.curselection()
        if not sel:
            self.status_msg.set("Select a sample from the list first.")
            return
        idx = sel[0]
        sample = self.node.samples[idx]

        def _run():
            self.node.move_gripper_smooth(self.node.gripper_open_val, duration=1.5)
            self.status_msg.set(f"Replay #{idx+1}: open gripper...")
            time.sleep(2.0)
            self.node.move_to_joints_smooth(sample["hover_joints"], duration=4.0, steps=20)
            self.status_msg.set(f"Replay #{idx+1}: hover...")
            time.sleep(4.5)
            self.node.move_to_joints_smooth(sample["grasp_joints"], duration=3.5, steps=20)
            self.status_msg.set(f"Replay #{idx+1}: grasp...")
            time.sleep(4.0)
            self.node.move_gripper_smooth(self.node.gripper_close_val, duration=2.0)
            self.status_msg.set(f"Replay #{idx+1}: close gripper...")
            time.sleep(2.5)
            # Extra squeeze
            self.node.move_gripper(self.node.gripper_close_val, duration=0.5)
            time.sleep(0.5)
            retreat = sample.get("retreat_joints", sample["hover_joints"])
            self.node.move_to_joints_smooth(retreat, duration=3.5, steps=20)
            self.status_msg.set(f"Replay #{idx+1}: done!")

        threading.Thread(target=_run, daemon=True).start()

    def on_delete_selected(self):
        sel = self.sample_listbox.curselection()
        if not sel:
            self.status_msg.set("Select a sample to delete.")
            return
        idx = sel[0]
        self.node.delete_sample(idx)
        self._refresh_list()
        self.status_msg.set(f"Deleted #{idx+1}. {len(self.node.samples)} remaining.")

    def _refresh_list(self):
        self.sample_listbox.delete(0, tk.END)
        for i, s in enumerate(self.node.samples):
            xyz = s["object_xyz"]
            dist = s.get("object_distance", math.hypot(xyz[0], xyz[1]))
            ang = s.get("object_angle_deg", math.degrees(math.atan2(xyz[1], xyz[0])))
            has_retreat = "R" if "retreat_joints" in s else "-"
            # Check quality: hover != grasp
            h = s.get("hover_joints", [0]*5)
            g = s.get("grasp_joints", [0]*5)
            ok = "✓" if not all(abs(h[j]-g[j]) < 0.01 for j in range(5)) else "⚠"
            self.sample_listbox.insert(
                tk.END,
                f"{ok}#{i+1:2d}  d={dist:.1f}cm  a={ang:+.0f}°  [{has_retreat}]")
        self.list_frame_widget.config(text=f"Saved Samples ({len(self.node.samples)})")

    # ── Main loop ────────────────────────────────────────────

    def spin_once(self):
        rclpy.spin_once(self.node, timeout_sec=0)
        self.root.after(30, self.spin_once)

    def run(self):
        self.root.after(30, self.spin_once)
        self.root.after(100, self._update_status)
        self.root.mainloop()


# ═════════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ═════════════════════════════════════════════════════════════════════

def main(args=None):
    rclpy.init(args=args)
    node = CalibrationRecorderNode()
    gui = CalibrationGUI(node)

    try:
        gui.run()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
