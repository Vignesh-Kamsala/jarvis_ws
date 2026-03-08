#!/usr/bin/env python3
"""
calibrate_and_pick.py — Empirical Camera Calibration + Click-to-Pick

This script BYPASSES the URDF TF chain entirely and uses empirical
calibration points to learn the exact mapping from camera pixel+depth
to robot (X, Y) coordinates.

Workflow:
1. CALIBRATE: Place objects at 4 known positions, click them.
   The script learns a 2D affine transform (scale + rotation + offset).
2. PICK: Click any object → the script computes calibrated robot coords
   and commands the arm via ROS2 trajectory topics.

Usage:
    python3 calibrate_and_pick.py

Author: Calibration fix for near-camera coordinate distortion.
"""

import os
import sys
import time
import math
import json
import threading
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
from cv_bridge import CvBridge

# MobileSAM for click segmentation
sys.path.append("/home/smal/Pictures/robotic-hand")
try:
    from vision.click_segment import ClickSegmenter
    SEGMENTER_AVAILABLE = True
except ImportError:
    SEGMENTER_AVAILABLE = False
    print("Warning: ClickSegmenter not available, using raw click coordinates")

try:
    from vision.kinematics_interpolator import KinematicsInterpolator
    kin_interp = KinematicsInterpolator()
except ImportError as e:
    print(f"Warning: could not load KinematicsInterpolator: {e}")
    kin_interp = None

# ═══════════════════════════════════════════════════════════════
# CONFIG  
# ═══════════════════════════════════════════════════════════════

CALIB_FILE = os.path.expanduser("~/Pictures/robotic-hand/camera_calibration.json")

# Depth limits (meters)
MIN_DEPTH = 0.10
MAX_DEPTH = 1.20

# Arm geometry (from arm.xacro / go_to_point.py)
A1 = 0.15           # shoulder→elbow
A2 = 0.114          # elbow→wrist_roll
A3 = 0.05           # wrist_roll→wrist_pitch
LINK2 = A2 + A3     # 0.164m
MAX_REACH = A1 + LINK2  # 0.314m
J1_X, J1_Y, J1_Z = 0.06284, -0.14312, 0.1598
J2_DX, J2_DY, J2_DZ = -0.0206, 0.00492, 0.09216
SHOULDER_Z = J1_Z + J2_DZ   # ~0.252m
GRIPPER_OFFSET = 0.145
MIN_Z_SAFE = 0.005

# ═══════════════════════════════════════════════════════════════
# ANALYTICAL IK (proven, from go_to_point.py)
# ═══════════════════════════════════════════════════════════════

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

def compute_joints(fx, fy, fz, roll=0.0):
    """Compute [j1,j2,j3,j4,j5] to place gripper at (fx,fy,fz)."""
    
    # --- 1. Try ML Interpolator (if user trained it) ---
    if kin_interp is not None and kin_interp.is_ready:
        j = kin_interp.get_joints(fx, fy, fz, roll=roll)
        if j is not None:
            print(f"  [IK-ML] Used Custom Trained IK for target ({fx:.3f}, {fy:.3f}, {fz:.3f})m")
            return j

    # --- 2. Fall back to analytical IK ---
    fx = empirical_x(fx)
    fz = max(fz, MIN_Z_SAFE)
    j1, R_target = _j1_and_planar(fx, fy)

    # Try gripper-down first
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
                return [j1, j2, j3, math.radians(roll), j5]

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
    return [j1, j2, j3, math.radians(roll), j5]

# ═══════════════════════════════════════════════════════════════
# CALIBRATION ENGINE
# ═══════════════════════════════════════════════════════════════

class CameraCalibration:
    """Learns an affine transform from camera 3D points to robot coordinates."""

    def __init__(self):
        self.cam_points = []   # (cam_x, cam_y, cam_z) in camera optical frame
        self.robot_points = [] # (robot_x, robot_y) known physical positions
        self.transform = None  # 2x3 affine matrix
        self.z_scale = 1.0
        self.z_offset = 0.0

    def add_point(self, cam_xyz, robot_xy):
        self.cam_points.append(cam_xyz)
        self.robot_points.append(robot_xy)

    def solve(self):
        """Solve for the 2D affine transform from camera to robot coords."""
        if len(self.cam_points) < 3:
            print(f"Need at least 3 calibration points, have {len(self.cam_points)}")
            return False

        # Build the system: robot_xy = A @ [cam_x, cam_y, cam_z, 1]
        n = len(self.cam_points)
        A = np.zeros((2*n, 8))
        b = np.zeros(2*n)

        for i in range(n):
            cx, cy, cz = self.cam_points[i]
            rx, ry = self.robot_points[i]
            # For robot_x
            A[2*i, 0] = cx
            A[2*i, 1] = cy
            A[2*i, 2] = cz
            A[2*i, 3] = 1.0
            b[2*i] = rx
            # For robot_y
            A[2*i+1, 4] = cx
            A[2*i+1, 5] = cy
            A[2*i+1, 6] = cz
            A[2*i+1, 7] = 1.0
            b[2*i+1] = ry

        # Least-squares solve
        result, residuals, rank, sv = np.linalg.lstsq(A, b, rcond=None)
        self.transform = result.reshape(2, 4)

        # Print the solved transform
        print(f"\n  Calibration matrix:")
        print(f"    robot_x = {self.transform[0,0]:.4f}*cx + {self.transform[0,1]:.4f}*cy + {self.transform[0,2]:.4f}*cz + {self.transform[0,3]:.4f}")
        print(f"    robot_y = {self.transform[1,0]:.4f}*cx + {self.transform[1,1]:.4f}*cy + {self.transform[1,2]:.4f}*cz + {self.transform[1,3]:.4f}")

        return True

    def transform_point(self, cam_x, cam_y, cam_z):
        """Apply the calibration transform to get robot coordinates."""
        if self.transform is None:
            return None
        v = np.array([cam_x, cam_y, cam_z, 1.0])
        robot_xy = self.transform @ v
        # Z is approximately table height (pick height)
        robot_z = 0.01  # Pick at ~1cm above table
        return (robot_xy[0], robot_xy[1], robot_z)

    def save(self, path):
        data = {
            "cam_points": [list(p) for p in self.cam_points],
            "robot_points": [list(p) for p in self.robot_points],
            "transform": self.transform.tolist() if self.transform is not None else None,
        }
        with open(path, 'w') as f:
            json.dump(data, f, indent=2)
        print(f"  Calibration saved to {path}")

    def load(self, path):
        if not os.path.exists(path):
            return False
        with open(path, 'r') as f:
            data = json.load(f)
        self.cam_points = [tuple(p) for p in data["cam_points"]]
        self.robot_points = [tuple(p) for p in data["robot_points"]]
        if data["transform"] is not None:
            self.transform = np.array(data["transform"])
            return True
        return False

# ═══════════════════════════════════════════════════════════════
# MAIN NODE
# ═══════════════════════════════════════════════════════════════

# Calibration ground truth positions (measure these with a ruler!)
NUM_CALIB_POINTS = 4  # Minimum points needed for affine calibration

class CalibratePickNode(Node):
    def __init__(self):
        super().__init__("calibrate_pick_node")
        self.bridge = CvBridge()
        self.cb = ReentrantCallbackGroup()

        # State
        self._color_img = None
        self._depth_img = None
        self._intrinsics = None
        self._click_point = None
        self._mode = "idle"  # "idle", "calibrating", "picking"
        self._calib_step = 0
        self._picking = False
        self._overlay = None
        self._overlay_time = 0
        self._calib_pending_click = None  # (cam_xyz, pixel) awaiting terminal input

        # Calibration
        self.calib = CameraCalibration()
        if self.calib.load(CALIB_FILE):
            self.get_logger().info(f"Loaded calibration from {CALIB_FILE}")
            self._mode = "picking"
        else:
            self.get_logger().info("No calibration found. Press 'c' to start calibration.")

        # Segmenter
        self._segmenter = ClickSegmenter() if SEGMENTER_AVAILABLE else None

        # Camera subs
        qos = QoSProfile(depth=1,
                          reliability=QoSReliabilityPolicy.RELIABLE,
                          durability=QoSDurabilityPolicy.VOLATILE)
        CAM = "/camera/realsense2_camera"
        self.create_subscription(CameraInfo, f"{CAM}/color/camera_info",
                                 self._info_cb, qos, callback_group=self.cb)
        self.create_subscription(Image, f"{CAM}/color/image_raw",
                                 self._color_cb, qos, callback_group=self.cb)
        self.create_subscription(Image, f"{CAM}/aligned_depth_to_color/image_raw",
                                 self._depth_cb, qos, callback_group=self.cb)
        self.create_subscription(Image, f"{CAM}/depth/image_rect_raw",
                                 self._depth_cb, qos, callback_group=self.cb)

        # Arm publishers
        self._arm_pub = self.create_publisher(
            JointTrajectory, "/arm_controller/joint_trajectory", 10)
        self._grip_pub = self.create_publisher(
            JointTrajectory, "/gripper_controller/joint_trajectory", 10)

        # CV thread
        self._running = True
        self._cv_thread = threading.Thread(target=self._cv_loop, daemon=True)
        self._cv_thread.start()

        self.get_logger().info("CalibratePickNode ready ✓")
        self.get_logger().info("  Press 'c' to calibrate | Click to pick | 'q' to quit")

    def _info_cb(self, msg):
        if self._intrinsics is None:
            self._intrinsics = {
                "fx": msg.k[0], "fy": msg.k[4],
                "ppx": msg.k[2], "ppy": msg.k[5],
                "w": msg.width, "h": msg.height
            }
            self.get_logger().info(
                f"Intrinsics: fx={msg.k[0]:.1f} fy={msg.k[4]:.1f} "
                f"cx={msg.k[2]:.1f} cy={msg.k[5]:.1f}")

    def _color_cb(self, msg):
        self._color_img = self.bridge.imgmsg_to_cv2(msg, "bgr8")

    def _depth_cb(self, msg):
        raw = self.bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
        if raw.dtype == np.uint16:
            self._depth_img = raw.astype(np.float32) / 1000.0
        else:
            self._depth_img = raw.astype(np.float32)

    def _on_mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self._click_point = (x, y)

    def _pixel_to_cam3d(self, px, py, depth):
        """Convert pixel + depth to camera optical frame 3D point."""
        K = self._intrinsics
        x = (px - K["ppx"]) * depth / K["fx"]
        y = (py - K["ppy"]) * depth / K["fy"]
        return (x, y, depth)

    def _get_depth_at(self, px, py):
        """Get median depth in a 10x10 patch around (px, py)."""
        if self._depth_img is None:
            return None
        h, w = self._depth_img.shape
        patch = self._depth_img[max(0,py-5):min(h,py+5), max(0,px-5):min(w,px+5)]
        valid = patch[(patch > MIN_DEPTH) & (patch < MAX_DEPTH)]
        if len(valid) > 0:
            return float(np.median(valid))
        return None

    def _send_arm(self, joints, duration=2.5):
        msg = JointTrajectory()
        msg.joint_names = ["joint_1", "joint_2", "joint_3", "joint_4", "joint_5"]
        pt = JointTrajectoryPoint()
        pt.positions = joints
        pt.time_from_start = Duration(sec=int(duration), nanosec=int((duration % 1) * 1e9))
        msg.points = [pt]
        self._arm_pub.publish(msg)

    def _send_gripper(self, position, duration=1.0):
        msg = JointTrajectory()
        msg.joint_names = ["joint_6"]
        pt = JointTrajectoryPoint()
        pt.positions = [position]
        pt.time_from_start = Duration(sec=int(duration), nanosec=0)
        msg.points = [pt]
        self._grip_pub.publish(msg)

    def _pick_at(self, rx, ry, rz, roll=0.0):
        """Execute pick sequence at robot coordinates."""
        self.get_logger().info(f"PICKING at [{rx:.3f}, {ry:.3f}, {rz:.3f}]m")

        # 1. Open gripper
        self.get_logger().info("1/6 Open gripper")
        self._send_gripper(0.0)
        time.sleep(1.2)

        # 2. Hover above
        hover_z = rz + 0.10
        joints_hover = compute_joints(rx, ry, hover_z, roll)
        if joints_hover is None:
            self.get_logger().error(f"IK failed for hover [{rx:.3f}, {ry:.3f}, {hover_z:.3f}]")
            return False
        self.get_logger().info(f"2/6 Hover → j={[f'{math.degrees(j):.1f}°' for j in joints_hover]}")
        self._send_arm(joints_hover)
        time.sleep(3.0)

        # 3. Descend
        joints_pick = compute_joints(rx, ry, rz, roll)
        if joints_pick is None:
            self.get_logger().error(f"IK failed for pick [{rx:.3f}, {ry:.3f}, {rz:.3f}]")
            return False
        self.get_logger().info(f"3/6 Descend → j={[f'{math.degrees(j):.1f}°' for j in joints_pick]}")
        self._send_arm(joints_pick)
        time.sleep(2.5)

        # 4. Close gripper
        self.get_logger().info("4/6 Close gripper")
        self._send_gripper(0.273)
        time.sleep(1.5)

        # 5. Lift
        self.get_logger().info("5/6 Lift")
        self._send_arm(joints_hover)
        time.sleep(2.5)

        # 6. Home
        self.get_logger().info("6/6 Home")
        self._send_arm([0.0, 0.0, 0.0, 0.0, 0.0])
        time.sleep(3.0)

        self.get_logger().info("Pick complete ✓")
        return True

    def _cv_loop(self):
        cv2.namedWindow("Calibrate & Pick", cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback("Calibrate & Pick", self._on_mouse)

        while self._running:
            if self._color_img is None:
                time.sleep(0.05)
                continue

            frame = self._color_img.copy()

            # Draw overlay if recent
            if self._overlay is not None and (time.time() - self._overlay_time) < 3.0:
                frame = cv2.addWeighted(frame, 0.6, self._overlay, 0.4, 0)

            # Status bar
            if self._mode == "calibrating":
                step = self._calib_step
                cv2.putText(frame, f"CALIBRATING: Click object #{step+1} (need {NUM_CALIB_POINTS} total)",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                cv2.putText(frame, "Place object at a KNOWN position, then click it",
                            (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                if self._calib_pending_click is not None:
                    cv2.putText(frame, ">>> Type X,Y in terminal now! <<<",
                                (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            elif self._mode == "picking":
                cv2.putText(frame, "READY: Click object to pick | 'c' recalibrate | 'q' quit",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            else:
                cv2.putText(frame, "Press 'c' to calibrate | 'q' to quit",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)

            # Draw crosshair at center
            h, w = frame.shape[:2]
            cv2.line(frame, (w//2-20, h//2), (w//2+20, h//2), (0, 255, 0), 1)
            cv2.line(frame, (w//2, h//2-20), (w//2, h//2+20), (0, 255, 0), 1)

            # Handle clicks
            if self._click_point is not None and not self._picking:
                cx, cy = self._click_point
                self._click_point = None

                if self._mode == "calibrating" and self._calib_pending_click is None:
                    self._handle_calib_click(cx, cy, frame)
                elif self._mode == "picking":
                    self._handle_pick_click(cx, cy, frame)

            cv2.imshow("Calibrate & Pick", frame)
            key = cv2.waitKey(30) & 0xFF
            if key == ord('q'):
                self._running = False
            elif key == ord('c'):
                self._mode = "calibrating"
                self._calib_step = 0
                self._calib_pending_click = None
                self.calib = CameraCalibration()
                self.get_logger().info("Starting calibration...")
                self.get_logger().info("  Place an object at a KNOWN position, click it, then type X,Y in terminal.")
                self.get_logger().info(f"  Repeat {NUM_CALIB_POINTS} times. Use positions at DIFFERENT distances!")

        cv2.destroyAllWindows()

    def _handle_calib_click(self, cx, cy, frame):
        """Process a calibration click — then ask user for real coordinates."""
        if self._intrinsics is None or self._depth_img is None:
            return

        # Get depth
        depth = self._get_depth_at(cx, cy)
        if depth is None:
            self.get_logger().warn("No valid depth at click point — try clicking directly on the object")
            return

        # Get camera 3D point
        cam_xyz = self._pixel_to_cam3d(cx, cy, depth)
        
        self.get_logger().info(
            f"  Clicked pixel=({cx},{cy}) depth={depth:.3f}m "
            f"cam3d=({cam_xyz[0]:.3f}, {cam_xyz[1]:.3f}, {cam_xyz[2]:.3f})")

        # Draw marker on frame
        cv2.circle(frame, (cx, cy), 8, (0, 255, 0), -1)
        
        # Ask user for the real robot coordinates in a background thread
        self._calib_pending_click = cam_xyz
        def _ask_coords():
            try:
                print(f"\n  Point #{self._calib_step+1}: Where is this object physically?")
                print(f"  Measure from robot base center (cm).")
                print(f"  X = forward distance, Y = left(+) / right(-)")
                xy_str = input(f"  Enter X,Y in cm (e.g. '20,5' or '15,-10'): ").strip()
                parts = xy_str.replace(' ', '').split(',')
                if len(parts) != 2:
                    print("  Invalid! Need two numbers separated by comma.")
                    self._calib_pending_click = None
                    return
                rx = float(parts[0]) / 100.0  # cm → meters
                ry = float(parts[1]) / 100.0
                
                self.calib.add_point(self._calib_pending_click, (rx, ry))
                self._calib_step += 1
                self.get_logger().info(
                    f"  ✓ Calib point {self._calib_step}: robot=({rx:.3f}, {ry:.3f})m")
                
                if self._calib_step >= NUM_CALIB_POINTS:
                    if self.calib.solve():
                        self.calib.save(CALIB_FILE)
                        self._mode = "picking"
                        self.get_logger().info("✓ Calibration complete! Click any object to pick it.")
                    else:
                        self.get_logger().error("Calibration failed")
                        self._mode = "idle"
                else:
                    print(f"\n  Good! {NUM_CALIB_POINTS - self._calib_step} more points needed.")
                    print(f"  Move the object to a DIFFERENT position and click it.")
            except Exception as e:
                print(f"  Error: {e}")
            finally:
                self._calib_pending_click = None
        
        threading.Thread(target=_ask_coords, daemon=True).start()

    def _handle_pick_click(self, cx, cy, frame):
        """Process a pick click."""
        if self._intrinsics is None or self._depth_img is None:
            return

        # Use MobileSAM if available
        if self._segmenter is not None:
            try:
                res = self._segmenter.segment_at_point(self._color_img, (cx, cy))
                if res is not None:
                    self._overlay = res.overlay.copy()
                    self._overlay_time = time.time()
                    cx, cy = res.center_px  # Use segmentation centroid
                    roll = res.angle_deg
                else:
                    roll = 0.0
            except Exception as e:
                self.get_logger().warn(f"Segmentation failed: {e}")
                roll = 0.0
        else:
            roll = 0.0

        # Get depth
        depth = self._get_depth_at(cx, cy)
        if depth is None:
            self.get_logger().warn("No valid depth at click point")
            return

        # Get camera 3D point
        cam_xyz = self._pixel_to_cam3d(cx, cy, depth)

        # Apply calibration transform
        robot = self.calib.transform_point(*cam_xyz)
        if robot is None:
            self.get_logger().error("No calibration transform available!")
            return

        rx, ry, rz = robot
        self.get_logger().info(
            f"🌟 cam3d=({cam_xyz[0]:.3f}, {cam_xyz[1]:.3f}, {cam_xyz[2]:.3f}) "
            f"→ robot=({rx:.3f}, {ry:.3f}, {rz:.3f})")

        # Execute pick in background
        self._picking = True
        def _do_pick():
            try:
                self._pick_at(rx, ry, rz, roll)
            except Exception as e:
                self.get_logger().error(f"Pick failed: {e}")
            finally:
                self._picking = False
        threading.Thread(target=_do_pick, daemon=True).start()


def main():
    rclpy.init()
    node = CalibratePickNode()

    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)

    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node._running = False
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
