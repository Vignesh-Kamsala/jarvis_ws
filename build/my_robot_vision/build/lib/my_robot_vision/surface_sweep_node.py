#!/usr/bin/env python3
"""
surface_sweep_node.py — ROS2 node for tracing 3D surface profiles using
Auto-Path-Planner style sweeping.

Workflow:
  1. Capture point cloud of the object from RealSense camera.
  2. Crop point cloud and generate cross-sectional profiles.
  3. Extract trajectory points aligned with surface normals.
  4. Build a smooth MoveIt trajectory tracking the 6D waypoints and execute.
"""

import math
import os
import sys
import threading
import time
import numpy as np
import cv2

# Suppress Qt warnings
os.environ.setdefault("QT_QPA_FONTDIR", "/usr/share/fonts")

import rclpy
from rclpy.node import Node
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSDurabilityPolicy
from rclpy.action import ActionClient

from builtin_interfaces.msg import Duration
from sensor_msgs.msg import JointState, Image, CameraInfo
from visualization_msgs.msg import Marker, MarkerArray
from geometry_msgs.msg import Point, Pose, Quaternion
from std_msgs.msg import ColorRGBA
from std_srvs.srv import Trigger
from control_msgs.action import FollowJointTrajectory
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from moveit_msgs.msg import DisplayTrajectory, RobotTrajectory, RobotState

from pymoveit2 import MoveIt2
from pymoveit2.robots import my_robot

import tf2_ros
import tf2_geometry_msgs

# Use Open3D and scipy for point cloud processing
import open3d as o3d
from scipy.spatial.transform import Rotation as R

# ═══════════════════════════════════════════════════════════════════════════════
# CONSTANTS & ARM DEFINITIONS
# ═══════════════════════════════════════════════════════════════════════════════

ARM_JOINT_NAMES = my_robot.joint_names()
GRIPPER_JOINTS = my_robot.gripper_joint_names()
ARM_BASE_LINK = my_robot.base_link_name()
ARM_EE_LINK = my_robot.end_effector_name()

# EEF physical offset
GRIPPER_OFFSET = 0.15
PEN_EXTENSION_M = 0.03
TOTAL_TIP_OFFSET = GRIPPER_OFFSET + PEN_EXTENSION_M

# Joint Limits (wider for IK)
JOINT_LIMITS = {
    "joint_1": (-0.950, 0.800),
    "joint_2": (-1.945, 1.967),
    "joint_3": (-1.461, 1.300),
    "joint_4": (-0.992, 1.890),
    "joint_5": (-1.400, 1.800),
}

# Arm geometry (forward kinematics)
J1_X, J1_Y, J1_Z = 0.06284, -0.14312, 0.1598
J2_DX, J2_DY, J2_DZ = -0.0206, 0.00492, 0.09216
J3_DX, J3_DY, J3_DZ = 0.0, 0.0, 0.15
J4_DX, J4_DY, J4_DZ = 0.0, 0.028, 0.05
J5_DX, J5_DY, J5_DZ = -0.004, 0.02, 0.065
TIP_DX, TIP_DY, TIP_DZ = 0.0, 0.0, 0.145

def _clip_joint(name, val):
    lo, hi = JOINT_LIMITS[name]
    return max(lo, min(hi, val))

# ═══════════════════════════════════════════════════════════════════════════════
# MATH & IK HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def _tx(x, y, z):
    return np.array([[1, 0, 0, x], [0, 1, 0, y], [0, 0, 1, z], [0, 0, 0, 1]], dtype=np.float64)

def _rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float64)

def _ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s, 0], [0, 1, 0, 0], [-s, 0, c, 0], [0, 0, 0, 1]], dtype=np.float64)

def _rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1]], dtype=np.float64)

def _fk_matrix(j1, j2, j3, j4, j5):
    """Return 4x4 transform of the PEN TIP frame relative to base."""
    T = np.eye(4, dtype=np.float64)
    T = T @ _tx(J1_X, J1_Y, J1_Z) @ _rz(j1)
    T = T @ _tx(J2_DX, J2_DY, J2_DZ) @ _ry(j2)
    T = T @ _tx(J3_DX, J3_DY, J3_DZ) @ _ry(j3)
    T = T @ _tx(J4_DX, J4_DY, J4_DZ) @ _rz(j4)
    T = T @ _tx(J5_DX, J5_DY, J5_DZ) @ _ry(j5)
    T = T @ _tx(TIP_DX, TIP_DY, TIP_DZ + PEN_EXTENSION_M)
    return T

def compute_6dof_ik(target_pos, target_z_dir, seed_joints=None, max_iters=100):
    """
    Computes 5-DOF IK using iterative Jacobian to match target position and
    align the end-effector's Z-axis with the target_z_dir (surface normal).
    Because we only have 5 joints, we can't perfectly achieve full 6D poses;
    we prioritize position and Z-axis alignment.
    """
    if seed_joints is None:
        joints = [0.0, 0.5, 0.5, 0.0, 1.0]
    else:
        joints = list(seed_joints)

    target_p = np.array(target_pos)
    target_z_dir = np.array(target_z_dir)
    target_z_dir = target_z_dir / np.linalg.norm(target_z_dir)

    best_j = None
    best_err = float('inf')

    for iteration in range(max_iters):
        T = _fk_matrix(*joints)
        current_p = T[0:3, 3]
        current_z_dir = T[0:3, 2] # The Z-axis of the tip frame points out of the pen

        pos_err = target_p - current_p
        
        # Cross product error for orientation (aligning Z-axes)
        ori_err = np.cross(current_z_dir, target_z_dir)
        
        # Combine into a 6D error vector (prioritize position slightly more)
        err_vec = np.hstack([pos_err, ori_err * 0.5])
        err_norm = np.linalg.norm(err_vec)

        if err_norm < best_err:
            best_err = err_norm
            best_j = joints.copy()

        if err_norm < 1e-4:
            break

        # Numerical Jacobian 6x5
        J = np.zeros((6, 5))
        eps = 1e-4
        for k in range(5):
            j_curr = joints.copy()
            j_curr[k] += eps
            T_plus = _fk_matrix(*j_curr)
            dp = (T_plus[0:3, 3] - current_p) / eps
            dz = (T_plus[0:3, 2] - current_z_dir) / eps
            d_ori = np.cross(current_z_dir, T_plus[0:3, 2]) / eps
            J[:, k] = np.hstack([dp, d_ori * 0.5])

        # Damped Least Squares
        lam = 0.01
        dj = np.linalg.solve(J.T @ J + lam**2 * np.eye(5), J.T @ err_vec)

        # Update joints with a small step size to prevent wild swings
        for k in range(5):
            joints[k] += dj[k] * 0.5
            joints[k] = _clip_joint(f"joint_{k+1}", joints[k])

    return best_j

# ═══════════════════════════════════════════════════════════════════════════════
# AUTO-PATH-PLANNER ALGORITHMS
# ═══════════════════════════════════════════════════════════════════════════════

def get_xy_angles_from_pc(normals_array):
    """Estimate roughly whether object curves more along X or Y."""
    vec_x = np.array([1., 0., 0.])
    vec_y = np.array([0., 1., 0.])
    
    Xs, Ys = [], []
    for norm in normals_array:
        norm = norm / (np.linalg.norm(norm) + 1e-6)
        angle_x = np.round(np.degrees((math.acos(np.dot(norm, vec_x)))))
        angle_y = np.round(np.degrees((math.acos(np.dot(norm, vec_y)))))
        Xs.append(angle_x)
        Ys.append(angle_y)
    
    return np.array(Xs), np.array(Ys)

def get_surface_waypoints(pcd, T_cam2base, sweep_axis='y', num_profiles=3, spacing=0.01):
    """
    Slice the point cloud and return sorted 3D waypoints with normals.
    This mimics the logic from `Auto_Path_Planner` generating contours over free-form surfaces.
    """
    PC_BBOX = pcd.get_axis_aligned_bounding_box()
    minB = PC_BBOX.min_bound
    maxB = PC_BBOX.max_bound

    # Ensure normals are estimated
    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.05, max_nn=30))
    pcd.orient_normals_towards_camera_location([0.0, 0.0, -1.0]) # Force normals upwards

    profiles = []

    if sweep_axis == 'y':  # Moving along Y-axis means slicing along X
        sweep_range = np.linspace(minB[0] + 0.01, maxB[0] - 0.01, num_profiles)
        
        for slice_x in sweep_range:
            # Crop a thin slice
            bbox = o3d.geometry.AxisAlignedBoundingBox(
                min_bound=(slice_x - spacing/2, minB[1], minB[2]),
                max_bound=(slice_x + spacing/2, maxB[1], maxB[2])
            )
            cropped = pcd.crop(bbox)
            if len(cropped.points) < 10:
                continue

            # Downsample and sort along Y
            cropped = cropped.voxel_down_sample(voxel_size=spacing)
            pts = np.array(cropped.points)
            nrms = np.array(cropped.normals)
            
            # Sort by Y ascending
            idx = np.argsort(pts[:, 1])
            pts = pts[idx]
            nrms = nrms[idx]
            
            profile = []
            for p, n in zip(pts, nrms):
                # Apply full 4x4 coordinate transform from camera to base_link
                pt_hom = np.array([p[0], p[1], p[2], 1.0])
                rx, ry, rz, _ = T_cam2base @ pt_hom
                
                # Transform normal vector (only rotate, no translation)
                norm_hom = np.array([n[0], n[1], n[2], 0.0])
                nrx, nry, nrz, _ = T_cam2base @ norm_hom
                norm_vec = np.array([nrx, nry, nrz])
                
                profile.append((np.array([rx, ry, rz]), norm_vec))
            
            profiles.append(profile)

    else:  # Move along X -> slice along Y
        sweep_range = np.linspace(minB[1] + 0.01, maxB[1] - 0.01, num_profiles)
        
        for slice_y in sweep_range:
            bbox = o3d.geometry.AxisAlignedBoundingBox(
                min_bound=(minB[0], slice_y - spacing/2, minB[2]),
                max_bound=(maxB[0], slice_y + spacing/2, maxB[2])
            )
            cropped = pcd.crop(bbox)
            if len(cropped.points) < 10:
                continue

            cropped = cropped.voxel_down_sample(voxel_size=spacing)
            pts = np.array(cropped.points)
            nrms = np.array(cropped.normals)
            
            # Sort by X ascending
            idx = np.argsort(pts[:, 0])
            pts = pts[idx]
            nrms = nrms[idx]
            
            profile = []
            for p, n in zip(pts, nrms):
                # Apply full 4x4 coordinate transform from camera to base_link
                pt_hom = np.array([p[0], p[1], p[2], 1.0])
                rx, ry, rz, _ = T_cam2base @ pt_hom
                
                # Transform normal vector (only rotate, no translation)
                norm_hom = np.array([n[0], n[1], n[2], 0.0])
                nrx, nry, nrz, _ = T_cam2base @ norm_hom
                norm_vec = np.array([nrx, nry, nrz])
                
                profile.append((np.array([rx, ry, rz]), norm_vec))
            
            profiles.append(profile)

    # Zig-zag pattern to avoid lifting the tool every time
    ordered_waypoints = []
    for i, prof in enumerate(profiles):
        if i % 2 != 0:
            prof = list(reversed(prof))
        ordered_waypoints.extend(prof)

    return ordered_waypoints

# ═══════════════════════════════════════════════════════════════════════════════
# ROS 2 NODE
# ═══════════════════════════════════════════════════════════════════════════════

class SurfaceSweepNode(Node):
    def __init__(self):
        super().__init__("surface_sweep_node")
        self.get_logger().info("Surface Sweep Node starting...")

        self.declare_parameter("sweep_axis", "y")
        self.declare_parameter("num_profiles", 3)
        self.declare_parameter("simulate", False)

        self._cam_intrinsics = None
        self._color_img = None
        self._depth_img = None
        self._cam_lock = threading.Lock()

        # Subscriptions
        qos_cam = QoSProfile(depth=1, reliability=QoSReliabilityPolicy.RELIABLE, durability=QoSDurabilityPolicy.VOLATILE)
        CAM = "/camera/realsense2_camera"
        self.create_subscription(CameraInfo, f"{CAM}/color/camera_info", self._info_cb, qos_cam)
        self.create_subscription(Image, f"{CAM}/color/image_raw", self._color_cb, qos_cam)
        self.create_subscription(Image, f"{CAM}/aligned_depth_to_color/image_raw", self._depth_cb, qos_cam)

        # TF2 setup
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        self._moveit_node = Node("sweep_moveit")
        moveit_cb = ReentrantCallbackGroup()

        self._arm = MoveIt2(
            node=self._moveit_node,
            joint_names=ARM_JOINT_NAMES,
            base_link_name=ARM_BASE_LINK,
            end_effector_name=ARM_EE_LINK,
            group_name="arm",
            callback_group=moveit_cb,
        )

        self._moveit_exec = MultiThreadedExecutor(num_threads=2)
        self._moveit_exec.add_node(self._moveit_node)

        self._spin_thread = threading.Thread(target=self._spin, daemon=True)
        self._spin_thread.start()

        self._marker_pub = self.create_publisher(MarkerArray, "/sweep_path_markers", 10)
        self._arm_traj_pub = self._moveit_node.create_publisher(JointTrajectory, "/arm_controller/joint_trajectory", 10)

        # Start sweep trigger
        self.create_service(Trigger, "~/start_sweep", self._start_cb)
        self.get_logger().info("Ready. Call /surface_sweep_node/start_sweep to begin.")

    def _spin(self):
        while rclpy.ok():
            try:
                self._moveit_exec.spin_once(timeout_sec=0.1)
            except Exception:
                pass

    def _info_cb(self, msg):
        self._cam_intrinsics = msg

    def _color_cb(self, msg):
        try:
            raw = np.frombuffer(msg.data, dtype=np.uint8)
            img = raw.reshape((msg.height, msg.width, 3)).copy()
            if msg.encoding == "rgb8":
                img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            with self._cam_lock:
                self._color_img = img
        except Exception as e:
            self.get_logger().error(f"Color CB Drop: {e}")

    def _depth_cb(self, msg):
        try:
            if msg.encoding in ("16UC1", "passthrough"):
                raw = np.frombuffer(msg.data, dtype=np.uint16)
                with self._cam_lock:
                    self._depth_img = raw.reshape((msg.height, msg.width)).astype(np.float32) * 0.001
        except Exception as e:
            self.get_logger().error(f"Depth CB Drop: {e}")

    def _publish_markers(self, waypoints):
        msg = MarkerArray()
        m = Marker()
        m.header.frame_id = ARM_BASE_LINK
        m.header.stamp = self.get_clock().now().to_msg()
        m.ns = "sweep_path"
        m.id = 0
        m.type = Marker.LINE_STRIP
        m.action = Marker.ADD
        m.scale.x = 0.005 # Line width
        m.color = ColorRGBA(r=0.0, g=1.0, b=0.0, a=1.0)

        for w in waypoints:
            pt = w["xyz"]
            m.points.append(Point(x=float(pt[0]), y=float(pt[1]), z=float(pt[2])))
        msg.markers.append(m)

        # Arrow markers for normals
        for i, w in enumerate(waypoints[::2]): # subsample for cleaner viz
            nrm = Marker()
            nrm.header = m.header
            nrm.ns = "normals"
            nrm.id = 1000 + i
            nrm.type = Marker.ARROW
            nrm.action = Marker.ADD
            nrm.scale.x = 0.002
            nrm.scale.y = 0.005
            nrm.scale.z = 0.005
            nrm.color = ColorRGBA(r=1.0, g=0.0, b=0.0, a=0.8)
            
            p1 = Point(x=float(w["xyz"][0]), y=float(w["xyz"][1]), z=float(w["xyz"][2]))
            # point the arrow away from surface along normal
            mag = 0.05
            p2 = Point(
                x=float(w["xyz"][0] + w["norm"][0]*mag),
                y=float(w["xyz"][1] + w["norm"][1]*mag),
                z=float(w["xyz"][2] + w["norm"][2]*mag)
            )
            nrm.points = [p1, p2]
            msg.markers.append(nrm)

        self._marker_pub.publish(msg)

    def generate_scene_pcd(self):
        with self._cam_lock:
            col = self._color_img
            dep = self._depth_img
            K = self._cam_intrinsics

        if col is None or dep is None or K is None:
            return None

        # Build Open3D pointcloud
        h, w = dep.shape
        o3d_color = o3d.geometry.Image(cv2.cvtColor(col, cv2.COLOR_BGR2RGB))
        o3d_depth = o3d.geometry.Image((dep * 1000.0).astype(np.uint16))

        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d_color, o3d_depth, depth_scale=1000.0, depth_trunc=1.5, convert_rgb_to_intensity=False
        )

        intrinsics = o3d.camera.PinholeCameraIntrinsic(w, h, K.k[0], K.k[4], K.k[2], K.k[5])
        pcd = o3d.geometry.PointCloud.create_from_rgbd_image(rgbd, intrinsics)
        
        # Simple bounding box crop for table objects
        bbox = o3d.geometry.AxisAlignedBoundingBox(
            min_bound=(-0.3, -0.3, 0.2),  # Adjust bounds based on Realsense setup
            max_bound=(0.3, 0.3, 0.65)
        )
        pcd = pcd.crop(bbox)
        
        # Remove outliers
        cl, ind = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
        pcd = pcd.select_by_index(ind)
        
        return pcd

    def _start_cb(self, req, resp):
        threading.Thread(target=self._run_sweep, daemon=True).start()
        resp.success = True
        return resp

    def _run_sweep(self):
        log = self.get_logger()
        log.info("Capturing Pointcloud...")
        
        pcd = self.generate_scene_pcd()
        if pcd is None or len(pcd.points) < 100:
            log.error("Failed to capture valid point cloud for sweeping.")
            return

        sweep_axis = self.get_parameter("sweep_axis").value
        num_profiles = self.get_parameter("num_profiles").value

        # Fetch Transform
        try:
            t = self.tf_buffer.lookup_transform(ARM_BASE_LINK, "camera_color_optical_frame", rclpy.time.Time(), rclpy.duration.Duration(seconds=2.0))
            
            # Construct 4x4 matrix from transform msg
            import scipy.spatial.transform.rotation as scr
            rot = scr.Rotation.from_quat([t.transform.rotation.x, t.transform.rotation.y, t.transform.rotation.z, t.transform.rotation.w])
            T_cam2base = np.eye(4)
            T_cam2base[:3, :3] = rot.as_matrix()
            T_cam2base[0, 3] = t.transform.translation.x
            T_cam2base[1, 3] = t.transform.translation.y
            T_cam2base[2, 3] = t.transform.translation.z
            log.info("Fetched TF transform from camera_color_optical_frame to base_link.")
        except Exception as e:
            log.error(f"Failed to fetch TF for camera: {e}")
            return

        # 1) Generate Waypoints from Open3D Profiling
        log.info("Generating sweeping profiles...")
        surface_points = get_surface_waypoints(pcd, T_cam2base, sweep_axis=sweep_axis, num_profiles=num_profiles)
        
        if not surface_points:
            log.error("Could not generate valid surface path.")
            return

        log.info(f"Generated {len(surface_points)} waypoints. Starting IK solve...")

        # 2) Solve Inverse Kinematics
        waypoints = []
        seed = None

        # Ensure a small offset from the surface so the pen touches, but doesn't crash
        SURFACE_OFFSET = 0.005 # 5mm
        
        total_pts = len(surface_points)
        for i, (xyz, norm) in enumerate(surface_points):
            # Target TCP position (we move slightly exactly ALONG normal to hover)
            target_pos = xyz + norm * SURFACE_OFFSET
            
            # The tool Z-axis should point INVERSE to the surface normal to press "down" into it
            # Normal points OUT of the surface, Tool Z points OUT of the pen tip.
            target_z_dir = -norm 

            joints = compute_6dof_ik(target_pos, target_z_dir, seed_joints=seed, max_iters=50)
            if joints is not None:
                waypoints.append({
                    "joints": joints,
                    "xyz": target_pos,
                    "norm": norm
                })
                seed = joints
            
            if i % 10 == 0:
                log.info(f"IK Progress: {i}/{total_pts}")

        if not waypoints:
            log.error("IK Failed for all points.")
            return

        log.info(f"Successfully solved IK for {len(waypoints)}/{total_pts} points.")
        self._publish_markers(waypoints)

        # 3) Build and Execute JointTrajectory
        log.info("Building trajectory...")
        traj_msg = JointTrajectory()
        traj_msg.joint_names = list(ARM_JOINT_NAMES)

        cumulative_time = 0.0
        time_per_wp = 0.2

        for i, wp in enumerate(waypoints):
            cumulative_time += time_per_wp
            pt = JointTrajectoryPoint()
            pt.positions = list(wp["joints"])
            # Smooth movement, no velocity stops between waypoints
            if i == 0 or i == len(waypoints) - 1:
                pt.velocities = [0.0] * len(ARM_JOINT_NAMES)
            pt.time_from_start = Duration(
                sec=int(cumulative_time),
                nanosec=int((cumulative_time % 1) * 1e9))
            traj_msg.points.append(pt)

        log.info("Executing Sweep Trajectory...")
        self._arm_traj_pub.publish(traj_msg)
        log.info("Trajectory sent to controllers.")

def main(args=None):
    rclpy.init(args=args)
    node = SurfaceSweepNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
