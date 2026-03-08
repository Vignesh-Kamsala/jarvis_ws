"""
vision_pick_node.py — Vision-guided Pick-and-Place using YOLO11n + RealSense D435.

Subscribes to RealSense RGB+depth topics, runs YOLO11n object detection,
computes 3D coordinates via depth deprojection + TF2, and commands the
robot arm via pymoveit2 to pick detected objects and return to home.

Usage:
    ros2 run robotic_arm_drivers vision_pick_node
    ros2 service call /vision_pick/detect std_srvs/srv/Trigger
    ros2 service call /vision_pick/pick std_srvs/srv/Trigger
"""

import os
import time
import threading
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.qos import QoSProfile, QoSDurabilityPolicy, QoSReliabilityPolicy

from sensor_msgs.msg import Image, CameraInfo
from visualization_msgs.msg import Marker, MarkerArray
from std_srvs.srv import Trigger

from cv_bridge import CvBridge

import tf2_ros
from tf2_ros import TransformException

# ── YOLO ────────────────────────────────────────────────────────────
try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False

# ── pymoveit2 ───────────────────────────────────────────────────────
from pymoveit2 import MoveIt2, MoveIt2Gripper

# ═════════════════════════════════════════════════════════════════════
# CONFIG
# ═════════════════════════════════════════════════════════════════════

# Arm joints and links (must match SRDF)
ARM_JOINT_NAMES = ["joint_1", "joint_2", "joint_3", "joint_4", "joint_5"]
ARM_BASE_LINK = "ground_link"
ARM_EE_LINK = "wrist_pitch_link"
ARM_GROUP_NAME = "arm"

# Home position (all joints zero — SRDF "home" state)
HOME_JOINT_POSITIONS = [0.0, 0.0, 0.0, 0.0, 0.0]

GRIPPER_JOINT_NAMES = ["joint_6"]
GRIPPER_OPEN = [0.0]
GRIPPER_CLOSED = [0.27296]

# YOLO settings
YOLO_FALLBACK_PATHS = [
    "/home/smal/Pictures/robotic-hand/yolo11n.pt",
    "/home/smal/Pictures/robotic-hand/robotic_arm/yolo11n.pt",
]
YOLO_CONFIDENCE = 0.5

# Depth filtering (meters)
MIN_DEPTH_M = 0.15
MAX_DEPTH_M = 0.60

# Pick heights (meters, in robot base frame)
APPROACH_HEIGHT_OFFSET = 0.08   # hover above target
PICK_HEIGHT_OFFSET = 0.005      # lower to grasp
RETREAT_HEIGHT = 0.15           # lift after grasp

# Detection rate
DETECT_THROTTLE_SEC = 0.2  # 5 Hz max


# ═════════════════════════════════════════════════════════════════════
# NODE
# ═════════════════════════════════════════════════════════════════════

class VisionPickNode(Node):
    """
    ROS2 node for vision-guided pick-and-place.

    Pipeline:
      1. Subscribe to RGB + depth + camera_info from RealSense
      2. Run YOLO11n on RGB → bounding boxes
      3. Deproject bbox center + depth → 3D in camera optical frame
      4. TF2 transform → robot base frame (ground_link)
      5. /vision_pick/pick service → pick + return to home
    """

    def __init__(self):
        super().__init__("vision_pick_node")
        self.get_logger().info("Vision Pick Node starting...")

        self.cb_group = ReentrantCallbackGroup()
        self.bridge = CvBridge()

        # ── State ──────────────────────────────────────────────────
        self._latest_color = None
        self._latest_depth = None
        self._intrinsics = None
        self._detections = []
        self._detection_lock = threading.Lock()
        self._last_detect_time = 0.0
        self._picking = False

        # ── TF2 ────────────────────────────────────────────────────
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        # ── YOLO Model ─────────────────────────────────────────────
        self._model = None
        if YOLO_AVAILABLE:
            model_path = self._find_model()
            if model_path:
                self.get_logger().info(f"Loading YOLO model: {model_path}")
                self._model = YOLO(model_path)
                self.get_logger().info("YOLO model loaded ✓")
            else:
                self.get_logger().error("yolo11n.pt not found!")
        else:
            self.get_logger().error("ultralytics not installed!")

        # ── Subscribers ────────────────────────────────────────────
        qos = QoSProfile(
            depth=1,
            durability=QoSDurabilityPolicy.VOLATILE,
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
        )

        self.create_subscription(
            CameraInfo, "/camera_info",
            self._camera_info_cb, qos, callback_group=self.cb_group,
        )
        self.create_subscription(
            Image, "/color/image_raw",
            self._color_cb, qos, callback_group=self.cb_group,
        )
        # Subscribe to both aligned and raw depth (whichever is available)
        self.create_subscription(
            Image, "/aligned_depth_to_color/image_raw",
            self._depth_cb, qos, callback_group=self.cb_group,
        )
        self.create_subscription(
            Image, "/depth/image_rect_raw",
            self._depth_cb, qos, callback_group=self.cb_group,
        )

        # ── Publishers ─────────────────────────────────────────────
        self._marker_pub = self.create_publisher(
            MarkerArray, "/vision_pick/detections", 10
        )

        # ── Services ───────────────────────────────────────────────
        self.create_service(
            Trigger, "/vision_pick/detect", self._detect_srv_cb,
            callback_group=self.cb_group,
        )
        self.create_service(
            Trigger, "/vision_pick/pick", self._pick_srv_cb,
            callback_group=self.cb_group,
        )

        # ── MoveIt2 ───────────────────────────────────────────────
        self.get_logger().info("Connecting to MoveIt2...")
        self._moveit2 = MoveIt2(
            node=self,
            joint_names=ARM_JOINT_NAMES,
            base_link_name=ARM_BASE_LINK,
            end_effector_name=ARM_EE_LINK,
            group_name=ARM_GROUP_NAME,
            callback_group=self.cb_group,
        )
        self._gripper = MoveIt2Gripper(
            node=self,
            gripper_joint_names=GRIPPER_JOINT_NAMES,
            open_gripper_joint_positions=GRIPPER_OPEN,
            closed_gripper_joint_positions=GRIPPER_CLOSED,
            gripper_group_name="gripper",
            callback_group=self.cb_group,
        )
        self.get_logger().info("MoveIt2 connected ✓")

        # ── Detection timer ────────────────────────────────────────
        self.create_timer(
            DETECT_THROTTLE_SEC, self._detect_timer_cb,
            callback_group=self.cb_group,
        )

        self.get_logger().info("Vision Pick Node ready ✓")
        self.get_logger().info("  /vision_pick/detect — run detection")
        self.get_logger().info("  /vision_pick/pick   — pick best object + return home")

    # ─── Utility ──────────────────────────────────────────────────

    def _find_model(self):
        """Find YOLO model weights."""
        # Try relative to installed package first
        pkg_path = os.path.join(
            os.path.dirname(__file__), "..", "..", "..", "..", "yolo11n.pt"
        )
        if os.path.isfile(pkg_path):
            return os.path.abspath(pkg_path)
        for p in YOLO_FALLBACK_PATHS:
            if os.path.isfile(p):
                return p
        return None

    def _check_readiness(self):
        """Return error message if not ready, or None if ready."""
        missing = []
        if self._model is None:
            missing.append("YOLO model not loaded")
        if self._latest_color is None:
            missing.append("no RGB (/color/image_raw)")
        if self._latest_depth is None:
            missing.append("no depth (/aligned_depth_to_color/image_raw or /depth/image_rect_raw)")
        if self._intrinsics is None:
            missing.append("no intrinsics (/camera_info)")
        return "; ".join(missing) if missing else None

    # ─── Callbacks ────────────────────────────────────────────────

    def _camera_info_cb(self, msg: CameraInfo):
        if self._intrinsics is None:
            K = msg.k
            self._intrinsics = {
                "fx": K[0], "fy": K[4],
                "ppx": K[2], "ppy": K[5],
                "width": msg.width, "height": msg.height,
            }
            self.get_logger().info(
                f"Camera intrinsics: fx={K[0]:.1f}, fy={K[4]:.1f}, "
                f"cx={K[2]:.1f}, cy={K[5]:.1f}"
            )

    def _color_cb(self, msg: Image):
        self._latest_color = msg

    def _depth_cb(self, msg: Image):
        if self._latest_depth is None:
            self.get_logger().info(
                f"Depth stream received ✓ ({msg.encoding}, {msg.width}x{msg.height})"
            )
        self._latest_depth = msg

    # ─── Detection ────────────────────────────────────────────────

    def _detect_timer_cb(self):
        """Periodic background detection (throttled)."""
        if self._picking or self._model is None:
            return
        if self._latest_color is None or self._latest_depth is None:
            return
        if self._intrinsics is None:
            return

        now = time.monotonic()
        if now - self._last_detect_time < DETECT_THROTTLE_SEC:
            return
        self._last_detect_time = now

        try:
            self._run_detection()
        except Exception as e:
            self.get_logger().warn(f"Detection error: {e}")

    def _run_detection(self):
        """Run YOLO + depth deprojection + TF2 transform."""
        color_cv = self.bridge.imgmsg_to_cv2(self._latest_color, "bgr8")
        depth_msg = self._latest_depth

        # Convert depth to meters
        if depth_msg.encoding == "16UC1":
            depth_cv = self.bridge.imgmsg_to_cv2(depth_msg, "16UC1")
            depth_m = depth_cv.astype(np.float32) * 0.001
        elif depth_msg.encoding == "32FC1":
            depth_m = self.bridge.imgmsg_to_cv2(depth_msg, "32FC1")
        else:
            depth_cv = self.bridge.imgmsg_to_cv2(depth_msg, "passthrough")
            depth_m = depth_cv.astype(np.float32) * 0.001

        # YOLO inference
        results = self._model(color_cv, verbose=False, conf=YOLO_CONFIDENCE)

        detections = []
        if len(results) > 0 and results[0].boxes is not None:
            for box in results[0].boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])
                cls_name = self._model.names.get(cls_id, f"class_{cls_id}")

                # Bbox center pixel
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2

                # Robust depth via median in a 10x10 patch
                patch = depth_m[
                    max(0, cy - 5):min(depth_m.shape[0], cy + 5),
                    max(0, cx - 5):min(depth_m.shape[1], cx + 5),
                ]
                valid = patch[(patch > MIN_DEPTH_M) & (patch < MAX_DEPTH_M)]
                if len(valid) == 0:
                    continue
                depth_val = float(np.median(valid))

                # Deproject pixel → 3D point in camera optical frame
                K = self._intrinsics
                x_cam = (cx - K["ppx"]) * depth_val / K["fx"]
                y_cam = (cy - K["ppy"]) * depth_val / K["fy"]
                z_cam = depth_val

                # Transform camera optical frame → robot base frame
                robot_xyz = self._transform_to_robot(x_cam, y_cam, z_cam)
                if robot_xyz is None:
                    continue

                detections.append({
                    "class_name": cls_name,
                    "confidence": conf,
                    "bbox": (x1, y1, x2, y2),
                    "center_px": (cx, cy),
                    "depth_m": depth_val,
                    "camera_xyz": (x_cam, y_cam, z_cam),
                    "robot_xyz": robot_xyz,
                })

        with self._detection_lock:
            self._detections = detections

        self._publish_markers(detections)

        if detections:
            best = max(detections, key=lambda d: d["confidence"])
            rx, ry, rz = best["robot_xyz"]
            self.get_logger().info(
                f"Detected {len(detections)} objects. "
                f"Best: {best['class_name']} ({best['confidence']:.0%}) "
                f"at robot [{rx:.3f}, {ry:.3f}, {rz:.3f}]m"
            )

    def _transform_to_robot(self, x_cam, y_cam, z_cam):
        """Transform 3D point from camera_color_optical_frame → ground_link."""
        try:
            tf = self.tf_buffer.lookup_transform(
                "ground_link", "camera_color_optical_frame",
                rclpy.time.Time(),
                timeout=rclpy.duration.Duration(seconds=0.5),
            )
            t = tf.transform.translation
            q = tf.transform.rotation

            p = np.array([x_cam, y_cam, z_cam])
            p_rot = self._quat_rotate(q, p)
            return (p_rot[0] + t.x, p_rot[1] + t.y, p_rot[2] + t.z)

        except TransformException as e:
            self.get_logger().warn(f"TF failed: {e}")
            return None

    @staticmethod
    def _quat_rotate(q, v):
        """Rotate vector v by quaternion q (ROS x,y,z,w)."""
        qv = np.array([q.x, q.y, q.z])
        t = 2.0 * np.cross(qv, v)
        return v + q.w * t + np.cross(qv, t)

    # ─── RViz Markers ─────────────────────────────────────────────

    def _publish_markers(self, detections):
        marker_array = MarkerArray()

        clear = Marker()
        clear.action = Marker.DELETEALL
        marker_array.markers.append(clear)

        stamp = self.get_clock().now().to_msg()
        for i, det in enumerate(detections):
            rx, ry, rz = det["robot_xyz"]

            # Green sphere at object
            m = Marker()
            m.header.frame_id = "ground_link"
            m.header.stamp = stamp
            m.ns = "detections"
            m.id = i
            m.type = Marker.SPHERE
            m.action = Marker.ADD
            m.pose.position.x = rx
            m.pose.position.y = ry
            m.pose.position.z = rz
            m.pose.orientation.w = 1.0
            m.scale.x = m.scale.y = m.scale.z = 0.03
            m.color.g = 1.0
            m.color.a = 0.8
            m.lifetime.sec = 1
            marker_array.markers.append(m)

            # Label above
            t = Marker()
            t.header.frame_id = "ground_link"
            t.header.stamp = stamp
            t.ns = "labels"
            t.id = i
            t.type = Marker.TEXT_VIEW_FACING
            t.action = Marker.ADD
            t.pose.position.x = rx
            t.pose.position.y = ry
            t.pose.position.z = rz + 0.05
            t.text = f"{det['class_name']} {det['confidence']:.0%}"
            t.scale.z = 0.02
            t.color.r = t.color.g = t.color.b = t.color.a = 1.0
            t.lifetime.sec = 1
            marker_array.markers.append(t)

        self._marker_pub.publish(marker_array)

    # ─── Services ─────────────────────────────────────────────────

    def _detect_srv_cb(self, request, response):
        """Service: run detection and return found objects."""
        missing = self._check_readiness()
        if missing:
            response.success = False
            response.message = f"Not ready: {missing}"
            return response

        try:
            self._run_detection()
            with self._detection_lock:
                dets = list(self._detections)

            if dets:
                lines = []
                for d in dets:
                    rx, ry, rz = d["robot_xyz"]
                    lines.append(
                        f"  {d['class_name']} ({d['confidence']:.0%}): "
                        f"x={rx:.3f}, y={ry:.3f}, z={rz:.3f}m"
                    )
                response.success = True
                response.message = f"Detected {len(dets)} objects:\n" + "\n".join(lines)
            else:
                response.success = False
                response.message = "No objects detected"
        except Exception as e:
            response.success = False
            response.message = f"Detection failed: {e}"
        return response

    def _pick_srv_cb(self, request, response):
        """Service: detect → pick best object → return to home."""
        if self._picking:
            response.success = False
            response.message = "Already picking"
            return response

        missing = self._check_readiness()
        if missing:
            response.success = False
            response.message = f"Not ready: {missing}"
            return response

        self._picking = True
        try:
            self._run_detection()
            with self._detection_lock:
                dets = list(self._detections)

            if not dets:
                response.success = False
                response.message = "No objects detected for pick"
                return response

            best = max(dets, key=lambda d: d["confidence"])
            x, y, z = best["robot_xyz"]
            name = best["class_name"]

            self.get_logger().info(
                f"Picking '{name}' at [{x:.3f}, {y:.3f}, {z:.3f}]m"
            )

            success = self._execute_pick(x, y, z)
            if success:
                response.success = True
                response.message = f"Picked '{name}' at [{x:.3f}, {y:.3f}, {z:.3f}] → home ✓"
            else:
                response.success = False
                response.message = f"Pick failed for '{name}'"

        except Exception as e:
            response.success = False
            response.message = f"Pick error: {e}"
            self.get_logger().error(f"Pick error: {e}")
        finally:
            self._picking = False
        return response

    # ─── Pick Sequence ────────────────────────────────────────────

    def _execute_pick(self, x, y, z) -> bool:
        """
        Full pick-and-return sequence:
          1. Open gripper
          2. Move above target (approach)
          3. Descend to target
          4. Close gripper (grasp)
          5. Retreat (lift up)
          6. Return to home position
        """
        # Orientation: gripper pointing straight down
        quat_down = [0.0, 0.707107, 0.0, 0.707107]  # x,y,z,w

        # Step 1: Open gripper
        self.get_logger().info("Step 1/6: Opening gripper...")
        self._gripper.open()
        self._gripper.wait_until_executed()
        time.sleep(0.5)

        # Step 2: Approach (hover above target)
        approach_z = z + APPROACH_HEIGHT_OFFSET
        self.get_logger().info(
            f"Step 2/6: Approach [{x:.3f}, {y:.3f}, {approach_z:.3f}]..."
        )
        self._moveit2.move_to_pose(
            position=[x, y, approach_z],
            quat_xyzw=quat_down,
            cartesian=False,
        )
        self._moveit2.wait_until_executed()
        time.sleep(0.5)

        # Step 3: Descend to pick height
        pick_z = z + PICK_HEIGHT_OFFSET
        self.get_logger().info(
            f"Step 3/6: Descend to [{x:.3f}, {y:.3f}, {pick_z:.3f}]..."
        )
        self._moveit2.move_to_pose(
            position=[x, y, pick_z],
            quat_xyzw=quat_down,
            cartesian=True,
        )
        self._moveit2.wait_until_executed()
        time.sleep(0.3)

        # Step 4: Close gripper (grasp)
        self.get_logger().info("Step 4/6: Closing gripper...")
        self._gripper.close()
        self._gripper.wait_until_executed()
        time.sleep(0.5)

        # Step 5: Retreat (lift up)
        retreat_z = z + RETREAT_HEIGHT
        self.get_logger().info(
            f"Step 5/6: Retreat to [{x:.3f}, {y:.3f}, {retreat_z:.3f}]..."
        )
        self._moveit2.move_to_pose(
            position=[x, y, retreat_z],
            quat_xyzw=quat_down,
            cartesian=True,
        )
        self._moveit2.wait_until_executed()
        time.sleep(0.3)

        # Step 6: Return to home position
        self.get_logger().info("Step 6/6: Returning to home position...")
        self._moveit2.move_to_configuration(HOME_JOINT_POSITIONS)
        self._moveit2.wait_until_executed()

        self.get_logger().info("Pick complete → home ✓")
        return True


# ═════════════════════════════════════════════════════════════════════
# MAIN
# ═════════════════════════════════════════════════════════════════════

def main(args=None):
    rclpy.init(args=args)
    node = VisionPickNode()

    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)

    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
