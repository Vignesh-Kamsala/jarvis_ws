#!/usr/bin/env python3
"""
depth_to_pointcloud — Convert aligned depth + color images to PointCloud2.

Subscribes:
  /camera/realsense2_camera/aligned_depth_to_color/image_raw  (depth, 16UC1)
  /camera/realsense2_camera/color/image_raw                   (color, BGR8)
  /camera/realsense2_camera/color/camera_info                 (intrinsics)

Publishes:
  /camera/depth/points  (sensor_msgs/PointCloud2, coloured)
"""

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSDurabilityPolicy
from sensor_msgs.msg import Image, CameraInfo, PointCloud2, PointField
from std_msgs.msg import Header
import numpy as np
import struct


class DepthToPointCloud(Node):
    def __init__(self):
        super().__init__("depth_to_pointcloud")
        self.get_logger().info("Depth → PointCloud2 node starting...")

        self._intrinsics = None
        self._color_img = None

        qos = QoSProfile(
            depth=1,
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.VOLATILE,
        )

        CAM = "/camera/realsense2_camera"
        self.create_subscription(CameraInfo, f"{CAM}/color/camera_info", self._info_cb, qos)
        self.create_subscription(Image, f"{CAM}/color/image_raw", self._color_cb, qos)
        self.create_subscription(
            Image, f"{CAM}/aligned_depth_to_color/image_raw", self._depth_cb, qos
        )

        self._pc_pub = self.create_publisher(PointCloud2, "/camera/depth/points", 10)
        self._count = 0

    def _info_cb(self, msg):
        if self._intrinsics is None:
            K = msg.k
            self._intrinsics = {
                "fx": K[0], "fy": K[4], "cx": K[2], "cy": K[5],
                "width": msg.width, "height": msg.height,
            }
            self.get_logger().info(
                f"Intrinsics: fx={K[0]:.1f} fy={K[4]:.1f} cx={K[2]:.1f} cy={K[5]:.1f}"
            )

    def _color_cb(self, msg):
        w, h = msg.width, msg.height
        if msg.encoding == "rgb8":
            self._color_img = np.frombuffer(msg.data, dtype=np.uint8).reshape(h, w, 3)
        elif msg.encoding == "bgr8":
            raw = np.frombuffer(msg.data, dtype=np.uint8).reshape(h, w, 3)
            self._color_img = raw[:, :, ::-1]  # BGR → RGB
        else:
            self._color_img = None

    def _depth_cb(self, msg):
        if self._intrinsics is None or self._color_img is None:
            return

        intr = self._intrinsics
        w, h = msg.width, msg.height

        # Parse depth image
        depth = np.frombuffer(msg.data, dtype=np.uint16).reshape(h, w).astype(np.float32)
        depth_m = depth * 0.001  # mm → m

        # Downsample for performance (every 4th pixel)
        step = 4
        rows = np.arange(0, h, step)
        cols = np.arange(0, w, step)
        vv, uu = np.meshgrid(rows, cols, indexing="ij")

        d = depth_m[vv, uu]
        valid = d > 0.1  # skip invalid/too-close

        u_valid = uu[valid].astype(np.float32)
        v_valid = vv[valid].astype(np.float32)
        d_valid = d[valid]

        # Deproject to 3D
        x = (u_valid - intr["cx"]) * d_valid / intr["fx"]
        y = (v_valid - intr["cy"]) * d_valid / intr["fy"]
        z = d_valid

        # Get colour for each point
        color_img = self._color_img
        if color_img.shape[:2] != (h, w):
            return
        r = color_img[vv[valid], uu[valid], 0].astype(np.uint32)
        g = color_img[vv[valid], uu[valid], 1].astype(np.uint32)
        b = color_img[vv[valid], uu[valid], 2].astype(np.uint32)
        rgb_packed = (r << 16) | (g << 8) | b
        rgb_float = np.array(
            [struct.unpack("f", struct.pack("I", c))[0] for c in rgb_packed],
            dtype=np.float32,
        )

        # Build PointCloud2 message
        n = len(x)
        points = np.zeros(n, dtype=[
            ("x", np.float32), ("y", np.float32), ("z", np.float32), ("rgb", np.float32)
        ])
        points["x"] = x
        points["y"] = y
        points["z"] = z
        points["rgb"] = rgb_float

        pc_msg = PointCloud2()
        pc_msg.header = Header()
        pc_msg.header.stamp = self.get_clock().now().to_msg()
        pc_msg.header.frame_id = "camera_color_optical_frame"
        pc_msg.height = 1
        pc_msg.width = n
        pc_msg.fields = [
            PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
            PointField(name="rgb", offset=12, datatype=PointField.FLOAT32, count=1),
        ]
        pc_msg.is_bigendian = False
        pc_msg.point_step = 16
        pc_msg.row_step = 16 * n
        pc_msg.data = points.tobytes()
        pc_msg.is_dense = True

        self._pc_pub.publish(pc_msg)

        self._count += 1
        if self._count % 30 == 1:
            self.get_logger().info(f"Published point cloud: {n} points")


def main(args=None):
    rclpy.init(args=args)
    node = DepthToPointCloud()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
