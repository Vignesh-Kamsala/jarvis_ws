#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from rclpy.duration import Duration
import cv2
import numpy as np
from sensor_msgs.msg import Image
from std_msgs.msg import String
from cv_bridge import CvBridge
import tf2_ros
from transforms3d.quaternions import quat2mat
import math


def quaternion_matrix(quaternion):
    """Convert quaternion [x,y,z,w] to 4x4 homogeneous transformation matrix."""
    # transforms3d uses [w,x,y,z] format, so reorder
    if hasattr(quaternion, 'w'):
        q = [quaternion.w, quaternion.x, quaternion.y, quaternion.z]
    else:
        q = [quaternion[3], quaternion[0], quaternion[1], quaternion[2]]
    rot = quat2mat(q)
    T = np.eye(4)
    T[:3, :3] = rot
    T[:3, 3] = 0.0 
    return T


class ColorDetector(Node):
    def __init__(self):
        super().__init__('color_detector')

        # Parameters
        # Default surface height: 0.025m (Assuming blocks are on the ground)
        self.declare_parameter('surface_height', 0.05)   # base plate surface Z
        self.surface_height = self.get_parameter('surface_height').value

        # Subscriber
        self.image_sub = self.create_subscription(
            Image, '/camera/image_raw', self.image_callback, 10)

        # Publisher
        self.coords_pub = self.create_publisher(String, '/color_coordinates', 10)

        # OpenCV bridge
        self.bridge = CvBridge()

        # TF2 setup
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        # Camera intrinsic parameters computed from sensor config:
        #   hfov = 1.047 rad (60°), image = 640x480
        #   fx = (width/2) / tan(hfov/2) = 320 / tan(0.5235) = 554.26
        #   fy = fx (square pixels)
        #   cx = width/2, cy = height/2
        self.fx = 585.0
        self.fy = 588.0
        # Will be updated in image_callback
        self.cx = 320.0 
        self.cy = 240.0 
        self.intrinsics_initialized = False

        self.camera_z = 1.0

        # Store latest Transform for mouse usage
        self.latest_transform = None
        
        # Store latest click for display
        self.last_click_uv = None
        self.last_click_xyz = None # String to display

        self.get_logger().info(
            f"Color Detector started. surface_height={self.surface_height}, "
            f"depth={self.camera_z - self.surface_height:.2f}m"
        )
        
        # Setup Mouse Callback
        cv2.namedWindow("Color Detection", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Color Detection", 640, 480)
        cv2.setMouseCallback("Color Detection", self.mouse_callback)

    def mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.get_logger().info(f"Mouse Click at Pixel: ({x}, {y})")
            
            # Use the same logic as image_callback to get 3D coords
            depth = self.camera_z - self.surface_height
            
            # Pinhole Model
            X_opt = (x - self.cx) / self.fx * depth
            Y_opt = (y - self.cy) / self.fy * depth
            Z_opt = depth
            
            # Transform to World
            if self.latest_transform:
                try:
                    t = self.latest_transform
                    trans = np.array([
                        t.transform.translation.x,
                        t.transform.translation.y,
                        t.transform.translation.z
                    ])
                    rot = t.transform.rotation # Object with x,y,z,w
                    
                    T = quaternion_matrix(rot)
                    T[:3, 3] = trans
                    
                    pt_opt = np.array([X_opt, Y_opt, Z_opt, 1.0])
                    pt_base = T @ pt_opt
                    
                    # Store for display
                    self.last_click_uv = (x, y)
                    self.last_click_xyz = f"X:{pt_base[0]:.3f} Y:{pt_base[1]:.3f} Z:{pt_base[2]:.3f}"
                    
                    self.get_logger().info(f"CLICK: {self.last_click_xyz}")

                except Exception as e:
                     self.get_logger().error(f"Error transforming mouse click: {e}")
                     self.last_click_xyz = "TF Error"
            else:
                self.get_logger().warn("No TF available yet.")
                self.last_click_xyz = "No TF"

    def image_callback(self, msg):
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as e:
            self.get_logger().error(f"Failed to convert image: {e}")
            return

        # Update intrinsics once based on actual image size
        if not self.intrinsics_initialized:
            h, w = frame.shape[:2]
            self.cx = w / 2.0
            self.cy = h / 2.0
            self.get_logger().info(f"Camera Intrinsics Updated: {w}x{h} -> cx={self.cx}, cy={self.cy}")
            self.intrinsics_initialized = True

        # Convert to HSV
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # Define color ranges (HSV)
        # Handle Red wrap-around (0-10 and 170-180)
        # Dictionary format: "Color": [ (lower1, upper1), (lower2, upper2), ... ]
        color_ranges = {
            "R": [
                ([0, 120, 70], [10, 255, 255]),      # Low Hue Red
                ([170, 120, 70], [180, 255, 255])    # High Hue Red
            ],
            "G": [
                ([55, 200, 200], [60, 255, 255])
            ],
            "B": [
                ([90, 200, 200], [128, 255, 255])
            ]
        }

        for color_id, ranges in color_ranges.items():
            # Combine masks for all ranges of this color
            mask = None
            for (lower, upper) in ranges:
                lower = np.array(lower)
                upper = np.array(upper)
                current_mask = cv2.inRange(hsv, lower, upper)
                if mask is None:
                    mask = current_mask
                else:
                    mask = cv2.bitwise_or(mask, current_mask)

            # Noise removal
            mask = cv2.erode(mask, None, iterations=2)
            mask = cv2.dilate(mask, None, iterations=2)

            # Find contours
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            for cnt in contours:
                if cv2.contourArea(cnt) > 50:
                    x, y, w, h = cv2.boundingRect(cnt)
                    cx_pix, cy_pix = x + w // 2, y + h // 2

                    # Draw bounding box + label
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 255), 2)
                    cv2.putText(frame, color_id, (x, y - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

                    # Depth from camera to object surface
                    depth = self.camera_z - self.surface_height

                    # Standard pinhole model in camera optical frame
                    # Optical frame: X=right, Y=down, Z=forward (into scene)
                    X_opt = (cx_pix - self.cx) / self.fx * depth
                    Y_opt = (cy_pix - self.cy) / self.fy * depth
                    Z_opt = depth

                    try:
                        # LOOKUP TRANSFORM WITH TIMEOUT
                        # Note: If frames are dropping (zombie sim), this will fail.
                        if self.tf_buffer.can_transform("ground_link", "camera_link_optical", rclpy.time.Time(), timeout=Duration(seconds=0.1)):
                            t = self.tf_buffer.lookup_transform(
                                "ground_link",
                                "camera_link_optical",
                                rclpy.time.Time())

                            # Build 4x4 transformation matrix
                            trans = np.array([
                                t.transform.translation.x,
                                t.transform.translation.y,
                                t.transform.translation.z
                            ])

                            rot = [
                                t.transform.rotation.x,
                                t.transform.rotation.y,
                                t.transform.rotation.z,
                                t.transform.rotation.w
                            ]

                            T = quaternion_matrix(rot)
                            T[:3, 3] = trans

                            # Transform point from optical frame to ground_link frame
                            pt_opt = np.array([X_opt, Y_opt, Z_opt, 1.0])
                            pt_base = T @ pt_opt
                            
                            # Save transform for mouse usage
                            self.latest_transform = t

                            # Publish: color_id, x, y, z in ground_link frame
                            msg_str = f"{color_id},{pt_base[0]:.3f},{pt_base[1]:.3f},{pt_base[2]:.3f}"
                            self.coords_pub.publish(String(data=msg_str))
                            # Reduce log spam: only log every ~60 frames or so if needed, or remove info log
                            # self.get_logger().info(msg_str)
                        else:
                             # Don't spam warnings if just missed one frame
                             pass

                    except (tf2_ros.LookupException,
                            tf2_ros.ConnectivityException,
                            tf2_ros.ExtrapolationException) as e:
                        self.get_logger().warn(f"TF lookup failed: {e}")
                    except Exception as e:
                        self.get_logger().error(f"Unexpected error in TF transform: {e}")

        # Draw latest click if available
        if self.last_click_uv and self.last_click_xyz:
            cv2.circle(frame, self.last_click_uv, 5, (0, 0, 255), -1)
            cv2.putText(frame, self.last_click_xyz, (self.last_click_uv[0] + 10, self.last_click_uv[1]), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        # Show image
        try:
            # Window created in __init__
            cv2.imshow("Color Detection", frame)
            cv2.waitKey(1)
        except Exception as e:
            self.get_logger().warn(f"OpenCV display error: {e}")


def main(args=None):
    rclpy.init(args=args)
    node = ColorDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
