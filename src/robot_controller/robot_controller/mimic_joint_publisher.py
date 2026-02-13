#!/usr/bin/env python3
"""
Mimic Joint Publisher for left_gear_joint.

Since ign_ros2_control doesn't support mimic joints natively,
this node subscribes to /joint_states, reads joint_6 position,
and publishes the same value to the left_gear_controller.
"""
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray


class MimicJointPublisher(Node):
    def __init__(self):
        super().__init__("mimic_joint_publisher")

        self.pub_ = self.create_publisher(
            Float64MultiArray,
            "/left_gear_controller/commands",
            10
        )

        self.sub_ = self.create_subscription(
            JointState,
            "/joint_states",
            self.joint_state_callback,
            10
        )

        self.get_logger().info(
            "Mimic joint publisher started: joint_6 -> left_gear_joint"
        )

    def joint_state_callback(self, msg: JointState):
        if "joint_6" not in msg.name:
            return

        idx = msg.name.index("joint_6")
        position = msg.position[idx]

        cmd = Float64MultiArray()
        cmd.data = [position]
        self.pub_.publish(cmd)


def main(args=None):
    rclpy.init(args=args)
    node = MimicJointPublisher()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
