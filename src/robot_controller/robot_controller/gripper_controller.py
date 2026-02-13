#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from builtin_interfaces.msg import Duration

class GripperController(Node):
    def __init__(self):
        super().__init__("gripper_controller")
        
        # Publishers for the separate controllers
        self.arm_pub_ = self.create_publisher(JointTrajectory, "arm_controller/joint_trajectory", 10)
        self.gripper_pub_ = self.create_publisher(JointTrajectory, "gripper_controller/joint_trajectory", 10)
        
        # Subscription to the slider GUI (remapped to joint_commands)
        self.sub_ = self.create_subscription(JointState, "joint_commands", self.sliderCallback, 10)
        
        self.get_logger().info("Gripper Controller (Slider Interface) started")

    def sliderCallback(self, msg):
        arm_msg = JointTrajectory()
        gripper_msg = JointTrajectory()
        
        # Define expected joint names for our robot
        arm_joints = ["joint_1", "joint_2", "joint_3", "joint_4", "joint_5"]
        # Gripper has two joints: right gear (joint_6) and left gear (left_gear_joint)
        # They move in opposite directions to open/close the gripper
        gripper_joints = ["joint_6", "left_gear_joint"]
        
        arm_msg.joint_names = arm_joints
        gripper_msg.joint_names = ["joint_6"]  # Only joint_6; left_gear_joint is handled by left_gear_controller
        
        arm_point = JointTrajectoryPoint()
        gripper_point = JointTrajectoryPoint()
        
        # Create a dictionary for easy name-to-position lookup
        # This makes the code robust against the order of joints in the message
        cmd_map = {name: pos for name, pos in zip(msg.name, msg.position)}
        
        # Populate Arm Positions
        for name in arm_joints:
            pos = cmd_map.get(name, 0.0)
            arm_point.positions.append(float(pos))
            
        # Populate Gripper Positions — only joint_6
        right_gear_pos = cmd_map.get("joint_6", 0.0)
        gripper_point.positions.append(float(right_gear_pos))
            
        # Set a small time from start to allow smooth trajectory execution
        time_from_start = Duration(sec=0, nanosec=200000000) # 0.2s
        arm_point.time_from_start = time_from_start
        gripper_point.time_from_start = time_from_start
        
        arm_msg.points.append(arm_point)
        gripper_msg.points.append(gripper_point)
        
        self.arm_pub_.publish(arm_msg)
        self.gripper_pub_.publish(gripper_msg)

def main(args=None):
    rclpy.init(args=args)
    node = GripperController()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
