#!/usr/bin/env python3
"""
Debug State: Diagnostics for a specific target point.
1. Prints the FK of the CURRENT robot state (Verified Manual Pose).
2. Calls 'compute_ik' service to check if an IK solution exists for the target.
3. Prints detailed reasons for failure.
"""

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped, Point, Quaternion
from moveit_msgs.srv import GetPositionIK, GetStateValidity, GetPositionFK
from moveit_msgs.msg import PositionIKRequest, RobotState
from sensor_msgs.msg import JointState
import sys

# Target point to debug
TARGET_POS = [-0.0, 0.3, 0.65]

def main():
    rclpy.init()
    node = Node("debug_state")
    
    # 1. Setup Service Clients
    ik_client = node.create_client(GetPositionIK, "compute_ik")
    fk_client = node.create_client(GetPositionFK, "compute_fk") # <--- Added FK client
    validity_client = node.create_client(GetStateValidity, "check_state_validity")
    
    node.get_logger().info("Waiting for usage services...")
    if not ik_client.wait_for_service(timeout_sec=5.0):
        node.get_logger().error("compute_ik service not available!")
        return
    if not fk_client.wait_for_service(timeout_sec=5.0):
        node.get_logger().error("compute_fk service not available!")
        return

    # 2. Get Current Joint State (for seed and FK)
    current_joints = None
    def joint_cb(msg):
        nonlocal current_joints
        current_joints = msg
    
    sub = node.create_subscription(JointState, "joint_states", joint_cb, 10)
    
    node.get_logger().info("Waiting for joint_states...")
    while rclpy.ok() and current_joints is None:
        rclpy.spin_once(node, timeout_sec=1.0)
    
    if current_joints is None:
        node.get_logger().error("Could not get joint states!")
        return

    node.get_logger().info("Received joint states.")

    # 2.5 Compute FK for CURRENT state
    # This tells us exactly where the robot thinks it is right now.
    fk_req = GetPositionFK.Request()
    fk_req.header.frame_id = "ground_link"
    fk_req.fk_link_names = ["wrist_pitch_link"]
    fk_req.robot_state.joint_state = current_joints
    
    future = fk_client.call_async(fk_req)
    rclpy.spin_until_future_complete(node, future)
    fk_resp = future.result()
    
    if fk_resp.error_code.val == 1:
        current_pose = fk_resp.pose_stamped[0].pose
        pos = current_pose.position
        node.get_logger().info("==========================================")
        node.get_logger().info(f"CURRENT ROBOT POSE (FK):")
        node.get_logger().info(f"   X: {pos.x:.4f}")
        node.get_logger().info(f"   Y: {pos.y:.4f}")
        node.get_logger().info(f"   Z: {pos.z:.4f}")
        node.get_logger().info("==========================================")
        
        # Check delta
        dx = pos.x - TARGET_POS[0]
        dy = pos.y - TARGET_POS[1]
        dz = pos.z - TARGET_POS[2]
        dist = (dx**2 + dy**2 + dz**2)**0.5
        node.get_logger().info(f"Distance to Target: {dist:.4f} m")
    else:
        node.get_logger().warn("Could not compute FK for current state.")

    # 3. Construct IK Request
    req = GetPositionIK.Request()
    req.ik_request.group_name = "arm"
    req.ik_request.robot_state.joint_state = current_joints
    req.ik_request.avoid_collisions = False # DEBUG: Disable collision check
    
    ps = PoseStamped()
    ps.header.frame_id = "ground_link"
    ps.header.stamp = node.get_clock().now().to_msg()
    ps.pose.position.x = float(TARGET_POS[0])
    ps.pose.position.y = float(TARGET_POS[1])
    ps.pose.position.z = float(TARGET_POS[2])
    ps.pose.orientation.w = 1.0 
    
    req.ik_request.pose_stamped = ps
    req.ik_request.timeout.sec = 1
    
    node.get_logger().info(f"Querying IK for Target {TARGET_POS}...")
    
    future = ik_client.call_async(req)
    rclpy.spin_until_future_complete(node, future)
    resp = future.result()
    
    if resp.error_code.val == 1: # SUCCESS
        node.get_logger().info("SUCCESS: IK Solution FOUND!")
        sol_joints = resp.solution.joint_state
        node.get_logger().info(f"Solution Joints: {sol_joints.position}")
    else:
        node.get_logger().error(f"IK Failed with error code: {resp.error_code.val}")
        if resp.error_code.val == -31:
             node.get_logger().error("Reason: NO_IK_SOLUTION. (Unreachable or Solver Failed)")
        
    rclpy.shutdown()

if __name__ == "__main__":
    main()
