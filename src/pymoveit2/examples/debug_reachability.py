#!/usr/bin/env python3
"""
Debug Reachability (User Joints Version): 
1. Moves arm to USER-PROVIDED joint angles (red_box).
2. Gets current pose from TF (XYZ).
3. This tells us the VALID coordinates for that pose.
"""

from threading import Thread
import rclpy
from rclpy.node import Node
from rclpy.callback_groups import ReentrantCallbackGroup
from pymoveit2 import MoveIt2
from pymoveit2.robots import my_robot
import tf2_ros
import time

# User provided joints for "red_box"
# 'joint_1': 1.633, 'joint_2': 1.11464, 'joint_3': 0.81681, 'joint_4': 0.0, 'joint_5': 0.5592
USER_JOINTS = [1.633, 1.11464, 0.81681, 0.0, 0.5592]

def main():
    rclpy.init()
    node = Node("debug_reachability")
    callback_group = ReentrantCallbackGroup()

    # MoveIt2 setup
    moveit2 = MoveIt2(
        node=node,
        joint_names=my_robot.joint_names(),
        base_link_name=my_robot.base_link_name(),
        end_effector_name=my_robot.end_effector_name(),
        group_name=my_robot.MOVE_GROUP_ARM,
        callback_group=callback_group,
    )
    
    # TF setup
    tf_buffer = tf2_ros.Buffer()
    tf_listener = tf2_ros.TransformListener(tf_buffer, node)

    executor = rclpy.executors.MultiThreadedExecutor(2)
    executor.add_node(node)
    executor_thread = Thread(target=executor.spin, daemon=True)
    executor_thread.start()
    
    node.create_rate(1.0).sleep()

    # 1. Move to User Joints
    node.get_logger().info(f"STEP 1: Moving to User Joints: {USER_JOINTS}...")
    moveit2.move_to_configuration(USER_JOINTS)
    moveit2.wait_until_executed()
    
    # 2. Get Current Pose (TF)
    node.get_logger().info("STEP 2: Getting Resulting Pose from TF...")
    
    try:
        # Lookup transform base_link -> end_effector
        # Wait up to 5 seconds
        target_frame = my_robot.end_effector_name()
        source_frame = my_robot.base_link_name() # "ground_link"
        
        target_found = tf_buffer.can_transform(source_frame, target_frame, rclpy.time.Time(), timeout=rclpy.duration.Duration(seconds=5.0))
        if not target_found:
             node.get_logger().error(f"Timed out waiting for transform {source_frame} -> {target_frame}")
             return

        t = tf_buffer.lookup_transform(
            source_frame,
            target_frame,
            rclpy.time.Time())
            
        pos = t.transform.translation
        ori = t.transform.rotation
        
        node.get_logger().info("==========================================")
        node.get_logger().info(f"VALID POSE FOR USER JOINTS:")
        node.get_logger().info(f"   X: {pos.x:.4f}")
        node.get_logger().info(f"   Y: {pos.y:.4f}")
        node.get_logger().info(f"   Z: {pos.z:.4f}")
        node.get_logger().info("==========================================")
        
        # 3. Try to plan BACK to this pose using IK to verify solver
        node.get_logger().info("STEP 3: verifying IK can solve for this point...")
        
        # Move home first to make it a challenge
        # moveit2.move_to_configuration([0.0]*5)
        # moveit2.wait_until_executed()

        # Plan to the point we just found
        moveit2.set_position_goal(
            position=t.transform.translation,
            tolerance=0.01,
        )
        traj = moveit2.plan()
        if traj:
             node.get_logger().info("SUCCESS: IK Solver can find this point!")
        else:
             node.get_logger().error("FAILURE: IK Solver cannot find this point (MoveIt Config Issue?)")

    except Exception as e:
        node.get_logger().error(f"TF Lookup failed with exception: {e}")

    rclpy.shutdown()
    executor_thread.join()

if __name__ == "__main__":
    main()
