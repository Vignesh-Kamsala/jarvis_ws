#!/usr/bin/env python3
"""
record_kinematics.py - Manually train the robot arm's kinematics.

1. Ensure the arm is relaxed/unpowered so you can move it by hand.
2. Manually position the arm's gripper STRAIGHT DOWN at a known X, Y, Z.
3. Enter the physical X, Y, Z coordinates measured from the base (in cm).
4. The script saves the actual `joint_states` to `kinematics_calibration.json`.
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
import json
import os
import math
import threading
import time

FILE_PATH = os.path.expanduser("~/Pictures/robotic-hand/kinematics_calibration.json")

class RecordKinematics(Node):
    def __init__(self):
        super().__init__('record_kinematics')
        self.latest_joints = None
        self.sub = self.create_subscription(JointState, '/joint_states', self.js_cb, 10)
        
        self.data = []
        if os.path.exists(FILE_PATH):
            try:
                with open(FILE_PATH, 'r') as f:
                    self.data = json.load(f)
                self.get_logger().info(f"Loaded {len(self.data)} existing points.")
            except Exception as e:
                self.get_logger().error(f"Could not load: {e}")

    def js_cb(self, msg):
        joints = {}
        for n, p in zip(msg.name, msg.position):
            joints[n] = p
            
        try:
            self.latest_joints = [
                joints.get("joint_1", 0.0),
                joints.get("joint_2", 0.0),
                joints.get("joint_3", 0.0),
                joints.get("joint_4", 0.0),
                joints.get("joint_5", 0.0)
            ]
        except Exception:
            pass

    def run_prompt(self):
        print("="*60)
        print(" KINEMATICS RECORDER ".center(60, "="))
        print("="*60)
        print("1. Move the arm manually to a desired target.")
        print("2. Make sure the gripper is pointing STRAIGHT DOWN.")
        print("3. Enter the physical X,Y,Z coordinates measured from base (in cm).")
        print("4. We need at least 4 points to start interpolating!")
        print("="*60)
        
        while rclpy.ok():
            try:
                val = input("\nEnter physical X, Y, Z (cm) [e.g. 30,0,5] or 'q' to quit: ")
                if val.lower() == 'q':
                    break
                    
                parts = [float(p.strip()) for p in val.split(',')]
                if len(parts) != 3:
                    print("❌ Invalid format. Need exactly 3 numbers separated by commas.")
                    continue
                    
                if self.latest_joints is None:
                    print("❌ Still waiting for /joint_states... Check if robotic_arm_drivers is running.")
                    time.sleep(0.5)
                    continue
                    
                x, y, z = parts[0]/100.0, parts[1]/100.0, parts[2]/100.0
                j = list(self.latest_joints)
                
                self.data.append({
                    "x": x, "y": y, "z": z,
                    "joints": j
                })
                
                with open(FILE_PATH, 'w') as f:
                    json.dump(self.data, f, indent=2)
                
                print(f"✅ SAVED!  XYZ: ({x:.3f}, {y:.3f}, {z:.3f})m  -> Joints: {[f'{math.degrees(a):.1f}°' for a in j]}")
                print(f"Total points trained: {len(self.data)} (Need >= 4 for RBF)")
                
            except Exception as e:
                print(f"Error: {e}")
                
        print("\nExiting. If you have >= 4 points, the arms will now use your custom IK mapping!")
        os._exit(0)

def main():
    rclpy.init()
    node = RecordKinematics()
    
    t = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    t.start()
    
    time.sleep(1.0)
    node.run_prompt()

if __name__ == '__main__':
    main()
