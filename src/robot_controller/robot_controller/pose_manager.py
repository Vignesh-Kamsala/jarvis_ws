#!/usr/bin/env python3
"""
Pose Manager Node with GUI - Save, load, and delete named joint poses.

Launches a tkinter window with:
  - Text entry for pose name
  - Save / Load / Delete buttons
  - List of all saved poses (click to select)
"""
import os
import threading
import tkinter as tk
from tkinter import messagebox
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from builtin_interfaces.msg import Duration
import yaml


class PoseManager(Node):
    def __init__(self):
        super().__init__('pose_manager')

        # Parameters
        self.declare_parameter('poses_file', os.path.expanduser('~/jarvis_ws/saved_poses.yaml'))
        self.poses_file = self.get_parameter('poses_file').value

        self.declare_parameter('execution_time', 2.0)
        self.execution_time = self.get_parameter('execution_time').value

        # Joint names
        self.arm_joints = ['joint_1', 'joint_2', 'joint_3', 'joint_4', 'joint_5']
        self.gripper_joints = ['joint_6']

        # Latest joint state
        self.latest_joint_state = None

        # Subscribers
        self.joint_state_sub = self.create_subscription(
            JointState, '/joint_states', self.joint_state_callback, 10)

        # Publishers
        self.arm_pub = self.create_publisher(
            JointTrajectory, 'arm_controller/joint_trajectory', 10)
        self.gripper_pub = self.create_publisher(
            JointTrajectory, 'gripper_controller/joint_trajectory', 10)

        self.get_logger().info(f'Pose Manager started. Poses file: {self.poses_file}')

    def joint_state_callback(self, msg):
        self.latest_joint_state = msg

    # ─── SAVE ────────────────────────────────────────────────────────────

    def save_pose(self, name):
        if self.latest_joint_state is None:
            return False, 'No joint states received yet.'

        state_map = {n: p for n, p in zip(
            self.latest_joint_state.name, self.latest_joint_state.position)}

        pose = {}
        for joint in self.arm_joints + ['joint_6']:
            if joint in state_map:
                pose[joint] = round(float(state_map[joint]), 5)
            else:
                pose[joint] = 0.0

        all_poses = self._load_yaml()
        all_poses[name] = pose
        self._save_yaml(all_poses)
        self.get_logger().info(f'Saved pose "{name}": {pose}')
        return True, f'Saved "{name}"'

    # ─── LOAD & EXECUTE ─────────────────────────────────────────────────

    def load_pose(self, name):
        all_poses = self._load_yaml()
        if name not in all_poses:
            return False, f'Pose "{name}" not found.'

        pose = all_poses[name]

        # Arm trajectory
        arm_msg = JointTrajectory()
        arm_msg.joint_names = self.arm_joints
        arm_point = JointTrajectoryPoint()
        for joint in self.arm_joints:
            arm_point.positions.append(float(pose.get(joint, 0.0)))
        arm_point.time_from_start = Duration(
            sec=int(self.execution_time),
            nanosec=int((self.execution_time % 1) * 1e9))
        arm_msg.points.append(arm_point)

        # Gripper trajectory
        gripper_msg = JointTrajectory()
        gripper_msg.joint_names = self.gripper_joints
        gripper_point = JointTrajectoryPoint()
        right_gear_pos = float(pose.get('joint_6', 0.0))
        gripper_point.positions.append(right_gear_pos)
        gripper_point.time_from_start = Duration(
            sec=int(self.execution_time),
            nanosec=int((self.execution_time % 1) * 1e9))
        gripper_msg.points.append(gripper_point)

        self.arm_pub.publish(arm_msg)
        self.gripper_pub.publish(gripper_msg)
        self.get_logger().info(f'Loading pose "{name}": {pose}')
        return True, f'Loading "{name}"'

    # ─── DELETE ──────────────────────────────────────────────────────────

    def delete_pose(self, name):
        all_poses = self._load_yaml()
        if name not in all_poses:
            return False, f'Pose "{name}" not found.'
        del all_poses[name]
        self._save_yaml(all_poses)
        self.get_logger().info(f'Deleted pose "{name}"')
        return True, f'Deleted "{name}"'

    # ─── LIST ────────────────────────────────────────────────────────────

    def get_all_poses(self):
        return self._load_yaml()

    # ─── YAML helpers ────────────────────────────────────────────────────

    def _load_yaml(self):
        if not os.path.exists(self.poses_file):
            return {}
        try:
            with open(self.poses_file, 'r') as f:
                data = yaml.safe_load(f)
                return data if isinstance(data, dict) else {}
        except Exception as e:
            self.get_logger().error(f'Failed to read {self.poses_file}: {e}')
            return {}

    def _save_yaml(self, data):
        try:
            os.makedirs(os.path.dirname(self.poses_file), exist_ok=True)
            with open(self.poses_file, 'w') as f:
                yaml.dump(data, f, default_flow_style=False, sort_keys=False)
        except Exception as e:
            self.get_logger().error(f'Failed to write {self.poses_file}: {e}')


# ═══════════════════════════════════════════════════════════════════════
#  GUI
# ═══════════════════════════════════════════════════════════════════════

class PoseManagerGUI:
    def __init__(self, node):
        self.node = node

        self.root = tk.Tk()
        self.root.title('Pose Manager')
        self.root.configure(bg='#2b2b2b')
        self.root.resizable(False, False)

        # ─── Styles ──────────────────────────────────────────────────
        bg = '#2b2b2b'
        fg = '#e0e0e0'
        accent = '#4CAF50'
        btn_bg = '#3c3c3c'
        entry_bg = '#3c3c3c'
        listbox_bg = '#333333'
        font = ('Segoe UI', 11)
        font_bold = ('Segoe UI', 11, 'bold')

        # ─── Title ───────────────────────────────────────────────────
        tk.Label(self.root, text='🤖 Pose Manager', font=('Segoe UI', 14, 'bold'),
                 bg=bg, fg=accent).pack(pady=(10, 5))

        # ─── Name Entry ─────────────────────────────────────────────
        entry_frame = tk.Frame(self.root, bg=bg)
        entry_frame.pack(padx=15, pady=5, fill='x')

        tk.Label(entry_frame, text='Pose Name:', font=font, bg=bg, fg=fg).pack(side='left')
        self.name_entry = tk.Entry(entry_frame, font=font, bg=entry_bg, fg=fg,
                                    insertbackground=fg, relief='flat', bd=5)
        self.name_entry.pack(side='left', fill='x', expand=True, padx=(8, 0))

        # ─── Buttons ────────────────────────────────────────────────
        btn_frame = tk.Frame(self.root, bg=bg)
        btn_frame.pack(padx=15, pady=8, fill='x')

        btn_style = dict(font=font_bold, relief='flat', bd=0, padx=15, pady=6, cursor='hand2')

        tk.Button(btn_frame, text='💾 Save', bg='#4CAF50', fg='white',
                  activebackground='#66BB6A', command=self.on_save,
                  **btn_style).pack(side='left', expand=True, fill='x', padx=2)

        tk.Button(btn_frame, text='▶ Load', bg='#2196F3', fg='white',
                  activebackground='#42A5F5', command=self.on_load,
                  **btn_style).pack(side='left', expand=True, fill='x', padx=2)

        tk.Button(btn_frame, text='🗑 Delete', bg='#F44336', fg='white',
                  activebackground='#EF5350', command=self.on_delete,
                  **btn_style).pack(side='left', expand=True, fill='x', padx=2)

        # ─── Pose List ──────────────────────────────────────────────
        tk.Label(self.root, text='Saved Poses:', font=font, bg=bg, fg=fg).pack(
            padx=15, pady=(5, 2), anchor='w')

        list_frame = tk.Frame(self.root, bg=bg)
        list_frame.pack(padx=15, pady=(0, 5), fill='both', expand=True)

        scrollbar = tk.Scrollbar(list_frame)
        scrollbar.pack(side='right', fill='y')

        self.pose_listbox = tk.Listbox(list_frame, font=font, bg=listbox_bg, fg=fg,
                                        selectbackground=accent, selectforeground='white',
                                        relief='flat', bd=5, height=8,
                                        yscrollcommand=scrollbar.set)
        self.pose_listbox.pack(fill='both', expand=True)
        scrollbar.config(command=self.pose_listbox.yview)

        self.pose_listbox.bind('<<ListboxSelect>>', self.on_listbox_select)

        # ─── Status Bar ─────────────────────────────────────────────
        self.status_var = tk.StringVar(value='Ready')
        tk.Label(self.root, textvariable=self.status_var, font=('Segoe UI', 9),
                 bg='#1e1e1e', fg='#888888', anchor='w', padx=10, pady=4).pack(
            fill='x', side='bottom')

        # ─── Detail Panel ───────────────────────────────────────────
        self.detail_var = tk.StringVar(value='')
        tk.Label(self.root, textvariable=self.detail_var, font=('Courier', 9),
                 bg=bg, fg='#aaaaaa', anchor='w', justify='left', padx=15).pack(
            fill='x', pady=(0, 5))

        # Refresh pose list
        self.refresh_list()

        # Set window size
        self.root.geometry('380x450')

    def refresh_list(self):
        self.pose_listbox.delete(0, tk.END)
        poses = self.node.get_all_poses()
        for name in poses:
            self.pose_listbox.insert(tk.END, name)

    def get_selected_name(self):
        """Get pose name from entry, or from listbox selection if entry is empty."""
        name = self.name_entry.get().strip()
        if not name:
            sel = self.pose_listbox.curselection()
            if sel:
                name = self.pose_listbox.get(sel[0])
        return name

    def on_listbox_select(self, event):
        sel = self.pose_listbox.curselection()
        if sel:
            name = self.pose_listbox.get(sel[0])
            self.name_entry.delete(0, tk.END)
            self.name_entry.insert(0, name)
            # Show joint values
            poses = self.node.get_all_poses()
            if name in poses:
                details = '  '.join(f'{k}: {v:.3f}' for k, v in poses[name].items())
                self.detail_var.set(details)

    def on_save(self):
        name = self.name_entry.get().strip()
        if not name:
            messagebox.showwarning('Pose Manager', 'Enter a pose name first.')
            return
        ok, msg = self.node.save_pose(name)
        self.status_var.set(msg)
        if ok:
            self.refresh_list()

    def on_load(self):
        name = self.get_selected_name()
        if not name:
            messagebox.showwarning('Pose Manager', 'Select or enter a pose name.')
            return
        ok, msg = self.node.load_pose(name)
        self.status_var.set(msg)

    def on_delete(self):
        name = self.get_selected_name()
        if not name:
            messagebox.showwarning('Pose Manager', 'Select or enter a pose name.')
            return
        if messagebox.askyesno('Confirm Delete', f'Delete pose "{name}"?'):
            ok, msg = self.node.delete_pose(name)
            self.status_var.set(msg)
            if ok:
                self.name_entry.delete(0, tk.END)
                self.detail_var.set('')
                self.refresh_list()

    def spin_once(self):
        """Called periodically from tkinter mainloop to process ROS callbacks."""
        rclpy.spin_once(self.node, timeout_sec=0)
        self.root.after(50, self.spin_once)

    def run(self):
        self.root.after(50, self.spin_once)
        self.root.mainloop()


def main(args=None):
    rclpy.init(args=args)
    node = PoseManager()
    gui = PoseManagerGUI(node)
    try:
        gui.run()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
