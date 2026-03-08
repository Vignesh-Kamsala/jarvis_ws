#!/usr/bin/env python3
"""
pca9685_hardware_node.py — ROS2 node bridging MoveIt2 to PCA9685 servos.

Implements FollowJointTrajectory action servers for arm_controller and
gripper_controller, converts joint angles (radians) to servo pulses,
writes them to PCA9685 via I2C, and publishes /joint_states.

Uses time-based trajectory interpolation for smooth servo motion.
"""

import math
import time
import threading
import rclpy
from rclpy.node import Node
from rclpy.action import ActionServer, GoalResponse, CancelResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory
from control_msgs.action import FollowJointTrajectory
from std_srvs.srv import Trigger

from robotic_arm_drivers.servo_config import (
    JOINT_CHANNEL_MAP,
    SERVO_CONFIG,
    DEFAULT_I2C_BUS,
    DEFAULT_I2C_ADDRESS,
    DEFAULT_PWM_FREQUENCY,
    DEFAULT_SPEED,
    angle_to_pulse,
    pulse_to_angle,
    get_home_pulses,
    get_home_angles,
)

# All joints managed by this node
ALL_JOINTS = ["joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6", "left_gear_joint"]

# ── Control loop frequency ──────────────────────────────────────────
# Higher = smoother motion. 50Hz is sweet spot for hobby servos.
CONTROL_HZ = 50


class TrajectorySegment:
    """
    Stores a pre-computed trajectory for time-based interpolation.

    Uses cubic Hermite spline interpolation for smooth, jerk-limited
    motion between trajectory waypoints. Velocity at each waypoint is
    estimated from finite differences, ensuring C1 continuity (smooth
    velocity transitions) — unlike simple linear interpolation which
    causes velocity jumps at every waypoint.
    """

    def __init__(self, joint_names, points):
        """Build interpolation data from a FollowJointTrajectory's points."""
        self.joint_names = list(joint_names)
        self.timestamps = []
        self.pulse_curves = {name: [] for name in self.joint_names if name in SERVO_CONFIG}
        self.velocity_curves = {name: [] for name in self.pulse_curves}

        for pt in points:
            t = pt.time_from_start.sec + pt.time_from_start.nanosec * 1e-9
            self.timestamps.append(t)
            for j, name in enumerate(self.joint_names):
                if name in SERVO_CONFIG and j < len(pt.positions):
                    pulse = angle_to_pulse(name, pt.positions[j])
                    self.pulse_curves[name].append(pulse)

        self.duration = self.timestamps[-1] if self.timestamps else 0.0

        # Pre-compute velocity (pulse/sec) at each waypoint via finite differences.
        # Start and end velocities are zero for smooth ramp-up/down.
        for name, curve in self.pulse_curves.items():
            n = len(curve)
            vels = [0.0] * n
            if n >= 3:
                for i in range(1, n - 1):
                    dt_prev = self.timestamps[i] - self.timestamps[i - 1]
                    dt_next = self.timestamps[i + 1] - self.timestamps[i]
                    if dt_prev > 1e-9 and dt_next > 1e-9:
                        v_prev = (curve[i] - curve[i - 1]) / dt_prev
                        v_next = (curve[i + 1] - curve[i]) / dt_next
                        vels[i] = 0.5 * (v_prev + v_next)
            elif n == 2:
                # Two points: let cubic handle smooth start/stop (vels stay 0)
                pass
            self.velocity_curves[name] = vels

    def interpolate(self, elapsed: float) -> dict:
        """
        Return {joint_name: pulse} at the given elapsed time.
        Uses cubic Hermite spline for smooth velocity-continuous motion.
        """
        result = {}
        if not self.timestamps:
            return result

        t = max(0.0, min(elapsed, self.duration))

        # Find the segment [i, i+1] that brackets time t
        idx = 0
        for i in range(len(self.timestamps) - 1):
            if self.timestamps[i + 1] >= t:
                idx = i
                break
        else:
            idx = len(self.timestamps) - 2

        idx = max(0, min(idx, len(self.timestamps) - 2))

        t0 = self.timestamps[idx]
        t1 = self.timestamps[idx + 1]
        dt = t1 - t0

        if dt < 1e-9:
            alpha = 1.0
        else:
            alpha = (t - t0) / dt

        alpha = max(0.0, min(1.0, alpha))

        for name in self.pulse_curves:
            p0 = self.pulse_curves[name][idx]
            p1 = self.pulse_curves[name][idx + 1]
            v0 = self.velocity_curves[name][idx] * dt
            v1 = self.velocity_curves[name][idx + 1] * dt

            # Cubic Hermite: h(t) = (2t³-3t²+1)p0 + (t³-2t²+t)v0 + (-2t³+3t²)p1 + (t³-t²)v1
            a2 = alpha * alpha
            a3 = a2 * alpha
            h00 = 2.0 * a3 - 3.0 * a2 + 1.0
            h10 = a3 - 2.0 * a2 + alpha
            h01 = -2.0 * a3 + 3.0 * a2
            h11 = a3 - a2

            val = h00 * p0 + h10 * v0 + h01 * p1 + h11 * v1
            result[name] = int(round(val))

        return result

    def final_pulses(self) -> dict:
        """Return the pulse values at the last trajectory point."""
        result = {}
        for name, curve in self.pulse_curves.items():
            if curve:
                result[name] = curve[-1]
        return result


class PCA9685HardwareNode(Node):
    """
    ROS2 node that drives physical servos via PCA9685.

    Action Servers:
        arm_controller/follow_joint_trajectory       — MoveIt2 arm commands
        gripper_controller/follow_joint_trajectory    — MoveIt2 gripper commands

    Also subscribes to plain topics for manual commands:
        /arm_controller/joint_trajectory
        /gripper_controller/joint_trajectory

    Publishes:
        /joint_states — current joint positions at ~30Hz

    Services:
        ~/home   — return all joints to home
        ~/estop  — emergency stop
    """

    def __init__(self):
        super().__init__("pca9685_hardware_node")

        # ── Parameters ──────────────────────────────────────────────
        self.declare_parameter("i2c_bus", DEFAULT_I2C_BUS)
        self.declare_parameter("i2c_address", DEFAULT_I2C_ADDRESS)
        self.declare_parameter("pwm_frequency", DEFAULT_PWM_FREQUENCY)
        self.declare_parameter("simulate", False)
        self.declare_parameter("speed", DEFAULT_SPEED)

        self.simulate = self.get_parameter("simulate").value
        self.speed = self.get_parameter("speed").value

        # ── State ───────────────────────────────────────────────────
        self.current_pulses = {}
        self.target_pulses = {}
        self.current_angles = {}
        self._lock = threading.Lock()

        # Active trajectory interpolation state
        self._active_traj: TrajectorySegment = None
        self._traj_start_time: float = 0.0

        # Initialize to home position
        for name, cfg in SERVO_CONFIG.items():
            self.current_pulses[name] = cfg["home_pulse"]
            self.target_pulses[name] = cfg["home_pulse"]
            self.current_angles[name] = cfg["home_angle"]
        self.current_angles["left_gear_joint"] = self.current_angles["joint_6"]

        # ── Hardware ────────────────────────────────────────────────
        self.pca = None
        if not self.simulate:
            try:
                from robotic_arm_drivers.pca9685_driver import PCA9685
                bus = self.get_parameter("i2c_bus").value
                addr = self.get_parameter("i2c_address").value
                freq = self.get_parameter("pwm_frequency").value
                self.pca = PCA9685(bus=bus, address=addr, frequency=freq)
                self.get_logger().info(
                    f"PCA9685 connected: bus={bus}, addr=0x{addr:02X}, freq={freq}Hz"
                )
                self._write_all_servos()
            except Exception as e:
                self.get_logger().error(f"PCA9685 init failed: {e}")
                self.get_logger().warn("Falling back to simulate mode")
                self.simulate = True
        else:
            self.get_logger().info("Running in SIMULATE mode — no hardware I2C")

        # ── Callback group for concurrent action execution ──────────
        self._cb_group = ReentrantCallbackGroup()

        # ── FollowJointTrajectory Action Servers ────────────────────
        self._arm_action_server = ActionServer(
            self,
            FollowJointTrajectory,
            "arm_controller/follow_joint_trajectory",
            execute_callback=self._execute_trajectory,
            goal_callback=self._goal_callback,
            cancel_callback=self._cancel_callback,
            callback_group=self._cb_group,
        )

        self._gripper_action_server = ActionServer(
            self,
            FollowJointTrajectory,
            "gripper_controller/follow_joint_trajectory",
            execute_callback=self._execute_trajectory,
            goal_callback=self._goal_callback,
            cancel_callback=self._cancel_callback,
            callback_group=self._cb_group,
        )

        # ── Plain topic subscribers (for manual commands) ───────────
        qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        self.arm_sub = self.create_subscription(
            JointTrajectory, "/arm_controller/joint_trajectory",
            self._topic_trajectory_cb, qos,
        )
        self.gripper_sub = self.create_subscription(
            JointTrajectory, "/gripper_controller/joint_trajectory",
            self._topic_trajectory_cb, qos,
        )

        # ── Publisher ───────────────────────────────────────────────
        self.joint_state_pub = self.create_publisher(JointState, "/joint_states", 10)

        # ── Services ────────────────────────────────────────────────
        self.home_srv = self.create_service(Trigger, "~/home", self._home_cb)
        self.estop_srv = self.create_service(Trigger, "~/estop", self._estop_cb)

        # ── Control Loop Timer ──────────────────────────────────────
        self._estop_active = False
        self.control_timer = self.create_timer(1.0 / CONTROL_HZ, self._control_loop)

        # ── Joint State Publisher Timer (50 Hz) ─────────────────────
        self.js_timer = self.create_timer(1.0 / 50.0, self._publish_joint_states)

        self.get_logger().info("pca9685_hardware_node ready ✓  (smooth mode)")
        self.get_logger().info("  Action servers: arm_controller/follow_joint_trajectory")
        self.get_logger().info("                  gripper_controller/follow_joint_trajectory")

    # ─── Action Server Callbacks ────────────────────────────────────

    def _goal_callback(self, goal_request):
        """Accept all goals."""
        self.get_logger().info("Received trajectory goal")
        return GoalResponse.ACCEPT

    def _cancel_callback(self, goal_handle):
        """Accept cancel requests — freeze at current position."""
        self.get_logger().info("Cancel requested — freezing")
        with self._lock:
            self._active_traj = None
            for name in SERVO_CONFIG:
                self.target_pulses[name] = self.current_pulses[name]
        return CancelResponse.ACCEPT

    def _execute_trajectory(self, goal_handle):
        """
        Execute a FollowJointTrajectory goal using time-based interpolation.

        Instead of setting targets and stepping, this loads the entire
        trajectory into a TrajectorySegment and lets the control loop
        smoothly interpolate along it in real time.
        """
        trajectory = goal_handle.request.trajectory
        joint_names = trajectory.joint_names
        points = trajectory.points

        self.get_logger().info(
            f"Executing trajectory: {len(points)} points for joints {joint_names}"
        )

        feedback_msg = FollowJointTrajectory.Feedback()
        feedback_msg.joint_names = joint_names
        result = FollowJointTrajectory.Result()

        if self._estop_active:
            self.get_logger().warn("E-STOP active — rejecting trajectory")
            goal_handle.abort()
            result.error_code = FollowJointTrajectory.Result.INVALID_GOAL
            result.error_string = "Emergency stop is active"
            return result

        if len(points) < 2:
            # Single point — just go there directly
            if points:
                with self._lock:
                    for j, name in enumerate(joint_names):
                        if name in SERVO_CONFIG and j < len(points[0].positions):
                            pulse = angle_to_pulse(name, points[0].positions[j])
                            self.target_pulses[name] = pulse
                            self.current_pulses[name] = pulse
                    self._write_all_servos()
            time.sleep(0.3)
            goal_handle.succeed()
            result.error_code = FollowJointTrajectory.Result.SUCCESSFUL
            return result

        # ── Build interpolation segment ─────────────────────────────
        segment = TrajectorySegment(joint_names, points)

        # Register the active trajectory for the control loop
        with self._lock:
            self._active_traj = segment
            self._traj_start_time = time.monotonic()

        # ── Wait for trajectory to complete ─────────────────────────
        poll_period = 0.02  # 50Hz feedback
        while True:
            if goal_handle.is_cancel_requested:
                self.get_logger().info("Trajectory cancelled")
                with self._lock:
                    self._active_traj = None
                goal_handle.canceled()
                result.error_code = FollowJointTrajectory.Result.SUCCESSFUL
                return result

            elapsed = time.monotonic() - self._traj_start_time

            # Publish feedback
            feedback_msg.actual.positions = [
                self.current_angles.get(n, 0.0) for n in joint_names
            ]
            if points:
                last_pt = points[-1]
                feedback_msg.desired.positions = list(last_pt.positions)
                feedback_msg.error.positions = [
                    (self.current_angles.get(n, 0.0) - (last_pt.positions[j] if j < len(last_pt.positions) else 0.0))
                    for j, n in enumerate(joint_names)
                ]
            goal_handle.publish_feedback(feedback_msg)

            # Check if trajectory is done
            if elapsed >= segment.duration + 0.1:
                break

            time.sleep(poll_period)

        # ── Finalize ────────────────────────────────────────────────
        # Ensure we're exactly at the final position
        with self._lock:
            self._active_traj = None
            final = segment.final_pulses()
            for name, pulse in final.items():
                self.current_pulses[name] = pulse
                self.target_pulses[name] = pulse
            self._write_all_servos()
            self._update_angles()

        self.get_logger().info(
            f"Trajectory complete ✓ ({segment.duration:.1f}s, {len(points)} pts)"
        )
        goal_handle.succeed()
        result.error_code = FollowJointTrajectory.Result.SUCCESSFUL
        return result

    # ─── Topic Callbacks (manual commands) ──────────────────────────

    def _topic_trajectory_cb(self, msg: JointTrajectory):
        """Handle trajectory commands from plain topics."""
        if self._estop_active:
            return
        if not msg.points:
            return

        # If there are enough points, use smooth interpolation
        if len(msg.points) >= 2:
            segment = TrajectorySegment(msg.joint_names, msg.points)
            with self._lock:
                self._active_traj = segment
                self._traj_start_time = time.monotonic()
        else:
            # Single point — direct goto
            point = msg.points[0]
            with self._lock:
                self._active_traj = None
                for i, name in enumerate(msg.joint_names):
                    if name in SERVO_CONFIG and i < len(point.positions):
                        angle = point.positions[i]
                        pulse = angle_to_pulse(name, angle)
                        self.target_pulses[name] = pulse

    # ─── Service Callbacks ──────────────────────────────────────────

    def _home_cb(self, request, response):
        self._estop_active = False
        with self._lock:
            self._active_traj = None
            for name, cfg in SERVO_CONFIG.items():
                self.target_pulses[name] = cfg["home_pulse"]
        response.success = True
        response.message = "Returning to home position"
        self.get_logger().info("HOME command received")
        return response

    def _estop_cb(self, request, response):
        self._estop_active = True
        with self._lock:
            self._active_traj = None
            for name in SERVO_CONFIG:
                self.target_pulses[name] = self.current_pulses[name]
        response.success = True
        response.message = "Emergency stop — all joints frozen"
        self.get_logger().warn("E-STOP activated!")
        return response

    # ─── Control Loop ───────────────────────────────────────────────

    def _control_loop(self):
        """
        Main servo control loop at 50Hz.

        If an active trajectory exists, interpolates along it in real time.
        Otherwise, smoothly moves toward target_pulses (for home/manual commands).
        """
        with self._lock:
            if self._active_traj is not None:
                # ── Time-based trajectory interpolation ──────────────
                elapsed = time.monotonic() - self._traj_start_time
                desired = self._active_traj.interpolate(elapsed)

                for name, pulse in desired.items():
                    self.current_pulses[name] = pulse
                    self.target_pulses[name] = pulse

                self._write_all_servos()

                # Clear trajectory when done
                if elapsed >= self._active_traj.duration:
                    final = self._active_traj.final_pulses()
                    for name, pulse in final.items():
                        self.current_pulses[name] = pulse
                        self.target_pulses[name] = pulse
                    self._active_traj = None
                    self._write_all_servos()

            else:
                # ── Smooth step toward target (home/manual) ──────────
                # Uses proportional approach with minimum speed guarantee
                # and capped max step to avoid jerks.
                changed = False
                for name, cfg in SERVO_CONFIG.items():
                    current = self.current_pulses[name]
                    target = self.target_pulses[name]

                    if abs(current - target) <= 1:
                        if current != target:
                            self.current_pulses[name] = target
                            changed = True
                        continue

                    # Smooth proportional approach with speed cap.
                    # Move 10% of remaining distance but cap at 8 pulses/tick
                    # (prevents sudden jumps) with minimum 1 pulse/tick
                    # (guarantees convergence).
                    diff = target - current
                    step = max(1, min(8, int(abs(diff) * 0.10)))
                    if diff > 0:
                        self.current_pulses[name] = min(current + step, target)
                    else:
                        self.current_pulses[name] = max(current - step, target)
                    changed = True

                if changed:
                    self._write_all_servos()

            self._update_angles()

    def _update_angles(self):
        """Update current_angles from current_pulses (must hold _lock)."""
        for name in SERVO_CONFIG:
            self.current_angles[name] = pulse_to_angle(name, self.current_pulses[name])
        self.current_angles["left_gear_joint"] = self.current_angles["joint_6"]

    def _write_all_servos(self):
        """Write current pulse values to PCA9685 (must hold _lock)."""
        if self.pca is None:
            return
        for name, pulse in self.current_pulses.items():
            ch = JOINT_CHANNEL_MAP.get(name)
            if ch is not None:
                self.pca.set_pwm(ch, pulse)

    # ─── Joint State Publisher ──────────────────────────────────────

    def _publish_joint_states(self):
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = list(ALL_JOINTS)
        msg.position = [self.current_angles.get(j, 0.0) for j in ALL_JOINTS]
        msg.velocity = []
        msg.effort = []
        self.joint_state_pub.publish(msg)

    # ─── Lifecycle ──────────────────────────────────────────────────

    def destroy_node(self):
        self.get_logger().info("Shutting down pca9685_hardware_node...")
        if self.control_timer:
            self.control_timer.cancel()
        if self.js_timer:
            self.js_timer.cancel()
        if self.pca is not None:
            self.pca.shutdown()
            self.get_logger().info("PCA9685 shutdown complete")
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = PCA9685HardwareNode()

    # Use MultiThreadedExecutor so action execution doesn't block timers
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
