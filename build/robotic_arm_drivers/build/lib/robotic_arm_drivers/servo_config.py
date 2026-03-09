"""
servo_config.py — Servo calibration constants for PCA9685-based robotic arm.

Maps ROS2 joint names (joint_1..joint_6) to PCA9685 channels and
provides calibrated conversion parameters (pulse ↔ angle).

All values are derived from the calibrated arm_config.yaml
(robotic_arm package, Feb 2026 calibration session).
"""

# ─── Joint Name → PCA9685 Channel ───────────────────────────────────
# Physical wiring: which PCA9685 output channel drives which joint
JOINT_CHANNEL_MAP = {
    "joint_1": 5,   # base       — Z rotation
    "joint_2": 4,   # shoulder   — Y rotation
    "joint_3": 3,   # elbow      — Y rotation
    "joint_4": 2,   # wrist_roll — Z rotation
    "joint_5": 1,   # wrist_pitch— Y rotation
    "joint_6": 0,   # gripper    — X rotation (right gear)
}

# ─── Per-Joint Servo Calibration ────────────────────────────────────
# home_pulse  : PWM pulse at home (zero-angle) position
# home_angle  : the joint angle (rad) that corresponds to home_pulse
# ppr         : pulses per radian — conversion factor
# direction   : +1 = positive angle → higher pulse, -1 = reversed
# limits      : [min_pulse, max_pulse] — hardware safety limits
SERVO_CONFIG = {
    "joint_1": {
        "home_pulse": 286,
        "home_angle": 0.0,
        "ppr": 127.3,
        "direction": -1,            # align with URDF axis (0,0,-1): positive joint -> CW
        "limits": [86, 485],
    },
    "joint_2": {
        "home_pulse": 290,
        "home_angle": 0.0,
        "ppr": 107.23,
        "direction": 1,             # REVERTED to last working state
        "limits": [0, 600],
    },
    "joint_3": {
        "home_pulse": 286,
        "home_angle": 0.0,
        "ppr": 167.41,
        "direction": -1,            # REVERTED to last working state
        "limits": [0, 600],
    },
    "joint_4": {
        "home_pulse": 350,
        "home_angle": 0.0,
        "ppr": 127.3,
        "direction": -1,            # axis=(0,0,+1): but physical servo is reversed
        "limits": [93, 500],
    },
    "joint_5": {
        "home_pulse": 350,
        "home_angle": 0.0,
        "ppr": 127.3,
        "direction": 1,             # REVERTED to last working state
        "limits": [169, 500],
    },
    "joint_6": {
        "home_pulse": 345,
        "home_angle": 0.0,
        "ppr": 127.3,
        "direction": -1,            # TESTED: was +1, gripper was moving opposite
        "limits": [275, 345],
    },
}

# ─── I2C Defaults ───────────────────────────────────────────────────
DEFAULT_I2C_BUS = 7          # /dev/i2c-7 on Jetson Orin Nano (pins 3/5)
DEFAULT_I2C_ADDRESS = 0x40   # PCA9685 default address
DEFAULT_PWM_FREQUENCY = 50   # Hz — standard for hobby servos

# ─── Motion Control ─────────────────────────────────────────────────
CONTROL_LOOP_HZ = 33         # ~30ms loop period
DEADBAND = 2                 # pulses — stop moving when within this
STEP_BIG = 2                 # pulse step per loop for big joints
STEP_SMALL = 1               # pulse step per loop for wrist/gripper
DEFAULT_SPEED = 1.0           # speed multiplier

# Which joints use small steps (more precise)
SMALL_STEP_JOINTS = {"joint_4", "joint_5", "joint_6"}

# ─── Gripper ────────────────────────────────────────────────────────
GRIPPER_OPEN_PULSE = 345
GRIPPER_CLOSE_PULSE = 278

# ─── Helpers ────────────────────────────────────────────────────────

def angle_to_pulse(joint_name: str, angle_rad: float) -> int:
    """Convert a joint angle (radians) to a PCA9685 pulse value."""
    cfg = SERVO_CONFIG[joint_name]
    pulse = cfg["home_pulse"] + (angle_rad - cfg["home_angle"]) * cfg["ppr"] * cfg["direction"]
    lo, hi = cfg["limits"]
    return int(max(lo, min(hi, round(pulse))))


def pulse_to_angle(joint_name: str, pulse: int) -> float:
    """Convert a PCA9685 pulse value to a joint angle (radians)."""
    cfg = SERVO_CONFIG[joint_name]
    return cfg["home_angle"] + (pulse - cfg["home_pulse"]) / (cfg["ppr"] * cfg["direction"])


def get_home_pulses() -> dict:
    """Return {channel: home_pulse} for all joints."""
    return {
        JOINT_CHANNEL_MAP[name]: cfg["home_pulse"]
        for name, cfg in SERVO_CONFIG.items()
    }


def get_home_angles() -> dict:
    """Return {joint_name: home_angle_rad} for all joints."""
    return {name: cfg["home_angle"] for name, cfg in SERVO_CONFIG.items()}
