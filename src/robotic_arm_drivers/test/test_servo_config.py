import pytest
from robotic_arm_drivers.servo_config import (
    SERVO_CONFIG,
    JOINT_CHANNEL_MAP,
    angle_to_pulse,
    pulse_to_angle,
    get_home_pulses,
    get_home_angles,
)


def test_all_joints_have_channel():
    """Every joint in SERVO_CONFIG must have a channel mapping."""
    for name in SERVO_CONFIG:
        assert name in JOINT_CHANNEL_MAP, f"{name} missing from JOINT_CHANNEL_MAP"


def test_angle_pulse_roundtrip():
    """angle → pulse → angle should be approximately identity."""
    for name, cfg in SERVO_CONFIG.items():
        original = cfg["home_angle"]
        pulse = angle_to_pulse(name, original)
        recovered = pulse_to_angle(name, pulse)
        assert abs(recovered - original) < 0.05, (
            f"{name}: roundtrip failed: {original} → {pulse} → {recovered}"
        )


def test_home_pulses_within_limits():
    """Every home pulse must be within the joint's limits."""
    for name, cfg in SERVO_CONFIG.items():
        lo, hi = cfg["limits"]
        assert lo <= cfg["home_pulse"] <= hi, (
            f"{name}: home_pulse {cfg['home_pulse']} outside [{lo}, {hi}]"
        )


def test_channels_unique():
    """No two joints should share the same PCA9685 channel."""
    channels = list(JOINT_CHANNEL_MAP.values())
    assert len(channels) == len(set(channels)), "Duplicate channel found!"


def test_pulse_clamping():
    """angle_to_pulse should clamp to limits."""
    # Very large positive angle should clamp to max
    pulse = angle_to_pulse("joint_1", 100.0)
    assert pulse <= SERVO_CONFIG["joint_1"]["limits"][1]
    # Very large negative angle should clamp to min
    pulse = angle_to_pulse("joint_1", -100.0)
    assert pulse >= SERVO_CONFIG["joint_1"]["limits"][0]
