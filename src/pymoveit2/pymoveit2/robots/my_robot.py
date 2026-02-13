from typing import List

# Move group names (must match MoveIt SRDF)
MOVE_GROUP_ARM: str = "arm"
MOVE_GROUP_GRIPPER: str = "gripper"

# Gripper joint positions (radians)
# joint_6 range: -0.8 to 0.8
OPEN_GRIPPER_JOINT_POSITIONS: List[float] = [0.8]  # Open position
CLOSED_GRIPPER_JOINT_POSITIONS: List[float] = [0.0]  # Closed position


def joint_names(prefix: str = "") -> List[str]:
    """Returns the names of arm joints (5 joints as per SRDF arm group)."""
    return [
        prefix + "joint_1",
        prefix + "joint_2",
        prefix + "joint_3",
        prefix + "joint_4",
        prefix + "joint_5",
    ]


def base_link_name(prefix: str = "") -> str:
    """Returns the name of the base link."""
    return prefix + "ground_link"


def end_effector_name(prefix: str = "") -> str:
    """Returns the name of the end effector link."""
    return prefix + "wrist_pitch_link"


def gripper_joint_names(prefix: str = "") -> List[str]:
    """Returns the names of gripper joints (joint_6 controls the gripper)."""
    return [
        prefix + "joint_6",
    ]
