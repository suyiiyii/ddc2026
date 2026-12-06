"""PiPER-X + AgileX gripper constants shared by the sim and real backends."""

from __future__ import annotations

import os

import numpy as np

from .geometry import make_transform

# From pyAgxArm ROBOT_JOINT_LIMIT_PRESET_RAD["piper_x"] (identical to the vendor URDF).
JOINT_LIMITS = np.array(
    [
        [-2.617994, 2.617994],
        [0.0, 3.141593],
        [-2.967060, 0.0],
        [-1.553344, 1.553344],
        [-1.553344, 1.553344],
        [-2.967060, 2.967060],
    ]
)



def env_m(name: str, default: float, lo: float, hi: float = float("inf")) -> float:
    """Metres from environment variable ``name`` (``default`` when unset); outside [lo, hi] is an error at startup."""
    v = float(os.environ.get(name, default))
    if not lo <= v <= hi:
        raise ValueError(f"{name} must be in [{lo}, {hi}] m, got {v}")
    return v


# Stock fingertips sit 0.1425 m along flange +z (agx_arm_ros docs/tcp_offset; matches the URDF meshes); the wrist
# camera is aimed relative to these and does not move with a sleeve.
FINGERTIP_Z_STOCK = 0.1425
# Printed sleeve over each fingertip (team 12-06: ~+5 cm), inner face coplanar with the pad so the opening is unchanged.
FINGER_EXT_M = env_m("DDC_FINGER_EXT_M", 0.0, 0.0, 0.08)
# Fingers open along flange +-x; total opening 0..0.10 m.
FINGERTIP_Z = FINGERTIP_Z_STOCK + FINGER_EXT_M
GRIPPER_MAX_WIDTH = 0.098  # usable opening between the fingers, owner's ruler on the real gripper 2026-12-05 (~9.8 cm)
# Grasp point: 2 cm back from the tips, the middle of the pads (with a sleeve: of the sleeve's last 4 cm, which is
# what touches an object gripped 1.5 cm under its top), so every height rule built on the tips moves with them.
T_FLANGE_TCP = make_transform(translation=(0.0, 0.0, FINGERTIP_Z - 0.02))

# The table, measured: base-frame plane z = a x + b y + c fitted from depth at look time (geomperception / catalog's
# height map, the agent's floor map: occupancy.fit_plane); None until a fit had enough table. The one place the
# fingertip floor comes from: grasp heights, the planner's too_flat, push / slide floors and RosArm's hard floor.
# Owner 12-06 「去改吧」: skim the measured table as the teammate's rrt_grasp does (it was 5 mm over an assumed z = 0).
TABLE_PLANE: np.ndarray | None = None
TIP_CLEAR_M = 0.0005  # measured: the fingertips' lowest, this far over the table (light touch allowed, the force cap stays)
TIP_CLEAR_UNMEASURED_M = 0.005  # not measured: over z = 0, the calibration's table (a few mm off)
DIG_M = 0.005  # RosArm refuses a fingertip more than this under the measured table: a touch, never digging in


def table_z(xy=None) -> float:
    """Table height (m, base frame) at ``xy`` (None: under the base): the measured plane, else 0."""
    if TABLE_PLANE is None:
        return 0.0
    x, y = (0.0, 0.0) if xy is None else (float(xy[0]), float(xy[1]))
    return float(TABLE_PLANE[0] * x + TABLE_PLANE[1] * y + TABLE_PLANE[2])


def tip_clear() -> float:
    """How far over ``table_z`` the fingertips may go at the lowest."""
    return TIP_CLEAR_UNMEASURED_M if TABLE_PLANE is None else TIP_CLEAR_M


def tip_floor(xy=None) -> float:
    """Lowest fingertip z (base frame) a planner aims for at ``xy``."""
    return table_z(xy) + tip_clear()


def dig_floor(xy) -> float | None:
    """Hard floor for a fingertip at ``xy``: ``DIG_M`` under the measured table; None when not measured."""
    return None if TABLE_PLANE is None else table_z(xy) - DIG_M


# Gripper pointing straight down with the grasp point at (0.25, 0, 0.15) in the base frame.
# Note: on PiPER-X every top-down pose needs joint4 near +-1.40 rad (limit 1.553) and joint5 near 0,
# and top-down poses only exist up to roughly 0.2 m above the table (found by sampling the model).
READY_JOINTS = np.array([0.0, 1.3560, -1.0969, 1.3987, 0.0, -1.5708])

# pyAgxArm ``ArmMsgFeedbackStatusEnum`` names by code (``get_arm_status().msg``; the ROS driver's
# /feedback/arm_status carries the same codes). State dicts use these names as strings.
ARM_STATUS = {
    0x00: "NORMAL",
    0x01: "EMERGENCY_STOP",
    0x02: "NO_SOLUTION",
    0x03: "SINGULARITY_POINT",
    0x04: "TARGET_POS_EXCEEDS_LIMIT",
    0x05: "JOINT_COMMUNICATION_ERR",
    0x06: "JOINT_BRAKE_NOT_RELEASED",
    0x07: "COLLISION_OCCURRED",
    0x08: "OVERSPEED_DURING_TEACHING_DRAG",
    0x09: "JOINT_STATUS_ERR",
    0x0A: "OTHER_ERR",
    0x0B: "TEACHING_RECORD",
    0x0C: "TEACHING_EXECUTION",
    0x0D: "TEACHING_PAUSE",
    0x0E: "MAIN_CONTROLLER_NTC_OVER_TEMPERATURE",
    0x0F: "RELEASE_RESISTOR_NTC_OVER_TEMPERATURE",
    0xFF: "UNKNOWN",
}
MOTION_STATUS = {0x00: "REACH_TARGET_POS_SUCCESSFULLY", 0x01: "REACH_TARGET_POS_FAILED", 0xFF: "UNKNOWN"}
ARRIVED, NOT_ARRIVED = MOTION_STATUS[0x00], MOTION_STATUS[0x01]
