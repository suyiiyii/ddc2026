"""Task-level actions built only on ``ddc.interfaces``, so they run unchanged on sim and hardware."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import robot
from .geometry import invert, make_transform, top_down_rotation
from .interfaces import Arm, Camera, RGBDFrame
from .perception import Detection, Detector, Located, locate


@dataclass(frozen=True)
class Workspace:
    """Safety envelope for the grasp point (TCP) in the base frame. Targets outside are refused."""

    x: tuple[float, float] = (0.12, 0.55)
    y: tuple[float, float] = (-0.35, 0.35)
    min_z: float = 0.01  # never drive the TCP into the table
    transit_z: float = 0.15  # travel height between targets (top-down reach ends near 0.2 m)
    hover_clearance: float = 0.05  # pointing height above an object's top face

    def contains_xy(self, p) -> bool:
        return self.x[0] <= p[0] <= self.x[1] and self.y[0] <= p[1] <= self.y[1]


@dataclass
class FindResult:
    detection: Detection
    located: Located
    frame: RGBDFrame


class Skills:
    def __init__(self, arm: Arm, overhead: Camera, T_base_overhead: np.ndarray, detector: Detector, workspace: Workspace | None = None):
        self.arm = arm
        self.overhead = overhead
        self.T_base_overhead = T_base_overhead
        self.detector = detector
        self.ws = workspace or Workspace()

    # -- perception ------------------------------------------------------------------------------
    def find(self, query: str) -> FindResult | None:
        """Best match for ``query`` in the overhead view, localised in the base frame."""
        frame = self.overhead.read()
        for det in self.detector.detect(frame.rgb, query):
            loc = locate(det, frame, self.T_base_overhead)
            if loc is not None:
                return FindResult(det, loc, frame)
        return None

    # -- motion ----------------------------------------------------------------------------------
    def tcp_pose(self) -> np.ndarray:
        return self.arm.flange_pose() @ robot.T_FLANGE_TCP

    def move_tcp(self, xyz, yaw: float = 0.0) -> bool:
        """Top-down TCP move with safety checks; returns False (without moving) if refused/unreachable."""
        xyz = np.asarray(xyz, float)
        if not self.ws.contains_xy(xyz) or xyz[2] < self.ws.min_z:
            return False
        T_flange = make_transform(top_down_rotation(yaw), xyz) @ invert(robot.T_FLANGE_TCP)
        return self.arm.move_p(T_flange)

    def go_ready(self) -> bool:
        return self.arm.move_j(robot.READY_JOINTS)

    def point_at(self, target: Located, yaw: float = 0.0) -> bool:
        """Hover the fingertips just above the object's top face.

        Travels at ``transit_z``: rise in place, cross over, then descend, so the gripper never sweeps
        low across the table.
        """
        p = target.position
        if not self.ws.contains_xy(p):
            return False
        hover_z = max(target.top_z + self.ws.hover_clearance + (robot.FINGERTIP_Z - robot.T_FLANGE_TCP[2, 3]), self.ws.min_z)
        transit_z = max(self.ws.transit_z, hover_z)
        here = self.tcp_pose()[:3, 3]
        steps = []
        if here[2] < transit_z - 0.01:
            steps.append((here[0], here[1], transit_z))
        steps += [(p[0], p[1], transit_z), (p[0], p[1], hover_z)]
        return all(self.move_tcp(s, yaw) for s in steps)
