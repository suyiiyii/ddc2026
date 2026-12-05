"""Task-level actions built only on ``ddc.interfaces``, so they run unchanged on sim and hardware."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from . import poses, robot
from .geometry import invert, make_transform, top_down_rotation
from .interfaces import Arm, Camera, RGBDFrame
from .perception import SCAN_QUERY, Detection, Detector, Located, locate

FINGERTIP_BELOW_TCP = robot.FINGERTIP_Z - robot.T_FLANGE_TCP[2, 3]  # fingertips are this far below the TCP


@dataclass(frozen=True)
class Workspace:
    """Safety envelope for the grasp point (TCP) in the base frame. Targets outside are refused.

    PiPER-X top-down reach (sim, both sign of yaw): max TCP height 0.16 m at 0.15 m radius, 0.19 m
    at 0.25-0.30, 0.16 m at 0.40, 0.13 m at 0.45, 0.08 m at 0.50. Hence a ring of 0.15-0.42 m in
    front of the base with transit at 0.14 m. Keep demo objects within it and under ~6 cm tall.
    """

    r_min: float = 0.15
    r_max: float = 0.42
    min_x: float = 0.05  # front half only: the cameras and people are not behind the arm
    min_z: float = 0.01  # never drive the TCP into the table
    transit_z: float = 0.14  # travel height between targets
    hover_clearance: float = 0.05  # pointing height above an object's top face

    def contains_xy(self, p) -> bool:
        r = float(np.hypot(p[0], p[1]))
        return self.r_min <= r <= self.r_max and p[0] >= self.min_x


@dataclass
class FindResult:
    detection: Detection
    located: Located
    frame: RGBDFrame


class Skills:
    def __init__(
        self,
        arm: Arm,
        overhead: Camera,
        T_base_overhead: np.ndarray | Callable[[], np.ndarray],  # callable: camera moves with the arm
        detector: Detector,
        workspace: Workspace | None = None,
        wrist: Camera | None = None,
        poses: dict[str, np.ndarray] | None = None,
    ):
        self.arm = arm
        self.overhead = overhead
        self.T_base_overhead = T_base_overhead
        self.detector = detector
        self.ws = workspace or Workspace()
        self.wrist = wrist
        self.poses = poses or {"ready": robot.READY_JOINTS, "park": np.zeros(6)}
        self.holding = False
        self.last_view: tuple[RGBDFrame, list[Detection]] | None = None  # last find/scan, for the console

    # -- perception ------------------------------------------------------------------------------
    def find(self, query: str, park: bool = True) -> FindResult | None:
        """Best match for ``query`` in the overhead view, localised in the base frame.

        Parks the arm out of the camera's view first: with only a box from a VLM, arm pixels inside
        the box would otherwise be taken for the object.
        """
        frame = self._overhead_frame(park)
        T = self._T_overhead()
        self.last_view = (frame, [])
        for det in self.detector.detect(frame.rgb, query):
            loc = locate(det, frame, T)
            if loc is not None:
                self.last_view = (frame, [det])
                return FindResult(det, loc, frame)
        return None

    def scan(self, park: bool = True) -> list[FindResult]:
        """Every graspable-looking object in the overhead view, localised; detector order (best first)."""
        frame = self._overhead_frame(park)
        T = self._T_overhead()
        out = []
        for det in self.detector.detect(frame.rgb, SCAN_QUERY):
            loc = locate(det, frame, T)
            if loc is not None:
                out.append(FindResult(det, loc, frame))
        self.last_view = (frame, [r.detection for r in out])
        return out

    def _T_overhead(self) -> np.ndarray:
        # shortcut: a camera on the arm uses the flange pose read just after the frame, not at its
        # stamp; fine while the arm stands still, interpolate /feedback/tcp_pose if it looks while moving.
        T = self.T_base_overhead
        return T() if callable(T) else T

    def _overhead_frame(self, park: bool) -> RGBDFrame:
        if park and "park" in self.poses and np.max(np.abs(self.arm.joint_angles() - self.poses["park"])) > 0.05:
            self.go_pose("park")
        return self.overhead.read()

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
        return self.go_pose("ready")

    def go_pose(self, name: str) -> bool:
        """Joint move to a taught pose, rising to transit height first so it never sweeps the table."""
        q = poses.require_handover(self.poses) if name == "hand_over" else self.poses.get(name)
        if q is None:
            return False
        here = self.tcp_pose()[:3, 3]
        if here[2] < self.ws.transit_z - 0.01 and self.ws.contains_xy(here):
            if not self.move_tcp((here[0], here[1], self.ws.transit_z), self._yaw()):
                return False
        return self.arm.move_j(q)

    def _yaw(self) -> float:
        """Current tool yaw for top-down moves (keeps joint 6 from spinning between steps)."""
        x = self.tcp_pose()[:3, 0]
        return float(np.arctan2(x[1], x[0]))

    def _travel(self, xy, z: float, yaw: float) -> bool:
        """Rise in place, cross at transit height, descend to ``z``: never sweep low over the table."""
        transit_z = max(self.ws.transit_z, z)
        here = self.tcp_pose()[:3, 3]
        steps = []
        if here[2] < transit_z - 0.01:
            steps.append((here[0], here[1], transit_z))
        steps += [(xy[0], xy[1], transit_z), (xy[0], xy[1], z)]
        return all(self.move_tcp(s, yaw) for s in steps)

    def point_at(self, target: Located, yaw: float = 0.0) -> bool:
        """Hover the fingertips ``hover_clearance`` above the object's top face."""
        if not self.ws.contains_xy(target.position):
            return False
        hover_z = max(target.top_z + self.ws.hover_clearance + FINGERTIP_BELOW_TCP, self.ws.min_z)
        return self._travel(target.position, hover_z, yaw)

    def photo(self, target: Located, clearances=(0.12, 0.09, 0.06)) -> RGBDFrame | None:
        """Wrist-camera close-up of the object: hover above it and grab a frame.

        The wrist camera's axis crosses the tool axis ~12 cm past the fingertips, so that clearance
        centres the object; lower ones are fallbacks when the top-down reach does not allow it.
        """
        if self.wrist is None or not self.ws.contains_xy(target.position):
            return None
        for c in clearances:
            z = target.top_z + c + FINGERTIP_BELOW_TCP
            if self._travel(target.position, z, 0.0):
                return self.wrist.read()
        return None

    def pick(self, target: Located, max_width: float = 0.08) -> bool:
        """Top-down grasp across the object's short side; True if something is held after lifting."""
        if self.holding or not self.ws.contains_xy(target.position) or target.width > max_width:
            return False
        p, yaw = target.position, target.grasp_yaw
        open_w = min(target.width + 0.03, robot.GRIPPER_MAX_WIDTH)
        # Fingertips 1.5 cm below the top face (or half the height for flat things), never into the table.
        tip_z = max(target.top_z - min(0.015, target.top_z / 2), 0.005)
        pre_z = target.top_z + 0.03 + FINGERTIP_BELOW_TCP
        if not (self._travel(p, max(pre_z, self.ws.transit_z), yaw) and self.arm.set_gripper(open_w)):
            return False
        if not (self.move_tcp((p[0], p[1], pre_z), yaw) and self.move_tcp((p[0], p[1], tip_z + FINGERTIP_BELOW_TCP), yaw)):
            return False
        self.arm.set_gripper(0.0)
        self.move_tcp((p[0], p[1], self.ws.transit_z), yaw)
        self.holding = self.arm.gripper_width() > 0.003  # fingers stopped on the object, not closed
        return self.holding

    def place(self, xy, height: float = 0.0, release: bool = True) -> bool:
        """Lower the held object onto the table at ``xy`` (its bottom at ``height``) and let go."""
        if not self.holding or not self.ws.contains_xy(xy):
            return False
        yaw = self._yaw()
        if not self._travel(xy, self.ws.transit_z, yaw):
            return False
        # Bottom of a grasped object sits ~1.5 cm below the fingertips at most; stop just above.
        z = height + 0.02 + FINGERTIP_BELOW_TCP
        ok = self.move_tcp((xy[0], xy[1], z), yaw)
        if ok and release:
            self.arm.set_gripper(robot.GRIPPER_MAX_WIDTH / 2)
            self.holding = False
            self.move_tcp((xy[0], xy[1], self.ws.transit_z), yaw)
        return ok

    def put_in_slot(self, slot: str) -> bool:
        """Release the held object at a taught tool-box slot pose (``slot_*``)."""
        if not self.holding or not slot.startswith("slot") or not self.go_pose(slot):
            return False
        self.arm.set_gripper(robot.GRIPPER_MAX_WIDTH / 2)
        self.holding = False
        here = self.tcp_pose()[:3, 3]
        self.move_tcp((here[0], here[1], self.ws.transit_z), self._yaw())  # back out of the box
        return True

    def hand_over(self) -> bool:
        """Bring the held object to the taught "hand_over" pose and open the gripper."""
        if not self.go_pose("hand_over"):
            return False
        self.arm.set_gripper(robot.GRIPPER_MAX_WIDTH / 2)
        self.holding = False
        return True
