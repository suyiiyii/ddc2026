"""Task-level actions built only on ``ddc.interfaces``, so they run unchanged on sim and hardware."""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace

import numpy as np
from scipy.spatial.transform import Rotation

from . import poses, robot
from .feasibility import Approach, Feasibility, Infeasible
from .geometry import invert, make_transform, matrix_to_pose6, top_down_rotation
from .interfaces import Arm, Camera, RGBDFrame
from .perception import SCAN_QUERY, Detection, Detector, Located, locate
from .real.arm import ArmError
from .robot import env_m  # noqa: F401 - re-exported (ros_backend, tests)

FINGERTIP_BELOW_TCP = robot.FINGERTIP_Z - robot.T_FLANGE_TCP[2, 3]  # fingertips are this far below the TCP


def tool_rotation(yaw: float, tilt: float = 0.0, roll: float = 0.0) -> np.ndarray:
    """Tool orientation: ``top_down_rotation(yaw)``, then tilted about the tool's own y (``tilt``, pitch) and x (``roll``), rad."""
    return top_down_rotation(yaw) @ Rotation.from_euler("YX", [tilt, roll]).as_matrix()


def tool_angles(R: np.ndarray) -> tuple[float, float, float]:
    """(yaw, tilt, roll) of ``tool_rotation`` for a tool orientation ``R``, rad."""
    z, y, x = Rotation.from_matrix(np.diag([1.0, -1.0, -1.0]) @ R).as_euler("ZYX")  # flip @ Rz(yaw) @ flip = Rz(-yaw)
    return float(-z), float(y), float(x)


MAX_GRASP_WIDTH = robot.GRIPPER_MAX_WIDTH - 0.01  # leave 1 cm for aiming error
RELEASE_MARGIN_M = 0.01  # letting go opens to the fingers' width on the object + this, no wider (planning checks that sweep)
HELD_W_M = 0.003  # closed fingers stopped this wide on something ...
GRIP_FORCE_MIN_N = 0.3  # ... or pressing this hard: the real gripper reads -0.15 / 0.11 N closed on nothing (12-06), and a
# 2 mm box wall stops it under HELD_W_M (real 12-06 run 20261206-201921: the box came up, judged "not held")


def grasp_heights(top_z: float, xy=None) -> tuple[float, float]:
    """(TCP z at the grip, TCP z of the pre-grasp hover) for an object whose top face is at ``top_z`` (at ``xy``):
    fingertips 1.5 cm below the top (half the height for flat things, 1 mm at least), never under ``robot.tip_floor`` (the
    measured table + 0.5 mm; 5 mm over z = 0 unmeasured)."""
    table = robot.table_z(xy)
    tip_z = max(top_z - min(0.015, max((top_z - table) / 2, 0.001)), robot.tip_floor(xy))  # 1 mm of it at least between the fingers
    return tip_z + FINGERTIP_BELOW_TCP, top_z + 0.03 + FINGERTIP_BELOW_TCP


def release_height(top_z: float, xy=None) -> float:
    """TCP z to let go at: as deep as for the grasp, plus 5 mm so the object drops, not pushes."""
    return grasp_heights(top_z, xy)[0] + 0.005


REACH_LIMIT_M = 0.60  # past Workspace.r_max only with override; top-down IK gives out about here anyway


@dataclass(frozen=True)
class Workspace:
    """Safety envelope for the grasp point (TCP) in the base frame. Targets outside are refused.

    PiPER-X top-down reach (sim, both sign of yaw): max TCP height 0.16 m at 0.15 m radius, 0.19 m
    at 0.25-0.30, 0.16 m at 0.40, 0.13 m at 0.45, 0.08 m at 0.50. Hence a ring of 0.15-0.42 m in
    front of the base with transit at 0.14 m. Keep demo objects within it and under ~6 cm tall.
    ``DDC_REACH_M`` (0.30-0.60) and ``DDC_TRANSIT_Z`` (0.06-0.25) override r_max and transit_z (owner 12-06:
    widen the safe area on the board; since then 0.50 / 0.10 by default). r_max is advice, not a wall: a tool called
    with override goes past it up to ``REACH_LIMIT_M`` (``widened``), where IK and the arm's own safety region decide
    (owner 12-06: "规划器只提供个参考，允许大模型控制超过规划器允许的范围").
    """

    r_min: float = 0.15
    r_max: float = field(default_factory=lambda: env_m("DDC_REACH_M", 0.50, 0.30, REACH_LIMIT_M))
    min_x: float = 0.05  # front half only: the cameras and people are not behind the arm
    min_z: float = 0.01  # never drive the TCP into the table
    transit_z: float = field(default_factory=lambda: env_m("DDC_TRANSIT_Z", 0.10, 0.06, 0.25))  # travel height between targets
    hover_clearance: float = 0.05  # pointing height above an object's top face
    # User-zone centre x ("拿给我" / "我的X"), along the image-down axis; DDC_USER_ZONE_X. Lower bound is agent.GRID_CENTRE_X_M.
    user_zone_x: float = field(default_factory=lambda: env_m("DDC_USER_ZONE_X", 0.365, 0.285))

    def __post_init__(self):
        if self.user_zone_x > self.r_max and "DDC_USER_ZONE_X" in os.environ:  # default 0.365 may exceed a short reach
            raise ValueError(f"DDC_USER_ZONE_X must be at most the reach {self.r_max} m, got {self.user_zone_x}")

    def contains_xy(self, p) -> bool:
        r = float(np.hypot(p[0], p[1]))
        return self.r_min <= r <= self.r_max and p[0] >= self.min_x

    def widened(self) -> Workspace:
        """This envelope with the reach advice dropped (a tool called with override): out to ``REACH_LIMIT_M``."""
        return replace(self, r_max=max(self.r_max, REACH_LIMIT_M))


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
        T_base_wrist: Callable[[], np.ndarray] | None = None,  # the wrist camera's extrinsics, per frame
    ):
        self.arm = arm
        self.overhead = overhead
        self.T_base_overhead = T_base_overhead
        self.detector = detector
        self.ws = workspace or Workspace()
        self.wrist = wrist
        self.T_base_wrist = T_base_wrist
        self.poses = poses or {"ready": robot.READY_JOINTS, "park": np.zeros(6)}
        self.holding = False
        self.feas = Feasibility(lambda q: arm.fk(q), self.ws)  # the planning layer checks with this same instance (read-only arms have no fk)
        self.infeasible: Infeasible | None = None  # why the last refused move could not be done
        # This action's own verdict, set when L1 refuses without (fully) asking the arm: NO_SOLUTION
        # for a target outside the workspace, NORMAL for a non-arm reason (already holding, too wide...)
        # so a previous action's NO_SOLUTION is not reported. Cleared at the start of every action.
        self._refused: str | None = None

    # -- perception ------------------------------------------------------------------------------
    def find(self, query: str, park: bool = True) -> FindResult | None:
        """Best match for ``query`` in the overhead view, localised in the base frame.

        Parks the arm out of the camera's view first: with only a box from a VLM, arm pixels inside
        the box would otherwise be taken for the object.
        """
        frame = self._overhead_frame(park)
        T = self._T_overhead()
        for det in self.detector.detect(frame.rgb, query):
            loc = locate(det, frame, T)
            if loc is not None:
                return FindResult(det, loc, frame)
        return None

    def scan(self, park: bool = True, query: str = SCAN_QUERY, timing: dict | None = None) -> list[FindResult]:
        """Every object matching ``query`` (default: anything graspable) in the overhead view,
        localised; detector order (best first). ``timing``: filled with each stage's seconds (the run log's look_stages)."""
        t0 = time.monotonic()
        frame = self._overhead_frame(park)
        T = self._T_overhead()
        t1 = time.monotonic()
        dets = self.detector.detect(frame.rgb, query)
        t2 = time.monotonic()
        out = []
        for det in dets:
            loc = locate(det, frame, T)
            if loc is not None:
                out.append(FindResult(det, loc, frame))
        if timing is not None:
            timing.update(park_frame_s=round(t1 - t0, 3), detect_s=round(t2 - t1, 3), locate_s=round(time.monotonic() - t2, 3),
                          detections=len(dets), **getattr(self.detector, "seconds", {}))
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

    def move_tcp(self, xyz, yaw: float = 0.0, line: bool = False) -> bool:
        """Top-down TCP move with safety checks; returns False (without moving) if refused/unreachable.
        ``line``: straight line (``move_l``), for going down to and up from an object."""
        xyz = np.asarray(xyz, float)
        if not self.ws.contains_xy(xyz) or xyz[2] < self.ws.min_z:
            return self._refuse()
        T_flange = make_transform(top_down_rotation(yaw), xyz) @ invert(robot.T_FLANGE_TCP)
        return (self.arm.move_l if line else self.arm.move_p)(T_flange)

    def move_line(self, xyz, yaw: float, tilt: float = 0.0, roll: float = 0.0) -> bool:
        """An action of its own (the agent's move_tcp / nudge / push...): a straight TCP move (``move_l``) to ``xyz`` with
        the tool at ``tool_rotation(yaw, tilt, roll)``, refusal cleared first; outside the workspace refused, as move_tcp."""
        self._refused = self.infeasible = None
        xyz = np.asarray(xyz, float)
        if not self.ws.contains_xy(xyz) or xyz[2] < self.ws.min_z:
            return self._refuse()
        return self.arm.move_l(make_transform(tool_rotation(yaw, tilt, roll), xyz) @ invert(robot.T_FLANGE_TCP))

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

    def recover(self, name: str) -> bool:
        """``go_pose`` to "ready" or "park" (no other pose); refused because the arm is outside the safety region,
        the arm's ``recover()`` (RosArm: back to the first point inside, only ever getting closer) and ``go_pose``
        from there (rising to transit height first: no low sweep across the table)."""
        if name not in ("ready", "park"):
            raise ValueError(f"recover goes to ready or park, not {name!r}")
        self._refused = self.infeasible = None
        if self.go_pose(name):
            return True
        rec = getattr(self.arm, "recover", None)
        return rec is not None and self.arm.status()["arm_status"] == "OUTSIDE_SAFETY_BOX" and rec(self.poses[name]) and self.go_pose(name)

    def _yaw(self) -> float:
        """Current tool yaw for top-down moves (keeps joint 6 from spinning between steps)."""
        x = self.tcp_pose()[:3, 0]
        return float(np.arctan2(x[1], x[0]))

    def _over(self, xy, z_low: float, yaw: float, z_high: float | None = None, j6: float | None = None) -> Approach | None:
        """Check the vertical line over ``xy`` down to ``z_low`` (``Feasibility.top_down``: yaw or yaw + pi),
        then rise in place and cross to its top on exactly the checked joints. None (nothing moved) if
        the line is infeasible; ``self.infeasible`` says why. Callers go down and back up with ``move_j``
        to ``ap.low`` / ``ap.above``: the checked solution, never a fresh IK that could pick another branch
        near the table (the real ``move_l`` is joint-interpolated anyway)."""
        if j6 is None and self.holding:  # carrying: exactly ``yaw``, never + pi (Feasibility.yaws)
            j6 = float(self.arm.joint_angles()[5])
        ap = self.feas.top_down(xy, z_low, yaw, z_high, j6)
        if isinstance(ap, Infeasible):
            self.infeasible = ap
            self._refuse()
            return None
        here = self.tcp_pose()[:3, 3]
        if here[2] < self.ws.transit_z - 0.01 and not self.move_tcp((here[0], here[1], self.ws.transit_z), self._yaw()):
            return None
        return ap if self.arm.move_j(ap.above) else None

    def _down(self, ap: Approach, placing: bool = False) -> bool:
        """Down the checked line: to ``ap.near`` in one move, then the last ``SLOW_M`` as a move of its own, which
        starts and ends at rest, so the fingers meet the object (or set it down) slowly. Stopped short of ``near``:
        going to grip, the open fingers hit something, so give up (False); ``placing``, the held object touched down
        early, so go on to ``low`` as one move would and let the caller judge where it got.
        shortcut: the Arm interface has no per-move speed; a real L1 with one should slow this last move further."""
        if ap.near is not None and not self.arm.move_j(ap.near) and not placing:
            return False
        return self.arm.move_j(ap.low)

    def _travel(self, xy, z: float, yaw: float) -> bool:
        """Rise in place, cross at transit height, descend to ``z``: never sweep low over the table."""
        ap = self._over(xy, z, yaw)
        return ap is not None and self.arm.move_j(ap.low)

    def move_to(self, target) -> bool:
        """L1 ``move_to``: a taught pose by name, or hover the fingertips at a base-frame point."""
        self._refused = self.infeasible = None
        if isinstance(target, str):
            return self.go_pose(target)
        p = np.asarray(target, float)
        if not self.ws.contains_xy(p):
            return self._refuse()
        return self._travel(p[:2], max(p[2] + FINGERTIP_BELOW_TCP, self.ws.min_z), self._yaw())

    def grasp(self, point, width: float, yaw: float = 0.0, force: float = 1.0, max_width: float = MAX_GRASP_WIDTH,
              open_w: float | None = None) -> bool:
        """Top-down grasp of the object whose top-centre is ``point``, fingers closing along ``yaw``
        across ``width`` with ``force`` N; True if something is held after lifting. Descent and lift
        are straight lines (``move_l``). ``open_w``: how wide to open first (the planner's, sized to the gap
        around it); None = ``width`` + 3 cm."""
        self._refused = self.infeasible = None
        p = np.asarray(point, float)
        if self.holding or width > max_width or not force >= 0:  # force: the SDK raises on < 0
            return self._refuse("NORMAL")
        if not self.ws.contains_xy(p):
            return self._refuse()
        return self._grasp(p, width, yaw, force, open_w)

    def _grasp(self, p, width, yaw, force, open_w=None) -> bool:
        open_w = min(width + 0.03, robot.GRIPPER_MAX_WIDTH) if open_w is None else open_w  # no plan (a direct L1 call): the old fixed margin
        grip_z, pre_z = grasp_heights(p[2], p[:2])
        ap = self._over(p, grip_z, yaw, max(pre_z, self.ws.transit_z))  # the whole down-and-up line, checked first
        if ap is None or not self.arm.set_gripper(open_w):
            return False
        if not self._down(ap):
            return False
        self.arm.set_gripper(0.0, force)
        # Judged before lifting: a miss opens down there, so the fingers never carry up (or retry with) whatever
        # they closed on; the lift is judged again (it may slip out), and a miss then opens too.
        if not self._gripping():
            self.arm.set_gripper(open_w)
            self.arm.move_j(ap.above)
            return False
        lifted = self.arm.move_j(ap.above)
        if not self._gripping():
            self.arm.set_gripper(open_w)
        return lifted and self.holding

    def _gripping(self) -> bool:
        """Something between the closed fingers: they stopped ``HELD_W_M`` apart or press ``GRIP_FORCE_MIN_N``
        (no force feedback: width only). Sets ``holding`` and ``_held_w`` (the object's width between them)."""
        w, f = self.settled_grip()
        w = self.arm.gripper_width() if w is None else w
        self._held_w = w  # fingers stopped on the object: its width between them
        self.holding = w > HELD_W_M or (f is not None and abs(f) >= GRIP_FORCE_MIN_N)
        return self.holding

    def settled_grip(self) -> tuple[float | None, float | None]:
        """(width m, force N) once the fingers stop moving (two reads 50 ms apart within 0.3 mm, at most ~1 s):
        RosArm's set_gripper returns within 4 mm of the target while still closing."""
        st = self.arm.status()
        for _ in range(20):
            time.sleep(0.05)
            prev, st = st.get("gripper_width"), self.arm.status()
            if prev is None or st.get("gripper_width") is None or abs(st["gripper_width"] - prev) < 3e-4:
                break
        return st.get("gripper_width"), st.get("gripper_force")

    def release_at(self, target, yaw: float | None = None) -> bool:
        """Put the held object down with its top-centre at base-frame ``target`` and let go (``_open``), the
        gripper at ``yaw`` (the planner's; None = as carried, the wrist turns while crossing, never on the way down);
        a taught pose name (``slot_*``) releases at that pose and backs out upwards."""
        self._refused = self.infeasible = None
        if not self.holding:
            return self._refuse("NORMAL")
        if isinstance(target, str):
            return self._release_at_pose(target)
        p = np.asarray(target, float)
        if not self.ws.contains_xy(p):
            return self._refuse()
        return self._release_at_point(p, yaw)

    def _release_at_point(self, p, yaw=None) -> bool:
        down = release_height(p[2], p[:2])
        # Carrying (j6): exactly this yaw, never + pi; the turn happens in _over's crossing move, before the descent.
        ap = self._over(p, down, self._yaw() if yaw is None else yaw, j6=self.arm.joint_angles()[5])
        if ap is None:
            return False
        yaw = ap.yaw
        if not self._down(ap, placing=True):
            # The held object touched down early (it slid in the fingers while carried): that is "placed".
            # Anything else (no IK, e-stop, still far above) is a real failure.
            if self.arm.status()["arm_status"] != "NORMAL" or self.tcp_pose()[2, 3] - down > 0.03:
                return False
        released = self._let_go(yaw)
        self.arm.move_j(ap.above)
        return released and self._clear()

    def _release_at_pose(self, name: str) -> bool:
        if not self.go_pose(name):
            return False
        released = self._let_go(self._yaw())
        here = self.tcp_pose()[:3, 3]
        self.move_tcp((here[0], here[1], self.ws.transit_z), self._yaw(), line=True)  # back out of the box
        return released and self._clear()

    def _let_go(self, yaw: float) -> bool:
        """Open where the object was set down. Fingers short of the opening there are pinned on it lying on the
        table (sim: pliers, judged "not put down" though they were) or still hold it: 1 cm up, then judge with them
        clear (``_clear``), so a held object drops 1 cm, not from the hover height. False = still holding.
        The ROS backend notices no stall opening: a pinned open there waits out its 3 s timeout."""
        if self._open():
            return True
        here = self.tcp_pose()[:3, 3]
        return self.move_tcp((here[0], here[1], here[2] + 0.01), yaw, line=True) and self._clear()

    def _clear(self) -> bool:
        """Off the table, open all the way (nothing to sweep up there) and judge: an object between the fingers
        stops them centimetres short of it, past the gripper's few mm of noise. Halfway from the width they held
        it at to fully open is the line. False = still holding."""
        self.arm.set_gripper(robot.GRIPPER_MAX_WIDTH)
        w = self.arm.status().get("gripper_width")
        self.holding = w is None or w < (getattr(self, "_held_w", 0.0) + robot.GRIPPER_MAX_WIDTH) / 2
        return not self.holding

    def _open(self) -> bool:
        """Open to the fingers' width on the object + ``RELEASE_MARGIN_M`` (no need to go all the way: the planner
        checked that sweep; a fixed half-open gripper kept squeezing anything wider than 5 cm, so the object rode
        back up), and check the fingers got there; False = still holding (or pinned: ``_let_go``)."""
        held = getattr(self, "_held_w", 0.0)
        self.arm.set_gripper(min(held + RELEASE_MARGIN_M, robot.GRIPPER_MAX_WIDTH) if held else robot.GRIPPER_MAX_WIDTH)
        w = self.arm.status().get("gripper_width")
        # Let go = the fingers moved clear of the object (wider than they held it). They may stop short of
        # the commanded opening on a neighbour or the table, which is fine.
        self.holding = w is not None and w < getattr(self, "_held_w", 0.0) + 0.005
        return not self.holding

    def stop(self) -> None:
        self.arm.stop()

    resume_reason = ""  # Chinese why the last resume() failed, for the console

    def resume(self) -> bool:
        self.resume_reason = ""
        try:
            self.arm.resume()
        except ArmError as e:  # e.g. the real arm did not re-enable: stays halted
            self.resume_reason = e.cn or f"恢复失败：{e}"
            return False
        if self.arm.halted:
            self.resume_reason = "机械臂仍处于急停状态"
        return not self.arm.halted

    def state(self) -> dict:
        """L1 ``state()``: the arm's SDK feedback, joints, TCP pose (our grasp point, i.e. the SDK
        tcp_pose with tcp_offset = ``robot.T_FLANGE_TCP``) and whether something is held."""
        st = self.arm.status()
        # Our verdict replaces the arm's verdict on a target, never a fault (e-stop, collision...).
        if self._refused and st["arm_status"] in ("NORMAL", "NO_SOLUTION", "TARGET_POS_EXCEEDS_LIMIT"):
            st["arm_status"] = self._refused
        return {**st, "joints": [round(float(q), 4) for q in self.arm.joint_angles()],
                "tcp_pose": [round(v, 4) for v in matrix_to_pose6(self.tcp_pose())], "holding": self.holding}

    def _refuse(self, reason: str = "NO_SOLUTION") -> bool:
        self._refused = reason
        return False
