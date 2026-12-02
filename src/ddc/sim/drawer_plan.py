"""Plan drawer open/close keyframes and in-drawer picks for PiPER-X in sim, with collision checks.

For each drawer it searches the gripper pitch/yaw for pinching the upper sloped plate, solves
IK for every keyframe, and samples joint-space interpolation against the cabinet, drawers, table and
wrist-camera proxy. Each segment moves at the previous gripper width, then changes width at the
destination. Finger contact with the target handle is allowed during drawer moves. In-drawer picks
use the same checker. This is a geometric check at nominal drawer displacements, not a
contact-dynamics or grasp check.

    uv run python -m ddc.sim.drawer_plan scan
    uv run python -m ddc.sim.drawer_plan write --x-front 0.40 --out calib/drawers.json

Arm collision shapes are MuJoCo convex hulls of vendor meshes; use the physics check before relying
on a plan.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .. import kinematics, robot
from ..drawers import OVER_DRAWER_CLEARANCE, DrawerBox
from ..geometry import invert, make_transform, top_down_rotation
from ..skills import FINGERTIP_BELOW_TCP
from .scene import SceneConfig
from .world import SimWorld

OPEN_W = 0.018  # clearance around the inclined plate during the approach
BACK_OFF = 0.01  # retract along the tool axis before lifting away from the face
CLOSE_SEAT = (0.008, 0.006, 0.004, 0.002)  # extra forward travel to take up slip at the closed stop
HOOK_WIDTH = 0.018
PUSH_WIDTH = 0.018
PITCHES = (35, 30, 40, 20, 10, 0, 45)  # shallow approaches can hit the table; steep ones the next row
YAWS = (0, 15, -15)
# In-drawer pick search: tool tilt from vertical (deg), yaw (fingers across / along the drawer), item
# distance in front of the box face (m) — the item is placed there, see docs/drawers.md.
PICK_TILTS = (0, 15, 30, 45)
PICK_YAWS = (np.pi / 2, -np.pi / 2, 0.0)
PICK_BACK = (0.07, 0.08, 0.06, 0.09)
# Drawer moves and in-drawer picks start and end at "ready". Not at "park" (all zeros): the joint move
# park -> ready swings the forearm forward through the box's upper rows at every placement scanned.
HOME = robot.READY_JOINTS


def pinch_rotation(pitch_deg: float, yaw_deg: float = 0.0) -> np.ndarray:
    """Tool z forward (+x) tilted down by pitch, turned by yaw; fingers open sideways (flange x ~ world y)."""
    p, y = np.radians(pitch_deg), np.radians(yaw_deg)
    z = np.array([np.cos(p) * np.cos(y), np.cos(p) * np.sin(y), -np.sin(p)])
    # Fingers along -y, not +y: the +y roll needs joint 6 at -pi, just past its limit (the gripper is symmetric).
    x = np.array([np.sin(y), -np.cos(y), 0.0])
    return np.column_stack([x, np.cross(z, x), z])


def plate_rotation(pitch_deg: float, yaw_deg: float = 0.0) -> np.ndarray:
    """Point toward the drawer with the jaws closing across the plate from above and below."""
    p, y = np.radians(pitch_deg), np.radians(yaw_deg)
    z = np.array([np.cos(p) * np.cos(y), np.cos(p) * np.sin(y), -np.sin(p)])
    up = np.array([0.0, 0.0, 1.0])
    x = up - np.dot(up, z) * z
    x /= np.linalg.norm(x)
    return np.column_stack([x, np.cross(z, x), z])


@dataclass
class Result:
    ok: bool
    stage: str = ""  # first failing stage
    reason: str = ""
    pitch: float | None = None
    yaw: float | None = None
    open_keys: np.ndarray | None = None
    close_keys: np.ndarray | None = None
    push_point: tuple[float, float, float] | None = None  # nominal first contact in world coordinates
    push_pitch: float | None = None
    push_yaw: float | None = None
    push_roll: float | None = None
    push_overtravel: float | None = None
    engage_index: int | None = None  # first stationary/loaded key, before the straight pull
    pull_end_index: int | None = None
    push_entry_index: int | None = None
    push_entry_xyz: tuple[float, float, float] | None = None
    push_detour: bool = False


class Planner:
    def __init__(self, box: DrawerBox, *, r1c1_handle_box: DrawerBox | None = None,
                 tab_offsets: dict[str, tuple[float, float]] | None = None, world: SimWorld | None = None,
                 after_handover: bool = False):
        self.box = box
        self.r1c1_handle_box = r1c1_handle_box
        self.tab_offsets = (tab_offsets or {}) if world is None else world.cfg.tab_offsets
        camera = {}
        if self.tab_offsets:
            # See the +Y face of each fin from in front of the cabinet.
            row, col = box.parse(next(iter(self.tab_offsets)))
            y, z = box.center_y(col), box.bottom_z(row)
            if len(self.tab_offsets) > 1:
                camera = dict(overhead_pos=(box.x_front - .35, box.y_center + .26, z + .13),
                              overhead_target=(box.x_front - .043, box.y_center, z + .021))
            else:
                camera = dict(overhead_pos=(box.x_front - .24, y + .23, z + .10),
                              overhead_target=(box.x_front - .043, y, z + .021))
        self.world = world if world is not None else SimWorld(SceneConfig(
            objects=[], drawer_box=box, wrist_camera_geom=True, r1c1_handle_box=r1c1_handle_box,
            tab_offsets=self.tab_offsets, **camera))
        m = self.world.model
        self.m, self.d = m, mujoco.MjData(m)
        # Live push planning freezes the delivered payload in its settled pose, in scratch data only.
        self.reference_qpos = m.qpos0 if world is None else world.data.qpos.copy()
        self.arm = self.world.arm
        self.after_handover = after_handover
        arm_bodies = {m.body(n).id for n in ("link1", "link2", "link3", "link4", "link5", "link6", "gripper_link1", "gripper_link2")}
        self.arm_geom = {g for g in range(m.ngeom) if m.geom_bodyid[g] in arm_bodies}
        self.finger_geom = {g for g in self.arm_geom if m.body(m.geom_bodyid[g]).name in ("gripper_link1", "gripper_link2")}
        self.qadr = self.arm._qadr
        self.fq, self.fmq = self.arm._finger_q, self.arm._finger_mirror_q
        self.drawer_q = {did: m.joint(f"drawer_{did}").qposadr[0] for did in box.ids()}
        rng = np.random.default_rng(0)
        self.pick_spot: dict[str, np.ndarray] = {}
        self.seeds = [rng.uniform(robot.JOINT_LIMITS[:, 0], robot.JOINT_LIMITS[:, 1]) for _ in range(16)]

    # -- primitives ------------------------------------------------------------------------------
    def ik(self, R: np.ndarray, tcp, near: np.ndarray, max_jump: float | None = None) -> np.ndarray | None:
        T = make_transform(R, tcp) @ invert(robot.T_FLANGE_TCP)
        seeds = [near] if max_jump is not None else [near, robot.READY_JOINTS, *self.seeds]
        q = kinematics.solve_ik(self.arm.fk, T, near, seeds=seeds)
        if q is None or (max_jump is not None and np.max(np.abs(q - near)) > max_jump):
            return None
        return q

    def collisions(self, q, width: float, did: str, pull: float, allow: set[int] = frozenset()) -> list[str]:
        d, m = self.d, self.m
        d.qpos[:] = self.reference_qpos
        d.qpos[self.qadr] = q
        d.qpos[self.fq], d.qpos[self.fmq] = width / 2, -width / 2
        d.qpos[self.drawer_q[did]] = pull
        mujoco.mj_fwdPosition(m, d)
        hits = []
        for c in d.contact[: d.ncon]:
            g1, g2 = int(c.geom1), int(c.geom2)
            if c.dist > -1e-3 or (g1 in self.arm_geom) == (g2 in self.arm_geom):
                continue  # not penetrating, or arm-arm / scene-scene
            a, o = (g1, g2) if g1 in self.arm_geom else (g2, g1)
            if o in allow and a in self.finger_geom:
                continue
            hits.append(f"{m.body(m.geom_bodyid[a]).name}~{m.geom(o).name or m.body(m.geom_bodyid[o]).name}")
        return hits

    def check_path(self, keys: list[tuple], did: str, allow=frozenset(), steps: int = 6) -> str:
        """Sample (joints, width, drawer pull) in replay order. Return '' if clear."""
        if not keys:
            return ""
        q0, w0, s0 = keys[0]
        hits = self.collisions(q0, w0, did, s0, allow)
        if hits:
            return ", ".join(sorted(set(hits))[:3])
        for q1, w1, s1 in keys[1:]:
            intervals = max(steps - 1, math.ceil(np.max(np.abs(q1 - q0)) / 0.05), math.ceil(abs(s1 - s0) / 0.002))
            if s1 != s0 or np.any(q0 != q1):
                for i in range(1, intervals + 1):
                    t = i / intervals
                    hits = self.collisions(q0 + t * (q1 - q0), w0, did, s0 + t * (s1 - s0), allow)
                    if hits:
                        return ", ".join(sorted(set(hits))[:3])
            if w1 != w0:
                for w in np.linspace(w0, w1, math.ceil(abs(w1 - w0) / 0.002) + 1)[1:]:
                    hits = self.collisions(q1, w, did, s1, allow)
                    if hits:
                        return ", ".join(sorted(set(hits))[:3])
            q0, w0, s0 = q1, w1, s1
        return ""

    # -- drawer moves ----------------------------------------------------------------------------
    def grasp_tcp(self, did: str, pull: float, R: np.ndarray, depth: float = 0.65,
                  z_bias: float = -0.002) -> np.ndarray:
        """Place the fingertip reference at a fraction of the slope measured from its root."""
        box = self.r1c1_handle_box if did == "r1c1" and self.r1c1_handle_box is not None else self.box
        target = box.handle_center(did, pull)
        target += np.asarray(box.handle_direction) * ((depth - 0.5) * box.handle_length)
        target[2] += z_bias
        return target - FINGERTIP_BELOW_TCP * R[:, 2]

    def plan_drawer(self, did: str, pitch: float, yaw: float, *, depth: float = 0.65,
                    z_bias: float = -0.002, hook_lift: float = 0.0, push: bool = False,
                    tab_target: np.ndarray | None = None) -> Result:
        row, _ = self.box.parse(did)
        if hook_lift and did != "r1c1":
            raise ValueError("the shallow hook is only available for r1c1")
        b = self.box
        tab = did in self.tab_offsets
        R = pinch_rotation(pitch, yaw) if tab else plate_rotation(pitch, yaw)
        grip = self.m.geom(f"{did}_tab_fin" if tab else f"{did}_handle")
        handle = {grip.id}
        safe_z = 0.25  # high enough to clear the lower cabinet, still reachable at the outer columns
        clear_z = max(b.top_z(row) + 0.06, 0.12)
        pulls = np.linspace(0.0, b.max_pull, math.ceil(b.max_pull / 0.01) + 1)
        if tab:
            if tab_target is None:
                target = self.world.data.geom_xpos[grip.id].copy()
                # The uncorrected control uses the taught nominal placement.
                target[1:] -= self.tab_offsets[did]
            else:
                target = tab_target.copy()
            target[0] += (2 * depth - 1) * grip.size[0]
            target[2] += z_bias
            g0 = target - FINGERTIP_BELOW_TCP * R[:, 2]
        else:
            g0 = self.grasp_tcp(did, 0.0, R, depth, z_bias)
        q_grasp = self.ik(R, g0, robot.READY_JOINTS)
        if q_grasp is None:
            return Result(False, "reach", "够不到把手")
        unloaded = np.array([0.0, 0.0, -hook_lift])
        approach_tcp = g0 + unloaded
        q_entry = self.ik(R, approach_tcp, q_grasp, 0.35) if hook_lift else q_grasp
        pre_tcp = approach_tcp - BACK_OFF * R[:, 2]
        pre_clear_x = min(pre_tcp[0], 0.22)
        q_pre = None if q_entry is None else self.ik(R, pre_tcp, q_entry, 2.0)
        q_pre_clear = None if q_pre is None else self.ik(R, (pre_clear_x, pre_tcp[1], clear_z), q_pre, 2.0)
        q_pre_lift = None if q_pre_clear is None else self.ik(R, (pre_clear_x, pre_tcp[1], safe_z), q_pre_clear, 2.0)
        q_pre_via = None if q_pre_lift is None else self.ik(R, (0.15, pre_tcp[1], safe_z), q_pre_lift, 2.0)
        if q_pre_via is None:
            return Result(False, "reach", "安全接近位没有解")
        pull_q = [q_grasp]
        for s in pulls[1:]:
            q = self.ik(R, g0 - (s, 0.0, 0.0), pull_q[-1], 0.35)
            if q is None:
                return Result(False, "pull", f"拉到 {s * 100:.0f} cm 时没有连续解")
            pull_q.append(q)
        released_tcp = g0 - (b.max_pull, 0.0, 0.0) + unloaded
        q_release = self.ik(R, released_tcp, pull_q[-1], 0.35) if hook_lift else pull_q[-1]
        ret_tcp = released_tcp - BACK_OFF * R[:, 2]
        q_ret = None if q_release is None else self.ik(R, ret_tcp, q_release, 2.0)
        clear_x = min(ret_tcp[0], 0.20)
        q_clear = None if q_ret is None else self.ik(R, (clear_x, ret_tcp[1], clear_z), q_ret, 2.0)
        q_lift = None if q_clear is None else self.ik(R, (clear_x, ret_tcp[1], safe_z), q_clear, 2.0)
        q_via = None if q_lift is None else self.ik(R, (0.15, ret_tcp[1], safe_z), q_lift, 2.0)
        if q_via is None:
            return Result(False, "pull", "拉开后没有安全撤离解")
        smax = float(pulls[-1])
        jaw_width = HOOK_WIDTH if hook_lift else 0.0
        approach = [
            (HOME, OPEN_W, 0.0), (q_pre_via, OPEN_W, 0.0), (q_pre_lift, OPEN_W, 0.0),
            (q_pre_clear, OPEN_W, 0.0), (q_pre, OPEN_W, 0.0), (q_entry, OPEN_W, 0.0),
        ]
        engaged = [(q, jaw_width, float(s)) for q, s in zip(pull_q, pulls)]
        retreat = [
            (q_release, OPEN_W, smax), (q_ret, OPEN_W, smax), (q_clear, OPEN_W, smax),
            (q_lift, OPEN_W, smax), (q_via, OPEN_W, smax), (HOME, OPEN_W, smax),
        ]
        opening = approach + engaged + retreat
        # Only load, pull and unload may touch the fin or hooked plate, not the approach/retreat.
        if hook_lift or tab:
            hit = (self.check_path(approach, did)
                   or self.check_path([approach[-1], *engaged, retreat[0]], did, allow=handle)
                   or self.check_path(retreat, did))
        else:
            hit = self.check_path(opening, did, allow=handle)
        if hit:
            return Result(False, "collide", hit)
        if push:
            result = self.plan_push(did)
            result.pitch, result.yaw = pitch, yaw
            result.open_keys = np.array([[*q, w] for q, w, _ in opening])
            result.engage_index = len(approach)
            result.pull_end_index = len(approach) + len(engaged) - 1
            return result
        closing = [
            (HOME, OPEN_W, smax), (q_via, OPEN_W, smax), (q_lift, OPEN_W, smax),
            (q_clear, OPEN_W, smax), (q_ret, OPEN_W, smax), (pull_q[-1], OPEN_W, smax),
        ]
        closing += [(q, 0.0, float(s)) for q, s in zip(pull_q[::-1], pulls[::-1])]
        # The handle can slip a few millimetres within the pinch. Seat against the closed stop before
        # opening the fingers; only use overtravel that leaves a collision-checked release and retreat.
        hit = self.check_path(closing, did, allow=handle)
        if hit:
            return Result(False, "collide", hit)
        for travel in (*CLOSE_SEAT, 0.0):
            q_seat = self.ik(R, g0 + (travel, 0.0, 0.0), q_grasp, 0.35) if travel else q_grasp
            if q_seat is None:
                continue
            seat = [
                (q_seat, 0.0, 0.0), (q_seat, OPEN_W, 0.0), (q_pre, OPEN_W, 0.0),
                (q_pre_clear, OPEN_W, 0.0), (q_pre_lift, OPEN_W, 0.0),
                (q_pre_via, OPEN_W, 0.0), (HOME, OPEN_W, 0.0),
            ]
            hit = self.check_path([closing[-1], *seat], did, allow=handle)
            if not hit:
                closing += seat if travel else seat[1:]
                break
        else:
            return Result(False, "collide", hit)
        # Ready is an explicit checked key at both ends. The controller must already be at ready
        # before replay; leaving it implicit would drop the checked return from the executed path.
        return Result(
            True, pitch=pitch, yaw=yaw,
            open_keys=np.array([[*q, w] for q, w, _ in opening]),
            close_keys=np.array([[*q, w] for q, w, _ in closing]),
            engage_index=len(approach),
            pull_end_index=len(approach) + len(engaged) - 1,
        )

    def plan_push(self, did: str, start_pull: float | None = None) -> Result:
        # The outer lanes keep the wrist away from the adjacent upper drawer.
        side = -1 if did == "r1c3" else 1
        plan = self._plan_push(did, start_pull, side=side)
        if plan.ok:
            return plan
        # A lower, farther-out waypoint avoids sweeping above the steep-sloped handle.
        around = self._plan_push(did, start_pull, side=side, detour=True)
        return around if around.ok else plan

    def _plan_push(self, did: str, start_pull: float | None, *, side: int, detour=False) -> Result:
        """Approach the outer corner so the wrist stays outside the overhanging plate."""
        if self.box.parse(did)[0] != 1:
            raise ValueError("front-panel push is only available for the bottom row")
        b = self.box
        start_pull = b.max_pull if start_pull is None else start_pull
        row, col = b.parse(did)
        panel = {self.m.geom(f"{did}_front").id}
        # This oblique pose presents the side of one fingertip to the outer lane of
        # the front panel; a head-on pose puts a jaw into the handle or wrist into the bench.
        pitch, yaw, roll = 50, -60 * side, 15 * side
        R = pinch_rotation(pitch, yaw) @ Rotation.from_euler("z", roll, degrees=True).as_matrix()
        panel_origin = np.array([b.x_front, b.center_y(col), b.bottom_z(row)])
        point = panel_origin + (-start_pull, side * .049, .012)
        closed = panel_origin + (-.02229203, side * .06198654, .01915063)
        q_closed = self.ik(R, closed, HOME)
        if q_closed is None:
            return Result(False, "push", "前板外侧推点不可达")
        press = [(q_closed, PUSH_WIDTH, 0.0)]
        for slide in np.linspace(0.0, start_pull, max(2, math.ceil(start_pull / 0.01) + 1))[1:]:
            q = self.ik(R, closed - (slide, 0.0, 0.0), press[-1][0], 0.35)
            if q is None:
                return Result(False, "push", "推前板没有连续逆解")
            press.append((q, PUSH_WIDTH, float(slide)))
        # With a delivered cube, keep the same press line but raise the entry/exit
        # and shift it away from the handover area before lowering onto the panel.
        lateral = np.array([-.020, side * .035, .035 if self.after_handover else 0.])
        entry_height = .075 if detour else .10
        lead = closed - (start_pull, 0.0, 0.0) + lateral
        entry = self.ik(R, lead, press[-1][0], 1.0)
        above = None if entry is None else self.ik(R, (lead[0], lead[1], entry_height), entry, 1.8)
        # Enter and leave via the same outside waypoint used at full travel. Moving straight
        # from ready to a nearer panel can otherwise swing the elbow into an upper drawer.
        outside = above
        if above is not None and abs(start_pull - b.max_pull) > 1e-6:
            outside = self.ik(R, (closed[0] - b.max_pull + lateral[0], lead[1], entry_height), above, 1.8)
        travel = 0.001  # unload after 1 mm of seating travel at the closed end
        seat = self.ik(R, closed + (travel, 0.0, 0.0), q_closed, 0.35)
        back = None if seat is None else self.ik(R, closed + lateral, seat, 1.0)
        if outside is None or back is None:
            return Result(False, "push", "前板外侧无安全接近或撤离逆解")
        access = [HOME, above, entry] if outside is above else [HOME, outside, above, entry]
        if detour:
            via = self.ik(R, (.18, lead[1], entry_height), outside, 1.8)
            if via is None:
                return Result(False, "push", "外侧过渡点没有逆解")
            access.insert(1, via)
        seat_key, back_key = (seat, PUSH_WIDTH, 0.0), (back, PUSH_WIDTH, 0.0)
        push = [*press[::-1], seat_key]
        approach = [(q, PUSH_WIDTH, start_pull) for q in access]
        retreat = [back_key, *((q, PUSH_WIDTH, 0.0) for q in reversed(access))]
        for phase, waypoints, allowed in (
            ("approach", approach, frozenset()),
            ("press", [approach[-1], *push, back_key], panel),
            ("retreat", retreat, frozenset()),
        ):
            if hit := self.check_path(waypoints, did, allow=allowed):
                return Result(False, "push", f"{phase}: {hit}")
        keys = approach + push + retreat
        return Result(True, close_keys=np.array([[*q, w] for q, w, _ in keys]),
                      push_point=tuple(point), push_pitch=pitch, push_yaw=yaw, push_roll=roll,
                      push_overtravel=travel, push_entry_index=len(approach) - 1, push_entry_xyz=tuple(lead),
                      push_detour=detour)

    def plan_pick(self, did: str, obj_h: float = 0.03, obj_w: float = 0.03) -> tuple[np.ndarray | None, str]:
        """Keyframes for picking one item out of the pulled-out drawer: ready -> above it (drawer wall
        height + clearance) -> down -> close -> up -> ready. Returns (keys, '') or (None, why).

        Searched: fingers across the drawer (yaw +-90) or along it (0), tool tilted forward 0-45 deg,
        item 6-9 cm in front of the box face. A vertical tool puts the forearm into the box face (the
        exposed part of the drawer is only 12 cm deep), and fingers along x put the gripper housing
        into the drawer above, hence the tilt and the yaw (sim-checked).
        """
        b = self.box
        r, _ = b.parse(did)
        s = b.max_pull
        floor = b.inside_point(did, s)
        transit = b.top_z(r) + OVER_DRAWER_CLEARANCE + FINGERTIP_BELOW_TCP
        tip_z = floor[2] + obj_h - min(0.015, obj_h / 2)
        w = min(obj_w + 0.03, robot.GRIPPER_MAX_WIDTH)
        why = ""
        for back in PICK_BACK:
            x = b.x_front - back
            for yaw in PICK_YAWS:
                for tilt in PICK_TILTS:
                    R = Rotation.from_euler("y", -tilt, degrees=True).as_matrix() @ top_down_rotation(yaw)  # tip leans toward the box
                    q_hi = self.ik(R, (x, floor[1], transit), HOME)
                    q_lo = None if q_hi is None else self.ik(R, (x, floor[1], tip_z + FINGERTIP_BELOW_TCP), q_hi, 0.8)
                    if q_lo is None:
                        why = why or "够不到抽屉里"
                        continue
                    seq = [(HOME, w, s), (q_hi, w, s), (q_lo, w, s), (q_lo, 0.0, s), (q_hi, 0.0, s), (HOME, 0.0, s)]
                    hit = self.check_path(seq, did)
                    if not hit:
                        # The command stays at zero after pinch, but the item can hold the jaws
                        # apart. Also check the lift/return at the nominal blocked width.
                        blocked_w = min(obj_w, robot.GRIPPER_MAX_WIDTH)
                        hit = self.check_path([(q, blocked_w, s) for q in (q_lo, q_hi, HOME)], did)
                    if not hit:
                        self.pick_spot[did] = np.array([x, floor[1], floor[2]])  # where the item must lie, drawer pulled out
                        return np.array([[*q, ww] for q, ww, _ in seq]), ""
                    why = why or hit
        return None, why

    def best(self, did: str) -> Result:
        """First feasible pitch/yaw; otherwise the attempt that got furthest (reach < pull < collide)."""
        depth = {"reach": 0, "pull": 1, "collide": 2}
        furthest = None
        for pitch in PITCHES:
            for yaw in YAWS:
                res = self.plan_drawer(did, pitch, yaw)
                res.pitch, res.yaw = pitch, yaw
                if res.ok:
                    return res
                if furthest is None or depth[res.stage] > depth[furthest.stage]:
                    furthest = res
        return furthest


def scan(x_fronts, rows, box: DrawerBox) -> dict:
    out = {}
    for xf in x_fronts:
        b = dataclasses.replace(box, x_front=float(xf))
        pl = Planner(b)
        try:
            for r in rows:
                for c in range(1, b.cols + 1):
                    did = f"r{r}c{c}"
                    res = pl.best(did)
                    keys, pick = pl.plan_pick(did) if res.ok else (None, "-")
                    out[(round(float(xf), 3), did)] = (res, keys, pick)
                    tag = ("OK" if res.ok else f"{res.stage}: {res.reason}") + f" (pitch {res.pitch:.0f} yaw {res.yaw:+.0f})"
                    print(f"x_front {xf:.2f} {did}: drawer {tag}; kinematic pick {'OK' if pick == '' else pick}", flush=True)
        finally:
            pl.world.close()
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["scan", "write"])
    defaults = DrawerBox()
    ap.add_argument("--x-front", type=float, nargs="+")
    ap.add_argument("--rows", type=int, nargs="+", choices=range(1, defaults.rows + 1))
    ap.add_argument("--json", type=Path, help="scan: also write the results table here")
    ap.add_argument("--out", type=Path, default=Path("calib/drawers.json"), help="write: replace the sim routines file")
    a = ap.parse_args(argv)
    if a.action == "scan":
        res = scan(a.x_front or (0.36, 0.38, 0.40, 0.42, 0.44, 0.46, 0.48), a.rows or (1, 2, 3, 4), DrawerBox())
        if a.json:
            rows = [
                {"x_front": xf, "drawer": did, "drawer_ok": r.ok, "pitch": r.pitch, "yaw": r.yaw, "stage": r.stage, "reason": r.reason, "pick_ok": p == "", "pick": p}
                for (xf, did), (r, _, p) in res.items()
            ]
            a.json.write_text(json.dumps(rows, ensure_ascii=False, indent=1))
        return 0
    if a.x_front and len(a.x_front) != 1:
        ap.error("write needs one --x-front")
    b = DrawerBox(x_front=a.x_front[0] if a.x_front else defaults.x_front)
    pl = Planner(b)
    routines = {}
    try:
        for r in a.rows or (1, 2):
            for c in range(1, b.cols + 1):
                did = f"r{r}c{c}"
                res = pl.best(did)
                if not res.ok:
                    print(f"{did}: skipped ({res.stage}: {res.reason})", flush=True)
                    continue
                acts = {"open": res.open_keys, "close": res.close_keys}
                if r == 1:
                    pick, why = pl.plan_pick(did)
                    if pick is not None:
                        acts["pick"] = pick
                    detail = "+ pick" if pick is not None else f"; no pick: {why}"
                else:
                    detail = "; open/close only (show)"
                routines[did] = {action: keys.round(5).tolist() for action, keys in acts.items()}
                print(f"{did}: open/close {detail}", flush=True)
    finally:
        pl.world.close()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(routines, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
