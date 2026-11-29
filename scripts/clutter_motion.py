"""One simulated table grasp: RGB-D observations drive IK; measured contacts can veto motion."""
from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from ddc import kinematics, poses, robot
from ddc.geometry import invert, make_transform, top_down_rotation
from ddc.sim.dimensions import tool_m
from ddc.skills import FINGERTIP_BELOW_TCP, Workspace

# SU-121 nominal grasp spans; none come from the trial scene.
_SPAN = {
    "pen": .010,
    "red_tape": (tool_m("red_tape", "outer_diameter") * math.cos(math.pi / 16)
                 - tool_m("red_tape", "inner_diameter")) / 2,
    "solder_spool": tool_m("solder_spool", "flange_diameter"),
    "needle_nose_pliers": .016,
    "tweezers": 2 * (tool_m("tweezers", "max_width") * .23 + .0015 / math.cos(.025)),
    "dupont_wire": .0025,
    "dupont_bundle": 9 * .00265 + .0025,
}
_WIDTH_LIMIT = .080
_FORCE_LIMIT = 10.
_COLLISION_LIMIT = .001
_LIFT_MIN = .050
_HOLD_SECONDS = 2.
_HANDOVER_XY_MAX = .050
_HANDOVER = np.array(poses.SIM_DEFAULTS["hand_over"])
_INV_TCP = invert(robot.T_FLANGE_TCP)
_WORKSPACE = Workspace()
_BAD_WARNINGS = (mj.mjtWarning.mjWARN_BADQPOS, mj.mjtWarning.mjWARN_BADQVEL, mj.mjtWarning.mjWARN_BADQACC)


class _Failure(Exception):
    def __init__(self, code, reason):
        super().__init__(reason)
        self.code = code


def _observation(obs):
    try:
        xyz = np.asarray(obs["xyz"], dtype=float)
        axis = float(obs["axis"])
    except (KeyError, TypeError, ValueError) as exc:
        raise _Failure("vision", "RGB-D grasp point or heading missing") from exc
    if xyz.shape != (3,) or not np.isfinite(xyz).all() or xyz[2] < 0 or not math.isfinite(axis):
        raise _Failure("vision", "Invalid RGB-D grasp point or heading")
    tip = xyz.copy()
    tip[2] = max(tip[2], .001)  # SU-121 fingertip clearance above the support plane
    return tip, axis


@dataclass
class _Plan:
    high: np.ndarray
    mid: np.ndarray
    low: np.ndarray
    yaw: float
    tilt: int


def _waypoints(point, yaw, tilt):
    orient = top_down_rotation(yaw)
    if tilt:
        orient = Rotation.from_euler("y", -tilt, degrees=True).as_matrix() @ orient
    low = point - orient[:, 2] * FINGERTIP_BELOW_TCP
    if not _WORKSPACE.contains_xy(low) or low[2] < _WORKSPACE.min_z:
        return None
    mid, high = low.copy(), low.copy()
    mid[2] += .030
    high[2] = max(.14, low[2] + .075)
    return tuple(make_transform(orient, p) @ _INV_TCP for p in (high, mid, low))


def _plan(arm, point, axis, key):
    closing = axis if key in {"solder_spool", "red_tape"} else axis + math.pi / 2
    for tilt in ((0,) if key == "solder_spool" else (0, 15)):
        for yaw in (closing, closing + math.pi):
            targets = _waypoints(point, yaw, tilt)
            if targets is None:
                continue
            path = []
            seed = robot.READY_JOINTS
            for target in targets:
                seed = kinematics.dls(arm.fk, target, seed, iters=70)
                if seed is None:
                    break
                path.append(seed)
            if len(path) == 3 and np.max(np.abs(path[1] - path[2])) <= .8:
                return _Plan(*path, yaw, tilt)
    raise _Failure("reach", "No continuous in-workspace IK to the observed grasp")


def _pen_update(arm, plan, initial, elapsed, obs):
    """Estimate rolling velocity from the two visual fixes, never from the dynamics state."""
    point, axis = _observation(obs)
    velocity = (point[:2] - initial[:2]) / elapsed
    closing = axis + math.pi / 2
    yaw = plan.yaw + math.remainder(closing - plan.yaw, math.pi)
    current = arm.joint_angles()
    horizon = .6
    for _ in range(3):
        tip = point.copy()
        tip[:2] += velocity * horizon
        targets = _waypoints(tip, yaw, plan.tilt)
        if targets is None:
            raise _Failure("reach", "Observed pen intercept outside workspace")
        low = kinematics.dls(arm.fk, targets[2], current, iters=70)
        if low is None or np.max(np.abs(current - low)) > .8:
            raise _Failure("reach", "No continuous descent to the observed pen intercept")
        duration = max(.3, float(np.max(np.abs(low - current))) / arm.max_joint_speed) + .2
        if abs(duration - horizon) < .02:
            break
        horizon = duration
    mid = kinematics.dls(arm.fk, targets[1], low, iters=70)
    high = None if mid is None else kinematics.dls(arm.fk, targets[0], mid, iters=70)
    if high is None or np.max(np.abs(mid - low)) > .8:
        raise _Failure("reach", "No continuous lift from the observed pen intercept")
    return _Plan(high, mid, low, yaw, plan.tilt), tip


class _TargetScore:
    """Scorer only. Identify the named free-body tree, not every payload in the scene."""

    def __init__(self, model, key):
        root = {"dupont_wire": "payload_dupont_wire_0_B_first", "dupont_bundle": "payload_dupont_bundle_bank"}.get(
            key, f"payload_{key}")
        root_id = model.body(root).id
        self.mask = ((model.body_rootid[model.geom_bodyid] == root_id)
                     & ((model.geom_contype != 0) | (model.geom_conaffinity != 0)))
        self.ids = np.flatnonzero(self.mask)
        self.bodies = np.unique(model.geom_bodyid[self.ids])
        self.mass = model.body_mass[self.bodies]
        kind = model.geom_type[self.ids]
        self.box = np.flatnonzero(kind == mj.mjtGeom.mjGEOM_BOX)
        self.cyl = np.flatnonzero(kind == mj.mjtGeom.mjGEOM_CYLINDER)
        self.cap = np.flatnonzero(kind == mj.mjtGeom.mjGEOM_CAPSULE)
        if not len(kind) or len(self.box) + len(self.cyl) + len(self.cap) != len(kind):
            raise ValueError(f"Missing/unsupported target contact geometry: {root}")
        self.size = model.geom_size[self.ids]

    def bottom(self, data):
        # Exact vertical extent of each oriented collider, including every flexible link.
        zrow = np.abs(data.geom_xmat[self.ids, 6:9])
        r = np.empty(len(self.ids))
        if len(self.box):
            b = self.box
            r[b] = np.einsum("ij,ij->i", zrow[b], self.size[b])
        if len(self.cyl):
            c = self.cyl
            r[c] = zrow[c, 2] * self.size[c, 1] + np.hypot(zrow[c, 0], zrow[c, 1]) * self.size[c, 0]
        if len(self.cap):
            c = self.cap
            r[c] = zrow[c, 2] * self.size[c, 1] + self.size[c, 0]
        return float(np.min(data.geom_xpos[self.ids, 2] - r))

    def center_xy(self, data):
        return np.average(data.xipos[self.bodies, :2], weights=self.mass, axis=0)


class _Contacts:
    """Only read actual contact records; never run a collision query at hypothetical poses."""

    def __init__(self, model, target):
        self.target = target.mask
        fingers = [model.body(f"gripper_link{i}").id for i in (1, 2)]
        self.robot = np.isin(model.geom_bodyid, fingers + [model.body(f"link{i}").id for i in range(1, 7)])
        self.finger = np.zeros(model.ngeom, dtype=int)
        for i, body in enumerate(fingers, 1):
            self.finger[model.geom_bodyid == body] = i
        self.table = model.geom("table").id
        self.relevant = self.target | self.robot
        self.names = [model.geom(i).name or model.body(model.geom_bodyid[i]).name for i in range(model.ngeom)]
        self.touching = set()
        self.peak = 0.
        self.unexpected = {}

    def update(self, data, phase):
        self.touching.clear()
        pairs, dist = data.contact.geom, data.contact.dist
        allow_grip = phase in {"pinch", "lift", "hold", "handover", "deliver"}
        allow_support = phase not in {"hold", "handover"}
        relevant = (dist <= 0) & (self.relevant[pairs[:, 0]] | self.relevant[pairs[:, 1]])
        for (a, b), d in zip(pairs[relevant], dist[relevant]):
            if self.target[a] and self.target[b]:
                continue  # internal contact in a flexible payload
            if self.target[a] or self.target[b]:
                other = b if self.target[a] else a
                if allow_grip and self.finger[other]:
                    self.touching.add(self.finger[other])
                    continue
                if allow_support and other == self.table:
                    continue
            depth = -float(d)
            self.peak = max(depth, self.peak)
            if depth >= _COLLISION_LIMIT:
                pair = f"{phase}: {self.names[a]} / {self.names[b]}"
                self.unexpected[pair] = max(depth, self.unexpected.get(pair, 0.))


def run_grasp(sim, tool_spec, obs, reacquire, observer):
    """Run once in an already settled SimWorld; never open/close a world or a hardware backend.

    tool_spec is the requested tool key. obs contains world xyz (fingertip metres) and
    axis (long heading in radians; closing radius for spool/tape). reacquire() provides
    one fresh pen observation at the last hover, or None. observer(phase) gets every
    physics step, including the one at which a run stops. Its output cannot steer IK.
    """
    key = tool_spec
    arm, model, data = sim.arm, sim.model, sim.data
    score = _TargetScore(model, key)
    contacts = _Contacts(model, score)
    grip_act = model.actuator("gripper").id
    baseline = score.bottom(data)
    result = {"success": False, "failure_code": None, "reason": None}
    m = result["measurements"] = {"lift_mm": 0., "hold_s": 0., "max_force_n": 0., "max_command_width_mm": 0.,
                                  "handover_verified": False}
    phase = "pregrasp"
    hold_start = None

    def monitor():
        nonlocal hold_start
        observer(phase)
        contacts.update(data, phase)
        force = abs(float(data.actuator_force[grip_act]))
        width = float(data.ctrl[grip_act]) * 2
        m["max_force_n"] = max(m["max_force_n"], force)
        m["max_command_width_mm"] = max(m["max_command_width_mm"], width * 1000)
        if not np.isfinite(data.qpos).all() or any(data.warning[w].number for w in _BAD_WARNINGS):
            raise _Failure("unstable", "Non-finite state or MuJoCo instability warning")
        if contacts.unexpected:
            pair, depth = max(contacts.unexpected.items(), key=lambda item: item[1])
            raise _Failure("collision", f"Unexpected {pair}, penetration {depth * 1000:.2f} mm")
        if force > _FORCE_LIMIT + 1e-9:
            raise _Failure("grasp", "Gripper force exceeded 10 N")
        if width > _WIDTH_LIMIT:
            raise _Failure("width", "Gripper command exceeded 80 mm")
        if phase in {"lift", "hold", "handover"}:
            lift = score.bottom(data) - baseline
            m["lift_mm"] = max(m["lift_mm"], lift * 1000)
            if phase == "hold":
                if lift < _LIFT_MIN:
                    hold_start = None
                else:
                    if hold_start is None:
                        hold_start = sim.time - model.opt.timestep
                    m["hold_s"] = max(m["hold_s"], sim.time - hold_start)

    def jaws(width):
        if not 0 <= width <= _WIDTH_LIMIT:
            raise _Failure("width", "Requested gripper width exceeds 80 mm")
        if not arm.set_gripper(width):
            raise _Failure("grasp", "Gripper did not settle")

    def move(q, code="reach"):
        if not arm.move_j(q):
            raise _Failure(code, f"Arm did not reach {phase} waypoint")

    sim.add_step_hook(monitor)
    try:
        tip, axis = _observation(obs)
        stamp = sim.time
        width = .060 if key == "pen" else min(_WIDTH_LIMIT, _SPAN[key] + .024)
        plan = _plan(arm, tip, axis, key)
        m.update(target_xyz_mm=(tip * 1000).tolist(), pre_width_mm=width * 1000,
                 tilt_deg=plan.tilt, jaw_yaw_deg=math.degrees(plan.yaw) % 360)
        jaws(width)
        move(plan.high)
        phase = "descend"
        move(plan.mid)
        if key == "pen":
            fresh = reacquire()
            if fresh is None:
                raise _Failure("vision", "Pen not reacquired at final hover; descent refused")
            plan, intercept = _pen_update(arm, plan, tip, sim.time - stamp, fresh)
            m.update(intercept_xyz_mm=(intercept * 1000).tolist(), intercept_jaw_yaw_deg=math.degrees(plan.yaw) % 360)
        move(plan.low)
        phase = "pinch"
        jaws(0.)
        sim.settle(.15)
        m.update(held_width_mm=arm.gripper_width() * 1000, pinch_finger_contacts=len(contacts.touching))
        phase = "lift"
        move(plan.mid, "grasp")
        move(plan.high, "grasp")
        phase = "hold"
        sim.settle(_HOLD_SECONDS)
        held = m["hold_s"] + 1e-8 >= _HOLD_SECONDS and len(contacts.touching) == 2
        phase = "handover"
        move(_HANDOVER, "handover")
        delivered = score.bottom(data) - baseline >= _LIFT_MIN and len(contacts.touching) == 2
        target_xy = (arm.fk(_HANDOVER) @ robot.T_FLANGE_TCP)[:2, 3]
        phase = "deliver"
        jaws(_WIDTH_LIMIT)
        sim.settle(.8)
        error = float(np.linalg.norm(score.center_xy(data) - target_xy))
        m["handover_error_mm"] = error * 1000
        released = not contacts.touching and error <= _HANDOVER_XY_MAX
        phase = "retreat"
        move(robot.READY_JOINTS, "handover")
        # Post-hoc task scoring, never a choice of route, time or waypoint.
        if m["pinch_finger_contacts"] != 2:
            raise _Failure("grasp", "No bilateral target contact after closure")
        if not held or not delivered:
            raise _Failure("slip", "Did not maintain the 50 mm / 2 s hold through handover")
        if not released:
            raise _Failure("handover", "Target not released clear of both fingers within 50 mm of handover")
        m["handover_verified"] = True
        result.update(success=True, reason="Lift, hold and handover verified")
    except _Failure as exc:
        arm.stop()
        result.update(failure_code=exc.code, reason=str(exc))
    finally:
        # SimWorld has add_step_hook but no public counterpart. Remove only our own monitor.
        sim._step_hooks.remove(monitor)
    m.update(max_unexpected_mm=contacts.peak * 1000,
             unexpected_contacts_mm={pair: depth * 1000 for pair, depth in contacts.unexpected.items()})
    return result
