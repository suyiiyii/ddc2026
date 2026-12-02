"""Run fixed-seed PiPER-X tool grasp trials in MuJoCo. Never opens a hardware backend."""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from ddc import kinematics, poses, robot
from ddc.drawers import (
    OVER_DRAWER_CLEARANCE, SIM_CLOSED_MAX, SIM_OPEN_MIN_RATIO, SIM_OPEN_OVERRUN_MAX, DrawerBox, play_keys,
)
from ddc.geometry import invert, make_transform, top_down_rotation
from ddc.sim.drawer_plan import OPEN_W, Planner
from ddc.sim.grasp_tools import TOOLS, Grasp, add_tool
from ddc.sim.scene import SceneConfig, SimObject, build_spec
from ddc.sim.tab_vision import locate_fin
from ddc.sim.world import SimWorld
from ddc.skills import FINGERTIP_BELOW_TCP, Workspace
from drawer_physics_check import CUBE_SIDE, HANDOVER_XY_MAX, _opening_phases, _trace_motion

DRAWER = "r1c1"
CUBE_CONTROL = "cube_control"
CUBE_NAME = "SU-119 30 mm 方块对照"
BOX = DrawerBox()
OPEN_MIN = BOX.max_pull * SIM_OPEN_MIN_RATIO
OPEN_MAX = BOX.max_pull + SIM_OPEN_OVERRUN_MAX
WIDTH_LIMIT = .080
FORCE_LIMIT = 10.0
COLLISION_LIMIT = .001
LIFT_MIN = .050
HOLD_SECONDS = 2.0
SEED = 121
TRIAL_COUNT = 5
READY = robot.READY_JOINTS
HANDOVER = np.array(poses.SIM_DEFAULTS["hand_over"])
INV_TCP = invert(robot.T_FLANGE_TCP)
WORKSPACE = Workspace()
GEOM = mj.mjtGeom
BAD_WARNINGS = (mj.mjtWarning.mjWARN_BADQPOS, mj.mjtWarning.mjWARN_BADQVEL, mj.mjtWarning.mjWARN_BADQACC)


class TrialFailure(Exception):
    def __init__(self, code, reason):
        super().__init__(reason)
        self.code = code


def disturbances():
    return np.random.default_rng(SEED).uniform((-10, -10, -15), (10, 10, 15), (TRIAL_COUNT, 3))


def create_world(key, scenario, jitter):
    drawer = scenario == "drawer"
    floor = BOX.floor_z(1) if drawer else 0.
    offset_x = .052 if key in {"solder_spool", "red_tape"} else BOX.drawer_d / 2
    center = (BOX.x_front + offset_x, BOX.center_y(1)) if drawer else (.29, -.05)
    if key == CUBE_CONTROL:
        if not drawer or np.any(jitter):
            raise ValueError("the SU-119 control requires the nominal r1c1 drawer with zero disturbance")
        # SU-119 defines placement by its first feasible taught pick. Import
        # only the placement: run_trial plans and executes its own pick.
        reference = Planner(BOX, tab_offsets={DRAWER: (0., 0.)})
        try:
            keys, why = reference.plan_pick(DRAWER, obj_w=CUBE_SIDE, obj_h=CUBE_SIDE)
            if keys is None:
                raise RuntimeError(f"SU-119 reference placement unavailable: {why}")
            x, y, floor = reference.pick_spot[DRAWER]
            center = (x + BOX.max_pull, y)
        finally:
            reference.world.close()
    nominal_yaw = .60 if drawer and key == "needle_nose_pliers" else 0.
    xy = np.array(center) + jitter[:2] / 1000
    yaw = nominal_yaw + math.radians(jitter[2])
    cube_geom = "payload_cube"
    objects = ([SimObject(cube_geom, "box", (CUBE_SIDE / 2,) * 3, (.85, .15, .15, 1.), tuple(xy), z=floor)]
               if key == CUBE_CONTROL else [])
    cfg = SceneConfig(objects=objects, wrist_camera_geom=True, drawer_box=BOX if drawer else None,
                      tab_offsets={DRAWER: (0., 0.)} if drawer else {})
    spec = build_spec(cfg)
    grips = ([Grasp(cube_geom, CUBE_SIDE, axis) for axis in (math.pi / 2, 0.)]
             if key == CUBE_CONTROL else add_tool(spec, key, xy, floor, yaw, drawer=drawer))
    world = SimWorld(cfg, spec=spec, gripper_width=OPEN_W if drawer else WIDTH_LIMIT)
    return world, grips, floor, [*xy, yaw]


class Payload:
    def __init__(self, model):
        self.geoms = np.array([
            i for i in range(model.ngeom) if model.geom(i).name.startswith("payload_")
        ])
        if not len(self.geoms):
            raise ValueError("empty payload")
        kinds = model.geom_type[self.geoms]
        self.box = kinds == GEOM.mjGEOM_BOX
        self.cylinder = kinds == GEOM.mjGEOM_CYLINDER
        self.capsule = kinds == GEOM.mjGEOM_CAPSULE
        if not np.all(self.box | self.cylinder | self.capsule):
            raise ValueError("unsupported payload contact geometry")
        self.size = model.geom_size[self.geoms].copy()
        self.bodies = np.unique(model.geom_bodyid[self.geoms])
        self.masses = model.body_mass[self.bodies].copy()

    def bounds(self, data, axes=slice(None)):
        centers = data.geom_xpos[self.geoms, axes]
        rotation = data.geom_xmat[self.geoms].reshape(-1, 3, 3)[:, axes, :]
        r = np.empty_like(centers)
        box = self.box
        cyl = self.cylinder
        cap = self.capsule
        axis = np.abs(rotation[..., 2])
        r[box] = np.einsum("ijk,ik->ij", np.abs(rotation[box]), self.size[box])
        r[cyl] = axis[cyl] * self.size[cyl, 1, None] + np.sqrt(np.maximum(0, 1 - axis[cyl] ** 2)) * self.size[cyl, 0, None]
        r[cap] = axis[cap] * self.size[cap, 1, None] + self.size[cap, 0, None]
        return np.min(centers - r, axis=0), np.max(centers + r, axis=0)

    def lowest_z(self, data):
        return float(self.bounds(data, slice(2, 3))[0][0])

    def center(self, data):
        return np.average(data.xipos[self.bodies], weights=self.masses, axis=0)


def drawer_fit(bounds):
    lo, hi = bounds
    y = BOX.center_y(1)
    lower = (BOX.x_front + BOX.wall, y - BOX.drawer_w / 2 + BOX.wall, BOX.floor_z(1))
    upper = (BOX.x_front + BOX.drawer_d - BOX.wall, y + BOX.drawer_w / 2 - BOX.wall, BOX.top_z(1))
    return np.minimum(lo - lower, upper - hi)


class CollisionCheck:
    """Actual contacts in replay; scratch joint interpolation for the prospective arm path."""

    def __init__(self, world, payload, floor_name):
        self.world = world
        self.payload = set(payload.geoms)
        model = world.model
        self.names = [model.geom(i).name or model.body(model.geom_bodyid[i]).name for i in range(model.ngeom)]
        bodies = {model.body(f"link{i}").id for i in range(1, 7)}
        self.fingers = {model.body(f"gripper_link{i}").id for i in (1, 2)}
        self.arm = {i for i in range(model.ngeom) if model.geom_bodyid[i] in bodies | self.fingers}
        self.finger_geoms = {i for i in self.arm if model.geom_bodyid[i] in self.fingers}
        self.relevant = np.zeros(model.ngeom, dtype=bool)
        self.relevant[list(self.arm | self.payload)] = True
        self.floor = model.geom(floor_name).id
        self.max_unexpected = 0.
        self.unexpected = {}
        self.finger_contacts = set()
        self.scratch = mj.MjData(model)

    def pairs(self, data, *, allow_payload=False, allow_surface=None, resting=True, released=False, planning=False):
        contacts = set()
        if data.ncon <= 16:
            pairs = ((int(c.geom1), int(c.geom2), float(c.dist)) for c in data.contact[:data.ncon])
        else:
            geom, dist = data.contact.geom, data.contact.dist
            mask = (dist <= 0) & np.any(self.relevant[geom], axis=1)
            pairs = ((int(a), int(b), float(d)) for (a, b), d in zip(geom[mask], dist[mask]))
        for a, b, dist in pairs:
            if dist > 0:
                continue
            if a in self.arm or b in self.arm:
                arm, other = (a, b) if a in self.arm else (b, a)
                if other in self.payload:
                    if planning and allow_payload == "carried":
                        continue  # original payload pose is not where a carried tool would be
                    if arm in self.finger_geoms and allow_payload:
                        contacts.add(arm)
                        continue
                if arm in self.finger_geoms and self.names[other] == allow_surface:
                    continue
            elif (a in self.payload) != (b in self.payload):
                other = b if a in self.payload else a
                if (resting and other == self.floor) or (released and self.names[other] == "table"):
                    continue
            else:
                continue
            yield a, b, -dist
        if not planning:
            self.finger_contacts = contacts

    def observe(self, phase):
        permit_payload = phase in {"pinch", "lift", "extract", "hold", "handover", "deliver"}
        surface = "r1c1_tab_fin" if phase in {"approach", "engage", "pull", "release"} else (
            "r1c1_front" if phase == "close" else None)
        for a, b, depth in self.pairs(self.world.data, allow_payload=permit_payload, allow_surface=surface,
                                      resting=phase not in {"extract", "hold", "handover", "deliver", "retreat", "close"},
                                      released=phase in {"deliver", "retreat", "close", "close_end"}):
            pair = f"{phase}: {self.names[a]} / {self.names[b]}"
            self.max_unexpected = max(self.max_unexpected, depth)
            if depth >= COLLISION_LIMIT:
                self.unexpected[pair] = max(depth, self.unexpected.get(pair, 0.))

    def check_path(self, path, *, carried=False, released=False):
        arm, d = self.world.arm, self.scratch
        d.qpos[:] = self.world.data.qpos
        for (a, aw), (b, bw) in zip(path, path[1:]):
            n = max(5, math.ceil(np.max(np.abs(b - a)) / .05), math.ceil(abs(bw - aw) / .002))
            for t in np.linspace(0, 1, n + 1):
                w = aw + t * (bw - aw)
                d.qpos[arm._qadr] = a + (b - a) * t
                d.qpos[arm._finger_q], d.qpos[arm._finger_mirror_q] = w / 2, -w / 2
                mj.mj_fwdPosition(self.world.model, d)
                for i, j, depth in self.pairs(d, planning=True, allow_payload="carried" if carried else False,
                                              resting=not released, released=released):
                    if depth >= COLLISION_LIMIT:
                        return f"{self.names[i]} / {self.names[j]}（{depth * 1000:.2f} mm）"
        return ""


def opening_plan():
    planner = Planner(BOX, tab_offsets={DRAWER: (0., 0.)})
    try:
        camera = planner.world.cameras["overhead"]
        measured = locate_fin(camera.read(), camera.true_pose(), BOX, DRAWER)
        if measured is None:
            raise RuntimeError("SU-119：RGB-D 未识别 r1c1 紫色拉片")
        truth = planner.world.data.geom("r1c1_tab_fin").xpos
        target = measured.copy()
        target[2] = max(target[2], BOX.bottom_z(1) + .021)
        if target[2] - measured[2] > .006:
            raise RuntimeError("SU-119：拉片太低")
        plan = planner.plan_drawer(DRAWER, 35, 0., depth=.5, z_bias=0., hook_lift=0., push=True, tab_target=target)
        if not plan.ok:
            raise RuntimeError(f"SU-119：开程规划失败：{plan.stage} {plan.reason}")
        return plan, dict(target_xyz_mm=(target * 1000).tolist(), yz_error_mm=((measured - truth)[1:] * 1000).tolist())
    finally:
        planner.world.close()


def close_drawer(world, result, motion_report, command):
    slide = world.model.joint("drawer_r1c1").qposadr[0]
    pulled = float(world.data.qpos[slide])
    result.update(close_verified=False, close_start_mm=pulled * 1000)
    if pulled > OPEN_MAX:
        raise TrialFailure("close", "超过推关允许的起始拉距")
    push = Planner(BOX, world=world, after_handover=True).plan_push(DRAWER, max(0., pulled))
    if not push.ok:
        raise TrialFailure("close", f"交接后推关预检失败：{push.reason}")
    ok = play_keys(world.arm, push.close_keys.round(5))
    residual = abs(float(world.data.qpos[slide]))
    result["closed_mm"] = residual * 1000
    command(ok, "close", "推关回放未完成")
    surfaces = motion_report["contacts"].get("close", {})
    safe = (any(pair.endswith(" -> r1c1_front") for pair in surfaces)
            and not any(" -> r1c1_tab_" in pair or pair.endswith(" -> r1c1_handle") for pair in surfaces)
            and motion_report["label_clearance_mm"] > 0)
    result["close_verified"] = residual <= SIM_CLOSED_MAX and safe
    if not result["close_verified"]:
        raise TrialFailure("close", f"推关余量 {residual * 1000:.2f} mm（门槛 2 mm）或推关接触不合格")


def handover_path(checker, start, width):
    for route in ((start, HANDOVER), (start, READY, HANDOVER)):
        blocked = checker.check_path([(q, width) for q in route], carried=True)
        if not blocked:
            return route[1:], ""
    return None, blocked


def grip_plan(world, checker, grips, floor, drawer, spool_table_grip):
    """The settled sim pose isolates pinch mechanics from tool detection error."""
    arm, data = world.arm, world.data
    current = arm.joint_angles()
    current_w = arm.gripper_width()
    last_blocked = ""
    width_ok = reach_ok = False
    unlocked = []
    for g in grips:
        geom = data.geom(g.geom)
        local = geom.xmat.reshape(3, 3)
        tip = geom.xpos + local @ g.offset
        unlocked.append((g, tip, math.atan2(local[1, 0], local[0, 0]) + g.yaw_offset))
    if drawer:
        unlocked.sort(key=lambda pair: pair[1][0])  # frontmost valid grip first
    for g, point, angle in unlocked:
        if g.width > WIDTH_LIMIT:
            continue
        width_ok = True
        pre_width = min(g.width + (.012 if drawer else .024), WIDTH_LIMIT)
        pen = g.geom == "payload_pen"
        if pen and not drawer:
            pre_width = .060  # allow lateral roll during the final approach, before jaw closure
        spool = g.geom.startswith("payload_solder_spool_")
        tilts = ((t, direction) for direction in (0, -30, 30) for t in (15, 30, 0, 45)
                 if direction == 0 or t != 0) if drawer else ((0, 0), (15, 0))
        if spool and not drawer:
            # Match the drawer's opposing pads across Y when leaning over the flange.
            if spool_table_grip == "tilted" and g.yaw_offset == 0:
                continue
            tilts = ((30, 0),) if spool_table_grip == "tilted" else ((0, 0),)
        for tilt, direction in tilts:
            pitch = Rotation.from_euler("z", direction, degrees=True).as_matrix()
            pitch = pitch @ Rotation.from_euler("y", -tilt, degrees=True).as_matrix() @ pitch.T
            for yaw in (angle, angle + math.pi):
                orient = pitch @ top_down_rotation(yaw)
                tip = point.copy()
                if spool and not drawer and spool_table_grip == "diameter":
                    tip[2] = floor + .008  # both pads span the OD rather than touching only the top edge
                elif not pen and int(world.model.geom(g.geom).type[0]) == GEOM.mjGEOM_CYLINDER:
                    tip[2] -= .003
                tip[2] = max(floor + .001, tip[2])
                tcp = tip - orient[:, 2] * FINGERTIP_BELOW_TCP
                high_z = (BOX.top_z(1) + OVER_DRAWER_CLEARANCE + FINGERTIP_BELOW_TCP) if drawer else WORKSPACE.transit_z
                if drawer and spool:
                    # Clear the rim with the carried lower flange, not just the empty fingertips.
                    high_z += .012
                high = tcp.copy()
                high[2] = max(high_z, tcp[2] + .075)
                outside = high.copy()
                hold = high.copy()
                if drawer:
                    high[2] = outside[2] = high_z
                    outside[0] = min(high[0] - .055, BOX.x_front - BOX.max_pull - .025)
                    hold[0] = outside[0]
                    hold[2] = max(.120, tcp[2] + .075)
                mid = tcp.copy()
                mid[2] += .030
                if not all(WORKSPACE.contains_xy(p) and p[2] >= WORKSPACE.min_z for p in (tcp, mid, high, outside, hold)):
                    continue

                def ik(xyz, seed):
                    return kinematics.dls(arm.fk, make_transform(orient, xyz) @ INV_TCP, seed, iters=70)

                q_high = ik(high, READY)
                q_mid = None if q_high is None else ik(mid, q_high)
                q_low = None if q_mid is None else ik(tcp, q_mid)
                if q_low is None or np.max(np.abs(q_mid - q_low)) > .8:
                    continue
                blocked = checker.check_path([(current, current_w), (current, pre_width), (q_high, pre_width),
                                              (q_mid, pre_width), (q_low, pre_width)])
                if not blocked:
                    extracting = ()
                    if drawer:
                        q_out = ik(outside, q_high)
                        q_hold = None if q_out is None else ik(hold, q_out)
                        if q_hold is None:
                            continue
                        extracting = (q_out, q_hold)
                    blocked = checker.check_path([(q, g.width) for q in (q_low, q_mid, q_high, *extracting)], carried=True)
                if not blocked:
                    _, blocked = handover_path(checker, extracting[-1] if extracting else q_high, g.width)
                reach_ok = True
                if not blocked:
                    return (q_high, q_mid, q_low, pre_width, extracting), {
                        "geom": g.geom, "target_xyz_mm": (1000 * tip).tolist(), "tilt_deg": tilt,
                        "lean_direction_deg": direction,
                        "jaw_yaw_deg": (math.degrees(yaw) + 180) % 360 - 180,
                        "pre_width_mm": 1000 * pre_width, "nominal_width_mm": 1000 * g.width,
                    }
                last_blocked = blocked
    if not width_ok:
        raise TrialFailure("width", "候选夹点均超过 80 mm")
    if reach_ok:
        raise TrialFailure("collision", f"下探或搬运预检碰撞：{last_blocked}")
    raise TrialFailure("reach", "工作区内没有连续逆解，未执行下探")


def follow_rolling_pen(world, checker, grip, origin, width, low, mid, high):
    """At the last hover, update the intercept once from the current simulated barrel velocity."""
    arm, data = world.arm, world.data
    geom = data.geom(grip["geom"])
    velocity = np.empty(6)
    mj.mj_objectVelocity(world.model, data, mj.mjtObj.mjOBJ_GEOM, geom.id, velocity, 0)
    current = arm.joint_angles()
    nominal = [arm.fk(q) @ robot.T_FLANGE_TCP for q in (low, mid, high)]
    horizon = .6

    def translated(pose, shift, seed):
        target = pose.copy()
        target[:2, 3] += shift
        if not WORKSPACE.contains_xy(target[:3, 3]) or target[2, 3] < WORKSPACE.min_z:
            raise TrialFailure("reach", "滚笔预测夹点超出工作区，拒绝下探")
        q = kinematics.dls(arm.fk, target @ INV_TCP, seed, iters=70)
        if q is None:
            raise TrialFailure("reach", "滚笔预测夹点无连续逆解")
        return q

    for _ in range(3):
        shift = geom.xpos[:2] - origin + velocity[3:5] * horizon
        low = translated(nominal[0], shift, current)
        # Same minimum segment time and speed as SimArm.move_j, plus settling/closure.
        duration = max(.3, float(np.max(np.abs(low - current))) / arm.max_joint_speed) + .2
        if abs(duration - horizon) < .02:
            break
        horizon = duration
    mid = translated(nominal[1], shift, low)
    high = translated(nominal[2], shift, mid)
    blocked = checker.check_path([(current, width), (low, width)]) or checker.check_path(
        [(q, grip["nominal_width_mm"] / 1000) for q in (low, mid, high)], carried=True)
    if blocked:
        raise TrialFailure("collision", f"滚笔跟随预检碰撞：{blocked}")
    grip["intercept_xy_mm"] = (np.asarray(grip["target_xyz_mm"][:2]) + 1000 * shift).tolist()
    return low, mid, high


def run_trial(key, scenario, n, jitter, opening, spool_table_grip="diameter"):
    world, grips, floor, initial_pose = create_world(key, scenario, jitter)
    result = {"tool": key, "tool_name": CUBE_NAME if key == CUBE_CONTROL else TOOLS[key].name,
              "scenario": scenario, "trial": n, "success": False,
              "disturbance_mm_deg": jitter.tolist(), "initial_xy_m_yaw_rad": initial_pose, "failure_code": None}
    records = []
    try:
        arm, data, model = world.arm, world.data, world.model
        payload = Payload(model)
        drawer = scenario == "drawer"
        check = CollisionCheck(world, payload, "r1c1_floor" if drawer else "table")
        phase = "initial"
        open_phase = None
        lift_reference = None
        hold_start = None
        max_lift = hold_s = max_force = max_width = 0.
        peak_pull = 0.
        slide = model.joint("drawer_r1c1").qposadr[0] if drawer else None
        trace = None
        from tool_grasp_trace import GraspTrace, TRACED_TOOLS
        diagnostic = GraspTrace(world, key, payload, slide) if key in TRACED_TOOLS else None

        def record(label):
            if not records or records[-1][:2] != (world.time, label):
                records.append((world.time, label, data.qpos.copy()))

        def observe():
            nonlocal max_lift, hold_start, hold_s, max_force, max_width, peak_pull
            active = open_phase() if phase == "open" else phase
            if not records or active != records[-1][1] or world.time - records[-1][0] >= .065:
                record(active)
            check.observe(active)
            if diagnostic is not None:
                diagnostic.observe(active)
            max_force = max(max_force, abs(float(data.actuator_force[arm._grip_act])))
            max_width = max(max_width, float(data.ctrl[arm._grip_act]) * 2)
            if trace is not None and phase in {"open", "close"}:
                trace(active)
                if phase == "open":
                    peak_pull = max(peak_pull, float(data.qpos[slide]))
            if lift_reference is not None and active in {"lift", "extract", "hold", "handover"}:
                lift = payload.lowest_z(data) - lift_reference
                max_lift = max(max_lift, lift)
                if active == "hold":
                    if lift >= LIFT_MIN:
                        if hold_start is None:
                            hold_start = world.time - model.opt.timestep
                        hold_s = max(hold_s, world.time - hold_start)
                    else:
                        hold_start = None
            if any(data.warning[w].number for w in BAD_WARNINGS):
                raise TrialFailure("unstable", "MuJoCo 报数值不稳定；未换摩擦或接触参数")
            if check.unexpected or max_force > FORCE_LIMIT + 1e-9 or max_width > WIDTH_LIMIT:
                arm.stop()

        def guard():
            if not np.isfinite(data.qpos).all() or any(data.warning[w].number for w in BAD_WARNINGS):
                raise TrialFailure("unstable", "MuJoCo 报数值不稳定；未换摩擦或接触参数")
            if check.unexpected:
                pair, depth = max(check.unexpected.items(), key=lambda event: event[1])
                raise TrialFailure("collision", f"非预期碰撞 {pair}，穿入 {1000 * depth:.2f} mm")
            if max_force > FORCE_LIMIT + 1e-9:
                raise TrialFailure("grasp", "夹持执行器超过 10 N")
            if max_width > WIDTH_LIMIT:
                raise TrialFailure("width", "夹爪指令超过 80 mm")

        def command(ok, code, reason):
            guard()
            if not ok:
                raise TrialFailure(code, reason)

        def jaws(width):
            if not 0 <= width <= WIDTH_LIMIT:
                raise TrialFailure("width", "拒绝超过 80 mm 的夹爪指令")
            command(arm.set_gripper(width), "grasp", "夹爪未到位")

        def move(q, code="reach"):
            command(arm.move_j(q), code, "关节回放未到位")

        record(phase)
        try:
            bounds = payload.bounds(data)
            result["initial_aabb_mm"] = (1000 * np.stack(bounds)).tolist()
            if drawer:
                clearance = drawer_fit(bounds)
                result["placement_clearance_xyz_mm"] = (1000 * clearance).tolist()
                if min(clearance[:2]) < -1e-9 or clearance[2] < -.0002:
                    raise TrialFailure("fit", f"本次平放超出 146×104×38 mm 内腔；X/Y/Z 最小余量 "
                                       f"{', '.join(f'{x * 1000:.1f}' for x in clearance)} mm")
            world.add_step_hook(observe)
            phase = "settle"
            world.settle(.3)
            guard()
            if drawer:
                motion_report, trace = _trace_motion(world, DRAWER, None)
                open_phase = _opening_phases(world, opening)
                phase = "open"
                command(play_keys(arm, opening.open_keys.round(5)), "open", "SU-119 拉片开程未完成")
                pulled = float(data.qpos[slide])
                result.update(pulled_mm=1000 * pulled, peak_pull_mm=1000 * peak_pull,
                              open_label_clearance_mm=motion_report["label_clearance_mm"])
                phase = "open_end"
                record(phase)
                if not (OPEN_MIN <= pulled <= OPEN_MAX and peak_pull <= OPEN_MAX and
                        motion_report["label_clearance_mm"] > 0 and min(motion_report["tab_clearance_mm"].values()) > 0):
                    raise TrialFailure("open", f"SU-119 拉片开程不合格：{pulled * 1000:.2f} mm（需 90–102 mm）或净空失败")
            lift_reference = payload.lowest_z(data)
            (high, mid, low, width, extracting), result["grasp"] = grip_plan(world, check, grips, floor, drawer, spool_table_grip)
            track = key == "pen" and not drawer
            if track:
                barrel_xy = data.geom(result["grasp"]["geom"]).xpos[:2].copy()
            phase = "pregrasp"
            jaws(width)
            move(high)
            phase = "descend"
            move(mid)
            if track:
                low, mid, high = follow_rolling_pen(world, check, result["grasp"], barrel_xy, width, low, mid, high)
            move(low)
            phase = "pinch"
            jaws(0.)
            world.settle(.15)
            guard()
            result["held_width_mm"] = 1000 * arm.gripper_width()
            result["pinch_finger_contacts"] = len(check.finger_contacts)
            if len(check.finger_contacts) < 2:
                raise TrialFailure("grasp", "闭合后未检测到双指夹持")
            phase = "lift"
            move(mid, "grasp")
            move(high, "grasp")
            if extracting:
                phase = "extract"
                for q in extracting:
                    move(q, "grasp")
            phase = "hold"
            world.settle(HOLD_SECONDS)
            guard()
            if hold_s + 1e-8 < HOLD_SECONDS or len(check.finger_contacts) < 2:
                raise TrialFailure("slip", "未将整件工具抬高 50 mm 并连续保持 2 s")
            phase = "handover"
            route, blocked = handover_path(check, arm.joint_angles(), arm.gripper_width())
            if route is None:
                raise TrialFailure("collision", f"交接预检碰撞：{blocked}")
            result["handover_waypoints"] = len(route)
            for q in route:
                move(q, "handover")
            if payload.lowest_z(data) - lift_reference < LIFT_MIN or len(check.finger_contacts) < 2:
                raise TrialFailure("slip", "到交接位前已滑落")
            target = (arm.fk(HANDOVER) @ robot.T_FLANGE_TCP)[:2, 3]
            phase = "deliver"
            jaws(WIDTH_LIMIT)
            world.settle(.8)
            guard()
            error = float(np.linalg.norm(payload.center(data)[:2] - target))
            result["handover_error_mm"] = error * 1000
            if check.finger_contacts:
                raise TrialFailure("handover", "到达交接点，但打开后仍接触夹指")
            if error > HANDOVER_XY_MAX:
                raise TrialFailure("handover", f"交接释放后整件质心 XY 偏差 {error * 1000:.2f} mm 超过 50 mm")
            phase = "retreat"
            blocked = check.check_path([(arm.joint_angles(), WIDTH_LIMIT), (READY, WIDTH_LIMIT)], released=True)
            if blocked:
                raise TrialFailure("collision", f"交接撤离预检碰撞：{blocked}")
            move(READY, "handover")
            result["handover_verified"] = True
            if drawer:
                phase = "close"
                close_drawer(world, result, motion_report, command)
                record("close_end")
            result.update(success=True, reason="抬离、保持和交接通过")
        except TrialFailure as exc:
            result.update(failure_code=exc.code, reason=str(exc))

        result.update(lift_mm=1000 * max_lift, hold_s=hold_s, max_force_n=max_force, max_command_width_mm=1000 * max_width,
                      max_unexpected_mm=1000 * check.max_unexpected,
                      unexpected_contacts_mm={k: 1000 * v for k, v in check.unexpected.items()})
        if diagnostic is not None:
            result["contact_trace"] = diagnostic.finish()
        record("finished" if result["success"] else "failure")
        return result, model, records
    finally:
        world.close()


def self_check():
    jitters = disturbances()
    assert jitters.shape == (5, 3) and np.all(np.abs(jitters) <= (10, 10, 15))
    assert np.unique(jitters, axis=0).shape[0] == 5
    for scenario in ("table", "drawer"):
        drawer = scenario == "drawer"
        cfg = SceneConfig(objects=[SimObject("reference_cube", "box", (.015,) * 3, (1, 0, 0, 1), (.3, 0.))],
                          drawer_box=BOX if drawer else None)
        base = build_spec(cfg).compile()
        ref = base.geom("reference_cube")
        for key, tool in TOOLS.items():
            world, grips, floor, _ = create_world(key, scenario, np.zeros(3))
            try:
                model, data = world.model, world.data
                obj = Payload(model)
                assert np.isclose(sum(obj.masses), tool.mass, rtol=.01), (scenario, key, sum(obj.masses), tool.mass)
                assert np.allclose(model.geom_friction[obj.geoms], ref.friction), key
                assert np.all(model.geom_condim[obj.geoms] == ref.condim), key
                assert np.allclose(model.geom_solref[obj.geoms], ref.solref), (scenario, key)
                assert abs(obj.lowest_z(data) - floor) < .002, (scenario, key, obj.lowest_z(data), floor)
                assert all(model.geom(grip.geom).id in obj.geoms for grip in grips)
                if key == "pen" and drawer:
                    assert np.min(drawer_fit(obj.bounds(data))) >= -1e-9, "nominal pen does not fit"
            finally:
                world.close()
    print("self-check: 14 compiled tool/scene combinations; mass, support height, grasp geoms and cube contacts match")


def verdict(count):
    return "能夹" if count >= 4 else "勉强" if count > 0 else "不行"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tool", action="append", choices=TOOLS, help="only run selected tools (repeatable)")
    parser.add_argument("--cube-control", action="store_true", help="run only the unjittered SU-119 r1c1 cube control")
    parser.add_argument("--scenario", choices=("table", "drawer"))
    parser.add_argument("--spool-table-grip", choices=("tilted", "diameter"), default="diameter")
    parser.add_argument("--trial", type=int, choices=range(1, TRIAL_COUNT + 1))
    parser.add_argument("--json", type=Path)
    parser.add_argument("--clips", type=Path, help="one real replay per tool/scenario for export_drawer_web.py tools")
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args(argv)
    if args.self_check:
        self_check()
        return 0
    if args.cube_control and (args.tool or args.trial not in (None, 1) or args.scenario == "table"):
        parser.error("--cube-control is a single nominal drawer trial, not a jittered tool group")
    scenarios = ("drawer",) if args.cube_control else (args.scenario,) if args.scenario else ("table", "drawer")
    opening, detection = opening_plan() if "drawer" in scenarios else (None, None)
    jitters = (np.zeros(3),) if args.cube_control else disturbances()
    report = {"seed": SEED, "mujoco": mj.__version__, "thresholds": {
        "lift_mm": 1000 * LIFT_MIN, "hold_s": HOLD_SECONDS, "handover_xy_mm": 1000 * HANDOVER_XY_MAX,
        "unexpected_penetration_mm": 1000 * COLLISION_LIMIT, "gripper_width_mm": 1000 * WIDTH_LIMIT,
        "force_n": FORCE_LIMIT, "open_min_mm": 1000 * OPEN_MIN, "open_max_mm": 1000 * OPEN_MAX,
        "close_max_mm": 1000 * SIM_CLOSED_MAX,
    }, "r1c1_tab_detection": detection, "tools": {key: asdict(tool) for key, tool in TOOLS.items()},
        "groups": [], "trials": []}
    if args.cube_control:
        report["seed"] = None
        report["tools"] = {CUBE_CONTROL: {"name": CUBE_NAME, "mass": SimObject.mass,
                                          "dimensions_mm": [CUBE_SIDE * 1000] * 3,
                                          "basis": "SU-119 nominal plan_pick placement, zero disturbance",
                                          "construction": "SU-119 free box from SceneConfig"}}
    clips = []
    if args.clips:
        from tool_grasp_web import capture_clip
    for key in ((CUBE_CONTROL,) if args.cube_control else dict.fromkeys(args.tool or TOOLS)):
        for scene in scenarios:
            group = []
            representative = None
            score = None
            for trial, jitter in enumerate(jitters, start=1):
                if args.trial and trial != args.trial:
                    continue
                result, model, records = run_trial(key, scene, trial, jitter, opening, args.spool_table_grip)
                print(f"{key:19} {scene:6} #{trial} {'PASS' if result['success'] else 'FAIL'}: {result['reason']}",
                      flush=True)
                group.append(result)
                candidate = (result["success"], result.get("handover_verified", False), "grasp" in result,
                             "pulled_mm" in result, result["lift_mm"], len(records))
                if args.clips and (score is None or candidate > score):
                    representative = (model, records, result)
                    score = candidate
            report["trials"].extend(group)
            successes = sum(row["success"] for row in group)
            report["groups"].append(dict(tool=key, scenario=scene, passes=successes, trials=len(group),
                                         verdict=verdict(successes) if len(group) == TRIAL_COUNT else None))
            if representative is not None:
                model, records, row = representative
                metrics = {name: row[name] for name in (
                    "lift_mm", "hold_s", "handover_error_mm", "max_unexpected_mm", "max_force_n",
                    "max_command_width_mm", "pulled_mm", "closed_mm",
                ) if name in row}
                clips.append(capture_clip(model, records, {**row, "metrics": metrics}))
    if args.json:
        args.json.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"report: {args.json}")
    if args.clips:
        args.clips.write_text(json.dumps(clips, ensure_ascii=False, separators=(",", ":"), allow_nan=False), encoding="utf-8")
        print(f"clips: {args.clips}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())