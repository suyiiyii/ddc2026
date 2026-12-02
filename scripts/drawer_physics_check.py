"""Replay drawer plans in MuJoCo (never on hardware).

Default: require open, physical pickup, handover and close for all three row-1 drawers.
Rows 2+ are optional and do not affect the exit status; --bonus-r2c3 runs the full right-hand cycle.

    uv run python scripts/drawer_physics_check.py --json /tmp/drawer-report.json
    uv run python scripts/drawer_physics_check.py r1c1 --trace-grasp --json /tmp/drawer-r1c1.json
    uv run python scripts/drawer_physics_check.py r2c3
    uv run python scripts/drawer_physics_check.py --bonus-r2c3
    uv run python scripts/drawer_physics_check.py r3c1 r4c1
"""
from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np

from ddc import poses, robot
from ddc.drawers import (
    READY_TOLERANCE,
    SIM_CLOSED_MAX, SIM_OPEN_MIN_RATIO, SIM_OPEN_OVERRUN_MAX, DrawerBox, DrawerSkills, Inventory, play_keys,
)
from ddc.perception import ColorDetector
from ddc.sim.drawer_plan import OPEN_W, Planner, pinch_rotation
from ddc.sim.scene import SceneConfig, SimObject
from ddc.sim.tab_vision import locate_fin
from ddc.sim.world import SimWorld
from ddc.skills import FINGERTIP_BELOW_TCP, Skills

CUBE_SIDE = 0.030
PICK_TIP_MAX = 0.040
HANDOVER_XY_MAX = 0.050
ITEM = "红色方块"
BODY = "red_block"
CUBES = {
    "r1c1": (ITEM, BODY, (.85, .15, .15, 1.0)),
    "r1c2": ("蓝色方块", "blue_block", (.15, .35, .90, 1.0)),
    "r1c3": ("黄色方块", "yellow_block", (.95, .80, .10, 1.0)),
}
BOTTOM = tuple(CUBES)
TAB_OPENING = {"pitch": 35, "yaw": 0., "depth": .5, "z_bias": 0., "hook_lift": 0.}
TAB_OPEN_PITCH = {"r1c1": 35, "r1c2": 45, "r1c3": 35}
BONUS_DRAWER = "r2c3"
BONUS_OPEN_PITCH = 30
BONUS_PICK_PITCH = 70
BONUS_PICK_BACK = 0.060  # cube centre this far toward the arm from the cabinet face when nominally open
BONUS_PICK_RETREAT = 0.105  # withdraw on the tool axis before moving back to ready
BONUS_CLEAR_X = 0.235  # move toward the base while the cube is still high
BONUS_CLEAR_Z = 0.210


def _bonus_pick(pl: Planner, did: str) -> tuple[np.ndarray | None, str]:
    b = pl.box
    row, col = b.parse(did)
    spot = np.array([b.x_front - BONUS_PICK_BACK, b.center_y(col), b.floor_z(row)])
    rotation = pinch_rotation(BONUS_PICK_PITCH)
    axis = rotation[:, 2]
    grasp = spot + (0, 0, CUBE_SIDE / 2) - 0.012 * axis
    ready = robot.READY_JOINTS
    q_grasp = pl.ik(rotation, grasp, ready)
    q_retreat = None if q_grasp is None else pl.ik(rotation, grasp - BONUS_PICK_RETREAT * axis, q_grasp, 2.0)
    q_clear = None if q_retreat is None else pl.ik(rotation, (BONUS_CLEAR_X, spot[1], BONUS_CLEAR_Z), q_retreat, 2.0)
    if q_clear is None:
        return None, "inclined approach, grasp or front-wall clearance waypoint has no IK solution"
    width = CUBE_SIDE + 0.019
    keys = [(ready, width), (q_retreat, width), (q_grasp, width),
            (q_grasp, 0.0), (q_retreat, 0.0), (q_clear, 0.0), (ready, 0.0)]
    pull = b.max_pull
    hit = pl.check_path([(q, w, pull) for q, w in keys], did)
    if not hit:
        hit = pl.check_path([(q, CUBE_SIDE, pull) for q in (q_grasp, q_retreat, q_clear, ready)], did)
    if hit:
        return None, hit
    pl.pick_spot[did] = spot
    return np.array([[*q, w] for q, w in keys]), ""


def _trace_motion(world: SimWorld, did: str, body_name: str | None) -> tuple[dict, Callable[[str], None]]:
    """Trace real contacts and slide position for the whole open/push, not just the first key."""
    arm, model, data = world.arm, world.model, world.data
    drawer_q = model.joint(f"drawer_{did}").qposadr[0]
    fingers = {model.body(f"gripper_link{i}").id for i in (1, 2)}
    arm_bodies = fingers | {model.body(f"link{i}").id for i in range(1, 7)}
    tab = did in world.cfg.tab_offsets
    handle, panel = f"{did}_tab_fin" if tab else f"{did}_handle", f"{did}_front"
    names = [model.geom(i).name or model.body(model.geom_bodyid[i]).name for i in range(model.ngeom)]
    report = {"columns": ["time_s", "phase", "drawer_mm", "flange_x_mm", "width_mm", "handle_fingers"],
              "samples": [], "contacts": {}, "unexpected_contacts": {}, "opening_closing_force_n": 0.0,
              "peak_pull_mm": 0.0}
    label_clearance = float("inf")
    label = model.geom(f"{did}_label").id
    finger_geoms = [g for g in range(model.ngeom) if model.geom_bodyid[g] in fingers]
    steps = 0
    previous = None
    force = np.zeros(6) if tab else None
    if tab:
        report["peak_tab_outward_force_n"] = 0.0
        tab_geoms = [model.geom(f"{did}_tab_{p}").id for p in ("base", "shelf", "fin")]
        original = model.geom(f"{did}_handle").id
        upper_name = f"r2c{world.cfg.drawer_box.parse(did)[1]}"
        upper = model.body(f"drawer_{upper_name}")
        # The slider only translates in X: this vertical separation is a lower bound
        # at every opening, even though drawer-vs-drawer contacts are masked out.
        def z_extent(g):
            return float(np.abs(data.geom_xmat[g].reshape(3, 3)[2]) @ model.geom_size[g])

        upper_bottom = min(data.geom_xpos[g, 2] - z_extent(g)
                           for g in range(upper.geomadr[0], upper.geomadr[0] + upper.geomnum[0]))
        tab_top = max(data.geom_xpos[g, 2] + z_extent(g) for g in tab_geoms)
        report["tab_clearance_mm"] = {
            f"{upper_name}_vertical_gap": (upper_bottom - tab_top) * 1000,
            "original_handle": 1000 * min(mujoco.mj_geomDistance(model, data, g, original, 0.10, None)
                                          for g in tab_geoms),
            "label": 1000 * min(mujoco.mj_geomDistance(model, data, g, label, 0.10, None) for g in tab_geoms),
        }

    cube = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, body_name) if body_name is not None else -1
    watch_retreat = tab and cube >= 0
    if watch_retreat:
        wrist = model.geom("wrist_camera_body").id
        upper_geoms = [g for g in range(model.ngeom)
                       if model.body(model.geom_bodyid[g]).name.startswith("drawer_r2c")]
        targets = {"cube": [cube], "handle": [original], "upper_row": upper_geoms}
        clearances = report["wrist_retreat_clearance"] = {}
    allowed_surfaces = {"pick": body_name, "handover": body_name, "close": panel, "retreat": None,
                        "manual_close": None}

    def observe(phase):
        nonlocal steps, previous, label_clearance
        if phase in ("pick", "handover") and not watch_retreat:
            return
        if watch_retreat and phase == "retreat":
            for name, geoms in targets.items():
                gap = 1000 * min(mujoco.mj_geomDistance(model, data, wrist, g, .60, None) for g in geoms)
                if name not in clearances or gap < clearances[name]["mm"]:
                    clearances[name] = {"mm": gap, "time_s": world.time}
        if phase not in ("pick", "handover", "retreat", "close", "manual_close"):
            report["peak_pull_mm"] = max(report["peak_pull_mm"], float(data.qpos[drawer_q]) * 1000)
        width = float(data.qpos[arm._finger_q] - data.qpos[arm._finger_mirror_q]) * 1000
        grasping = set()
        contacts = report["contacts"].setdefault(phase, {})
        outward = 0.0
        for contact_id, c in enumerate(data.contact[:data.ncon]):
            g1, g2 = map(int, c.geom)
            b1, b2 = model.geom_bodyid[[g1, g2]]
            if c.dist > 0 or (b1 in arm_bodies) == (b2 in arm_bodies):
                continue
            finger, other, body, sign = (g1, g2, b1, 1) if b1 in arm_bodies else (g2, g1, b2, -1)
            pair = f"{names[finger]} -> {names[other]}"
            depth = -float(c.dist) * 1000
            normal = (sign * c.frame[:3]).round(5).tolist()
            if body in fingers and names[other] == handle:
                grasping.add(names[finger])
                if tab and phase == "pull":
                    mujoco.mj_contactForce(model, data, contact_id, force)
                    outward -= sign * float(force[:3] @ c.frame[::3])
            allowed = body in fingers and names[other] == allowed_surfaces.get(phase, handle)
            if not allowed:
                unexpected = report["unexpected_contacts"]
                key = f"{phase}: {pair}"
                unexpected[key] = max(unexpected.get(key, 0.0), depth)
            if pair not in contacts or depth > contacts[pair]["penetration_mm"]:
                contacts[pair] = {"penetration_mm": depth, "normal_arm_to_surface_xyz": normal,
                                  "position_mm": (1000 * c.pos).round(3).tolist()}
            if body in fingers and names[other] in (handle, panel):
                surface = report.setdefault("first_surface_contact", {})
                surface.setdefault(f"{phase}: {pair}", (1000 * c.pos).round(3).tolist())
                if names[other] == handle and normal[0] < -0.05 and normal[2] > 0.2:
                    support = report.setdefault("outward_underside_contact", {})
                    row = support.setdefault(phase, {"finger": names[finger], "samples": 0, "first_mm": None})
                    row["samples"] += 1
                    if row["first_mm"] is None:
                        row["first_mm"] = round(float(data.qpos[drawer_q]) * 1000, 4)
        if tab and phase == "pull":
            report["peak_tab_outward_force_n"] = max(report["peak_tab_outward_force_n"], outward)
        if phase != "close":
            report["opening_closing_force_n"] = max(report["opening_closing_force_n"],
                                                    -float(data.actuator_force[arm._grip_act]))
        if label >= 0:
            for g in finger_geoms:
                label_clearance = min(label_clearance, mujoco.mj_geomDistance(model, data, g, label, 0.06, None))
            report["label_clearance_mm"] = label_clearance * 1000
        signature = (phase, sorted(grasping))
        if steps % 20 == 0 or signature != previous:
            report["samples"].append([round(world.time, 3), phase, round(float(data.qpos[drawer_q]) * 1000, 4),
                                      round(float(data.site_xpos[arm._flange, 0]) * 1000, 3),
                                      round(width, 4), signature[1]])
        steps += 1
        previous = signature

    return report, observe


def _opening_phases(world, plan):
    """Map the actual servo target to the planned approach/lift/pull boundaries in order."""
    keys = plan.open_keys.round(5)
    engage = plan.engage_index
    entry, loaded = keys[engage - 1:engage + 1, :6]
    last = keys[plan.pull_end_index, :6]
    grip = keys[engage, 6] / 2
    state = 0
    names = ("approach", "engage", "pull", "release")
    reached_load = reached_last = False

    def current():
        nonlocal state, reached_load, reached_last
        target = world.data.ctrl[world.arm._act]
        width = world.data.ctrl[world.arm._grip_act]
        if state == 0 and np.max(np.abs(target - entry)) < 1e-9:
            state = 1
        if state == 1:
            at_load = np.max(np.abs(target - loaded)) < 1e-9
            if reached_load and not at_load:
                state = 2
            reached_load |= at_load and width == grip
        if state == 2:
            at_last = np.max(np.abs(target - last)) < 1e-9
            if reached_last and (not at_last or width != grip):
                state = 3
            reached_last |= at_last
        return names[state]

    return current


def add_r1c1_opening_options(parser):
    parser.add_argument("--opening", choices=("hook", "pinch", "tab"), default=None,
                        help="r1c1 only: shallow hook (default), handle pinch, or removable tab")
    parser.add_argument("--pitch-deg", type=float)
    parser.add_argument("--depth", type=float, help="fingertip reference fraction along the selected grip surface")
    parser.add_argument("--z-bias-mm", type=float)
    parser.add_argument("--hook-lift-mm", type=float)
    parser.add_argument("--force-n", type=float, help="limit closing force for the opening motion")
    parser.add_argument("--tab-y-mm", type=float, default=0, help="lateral tab placement error; with --opening tab")
    parser.add_argument("--tab-z-mm", type=float, default=0, help="vertical tab placement error; with --opening tab")
    parser.add_argument("--locate-tab", action="store_true", help="locate the tab in a rendered RGB-D frame before grasping")
    parser.add_argument("--open-close-only", action="store_true", help="empty-drawer replay; skip pick and handover")


def r1c1_opening(args):
    hook = args.opening in (None, "hook")
    tab = args.opening == "tab"
    return {
        "pitch": 35 if args.pitch_deg is None else args.pitch_deg, "yaw": 0.0,
        "depth": (0.5 if tab else 0.65) if args.depth is None else args.depth,
        "z_bias": ((0.0 if tab else 3.0 if hook else -2.0) if args.z_bias_mm is None else args.z_bias_mm) / 1000,
        "hook_lift": (6.0 if args.hook_lift_mm is None else args.hook_lift_mm) / 1000 if hook else 0.0,
    }


def r1c1_tab_offset(args):
    if args.locate_tab and args.opening != "tab":
        raise ValueError("--locate-tab requires --opening tab")
    if args.opening == "tab":
        return args.tab_y_mm / 1000, args.tab_z_mm / 1000
    if args.tab_y_mm or args.tab_z_mm:
        raise ValueError("tab placement offsets require --opening tab")
    return None


def check_drawer(pl: Planner, did: str, scratch: Path, *, bonus: bool = False, trace_grasp: bool = False,
                 opening=None, force_n=None, capture=None, open_close_only: bool = False,
                 locate_tab: bool = False, shared: SimWorld | None = None, payload=None,
                 handover_joints=None, manual_close: bool = False) -> dict:
    box = pl.box
    row, _ = box.parse(did)
    required = row == 1
    item_name, body_name, _ = CUBES.get(did, CUBES["r1c1"])
    movement = observe = None
    detection = None
    grasp = None
    if locate_tab:
        camera = (shared or pl.world).cameras["overhead"]
        measured = locate_fin(camera.read(), camera.true_pose(), box, did)
        if measured is None:
            return {"drawer": did, "mode": "acceptance", "status": "fail",
                    "reason": f"RGB-D: no isolated purple fin in the calibrated {did} region",
                    "tab_detection": {"found": False}}
        # Ground truth is used only for the evaluation report, never to aim the gripper.
        truth = (shared or pl.world).data.geom(f"{did}_tab_fin").xpos
        detection = {"found": True, "target_xyz_mm": (1000 * measured).tolist(),
                     "error_yz_mm": (1000 * (measured - truth)[1:]).tolist()}
        grasp = measured.copy()
        # The original 35° pose has no downward clearance to the table at the fin centre.
        # For a low fin, grip its upper part rather than lowering the wrist into the table.
        grasp[2] = max(grasp[2], box.bottom_z(row) + .021)
        if grasp[2] - measured[2] > .006:
            return {"drawer": did, "mode": "acceptance", "status": "fail",
                    "reason": "RGB-D: fin is too low to grip above the table",
                    "tab_detection": detection}
        detection["grasp_xyz_mm"] = (1000 * grasp).tolist()
    plan = (pl.plan_drawer(did, BONUS_OPEN_PITCH, 0.0) if bonus
            else pl.plan_drawer(did, **opening, push=True, tab_target=grasp)
            if opening is not None else pl.best(did))
    result = {
        "drawer": did, "mode": "acceptance" if required else "bonus" if bonus else "show-only",
        "pitch_deg": BONUS_OPEN_PITCH if bonus else plan.pitch, "yaw_deg": 0.0 if bonus else plan.yaw,
        "status": "fail", "reason": f"{plan.stage}: {plan.reason}" if not plan.ok else "",
    }
    if manual_close:
        result.update(close_mode="simulated_manual", robot_push_verified=False)
        if not plan.ok and plan.open_keys is not None:
            result["robot_push_precheck_failure"] = result["reason"]
            result["reason"] = ""
    if detection is not None:
        result["tab_detection"] = detection
    check_payload = (required or bonus) and not open_close_only
    if open_close_only:
        result["payload"] = "not tested (empty drawer)"
    if bonus:
        result.update(pick_pitch_deg=BONUS_PICK_PITCH, pick_yaw_deg=0,
                      cube_back_from_box_face_mm=BONUS_PICK_BACK * 1000, retreat_mm=BONUS_PICK_RETREAT * 1000,
                      clear_tcp_mm=[BONUS_CLEAR_X * 1000, pl.box.center_y(3) * 1000, BONUS_CLEAR_Z * 1000])
    if opening is not None:
        result["opening"] = opening
        legacy_cap = -pl.m.actuator_forcerange[pl.m.actuator("gripper").id, 0]
        if force_n is not None and not 0 < force_n <= legacy_cap:
            raise ValueError(f"closing force cap must be within (0, {legacy_cap:g}] N")
        result["gripper_closing_limit_n"] = legacy_cap if force_n is None else force_n
        result["open_approach_mm"] = OPEN_W * 1000
        result.update(open_verified=False, close_replayed=False, close_verified=False)
        if plan.push_point is not None:
            result["push"] = push_report(plan)
    if plan.open_keys is None:
        return result

    keys = {"open": plan.open_keys}
    if plan.close_keys is not None and not manual_close:
        keys["close"] = plan.close_keys
    trace_grasp |= opening is not None
    inv = Inventory(scratch / f"{did}.json")
    objects = []
    if check_payload:
        if payload is None:
            pick, why = _bonus_pick(pl, did) if bonus else pl.plan_pick(did, obj_w=CUBE_SIDE, obj_h=CUBE_SIDE)
        else:
            pick, why = payload
        if pick is None:
            result["pick_plan_reason"] = why
        else:
            if shared is None:
                objects.append(cube_for(pl, did))
            inv.put(did, item_name)
            keys["pick"] = pick
    # Exercise the same precision as the saved sim routines, without touching calibration files.
    routines = {did: {kind: frames.round(5) for kind, frames in keys.items()}}
    world = shared if shared is not None else SimWorld(replace(pl.world.cfg, objects=objects))
    try:
        if shared is None:
            world.settle(0.3)
        jq = world.model.joint(f"drawer_{did}").qposadr[0]
        peak = 0.0
        crossing_samples = 0
        crossing_clearance = float("inf")
        wall_contacts = set()
        measuring_pick = False
        if (bonus and objects) or (shared is not None and "pick" in keys):
            item = world.data.body(body_name)
            cube_geom = world.model.geom(body_name).id
            walls = {g.id: g.name for name in ("front", "back", "sideL", "sideR", "handle", "tab_fin", "tab_shelf")
                     if (g := world.model.geom(f"{did}_{name}")).id >= 0}

            def observe():
                nonlocal peak, crossing_samples, crossing_clearance
                pull = float(world.data.qpos[jq])
                peak = max(peak, pull)
                if not measuring_pick:
                    return
                # The payload dips below the rim again at ready. Test its swept bounding box
                # against the front wall while it is crossing, not at the endpoint.
                rotation = item.xmat.reshape(3, 3)
                radius_x = CUBE_SIDE / 2 * np.abs(rotation[0]).sum()
                front = box.x_front - pull
                if item.xpos[0] + radius_x >= front and item.xpos[0] - radius_x <= front + box.wall:
                    radius_z = CUBE_SIDE / 2 * np.abs(rotation[2]).sum()
                    crossing_samples += 1
                    crossing_clearance = min(crossing_clearance, float(item.xpos[2] - radius_z - box.top_z(row)))
                for contact in world.data.contact[:world.data.ncon]:
                    g1, g2 = int(contact.geom1), int(contact.geom2)
                    other = g2 if g1 == cube_geom else g1 if g2 == cube_geom else -1
                    if contact.dist <= -0.001 and other in walls:
                        wall_contacts.add(walls[other])

            world.add_step_hook(observe)
        sim_poses = poses.load(scratch / "poses.json")
        if handover_joints is not None:
            sim_poses["hand_over"] = handover_joints
        sk = Skills(world.arm, world.cameras["overhead"], np.eye(4), ColorDetector(), poses=sim_poses)
        ds = DrawerSkills(sk, box, routines, inv)
        phase = "open"
        needs_handover = did in pl.tab_offsets and check_payload
        watch_retreat = needs_handover and "pick" in keys
        payload_delivered = False
        push_entry = None
        if trace_grasp or capture is not None:
            open_phase = _opening_phases(world, plan)
            if trace_grasp:
                result["motion_trace"], trace = _trace_motion(world, did, body_name)

            def movement():
                nonlocal push_entry
                active = open_phase() if phase == "open" else phase
                if watch_retreat and phase == "handover" and not sk.holding:
                    active = "retreat"
                if push_entry is not None:
                    active = "retreat"
                    if np.max(np.abs(world.data.ctrl[world.arm._act] - push_entry)) < 1e-9:
                        push_entry = None
                if trace_grasp:
                    trace("manual_close" if active == "manual_close_end" else active)
                if capture is not None:
                    capture(world, active)

            world.add_step_hook(movement)
        if capture is not None:
            capture(world, "approach")
        grip_range = world.model.actuator_forcerange[world.arm._grip_act]
        old_min = grip_range[0]
        if force_n is not None:
            grip_range[0] = -force_n
        try:
            if manual_close:
                open_keys = routines[did]["open"]
                open_ok = ds._replay(open_keys)
                if open_ok:
                    ds.open_id = did  # replay-only: this simulation has no robot close routine
                open_msg = "" if open_ok else "open-only replay did not complete"
            elif plan.ok:
                open_ok, open_msg = ds.open(did)
            else:
                # A safe opening path may be evaluated even if no safe push was found. Do not
                # register it as a usable drawer routine or bypass DrawerSkills for pick/close.
                open_ok, open_msg = play_keys(world.arm, routines[did]["open"]), ""
        finally:
            grip_range[0] = old_min
        pulled = float(world.data.qpos[jq])
        if capture is not None:
            capture(world, "open_end")
        result.update(open_replayed=open_ok, pulled_mm=pulled * 1000)
        open_verified = open_ok and box.max_pull * SIM_OPEN_MIN_RATIO <= pulled <= box.max_pull + SIM_OPEN_OVERRUN_MAX
        failures = [result["reason"]] if not plan.ok and not manual_close else []
        if opening is not None:
            trace_report = result["motion_trace"]
            open_clear = not any(depth >= 1.0 for name, depth in trace_report["unexpected_contacts"].items()
                                 if name.split(":", 1)[0] not in {"pick", "handover", "retreat", "close"})
            if not open_clear:
                failures.append("unexpected arm contact during opening (>=1 mm)")
            if trace_report["label_clearance_mm"] <= 0:
                failures.append("finger touched the reserved label")
                open_clear = False
            if did in pl.tab_offsets and min(trace_report["tab_clearance_mm"].values()) <= 0:
                failures.append("pull tab overlaps the original handle, label or upper drawer")
                open_clear = False
            open_verified &= open_clear and trace_report["peak_pull_mm"] <= (
                box.max_pull + SIM_OPEN_OVERRUN_MAX) * 1000
        if bonus and peak > box.max_pull + SIM_OPEN_OVERRUN_MAX:
            open_verified = False
        if not open_verified:
            failures.append(open_msg or "open outside accepted travel range")
        result["open_verified"] = bool(open_verified)

        if check_payload and (plan.ok or manual_close):
            if "pick" not in keys:
                failures.append("no kinematic pick plan")
            elif open_verified:
                before_z = world.object_pose(body_name)[2, 3]
                phase = "pick"
                measuring_pick = bonus or shared is not None
                pick_ok = ds.pick(item_name)
                measuring_pick = False
                item_pose = world.object_pose(body_name)
                p = item_pose[:3, 3]
                tcp = sk.tcp_pose()
                tip_distance = float(np.linalg.norm(p - (tcp[:3, 3] + FINGERTIP_BELOW_TCP * tcp[:3, 2])))
                lowest_corner = p[2] - CUBE_SIDE / 2 * np.sum(np.abs(item_pose[2, :3]))
                above_wall = float(lowest_corner - box.top_z(row))
                width = world.arm.gripper_width()
                result.update(
                    pick_reported_held=pick_ok, held_width_mm=width * 1000,
                    item_lift_mm=float(p[2] - before_z) * 1000,
                    item_above_wall_mm=above_wall * 1000, item_from_tip_mm=tip_distance * 1000,
                )
                cleared = above_wall > 0.0
                if bonus or shared is not None:
                    furthest_item_x = p[0] + CUBE_SIDE / 2 * np.abs(item_pose[0, :3]).sum()
                    cleared = ((cleared or bonus) and crossing_samples > 0 and crossing_clearance > 0.0 and not wall_contacts
                               and furthest_item_x < box.x_front - world.data.qpos[jq])
                    result.update(front_wall_samples=crossing_samples, item_wall_contacts=sorted(wall_contacts),
                                  wall_clearance_mm=crossing_clearance * 1000 if crossing_samples else None)
                picked = pick_ok and cleared and tip_distance <= PICK_TIP_MAX
                result["pick_verified"] = bool(picked)
                if not picked:
                    failures.append("pickup did not lift the item clear of the walls at the gripper")
                if pick_ok and (shared is None or picked):
                    ready, handover = sk.poses["ready"], sk.poses["hand_over"]
                    release = robot.GRIPPER_MAX_WIDTH / 2
                    handover_path = [
                        (ready, width, pulled), (handover, width, pulled),
                        (handover, release, pulled), (ready, release, pulled),
                    ]
                    hit = pl.check_path(handover_path, did)
                    if hit:
                        failures.append(f"handover collision: {hit}")
                    else:
                        phase = "handover"
                        handover_ok = ds.hand_over()
                        if watch_retreat and not sk.holding:
                            phase = "retreat"
                        world.settle(0.3)
                        target = (world.arm.fk(handover) @ robot.T_FLANGE_TCP)[:2, 3]
                        handover_error = float(np.linalg.norm(world.object_pose(body_name)[:2, 3] - target))
                        result.update(handover_replayed=handover_ok, handover_xy_error_mm=handover_error * 1000)
                        delivered = handover_ok and not sk.holding and handover_error <= HANDOVER_XY_MAX
                        result["handover_verified"] = bool(delivered)
                        payload_delivered = picked and delivered
                        if not delivered:
                            failures.append("item did not reach the handover area")

        close_plan_ok = not manual_close and plan.ok and (not needs_handover or payload_delivered)
        if opening is not None and open_ok and open_clear and close_plan_ok:
            start_pull = float(world.data.qpos[jq])
            result["close_start_mm"] = start_pull * 1000
            if start_pull > box.max_pull + SIM_OPEN_OVERRUN_MAX:
                close_plan_ok = False
                failures.append("drawer exceeds the safe starting travel for push")
            else:
                # A path built for 100 mm can approach a partly open drawer from the wrong
                # side of its free edge. Use the actual simulated slider position for insertion.
                close_planner = Planner(box, world=world, after_handover=True) if needs_handover else pl
                push = close_planner.plan_push(did, max(0.0, start_pull))
                close_plan_ok = push.ok
                if push.ok:
                    routines[did]["close"] = push.close_keys.round(5)
                    result["push"] = push_report(push)
                    if close_planner.after_handover:
                        result["push"]["departure_waypoint_xyz_mm"] = [1000 * p for p in push.push_entry_xyz]
                        push_entry = routines[did]["close"][push.push_entry_index, :6]
                else:
                    failures.append(f"{push.stage}: {push.reason}")
        if open_ok and close_plan_ok and (opening is None or open_clear):
            phase = "close"
            close_ok, close_msg = ds.close(did)
            closed = abs(float(world.data.qpos[jq]))
            result.update(close_replayed=close_ok, residual_mm=closed * 1000)
            if capture is not None:
                capture(world, "close_end")
            if not (close_ok and closed <= SIM_CLOSED_MAX):
                failures.append(close_msg or "close residual above threshold")
            if opening is not None:
                result["close_verified"] = verify_push(trace_report, did, close_ok, closed)
                if not result["close_verified"]:
                    failures.append("push did not seat on the panel without handle, label or obstacle contact")
        if watch_retreat:
            clearance = result["motion_trace"]["wrist_retreat_clearance"]
            if any(value["mm"] <= 0 for value in clearance.values()):
                failures.append("wrist camera did not clear the payload, handle or upper row on departure")
        if manual_close and any(depth >= 1.0 for depth in result["motion_trace"]["unexpected_contacts"].values()):
            failures.append("unexpected arm contact (>=1 mm) before simulated manual close")
        if manual_close and payload_delivered and not failures:
            phase = "manual_close"
            result["close_start_mm"] = float(world.data.qpos[jq]) * 1000
            manual_ok, manual_msg = simulate_manual_close(world, did, sk.poses["ready"], holding=sk.holding)
            phase = "manual_close_end"
            world.settle(.8)
            residual = abs(float(world.data.qpos[jq]))
            if residual > SIM_CLOSED_MAX * 1000:
                manual_ok, manual_msg = False, "drawer did not remain seated after simulated manual close"
            result["residual_mm"] = residual * 1000
            unexpected = result["motion_trace"]["unexpected_contacts"]
            if any(name.startswith("manual_close:") and (depth >= 1.0 or f" -> {did}_" in name)
                   for name, depth in unexpected.items()):
                manual_ok, manual_msg = False, "unexpected arm contact during simulated manual close"
            result["manual_close_verified"] = manual_ok
            if capture is not None:
                capture(world, "manual_close_end")
            if not manual_ok:
                failures.append(manual_msg)
        if manual_close and not result.get("manual_close_verified") and not failures:
            failures.append("manual close requires successful robot pick and handover")
        if trace_grasp:
            samples = [s for s in result["motion_trace"]["samples"] if s[1] == "pull"]
            touched = [s for s in samples if s[-1]]
            result["pull_contact"] = {
                "first": touched[0] if touched else None, "last": touched[-1] if touched else None,
                "last_pull_sample": samples[-1] if samples else None,
                "lost_before_release": bool(touched and samples[-1] != touched[-1]),
            }
        if bonus:
            result["peak_pull_mm"] = peak * 1000 if objects else None
            if peak > box.max_pull + SIM_OPEN_OVERRUN_MAX and "open outside accepted travel range" not in failures:
                failures.append("drawer exceeded travel limit during cycle")
        result.update(status="fail" if failures else "pass", reason="; ".join(failures))
        if trace_grasp:
            result["max_unexpected_penetration_mm"] = max(result["motion_trace"]["unexpected_contacts"].values(), default=0.)
        if (shared is not None or did in pl.tab_offsets) and check_payload:
            result["reference"] = {
                "ready": reference_pose(world, sk.poses["ready"]),
                "open_grasp": reference_pose(world, routines[did]["open"][plan.engage_index, :6]),
                "hand_over": reference_pose(world, sk.poses["hand_over"]),
            }
            if "pick" in routines[did] and result.get("pick_verified"):
                pick_keys = routines[did]["pick"]
                first_closed = int(np.flatnonzero(pick_keys[:, 6] == 0.0)[0])
                result["reference"]["payload_grasp"] = reference_pose(world, pick_keys[first_closed, :6])
            if manual_close:
                result["reference"]["close_mode"] = "manual; no validated robot push pose"
            if result.get("close_replayed"):
                result["reference"]["push"] = reference_pose(world, routines[did]["close"][push.push_entry_index + 1, :6])
                result["reference"]["push_panel_contact_xyz_mm"] = result["push"]["nominal_first_contact_xyz_mm"]
        return result
    finally:
        if shared is None:
            world.close()
        else:
            if movement is not None:
                world.remove_step_hook(movement)
            if observe is not None:
                world.remove_step_hook(observe)


def simulate_manual_close(world: SimWorld, did: str, ready: np.ndarray, *, holding: bool) -> tuple[bool, str]:
    """Model an operator with external slide force, without moving the arm or resetting the scene."""
    if holding or world.arm.halted or np.max(np.abs(world.arm.joint_angles() - ready)) > READY_TOLERANCE:
        return False, "manual close requires an empty arm at ready"
    joint = world.model.joint(f"drawer_{did}")
    slide = world.data.joint(f"drawer_{did}").qpos
    applied = world.data.qfrc_applied
    dof = joint.dofadr[0]
    deadline = world.time + 4.
    # External force is a simulation input, not measured human effort or a hardware setting.
    try:
        applied[dof] = -1.25
        while slide[0] > .0005 and world.time < deadline:
            world.step()
    finally:
        applied[dof] = 0.
    world.settle(.3)
    ok = abs(float(slide[0])) <= SIM_CLOSED_MAX
    return ok, "" if ok else "simulated manual close did not seat the drawer"


def push_report(plan) -> dict:
    return {"nominal_first_contact_xyz_mm": [1000 * p for p in plan.push_point],
            "pitch_deg": plan.push_pitch, "yaw_deg": plan.push_yaw, "roll_deg": plan.push_roll,
            "seat_overtravel_mm": plan.push_overtravel * 1000,
            "entry_xyz_mm": [1000 * p for p in plan.push_entry_xyz],
            "outer_detour": plan.push_detour}


def verify_push(trace, did, replayed, residual):
    close_contacts = trace["contacts"].get("close", {})
    panel_pressed = any(pair.startswith(("gripper_link1 ->", "gripper_link2 ->"))
                        and pair.endswith(f" -> {did}_front") for pair in close_contacts)
    handle_touched = any(pair.endswith(f" -> {did}_handle") or f" -> {did}_tab_" in pair for pair in close_contacts)
    other_collision = any(depth >= 1.0 for name, depth in trace["unexpected_contacts"].items()
                          if name.split(":", 1)[0] in {"pick", "handover", "retreat", "close"})
    return (replayed and residual <= SIM_CLOSED_MAX and panel_pressed and not handle_touched
            and not other_collision and trace["label_clearance_mm"] > 0)


def check_push(box: DrawerBox, did: str) -> dict:
    """Exercise closing independently of opening IK: start with an empty drawer at the nominal pull."""
    cfg = SceneConfig(objects=[], drawer_box=box, wrist_camera_geom=True, tab_offsets=dict.fromkeys(BOTTOM, (0., 0.)))
    world = SimWorld(cfg)
    try:
        world.settle(.3)
        slide = world.data.joint(f"drawer_{did}").qpos
        slide[0] = box.max_pull
        mujoco.mj_forward(world.model, world.data)
        plan = Planner(box, world=world).plan_push(did, float(slide[0]))
        result = {"drawer": did, "mode": "acceptance", "status": "fail", "close_start_mm": 1000 * float(slide[0]),
                  "close_replayed": False, "close_verified": False}
        if not plan.ok:
            return {**result, "reason": f"{plan.stage}: {plan.reason}"}
        trace, observe = _trace_motion(world, did, None)
        world.add_step_hook(lambda: observe("close"))
        replayed = play_keys(world.arm, plan.close_keys.round(5))
        residual = abs(float(slide[0]))
        verified = verify_push(trace, did, replayed, residual)
        return {**result, "status": "pass" if verified else "fail", "close_replayed": replayed, "close_verified": verified,
                "reason": "" if verified else "push did not seat on the panel without handle, label or obstacle contact",
                "push": push_report(plan), "residual_mm": residual * 1000, "motion_trace": trace,
                "max_unexpected_penetration_mm": max(trace["unexpected_contacts"].values(), default=0.)}
    finally:
        world.close()


def cube_for(pl: Planner, did: str) -> SimObject:
    # Planner coordinates describe the fully open drawer; the object starts inside it, closed.
    x, y, z = pl.pick_spot[did]
    _, name, rgba = CUBES.get(did, CUBES["r1c1"])
    return SimObject(name, "box", (CUBE_SIDE / 2,) * 3, rgba, (x + pl.box.max_pull, y), z=z)


def reference_pose(world: SimWorld, joints: np.ndarray) -> dict:
    tcp = world.arm.fk(joints) @ robot.T_FLANGE_TCP
    return {"joints_rad": joints.round(6).tolist(), "tcp_xyz_mm": (tcp[:3, 3] * 1000).round(3).tolist(),
            "tcp_rotation_matrix": tcp[:3, :3].round(6).tolist()}


def run_bottom(box: DrawerBox, drawers: tuple[str, ...], scratch: Path, *, empty=False, continuous=False,
               capture=None, manual_r1c2: bool = False) -> list[dict]:
    """Bottom-row trials; continuous mode preserves every drawer, cube and arm state."""
    if not continuous:
        return [run_bottom(box, (did,), scratch, empty=empty, continuous=True, capture=capture,
                           manual_r1c2=manual_r1c2)[0] for did in drawers]
    pl = Planner(box, tab_offsets=dict.fromkeys(BOTTOM, (0., 0.)))
    try:
        picks = {} if empty else {did: pl.plan_pick(did, obj_w=CUBE_SIDE, obj_h=CUBE_SIDE) for did in drawers}
        objects = [cube_for(pl, did) for did, (keys, _) in picks.items() if keys is not None]
        scene = replace(pl.world.cfg, objects=objects)
    finally:
        pl.world.close()
    world = SimWorld(scene)
    try:
        world.settle(.3)
        handover = np.array(poses.SIM_DEFAULTS["hand_over"])
        R = (world.arm.fk(handover) @ robot.T_FLANGE_TCP)[:3, :3]
        results = []
        for did in drawers:
            start_time = world.time
            start = {d: float(world.data.joint(f"drawer_{d}").qpos[0]) for d in BOTTOM}
            if any(abs(s) > SIM_CLOSED_MAX for s in start.values()):
                results.append({"drawer": did, "mode": "acceptance", "status": "fail",
                                "reason": "continuous replay requires all three drawers closed before opening the next"})
                break
            live = Planner(box, world=world)
            # In the continuous run the prior cubes stay on the table. Use separate landing
            # spots in the handover area so a later cube cannot land on top of an earlier one.
            place = handover
            if not empty and len(drawers) > 1 and did != "r1c1":
                xy = {"r1c2": (.125, .30), "r1c3": (.070, .30)}[did]
                place = live.ik(R, (*xy, .14), handover)
                if place is None:
                    results.append({"drawer": did, "mode": "acceptance", "status": "fail",
                                    "reason": "no IK solution for the separate handover spot"})
                    break
            def record(w, phase):
                capture(w, did, phase)

            opening = {**TAB_OPENING, "pitch": TAB_OPEN_PITCH[did]}
            result = check_drawer(live, did, scratch, opening=opening, open_close_only=empty, locate_tab=True,
                                  capture=record if capture is not None else None, shared=world,
                                  payload=picks.get(did), handover_joints=place,
                                  manual_close=manual_r1c2 and did == "r1c2")
            result["start_s"] = start_time
            result["end_s"] = world.time
            result["initial_drawer_mm"] = {d: s * 1000 for d, s in start.items()}
            end = {d: float(world.data.joint(f"drawer_{d}").qpos[0]) for d in BOTTOM}
            result["final_drawer_mm"] = {d: s * 1000 for d, s in end.items()}
            if result["status"] == "pass" and any(abs(s) > SIM_CLOSED_MAX for s in end.values()):
                result.update(status="fail", reason="at least one drawer was not seated at the end of the cycle")
            results.append(result)
            if result["status"] != "pass":
                break
        return results
    finally:
        world.close()


def print_result(result: dict) -> None:
    summary = {k: v for k, v in result.items() if k != "motion_trace"}
    if "motion_trace" in result:
        summary["motion_trace"] = {k: v for k, v in result["motion_trace"].items() if k != "samples"}
    print(json.dumps(summary, ensure_ascii=False), flush=True)

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    defaults = DrawerBox()
    parser.add_argument("drawers", nargs="*", metavar="DRAWER", help="drawer IDs; default: all row-1 drawers")
    parser.add_argument("--x-front", type=float, default=defaults.x_front, help="box front distance in metres")
    parser.add_argument("--bonus-r2c3", action="store_true", help="also try the optional second-row right pickup and handover")
    parser.add_argument("--trace-grasp", action="store_true", help="report contacts and travel throughout the replay")
    parser.add_argument("--bottom-tabs", action="store_true", help="bottom row with RGB-D-localized removable tabs")
    parser.add_argument("--continuous", action="store_true", help="with --bottom-tabs: run all three in one unchanged world")
    parser.add_argument("--push-only", action="store_true", help="with --bottom-tabs: push the empty drawer from the nominal open position")
    parser.add_argument("--manual-r1c2", action="store_true",
                        help="with --bottom-tabs: simulate a person closing r1c2 after the robot's pick and handover")
    add_r1c1_opening_options(parser)
    parser.add_argument("--thickness-mm", type=float, default=1000 * defaults.handle_thickness)
    parser.add_argument("--angle-deg", type=float, default=np.degrees(defaults.handle_angle))
    parser.add_argument("--length-mm", type=float, default=1000 * defaults.handle_length)
    parser.add_argument("--json", type=Path, help="also write the report to this path")
    args = parser.parse_args(argv)
    box = replace(defaults, x_front=args.x_front)
    measured = replace(box, handle_thickness=args.thickness_mm / 1000,
                       handle_angle=np.radians(args.angle_deg), handle_length=args.length_mm / 1000)
    drawers = args.drawers or [did for did in box.ids() if box.parse(did)[0] == 1]
    try:
        drawers = [f"r{r}c{c}" for r, c in map(box.parse, drawers)]
    except ValueError as err:
        parser.error(str(err))
    if args.bonus_r2c3 and BONUS_DRAWER not in drawers:
        drawers.append(BONUS_DRAWER)
    if args.continuous and (not args.bottom_tabs or tuple(drawers) != BOTTOM or args.open_close_only or args.push_only):
        parser.error("--continuous requires --bottom-tabs and the three bottom drawers in demo order with payloads")
    if args.push_only and (not args.bottom_tabs or args.open_close_only):
        parser.error("--push-only requires --bottom-tabs without --open-close-only")
    if args.manual_r1c2 and (not args.bottom_tabs or "r1c2" not in drawers or args.open_close_only or args.push_only):
        parser.error("--manual-r1c2 requires a bottom-tab payload run containing r1c2")
    if args.bottom_tabs and (not set(drawers) <= set(BOTTOM) or args.locate_tab or
                            any(v is not None for v in (args.opening, args.pitch_deg, args.depth,
                                                       args.z_bias_mm, args.hook_lift_mm, args.force_n)) or
                            args.tab_y_mm or args.tab_z_mm):
        parser.error("--bottom-tabs uses bottom drawers and fixed RGB-D tab opening settings")
    options = (args.opening, args.pitch_deg, args.depth, args.z_bias_mm, args.hook_lift_mm, args.force_n)
    geometry_override = measured != box
    if not args.bottom_tabs and (geometry_override or args.open_close_only or any(v is not None for v in options)) and set(drawers) != {"r1c1"}:
        parser.error("opening and geometry overrides require r1c1 alone")
    if not (0 < args.thickness_mm and 0 < args.angle_deg < 90 and 0 < args.length_mm):
        parser.error("need positive handle dimensions and an angle strictly between 0° and 90°")
    opening = r1c1_opening(args)
    if (not 0 <= opening["depth"] <= 1 or (args.force_n is not None and not args.force_n > 0)
            or (args.opening in ("pinch", "tab") and args.hook_lift_mm is not None)
            or (args.opening in (None, "hook") and opening["hook_lift"] <= 0)):
        parser.error("invalid opening depth, lift or force")
    try:
        tab_offset = r1c1_tab_offset(args)
    except ValueError as err:
        parser.error(str(err))

    report = {
        "mujoco": mujoco.__version__,
        "scene": {"box_m": asdict(box), "wrist_camera_proxy": True, "cube_side_m": CUBE_SIDE},
        "thresholds": {
            "open_min_mm": box.max_pull * SIM_OPEN_MIN_RATIO * 1000,
            "open_max_mm": (box.max_pull + SIM_OPEN_OVERRUN_MAX) * 1000, "closed_max_mm": SIM_CLOSED_MAX * 1000,
            "pick_tip_max_mm": PICK_TIP_MAX * 1000, "handover_xy_max_mm": HANDOVER_XY_MAX * 1000,
        },
        "results": [],
    }
    if args.bottom_tabs:
        report["scene"]["box_m"] = asdict(measured)
        report["scene"]["bottom_tabs"] = True
        report["continuous"] = args.continuous
        if args.manual_r1c2:
            report["r1c2_close_mode"] = "simulated_external_force_not_robot_push"
        if args.push_only:
            report["initialization"] = "empty drawer initialized at nominal opening, no opening replay"
    elif geometry_override:
        report["scene"]["r1c1_handle_m"] = {name: getattr(measured, name)
                                            for name in ("handle_thickness", "handle_angle", "handle_length")}
    if tab_offset is not None:
        report["scene"]["r1c1_tab_offset_yz_m"] = tab_offset
    print(json.dumps({k: v for k, v in report.items() if k != "results"}, ensure_ascii=False), flush=True)
    with TemporaryDirectory(prefix="ddc-drawer-physics-") as tmp:
        if args.bottom_tabs:
            unique_drawers = tuple(dict.fromkeys(drawers))
            report["results"] = ([check_push(measured, did) for did in unique_drawers] if args.push_only else
                                 run_bottom(measured, unique_drawers, Path(tmp),
                                            empty=args.open_close_only, continuous=args.continuous,
                                            manual_r1c2=args.manual_r1c2))
            for result in report["results"]:
                print_result(result)
        else:
            pl = Planner(box, r1c1_handle_box=measured if geometry_override else None,
                         tab_offsets={"r1c1": tab_offset} if tab_offset is not None else {})
            try:
                for did in dict.fromkeys(drawers):
                    result = check_drawer(pl, did, Path(tmp), bonus=args.bonus_r2c3 and did == BONUS_DRAWER,
                                          trace_grasp=args.trace_grasp, opening=opening if did == "r1c1" else None,
                                          force_n=args.force_n if did == "r1c1" else None,
                                          open_close_only=args.open_close_only, locate_tab=args.locate_tab)
                    report["results"].append(result)
                    print_result(result)
            finally:
                pl.world.close()
    if args.json:
        args.json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return int(any(r["mode"] == "acceptance" and r["status"] != "pass" for r in report["results"]))


if __name__ == "__main__":
    raise SystemExit(main())
