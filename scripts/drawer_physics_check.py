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
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np

from ddc import poses, robot
from ddc.drawers import SIM_CLOSED_MAX, SIM_OPEN_MIN_RATIO, SIM_OPEN_OVERRUN_MAX, DrawerBox, DrawerSkills, Inventory
from ddc.perception import ColorDetector
from ddc.sim.drawer_plan import Planner, pinch_rotation
from ddc.sim.scene import SceneConfig, SimObject
from ddc.sim.world import SimWorld
from ddc.skills import FINGERTIP_BELOW_TCP, Skills

CUBE_SIDE = 0.030
PICK_TIP_MAX = 0.040
HANDOVER_XY_MAX = 0.050
ITEM = "红色方块"
BODY = "red_block"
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


def _trace_opening(world: SimWorld, did: str, keys: np.ndarray) -> dict:
    """Collect contacts from the first close command through the first pull keyframe."""
    arm, model, data = world.arm, world.model, world.data
    drawer = model.body(f"drawer_{did}").id
    drawer_q = model.joint(f"drawer_{did}").qposadr[0]
    fingers = {model.body(f"gripper_link{i}").id for i in (1, 2)}
    pinch = int(np.flatnonzero(keys[:, 6] == 0.0)[0])
    start, end = keys[pinch:pinch + 2, :6]
    report = {}
    reached_end = done = False

    def observe():
        nonlocal reached_end, done
        if done or data.ctrl[arm._grip_act] != 0.0:
            return
        target = data.ctrl[arm._act]
        at_end = np.max(np.abs(target - end)) < 1e-9
        if reached_end and not at_end:
            done = True
            return
        reached_end |= at_end
        phase = "close_jaws" if np.max(np.abs(target - start)) < 1e-9 else "first_pull"
        sample = report.setdefault(phase, {"steps": 0, "deepest_by_pair": {}})
        width = float(data.qpos[arm._finger_q] - data.qpos[arm._finger_mirror_q]) * 1000
        sample["steps"] += 1
        sample["last_width_mm"] = round(width, 4)
        sample["last_drawer_mm"] = round(float(data.qpos[drawer_q]) * 1000, 4)
        for contact in data.contact[:data.ncon]:
            ids = int(contact.geom1), int(contact.geom2)
            bodies = tuple(model.geom_bodyid[g] for g in ids)
            if not any(b in fingers for b in bodies):
                continue
            # Also show other surfaces the fingers may have hit instead of the handle.
            names = [model.geom(g).name or model.body(b).name for g, b in zip(ids, bodies)]
            if bodies[0] not in fingers:
                names.reverse()
                sign = -1
            else:
                sign = 1
            pair = " -> ".join(names)
            depth = -float(contact.dist) * 1000
            deepest = sample["deepest_by_pair"]
            if pair not in deepest or depth > deepest[pair]["penetration_mm"]:
                deepest[pair] = {
                    "target_drawer": drawer in bodies,
                    "penetration_mm": depth,
                    "normal_finger_to_surface_xyz": (sign * contact.frame[:3]).round(5).tolist(),
                    "position_mm": (1000 * contact.pos).round(3).tolist(),
                    "width_mm": round(width, 4),
                }

    world.add_step_hook(observe)
    return report


def check_drawer(pl: Planner, did: str, scratch: Path, *, bonus: bool = False, trace_grasp: bool = False) -> dict:
    box = pl.box
    row, _ = box.parse(did)
    required = row == 1
    plan = pl.plan_drawer(did, BONUS_OPEN_PITCH, 0.0) if bonus else pl.best(did)
    result = {
        "drawer": did, "mode": "acceptance" if required else "bonus" if bonus else "show-only",
        "pitch_deg": BONUS_OPEN_PITCH if bonus else plan.pitch, "yaw_deg": 0.0 if bonus else plan.yaw,
        "status": "fail", "reason": f"{plan.stage}: {plan.reason}" if not plan.ok else "",
    }
    if bonus:
        result.update(pick_pitch_deg=BONUS_PICK_PITCH, pick_yaw_deg=0,
                      cube_back_from_box_face_mm=BONUS_PICK_BACK * 1000, retreat_mm=BONUS_PICK_RETREAT * 1000,
                      clear_tcp_mm=[BONUS_CLEAR_X * 1000, pl.box.center_y(3) * 1000, BONUS_CLEAR_Z * 1000])
    if not plan.ok:
        return result

    keys = {"open": plan.open_keys, "close": plan.close_keys}
    inv = Inventory(scratch / f"{did}.json")
    objects = []
    if required or bonus:
        pick, why = _bonus_pick(pl, did) if bonus else pl.plan_pick(did, obj_w=CUBE_SIDE, obj_h=CUBE_SIDE)
        if pick is None:
            result["pick_plan_reason"] = why
        else:
            # Planner coordinates are for the fully pulled-out drawer; spawn with it closed.
            x, y, floor_z = pl.pick_spot[did]
            objects.append(SimObject(BODY, "box", (CUBE_SIDE / 2,) * 3, (0.85, 0.15, 0.15, 1.0), (x + box.max_pull, y), z=floor_z))
            inv.put(did, ITEM)
            keys["pick"] = pick
    # Exercise the same precision as the saved sim routines, without touching calibration files.
    routines = {did: {kind: frames.round(5) for kind, frames in keys.items()}}
    world = SimWorld(SceneConfig(objects=objects, drawer_box=box, wrist_camera_geom=True))
    try:
        world.settle(0.3)
        jq = world.model.joint(f"drawer_{did}").qposadr[0]
        peak = 0.0
        crossing_samples = 0
        crossing_clearance = float("inf")
        wall_contacts = set()
        measuring_pick = False
        if bonus and objects:
            item = world.data.body(BODY)
            cube_geom = world.model.geom(BODY).id
            walls = {g.id: g.name for name in ("front", "back", "sideL", "sideR", "handle")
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
        sk = Skills(world.arm, world.cameras["overhead"], np.eye(4), ColorDetector(), poses=poses.load(scratch / "poses.json"))
        ds = DrawerSkills(sk, box, routines, inv)
        if trace_grasp:
            result["grasp_contacts"] = _trace_opening(world, did, routines[did]["open"])
        open_ok, open_msg = ds.open(did)
        pulled = float(world.data.qpos[jq])
        result.update(open_replayed=open_ok, pulled_mm=pulled * 1000)
        open_verified = open_ok and box.max_pull * SIM_OPEN_MIN_RATIO <= pulled <= box.max_pull + SIM_OPEN_OVERRUN_MAX
        if bonus and peak > box.max_pull + SIM_OPEN_OVERRUN_MAX:
            open_verified = False
        failures = []
        if not open_verified:
            failures.append(open_msg or "open outside accepted travel range")

        if required or bonus:
            if "pick" not in keys:
                failures.append("no kinematic pick plan")
            elif open_verified:
                before_z = world.object_pose(BODY)[2, 3]
                measuring_pick = bonus
                pick_ok = ds.pick(ITEM)
                measuring_pick = False
                item_pose = world.object_pose(BODY)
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
                if bonus:
                    furthest_item_x = p[0] + CUBE_SIDE / 2 * np.abs(item_pose[0, :3]).sum()
                    cleared = (crossing_samples > 0 and crossing_clearance > 0.0 and not wall_contacts
                               and furthest_item_x < box.x_front - world.data.qpos[jq])
                    result.update(front_wall_samples=crossing_samples, item_wall_contacts=sorted(wall_contacts),
                                  wall_clearance_mm=crossing_clearance * 1000 if crossing_samples else None)
                if not (pick_ok and cleared and tip_distance <= PICK_TIP_MAX):
                    failures.append("pickup did not lift the item clear of the walls at the gripper")
                if pick_ok:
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
                        handover_ok = ds.hand_over()
                        world.settle(0.3)
                        target = (world.arm.fk(handover) @ robot.T_FLANGE_TCP)[:2, 3]
                        handover_error = float(np.linalg.norm(world.object_pose(BODY)[:2, 3] - target))
                        result.update(handover_replayed=handover_ok, handover_xy_error_mm=handover_error * 1000)
                        if not (handover_ok and not sk.holding and handover_error <= HANDOVER_XY_MAX):
                            failures.append("item did not reach the handover area")

        if open_ok:
            close_ok, close_msg = ds.close(did)
            closed = abs(float(world.data.qpos[jq]))
            result.update(close_replayed=close_ok, residual_mm=closed * 1000)
            if not (close_ok and closed <= SIM_CLOSED_MAX):
                failures.append(close_msg or "close residual above threshold")
        if bonus:
            result["peak_pull_mm"] = peak * 1000 if objects else None
            if peak > box.max_pull + SIM_OPEN_OVERRUN_MAX and "open outside accepted travel range" not in failures:
                failures.append("drawer exceeded travel limit during cycle")
        result.update(status="fail" if failures else "pass", reason="; ".join(failures))
        return result
    finally:
        world.close()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    defaults = DrawerBox()
    parser.add_argument("drawers", nargs="*", metavar="DRAWER", help="drawer IDs; default: all row-1 drawers")
    parser.add_argument("--x-front", type=float, default=defaults.x_front, help="box front distance in metres")
    parser.add_argument("--bonus-r2c3", action="store_true", help="also try the optional second-row right pickup and handover")
    parser.add_argument("--trace-grasp", action="store_true", help="report finger contacts during closure and first pull")
    parser.add_argument("--json", type=Path, help="also write the report to this path")
    args = parser.parse_args(argv)
    box = DrawerBox(x_front=args.x_front)
    drawers = args.drawers or [did for did in box.ids() if box.parse(did)[0] == 1]
    try:
        drawers = [f"r{r}c{c}" for r, c in map(box.parse, drawers)]
    except ValueError as err:
        parser.error(str(err))
    if args.bonus_r2c3 and BONUS_DRAWER not in drawers:
        drawers.append(BONUS_DRAWER)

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
    print(json.dumps({k: v for k, v in report.items() if k != "results"}, ensure_ascii=False), flush=True)
    pl = Planner(box)
    try:
        with TemporaryDirectory(prefix="ddc-drawer-physics-") as tmp:
            for did in dict.fromkeys(drawers):
                result = check_drawer(pl, did, Path(tmp), bonus=args.bonus_r2c3 and did == BONUS_DRAWER,
                                      trace_grasp=args.trace_grasp)
                report["results"].append(result)
                print(json.dumps(result, ensure_ascii=False), flush=True)
    finally:
        pl.world.close()
    if args.json:
        args.json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return int(any(r["mode"] == "acceptance" and r["status"] != "pass" for r in report["results"]))


if __name__ == "__main__":
    raise SystemExit(main())
