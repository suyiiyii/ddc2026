"""Replay drawer plans in MuJoCo (never on hardware).

Default: require open, physical pickup, handover and close for all three row-1 drawers.
Rows 2+ are optional open/close-only evidence and do not affect the exit status.

    uv run python scripts/drawer_physics_check.py --json /tmp/drawer-report.json
    uv run python scripts/drawer_physics_check.py r2c3
    uv run python scripts/drawer_physics_check.py r3c1 r4c1 --tab-rows 1 2 3 4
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
from ddc.sim.drawer_plan import Planner
from ddc.sim.scene import SceneConfig, SimObject
from ddc.sim.world import SimWorld
from ddc.skills import FINGERTIP_BELOW_TCP, Skills

CUBE_SIDE = 0.030
PICK_TIP_MAX = 0.040
HANDOVER_XY_MAX = 0.050
ITEM = "红色方块"
BODY = "red_block"


def check_drawer(pl: Planner, did: str, scratch: Path) -> dict:
    box = pl.box
    row, _ = box.parse(did)
    required = row == 1
    plan = pl.best(did)
    result = {
        "drawer": did, "mode": "acceptance" if required else "show-only",
        "pitch_deg": plan.pitch, "yaw_deg": plan.yaw,
        "status": "fail", "reason": f"{plan.stage}: {plan.reason}" if not plan.ok else "",
    }
    if not plan.ok:
        return result

    keys = {"open": plan.open_keys, "close": plan.close_keys}
    inv = Inventory(scratch / f"{did}.json")
    objects = []
    if required:
        pick, why = pl.plan_pick(did, obj_w=CUBE_SIDE, obj_h=CUBE_SIDE)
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
        sk = Skills(world.arm, world.cameras["overhead"], np.eye(4), ColorDetector(), poses=poses.load(scratch / "poses.json"))
        ds = DrawerSkills(sk, box, routines, inv)
        open_ok, open_msg = ds.open(did)
        pulled = float(world.data.qpos[jq])
        result.update(open_replayed=open_ok, pulled_mm=pulled * 1000)
        open_verified = open_ok and box.max_pull * SIM_OPEN_MIN_RATIO <= pulled <= box.max_pull + SIM_OPEN_OVERRUN_MAX
        failures = []
        if not open_verified:
            failures.append(open_msg or "open outside accepted travel range")

        if required:
            if "pick" not in keys:
                failures.append("no kinematic pick plan")
            elif open_verified:
                before_z = world.object_pose(BODY)[2, 3]
                pick_ok = ds.pick(ITEM)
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
                if not (pick_ok and above_wall > 0.0 and tip_distance <= PICK_TIP_MAX):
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
        result.update(status="fail" if failures else "pass", reason="; ".join(failures))
        return result
    finally:
        world.close()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    defaults = DrawerBox()
    parser.add_argument("drawers", nargs="*", metavar="DRAWER", help="drawer IDs; default: all row-1 drawers")
    parser.add_argument("--x-front", type=float, default=defaults.x_front, help="box front distance in metres")
    parser.add_argument("--tab-rows", type=int, nargs="+", choices=range(1, defaults.rows + 1), default=defaults.tab_rows)
    parser.add_argument("--json", type=Path, help="also write the report to this path")
    args = parser.parse_args(argv)
    box = DrawerBox(x_front=args.x_front, tab_rows=tuple(args.tab_rows))
    drawers = args.drawers or [did for did in box.ids() if box.parse(did)[0] == 1]
    try:
        drawers = [f"r{r}c{c}" for r, c in map(box.parse, drawers)]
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
    print(json.dumps({k: v for k, v in report.items() if k != "results"}, ensure_ascii=False), flush=True)
    pl = Planner(box)
    try:
        with TemporaryDirectory(prefix="ddc-drawer-physics-") as tmp:
            for did in dict.fromkeys(drawers):
                result = check_drawer(pl, did, Path(tmp))
                report["results"].append(result)
                print(json.dumps(result, ensure_ascii=False), flush=True)
    finally:
        pl.world.close()
    if args.json:
        args.json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return int(any(r["mode"] == "acceptance" and r["status"] != "pass" for r in report["results"]))


if __name__ == "__main__":
    raise SystemExit(main())
