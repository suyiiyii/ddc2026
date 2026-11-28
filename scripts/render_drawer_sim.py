"""Render r1c1 replay snapshots, or four static views of the cabinet with --geometry."""

import argparse
from pathlib import Path

import cv2
import mujoco
import numpy as np

from ddc.drawers import SIM_OPEN_MIN_RATIO, SIM_OPEN_OVERRUN_MAX, DrawerBox, play_keys
from ddc.sim.drawer_plan import Planner
from ddc.sim.scene import SceneConfig, SimObject
from ddc.sim.world import SimWorld

DID = "r1c1"


def snapshot(renderer, world, lookat, distance, azimuth, elevation, label):
    camera = mujoco.MjvCamera()
    camera.lookat[:] = lookat
    camera.distance, camera.azimuth, camera.elevation = distance, azimuth, elevation
    renderer.update_scene(world.data, camera)
    img = renderer.render().copy()
    cv2.rectangle(img, (0, 0), (img.shape[1], 45), (30, 30, 30), -1)
    cv2.putText(img, label, (16, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def geometry_views(box):
    """Show the closed cabinet; no motion or grasp result is implied."""
    world = SimWorld(SceneConfig(objects=[], drawer_box=box, wrist_camera_geom=True))
    front = (box.x_front, box.center_y(1), box.bottom_z(1) + box.drawer_h / 2)
    try:
        with mujoco.Renderer(world.model, 600, 900) as r:
            return [
                snapshot(r, world, (box.x_front, box.y_center, box.height / 2), 0.66, -25, -30, "Closed cabinet (static)"),
                snapshot(r, world, front, 0.20, 0, -6, "r1c1 front (static)"),
                snapshot(r, world, front, 0.19, -12, -30, "r1c1 oblique (static)"),
                snapshot(r, world, front, 0.16, -64, -12, "r1c1 side (static)"),
            ]
    finally:
        world.close()


def replay_views(box):
    planner = Planner(box)
    try:
        plan = planner.best(DID)
        if not plan.ok:
            raise SystemExit(f"{DID}: {plan.stage}: {plan.reason}; use --geometry for static views")
        pick, reason = planner.plan_pick(DID)
        if pick is None:
            raise SystemExit(f"{DID} pick: {reason}")
        x, y, z = planner.pick_spot[DID]
    finally:
        planner.world.close()

    cube = SimObject("red_block", "box", (0.015,) * 3, (0.85, 0.15, 0.15, 1), (x + box.max_pull, y), z=z)
    world = SimWorld(SceneConfig(objects=[cube], drawer_box=box, wrist_camera_geom=True))
    try:
        world.settle(0.3)
        drawer_q = world.model.joint(f"drawer_{DID}").qposadr[0]
        keys = plan.open_keys
        pinch = int(np.flatnonzero(keys[:, 6] == 0)[0])
        release = pinch + int(np.flatnonzero(keys[pinch:, 6] > 0)[0])
        grasp = int(np.flatnonzero(pick[:, 6] == 0)[0])
        shots = []
        with mujoco.Renderer(world.model, 600, 900) as r:
            for segment, label in (
                (keys[:pinch + 1], "1 Pinch sloped plate"),
                (keys[pinch + 1:release], "2 Pull"),
                (keys[release:], None),
                (pick[:grasp + 1], "3 Grasp cube"),
                (pick[grasp + 1:], "4 Lift"),
            ):
                if not play_keys(world.arm, segment):
                    raise SystemExit(f"{DID}: replay stopped at {label or 'release'}")
                if label is None:
                    travel = float(world.data.qpos[drawer_q])
                    if not box.max_pull * SIM_OPEN_MIN_RATIO <= travel <= box.max_pull + SIM_OPEN_OVERRUN_MAX:
                        raise SystemExit(f"{DID}: travel {travel * 1000:.2f} mm outside acceptance; use --geometry for static views")
                if label:
                    shots.append(snapshot(r, world, (0.36, 0.12, 0.08), 0.75, 35, -28, label))
        return shots
    finally:
        world.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--geometry", action="store_true", help="render the closed cabinet, not a replay")
    args = parser.parse_args()
    box = DrawerBox()
    shots = geometry_views(box) if args.geometry else replay_views(box)
    img = np.vstack([np.hstack(shots[:2]), np.hstack(shots[2:])])
    if not cv2.imwrite(str(args.output), cv2.cvtColor(img, cv2.COLOR_RGB2BGR)):
        raise SystemExit(f"could not write {args.output}")
    print(f"{args.output}: {img.shape[1]}x{img.shape[0]}")


if __name__ == "__main__":
    main()
