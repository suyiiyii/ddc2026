"""Taught points and routines.

Poses: named joint poses (hand-over spot, tool-box slots ``slot_*``, the camera-clear "park"),
JSON {name: [6 joints]}. Routines: recorded joint paths (a wave, a fixed fallback move), JSON
{name: [[6 joints], ...]}. On the real arm, put it in teach (drag) mode with its button, then:

    python -m ddc.poses record hand_over --backend real        # current joints -> pose
    python -m ddc.poses record-path wave --seconds 8 --backend real
    python -m ddc.poses list
    python -m ddc.poses goto slot_1 | play wave --backend sim
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from . import robot

DEFAULT_PATH = Path("calib/poses.json")
PATHS_PATH = Path("calib/routines.json")

# Sim defaults so the pipeline runs before anything is taught; real poses override them by name.
SIM_DEFAULTS = {
    "ready": robot.READY_JOINTS.tolist(),
    # Arm upright over its base (PiPER's zero/home pose): hides none of the workspace from the
    # overhead camera (ready hides 7 %, sim-measured), so every overhead capture is taken from here.
    "park": [0.0] * 6,
    # Wrist-camera scan pose (--overview wrist, until the overhead 335 is mounted): the camera sits in front of the
    # gripper (joint 6 turned ~180 deg), ~0.36 m over (0.20, 0), 18 deg off vertical, so the fingers only hide the
    # corners nearest the base; its image is turned round (image down = base -x). Sim 2026-12-06: sees 97 % of
    # x 0.10-0.45, |y| <= 0.32 (85 % unhidden by the arm); YOLOE matched 24 of 57 objects over real / clutter 2 /
    # clutter 7 (the teammate's [0,50,-65,80,0,-90] deg: 19 of 48, fingers over the user zone).
    "scan": [0.0, 0.6981, -1.0472, 1.3963, 0.0, -2.8798],
    # Gripper down at TCP (0.18, 0.30, 0.14), off to the left where a person can take the object.
    "hand_over": [1.0304, 1.7088, -1.4477, 1.3967, 0.0, -2.1112],
}


def load(path: Path = DEFAULT_PATH, *, include_sim_handover: bool = True) -> dict[str, np.ndarray]:
    """``include_sim_handover=False`` (the real arm): no sim default for the poses that must be taught on it,
    ``hand_over`` and ``scan`` (the sim scan pose has joint 6 5 deg off its limit; never move the real arm there blind)."""
    data = dict(SIM_DEFAULTS)
    if not include_sim_handover:
        data.pop("hand_over")
        data.pop("scan")
    if Path(path).exists():
        data.update(json.loads(Path(path).read_text()))
    return {k: np.array(v, float) for k, v in data.items()}


class MissingHandover(ValueError):
    """An attempted handover has no configured pose."""


def require_handover(points: dict[str, np.ndarray], path: Path = DEFAULT_PATH) -> np.ndarray:
    q = points.get("hand_over")
    if q is None:
        raise MissingHandover(f"{path} 缺少示教点 hand_over，已拒绝交接动作。")
    return q


def save(name: str, joints, path: Path = DEFAULT_PATH) -> None:
    q = np.asarray(joints, float)
    if q.shape != (6,):
        raise ValueError(f"{name}: need 6 joints")
    _check(q, name)
    path = Path(path)
    data = json.loads(path.read_text()) if path.exists() else {}
    data[name] = [round(float(v), 5) for v in q]
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    os.replace(tmp, path)  # atomic: a crash mid-write never leaves a half poses.json (the agent's save_pose writes it live)


def _check(q: np.ndarray, what: str) -> None:
    lim = robot.JOINT_LIMITS
    if q.shape[-1] != 6 or np.any(q < lim[:, 0]) or np.any(q > lim[:, 1]):
        raise ValueError(f"{what}: joints outside limits")


def record_path(arm, seconds: float, hz: float = 10.0, min_step: float = 0.05, clock=time.monotonic, sleep=time.sleep) -> list[list[float]]:
    """Sample joints while the arm is dragged; keep a waypoint each time any joint moved ``min_step``
    rad since the last kept one (plus the final pose)."""
    pts: list[np.ndarray] = []
    t0 = clock()
    while clock() - t0 < seconds:
        q = np.asarray(arm.joint_angles(), float)
        if not pts or np.max(np.abs(q - pts[-1])) >= min_step:
            pts.append(q)
        sleep(1.0 / hz)
    last = np.asarray(arm.joint_angles(), float)
    if np.max(np.abs(last - pts[-1])) > 1e-4:
        pts.append(last)
    return [[round(float(v), 5) for v in q] for q in pts]


def load_paths(path: Path = PATHS_PATH) -> dict[str, np.ndarray]:
    return {k: np.array(v, float) for k, v in json.loads(Path(path).read_text()).items()} if Path(path).exists() else {}


def save_path(name: str, waypoints, path: Path = PATHS_PATH) -> None:
    w = np.asarray(waypoints, float)
    if w.ndim != 2 or len(w) < 2:
        raise ValueError(f"{name}: need at least 2 waypoints")
    _check(w, name)
    path = Path(path)
    data = json.loads(path.read_text()) if path.exists() else {}
    data[name] = w.round(5).tolist()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def play_path(arm, waypoints) -> bool:
    """Replay waypoints with joint moves; stops at the first one not reached."""
    return all(arm.move_j(q) for q in np.asarray(waypoints, float))


def main(argv=None) -> int:
    from .backend import open_rig

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["record", "goto", "list", "record-path", "play"])
    ap.add_argument("name", nargs="?")
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--backend", choices=["sim", "real"], default="sim")
    ap.add_argument("--file", type=Path, default=DEFAULT_PATH)
    args = ap.parse_args(argv)
    include_sim_handover = args.backend == "sim"
    if args.action == "list":
        for k, v in load(args.file, include_sim_handover=include_sim_handover).items():
            print(f"{k:12s} {np.round(v, 3).tolist()}")
        for k, v in load_paths().items():
            print(f"{k:12s} routine, {len(v)} waypoints")
        return 0
    if not args.name:
        ap.error("name required")
    target = None
    if args.action == "goto":
        points = load(args.file, include_sim_handover=include_sim_handover)
        if args.name == "hand_over":
            try:
                target = require_handover(points, args.file)
            except MissingHandover as e:
                ap.error(str(e))
        else:
            target = points.get(args.name)
            if target is None:
                print(f"unknown pose {args.name}; known: {sorted(points)}")
                return 1
    rig = open_rig(args.backend)
    try:
        if target is not None:
            return 0 if rig.arm.move_j(target) else 1
        if args.action == "record":
            save(args.name, rig.arm.joint_angles(), args.file)
            print(f"saved {args.name}")
            return 0
        if args.action == "record-path":
            print(f"recording {args.seconds:.0f} s: drag the arm now")
            pts = record_path(rig.arm, args.seconds)
            save_path(args.name, pts)
            print(f"saved routine {args.name}: {len(pts)} waypoints")
            return 0
        paths = load_paths()
        if args.name not in paths:
            print(f"unknown routine {args.name}; known: {sorted(paths)}")
            return 1
        return 0 if play_path(rig.arm, paths[args.name]) else 1
    finally:
        rig.close()


if __name__ == "__main__":
    raise SystemExit(main())
