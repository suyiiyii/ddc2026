"""Named joint poses (taught points): the hand-over spot, tool-box slots, a camera-clear "park".

Stored as JSON {name: [6 joint angles]}. On the real arm, drag it in teach mode, then record:

    python -m ddc.poses record hand_over --backend real
    python -m ddc.poses list
    python -m ddc.poses goto slot_1 --backend sim
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import robot

DEFAULT_PATH = Path("calib/poses.json")

# Sim defaults so the pipeline runs before anything is taught; real poses override them by name.
SIM_DEFAULTS = {
    "ready": robot.READY_JOINTS.tolist(),
    # Arm upright over its base (PiPER's zero/home pose): hides none of the workspace from the
    # overhead camera (ready hides 7 %, sim-measured), so every overhead capture is taken from here.
    "park": [0.0] * 6,
    # Gripper down at TCP (0.18, 0.30, 0.14), off to the left where a person can take the object.
    "hand_over": [1.0304, 1.7088, -1.4477, 1.3967, 0.0, -2.1112],
}


def load(path: Path = DEFAULT_PATH) -> dict[str, np.ndarray]:
    data = dict(SIM_DEFAULTS)
    if Path(path).exists():
        data.update(json.loads(Path(path).read_text()))
    return {k: np.array(v, float) for k, v in data.items()}


def save(name: str, joints, path: Path = DEFAULT_PATH) -> None:
    q = np.asarray(joints, float)
    lim = robot.JOINT_LIMITS
    if q.shape != (6,) or np.any(q < lim[:, 0]) or np.any(q > lim[:, 1]):
        raise ValueError(f"{name}: joints outside limits: {q}")
    path = Path(path)
    data = json.loads(path.read_text()) if path.exists() else {}
    data[name] = [round(float(v), 5) for v in q]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2))


def main(argv=None) -> int:
    from .backend import open_rig

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["record", "goto", "list"])
    ap.add_argument("name", nargs="?")
    ap.add_argument("--backend", choices=["sim", "real"], default="sim")
    ap.add_argument("--file", type=Path, default=DEFAULT_PATH)
    args = ap.parse_args(argv)
    if args.action == "list":
        for k, v in load(args.file).items():
            print(f"{k:12s} {np.round(v, 3).tolist()}")
        return 0
    if not args.name:
        ap.error("name required")
    rig = open_rig(args.backend)
    try:
        if args.action == "record":
            save(args.name, rig.arm.joint_angles(), args.file)
            print(f"saved {args.name}")
            return 0
        poses = load(args.file)
        if args.name not in poses:
            print(f"unknown pose {args.name}; known: {sorted(poses)}")
            return 1
        return 0 if rig.arm.move_j(poses[args.name]) else 1
    finally:
        rig.close()


if __name__ == "__main__":
    raise SystemExit(main())
