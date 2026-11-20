"""Hand-eye calibration command.

    python -m ddc.calibrate overhead --backend sim      # board in the gripper
    python -m ddc.calibrate wrist    --backend real     # board flat on the table

On hardware: put the board in place, drag the arm (teach mode) to a pose where the camera sees the
whole board, exit teach mode, then run this. That pose is the nominal; the arm visits random poses
around it. Result goes to calib/handeye.json (T_base_overhead / T_flange_wrist).

Acceptance (on site there is no ground truth): residual below ~3 mm / 0.5 deg, and at least 12 of
the requested samples kept. Otherwise move the nominal so the board is larger in the image.
"""

from __future__ import annotations

import argparse

import numpy as np

from . import calib, robot
from .backend import open_rig
from .geometry import invert, make_transform, rotation_error, top_down_rotation

# Sim nominal for "overhead": board held across its long edge, facing the camera from ~(0.35, 0, 0.25).
SIM_OVERHEAD_NOMINAL = np.array([0.0, 0.59, -0.63, 0.5, 0.0, -1.57])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("camera", choices=["overhead", "wrist"])
    ap.add_argument("--backend", choices=["sim", "real"], default="sim")
    ap.add_argument("-n", type=int, default=20, help="samples to collect")
    ap.add_argument("--out", default=str(calib.DEFAULT_PATH))
    args = ap.parse_args(argv)

    eye_in_hand = args.camera == "wrist"
    rig = open_rig(args.backend, board=("table" if eye_in_hand else "gripper") if args.backend == "sim" else None)
    try:
        cam = rig.cameras[args.camera]
        if args.backend == "sim":
            if eye_in_hand:
                T = make_transform(top_down_rotation(0.0), (*rig.world.cfg.board_xy, 0.15)) @ invert(robot.T_FLANGE_TCP)
                nominal = rig.arm.solve_ik(T)
            else:
                nominal = SIM_OVERHEAD_NOMINAL
        else:
            nominal = rig.arm.joint_angles()
            print(f"nominal = current joints {np.round(nominal, 3).tolist()}")

        first = cam.read()
        if calib.detect_board(first.rgb, first.intrinsics) is None and args.backend == "real":
            print("board not visible at the nominal pose; reposition and retry")
            return 1

        samples = calib.collect(rig.arm, cam, nominal, n=args.n)
        rig.arm.move_j(nominal)
        print(f"kept {len(samples)}/{args.n} samples")
        if len(samples) < 3:
            return 1
        res = calib.solve(samples, eye_in_hand=eye_in_hand)
        print(f"residual: {res.residual_mm:.2f} mm, {res.residual_deg:.3f} deg")
        if rig.world is not None:
            truth = invert(rig.arm.flange_pose()) @ cam.true_pose() if eye_in_hand else cam.true_pose()
            print(
                f"sim error vs truth: {np.linalg.norm(res.T[:3, 3] - truth[:3, 3]) * 1000:.2f} mm, "
                f"{np.degrees(rotation_error(res.T[:3, :3], truth[:3, :3])):.3f} deg"
            )
        key = "T_flange_wrist" if eye_in_hand else "T_base_overhead"
        calib.save(args.out, **{key: res.T})
        print(f"saved {key} -> {args.out}")
        return 0 if len(samples) >= 12 else 1
    finally:
        rig.close()


if __name__ == "__main__":
    raise SystemExit(main())
