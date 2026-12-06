"""Hand-eye calibration command.

    python -m ddc.calibrate overhead --backend sim      # board in the gripper
    python -m ddc.calibrate wrist    --backend ros --i-am-at-estop   # S100P: board flat on the table

On hardware: put the board in place, drag the arm (teach mode) to a pose where the camera sees the
whole board, exit teach mode, then run this. That pose is the nominal; the arm visits random poses
around it. Result goes to calib/handeye.json (T_base_overhead / T_flange_wrist).

Board: the hardware commands (and ``board``, the printable PNG) use calib.load_board(): calib/board.json or the
file in DDC_CALIB_BOARD, else the default 7 x 5 / 30 mm board; the sim always uses the default (it renders it).

On the S100P only agx_arm_ros talks to CAN, so use ``--backend ros`` (never ``real``, direct CAN). It
calls ``arm.take_over()`` first, so someone must stand at the e-stop (``--i-am-at-estop``). The ros rig
has only the wrist camera: ``overhead`` is refused there.
Caveat: RosArm's safety box checks the camera position from the OLD T_flange_wrist in calib/handeye.json;
after re-mounting the camera that is off by a few cm, so keep the nominal pose well inside the box.

Acceptance (on site there is no ground truth): residual below ~3 mm / 0.5 deg, and at least 12 of
the requested samples kept. Otherwise move the nominal so the board is larger in the image.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from . import calib, robot
from .backend import open_rig
from .geometry import invert, make_transform, rotation_error, top_down_rotation

# Sim nominal for "overhead": board held across its long edge, facing the camera from ~(0.35, 0, 0.25).
SIM_OVERHEAD_NOMINAL = np.array([0.0, 0.59, -0.63, 0.5, 0.0, -1.57])


def write_board(path: Path, dpi: int = 300, spec: calib.Board | None = None) -> int:
    """A4 page with the board (``spec``, default calib.load_board()) centred. Print at 100 % ("actual size"),
    then measure a square: it must match the spec, or the calibration's translations come out scaled."""
    spec = spec or calib.load_board()
    px_per_m = dpi / 0.0254
    page = np.full((round(0.297 * px_per_m), round(0.210 * px_per_m)), 255, np.uint8)
    board = spec.image(px_per_m)
    if board.shape[0] < board.shape[1]:  # landscape board on a portrait page
        board = np.rot90(board)
    if board.shape[0] > page.shape[0] or board.shape[1] > page.shape[1]:
        raise ValueError(f"board {spec.size} m does not fit on A4")
    y, x = (page.shape[0] - board.shape[0]) // 2, (page.shape[1] - board.shape[1]) // 2
    page[y : y + board.shape[0], x : x + board.shape[1]] = board
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), page, [cv2.IMWRITE_PNG_COMPRESSION, 9])
    print(f"wrote {path} ({dpi} dpi A4); print at 100 % and check one square is {spec.square * 1000:g} mm")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("camera", choices=["overhead", "wrist", "board"], help="board: write the printable A4 PNG to --out")
    ap.add_argument("--backend", choices=["sim", "real", "ros"], default="sim")
    ap.add_argument("--i-am-at-estop", action="store_true", help="--backend ros: someone stands at the e-stop")
    ap.add_argument("-n", type=int, default=20, help="samples to collect")
    ap.add_argument("--out", default=str(calib.DEFAULT_PATH))
    ap.add_argument("--settle", type=float, help="seconds to wait after each move before the photo (default 0.6 on hardware, 0 on sim)")
    args = ap.parse_args(argv)
    if args.camera == "board":
        return write_board(Path(args.out if args.out != str(calib.DEFAULT_PATH) else "calib/board_a4.png"))

    eye_in_hand = args.camera == "wrist"
    hw = args.backend != "sim"
    rig = open_rig(args.backend, board=("table" if eye_in_hand else "gripper") if not hw else None,
                   confirm_motion=args.i_am_at_estop)
    try:
        if args.camera not in rig.cameras:
            print(f"backend {args.backend} has no {args.camera} camera (has: {sorted(rig.cameras)})")
            return 1
        cam = rig.cameras[args.camera]
        if args.backend == "ros":
            try:
                rig.arm.take_over()
            except Exception as e:
                print(f"take_over failed: {e}; detail: {rig.arm.detail!r}")
                return 1
        if args.backend == "sim":
            if eye_in_hand:
                T = make_transform(top_down_rotation(0.0), (*rig.world.cfg.board_xy, 0.15)) @ invert(robot.T_FLANGE_TCP)
                nominal = rig.arm.solve_ik(T)
            else:
                nominal = SIM_OVERHEAD_NOMINAL
        else:
            nominal = rig.arm.joint_angles()
            print(f"nominal = current joints {np.round(nominal, 3).tolist()}")

        board = calib.load_board() if hw else calib.BOARD  # the sim renders the default board
        first = cam.read()
        if calib.detect_board(first.rgb, first.intrinsics, board) is None and hw:
            print(f"board {board.squares} / {board.square * 1000:g} mm not visible at the nominal pose; reposition and retry")
            return 1

        settle = args.settle if args.settle is not None else 0.6 if hw else 0.0
        samples = calib.collect(rig.arm, cam, nominal, n=args.n, board=board, settle=settle)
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
