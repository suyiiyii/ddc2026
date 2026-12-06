"""Hand-eye calibration command.

    python -m ddc.calibrate overhead --backend sim      # board in the gripper
    python -m ddc.calibrate wrist    --backend ros --i-am-at-estop   # S100P: board flat on the table
    python -m ddc.calibrate overhead --via-wrist                      # S100P 335: read-only, chained through the wrist

On hardware: put the board in place, drag the arm (teach mode) to a pose where the camera sees the
whole board, exit teach mode, then run this. That pose is the nominal; the arm visits random poses
around it. Result goes to calib/handeye.json (T_base_overhead / T_flange_wrist).

Board: the hardware commands (and ``board``, the printable PNG) use calib.load_board(): calib/board.json or the
file in DDC_CALIB_BOARD, else the default 7 x 5 / 30 mm board; the sim always uses the default (it renders it).

On the S100P only agx_arm_ros talks to CAN, so use ``--backend ros`` (never ``real``, direct CAN). It
calls ``arm.take_over()`` first, so someone must stand at the e-stop (``--i-am-at-estop``). The ros rig
gets the overhead camera only once ``T_base_overhead`` exists, so the S100P's 335 is calibrated with
``overhead --via-wrist``: the board lies still on the table, the (calibrated) wrist camera measures it in the
base frame, someone drags the arm out of the overhead view, the 335 measures it; nothing moves the arm.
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
from scipy.spatial.transform import Rotation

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


def _mean_pose(Ts: list[np.ndarray]) -> tuple[np.ndarray, float, float]:
    """Mean pose and the largest deviation from it (mm, deg): the check that the measurement held still."""
    R = Rotation.from_matrix([T[:3, :3] for T in Ts]).mean().as_matrix()
    M = make_transform(R, np.mean([T[:3, 3] for T in Ts], axis=0))
    return (M, max(np.linalg.norm(T[:3, 3] - M[:3, 3]) for T in Ts) * 1000,
            max(np.degrees(rotation_error(T[:3, :3], R)) for T in Ts))


def board_poses(cam, board: calib.Board, frames: int, to_base=None) -> list[np.ndarray]:
    """Board poses from ``frames`` frames of ``cam`` (in ``to_base()`` x camera frame if given), keeping only
    detections with a third of the corners or more and reprojection below 1 px."""
    out = []
    for _ in range(frames):
        f = cam.read()
        bp = calib.detect_board(f.rgb, f.intrinsics, board, min_corners=max(8, len(board.cv().getChessboardCorners()) // 3))
        if bp is not None and bp.reproj_px < 1.0:
            out.append(bp.T_cam_board if to_base is None else to_base() @ bp.T_cam_board)
    return out


def overhead_via_wrist(arm, wrist, overhead, T_flange_wrist: np.ndarray, board: calib.Board, between=lambda: None,
                       frames: tuple[int, int] = (12, 20)) -> np.ndarray:
    """``T_base_overhead`` through a board lying still on the table, never moving the arm:
    T_base_board = T_base_flange · T_flange_wrist · T_wrist_board (wrist sees the board), ``between()`` (someone
    drags the arm out of the overhead view), then T_base_overhead = T_base_board · inv(T_overhead_board).
    Its error is the wrist calibration's plus the two board measurements' (printed)."""
    Tb = board_poses(wrist, board, frames[0], lambda: arm.flange_pose() @ T_flange_wrist)
    if len(Tb) < frames[0] // 2:
        raise RuntimeError(f"wrist camera saw the board in only {len(Tb)}/{frames[0]} frames")
    T_base_board, mm, deg = _mean_pose(Tb)
    print(f"T_base_board origin {np.round(T_base_board[:3, 3], 4).tolist()}: {len(Tb)} frames, spread {mm:.2f} mm / {deg:.3f} deg")
    between()
    To = board_poses(overhead, board, frames[1])
    if len(To) < frames[1] // 2:
        raise RuntimeError(f"overhead camera saw the board in only {len(To)}/{frames[1]} frames (arm in the way?)")
    T_top_board, mm, deg = _mean_pose(To)
    print(f"overhead: board at {np.linalg.norm(T_top_board[:3, 3]):.3f} m, {len(To)} frames, spread {mm:.2f} mm / {deg:.3f} deg")
    return T_base_board @ invert(T_top_board)


def _via_wrist(args) -> int:
    """S100P: read-only rig (the arm never moves), the 335 opened directly since the rig adds it only once calibrated."""
    from .ros_backend import RosCamera

    rig = open_rig("ros-readonly")
    try:
        if "overhead" not in rig.cameras:
            rig.cameras["overhead"] = RosCamera("overhead", "/top")
            rig._closers.append(rig.cameras["overhead"].close)
        board = calib.load_board()
        print(f"board {board.squares} / {board.square * 1000:g} mm lying still on the table; the wrist camera must see it now")
        T = overhead_via_wrist(rig.arm, rig.cameras["wrist"], rig.cameras["overhead"], calib.load()["T_flange_wrist"], board,
                               between=lambda: input("drag the arm (teach mode) out of the overhead camera's view of the board, then press Enter "))
    except RuntimeError as e:
        print(e)
        return 1
    finally:
        rig.close()
    old = calib.load(args.out).get("T_base_overhead") if Path(args.out).exists() else None
    if old is not None:
        print(f"vs the previous T_base_overhead: {np.linalg.norm(T[:3, 3] - old[:3, 3]) * 1000:.1f} mm, "
              f"{np.degrees(rotation_error(T[:3, :3], old[:3, :3])):.2f} deg")
    print("T_base_overhead", np.round(T, 4).tolist())
    calib.save(args.out, T_base_overhead=T)
    print(f"saved T_base_overhead -> {args.out}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("camera", choices=["overhead", "wrist", "board"], help="board: write the printable A4 PNG to --out")
    ap.add_argument("--backend", choices=["sim", "real", "ros"], default="sim")
    ap.add_argument("--i-am-at-estop", action="store_true", help="--backend ros: someone stands at the e-stop")
    ap.add_argument("-n", type=int, default=20, help="samples to collect")
    ap.add_argument("--out", default=str(calib.DEFAULT_PATH))
    ap.add_argument("--via-wrist", action="store_true",
                    help="overhead on the S100P without moving the arm: board still on the table, seen by the wrist camera then the overhead one (ignores --backend)")
    ap.add_argument("--settle", type=float, help="seconds to wait after each move before the photo (default 0.6 on hardware, 0 on sim)")
    args = ap.parse_args(argv)
    if args.camera == "board":
        return write_board(Path(args.out if args.out != str(calib.DEFAULT_PATH) else "calib/board_a4.png"))

    if args.via_wrist:
        if args.camera != "overhead":
            ap.error("--via-wrist calibrates the overhead camera")
        return _via_wrist(args)

    eye_in_hand = args.camera == "wrist"
    hw = args.backend != "sim"
    rig = open_rig(args.backend, board=("table" if eye_in_hand else "gripper") if not hw else None,
                   confirm_motion=args.i_am_at_estop)
    try:
        if args.camera not in rig.cameras:
            print(f"backend {args.backend} has no {args.camera} camera (has: {sorted(rig.cameras)})"
                  + ("; on the S100P use `overhead --via-wrist`" if args.backend == "ros" else ""))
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
