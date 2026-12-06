"""Hand-eye calibration command.

    python -m ddc.calibrate overhead --backend sim      # board in the gripper
    python -m ddc.calibrate wrist    --backend ros --i-am-at-estop   # S100P: board flat on the table
    python -m ddc.calibrate overhead --via-wrist                      # S100P 335: read-only, chained through the wrist
    python -m ddc.calibrate tapes                                     # S100P: the two base-plate tapes, read-only (teach mode)
    python -m ddc.calibrate tapes --backend ros --i-am-at-estop       # the same, the arm takes the wrist camera there
    python -m ddc.calibrate tapes --set "x,y,z;x,y,z"                 # or typed in (base frame, m)

``tapes``: the 335 has no fixed mount (主人 12-06), so its pose is solved live from two red tape squares on the arm's
base plate (``ddc.tapes``); this measures them once in the base frame with the calibrated wrist camera and saves
``overhead_tapes`` (2 x 3: the +y tape first, z = the plate top) to calib/handeye.json. Read-only: drag the arm in
teach mode until the wrist camera sees a tape (both is fine), hold still, Enter; twice. ``--backend ros``: the arm
goes to each ``--look`` TCP point (top-down, through Skills.move_tcp's safety checks) and back to where it started.

On hardware: put the board in place, drag the arm (teach mode) to a pose where the camera sees the
whole board, exit teach mode, then run this. That pose is the nominal; the arm visits random poses
around it. Result goes to calib/handeye.json (T_base_overhead / T_flange_wrist).

Board: the hardware commands use calib.load_board(): calib/board.json or the file in DDC_CALIB_BOARD, and refuse
to run without one; ``board`` (the printable PNG) falls back to the default 7 x 5 / 30 mm board, which the sim
always uses (it renders it).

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
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from . import calib, robot
from .backend import open_rig
from .geometry import invert, make_transform, rotation_error, top_down_rotation, transform_points

# Sim nominal for "overhead": board held across its long edge, facing the camera from ~(0.35, 0, 0.25).
SIM_OVERHEAD_NOMINAL = np.array([0.0, 0.59, -0.63, 0.5, 0.0, -1.57])


def write_board(path: Path, dpi: int = 300, spec: calib.Board | None = None) -> int:
    """A4 page with the board (``spec``, default calib.load_board()) centred. Print at 100 % ("actual size"),
    then measure a square: it must match the spec, or the calibration's translations come out scaled."""
    spec = spec or calib.load_board(default=calib.BOARD)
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


MAX_SPREAD = (2.0, 0.3)  # mm, deg: a board measurement that moved more than this is not one to save


def _measure(cam, board: calib.Board, n: int, what: str, force: bool, to_base=None) -> np.ndarray:
    """Mean board pose over ``n`` frames; refuses too few detections, and a spread over MAX_SPREAD unless ``force``."""
    Ts = board_poses(cam, board, n, to_base)
    if len(Ts) < n // 2:
        raise RuntimeError(f"{what} camera saw the board in only {len(Ts)}/{n} frames")
    M, mm, deg = _mean_pose(Ts)
    print(f"{what}: board origin {np.round(M[:3, 3], 4).tolist()}, {len(Ts)}/{n} frames, spread {mm:.2f} mm / {deg:.3f} deg")
    if (mm > MAX_SPREAD[0] or deg > MAX_SPREAD[1]) and not force:
        raise RuntimeError(f"{what} measurement spread {mm:.2f} mm / {deg:.3f} deg > {MAX_SPREAD[0]} mm / {MAX_SPREAD[1]} deg: "
                           "something moved (board, arm, camera mount); fix and rerun, or --force")
    return M


def overhead_via_wrist(flange_pose, wrist, overhead, T_flange_wrist: np.ndarray, board: calib.Board, between=lambda: None,
                       frames: tuple[int, int] = (12, 20), force: bool = False) -> np.ndarray:
    """``T_base_overhead`` through a board lying still on the table, never moving the arm:
    T_base_board = T_base_flange · T_flange_wrist · T_wrist_board (wrist sees the board; ``flange_pose()`` from the
    same model T_flange_wrist was solved with), ``between()`` (someone drags the arm out of the overhead view), then
    T_base_overhead = T_base_board · inv(T_overhead_board). Either measurement spreading more than MAX_SPREAD
    raises unless ``force``."""
    T_base_board = _measure(wrist, board, frames[0], "wrist (base frame)", force, lambda: flange_pose() @ T_flange_wrist)
    between()
    T_top_board = _measure(overhead, board, frames[1], "overhead (camera frame; arm out of the way?)", force)
    return T_base_board @ invert(T_top_board)


def table_z(frame, T_base_cam: np.ndarray, centre=(0.25, 0.0), radius: float = 0.25) -> np.ndarray:
    """Base-frame z percentiles (10, 25, 50) of the depth pixels within ``radius`` of ``centre`` on the table: with
    a right T_base_cam the median sits at the table height (ros_backend.TABLE_Z)."""
    v, u = np.nonzero(frame.depth_m > 0)
    p = transform_points(T_base_cam, frame.intrinsics.deproject(u, v, frame.depth_m[v, u]))
    p = p[np.linalg.norm(p[:, :2] - centre, axis=1) < radius]
    return np.percentile(p[:, 2], (10, 25, 50)) if len(p) else np.full(3, np.nan)


def _via_wrist(args) -> int:
    """S100P: read-only rig (the arm never moves), the 335 opened directly since the rig adds it only once calibrated."""
    from .ros_backend import TABLE_Z, RosCamera, fk

    rig = open_rig("ros-readonly")
    try:
        if "overhead" not in rig.cameras:
            rig.cameras["overhead"] = RosCamera("overhead", "/top")
            rig._closers.append(rig.cameras["overhead"].close)
        board = calib.load_board()
        print(f"board {board.squares} / {board.square * 1000:g} mm lying still on the table; the wrist camera must see it now")
        # fk of the measured joints, as RosArm.flange_pose (what calibrate wrist solved T_flange_wrist with), not tcp_pose
        T = overhead_via_wrist(lambda: fk(rig.arm.joint_angles()), rig.cameras["wrist"], rig.cameras["overhead"],
                               calib.load()["T_flange_wrist"], board, force=args.force,
                               between=lambda: input("drag the arm (teach mode) out of the overhead camera's view of the board, then press Enter "))
        z = table_z(rig.cameras["overhead"].read(), T)
        print(f"check: table within 25 cm of base (0.25, 0) from the 335's depth, base z p10/p25/p50 = "
              f"{z[0]:.4f} / {z[1]:.4f} / {z[2]:.4f} m (table {TABLE_Z}; the board sits a little higher)")
    except (RuntimeError, FileNotFoundError, ValueError) as e:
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


LOOKS = "0.16,0.10,0.20;0.16,-0.10,0.20"  # TCP points (m) from which the wrist camera should see each tape


def _measure_tapes(cam, to_base, table_z: float, frames: int) -> list[np.ndarray]:
    from .tapes import cluster, tapes_seen

    pts = [p for _ in range(frames) for p in tapes_seen(cam.read(), to_base(), table_z)]
    found = cluster(pts, frames)
    print(f"  {len(found)} tape(s): {[np.round(p, 4).tolist() for p in found]}")
    return found


def _tapes(args) -> int:
    """Measure (or ``--set``) the two base-plate tapes and save them as ``overhead_tapes``."""
    from .ros_backend import TABLE_Z, fk
    from .tapes import cluster

    if args.set:
        found = [np.array([float(v) for v in t.split(",")]) for t in args.set.split(";")]
    else:
        moving = args.backend == "ros"
        rig = open_rig("ros" if moving else "ros-readonly", confirm_motion=args.i_am_at_estop)
        try:
            T_fw = calib.load()["T_flange_wrist"]
            cam = rig.cameras["wrist"]
            to_base = lambda: fk(rig.arm.joint_angles()) @ T_fw  # as RosArm.flange_pose: what T_flange_wrist was solved with
            found = []
            if moving:
                from . import poses
                from .skills import Skills

                rig.arm.take_over()
                start = rig.arm.joint_angles()
                sk = Skills(rig.arm, None, None, None, poses=poses.load())
                try:
                    for look in args.look.split(";"):
                        xyz = [float(v) for v in look.split(",")]
                        print(f"look from TCP {xyz}")
                        if not sk.move_tcp(xyz[:3], yaw=xyz[3] if len(xyz) > 3 else 0.0):
                            print("  refused / not reached; skip (or use the read-only teach-mode way)")
                            continue
                        time.sleep(0.8)
                        found += _measure_tapes(cam, to_base, TABLE_Z, args.n)
                finally:
                    rig.arm.move_j(start)
            else:
                for i in range(2):
                    input(f"[{i + 1}/2] drag the arm (teach mode) so the wrist camera sees a tape on the base plate, hold still, Enter ")
                    found += _measure_tapes(cam, to_base, TABLE_Z, args.n)
        except Exception as e:
            print(f"{type(e).__name__}: {e}")
            return 1
        finally:
            rig.close()
        found = cluster(found, 1)  # the same tape seen from both looks: one
    if len(found) != 2:
        print(f"need exactly 2 tapes, got {len(found)}: {[np.round(p, 4).tolist() for p in found]}")
        return 1
    A, B = sorted(found, key=lambda p: -p[1])  # +y first
    gap = float(np.linalg.norm(A - B))
    print(f"tapes A {np.round(A, 4).tolist()}  B {np.round(B, 4).tolist()}  spacing {gap * 1000:.1f} mm, plate top z {(A[2] + B[2]) / 2:.4f} m")
    if not 0.1 <= gap <= 0.5:
        print("spacing should be ~0.25 m: wrong blobs?")
        return 1
    calib.save(args.out, overhead_tapes=np.array([A, B]))
    print(f"saved overhead_tapes -> {args.out}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("camera", choices=["overhead", "wrist", "board", "tapes"],
                    help="board: write the printable A4 PNG to --out; tapes: measure the base-plate tapes the 335 is placed by")
    ap.add_argument("--backend", choices=["sim", "real", "ros"], default="sim")
    ap.add_argument("--i-am-at-estop", action="store_true", help="--backend ros: someone stands at the e-stop")
    ap.add_argument("-n", type=int, default=20, help="samples to collect")
    ap.add_argument("--out", default=str(calib.DEFAULT_PATH))
    ap.add_argument("--via-wrist", action="store_true",
                    help="overhead on the S100P without moving the arm: board still on the table, seen by the wrist camera then the overhead one (ignores --backend)")
    ap.add_argument("--force", action="store_true", help="--via-wrist: save even if a measurement spread more than 2 mm / 0.3 deg")
    ap.add_argument("--settle", type=float, help="seconds to wait after each move before the photo (default 0.6 on hardware, 0 on sim)")
    ap.add_argument("--set", help='tapes: "x,y,z;x,y,z" base frame (m) instead of measuring')
    ap.add_argument("--look", default=LOOKS, help='tapes --backend ros: TCP points "x,y,z[,yaw];..." to look from')
    args = ap.parse_args(argv)
    if args.camera == "tapes":
        if args.backend not in ("sim", "ros"):
            ap.error("tapes: read-only by default, or --backend ros --i-am-at-estop to let the arm move")
        args.n = min(args.n, 10)
        return _tapes(args)
    if args.camera == "board":
        return write_board(Path(args.out if args.out != str(calib.DEFAULT_PATH) else "calib/board_a4.png"))

    if args.via_wrist:
        if args.camera != "overhead":
            ap.error("--via-wrist calibrates the overhead camera")
        return _via_wrist(args)

    eye_in_hand = args.camera == "wrist"
    hw = args.backend != "sim"
    try:
        board = calib.load_board() if hw else calib.BOARD  # the sim renders the default board
    except (FileNotFoundError, ValueError) as e:
        print(e)
        return 1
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
                T = make_transform(top_down_rotation(0.0), (*rig.world.cfg.board_xy, 0.15 - robot.FINGER_EXT_M)) @ invert(robot.T_FLANGE_TCP)  # flange as with stock fingers
                nominal = rig.arm.solve_ik(T)
            else:
                nominal = SIM_OVERHEAD_NOMINAL
        else:
            nominal = rig.arm.joint_angles()
            print(f"nominal = current joints {np.round(nominal, 3).tolist()}")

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
