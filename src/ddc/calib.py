"""Hand-eye calibration with a ChArUco board (OpenCV ``calibrateHandEye``).

Two setups, same procedure on sim and hardware:

* overhead (eye-to-hand): the gripper holds the board, the arm visits poses where the overhead camera
  sees it; solves ``T_base_cam``.
* wrist (eye-in-hand): the board lies on the table, the arm visits poses looking down at it; solves
  ``T_flange_cam``.

Each sample pairs the arm's flange pose with the board pose from PnP. Poses are random joint-space
perturbations around a nominal pose (taught on the real arm); candidates whose TCP would come near
the table are skipped before moving.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from . import robot
from .geometry import invert, make_transform, rotation_error
from .interfaces import Arm, Camera, CameraIntrinsics


@dataclass(frozen=True)
class Board:
    """ChArUco board. Print at exactly this scale; the default fits A4 (21 x 15 cm)."""

    squares: tuple[int, int] = (7, 5)  # columns, rows
    square: float = 0.03  # m
    marker: float = 0.022  # m
    dictionary: int = cv2.aruco.DICT_5X5_100

    @property
    def size(self) -> tuple[float, float]:
        return (self.squares[0] * self.square, self.squares[1] * self.square)

    def cv(self) -> cv2.aruco.CharucoBoard:
        d = cv2.aruco.getPredefinedDictionary(self.dictionary)
        return cv2.aruco.CharucoBoard(self.squares, self.square, self.marker, d)

    def image(self, px_per_m: float = 4000) -> np.ndarray:
        w, h = self.size
        return self.cv().generateImage((round(w * px_per_m), round(h * px_per_m)), marginSize=0)


BOARD = Board()  # the sim's board (sim.scene renders it); hardware uses load_board()
BOARD_PATH = Path("calib/board.json")


def load_board(path: str | Path | None = None, default: Board | None = None) -> Board:
    """The printed board on site, from ``path`` (default env DDC_CALIB_BOARD, else calib/board.json), e.g.
    ``{"squares": [12, 9], "square": 0.015, "marker": 0.01125, "dictionary": "DICT_5X5_100"}`` (metres; the
    S100P's board 12-06). No file: ``default`` if given and the path was not asked for by name, else an error —
    a wrong board spec silently scales every calibrated translation."""
    path = Path(path or os.environ.get("DDC_CALIB_BOARD") or BOARD_PATH)
    if not path.exists():
        if default is not None and path == BOARD_PATH:
            return default
        raise FileNotFoundError(f"{path} missing: write the printed board's spec there (docs/real-arm.md section 6)")
    d = json.loads(path.read_text())
    b = Board((int(d["squares"][0]), int(d["squares"][1])), float(d["square"]), float(d["marker"]),
              getattr(cv2.aruco, d.get("dictionary", "DICT_5X5_100")))
    if not (min(b.squares) >= 2 and 0 < b.marker < b.square < 0.1):
        raise ValueError(f"{path}: need at least 2 x 2 squares and 0 < marker < square < 0.1 m, got {d}")
    return b


@dataclass
class BoardPose:
    T_cam_board: np.ndarray
    n_corners: int
    reproj_px: float  # RMS reprojection error of the PnP solution


UPSCALE = 2


def _small_board_detector(cb: cv2.aruco.CharucoBoard) -> cv2.aruco.CharucoDetector:
    """ArUco settings for markers of ~10-15 px (after UPSCALE): small adaptive-threshold windows, short perimeters."""
    p = cv2.aruco.DetectorParameters()
    p.adaptiveThreshWinSizeMin, p.adaptiveThreshWinSizeMax, p.adaptiveThreshWinSizeStep = 3, 63, 4
    p.minMarkerPerimeterRate = 0.01
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    cp = cv2.aruco.CharucoParameters()
    cp.tryRefineMarkers = True
    return cv2.aruco.CharucoDetector(cb, cp, p)


def detect_board(rgb: np.ndarray, intr: CameraIntrinsics, board: Board = BOARD, min_corners: int = 8) -> BoardPose | None:
    """Board pose by PnP (+ LM refinement) on the ChArUco corners. When the default detector misses corners (a
    small or far board: the 335 sees the 15 mm board's markers at ~13 px and found 8-16 of 88), it retries on a
    UPSCALE x image with relaxed ArUco settings and keeps that if it finds more; the corners are scaled back so
    the PnP uses the camera's real K."""
    cb = board.cv()
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    corners, ids, _, _ = cv2.aruco.CharucoDetector(cb).detectBoard(gray)
    if ids is None or len(ids) < (board.squares[0] - 1) * (board.squares[1] - 1):
        big = cv2.resize(gray, None, fx=UPSCALE, fy=UPSCALE, interpolation=cv2.INTER_CUBIC)
        c2, i2, _, _ = _small_board_detector(cb).detectBoard(big)
        if i2 is not None and (ids is None or len(i2) > len(ids)):
            # pixel centres: x_src = (x_big + 0.5) / UPSCALE - 0.5
            corners, ids = c2 / UPSCALE + (1 - UPSCALE) / (2 * UPSCALE), i2
    if ids is None or len(ids) < min_corners:
        return None
    obj = cb.getChessboardCorners()[ids.flatten()].astype(np.float64)
    img = corners.reshape(-1, 2).astype(np.float64)
    # Collinear corners (e.g. a single visible row) give a degenerate pose.
    if np.linalg.matrix_rank(obj[:, :2] - obj[:, :2].mean(0), tol=1e-6) < 2:
        return None
    dist = np.array(intr.dist, float) if intr.dist else None
    ok, rvec, tvec = cv2.solvePnP(obj, img, intr.K, dist, flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        return None
    rvec, tvec = cv2.solvePnPRefineLM(obj, img, intr.K, dist, rvec, tvec)
    proj, _ = cv2.projectPoints(obj, rvec, tvec, intr.K, dist)
    err = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img) ** 2, axis=1))))
    return BoardPose(make_transform(cv2.Rodrigues(rvec)[0], tvec.ravel()), len(ids), err)


@dataclass
class Sample:
    joints: np.ndarray
    T_base_flange: np.ndarray
    T_cam_board: np.ndarray


def collect(
    arm: Arm,
    camera: Camera,
    nominal_joints,
    n: int = 15,
    max_delta=(0.25, 0.25, 0.25, 0.6, 0.6, 0.8),
    max_tries: int = 80,
    min_tcp_z: float = 0.05,
    seed: int = 0,
    board: Board = BOARD,
    settle: float = 0.0,
) -> list[Sample]:
    """Visit perturbed poses around ``nominal_joints`` and keep those where the board is seen.

    ``max_delta`` (rad, per joint or scalar) is wide on the wrist joints on purpose: hand-eye
    translation is only well conditioned with large rotation differences between samples.
    ``settle`` (s): wait after each move before the photo. The real arm still sways when move_j returns
    (S100P 12-06: 0.6 s halved the angle residual, 0.64 -> 0.32 deg); the sim arm does not.
    """
    rng = np.random.default_rng(seed)
    lo, hi = robot.JOINT_LIMITS[:, 0], robot.JOINT_LIMITS[:, 1]
    nominal = np.asarray(nominal_joints, float)
    samples: list[Sample] = []
    for i in range(max_tries):
        if len(samples) >= n:
            break
        q = nominal if i == 0 else np.clip(nominal + rng.uniform(-1, 1, 6) * np.asarray(max_delta, float), lo, hi)
        if (arm.fk(q) @ robot.T_FLANGE_TCP)[2, 3] < min_tcp_z:
            continue
        if not arm.move_j(q):
            continue
        time.sleep(settle)
        frame = camera.read()
        bp = detect_board(frame.rgb, frame.intrinsics, board)
        if bp is None or bp.reproj_px > 1.0:
            continue
        samples.append(Sample(arm.joint_angles(), arm.flange_pose(), bp.T_cam_board))
    return samples


def _split(Ts):
    return [T[:3, :3] for T in Ts], [T[:3, 3].reshape(3, 1) for T in Ts]


@dataclass
class HandEyeResult:
    T: np.ndarray  # T_base_cam (eye-to-hand) or T_flange_cam (eye-in-hand)
    n_samples: int
    # RMS spread of the implied fixed transform (board in flange, or board in base) across samples:
    # the on-site sanity check, since there is no ground truth on hardware.
    residual_mm: float
    residual_deg: float


def solve(samples: list[Sample], eye_in_hand: bool) -> HandEyeResult:
    if len(samples) < 3:
        raise ValueError(f"need at least 3 samples, got {len(samples)}")
    if eye_in_hand:
        Rg, tg = _split([s.T_base_flange for s in samples])
    else:  # eye-to-hand: feed base->gripper, the solver then returns cam->base
        Rg, tg = _split([invert(s.T_base_flange) for s in samples])
    Rt, tt = _split([s.T_cam_board for s in samples])
    R, t = cv2.calibrateHandEye(Rg, tg, Rt, tt, method=cv2.CALIB_HAND_EYE_PARK)
    T = make_transform(R, t.ravel())
    # The other unknown, which must be constant across samples.
    if eye_in_hand:
        fixed = [s.T_base_flange @ T @ s.T_cam_board for s in samples]  # T_base_board
    else:
        fixed = [invert(s.T_base_flange) @ T @ s.T_cam_board for s in samples]  # T_flange_board
    mean_t = np.mean([F[:3, 3] for F in fixed], axis=0)
    mean_R = Rotation.from_matrix([F[:3, :3] for F in fixed]).mean().as_matrix()
    res_mm = float(np.sqrt(np.mean([np.sum((F[:3, 3] - mean_t) ** 2) for F in fixed])) * 1000)
    res_deg = float(np.degrees(np.sqrt(np.mean([rotation_error(F[:3, :3], mean_R) ** 2 for F in fixed]))))
    return HandEyeResult(T, len(samples), res_mm, res_deg)


# -- persistence ---------------------------------------------------------------------------------
DEFAULT_PATH = Path("calib/handeye.json")


def save(path: Path, **transforms: np.ndarray) -> None:
    """Merge named 4x4 transforms (e.g. T_base_overhead=..., T_flange_wrist=...) into a JSON file."""
    path = Path(path)
    data = json.loads(path.read_text()) if path.exists() else {}
    data.update({k: np.asarray(v).tolist() for k, v in transforms.items()})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2))


def load(path: Path = DEFAULT_PATH) -> dict[str, np.ndarray]:
    return {k: np.array(v) for k, v in json.loads(Path(path).read_text()).items()}
