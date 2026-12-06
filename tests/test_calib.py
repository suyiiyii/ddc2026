"""Hand-eye calibration in sim must recover the true camera poses: the same code runs on site."""

import numpy as np
import pytest

from ddc import calib, robot
from ddc.calibrate import SIM_OVERHEAD_NOMINAL as OVERHEAD_NOMINAL
from ddc.geometry import invert, make_transform, rotation_error, top_down_rotation
from ddc.sim.scene import SceneConfig
from ddc.sim.world import SimWorld


def wrist_nominal(world):
    T = make_transform(top_down_rotation(0.0), (*world.cfg.board_xy, 0.15)) @ invert(robot.T_FLANGE_TCP)
    return world.arm.solve_ik(T)


@pytest.fixture
def gripper_board_world():
    w = SimWorld(SceneConfig(board="gripper", objects=[]))
    yield w
    w.close()


@pytest.fixture
def table_board_world():
    w = SimWorld(SceneConfig(board="table", objects=[]))
    yield w
    w.close()


def test_detect_board_pose_matches_truth(table_board_world):
    w = table_board_world
    assert w.arm.move_j(wrist_nominal(w))
    cam = w.cameras["wrist"]
    frame = cam.read()
    bp = calib.detect_board(frame.rgb, frame.intrinsics)
    assert bp is not None and bp.n_corners >= 20 and bp.reproj_px < 0.5
    # Board origin (first chessboard corner) in base frame, from the detection and from the truth.
    T_base_board = cam.true_pose() @ bp.T_cam_board
    assert abs(T_base_board[2, 3] - 0.002) < 2e-3  # on the table surface (board is 2 mm thick)
    assert abs(T_base_board[2, 2]) > 0.999  # board normal is vertical


def test_overhead_eye_to_hand(gripper_board_world):
    w = gripper_board_world
    cam = w.cameras["overhead"]
    samples = calib.collect(w.arm, cam, OVERHEAD_NOMINAL, n=20)
    assert len(samples) == 20
    res = calib.solve(samples, eye_in_hand=False)
    truth = cam.true_pose()
    assert np.linalg.norm(res.T[:3, 3] - truth[:3, 3]) < 3e-3
    assert np.degrees(rotation_error(res.T[:3, :3], truth[:3, :3])) < 0.3
    assert res.residual_mm < 5 and res.residual_deg < 0.5


def test_wrist_eye_in_hand(table_board_world):
    w = table_board_world
    cam = w.cameras["wrist"]
    samples = calib.collect(w.arm, cam, wrist_nominal(w), n=20)
    assert len(samples) == 20
    res = calib.solve(samples, eye_in_hand=True)
    truth = invert(w.arm.flange_pose()) @ cam.true_pose()
    assert np.linalg.norm(res.T[:3, 3] - truth[:3, 3]) < 3e-3
    assert np.degrees(rotation_error(res.T[:3, :3], truth[:3, :3])) < 0.3
    assert res.residual_mm < 5 and res.residual_deg < 0.5


def test_solve_needs_samples():
    with pytest.raises(ValueError):
        calib.solve([], eye_in_hand=True)


def test_save_load_merges(tmp_path):
    p = tmp_path / "h.json"
    calib.save(p, T_base_overhead=np.eye(4))
    calib.save(p, T_flange_wrist=2 * np.eye(4))
    got = calib.load(p)
    assert set(got) == {"T_base_overhead", "T_flange_wrist"}
    np.testing.assert_array_equal(got["T_flange_wrist"], 2 * np.eye(4))


def test_printable_board_detects_at_scale(tmp_path):
    """The A4 PNG decodes as the board, at 300 dpi -> 30 mm squares."""
    import cv2

    from ddc import calibrate
    from ddc.calib import BOARD

    out = tmp_path / "b.png"
    assert calibrate.write_board(out, spec=BOARD) == 0
    img = cv2.imread(str(out), cv2.IMREAD_GRAYSCALE)
    assert img.shape == (3508, 2480)
    corners, ids, _, _ = cv2.aruco.CharucoDetector(BOARD.cv()).detectBoard(img)
    assert ids is not None and len(ids) == (BOARD.squares[0] - 1) * (BOARD.squares[1] - 1)
    c = corners.reshape(-1, 2)
    d = np.linalg.norm(np.diff(c[:2], axis=0))  # neighbouring corners along the board's first row
    assert abs(d / (300 / 25.4) - BOARD.square * 1000) < 0.5


def test_board_config(tmp_path, monkeypatch):
    """calib/board.json (or DDC_CALIB_BOARD) describes the printed board; no file: the default (sim) board."""
    import cv2

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DDC_CALIB_BOARD", raising=False)
    with pytest.raises(FileNotFoundError):  # hardware: no silent fallback to the sim's board
        calib.load_board()
    assert calib.load_board(default=calib.BOARD) is calib.BOARD
    calib.BOARD_PATH.parent.mkdir()
    calib.BOARD_PATH.write_text('{"squares": [12, 9], "square": 0.015, "marker": 0.01125, "dictionary": "DICT_5X5_100"}')
    b = calib.load_board()
    assert b == calib.Board((12, 9), 0.015, 0.01125, cv2.aruco.DICT_5X5_100) and calib.BOARD.squares == (7, 5)
    other = tmp_path / "b.json"
    other.write_text('{"squares": [5, 4], "square": 0.04, "marker": 0.03}')
    monkeypatch.setenv("DDC_CALIB_BOARD", str(other))
    assert calib.load_board().squares == (5, 4)
    for bad in ('{"squares": [5, 4], "square": 0.03, "marker": 0.04}', '{"squares": [5, 4], "square": 30, "marker": 22}'):
        other.write_text(bad)  # marker >= square; millimetres instead of metres
        with pytest.raises(ValueError):
            calib.load_board()
    monkeypatch.setenv("DDC_CALIB_BOARD", str(tmp_path / "missing.json"))
    with pytest.raises(FileNotFoundError):  # asked for by name: never fall back, not even with a default
        calib.load_board(default=calib.BOARD)


def test_small_far_board_is_found_whole():
    """The 335 case: a 12 x 9 / 15 mm board ~230 px wide, slightly blurred. The default ArUco settings find only a
    few corners; the upscaled retry finds all 88 and the pose distance follows from the image scale."""
    import cv2

    from ddc.interfaces import CameraIntrinsics

    b = calib.Board((12, 9), 0.015, 0.01125)
    img = b.image(px_per_m=1280)  # 230 x 173 px
    gray = np.full((720, 1280), 128, np.uint8)
    gray[300:300 + img.shape[0], 500:500 + img.shape[1]] = img
    gray = cv2.GaussianBlur(gray, (0, 0), 1.0)
    _, ids, _, _ = cv2.aruco.CharucoDetector(b.cv()).detectBoard(gray)
    assert ids is None or len(ids) < 44
    f = 640.0  # 1280 px per metre on a plane parallel to the image at f / 1280 = 0.5 m
    bp = calib.detect_board(np.dstack([gray] * 3), CameraIntrinsics(1280, 720, f, f, 639.5, 359.5), b)
    assert bp is not None and bp.n_corners == 88 and bp.reproj_px < 0.5
    assert abs(bp.T_cam_board[2, 3] - 0.5) < 0.005 and abs(bp.T_cam_board[2, 2]) > 0.999
    # The board's corner (pixel edge 499.5, 299.5) in metres: no half-pixel shift from scaling the corners back.
    np.testing.assert_allclose(bp.T_cam_board[:2, 3], [(499.5 - 639.5) / 1280, (299.5 - 359.5) / 1280], atol=3e-4)


def test_collect_waits_after_each_move_before_the_photo(monkeypatch):
    """settle: the photo comes ``settle`` s after move_j returns (the real arm still sways); the sim default is 0."""
    from types import SimpleNamespace as NS

    log = []
    arm = NS(fk=lambda q: make_transform(np.eye(3), (0.3, 0, 0.3)), move_j=lambda q: log.append("move") or True, joint_angles=lambda: np.zeros(6), flange_pose=lambda: np.eye(4))
    cam = NS(read=lambda: log.append("read") or NS(rgb=None, intrinsics=None))
    monkeypatch.setattr(calib.time, "sleep", lambda s: log.append(("sleep", s)))
    monkeypatch.setattr(calib, "detect_board", lambda *a: calib.BoardPose(np.eye(4), 24, 0.2))
    assert len(calib.collect(arm, cam, np.zeros(6), n=2, settle=0.6)) == 2
    assert log == ["move", ("sleep", 0.6), "read"] * 2


def test_overhead_via_wrist_chain_recovers_the_true_mount(table_board_world, capsys):
    """overhead --via-wrist in the sim: the board on the table, seen by the wrist camera, the arm moved out of the
    way in between (on site: dragged by hand), then by the overhead camera; never the overhead camera's true pose."""
    from ddc.calibrate import overhead_via_wrist, table_z

    w = table_board_world
    assert w.arm.move_j(wrist_nominal(w))
    wrist, overhead = w.cameras["wrist"], w.cameras["overhead"]
    T_flange_wrist = invert(w.arm.flange_pose()) @ wrist.true_pose()
    T = overhead_via_wrist(w.arm.flange_pose, wrist, overhead, T_flange_wrist, calib.BOARD,
                           between=lambda: w.arm.move_j(robot.READY_JOINTS), frames=(3, 3))
    truth = overhead.true_pose()
    assert np.linalg.norm(T[:3, 3] - truth[:3, 3]) < 2e-3 and np.degrees(rotation_error(T[:3, :3], truth[:3, :3])) < 0.3
    assert "spread" in capsys.readouterr().out
    assert abs(table_z(overhead.read(), T)[2]) < 3e-3  # the check printed on site: the table (sim z 0) from the depth


def test_overhead_via_wrist_refuses_a_measurement_that_moved(monkeypatch):
    """A board pose spreading over 2 mm across frames (something moved) is refused unless forced."""
    from ddc import calibrate

    poses = [make_transform(np.eye(3), (0.3 + dx, 0, 0)) for dx in (0, 0.005, 0, 0.005)]
    monkeypatch.setattr(calibrate, "board_poses", lambda cam, board, n, to_base=None: poses)
    with pytest.raises(RuntimeError, match="--force"):
        calibrate.overhead_via_wrist(lambda: np.eye(4), None, None, np.eye(4), calib.BOARD, frames=(4, 4))
    T = calibrate.overhead_via_wrist(lambda: np.eye(4), None, None, np.eye(4), calib.BOARD, frames=(4, 4), force=True)
    np.testing.assert_allclose(T, np.eye(4), atol=1e-9)
