"""`ddc.calibrate --backend ros`: argument handling and take_over before any collecting (fake rig, no ROS)."""

from types import SimpleNamespace as NS

import numpy as np
import pytest

from ddc import calib, calibrate


class FakeArm:
    detail = "not ready"

    def __init__(self, log, fail=False):
        self.log, self.fail = log, fail

    def take_over(self):
        self.log.append("take_over")
        if self.fail:
            raise RuntimeError("arm_status 3")

    def joint_angles(self):
        return np.zeros(6)

    def move_j(self, q):
        return True


def rig(log, fail=False, cams=("wrist",)):
    cam = NS(read=lambda: NS(rgb=None, intrinsics=None))
    return NS(arm=FakeArm(log, fail), cameras={c: cam for c in cams}, world=None, close=lambda: log.append("close"))


def patch(monkeypatch, log, **kw):
    def open_rig(backend, board=None, confirm_motion=False):
        log.append(("open", backend, confirm_motion))
        return rig(log, **kw)

    monkeypatch.setattr(calibrate, "open_rig", open_rig)
    monkeypatch.setattr(calib, "load_board", lambda *a, **k: calib.BOARD)
    monkeypatch.setattr(calib, "detect_board", lambda *a, **k: log.append("detect") and None)
    monkeypatch.setattr(calib, "collect", lambda *a, **k: log.append("collect") or [])


def test_ros_takes_over_before_collect(monkeypatch):
    log = []
    patch(monkeypatch, log)
    assert calibrate.main(["wrist", "--backend", "ros", "--i-am-at-estop"]) == 1  # board not visible
    assert log[0] == ("open", "ros", True)
    assert log[1] == "take_over" and "collect" not in log


def test_ros_without_flag_not_confirmed(monkeypatch):
    log = []
    patch(monkeypatch, log)
    calibrate.main(["wrist", "--backend", "ros"])
    assert log[0] == ("open", "ros", False)


def test_take_over_failure_stops(monkeypatch, capsys):
    log = []
    patch(monkeypatch, log, fail=True)
    assert calibrate.main(["wrist", "--backend", "ros", "--i-am-at-estop"]) == 1
    assert "arm_status 3" in capsys.readouterr().out and "detect" not in log and log[-1] == "close"


def test_ros_has_no_overhead(monkeypatch, capsys):
    log = []
    patch(monkeypatch, log)
    assert calibrate.main(["overhead", "--backend", "ros", "--i-am-at-estop"]) == 1
    assert "no overhead camera" in capsys.readouterr().out and "take_over" not in log


def test_hardware_uses_the_configured_board(monkeypatch, tmp_path):
    """detect_board and collect get the same board, the one in calib/board.json."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "calib").mkdir()
    (tmp_path / "calib/board.json").write_text('{"squares": [12, 9], "square": 0.015, "marker": 0.01125}')
    log, boards = [], []
    load_board = calib.load_board
    patch(monkeypatch, log)
    monkeypatch.setattr(calib, "load_board", load_board)
    monkeypatch.setattr(calib, "detect_board", lambda rgb, intr, board: boards.append(board) or True)
    monkeypatch.setattr(calib, "collect", lambda *a, board, **k: boards.append(board) or [])
    assert calibrate.main(["wrist", "--backend", "ros", "--i-am-at-estop"]) == 1  # no samples
    assert len(boards) == 2 and boards[0] is boards[1] and boards[0].squares == (12, 9)


def test_overhead_via_wrist_is_read_only_and_saves(monkeypatch, tmp_path):
    """--via-wrist opens the read-only rig (never take_over), adds the 335 (/top) the uncalibrated rig lacks,
    waits for the arm to be dragged away, and merges T_base_overhead into the file."""
    from ddc import ros_backend

    log = []
    r = rig(log)
    r._closers = []
    monkeypatch.setattr(calibrate, "open_rig", lambda backend, **k: log.append(("open", backend)) or r)
    monkeypatch.setattr(ros_backend, "RosCamera", lambda name, prefix: log.append((name, prefix)) or NS(close=lambda: None, read=lambda: None))
    monkeypatch.setattr(ros_backend, "fk", lambda q: log.append("fk") or np.eye(4))
    monkeypatch.setattr(calib, "load", lambda *a: {"T_flange_wrist": np.eye(4)})
    monkeypatch.setattr(calib, "load_board", lambda *a, **k: calib.BOARD)
    monkeypatch.setattr(calibrate, "table_z", lambda frame, T: log.append("table_z") or np.zeros(3))
    T = np.eye(4)
    T[:3, 3] = 0.24, -0.22, 0.46

    def chain(flange_pose, wrist, overhead, T_flange_wrist, board, between, force):
        flange_pose()  # the flange from fk of the joints, not the driver's tcp_pose
        between()
        return T

    monkeypatch.setattr(calibrate, "overhead_via_wrist", chain)
    monkeypatch.setattr("builtins.input", lambda prompt: log.append("dragged"))
    out = tmp_path / "handeye.json"
    assert calibrate.main(["overhead", "--via-wrist", "--out", str(out)]) == 0
    assert log[:5] == [("open", "ros-readonly"), ("overhead", "/top"), "fk", "dragged", "table_z"] and "take_over" not in log
    assert "T_base_overhead" in out.read_text()


def test_hardware_without_a_board_file_stops_before_the_rig(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DDC_CALIB_BOARD", raising=False)
    log = []
    monkeypatch.setattr(calibrate, "open_rig", lambda *a, **k: log.append("open"))
    assert calibrate.main(["wrist", "--backend", "ros", "--i-am-at-estop"]) == 1
    assert "board.json" in capsys.readouterr().out and log == []
