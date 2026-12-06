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
    patch(monkeypatch, log)
    monkeypatch.setattr(calib, "detect_board", lambda rgb, intr, board: boards.append(board) or True)
    monkeypatch.setattr(calib, "collect", lambda *a, board, **k: boards.append(board) or [])
    assert calibrate.main(["wrist", "--backend", "ros", "--i-am-at-estop"]) == 1  # no samples
    assert len(boards) == 2 and boards[0] is boards[1] and boards[0].squares == (12, 9)
