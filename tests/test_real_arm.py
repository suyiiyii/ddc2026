"""PiperArm against a fake PiPER-X controller on a python-can virtual bus: exercises the real
pyAgxArm driver path (frame encoding, feedback parsing, our wait/IK logic) without hardware."""

import uuid

import numpy as np
import pytest

from ddc import robot
from ddc.geometry import invert, make_transform, rotation_error, top_down_rotation
from ddc.real.arm import PiperArm, detect_firmware

from .fake_piper import FakePiperX


@pytest.fixture
def rig():
    channel = f"ddc_{uuid.uuid4().hex[:8]}"
    with FakePiperX(channel, joint_speed=4.0) as fw:
        arm = PiperArm(channel=channel, interface="virtual", speed_percent=100)
        yield arm, fw
        arm.close()


def test_connect_enables_and_reads_zero(rig):
    arm, fw = rig
    assert fw.enabled
    np.testing.assert_allclose(arm.joint_angles(), 0.0, atol=1e-5)


def test_move_j_waits_until_reached(rig):
    arm, fw = rig
    assert arm.move_j(robot.READY_JOINTS)
    np.testing.assert_allclose(arm.joint_angles(), robot.READY_JOINTS, atol=1e-4)  # 0.001 deg resolution
    np.testing.assert_allclose(fw.q_target, robot.READY_JOINTS, atol=1e-4)


def test_move_j_rejects_out_of_limits_without_sending(rig):
    arm, fw = rig
    bad = robot.READY_JOINTS.copy()
    bad[2] = 0.5  # joint3 must be <= 0
    assert not arm.move_j(bad)
    assert fw.q_target == [0.0] * 6


def test_move_j_times_out(rig):
    arm, fw = rig
    fw.joint_speed = 0.05
    assert not arm.move_j(robot.READY_JOINTS, timeout=0.3)


def test_stop_from_another_thread_halts_and_resume_recovers(rig):
    import threading
    import time

    arm, fw = rig
    fw.joint_speed = 0.3
    threading.Timer(0.2, arm.stop).start()
    t0 = time.monotonic()
    assert not arm.move_j(robot.READY_JOINTS)
    assert time.monotonic() - t0 < 1.0
    PiperArm._wait(lambda: fw.estop and not fw.enabled, 0.5, "e-stop frame not seen")  # frame in flight
    assert not arm.move_j(robot.READY_JOINTS) and not arm.set_gripper(0.02)  # refused while halted
    PiperArm._wait(lambda: arm.status()["arm_status"] == "EMERGENCY_STOP", 0.5, "firmware e-stop status not seen")
    arm.resume()
    assert fw.enabled and not fw.estop and not arm.halted
    fw.joint_speed = 4.0
    assert arm.move_j(robot.READY_JOINTS)
    st = arm.status()
    assert st["arm_status"] == "NORMAL" and st["motion_status"] == "REACH_TARGET_POS_SUCCESSFULLY"


def test_status_reports_refused_targets_and_gripper(rig):
    arm, fw = rig
    assert not arm.move_p(make_transform(translation=(0.0, 0.0, 2.0)))  # beyond reach: our IK has no solution
    assert arm.status()["arm_status"] == "NO_SOLUTION" and fw.q_target == [0.0] * 6
    assert arm.move_j(robot.READY_JOINTS) and arm.status()["arm_status"] == "NORMAL"
    st = arm.status()
    assert st["gripper_width"] == pytest.approx(arm.gripper_width()) and st["gripper_force"] == pytest.approx(1.0)  # fake reports 1000 mN


def test_flange_pose_matches_controller_fk(rig):
    arm, _ = rig
    assert arm.move_j(robot.READY_JOINTS)
    T_tcp = arm.flange_pose() @ robot.T_FLANGE_TCP
    np.testing.assert_allclose(T_tcp[:3, 3], [0.25, 0.0, 0.15], atol=2e-3)


def test_move_p_uses_our_ik_not_firmware(rig):
    arm, fw = rig
    assert arm.move_j(robot.READY_JOINTS)
    T = make_transform(top_down_rotation(0.4), (0.32, -0.08, 0.06)) @ invert(robot.T_FLANGE_TCP)
    assert arm.move_p(T)
    got = arm.flange_pose()
    assert np.linalg.norm(got[:3, 3] - T[:3, 3]) < 1e-3
    assert rotation_error(got[:3, :3], T[:3, :3]) < np.radians(0.2)
    assert fw.move_p_frames == 0


def test_gripper_width_and_blocked_grasp(rig):
    arm, fw = rig
    assert arm.set_gripper(0.06)
    assert abs(arm.gripper_width() - 0.06) < 3e-3
    fw.gripper_speed = 0.0  # fingers stall on an object
    assert arm.set_gripper(0.0)
    assert arm.gripper_width() > 0.05


@pytest.mark.parametrize("version,profile", [("S-V1.8-8", "v188"), ("S-V1.8-9", "v189"), (None, "default")])
def test_firmware_auto_detect(version, profile):
    channel = f"ddc_{uuid.uuid4().hex[:8]}"
    with FakePiperX(channel, software_version=version):
        assert detect_firmware(channel, "virtual", timeout=0.5) == profile
