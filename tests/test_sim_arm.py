import numpy as np
import pytest

from ddc import robot
from ddc.geometry import invert, make_transform, rotation_error, top_down_rotation


def tcp_target(xyz, yaw=0.0):
    """Flange pose that puts the grasp point at ``xyz`` with the gripper pointing down."""
    return make_transform(top_down_rotation(yaw), xyz) @ invert(robot.T_FLANGE_TCP)


def test_ready_pose_points_down_over_table(world):
    T_tcp = world.arm.flange_pose() @ robot.T_FLANGE_TCP
    np.testing.assert_allclose(T_tcp[:3, 3], [0.25, 0.0, 0.15], atol=2e-3)
    assert T_tcp[2, 2] < -0.999  # tool z-axis straight down


def test_move_j_reaches_target(world):
    target = robot.READY_JOINTS + np.array([0.3, -0.1, 0.1, 0.0, 0.2, 0.5])
    assert world.arm.move_j(target)
    np.testing.assert_allclose(world.arm.joint_angles(), target, atol=world.arm.joint_tolerance)


def test_move_j_rejects_out_of_limits(world):
    bad = robot.READY_JOINTS.copy()
    bad[3] = 2.0
    before = world.arm.joint_angles()
    assert not world.arm.move_j(bad)
    np.testing.assert_allclose(world.arm.joint_angles(), before)


# Targets avoid the default objects: move_p has no collision avoidance (neither does the firmware).
@pytest.mark.parametrize("xyz", [(0.18, -0.28, 0.08), (0.30, 0.0, 0.05), (0.40, 0.12, 0.10), (0.25, 0.20, 0.15)])
def test_move_p_reaches_top_down_poses(world, xyz):
    T = tcp_target(xyz, yaw=0.3)
    assert world.arm.move_p(T)
    got = world.arm.flange_pose()
    assert np.linalg.norm(got[:3, 3] - T[:3, 3]) < 3e-3
    assert rotation_error(got[:3, :3], T[:3, :3]) < np.radians(1.0)


def test_move_p_unreachable_returns_false_without_moving(world):
    before = world.arm.joint_angles()
    assert not world.arm.move_p(tcp_target((1.5, 0.0, 0.1)))
    np.testing.assert_allclose(world.arm.joint_angles(), before)


def test_gripper_open_close(world):
    assert world.arm.set_gripper(0.06)
    assert abs(world.arm.gripper_width() - 0.06) < 2e-3
    assert world.arm.set_gripper(0.0)
    assert world.arm.gripper_width() < 2e-3


def test_stop_mid_move_halts_in_place(world):
    arm = world.arm
    start = arm.joint_angles()
    target = start.copy()
    target[0] += 0.8
    steps = [0]

    def hook():  # stop() only sets a flag, so calling it from the step loop is like another thread
        steps[0] += 1
        if steps[0] == 100:
            arm.stop()

    world.add_step_hook(hook)
    assert not arm.move_j(target)
    here = arm.joint_angles()
    assert 0.01 < here[0] - start[0] < 0.5  # stopped partway
    assert not arm.move_j(start) and not arm.set_gripper(0.02)  # refused while halted
    world.settle(0.3)
    np.testing.assert_allclose(arm.joint_angles(), here, atol=0.02)  # held, not drifting on
    arm.resume()
    assert arm.move_j(start)


@pytest.mark.parametrize("move", ["move_l", "move_p"])
def test_move_l_commands_a_straight_line(world, move):
    arm = world.arm
    assert arm.move_p(tcp_target((0.33, -0.22, 0.14), 0.3))
    cmd = []  # where the commanded joints put the TCP (the sim's servo lag adds ~2 mm either way)
    world.add_step_hook(lambda: cmd.append((arm.fk(world.data.ctrl[arm._act]) @ robot.T_FLANGE_TCP)[:3, 3]))
    assert getattr(arm, move)(tcp_target((0.33, -0.22, 0.045), 0.3))
    assert arm.status()["motion_status"] == "REACH_TARGET_POS_SUCCESSFULLY"
    off = max(np.hypot(p[0] - 0.33, p[1] + 0.22) for p in cmd)
    assert off < 5e-4 if move == "move_l" else off > 2e-3  # joint interpolation bows out: why grasps use move_l


def test_stop_while_move_l_plans_reports_emergency_stop(world, monkeypatch):
    arm = world.arm
    solve = arm.solve_ik
    monkeypatch.setattr(arm, "solve_ik", lambda *a, **kw: (arm.stop(), solve(*a, **kw))[1])  # e-stop lands mid-planning
    assert not arm.move_l(tcp_target((0.33, -0.22, 0.10), 0.3))
    assert arm.halted and arm.status()["arm_status"] == "EMERGENCY_STOP"
    arm.resume()
    assert arm.status()["arm_status"] == "NORMAL"
