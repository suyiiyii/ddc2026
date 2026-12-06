"""L1 v2 on the sim (grasp / release_at / move_to / stop / state), plus taught-pose storage."""

import numpy as np
import pytest

from ddc import poses, robot
from ddc.perception import ColorDetector
from ddc.skills import Skills, Workspace


@pytest.fixture
def skills(world, tmp_path):
    world.settle(0.3)
    cam = world.cameras["overhead"]
    return Skills(world.arm, cam, cam.true_pose(), ColorDetector(), wrist=world.cameras["wrist"],
                  poses=poses.load(tmp_path / "poses.json"), workspace=Workspace(r_max=0.42, transit_z=0.14))  # lifts measured at 0.14


OBJECTS = [("red_block", "red"), ("green_block", "green"), ("yellow_block", "yellow"), ("blue_cylinder", "blue")]


def grasp(skills, loc):
    return skills.grasp(loc.aim, loc.width, loc.grasp_yaw)


@pytest.mark.parametrize("name,colour", OBJECTS)
def test_grasp_and_release_at(world, skills, name, colour):
    z0 = world.object_pose(name)[2, 3]
    others = {o.name: world.object_pose(o.name)[:3, 3].copy() for o in world.cfg.objects if o.name != name}
    loc = skills.find(colour).located
    assert grasp(skills, loc)
    world.settle(0.5)
    assert world.object_pose(name)[2, 3] > z0 + 0.06  # lifted and still held
    for other, p in others.items():  # nothing else knocked over
        np.testing.assert_allclose(world.object_pose(other)[:3, 3], p, atol=3e-3, err_msg=other)
    assert skills.release_at((0.33, -0.22, loc.top_z))
    world.settle(0.5)
    p = world.object_pose(name)[:3, 3]
    np.testing.assert_allclose(p[:2], (0.33, -0.22), atol=0.008)
    assert abs(p[2] - z0) < 3e-3  # resting on the table, upright
    assert not skills.holding


def test_grasp_guards(skills):
    red = skills.find("red").located
    assert not skills.release_at((0.3, 0.0, 0.04))  # nothing held
    assert grasp(skills, red)
    assert not grasp(skills, red)  # already holding
    assert not skills.release_at((0.9, 0.0, 0.04))  # out of reach: refused, still held
    assert skills.holding


def test_release_is_judged_with_the_fingers_lifted_clear(world, skills):
    """Pliers (real-owner, 2026-12-06): the fingers stopped short of the opening down on the table, pinned on the
    pliers already lying there, so "not put down", and the agent went back empty-handed to put them down again.
    1 cm up the fingers open fully: put down. Still short all the way up: it came up between them."""
    from ddc.skills import release_height

    red = skills.find("red").located
    assert grasp(skills, red)
    held, status = skills._held_w, world.arm.status
    low = release_height(red.top_z) + 0.005

    def pinned_low():  # fingers read as on the object only at the depth it is let go at
        st = status()
        return {**st, "gripper_width": held} if skills.tcp_pose()[2, 3] < low else st

    world.arm.status = pinned_low
    assert skills.release_at((0.33, -0.22, red.top_z)) and not skills.holding
    assert grasp(skills, skills.find("red").located)
    world.arm.status = lambda: {**status(), "gripper_width": held}  # stuck in the fingers all the way up
    assert not skills.release_at((0.33, -0.10, red.top_z)) and skills.holding


def test_move_to_point_centres_object_in_wrist_camera(skills):
    loc = skills.find("red").located
    assert skills.move_to(loc.position + (0, 0, 0.12))
    frame = skills.wrist.read()
    det = ColorDetector().detect(frame.rgb, "red")[0]
    u, v = det.center
    h, w = frame.rgb.shape[:2]
    assert abs(u - w / 2) < w * 0.1 and abs(v - h / 2) < h * 0.15


def test_release_at_named_pose_state_and_stop(world, skills):
    assert grasp(skills, skills.find("yellow").located)
    st = skills.state()
    assert set(st) == {"arm_status", "motion_status", "joints", "tcp_pose", "gripper_width", "gripper_force", "holding"}
    assert st["holding"] is True and st["arm_status"] == "NORMAL" and st["motion_status"] == "REACH_TARGET_POS_SUCCESSFULLY"
    assert len(st["joints"]) == 6 and len(st["tcp_pose"]) == 6 and all(isinstance(v, float) for v in st["joints"] + st["tcp_pose"])
    np.testing.assert_allclose(st["tcp_pose"][:3], skills.tcp_pose()[:3, 3], atol=1e-3)
    assert abs(abs(st["tcp_pose"][3]) - np.pi) < 0.05  # pointing down: roll ~ pi, as the SDK's move_p examples
    assert 0.003 < st["gripper_width"] < 0.08 and st["gripper_force"] > 0  # fingers squeezing the block
    assert skills.release_at("hand_over")
    np.testing.assert_allclose(world.arm.joint_angles()[:5], skills.poses["hand_over"][:5], atol=0.05)
    assert world.arm.gripper_width() > 0.04 and not skills.holding
    assert skills.move_to("ready")
    skills.stop()
    assert not skills.move_to("park") and skills.state()["arm_status"] == "EMERGENCY_STOP"
    assert skills.resume() and skills.state()["arm_status"] == "NORMAL"
    assert skills.move_to("park") and skills.state()["motion_status"] == "REACH_TARGET_POS_SUCCESSFULLY"


def test_recover_goes_to_ready_or_park_only(skills):
    with pytest.raises(ValueError):
        skills.recover("hand_over")
    assert skills.recover("ready")  # sim arm: no safety region, a plain go_pose


def test_recover_goes_back_inside_then_on_with_go_pose(skills, monkeypatch):
    calls = []
    monkeypatch.setattr(skills, "go_pose", lambda name: calls.append(("go_pose", name)) or len(calls) > 1)
    monkeypatch.setattr(skills.arm, "status", lambda: {"arm_status": "OUTSIDE_SAFETY_BOX"}, raising=False)
    monkeypatch.setattr(skills.arm, "recover", lambda q: calls.append(("recover", tuple(q))) or True, raising=False)
    assert skills.recover("park")
    assert [c[0] for c in calls] == ["go_pose", "recover", "go_pose"]  # the rest the normal way: rise first, no low sweep


def test_unreachable_targets_report_no_solution(skills):
    # Inside the workspace ring but above top-down reach (~0.19 m): our IK finds no solution.
    assert not skills.move_to((0.30, 0.0, 0.25))
    assert skills.state()["arm_status"] == "NO_SOLUTION"
    assert skills.move_to("ready") and skills.state()["arm_status"] == "NORMAL"  # cleared by the next good move
    assert not skills.move_to((0.9, 0.0, 0.05))  # outside the workspace: refused before moving, same reason
    assert skills.state()["arm_status"] == "NO_SOLUTION"


def test_grasp_passes_force_to_the_gripper(world, skills, monkeypatch):
    sent = []
    real = world.arm.set_gripper
    monkeypatch.setattr(world.arm, "set_gripper", lambda w, force=1.0, **kw: sent.append((w, force)) or real(w, force, **kw))
    loc = skills.find("red").located
    assert skills.grasp(loc.position, loc.width, loc.grasp_yaw, force=2.5)
    assert sent[-1] == (0.0, 2.5)  # the closing command carries the grasp force


def test_poses_roundtrip_and_limits(tmp_path):
    p = tmp_path / "poses.json"
    poses.save("slot_1", robot.READY_JOINTS, p)
    got = poses.load(p)
    np.testing.assert_allclose(got["slot_1"], robot.READY_JOINTS, atol=1e-5)
    assert "hand_over" in got  # sim defaults still present
    with pytest.raises(ValueError):
        poses.save("bad", [0, 0, 0.5, 0, 0, 0], p)  # joint3 must be <= 0


def test_resume_failure_returns_false(world, skills, monkeypatch):
    from ddc.real.arm import ArmError

    skills.stop()

    def fail():
        raise ArmError("arm did not re-enable after e-stop")

    monkeypatch.setattr(world.arm, "resume", fail)
    assert skills.resume() is False and skills.state()["arm_status"] == "EMERGENCY_STOP"


def test_failed_lift_fails_the_grasp(world, skills, monkeypatch):
    loc = skills.find("red").located
    calls = []
    move_j = world.arm.move_j
    monkeypatch.setattr(world.arm, "move_j", lambda q, **kw: (calls.append(q), len(calls) < 4 and move_j(q, **kw))[1])  # over, down, slow down, 4th = lift
    assert not grasp(skills, loc)
    assert len(calls) == 4 and skills.holding  # closed on it but not lifted: still in the fingers


def test_own_refusals_do_not_report_a_stale_arm_status(skills):
    assert not skills.move_to((0.30, 0.0, 0.25)) and skills.state()["arm_status"] == "NO_SOLUTION"
    loc = skills.find("red").located
    assert not skills.grasp(loc.position, 0.2, loc.grasp_yaw)  # too wide
    assert skills.state()["arm_status"] == "NORMAL"
    assert not skills.move_to((0.30, 0.0, 0.25))
    assert not skills.grasp(loc.position, loc.width, loc.grasp_yaw, force=-1.0)  # never reaches the SDK
    assert skills.state()["arm_status"] == "NORMAL"
    assert not skills.move_to((0.30, 0.0, 0.25))
    assert not skills.release_at((0.3, 0.0, 0.04))  # nothing held
    assert skills.state()["arm_status"] == "NORMAL"


def test_descent_ends_slowly_and_the_wrist_stays_locked_while_carrying(world, skills):
    """The teammate's execution details: the last SLOW_M of a descent is a move of its own (from ``Approach.near``),
    and while something is held only the yaw it was picked up with is tried, never yaw + pi."""
    from ddc.feasibility import SLOW_M

    loc = skills.find("red").located
    ap = skills.feas.top_down(loc.position[:2], 0.05, 0.3)
    z = lambda q: (world.arm.fk(q) @ robot.T_FLANGE_TCP)[2, 3]
    assert abs(z(ap.near) - z(ap.low) - SLOW_M) < 1e-3
    xy = np.array([0.30, -0.10])
    free = skills.feas.yaws(xy, 0.3)
    assert len(free) == 2 and skills.feas.yaws(xy, 0.3, j6=0.0) == [pytest.approx(0.3)]
    held = skills.feas.top_down(xy, 0.05, 0.3, j6=0.0)
    assert held.yaw == pytest.approx(0.3)


def test_grasp_gives_up_when_the_fingers_hit_something_above_the_slow_part(world, skills, monkeypatch):
    loc = skills.find("red").located
    calls = []
    move_j = world.arm.move_j
    monkeypatch.setattr(world.arm, "move_j", lambda q, **kw: (calls.append(q), len(calls) != 2 and move_j(q, **kw))[1])  # 2nd = to near
    assert not grasp(skills, loc)
    assert len(calls) == 2 and not skills.holding  # never pushed on down to the grip depth


def _log_gripper_and_lifts(world, monkeypatch, status=None):
    """Every set_gripper / move_j in order; ``status``: fake gripper readings once the fingers closed."""
    log, arm = [], world.arm
    set_gripper, move_j, real_status = arm.set_gripper, arm.move_j, arm.status
    monkeypatch.setattr(arm, "set_gripper", lambda w, *a, **k: (log.append(("grip", w)), set_gripper(w, *a, **k))[1])
    monkeypatch.setattr(arm, "move_j", lambda q, **k: (log.append(("move", arm.gripper_width())), move_j(q, **k))[1])
    if status:
        closed = lambda: [e for e in log if e[0] == "grip"][-1:] == [("grip", 0.0)]  # until the next gripper command
        monkeypatch.setattr(arm, "status", lambda: {**real_status(), **(status if closed() else {})})
    return log


def test_empty_grasp_opens_before_it_lifts(world, skills, monkeypatch):
    """Real 12-06 run 20261206-201921: the fingers closed on nothing they could hold and the arm rose and moved on
    closed. A miss is judged down there: the gripper opens first, then rises, and is open at the end."""
    log = _log_gripper_and_lifts(world, monkeypatch)
    assert not skills.grasp((0.30, 0.18, 0.01), 0.03, 0.0)  # bare table
    close = log.index(("grip", 0.0))
    assert log[close + 1][0] == "grip" and log[close + 1][1] > 0.03  # opened right after closing, before any move
    assert all(w > 0.03 for kind, w in log[close + 2:] if kind == "move")  # every move after it with open fingers
    assert not skills.holding and world.arm.gripper_width() > 0.03


def test_thin_wall_pressed_hard_is_held(world, skills, monkeypatch):
    """A 2 mm box wall stops the fingers under the 3 mm width line: the gripper's force says it is clamped."""
    log = _log_gripper_and_lifts(world, monkeypatch, status={"gripper_width": 0.002, "gripper_force": 1.0})
    assert skills.grasp((0.30, 0.18, 0.01), 0.03, 0.0)
    assert skills.holding and skills._held_w == pytest.approx(0.002)
    assert log[log.index(("grip", 0.0)) + 1][0] == "move"  # lifted closed: holding it


def test_closed_on_nothing_with_noise_force_is_empty(world, skills, monkeypatch):
    """The real gripper reads -0.15 / 0.11 N closed on nothing: under the force line, not held."""
    _log_gripper_and_lifts(world, monkeypatch, status={"gripper_width": 0.0005, "gripper_force": -0.15})
    assert not skills.grasp((0.30, 0.18, 0.01), 0.03, 0.0)
    assert not skills.holding


def test_fingertip_floor_is_the_measured_table():
    """Owner 12-06 「去改吧」: the fingertips' lowest is the measured table + 0.5 mm (robot.TABLE_PLANE), not 5 mm over
    an assumed z = 0; it moves with the measurement, under the object where the plane tilts."""
    from ddc.skills import FINGERTIP_BELOW_TCP, grasp_heights

    tip = lambda top, xy=(0.30, 0.0): grasp_heights(top, xy)[0] - FINGERTIP_BELOW_TCP
    assert tip(0.003) == pytest.approx(0.005)  # not measured: 5 mm over z = 0, as before
    for table in (-0.002, 0.002):
        robot.TABLE_PLANE = np.array([0.0, 0.0, table])
        assert tip(table + 0.0008) == pytest.approx(table + robot.TIP_CLEAR_M)
        assert tip(table + 0.0056) == pytest.approx(table + 0.0028)  # flat pliers: half their height, over the table
    robot.TABLE_PLANE = np.array([0.01, 0.0, -0.002])  # tilted: 1 mm at x 0.30
    assert tip(0.0018) == pytest.approx(0.001 + robot.TIP_CLEAR_M)


def test_flat_pliers_are_gripped_on_the_measured_table(tmp_path):
    """A flat 5.6 mm tall thing (real 12-06 u005: flat 斜口钳 refused too_flat): with the table measured the fingertips
    go 2.8 mm over it and lift it (unmeasured, at 5 mm over z = 0, they close on nothing: sim, 12-06)."""
    from ddc.sim.scene import SceneConfig, SimObject
    from ddc.sim.world import SimWorld

    w = SimWorld(SceneConfig(objects=[SimObject("red_block", "box", (0.012, 0.05, 0.0028), (0.85, 0.15, 0.15, 1), (0.30, 0.0))],
                             depth_noise=False))
    try:
        w.settle(0.3)
        cam = w.cameras["overhead"]
        sk = Skills(w.arm, cam, cam.true_pose(), ColorDetector(), wrist=w.cameras["wrist"],
                    poses=poses.load(tmp_path / "poses.json"), workspace=Workspace(r_max=0.42, transit_z=0.14))
        robot.TABLE_PLANE = np.zeros(3)  # the sim table, measured
        loc = sk.find("red").located
        assert grasp(sk, loc)
        w.settle(0.5)
        assert w.object_pose("red_block")[2, 3] > 0.05  # lifted and still held
    finally:
        w.close()
