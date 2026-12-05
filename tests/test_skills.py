"""L1 v2 on the sim (grasp / release_at / move_to / stop / state), plus taught-pose storage."""

import numpy as np
import pytest

from ddc import poses, robot
from ddc.perception import ColorDetector
from ddc.skills import Skills


@pytest.fixture
def skills(world, tmp_path):
    world.settle(0.3)
    cam = world.cameras["overhead"]
    return Skills(world.arm, cam, cam.true_pose(), ColorDetector(), wrist=world.cameras["wrist"],
                  poses=poses.load(tmp_path / "poses.json"))


OBJECTS = [("red_block", "red"), ("green_block", "green"), ("yellow_block", "yellow"), ("blue_cylinder", "blue")]


def grasp(skills, loc):
    return skills.grasp(loc.position, loc.width, loc.grasp_yaw)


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
    assert st["holding"] and not st["moving"] and st["error"] is None and np.shape(st["tcp_pose"]) == (4, 4)
    assert skills.release_at("hand_over")
    np.testing.assert_allclose(world.arm.joint_angles()[:5], skills.poses["hand_over"][:5], atol=0.05)
    assert world.arm.gripper_width() > 0.04 and not skills.holding
    assert skills.move_to("ready")
    skills.stop()
    assert skills.state()["error"] and not skills.move_to("park")
    world.arm.resume()


def test_poses_roundtrip_and_limits(tmp_path):
    p = tmp_path / "poses.json"
    poses.save("slot_1", robot.READY_JOINTS, p)
    got = poses.load(p)
    np.testing.assert_allclose(got["slot_1"], robot.READY_JOINTS, atol=1e-5)
    assert "hand_over" in got  # sim defaults still present
    with pytest.raises(ValueError):
        poses.save("bad", [0, 0, 0.5, 0, 0, 0], p)  # joint3 must be <= 0
