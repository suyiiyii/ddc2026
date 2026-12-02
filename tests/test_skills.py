"""Pick / place / photo / hand-over in sim, plus taught-pose storage."""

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


@pytest.mark.parametrize("name,colour", OBJECTS)
def test_pick_and_place(world, skills, name, colour):
    z0 = world.object_pose(name)[2, 3]
    others = {o.name: world.object_pose(o.name)[:3, 3].copy() for o in world.cfg.objects if o.name != name}
    assert skills.pick(skills.find(colour).located)
    world.settle(0.5)
    assert world.object_pose(name)[2, 3] > z0 + 0.06  # lifted and still held
    for other, p in others.items():  # nothing else knocked over
        np.testing.assert_allclose(world.object_pose(other)[:3, 3], p, atol=3e-3, err_msg=other)
    assert skills.place((0.33, -0.22))
    world.settle(0.5)
    p = world.object_pose(name)[:3, 3]
    np.testing.assert_allclose(p[:2], (0.33, -0.22), atol=0.008)
    assert abs(p[2] - z0) < 3e-3  # resting on the table, upright
    assert not skills.holding


def test_pick_guards(skills):
    red = skills.find("red").located
    assert not skills.place((0.3, 0.0))  # nothing held
    assert skills.pick(red)
    assert not skills.pick(red)  # already holding


def test_photo_centres_object(skills):
    frame = skills.photo(skills.find("red").located)
    det = ColorDetector().detect(frame.rgb, "red")[0]
    u, v = det.center
    h, w = frame.rgb.shape[:2]
    assert abs(u - w / 2) < w * 0.1 and abs(v - h / 2) < h * 0.15


def test_hand_over(world, skills):
    assert skills.pick(skills.find("yellow").located)
    assert skills.hand_over()
    np.testing.assert_allclose(world.arm.joint_angles(), skills.poses["hand_over"], atol=0.01)
    assert world.arm.gripper_width() > 0.04 and not skills.holding


def test_poses_roundtrip_and_limits(tmp_path):
    p = tmp_path / "poses.json"
    poses.save("slot_1", robot.READY_JOINTS, p)
    got = poses.load(p)
    np.testing.assert_allclose(got["slot_1"], robot.READY_JOINTS, atol=1e-5)
    assert "hand_over" in got  # sim defaults still present
    with pytest.raises(ValueError):
        poses.save("bad", [0, 0, 0.5, 0, 0, 0], p)  # joint3 must be <= 0
