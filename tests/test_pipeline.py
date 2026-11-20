"""End-to-end in sim: overhead RGB-D -> detection -> base-frame position -> arm points at the object."""

import numpy as np
import pytest

from ddc import robot
from ddc.perception import ColorDetector
from ddc.skills import Skills


@pytest.fixture
def skills(world):
    world.settle(0.3)  # let objects come to rest
    cam = world.cameras["overhead"]
    # Ground-truth extrinsics stand in for hand-eye calibration until that step exists.
    return Skills(world.arm, cam, cam.true_pose(), ColorDetector())


QUERIES = {"red_block": "red block", "blue_cylinder": "找蓝色的东西", "green_block": "green", "yellow_block": "黄色方块"}


@pytest.mark.parametrize("name", list(QUERIES))
def test_find_localises_object(world, skills, name):
    res = skills.find(QUERIES[name])
    assert res is not None
    T = world.object_pose(name)
    obj = next(o for o in world.cfg.objects if o.name == name)
    np.testing.assert_allclose(res.located.position[:2], T[:2, 3], atol=0.008)
    assert abs(res.located.top_z - (T[2, 3] + obj.half_height)) < 0.005


def test_find_unknown_returns_none(skills):
    assert skills.find("purple teapot") is None


@pytest.mark.parametrize("name", list(QUERIES))
def test_point_at_hovers_over_object(world, skills, name):
    T = world.object_pose(name)
    res = skills.find(QUERIES[name])
    assert skills.point_at(res.located)
    tip = world.arm.flange_pose() @ robot.T_FLANGE_TCP
    tip_xyz = tip[:3, 3] + tip[:3, 2] * (robot.FINGERTIP_Z - robot.T_FLANGE_TCP[2, 3])
    obj = next(o for o in world.cfg.objects if o.name == name)
    assert np.linalg.norm(tip_xyz[:2] - T[:2, 3]) < 0.01
    clearance = tip_xyz[2] - (T[2, 3] + obj.half_height)
    assert 0.04 < clearance < 0.06
    # Pointing must not have knocked anything over.
    np.testing.assert_allclose(world.object_pose(name)[:3, 3], T[:3, 3], atol=1e-3)


def test_point_refuses_outside_workspace(skills):
    from ddc.perception import Located

    before = skills.arm.joint_angles()
    assert not skills.point_at(Located(position=np.array([0.9, 0.0, 0.02]), top_z=0.02, n_points=10))
    np.testing.assert_allclose(skills.arm.joint_angles(), before)
