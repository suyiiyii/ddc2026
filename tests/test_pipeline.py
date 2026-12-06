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
    assert skills.move_to(res.located.position + (0, 0, skills.ws.hover_clearance))
    tip = world.arm.flange_pose() @ robot.T_FLANGE_TCP
    tip_xyz = tip[:3, 3] + tip[:3, 2] * (robot.FINGERTIP_Z - robot.T_FLANGE_TCP[2, 3])
    obj = next(o for o in world.cfg.objects if o.name == name)
    assert np.linalg.norm(tip_xyz[:2] - T[:2, 3]) < 0.01
    clearance = tip_xyz[2] - (T[2, 3] + obj.half_height)
    assert 0.04 < clearance < 0.06
    # Pointing must not have knocked anything over.
    np.testing.assert_allclose(world.object_pose(name)[:3, 3], T[:3, 3], atol=1e-3)


def test_point_refuses_outside_workspace(skills):
    before = skills.arm.joint_angles()
    assert not skills.move_to((0.9, 0.0, 0.07))
    np.testing.assert_allclose(skills.arm.joint_angles(), before)


def test_find_and_point_with_calibrated_extrinsics(world):
    """The on-site flow: hand-eye calibrate first, then localise with the calibrated (not true) pose."""
    from ddc import calib
    from ddc.calibrate import SIM_OVERHEAD_NOMINAL
    from ddc.sim.scene import SceneConfig
    from ddc.sim.world import SimWorld

    cal = SimWorld(SceneConfig(board="gripper", objects=[]))  # same camera mount, board in the gripper
    try:
        res = calib.solve(calib.collect(cal.arm, cal.cameras["overhead"], SIM_OVERHEAD_NOMINAL, n=20), eye_in_hand=False)
    finally:
        cal.close()

    world.settle(0.3)
    skills = Skills(world.arm, world.cameras["overhead"], res.T, ColorDetector())
    T = world.object_pose("red_block")
    found = skills.find("red block")
    np.testing.assert_allclose(found.located.position[:2], T[:2, 3], atol=0.008)
    assert skills.move_to(found.located.position + (0, 0, skills.ws.hover_clearance))
    tip = world.arm.flange_pose() @ robot.T_FLANGE_TCP
    tip_xyz = tip[:3, 3] + tip[:3, 2] * (robot.FINGERTIP_Z - robot.T_FLANGE_TCP[2, 3])
    assert np.linalg.norm(tip_xyz[:2] - T[:2, 3]) < 0.01


def test_locate_aims_inside_a_u_shaped_mask():
    """Pliers seen from above are a U: the centre lies in the gap between the handles (task G): aim elsewhere."""
    from ddc.interfaces import CameraIntrinsics, RGBDFrame
    from ddc.perception import Detection, locate

    intr = CameraIntrinsics(200, 200, 200.0, 200.0, 99.5, 99.5)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = np.diag([1.0, -1.0, -1.0]), (0, 0, 0.5)  # looking straight down from 0.5 m
    mask = np.zeros((200, 200), bool)
    mask[50:150, 60:76] = mask[50:150, 124:140] = mask[134:150, 60:140] = True
    depth = np.where(mask, 0.47, 0.5).astype(np.float32)
    loc = locate(Detection("", (60, 50, 140, 150), 1.0, mask), RGBDFrame(np.zeros((200, 200, 3), np.uint8), depth, intr, 0.0), T)
    u, v = intr.project(np.array([[loc.aim[0], -loc.aim[1], 0.5 - loc.top_z]]))[0]
    assert mask[round(v), round(u)], (u, v)  # a grip aims at the pliers...
    u, v = intr.project(np.array([[loc.position[0], -loc.position[1], 0.5 - loc.top_z]]))[0]
    assert abs(u - 99.5) < 1.5 and abs(v - 99.5) < 1.5  # ...their position is the middle of their footprint, in the gap
    assert abs(loc.top_z - 0.03) < 2e-3


def test_locate_keeps_thin_objects_whole():
    """Tweezers: 5 px wide at the joint, 3 px along the arms. Eroding would leave a speck at the joint."""
    from ddc.interfaces import CameraIntrinsics, RGBDFrame
    from ddc.perception import Detection, locate

    intr = CameraIntrinsics(200, 200, 200.0, 200.0, 99.5, 99.5)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = np.diag([1.0, -1.0, -1.0]), (0, 0, 0.5)
    mask = np.zeros((200, 200), bool)
    mask[99:102, 40:160] = True  # 120 px = 0.30 m at 0.5 m
    mask[98:103, 40:50] = True
    depth = np.where(mask, 0.497, 0.5).astype(np.float32)
    loc = locate(Detection("", (40, 99, 160, 102), 1.0, mask), RGBDFrame(np.zeros((200, 200, 3), np.uint8), depth, intr, 0.0), T)
    assert loc.length > 0.25 and abs(loc.position[0]) < 0.02
