"""YOLOE fast layer: mask clean-up, what counts as the arm or off the bench, and (when the ONNX is there) the real
model on a sim frame."""

from types import SimpleNamespace

import numpy as np
import pytest

from ddc import robot
from ddc.geometry import make_transform
from ddc.perception import Detection, Located
from ddc.skills import Workspace
from ddc.world import Segment, WorldModel, YoloeFastPerception
from ddc.yoloe import ONNX_PATH


def _mask(x0, y0, x1, y1, shape=(100, 100)):
    m = np.zeros(shape, bool)
    m[y0:y1, x0:x1] = True
    return m


FORWARD = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])  # gripper pointing +x (park: joints all 0)
DOWN = np.diag([1.0, -1.0, -1.0])  # gripper pointing at the table


class FakeArm:
    def __init__(self, tcp, R=FORWARD):
        self.T = make_transform(R, tcp) @ np.linalg.inv(robot.T_FLANGE_TCP)

    def flange_pose(self):
        return self.T


def _fp(tcp=(0.22, 0.0, 0.23), dets=(), R=FORWARD):
    det = SimpleNamespace(infer=lambda rgb: list(dets))
    return YoloeFastPerception(WorldModel(), None, det, np.eye(4), FakeArm(tcp, R), Workspace())


def _seg(x, y, top):
    return Segment(Located(np.array([x, y, top]), top, 100), (0, 0, 1, 1), None, np.zeros(14))


def test_masks_drop_background_and_duplicates():
    table = Detection("table", (0, 0, 100, 100), 0.9, _mask(0, 0, 100, 60))  # 60 % of the frame
    a = Detection("box", (10, 10, 40, 40), 0.8, _mask(10, 10, 40, 40))
    part = Detection("lid", (12, 12, 38, 30), 0.7, _mask(12, 12, 38, 30))  # inside a: same object
    b = Detection("cup", (30, 30, 60, 60), 0.6, _mask(30, 30, 60, 60))  # overlaps a a little
    out = _fp(dets=[table, a, part, b]).masks(np.zeros((100, 100, 3), np.uint8))
    assert len(out) == 2
    assert out[0].sum() == 900 and not (out[0] & out[1]).any()  # overlap pixels stay with the better mask
    assert out[1].sum() == 900 - 100


def test_keep_drops_off_bench_and_the_arm():
    fp = _fp(tcp=(0.22, 0.0, 0.23))  # park (sim FK at joints 0: flange (0.10, 0, 0.22), TCP (0.22, 0, 0.23))
    assert fp.keep(_seg(0.30, 0.15, 0.03))  # an object on the bench
    assert not fp.keep(_seg(0.05, 0.0, 0.08))  # the base
    assert not fp.keep(_seg(0.70, 0.0, 0.02))  # far off the reach ring
    assert not fp.keep(_seg(-0.2, 0.3, 0.02))  # behind the arm
    assert not fp.keep(_seg(0.30, 0.0, -0.3))  # the floor
    assert not fp.keep(_seg(0.20, 0.02, 0.22))  # high, along the arm: a link or what it holds
    assert fp.keep(_seg(0.30, 0.20, 0.14))  # high, away from the arm: the top of a pile
    assert fp.keep(_seg(0.24, 0.03, 0.12))  # a tall cup under the parked gripper: well below the arm
    held = _fp(tcp=(0.30, 0.0, 0.14), R=DOWN)  # transit height, holding something
    assert not held.keep(_seg(0.30, 0.01, 0.11))  # the held object's top just under the fingers
    low = _fp(tcp=(0.30, 0.10, 0.06), R=DOWN)  # gripper down at the table
    assert not low.keep(_seg(0.31, 0.11, 0.05)) and low.keep(_seg(0.30, -0.10, 0.03))


def test_carried_object_hanging_below_held_z_is_the_held_one_not_a_new_one():
    """Transit 0.10 (the board's, now the default): a tool gripped 1.5 cm under its top hangs with its top at 0.095,
    under HELD_Z, and gripped near one end its middle lies past the gripper's own 5 cm. While the world model holds it,
    a segment there is that object, from any camera (the overhead, or the wrist camera looking down while carrying)."""
    fp = _fp(tcp=(0.30, 0.0, 0.10), R=DOWN)
    tool = _seg(0.30, 0.06, 0.095)
    assert fp.keep(tool)  # nothing in the hand: an object
    (k,) = fp.world.observe([_seg(0.25, 0.0, 0.03)], "f")
    fp.world.tracks[k].located.length, fp.world.tracks[k].located.width = 0.12, 0.03
    fp.world.hold(k)
    assert not fp.keep(tool)  # carried: the held object
    assert fp.keep(_seg(0.30, -0.08, 0.04))  # a block on the table beside the hand stays an object
    assert fp.keep(_seg(0.50, 0.0, 0.095))  # as high, but beyond the held object's reach of the TCP


@pytest.mark.skipif(not ONNX_PATH.exists(), reason="YOLOE ONNX not fetched (scripts/fetch_yoloe_onnx.sh)")
def test_onnx_fast_layer_finds_the_real_scene_objects():
    from ddc.backend import open_rig
    from ddc.yoloe import YoloeDetector

    rig = open_rig("sim", scene="real")
    try:
        rig.world.settle(0.3)
        rig.arm.move_j(np.zeros(6))
        fp = YoloeFastPerception(WorldModel(), rig.cameras["overhead"], YoloeDetector(), rig.T_base_overhead(), rig.arm, Workspace())
        fp.step()
        objs = fp.world.objects()
        assert len(objs) >= 7  # 9 on the bench; 9/9 in scripts/eval_perception.py on 2026-12-06
        truth = [rig.world.object_pose(o.name)[:2, 3] for o in rig.world.cfg.objects]
        for t in objs:  # every object is one of the bench objects (centre of a 20 cm tool within 10 cm)
            assert min(np.linalg.norm(t.position[:2] - p) for p in truth) < 0.10
    finally:
        rig.close()


@pytest.mark.skipif(not ONNX_PATH.exists(), reason="YOLOE ONNX not fetched (scripts/fetch_yoloe_onnx.sh)")
@pytest.mark.parametrize("layer", ["yoloe", "geometry"])
def test_wrist_camera_as_the_global_view(layer):
    """--overview wrist: the fast layer on the wrist camera from the scan pose, its pose = flange x the calibrated
    T_flange_wrist on every frame. Objects land where they are, the frame's pose is kept with the frame, and a
    look after the arm went elsewhere and back keeps the ids."""
    from ddc import poses
    from ddc.backend import open_rig
    from ddc.yoloe import YoloeDetector

    rig = open_rig("sim", scene="real")
    try:
        rig.world.settle(0.3)
        scan = np.array(poses.SIM_DEFAULTS["scan"])
        rig.arm.move_j(scan)
        T = rig.T_base_wrist()
        from ddc.geomperception import GeometryFastPerception

        cls = YoloeFastPerception if layer == "yoloe" else GeometryFastPerception
        fp = cls(WorldModel(), rig.cameras["wrist"], YoloeDetector(), T, rig.arm, Workspace())
        fp.step()
        objs = fp.world.objects()
        assert len(objs) >= 6  # 9 on the bench, 7 matched with the true pose on 2026-12-06
        truth = [rig.world.object_pose(o.name)[:2, 3] for o in rig.world.cfg.objects]
        for t in objs:
            assert min(np.linalg.norm(t.position[:2] - p) for p in truth) < 0.10
        np.testing.assert_allclose(fp.world.frame_T, T(), atol=1e-9)
        ids = {t.id: t.position.copy() for t in objs}
        rig.arm.move_j(np.zeros(6))
        assert not np.allclose(T(), fp.world.frame_T, atol=1e-3)  # the camera moved with the arm
        rig.arm.move_j(scan)
        fp._full_at = -np.inf  # geometry: a full pass, not "nothing changed"
        fp.step()
        again = {t.id: t.position for t in fp.world.objects()}
        assert set(ids) <= set(again)  # same ids for the same objects (a flickering YOLOE mask may add one; positions jitter ~2.5 cm)
        assert all(t.located.top_z < 0.1 for t in fp.world.objects())  # the gripper's fingers in view are not objects
    finally:
        rig.close()


def test_keep_an_object_under_a_hovering_gripper():
    """Real 12-06: the look pose's TCP is 0.1496 m up (under HELD_Z + 5 cm); a charger 3 cm tall, 3.7 cm off the TCP's xy,
    was dropped as the gripper on every call from there. The gripper is only what stands up near the TCP."""
    look = _fp(tcp=(0.25, 0.0, 0.1496), R=DOWN)
    assert look.keep(_seg(0.234, -0.033, 0.03)) and look.keep(_seg(0.25, 0.01, 0.06))
    assert not look.keep(_seg(0.25, 0.01, 0.12))  # up at the fingers: the gripper (or what it holds)
