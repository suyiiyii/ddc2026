"""Geometry fast layer: table plane, height map, arm cut-out, objects from what stands above the table (YOLOE only
splits touching ones and adds flat ones), and object permanence driven by the height map. A synthetic camera looks
straight down at boxes; one test runs the real YOLOE on the sim scene when the ONNX is there."""

from types import SimpleNamespace

import numpy as np
import pytest

from ddc import robot
from ddc.geometry import make_transform
from ddc.geomperception import GeometryFastPerception
from ddc.interfaces import CameraIntrinsics, RGBDFrame
from ddc.occupancy import HeightMap, arm_line, arm_points, base_xyz, fit_plane, height
from ddc.perception import Detection, Located
from ddc.skills import Workspace
from ddc.world import MISS_LIMIT, Segment, WorldModel
from ddc.yoloe import ONNX_PATH

K = CameraIntrinsics(320, 240, 300.0, 300.0, 159.5, 119.5)
CAM_Z = 0.5
# Straight down from (0.3, 0, 0.5): camera x -> base -y, camera y -> base -x, camera z -> base -z.
T_DOWN = make_transform(np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]]), (0.3, 0.0, CAM_Z))
TABLE = (230, 200, 160)


class Bench:
    """Boxes (x0, x1, y0, y1, height, rgb) and discs (cx, cy, r, height, rgb) on a table seen from straight above;
    ``holes``: pixel boxes with no depth."""

    def __init__(self, *boxes):
        self.boxes, self.holes = list(boxes), []
        v, u = np.mgrid[0 : K.height, 0 : K.width].astype(float)
        self.ray_x, self.ray_y = -(v - K.cy) / K.fy, -(u - K.cx) / K.fx  # base xy per metre of depth, minus the camera

    def read(self) -> RGBDFrame:
        depth = np.full((K.height, K.width), CAM_Z, np.float32)
        rgb = np.empty((K.height, K.width, 3), np.uint8)
        rgb[:] = TABLE
        for b in sorted(self.boxes, key=lambda b: b[-2]):  # higher ones last: they hide lower ones
            m = self.pixels(*b[:-1])
            depth[m], rgb[m] = CAM_Z - b[-2], b[-1]
        for v0, v1, u0, u1 in self.holes:
            depth[v0:v1, u0:u1] = 0.0
        return RGBDFrame(rgb, depth, K, 0.0)

    def pixels(self, *shape) -> np.ndarray:
        """Pixels of a box (x0, x1, y0, y1, height) or a disc (cx, cy, r, height)."""
        d = CAM_Z - shape[-1]
        x, y = 0.3 + self.ray_x * d, self.ray_y * d
        if len(shape) == 4:
            return np.hypot(x - shape[0], y - shape[1]) < shape[2]
        x0, x1, y0, y1 = shape[:4]
        return (x >= x0) & (x < x1) & (y >= y0) & (y < y1)


class Arm:  # parked out of the way: flange over the base, TCP 0.23 m up (no joints to turn: FK is fixed)
    def flange_pose(self):
        return make_transform(np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]), (0.22, 0.0, 0.23)) @ np.linalg.inv(robot.T_FLANGE_TCP)

    def joint_angles(self):
        return np.zeros(6)

    def fk(self, q):
        return self.flange_pose()


def _layer(bench, dets=()):
    det = SimpleNamespace(infer=lambda rgb: list(dets() if callable(dets) else dets))
    return GeometryFastPerception(WorldModel(), bench, det, T_DOWN, Arm(), Workspace())


RED, BLUE = (200, 30, 30), (30, 30, 200)


def test_table_plane_and_height_map():
    rng = np.random.default_rng(0)
    xy = rng.uniform(0.1, 0.5, (5000, 2))
    z = 0.01 * xy[:, 0] - 0.004 + rng.normal(0, 0.0005, 5000)  # tilted 1 cm/m, 4 mm low
    pts = np.c_[xy, z]
    pts[:300, 2] += 0.03  # objects on it
    a, b, c = fit_plane(pts)
    assert abs(a - 0.01) < 1e-3 and abs(b) < 1e-3 and abs(c + 0.004) < 5e-4

    frame = Bench((0.30, 0.34, -0.02, 0.02, 0.03, RED)).read()
    xyz = base_xyz(frame, T_DOWN)
    assert np.allclose(xyz[119, 159], [0.3, 0.0, 0.03], atol=2e-3)  # the box top under the camera
    hm = HeightMap()
    h = height(xyz, np.zeros(3)).ravel()
    d = frame.depth_m.ravel()
    assert hm.update(xyz.reshape(-1, 3)[:, :2], h, d).any()
    assert not hm.update(xyz.reshape(-1, 3)[:, :2], h, d).any()  # same frame again: nothing changed
    box = hm.index(np.array([[0.32, 0.0]]))[0]
    assert abs(hm.height.ravel()[box] - 0.03) < 1e-3
    keep = np.linalg.norm(xyz.reshape(-1, 3)[:, :2] - [0.32, 0.0], axis=1) > 0.05  # the box's spot unseen now
    assert not hm.update(xyz.reshape(-1, 3)[keep, :2], h[keep], d[keep]).any()
    assert not hm.seen.ravel()[box] and abs(hm.height.ravel()[box] - 0.03) < 1e-3  # unknown keeps its last reading


def test_arm_is_cut_out_from_its_pose():
    line = arm_line(Arm())
    pts = np.array([[0.05, 0.0, 0.02],  # the base housing
                     [0.15, 0.01, 0.18],  # a link between the base and the flange
                     [0.22, 0.0, 0.20],  # the gripper
                     [0.22, 0.0, 0.03],  # a cup under the parked gripper: well below the arm
                     [0.30, 0.20, 0.03]])  # an object off to the side
    assert arm_points(pts, line).tolist() == [True, True, True, False, False]
    xyz = pts.reshape(1, -1, 3)
    assert np.isnan(height(xyz, np.zeros(3), line)[0, :3]).all()


def test_touching_objects_split_by_yoloe_seeds_parts_of_one_do_not():
    bench = Bench((0.28, 0.32, -0.04, 0.0, 0.03, RED), (0.28, 0.32, 0.0, 0.04, 0.03, BLUE))  # touching, same height
    red, blue = bench.pixels(0.28, 0.32, -0.04, 0.0, 0.03), bench.pixels(0.28, 0.32, 0.0, 0.04, 0.03)
    fp = _layer(bench, [Detection("a", (0, 0, 1, 1), 0.5, red), Detection("b", (0, 0, 1, 1), 0.4, blue)])
    assert len(_layer(bench).step()) == 1  # depth alone: one region
    ids = fp.step()
    assert len(ids) == 2
    ys = sorted(fp.world.get(i).position[1] for i in ids)
    assert ys[0] == pytest.approx(-0.02, abs=0.006) and ys[1] == pytest.approx(0.02, abs=0.006)
    # One red box that YOLOE sees as two halves (a part each): same colour, same height -> one object.
    one = Bench((0.28, 0.32, -0.04, 0.04, 0.03, RED))
    halves = [one.pixels(0.28, 0.32, -0.04, 0.0, 0.03), one.pixels(0.28, 0.32, 0.0, 0.04, 0.03)]
    ids = _layer(one, [Detection("a", (0, 0, 1, 1), 0.5, halves[0]), Detection("b", (0, 0, 1, 1), 0.4, halves[1])]).step()
    assert len(ids) == 1


def _seeded(bench, *shapes):
    return _layer(bench, [Detection(str(i), (0, 0, 1, 1), 0.5 - 0.1 * i, bench.pixels(*sh)) for i, sh in enumerate(shapes)])


def test_identical_touching_objects_stay_two_when_geometry_says_so():
    # Two identical red tapes touching: same colour, same height, but they meet at a narrow neck.
    a, b = (0.30, -0.0325, 0.0325, 0.025), (0.30, 0.0325, 0.0325, 0.025)
    tapes = Bench((*a, RED), (*b, RED))
    assert len(_layer(tapes).step()) == 1  # depth alone: one region
    assert len(_seeded(tapes, a, b).step()) == 2
    # Two identical boxes joined by a low ledge of the same colour: the cut runs along the valley.
    l, r, ledge = (0.28, 0.32, -0.05, -0.01, 0.03), (0.28, 0.32, 0.01, 0.05, 0.03), (0.29, 0.31, -0.01, 0.01, 0.008)
    pair = Bench((*l, RED), (*r, RED), (*ledge, RED))
    assert len(_seeded(pair, l, r).step()) == 2
    # Known limit: identical boxes pressed flush (no valley, no neck, same colour) are one object.
    flush = (0.28, 0.32, -0.04, 0.0, 0.03), (0.28, 0.32, 0.0, 0.04, 0.03)
    assert len(_seeded(Bench((*flush[0], RED), (*flush[1], RED)), *flush).step()) == 1


def test_known_touching_objects_survive_a_yoloe_miss():
    """Two touching boxes told apart by YOLOE; then YOLOE misses one while something changes elsewhere: both stay
    (their footprints seed the split), and the new thing is added."""
    red, blue = (0.28, 0.32, -0.04, 0.0, 0.03), (0.28, 0.31, 0.0, 0.02, 0.03)
    bench = Bench((*red, RED), (*blue, BLUE))
    dets = [Detection("a", (0, 0, 1, 1), 0.5, bench.pixels(*red)), Detection("b", (0, 0, 1, 1), 0.4, bench.pixels(*blue))]
    cur = list(dets)
    fp = _layer(bench, lambda: cur)
    start = set(fp.step())
    assert len(start) == 2
    cur[:] = dets[:1]  # the blue box's score dips under the threshold
    bench.boxes.append((0.40, 0.44, -0.15, -0.11, 0.03, BLUE))  # someone puts something down elsewhere
    for _ in range(MISS_LIMIT + 2):
        fp.step()
    assert start <= {t.id for t in fp.world.objects()} and len(fp.world.objects()) == 3


def test_flat_object_comes_from_yoloe():
    bench = Bench((0.30, 0.34, -0.10, -0.06, 0.03, RED), (0.36, 0.40, 0.05, 0.15, 0.002, BLUE))  # a box and 2 mm tweezers
    flat = bench.pixels(0.36, 0.40, 0.05, 0.15, 0.002)
    box = bench.pixels(0.30, 0.34, -0.10, -0.06, 0.03)
    assert len(_layer(bench).step()) == 1  # depth alone: only the box
    fp = _layer(bench, [Detection("box", (0, 0, 1, 1), 0.6, box), Detection("tweezers", (0, 0, 1, 1), 0.3, flat)])
    ids = fp.step()
    assert len(ids) == 2  # the box once (its YOLOE mask is no extra object), the tweezers from YOLOE
    t = min((fp.world.get(i) for i in ids), key=lambda t: t.located.top_z)
    assert t.position[:2] == pytest.approx([0.38, 0.10], abs=0.01)


def test_flat_object_put_down_on_a_still_bench_is_seen():
    """2 mm tweezers do not change the height map; their colour does."""
    bench = Bench((0.30, 0.34, -0.10, -0.06, 0.03, RED))
    tweezers = (0.36, 0.40, 0.05, 0.15, 0.002)
    dets = [Detection("box", (0, 0, 1, 1), 0.6, bench.pixels(0.30, 0.34, -0.10, -0.06, 0.03))]
    fp = _layer(bench, lambda: dets)
    fp.step()
    fp.step()
    bench.boxes.append((*tweezers, BLUE))
    dets.append(Detection("tweezers", (0, 0, 1, 1), 0.3, bench.pixels(*tweezers)))
    fp.step()
    assert len(fp.world.objects()) == 2
    fp.step()
    assert fp.skipped == 2  # and then still again


def test_full_pass_catches_what_no_change_shows(monkeypatch):
    bench = Bench((0.30, 0.34, -0.10, -0.06, 0.03, RED))
    tweezers = (0.36, 0.40, 0.05, 0.15, 0.002)
    bench.boxes.append((*tweezers, TABLE))  # table-coloured and flat: neither height nor colour shows it
    dets = []
    fp = _layer(bench, lambda: dets)
    fp.step()
    dets.append(Detection("tweezers", (0, 0, 1, 1), 0.3, bench.pixels(*tweezers)))  # YOLOE picks it up later
    fp.step()
    assert len(fp.world.objects()) == 1
    monkeypatch.setattr(fp, "_full_at", fp._full_at - 60)  # FULL_EVERY_S later
    fp.step()
    assert len(fp.world.objects()) == 2


def test_still_bench_keeps_objects_without_work_and_holes_are_not_gone():
    bench = Bench((0.30, 0.34, -0.10, -0.06, 0.03, RED), (0.30, 0.34, 0.06, 0.10, 0.02, BLUE))
    fp = _layer(bench)
    ids = fp.step()
    version = fp.world.version
    for _ in range(5):
        fp.step()
    assert fp.skipped == 5 and fp.world.version == version  # nothing changed: no segmentation, no update
    bench.holes = [(0, 240, 0, 158)]  # half the frame reads no depth (y > 0: the blue box's side)
    bench.boxes.append((0.40, 0.44, -0.05, -0.01, 0.03, BLUE))  # and something new elsewhere: a changed step
    for _ in range(MISS_LIMIT + 2):
        fp.step()
    assert {t.id for t in fp.world.objects()} >= set(ids)  # unseen is unknown, not empty
    assert len(fp.world.objects()) == 3


def test_object_taken_away_is_gone():
    bench = Bench((0.30, 0.34, -0.10, -0.06, 0.03, RED), (0.30, 0.34, 0.06, 0.10, 0.02, BLUE))
    fp = _layer(bench)
    red, blue = sorted(fp.step(), key=lambda i: fp.world.get(i).position[1])
    bench.boxes.pop(0)  # someone took the red box
    for _ in range(MISS_LIMIT + 1):
        fp.step()
    assert fp.world.get(red) is None and fp.world.get(blue) is not None
    assert fp.skipped >= 1  # and once it is gone the bench is still again


def test_piece_of_an_object_goes_once_the_whole_is_seen():
    bench = Bench((0.26, 0.36, -0.02, 0.02, 0.03, RED))  # a 10 cm bar
    v = int(K.cy - (0.31 - 0.3) * K.fy / (CAM_Z - 0.03))  # image row of its middle
    bench.holes = [(v - 8, v + 8, 0, K.width)]  # cut in two (the arm's shadow, a sensor stripe)
    fp = _layer(bench)
    assert len(fp.step()) == 2
    bench.holes = []
    for _ in range(MISS_LIMIT + 1):
        fp.step()
    (t,) = fp.world.objects()
    assert t.located.length == pytest.approx(0.10, abs=0.01)


def test_observe_counts_misses_only_where_the_spot_is_empty():
    w = WorldModel()
    s = Segment(Located(np.array([0.3, 0.0, 0.03]), 0.03, 100, 0.04, 0.04), (0, 0, 1, 1), None, np.zeros(14))
    (k,) = w.observe([s], "t")
    for _ in range(MISS_LIMIT + 2):
        w.observe([], "t", absent=lambda t: False)  # the segmenter lost it but its spot is still taken
    assert w.get(k) is not None and w.get(k).missed == 0
    for _ in range(MISS_LIMIT):
        w.observe([], "t", absent=lambda t: True)
    assert w.get(k) is None


@pytest.mark.skipif(not ONNX_PATH.exists(), reason="YOLOE ONNX not fetched (scripts/fetch_yoloe_onnx.sh)")
def test_geometry_layer_finds_the_real_scene_and_keeps_it_after_the_arm_moves():
    from ddc.backend import open_rig
    from ddc.yoloe import YoloeDetector

    rig = open_rig("sim", scene="real")
    try:
        rig.world.settle(0.3)
        rig.arm.move_j(np.zeros(6))
        fp = GeometryFastPerception(WorldModel(), rig.cameras["overhead"], YoloeDetector(), rig.T_base_overhead(), rig.arm, Workspace())
        start = set(fp.step())
        assert len(start) >= 8  # 9 on the bench (tweezers are flat: YOLOE's); 9/9 in scripts/eval_perception.py 2026-12-06
        truth = [rig.world.object_pose(o.name)[:2, 3] for o in rig.world.cfg.objects]
        for i in start:  # every object is one of the bench objects
            assert min(np.linalg.norm(fp.world.get(i).position[:2] - p) for p in truth) < 0.10
        for q in (robot.READY_JOINTS, np.r_[0.6, robot.READY_JOINTS[1:]], np.r_[-0.6, robot.READY_JOINTS[1:]], np.zeros(6)):
            rig.arm.move_j(q)
            fp.step()
        for _ in range(4):
            fp.step()
        objs = fp.world.objects()
        assert start <= {t.id for t in objs}  # nothing lost over a round of the arm
        assert len(objs) <= len(rig.world.cfg.objects)  # and no phantoms (arm pieces, fragments)
    finally:
        rig.close()
