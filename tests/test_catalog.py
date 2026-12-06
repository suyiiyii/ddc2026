"""Catalog fast layer (DDC_FAST=catalog): the catalog file, the vision LLM's answer, 3D from a box in any view (and
the ray fallback without depth), identity by place not by the model's word, 未登记 bumps, fixtures never picked."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from ddc import catalog
from ddc.agent import _not_graspable
from ddc.geometry import make_transform
from ddc.interfaces import RGBDFrame
from ddc.skills import Workspace
from ddc.world import WorldModel
from tests.test_geometry_world import CAM_Z, K, T_DOWN, Arm, Bench

TAPE = catalog.Entry("tape", "胶带", "tape", "a ring", (0.07, 0.07, 0.02), ("红胶带",))
BIG = catalog.Entry("tape_big", "大胶带", "tape", "a ring", (0.07, 0.07, 0.02))
CABINET = catalog.Entry("cab", "抽屉柜", "cabinet", "drawers", (0.34, 0.16, 0.28), graspable=False, fixture=True)


def test_catalog_file_loads_and_rejects_bad_entries(tmp_path):
    entries = catalog.load()  # the bench's own list
    assert len({e.id for e in entries}) == len(entries) and all(min(e.size_m) > 0 for e in entries)
    assert {e.id for e in entries if e.fixture} and not any(e.fixture and e.graspable for e in entries)
    p = tmp_path / "c.json"
    for bad in ([{"id": "a", "name": "甲", "size_m": [0.1, 0.1, 0.1]}] * 2,
                [{"id": "a", "name": "甲", "size_m": [0.1, 0.1]}],
                [{"id": "a", "name": "甲", "size_m": [0.1, 0.1, 0.1], "fixture": True}]):  # a fixture is graspable by default
        p.write_text(json.dumps({"items": bad}))
        with pytest.raises(ValueError):
            catalog.load(p)


def test_sim_catalog_reuses_real_entries_with_scene_sizes():
    out = {e.id: e for e in catalog.for_scene([("drawer_cabinet", (0.3, 0.1, 0.2)), ("red_tape", (0.07, 0.07, 0.02)), ("thing_x", (0.1, 0.1, 0.1))])}
    assert out["drawer_cabinet"].name == "抽屉柜" and out["drawer_cabinet"].size_m == (0.3, 0.1, 0.2)
    assert out["drawer_cabinet"].graspable and not out["drawer_cabinet"].fixture  # the sim has no fixtures
    assert out["red_tape"].name == "红胶带" and out["thing_x"].name == "thing x"


def test_parse_vlm_answer():
    text = '```json\n{"found": [{"id": "tape", "bbox_2d": [100, 200, 300, 400]}, {"id": "ghost", "bbox_2d": [0, 0, 9, 9]},' \
           ' {"id": "tape", "bbox_2d": [5, 5, 5, 900]}, {"id": "cab"}], "absent": ["cab", "nope"]}\n```'
    found, absent = catalog.parse(text, [TAPE, CABINET], 640, 480)
    assert found == [("tape", (64, 96, 192, 192))]  # unknown id, degenerate and box-less items dropped
    assert absent == {"cab"}
    assert catalog.parse("no json", [TAPE], 640, 480) == ([], set())


def test_find_one_box_per_object_without_thinking():
    sent = {}

    def ask(img, prompt, body_extra=None):
        sent.update(prompt=prompt, extra=body_extra)
        return '{"found": [{"id": "tape", "bbox_2d": [100, 100, 300, 300]}, {"id": "tape", "bbox_2d": [110, 100, 300, 310]},' \
               ' {"id": "tape", "bbox_2d": [600, 600, 800, 800]}]}'

    found, _ = catalog.find(SimpleNamespace(_ask=ask), np.zeros((480, 640, 3), np.uint8), [TAPE])
    assert [k for k, _ in found] == ["tape", "tape"]  # the second box over the first is the same object; two tapes stay two
    assert sent["extra"] == {"enable_thinking": False} and "tape: 胶带; a ring" in sent["prompt"]


def _bbox(m):
    vs, us = np.nonzero(m)
    return (int(us.min()), int(vs.min()), int(us.max()) + 1, int(vs.max()) + 1)


def test_lift_top_down_ring_flat_card_and_no_depth():
    bench = Bench((0.27, 0.33, 0.05, 0.11, 0.03, (200, 30, 30)))
    bench.rings.append((0.32, -0.08, 0.035, 0.02, 0.02, (140, 80, 30)))
    f = bench.read()
    box = _bbox(bench.pixels(0.27, 0.33, 0.05, 0.11, 0.03))
    pad = lambda b, p=6: (b[0] - p, b[1] - p, b[2] + p, b[3] + p)  # a VLM box is loose
    loc = catalog.lift(f, T_DOWN, pad(box), TAPE)
    np.testing.assert_allclose(loc.position, [0.30, 0.08, 0.03], atol=0.004)
    assert 0.05 < loc.length < 0.065  # locate erodes the edge by 2 px
    ring = catalog.lift(f, T_DOWN, pad(_bbox(bench.pixels(0.32, -0.08, 0.035, 0.02))), TAPE)
    np.testing.assert_allclose(ring.position[:2], [0.32, -0.08], atol=0.004)  # centre in the hole, the table there not counted
    assert ring.top_z == pytest.approx(0.02, abs=0.002)
    # Flat (a card): nothing clears the background, the whole box is it.
    card = catalog.lift(f, T_DOWN, (40, 40, 80, 70), TAPE)
    assert card is not None and card.top_z < 0.003
    # Clear plastic: no depth in the box, the ray through its centre meets the table at half the entry's height.
    f.depth_m[40:70, 40:80] = 0
    clear = catalog.lift(f, T_DOWN, (40, 40, 80, 70), TAPE)
    ray = T_DOWN[:3, :3] @ np.array([(60 - K.cx) / K.fx, (55 - K.cy) / K.fy, 1.0])
    expect = T_DOWN[:3, 3] + ray * (0.01 - CAM_Z) / ray[2]
    np.testing.assert_allclose(clear.position, [*expect[:2], 0.02], atol=1e-6)
    assert clear.n_points == 0


def test_lift_side_view_needs_no_table_plane():
    # A camera looking horizontally at a box standing 0.4 m away on a wall 0.6 m away: no table in view at all.
    W, H = K.width, K.height
    depth = np.full((H, W), 0.6, np.float32)
    depth[80:160, 120:200] = 0.4
    f = RGBDFrame(np.zeros((H, W, 3), np.uint8), depth, K, 0.0)
    T_side = make_transform(np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]), (0.0, 0.0, 0.2))  # cam z -> base x
    loc = catalog.lift(f, T_side, (110, 70, 210, 170), CABINET)
    assert loc.position[0] == pytest.approx(0.4, abs=0.003)  # the box's face, not the wall behind it
    assert abs(loc.position[1] - (-(160 - K.cx) / K.fx * 0.4)) < 0.01


class Camera:
    def __init__(self, bench):
        self.bench = bench

    def read(self):
        return self.bench.read()


def _layer(bench, answers):
    """A catalog layer whose vision LLM answers ``answers()`` (a list of (entry id, base-frame shape)) in turn."""
    def ask(img, prompt, body_extra=None):
        found = []
        for k, shape in answers():
            x0, y0, x1, y1 = _bbox(bench.pixels(*shape))
            found.append({"id": k, "bbox_2d": [round(v * 1000 / s) for v, s in ((x0 - 4, K.width), (y0 - 4, K.height), (x1 + 4, K.width), (y1 + 4, K.height))]})
        return json.dumps({"found": found})

    world = WorldModel()
    fl = catalog.CatalogFastPerception(world, Camera(bench), None, T_DOWN, Arm(), Workspace(), vlm=SimpleNamespace(_ask=ask),
                                       entries=[TAPE, BIG, CABINET])
    return world, fl


def _call(fl):
    assert fl.settle(5.0)


def test_identity_is_place_not_the_models_word_and_unregistered_bumps():
    bench = Bench((0.27, 0.33, 0.05, 0.11, 0.03, (200, 30, 30)), (0.30, 0.38, -0.12, -0.04, 0.05, (30, 30, 200)))
    say = ["tape"]
    world, fl = _layer(bench, lambda: [(say[0], (0.27, 0.33, 0.05, 0.11, 0.03))])
    _call(fl)
    (t,) = world.objects()
    assert (t.name, t.pending, t.category, t.attributes["aliases"]) == ("胶带", False, "tape", ["红胶带"])
    assert t.located.length == pytest.approx(0.07)  # sizes from the catalog
    assert fl.unregistered == []  # the blue box: seen once, not yet reported
    say[0] = "tape_big"  # the next call calls it something else: same object, same name
    _call(fl)
    (t2,) = world.objects()
    assert (t2.id, t2.name, t2.category) == (t.id, "胶带", "tape")
    assert len(fl.unregistered) == 1  # the blue box, at the same spot twice: 未登记, never an object
    np.testing.assert_allclose(fl.unregistered[0]["position_m"], [0.34, -0.08], atol=0.01)
    assert any(e["kind"] == "unregistered" for e in world.events)
    _call(fl)
    assert len(fl.unregistered) == 1  # reported once


def test_step_does_not_wait_for_the_catalog_call():
    bench = Bench((0.27, 0.33, 0.05, 0.11, 0.03, (200, 30, 30)))
    import threading
    gate = threading.Event()

    def answers():
        gate.wait(5.0)
        return [("tape", (0.27, 0.33, 0.05, 0.11, 0.03))]

    world, fl = _layer(bench, answers)
    assert fl.step() == [] and fl.refreshing  # back at once; the call runs in the background
    gate.set()
    fl._job.join(5.0)
    assert [t.name for t in world.objects()] == ["胶带"]


def test_fixture_and_thin_items_are_not_picked():
    t = SimpleNamespace(name="抽屉柜", attributes={"fixture": True, "graspable": False})
    assert "固定设施" in _not_graspable(t)
    assert "抓不了" in _not_graspable(SimpleNamespace(name="镊子", attributes={"graspable": False}))
    assert _not_graspable(SimpleNamespace(name="胶带", attributes={"graspable": True})) is None
    assert _not_graspable(SimpleNamespace(name="A", attributes={})) is None  # other fast layers: no catalog, no verdict


def test_a_call_that_spans_a_pick_is_dropped():
    import threading
    bench = Bench((0.27, 0.33, 0.05, 0.11, 0.03, (200, 30, 30)))
    gate = threading.Event()
    gate.set()

    def answers():
        gate.wait(5.0)
        return [("tape", (0.27, 0.33, 0.05, 0.11, 0.03))]

    world, fl = _layer(bench, answers)
    _call(fl)
    (t,) = world.objects()
    gate.clear()
    fl.refresh(bench.read(), T_DOWN)  # the model looks at the bench with the tape still on it...
    world.hold(t.id)  # ...while the arm picks it up
    bench.boxes.clear()
    gate.set()
    fl._job.join(5.0)
    assert [x.id for x in world.objects()] == [t.id]  # no ghost tape where it lay
    assert fl._again  # the next step looks again
