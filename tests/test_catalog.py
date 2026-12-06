"""Catalog fast layer (DDC_FAST=catalog): the catalog file, the vision LLM's answer, 3D from a box in any view (and
the ray fallback without depth), identity by place not by the model's word, 未登记 bumps, fixtures never picked."""

import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from ddc import catalog
from ddc.agent import _not_graspable
from ddc.geometry import make_transform
from ddc.interfaces import RGBDFrame
from ddc.skills import Workspace
from ddc.world import WorldModel
from tests.test_geometry_world import CAM_Z, T_DOWN, Arm, Bench, K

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


def _shifted(dx):
    T = T_DOWN.copy()
    T[0, 3] += dx  # the same image lifted as from another pose with a few cm of hand-eye error
    return T


def test_one_object_per_entry_whatever_the_view():
    """Real 2026-12-06: the arm moved, the wrist camera saw the bench from other poses and every view lifted the same
    white box a few cm elsewhere: two 白盒子, two 键帽块, two 白色卡片. A count-1 entry's sighting is its known object."""
    bench = Bench((0.27, 0.33, 0.05, 0.11, 0.03, (200, 30, 30)))
    world, fl = _layer(bench, lambda: [("tape", (0.27, 0.33, 0.05, 0.11, 0.03)), ("tape", (0.27, 0.33, -0.11, -0.05, 0.03))])
    _call(fl)
    (t,) = world.objects()  # two boxes for a one-of entry: one object
    for dx in (0.08, -0.12, 0.2):
        fl.T = _shifted(dx)
        _call(fl)
        assert [x.id for x in world.tracks.values()] == [t.id]
    assert world.get(t.id).position[0] == pytest.approx(0.30 + 0.2, abs=0.02)  # it took the new place (after the jump check)


def test_an_entry_of_count_two_keeps_two():
    two = catalog.Entry("tape", "胶带", "tape", "a ring", (0.07, 0.07, 0.02), count=2)
    bench = Bench((0.27, 0.33, 0.05, 0.11, 0.03, (200, 30, 30)), (0.27, 0.33, -0.11, -0.05, 0.03, (200, 30, 30)),
                  (0.40, 0.46, -0.03, 0.03, 0.03, (200, 30, 30)))
    shapes = [(0.27, 0.33, 0.05, 0.11, 0.03), (0.27, 0.33, -0.11, -0.05, 0.03), (0.40, 0.46, -0.03, 0.03, 0.03)]
    world, fl = _layer(bench, lambda: [("tape", s) for s in shapes])
    fl.entries, fl._by_id = [two], {"tape": two}
    _call(fl)
    assert len(world.objects()) == 2  # the third sighting has no room
    a = {t.id: t.position[1] for t in world.objects()}
    fl.T = _shifted(0.04)  # both seen again from another view: still the same two, each the nearest
    _call(fl)
    assert {t.id: t.position[1] for t in world.objects()}.keys() == a.keys()


def test_duplicates_from_before_are_merged_keeping_the_latest():
    bench = Bench((0.27, 0.33, 0.05, 0.11, 0.03, (200, 30, 30)))
    world, fl = _layer(bench, lambda: [("tape", (0.27, 0.33, 0.05, 0.11, 0.03))])
    _call(fl)
    (t,) = world.objects()
    old = catalog.Segment(t.located, t.bbox, t.mask, t.appearance, None, "胶带", 0.9, t.area)
    with world.changed:
        k = world._add(old, "old", 0.0)
    world.tracks[k].category, world.tracks[k].last_seen = "tape", 0.0
    world.tracks[t.id].position[1] += 0.2  # far from the sighting: only the entry ties them
    _call(fl)
    assert [x.id for x in world.tracks.values()] == [t.id]


def test_a_view_change_calls_again():
    bench = Bench((0.27, 0.33, 0.05, 0.11, 0.03, (200, 30, 30)))
    _, fl = _layer(bench, lambda: [("tape", (0.27, 0.33, 0.05, 0.11, 0.03))])
    _call(fl)
    fl.look_changed = lambda *a: (False, False)  # the height map says nothing changed
    n = fl.calls
    fl.step()
    assert not fl.refreshing and fl.calls == n
    fl.T = _shifted(0.02)  # 2 cm: the same view
    fl.step()
    assert not fl.refreshing
    turn = make_transform(np.array([[np.cos(0.2), -np.sin(0.2), 0], [np.sin(0.2), np.cos(0.2), 0], [0, 0, 1.0]]), (0, 0, 0))
    fl.T = turn @ T_DOWN  # 11.5 degrees
    fl.step()
    fl._job.join(5.0)
    assert fl.calls == n + 1
    fl.T = _shifted(0.04) @ np.linalg.inv(T_DOWN) @ turn @ T_DOWN  # then 4 cm
    assert fl._moved(fl.T)


def test_overlay_draws_only_what_this_frame_saw(monkeypatch):
    from ddc.console import Console

    monkeypatch.setenv("DDC_WORLD_MEMORY", "on")  # an object kept while unseen is a memory-mode thing (snapshot mode drops it)
    bench = Bench((0.27, 0.33, 0.05, 0.11, 0.03, (200, 30, 30)), (0.27, 0.33, -0.11, -0.05, 0.03, (30, 30, 200)))
    shapes = [("tape", (0.27, 0.33, 0.05, 0.11, 0.03)), ("tape_big", (0.27, 0.33, -0.11, -0.05, 0.03))]
    world, fl = _layer(bench, lambda: shapes)
    _call(fl)
    shapes.pop()  # the next view no longer shows the big tape: it stays in the world model, unseen here
    _call(fl)
    stale = next(t for t in world.objects() if t.category == "tape_big")
    assert stale.present and stale.frame_seq != world.frame_seq

    def drawn(mode):
        con = SimpleNamespace(agent=SimpleNamespace(world=world, fast=SimpleNamespace(name=mode)), _annotated=None, frames={})
        Console._annotate(con)
        img = cv2.imdecode(np.frombuffer(con.frames["detect"], np.uint8), cv2.IMREAD_COLOR)
        x0, y0, x1, y1 = stale.bbox
        b, g, r = np.moveaxis(img[y0:y1, x0:x1].astype(int), -1, 0)
        return int(((b < 90) & (g > 130) & (r > 200)).sum()) > 20  # the overlay's yellow

    assert drawn("geom") and not drawn("catalog")


REAL = Path(__file__).parent / "data" / "real-wrist-1206"
# The vision LLM's answers on those two frames (qwen4-max, 2026-12-06, t18 ev2), pixel boxes in the 848 x 530 frame.
REAL_ANSWERS = {
    0: [("solder_spool", [551, 122, 637, 205]), ("red_tape", [604, 395, 741, 529]), ("black_tape", [286, 311, 404, 431]),
        ("diagonal_cutters", [150, 295, 291, 482]), ("tweezers", [358, 429, 393, 529]), ("desoldering_pump", [559, 278, 648, 521]),
        ("white_card", [459, 252, 592, 362]), ("drawer_cabinet", [279, 0, 664, 70]), ("dev_board", [40, 83, 242, 267])],
    7: [("solder_spool", [551, 124, 637, 205]), ("red_tape", [287, 311, 406, 431]), ("red_tape", [604, 395, 742, 530]),
        ("diagonal_cutters", [148, 295, 291, 483]), ("desoldering_pump", [559, 278, 648, 521]), ("white_card", [459, 252, 592, 362]),
        ("drawer_cabinet", [279, 0, 667, 69]), ("dev_board", [36, 84, 240, 267])],
}


def test_real_two_views_no_duplicate_objects():
    """The two real wrist frames replayed as two views (the second lifted with 8 cm and 5 degrees of pose error, what the
    arm moving does to hand-eye): every entry keeps at most its count, the colour word flipping (black -> red tape)
    included."""
    from tests.test_geometry_world import _real_frame

    entries = [e for e in catalog.load() if e.id != "amber_tape_large"] + [
        catalog.Entry("red_tape", "红胶带", "tape", "a red ring", (0.1, 0.1, 0.012), count=2)]
    i = [0]

    def ask(img, prompt, body_extra=None):
        return json.dumps({"found": [{"id": k, "bbox_2d": [round(v * 1000 / s) for v, s in zip(b, (848, 530, 848, 530))]}
                                     for k, b in REAL_ANSWERS[i[0]]]})

    cams = {n: _real_frame(n) for n in (0, 7)}
    cam, T0, arm = cams[0]
    world = WorldModel()
    fl = catalog.CatalogFastPerception(world, cam, None, T0, arm, Workspace(), vlm=SimpleNamespace(_ask=ask), entries=entries)
    _call(fl)
    n0 = len(world.objects())
    assert n0 >= 7
    a = np.radians(5)
    err = make_transform(np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]]), (0.08, 0.0, 0.0))
    i[0] = 7
    fl.camera, fl.T = cams[7][0], err @ T0
    _call(fl)
    cats = [t.category for t in world.tracks.values()]
    by = {e.id: e for e in entries}
    assert all(cats.count(c) <= by[c].count for c in set(cats)), cats
    assert len(world.tracks) <= n0 + 1  # at most the second red tape


def test_real_look_pose_keeps_what_lies_under_the_gripper(caplog):
    """Real 2026-12-06 run 20261206-201921: from the console's look pose (TCP 0.1496 m up, under the "gripper down at the
    table" height) the charger and the keycap strip, found by every call, were dropped as the gripper: within 5 cm of the
    TCP's xy. Replayed on a read-only capture from that pose: the open white box under the gripper (6 cm, TCP 3.7 cm off)."""
    import logging

    from ddc.interfaces import CameraIntrinsics
    from ddc.ros_backend import fk

    d = Path(__file__).parent / "data" / "real-wrist-look-1206"
    meta = json.loads((d / "meta.json").read_text())
    k = meta["K"]
    rgb = cv2.imread(str(d / "rgb.jpg"))[..., ::-1].copy()
    depth = cv2.imread(str(d / "depth.png"), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000
    frame = RGBDFrame(rgb, depth, CameraIntrinsics(int(k[0]), int(k[1]), *k[2:]), 0.0)
    F = np.array(meta["T_base_flange"])
    arm = SimpleNamespace(joint_angles=lambda: np.array(meta["joints"]), fk=fk, flange_pose=lambda: F)
    T = F @ np.array(meta["T_flange_wrist"])
    box = catalog.Entry("white_box", "白盒子", "white box", "open white box", (0.15, 0.1, 0.06), graspable=False, container=True)
    fl = catalog.CatalogFastPerception(WorldModel(), None, None, T, arm, Workspace(), entries=[box])
    with caplog.at_level(logging.INFO, logger="ddc.catalog"):
        segs, _, _ = fl.instances_of(frame, T, [("white_box", tuple(meta["white_box"]))])
    assert len(segs) == 1, caplog.text
    assert np.linalg.norm(segs[0].located.position[:2] - [0.28, 0.02]) < 0.03
    assert fl.notes[0].startswith("white_box") and "depth" in fl.notes[0]


def test_a_ghost_the_calls_stop_reporting_is_retired_and_never_blocks(caplog, monkeypatch):
    """Real 2026-12-06 run 20261206-203556: one catalog call saw a 白色卡片 D next to the 斜口钳 J; later calls never
    reported D, yet it stayed (its spot still stood: J) and planning said J was 「被 D（白色卡片）压着」 while J lay free.
    A call that sees D's spot and does not report it is a miss, two in a row and D is gone; meanwhile D counts as an
    obstacle only where the height map stands now, no higher than it reads."""
    import logging

    from ddc import planning
    from ddc.agent import Agent

    monkeypatch.setenv("DDC_WORLD_MEMORY", "on")  # two misses: memory mode (snapshot mode: one, test_snapshot_* below)
    pliers = catalog.Entry("cutters", "斜口钳", "pliers", "blue pliers", (0.16, 0.055, 0.018))
    card = catalog.Entry("white_card", "白色卡片", "white card", "white card", (0.085, 0.055, 0.003))
    J, D = (0.30, 0.46, -0.04, 0.015, 0.012), (0.33, 0.415, -0.075, -0.03, 0.02)
    bench = Bench((*J, (30, 30, 200)), (*D, (240, 240, 240)))  # t0: a white thing on J's edge
    say = [[("cutters", J), ("white_card", D)]]
    world, fl = _layer(bench, lambda: say[0])
    fl.entries, fl._by_id = [pliers, card], {"cutters": pliers, "white_card": card}
    _call(fl)
    j, d = (next(t for t in world.objects() if t.category == k) for k in ("cutters", "white_card"))

    def obstacle(t):
        return Agent._confirmed(SimpleNamespace(world=world, _close={}, _frame_T=lambda: world.frame_T, _table_plane=Agent._table_plane), t,
                                planning.track_points(t, world.frame, T_DOWN, world.frame_seq))

    bench.boxes.pop()  # t1: it is gone; the calls report J only, D's spot shows J and the table
    say[0] = [("cutters", J)]
    with caplog.at_level(logging.INFO, logger="ddc.catalog"):
        _call(fl)
        assert world.get(d.id) is not None and d.missed == 1  # one miss is VLM flakiness
        Pj = planning.track_points(j, world.frame, T_DOWN, world.frame_seq)
        stale = planning.track_points(d, world.frame, T_DOWN, world.frame_seq)  # its old footprint at its old top
        assert planning.covered_by(Pj, {d.id: stale}) == d.id  # what planning said on the board
        Pd = obstacle(d)
        assert planning.covered_by(Pj, {d.id: Pd}) is None  # only J's own height stands there now
        assert (Pd[:, 2] <= np.percentile(Pj[:, 2], 80) + 0.002).all()  # no grip finds D over J either
        assert len(Pd) < len(stale)  # its part on the bare table is gone
        np.testing.assert_array_equal(obstacle(j), Pj)  # J, seen now, is taken whole
        _call(fl)
    assert world.get(d.id) is None and world.get(j.id) is not None  # two calls in a row: D is gone
    assert any(e["kind"] == "gone" and e["id"] == d.id for e in world.events)
    assert f"catalog {d.id} (白色卡片)" in caplog.text and "gone" in caplog.text


def test_an_object_out_of_the_calls_view_is_not_missed():
    """The wrist camera turned away: a call that does not see an object's spot says nothing about it."""
    bench = Bench((0.27, 0.33, 0.05, 0.11, 0.03, (200, 30, 30)))
    say = [[("tape", (0.27, 0.33, 0.05, 0.11, 0.03))]]
    world, fl = _layer(bench, lambda: say[0])
    _call(fl)
    (t,) = world.objects()
    say[0] = []
    fl.T = _shifted(-0.25)  # the frame now covers x < 0.25 m: the tape's spot (x 0.30) is out of it
    for _ in range(3):
        _call(fl)
        assert fl.unseen(t)
    assert world.get(t.id) is not None and t.missed == 0
    fl.T = T_DOWN  # back in view and still not reported: missed, then gone
    for _ in range(2):
        _call(fl)
    assert world.get(t.id) is None


def test_snapshot_drops_a_call_on_a_frame_from_before_it(monkeypatch):
    """Snapshot mode: a catalog call still in flight when the world is rebuilt looked at the bench as it was; its answer is
    dropped and the next call (on a fresh frame) builds the world. One unreported call in view is enough to drop an object."""
    import threading

    monkeypatch.delenv("DDC_WORLD_MEMORY", raising=False)
    bench = Bench((0.27, 0.33, 0.05, 0.11, 0.03, (200, 30, 30)))
    gate = threading.Event()
    gate.set()
    say = [[("tape", (0.27, 0.33, 0.05, 0.11, 0.03))]]

    def answers():
        assert gate.wait(5.0)
        return say[0]

    world, fl = _layer(bench, answers)
    gate.clear()
    fl.refresh(bench.read(), T_DOWN)  # a call on the bench as it is now...
    world.reset()  # ...then a snapshot (an arm action) while it runs
    fl.forget()
    gate.set()
    fl._job.join(5.0)
    assert world.objects() == [] and fl.merged == 0 and fl._again  # its answer did not come back as the world
    assert fl.settle(5.0) and [t.name for t in world.objects()] == ["胶带"]  # the next call, on a fresh frame
    say[0] = []  # the model no longer reports it, its spot in view: gone at once (memory mode: two calls)
    _call(fl)
    assert world.objects() == []


def test_ground_answers_only_for_catalog_targets():
    """Board 12-07 02:47: the teammate's detector boxed the black pen for 焊锡丝; ``ground`` puts our catalog call first."""
    entries = catalog.load()
    calls = []

    def ask(img, text, **kw):
        calls.append(text)
        return '{"found": [{"id": "solder_spool", "bbox_2d": [500, 400, 550, 450]}, {"id": "pen", "bbox_2d": [250, 560, 420, 610]}],' \
               ' "absent": ["scissors"]}'

    vlm, rgb = SimpleNamespace(_ask=ask), np.zeros((530, 848, 3), np.uint8)
    got = catalog.ground(vlm, rgb, "把那个焊锡丝", entries)
    assert [(d.label, d.bbox) for d in got] == [("焊锡丝", (424, 212, 467, 239))] and "absent" in calls[0]
    assert catalog.ground(vlm, rgb, "剪刀", entries) == []  # on the list, not on the desk: not found, no guess
    n = len(calls)
    for q in ("红色把手", "盒子", "抽屉", "工作区", "焊锡丝（不是盒子）", ""):  # not a pickable catalog item: his path, no call
        assert catalog.ground(vlm, rgb, q, entries) is None
    assert len(calls) == n
    assert catalog.named("钳子", entries) == {"diagonal_cutters", "needle_nose_pliers"}


def test_merge_views_dedupes_one_item_and_keeps_distinct_instances():
    from ddc.perception import Located
    from ddc.world import Segment

    def c(k, x, y, off, conf=catalog.CONFIDENCE):
        e = TAPE if k == "tape" else BIG
        return (Segment(Located(np.array([x, y, 0.02]), 0.02, 100), (0, 0, 1, 1), None, np.zeros(14), confidence=conf), None, e, off, k)

    seen = [c("tape", 0.30, 0.08, 0.4), c("tape", 0.32, 0.09, 0.1),  # one tape in two views, 2.2 cm apart: the centred one
            c("tape", 0.30, -0.10, 0.2),  # another tape 18 cm away: its own object
            c("tape_big", 0.31, 0.08, 0.3)]  # another entry at the same spot: not merged
    out = catalog.merge_views(seen)
    assert [(o[2].id, o[3]) for o in out] == [("tape", 0.1), ("tape", 0.2), ("tape_big", 0.3)]
    out = catalog.merge_views([c("tape", 0.30, 0.08, 0.4, conf=0.95), c("tape", 0.32, 0.09, 0.1)])
    assert [o[3] for o in out] == [0.4]  # the more confident wins over the more centred


def test_same_spot_keeps_one_object_and_names_the_other_as_alternative():
    """xsl (12-07 04:13): 卷尺 and 焊锡膏 reported at one spot were one new solder spool: one object, the other its alternative."""
    from ddc.perception import Located
    from ddc.world import Segment

    def c(e, x, y, off, conf=catalog.CONFIDENCE):
        return (Segment(Located(np.array([x, y, 0.02]), 0.02, 100), (0, 0, 1, 1), None, np.zeros(14), confidence=conf), None, e, off, e.id)

    out, also = catalog.same_spot([c(TAPE, 0.30, 0.08, 0.4), c(BIG, 0.31, 0.08, 0.1, conf=0.95), c(TAPE, 0.30, -0.10, 0.2)], 0.02)
    assert [o[2].id for o in out] == ["tape_big", "tape"] and also == [[TAPE.name], []]  # the more confident kept; 18 cm away stays
    out, also = catalog.same_spot([c(TAPE, 0.30, 0.08, 0.4), c(BIG, 0.33, 0.08, 0.1)], 0.02)
    assert len(out) == 2 and also == [[], []]  # 3 cm apart: two objects

    bench = Bench((0.27, 0.33, 0.05, 0.11, 0.03, (200, 30, 30)))
    world, fl = _layer(bench, lambda: [("tape", (0.27, 0.33, 0.05, 0.11, 0.03)), ("tape_big", (0.27, 0.33, 0.05, 0.11, 0.03))])
    fl.same_spot_m = catalog.SAME_SPOT_M  # set by assistant only under DDC_PROFILE=xsl
    _call(fl)
    (t,) = world.objects()
    assert (t.name, t.attributes["also_maybe"]) == ("胶带", [BIG.name])


def test_multi_view_lifts_each_view_with_its_own_pose_and_merges():
    """Three views (the arm turned between them): each view's boxes are lifted with that view's T_base_cam; the tape seen
    in two views is one object, the cabinet seen only from the side view is in the snapshot too, without an outline."""
    bench = Bench((0.27, 0.33, 0.05, 0.11, 0.03, (200, 30, 30)))
    say = [[("tape", (0.27, 0.33, 0.05, 0.11, 0.03))]]
    world, fl = _layer(bench, lambda: say[0])
    fl.forget()
    views = [fl.start_view("center")]
    fl.T = _shifted(0.01)  # the "left" view: the same image, its own pose 1 cm off (under MERGE_M)
    views.append(fl.start_view("left"))
    say[0] = [("cab", (0.27, 0.33, 0.05, 0.11, 0.03))]
    fl.T = _shifted(0.20)  # the "right" view sees the cabinet, 20 cm off where it lifts
    views.append(fl.start_view("right"))
    info = []
    fl.refresh_views(views, done=info.append)
    fl.T = T_DOWN
    fl.step()  # a step while the merge runs: covered by it, no call of its own
    fl._job.join(5.0)
    assert not fl._again and fl.merged == 1
    objs = {t.category: t for t in world.objects()}
    assert set(objs) == {"tape", "cab"}
    assert objs["tape"].position[0] == pytest.approx(0.30, abs=0.02) and objs["tape"].mask is not None  # the centre view's
    assert objs["cab"].position[0] == pytest.approx(0.50, abs=0.02) and objs["cab"].mask is None  # lifted with its own T
    assert info[0]["sightings"] == 3 and info[0]["merged"] == 2 and set(info[0]["views"]) == {"center", "left", "right"}


def test_multi_view_survives_a_failed_view_call():
    bench = Bench((0.27, 0.33, 0.05, 0.11, 0.03, (200, 30, 30)))
    calls = []

    def answers():
        calls.append(1)
        if len(calls) == 2:
            raise catalog.VLMError("timeout")
        return [("tape", (0.27, 0.33, 0.05, 0.11, 0.03))]

    world, fl = _layer(bench, answers)
    views = [fl.start_view("center")]
    views[0]["job"].join(5.0)
    views.append(fl.start_view("left"))
    fl.refresh_views(views)
    fl._job.join(5.0)
    assert [t.category for t in world.objects()] == ["tape"] and not views[1].get("found")
