import hashlib
import json
import math

import numpy as np
import pytest

from ddc.backend import open_rig
from ddc.sim.scene import CLUTTER_CACHE, CLUTTER_SEED, REAL_ASSETS, TABLE_COLOURS, _clutter_catalogue, _spawn


@pytest.fixture(scope="module")
def clutter():
    rig = open_rig("sim", scene="clutter")
    yield rig.world
    rig.close()


def test_clutter_is_a_still_messy_pile(clutter):
    w, d = clutter, clutter.data
    objs = w.cfg.objects
    assert len(objs) >= 20
    for o in objs:
        assert (REAL_ASSETS / o.name / "SOURCE.md").is_file(), o.name
        assert any(p.shape == "mesh" and p.visible for p in o.parts), o.name
    p0 = {o.name: d.body(o.name).xpos.copy() for o in objs}
    q0 = {o.name: d.body(o.name).xquat.copy() for o in objs}
    drift, turn = dict.fromkeys(p0, 0.0), dict.fromkeys(p0, 0.0)
    for _ in range(20):  # 2 s, sampled so a wobble that comes back still counts
        w.settle(0.1)
        for n in p0:
            drift[n] = max(drift[n], float(np.linalg.norm(d.body(n).xpos - p0[n])))
            turn[n] = max(turn[n], 2 * math.degrees(math.acos(min(1.0, abs(float(d.body(n).xquat @ q0[n]))))))
    # Measured 2026-12-05 on seeds 7 / 1 / 2: <= 3.3 mm, <= 5 degrees (slow creep of leaning tools).
    assert max(drift.values()) < 0.005, max(drift, key=drift.get)
    assert max(turn.values()) < 8, max(turn, key=turn.get)
    for o in objs:
        x, y, z = d.body(o.name).xpos
        assert z > 0 and 0.0 < x < 0.7 and abs(y) < 0.5, o.name  # still on the table
        assert np.linalg.norm(d.body(o.name).cvel[3:]) < 0.005, o.name
    m = w.model
    body = lambda g: m.body(m.geom_bodyid[g]).name  # noqa: E731
    contacts = [(body(c.geom1), body(c.geom2), c.dist) for c in d.contact[: d.ncon]]
    assert min(dist for *_, dist in contacts) > -0.002  # no visible interpenetration
    on_table = {b for a, b, _ in contacts if a == "world"} | {a for a, b, _ in contacts if b == "world"}
    stacked = [o.name for o in objs if o.name not in on_table]
    assert len(stacked) >= 3, stacked  # resting only on other objects
    arm = {m.body(i).name for i in range(m.nbody)} - {o.name for o in objs} - {"world"}
    assert not [c for c in contacts if (c[0] in arm) != (c[1] in arm) and "world" not in c[:2]]  # arm is free


def test_default_layout_is_cached():
    """Startup must not re-simulate: the committed cache matches the current spawn poses."""
    saved = json.loads((CLUTTER_CACHE / f"seed_{CLUTTER_SEED}.json").read_text())
    assert saved["key"] == hashlib.sha1(repr(_spawn(_clutter_catalogue(), CLUTTER_SEED)).encode()).hexdigest()


def test_seed_changes_the_layout():
    a, b = (_spawn(_clutter_catalogue(), s) for s in (1, 2))
    assert [o.pose for o in a] != [o.pose for o in b]
    assert [o.pose for o in a] == [o.pose for o in _spawn(_clutter_catalogue(), 1)]


def test_table_colour(clutter):
    assert tuple(clutter.model.geom("table").rgba) == pytest.approx(TABLE_COLOURS["black"])
    rig = open_rig("sim", table="black")
    try:
        assert tuple(rig.world.model.geom("table").rgba) == pytest.approx(TABLE_COLOURS["black"])
    finally:
        rig.close()
    rig = open_rig("sim")
    try:
        assert tuple(rig.world.model.geom("table").rgba) == pytest.approx(TABLE_COLOURS["wood"])
    finally:
        rig.close()
