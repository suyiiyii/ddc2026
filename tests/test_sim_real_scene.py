import numpy as np
import pytest

from ddc.backend import open_rig
from ddc.sim.scene import REAL_ASSETS


def test_real_scene_loads_and_objects_rest_on_the_table():
    rig = open_rig("sim", scene="real")
    try:
        w = rig.world
        objs = w.cfg.objects
        assert len(objs) >= 6
        start = {o.name: w.object_pose(o.name)[:3, 3].copy() for o in objs}
        w.settle(1.0)
        for o in objs:
            assert w.model.body(o.name).id >= 0
            assert (REAL_ASSETS / o.name / "SOURCE.md").is_file(), o.name
            assert any(p.shape == "mesh" and p.visible for p in o.parts), o.name  # cameras see a real mesh
            p = w.object_pose(o.name)[:3, 3]
            assert np.hypot(*(p[:2] - start[o.name][:2])) < 0.01, o.name  # did not slide or fly off
            assert abs(p[2] - o.half_height) < 0.005, o.name  # resting on the top, not sunk or bounced
            assert np.linalg.norm(w.data.body(o.name).cvel) < 0.01, o.name
    finally:
        rig.close()


def test_real_assets_stay_small():
    total = sum(f.stat().st_size for f in REAL_ASSETS.rglob("*") if f.is_file())
    assert total <= 10 * 1024 * 1024


def test_real_scene_rejects_incompatible_modes():
    with pytest.raises(ValueError):
        open_rig("sim", drawers=True, scene="real")
    with pytest.raises(ValueError):
        open_rig("real", scene="real")
