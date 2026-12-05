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
    assert total <= 30 * 1024 * 1024  # real + clutter objects (task H budget)


def test_real_scene_rejects_incompatible_modes():
    with pytest.raises(ValueError):
        open_rig("sim", drawers=True, scene="real")
    with pytest.raises(ValueError):
        open_rig("real", scene="real")


def test_wide_tape_is_really_let_go_on_place():
    """Regression: release used to open to a fixed 5 cm, so the 6.8 cm tape stayed squeezed and rode back up."""
    from ddc.perception import ColorDetector
    from ddc.skills import Skills

    rig = open_rig("sim", scene="real")
    try:
        w = rig.world
        s = Skills(rig.arm, rig.cameras["overhead"], rig.T_base_overhead(), ColorDetector(), wrist=rig.cameras.get("wrist"))
        p = w.object_pose("red_tape")[:3, 3]
        top = np.array([p[0], p[1], 2 * p[2]])  # body origin sits at half height
        assert s.grasp(top, 0.068, 0.0)
        assert s.release_at(np.array([0.30, -0.10, top[2]]))
        w.settle(0.5)
        after = w.object_pose("red_tape")[:3, 3]
        assert after[2] < 0.03 and np.hypot(after[0] - 0.30, after[1] + 0.10) < 0.03  # on the table at the spot
        assert not s.holding
    finally:
        rig.close()
