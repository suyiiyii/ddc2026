import gc

import pytest

from ddc.sim.world import SimWorld


@pytest.fixture
def world():
    w = SimWorld()
    yield w
    w.close()


@pytest.fixture(autouse=True)
def _collect_on_main_thread():
    # mujoco.Renderer.__del__ segfaults when a GC pass lands in a background thread (seen in the
    # fake_piper thread of test_real_arm): free leftover sim objects here, on the main thread.
    yield
    gc.collect()


@pytest.fixture(autouse=True)
def _no_real_metis(monkeypatch):
    # a developer's METIS_API_KEY must not let a test reach the platform (CIM spends the team's quota)
    for k in ("METIS_API_KEY", "METIS_BASE_URL"):
        monkeypatch.delenv(k, raising=False)


@pytest.fixture(autouse=True)
def _geometry_grasps(monkeypatch):
    # planning's default grasp network (a retry source after a miss) only where a test asks for it: tests that time an
    # agent turn (test_world's wait_naming) or count planner calls stay on geometry, as do machines without models/
    import ddc.grasp_net as gn

    monkeypatch.setenv("DDC_GRASP_NET", "off")
    monkeypatch.setattr(gn, "_net", None)
    monkeypatch.setattr(gn, "_failed", False)
