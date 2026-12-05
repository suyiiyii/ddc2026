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
    for k in ("METIS_API_KEY", "METIS_BASE_URL", "METIS_OPTIMIZER", "METIS_LEVEL", "METIS_SAMPLES"):
        monkeypatch.delenv(k, raising=False)
