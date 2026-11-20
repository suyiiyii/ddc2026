import numpy as np
import pytest

from ddc import calib
from ddc.backend import _mode, open_rig


def test_sim_rig_and_overhead_fallback(tmp_path):
    rig = open_rig("sim")
    try:
        assert set(rig.cameras) == {"overhead", "wrist"}
        missing = tmp_path / "none.json"
        np.testing.assert_allclose(rig.T_base_overhead(missing), rig.cameras["overhead"].true_pose())
        p = tmp_path / "h.json"
        calib.save(p, T_base_overhead=np.eye(4))
        np.testing.assert_array_equal(rig.T_base_overhead(p), np.eye(4))
    finally:
        rig.close()


def test_mode_parsing_and_bad_backend():
    assert _mode("1280x800@30") == (1280, 800, 30)
    with pytest.raises(ValueError):
        open_rig("gazebo")
