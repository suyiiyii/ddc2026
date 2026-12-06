"""DDC_FINGER_EXT_M (printed finger sleeve): parsed at import, so each case runs in a fresh interpreter."""

import json
import os
import subprocess
import sys

import pytest

PROBE = """
import json, mujoco, numpy as np
from ddc import robot, skills
from ddc.sim.scene import SceneConfig, build_model
m = build_model(SceneConfig()); d = mujoco.MjData(m); mujoco.mj_forward(m, d)
F = m.body("link6").id; Rf = d.xmat[F].reshape(3, 3)
ext = {}
for n in ("gripper_link1_ext", "gripper_link2_ext"):
    if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n) >= 0:
        g = m.geom(n).id; c = Rf.T @ (d.geom_xpos[g] - d.xpos[F]); half = np.abs(Rf.T @ d.geom_xmat[g].reshape(3, 3)) @ m.geom_size[g]
        ext[n] = [(c - half).round(4).tolist(), (c + half).round(4).tolist()]
print(json.dumps({"tip": robot.FINGERTIP_Z, "tcp": robot.T_FLANGE_TCP[2, 3], "below": skills.FINGERTIP_BELOW_TCP, "ext": ext}))
"""


def probe(ext):
    env = {k: v for k, v in os.environ.items() if k != "DDC_FINGER_EXT_M"}
    if ext is not None:
        env["DDC_FINGER_EXT_M"] = str(ext)
    p = subprocess.run([sys.executable, "-c", PROBE], env=env, capture_output=True, text=True, timeout=120)
    return p.returncode, p.stdout, p.stderr


@pytest.mark.parametrize("bad", ["-0.01", "0.09", "abc"])
def test_out_of_range_is_an_error_at_startup(bad):
    code, _, err = probe(bad)
    assert code != 0 and ("DDC_FINGER_EXT_M" in err or "could not convert" in err), err


def test_constants_shift_by_exactly_ext_and_the_sim_grows_sleeves_only_then():
    code, out, err = probe(None)
    assert code == 0, err
    stock = json.loads(out)
    assert stock["tip"] == pytest.approx(0.1425) and stock["tcp"] == pytest.approx(0.1225) and stock["ext"] == {}
    code, out, err = probe(0.05)
    assert code == 0, err
    s = json.loads(out)
    assert s["tip"] - stock["tip"] == pytest.approx(0.05) and s["tcp"] - stock["tcp"] == pytest.approx(0.05)
    assert s["below"] == pytest.approx(stock["below"])  # the grasp point stays 2 cm back from the (new) tips
    (lo1, hi1), (lo2, hi2) = s["ext"]["gripper_link1_ext"], s["ext"]["gripper_link2_ext"]
    # closed fingers: inner faces on the pad plane (x 0), 6 mm thick outward, 18 mm wide, from the stock tip to the new one
    assert lo1 == pytest.approx([0.0, -0.009, 0.1425], abs=1e-4) and hi1 == pytest.approx([0.006, 0.009, 0.1925], abs=1e-4)
    assert lo2 == pytest.approx([-0.006, -0.009, 0.1425], abs=1e-4) and hi2 == pytest.approx([0.0, 0.009, 0.1925], abs=1e-4)


RIG = """
import numpy as np
from ddc import backend
rig = backend.open_rig("sim", scene="real")
try:
    T = rig.T_base_wrist()()
    assert T.shape == (4, 4) and np.isfinite(T).all(), T
    print("ok")
finally:
    rig.close()
"""


def test_sim_rig_calibrates_the_wrist_camera_with_a_sleeve():
    """The sim console's startup (12-06 crash): wrist calibration over the board must still find poses with ext 0.05."""
    env = {**os.environ, "DDC_FINGER_EXT_M": "0.05"}
    p = subprocess.run([sys.executable, "-c", RIG], env=env, capture_output=True, text=True, timeout=300)
    assert p.returncode == 0 and "ok" in p.stdout, p.stderr[-2000:]
