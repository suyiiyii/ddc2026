"""The sim model must match the real arm's kinematics, otherwise poses computed in sim are wrong on
hardware. Ground truth is pyAgxArm's own modified-DH FK for piper_x (what the firmware uses)."""

import numpy as np
import pytest
from pyAgxArm.api.constants import ROBOT_JOINT_LIMIT_PRESET_RAD
from pyAgxArm.utiles.mdh_kinematics import fk_from_mdh, get_mdh

from ddc import robot
from ddc.geometry import matrix_to_pose6, pose6_to_matrix, rotation_error


def test_joint_limits_match_vendor_sdk():
    sdk = ROBOT_JOINT_LIMIT_PRESET_RAD["piper_x"]
    expected = np.array([sdk[f"joint{i}"] for i in range(1, 7)])
    np.testing.assert_allclose(robot.JOINT_LIMITS, expected, atol=1e-6)


def test_model_joint_ranges_match_limits(world):
    m = world.model
    for i in range(6):
        np.testing.assert_allclose(m.jnt_range[m.joint(f"joint{i + 1}").id], robot.JOINT_LIMITS[i], atol=1e-5)


def test_pose6_roundtrip_and_sdk_convention():
    rng = np.random.default_rng(0)
    mdh = list(get_mdh("piper_x"))
    for _ in range(20):
        q = rng.uniform(robot.JOINT_LIMITS[:, 0], robot.JOINT_LIMITS[:, 1])
        pose6 = fk_from_mdh(mdh, list(q))
        T = pose6_to_matrix(pose6)
        np.testing.assert_allclose(pose6_to_matrix(matrix_to_pose6(T)), T, atol=1e-9)


@pytest.mark.parametrize("seed", range(5))
def test_sim_fk_matches_vendor_fk(world, seed):
    rng = np.random.default_rng(seed)
    mdh = list(get_mdh("piper_x"))
    for _ in range(20):
        q = rng.uniform(robot.JOINT_LIMITS[:, 0], robot.JOINT_LIMITS[:, 1])
        T_sim = world.arm.fk(q)
        T_sdk = pose6_to_matrix(fk_from_mdh(mdh, list(q)))
        # The URDF rounds some link offsets; sub-millimetre agreement is what matters.
        assert np.linalg.norm(T_sim[:3, 3] - T_sdk[:3, 3]) < 1e-3
        assert rotation_error(T_sim[:3, :3], T_sdk[:3, :3]) < np.radians(0.01)
