"""Rigid-transform helpers.

Conventions used everywhere in this repo:

* Poses are 4x4 homogeneous matrices ``T_a_b`` mapping points in frame ``b`` into frame ``a``
  (``p_a = T_a_b @ p_b``). Units: metres and radians.
* The arm SDK (pyAgxArm) speaks ``pose6 = [x, y, z, roll, pitch, yaw]`` with ZYX order, i.e.
  ``R = Rz(yaw) @ Ry(pitch) @ Rx(roll)``. Convert only at the SDK boundary.
* Camera frames follow OpenCV: +x right, +y down, +z forward (optical axis).
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

# MuJoCo cameras look along -z with +y up; OpenCV cameras look along +z with +y down.
# T_mj_cv converts OpenCV-camera coordinates into MuJoCo-camera coordinates.
T_MJCAM_CVCAM = np.diag([1.0, -1.0, -1.0, 1.0])


def make_transform(rotation: np.ndarray | None = None, translation=(0.0, 0.0, 0.0)) -> np.ndarray:
    T = np.eye(4)
    if rotation is not None:
        T[:3, :3] = rotation
    T[:3, 3] = translation
    return T


def invert(T: np.ndarray) -> np.ndarray:
    R, t = T[:3, :3], T[:3, 3]
    out = np.eye(4)
    out[:3, :3] = R.T
    out[:3, 3] = -R.T @ t
    return out


def pose6_to_matrix(pose6) -> np.ndarray:
    x, y, z, roll, pitch, yaw = (float(v) for v in pose6)
    R = Rotation.from_euler("ZYX", [yaw, pitch, roll]).as_matrix()
    return make_transform(R, (x, y, z))


def matrix_to_pose6(T: np.ndarray) -> list[float]:
    yaw, pitch, roll = Rotation.from_matrix(T[:3, :3]).as_euler("ZYX")
    x, y, z = T[:3, 3]
    return [float(x), float(y), float(z), float(roll), float(pitch), float(yaw)]


def transform_points(T: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Apply ``T`` to an (N, 3) or (3,) array of points."""
    pts = np.asarray(points, dtype=float)
    return pts @ T[:3, :3].T + T[:3, 3]


def rotation_error(R_a: np.ndarray, R_b: np.ndarray) -> float:
    """Angle in radians of the rotation taking ``R_a`` to ``R_b``."""
    return float(Rotation.from_matrix(R_a.T @ R_b).magnitude())


def top_down_rotation(yaw: float = 0.0) -> np.ndarray:
    """Tool z-axis pointing straight down (-z of the base frame), rotated by ``yaw`` about vertical."""
    flip = np.diag([1.0, -1.0, -1.0])  # rotate pi about x: z -> -z
    return Rotation.from_euler("z", yaw).as_matrix() @ flip
