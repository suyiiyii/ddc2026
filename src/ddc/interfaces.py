"""Backend-neutral hardware interfaces.

Business logic (perception, agent, calibration) talks only to these. ``ddc.sim`` implements them with
MuJoCo; ``ddc.real`` wraps pyAgxArm + pyorbbecsdk2. The method set deliberately mirrors
what pyAgxArm offers so the real backend stays a thin adapter.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class CameraIntrinsics:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    # OpenCV order (k1, k2, p1, p2, k3); empty = no distortion (sim). project/deproject ignore it:
    # shortcut: distortion only used for PnP; undistort if pixel-level 3D error shows up on site.
    dist: tuple[float, ...] = ()

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]])

    def project(self, points_cam: np.ndarray) -> np.ndarray:
        """OpenCV-frame points (N, 3) -> pixel coordinates (N, 2) (u right, v down)."""
        p = np.atleast_2d(points_cam)
        return np.stack([self.fx * p[:, 0] / p[:, 2] + self.cx, self.fy * p[:, 1] / p[:, 2] + self.cy], axis=1)

    def deproject(self, u, v, depth_m) -> np.ndarray:
        """Pixel + z-depth -> OpenCV-frame point(s). Broadcasts over array inputs."""
        u, v, z = np.asarray(u, float), np.asarray(v, float), np.asarray(depth_m, float)
        return np.stack([(u - self.cx) * z / self.fx, (v - self.cy) * z / self.fy, z], axis=-1)


@dataclass
class RGBDFrame:
    rgb: np.ndarray  # (H, W, 3) uint8, RGB order
    depth_m: np.ndarray  # (H, W) float32, z-depth in metres aligned to rgb; 0 = no reading
    intrinsics: CameraIntrinsics
    timestamp: float  # seconds; sim time for the sim backend


class Camera(Protocol):
    name: str

    def intrinsics(self) -> CameraIntrinsics: ...

    def read(self) -> RGBDFrame: ...


class Arm(Protocol):
    def joint_angles(self) -> np.ndarray:
        """Six joint angles in rad (same zero and sign convention as pyAgxArm)."""
        ...

    def flange_pose(self) -> np.ndarray:
        """``T_base_flange`` (4x4)."""
        ...

    def fk(self, joints) -> np.ndarray:
        """``T_base_flange`` for the given joints, without moving (used to vet targets first)."""
        ...

    def move_j(self, joints, timeout: float = 10.0) -> bool:
        """Blocking joint-space move; True once the target is reached within tolerance."""
        ...

    def move_p(self, T_base_flange: np.ndarray, timeout: float = 10.0) -> bool:
        """Blocking move of the flange to a base-frame pose (like pyAgxArm ``move_p``).

        Returns False if the pose is unreachable or not reached before ``timeout``.
        """
        ...

    def move_l(self, T_base_flange: np.ndarray, timeout: float = 10.0) -> bool:
        """Like ``move_p`` but the flange travels a straight line (pyAgxArm ``move_l``)."""
        ...

    def set_gripper(self, width_m: float, force: float = 1.0, timeout: float = 3.0) -> bool:
        """Command total finger opening in metres (0 = closed) with gripping force ``force`` N
        (pyAgxArm ``move_gripper_m(value, force)``)."""
        ...

    def gripper_width(self) -> float: ...

    def status(self) -> dict:
        """Latest driver feedback, never blocks: ``arm_status`` / ``motion_status`` (``robot.ARM_STATUS``
        / ``MOTION_STATUS`` names, as pyAgxArm ``get_arm_status``), ``gripper_width`` m and
        ``gripper_force`` N (``get_gripper_status``; None without gripper feedback)."""
        ...

    halted: bool  # True after stop() until resume()

    def stop(self) -> None:
        """E-stop, callable from any thread: halts the current move; further moves return False."""
        ...

    def resume(self) -> None: ...
