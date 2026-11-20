"""Inverse kinematics shared by the sim and real arms.

Both backends solve IK here and then execute a joint move, so they pick the same branch for the same
target and joint limits are checked before anything moves. (The real arm's firmware IK via
``pyAgxArm.move_p`` is deliberately not used: its branch choice is opaque.)
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from scipy.spatial.transform import Rotation

from . import robot

FK = Callable[[np.ndarray], np.ndarray]  # joints -> T_base_flange


def _pose_error(T_target: np.ndarray, T: np.ndarray) -> np.ndarray:
    """[position error, rotation-vector error], both in the base frame."""
    rot = Rotation.from_matrix(T_target[:3, :3] @ T[:3, :3].T).as_rotvec()
    return np.concatenate([T_target[:3, 3] - T[:3, 3], rot])


def _jacobian(fk: FK, q: np.ndarray, T: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    J = np.empty((6, len(q)))
    for i in range(len(q)):
        dq = q.copy()
        dq[i] += eps
        Ti = fk(dq)
        J[:3, i] = (Ti[:3, 3] - T[:3, 3]) / eps
        J[3:, i] = Rotation.from_matrix(Ti[:3, :3] @ T[:3, :3].T).as_rotvec() / eps
    return J


def dls(fk: FK, T_target, q0, limits=robot.JOINT_LIMITS, pos_tol=5e-4, rot_tol=2e-3, iters=200, damping=1e-2):
    """Damped least squares from one seed; returns joints or None if it does not converge."""
    lo, hi = limits[:, 0], limits[:, 1]
    q = np.clip(np.asarray(q0, float), lo, hi)
    for _ in range(iters):
        T = fk(q)
        err = _pose_error(T_target, T)
        if np.linalg.norm(err[:3]) < pos_tol and np.linalg.norm(err[3:]) < rot_tol:
            return q
        J = _jacobian(fk, q, T)
        q = np.clip(q + J.T @ np.linalg.solve(J @ J.T + damping * np.eye(6), err), lo, hi)
    return None


def solve_ik(
    fk: FK,
    T_target: np.ndarray,
    current: np.ndarray,
    seeds: Sequence[np.ndarray] | None = None,
    limits: np.ndarray = robot.JOINT_LIMITS,
    **kw,
) -> np.ndarray | None:
    """Flange-pose IK within joint limits, preferring the solution closest to ``current``.

    Seeds: the current joints first (stay on the same branch), then the ready pose, then fixed
    pseudo-random configurations. Stops early once a solution within 0.5 rad of ``current`` is found.
    """
    current = np.asarray(current, float)
    if seeds is None:
        rng = np.random.default_rng(0)
        seeds = [current, robot.READY_JOINTS] + [rng.uniform(limits[:, 0], limits[:, 1]) for _ in range(12)]
    best = None
    for seed in seeds:
        q = dls(fk, T_target, seed, limits, **kw)
        if q is not None and (best is None or np.linalg.norm(q - current) < np.linalg.norm(best - current)):
            best = q
            if np.linalg.norm(q - current) < 0.5:
                break
    return best
