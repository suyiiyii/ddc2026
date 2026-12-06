"""Can the arm do a top-down move before it tries? The one kinematic check shared by planning and L1.

Every pick and place is the same motion: cross at transit height above a point, go straight down
to a depth, (grip or let go), straight back up. ``Feasibility.top_down`` checks that whole vertical
line with the repo's IK (``kinematics.dls`` on the arm's own ``fk``: MuJoCo in the sim, pyAgxArm's
MDH model on the real arm), for the tool yaw θ and θ+π (the fingers are symmetric, so both grip
the same; on PiPER-X they differ by π in joint 6, whose ±2.967 limit made θ alone fail, run
20261205-213942). The answer carries the joints it found: ``Skills`` drives the arm to exactly
those (``move_j``) and descends from there, so the move that runs is the one that was checked.

Seeds are analytic, not random: top-down on PiPER-X has joint 1 = the point's azimuth and joint 6 =
joint 1 - yaw - π/2 (checked against 14-seed ``solve_ik`` on 60 random poses: same verdict on all),
so a check costs ~2 ms when feasible and ~0.1 s when not. Results are cached per (point, depth,
yaw), so a re-check by L1 returns the very same joints the planner saw.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from . import kinematics, robot
from .geometry import invert, make_transform, top_down_rotation

LINE_STEP_M = 0.02  # the vertical line is checked at this spacing (each point seeded from the one above)
SLOW_M = 0.03  # the last this-many metres of a descent: a move of its own (Skills._down), joints checked here


def wrap(a: float) -> float:
    return float((a + np.pi) % (2 * np.pi) - np.pi)


@dataclass(frozen=True)
class Approach:
    """A checked vertical line at ``xy``: TCP from ``z_high`` down to ``z_low`` with tool ``yaw``."""

    xy: tuple[float, float]
    yaw: float  # the yaw that works (the asked one or it + π)
    above: np.ndarray  # joints at z_high (drive here with move_j, then go straight down)
    low: np.ndarray  # joints at z_low
    near: np.ndarray | None = None  # joints SLOW_M above z_low, where the slow last part of the descent starts


@dataclass(frozen=True)
class Infeasible:
    """Why a vertical line cannot be done: ``reason`` is out_of_reach (outside the workspace ring),
    too_low (below the table guard) or no_ik (the arm has no top-down pose there at either yaw)."""

    reason: str
    r: float
    z: float

    def to_dict(self) -> dict:
        return {"reason": self.reason, "r_m": round(self.r, 3), "z_m": round(self.z, 3)}


class Feasibility:
    def __init__(self, fk: Callable[[np.ndarray], np.ndarray], ws, limits: np.ndarray = robot.JOINT_LIMITS):
        self.fk, self.ws, self.limits = fk, ws, limits
        self._cache: dict[tuple, Approach | Infeasible] = {}

    def ik(self, xyz, yaw: float, seed: np.ndarray | None = None) -> np.ndarray | None:
        """Joints that put the TCP at ``xyz`` pointing down with tool ``yaw``, or None."""
        x, y, _ = xyz
        if seed is None:
            seed = robot.READY_JOINTS.copy()
            seed[0] = np.arctan2(y, x)
            seed[5] = wrap(seed[0] - yaw - np.pi / 2)
        T = make_transform(top_down_rotation(yaw), xyz) @ invert(robot.T_FLANGE_TCP)
        return kinematics.dls(self.fk, T, seed, self.limits)

    def yaws(self, xy, yaw: float, j6: float | None = None) -> list[float]:
        """θ and θ+π, the one with more joint-6 room first; with ``j6`` (holding something) only θ: the held object
        is never turned round (the teammate's grasp flow; before, the yaw that turned joint 6 least could be θ+π).
        θ itself may be turned while carrying (``planning.plan_place``, ``CARRY_TURNS``)."""
        if j6 is not None:
            return [wrap(yaw)]
        a = np.arctan2(xy[1], xy[0])
        return sorted((wrap(yaw), wrap(yaw + np.pi)), key=lambda t: abs(wrap(a - t - np.pi / 2)))

    def top_down(self, xy, z_low: float, yaw: float, z_high: float | None = None, j6: float | None = None) -> Approach | Infeasible:
        """Check the straight vertical TCP line over ``xy`` from ``z_high`` (default transit height)
        down to ``z_low`` at yaw θ, then θ+π (order: see ``yaws``); the first that works, else why not."""
        z_high = max(self.ws.transit_z, z_low) if z_high is None else max(z_high, z_low)
        first = self.yaws(xy, yaw, j6)[0]
        key = (round(float(xy[0]), 4), round(float(xy[1]), 4), round(z_low, 4), round(z_high, 4), round(first, 3), j6 is None, self.ws.r_max)  # r_max: widened by an override
        if key not in self._cache:
            self._cache[key] = self._top_down(np.asarray(xy[:2], float), z_low, z_high, yaw, j6)
        return self._cache[key]

    def _top_down(self, xy, z_low, z_high, yaw, j6) -> Approach | Infeasible:
        r = float(np.hypot(*xy))
        if not self.ws.contains_xy(xy):
            return Infeasible("out_of_reach", r, z_low)
        if z_low < self.ws.min_z:
            return Infeasible("too_low", r, z_low)
        z_near = min(z_low + SLOW_M, z_high)
        zs = np.unique(np.concatenate([np.arange(z_high, z_low, -LINE_STEP_M), [z_near, z_low]]))[::-1]
        for t in self.yaws(xy, yaw, j6):
            q = above = near = None
            for z in zs:
                q = self.ik((xy[0], xy[1], z), t, q)
                if q is None:
                    break
                above = q if above is None else above
                near = q if z == z_near else near
            if q is not None:
                return Approach((float(xy[0]), float(xy[1])), t, above, q, near)
        return Infeasible("no_ik", r, z_low)
