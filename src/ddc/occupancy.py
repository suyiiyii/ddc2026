"""占用（地基）: which space on the bench is taken and how high, from depth alone.

Depth -> base-frame points -> height above the fitted table plane -> a top-down height map (``CELL_M``
cells over the bench). The arm itself is cut out from its reported pose (no link meshes: the vertical
plane of joint 1 from the base housing through the flange to the TCP; every link stays above that line).
Cells nobody sees this frame (depth holes, behind the arm, out of view) are unknown, never empty: the
map keeps their last reading. Whatever stands above the table is something, recognised or not; the
instance layer (``ddc.geomperception``) cuts it into objects. Only what the real rig gives: depth,
intrinsics, calibrated extrinsics and the arm's joint state.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from . import robot
from .interfaces import RGBDFrame

CELL_M = 0.003  # height-map cell (3 mm)
X_RANGE = (-0.10, 0.65)  # bench area in the base frame (reach ring 0.15-0.42 m in front, plus margin)
Y_RANGE = (-0.65, 0.65)
ELEVATED_M = 0.0045  # above the table by more than depth noise (~1 mm at 0.5 m in the sim, 2-3 mm on the Orbbec)
CHANGE_M = 0.008  # a cell whose height moved this much changed
BASE_M = 0.10  # the base housing: everything within this radius is the arm
BASE_TOP_M = 0.10
ARM_M = 0.08  # xy half-width of the arm's strip (link half-width 5 cm + 3 cm calibration margin)
HAND_M = 0.11  # ...and of the hand (flange -> TCP): the wrist camera mount sticks out ~8 cm
ARM_DROP_M = 0.06  # link undersides (and a held object's top) hang this far below the joint line at most


def base_xyz(frame: RGBDFrame, T_base_cam: np.ndarray, stride: int = 1) -> np.ndarray:
    """(H, W, 3) base-frame point of every depth pixel on a ``stride`` grid, NaN where there is no reading.
    Per pixel it is depth times a fixed ray rotated into the base frame: three multiply-adds, no gathering."""
    d = frame.depth_m[::stride, ::stride].astype(np.float32)
    d = np.where(d > 0, d, np.nan)
    rays = _rays(frame.intrinsics, stride)  # (H, W, 3) camera-frame rays at unit depth
    R, t = T_base_cam[:3, :3].astype(np.float32), T_base_cam[:3, 3].astype(np.float32)
    return d[..., None] * (rays @ R.T) + t


@lru_cache(maxsize=4)
def _rays(k, stride: int) -> np.ndarray:
    v, u = np.mgrid[0 : k.height : stride, 0 : k.width : stride].astype(np.float32)
    return np.stack([(u - k.cx) / k.fx, (v - k.cy) / k.fy, np.ones_like(u)], axis=-1)


def fit_plane(pts: np.ndarray) -> np.ndarray:
    """(a, b, c) of the table plane z = a x + b y + c from points near z = 0 (the calibration puts the
    table there to within a few mm; this takes the remaining tilt and offset out). Least squares, then
    again on the points within 3 mm of the first fit. Falls back to z = 0 without enough table."""
    p = pts[np.abs(pts[:, 2]) < 0.02]
    coef = np.zeros(3)
    for tol in (None, 0.003):
        if tol is not None:
            p = p[np.abs(p[:, 2] - p[:, :2] @ coef[:2] - coef[2]) < tol]
        if len(p) < 500:
            return np.zeros(3)
        coef = np.linalg.lstsq(np.c_[p[:, :2], np.ones(len(p))], p[:, 2], rcond=None)[0]
    return coef


def height(xyz: np.ndarray, plane: np.ndarray, flange: np.ndarray | None = None) -> np.ndarray:
    """Height above the table plane of each point in ``xyz`` (..., 3); NaN for no reading and where it is the
    arm (``flange``: its pose now). Only points above the table can be the arm, so only those are checked."""
    h = xyz[..., 2] - xyz[..., 0] * plane[0] - xyz[..., 1] * plane[1] - plane[2]
    if flange is not None:
        flat = h.reshape(-1)
        up = np.flatnonzero(flat > ELEVATED_M)
        flat[up[arm_points(xyz.reshape(-1, 3)[up], flange)]] = np.nan
    return h


def arm_points(pts: np.ndarray, flange: np.ndarray) -> np.ndarray:
    """Points that are the arm (or what it holds) at ``flange`` (T_base_flange from the arm's joint state):
    the base housing, and anything near the base -> flange -> TCP line seen from above that is no more than
    ``ARM_DROP_M`` below it (links run in joint 1's vertical plane, the elbow only rises above the line)."""
    tcp = (flange @ robot.T_FLANGE_TCP)[:3, 3]
    line = [np.array([0.0, 0.0, BASE_TOP_M]), flange[:3, 3], tcp]
    lo, hi = np.min(line, axis=0)[:2] - HAND_M, np.max(line, axis=0)[:2] + HAND_M
    near = np.flatnonzero(np.all((pts[:, :2] >= lo) & (pts[:, :2] <= hi), axis=1))  # the rest is far from the arm
    out = np.zeros(len(pts), bool)
    out[near] = _arm(pts[near], line)
    return out


def _arm(pts: np.ndarray, line: list[np.ndarray]) -> np.ndarray:
    out = np.hypot(pts[:, 0], pts[:, 1]) < BASE_M
    for a, b, w in zip(line, line[1:], (ARM_M, HAND_M)):
        ab = b[:2] - a[:2]
        t = np.clip((pts[:, :2] - a[:2]) @ ab / max(float(ab @ ab), 1e-12), 0.0, 1.0)
        q = a + t[:, None] * (b - a)
        out |= (np.linalg.norm(pts[:, :2] - q[:, :2], axis=1) <= w) & (pts[:, 2] >= q[:, 2] - ARM_DROP_M)
    return out


class HeightMap:
    """Top-down height map of the bench (``world.occupancy``). ``height``: last height seen per cell above
    the table (NaN: never seen), ``seen``: cells with a reading in the latest frame. A cell keeps its last
    reading while unseen: a depth hole or the arm in front is unknown, not empty."""

    def __init__(self):
        self.shape = (round((X_RANGE[1] - X_RANGE[0]) / CELL_M), round((Y_RANGE[1] - Y_RANGE[0]) / CELL_M))
        self.height = np.full(self.shape, np.nan, np.float32)
        self.seen = np.zeros(self.shape, bool)

    def index(self, xy: np.ndarray) -> np.ndarray:
        """Flat cell index of each xy point, -1 outside the map."""
        i = np.floor((xy[:, 0] - X_RANGE[0]) / CELL_M).astype(int)
        j = np.floor((xy[:, 1] - Y_RANGE[0]) / CELL_M).astype(int)
        ok = (i >= 0) & (i < self.shape[0]) & (j >= 0) & (j < self.shape[1])
        return np.where(ok, i * self.shape[1] + j, -1)

    def update(self, xy: np.ndarray, h: np.ndarray) -> np.ndarray:
        """Take one frame's points (arm already cut out); returns the cells whose height changed (bool map):
        seen now and more than ``CHANGE_M`` off their last reading (a never-seen cell counts as table:
        sparse sampling far off leaves cells unseen in one frame and seen in the next)."""
        idx = self.index(xy)
        ok = idx >= 0
        now = np.full(self.height.size, -np.inf, np.float32)
        np.maximum.at(now, idx[ok], h[ok].astype(np.float32))  # highest point per cell: the top
        seen = np.isfinite(now)
        old = self.height.ravel()
        changed = seen & (np.abs(now - np.nan_to_num(old)) > CHANGE_M)
        old[seen] = now[seen]
        self.seen = seen.reshape(self.shape)
        return changed.reshape(self.shape)

    def disc(self, xy, r: float) -> np.ndarray:
        """Flat cell indices within ``r`` of ``xy``."""
        g = np.arange(-r, r + CELL_M, CELL_M)
        gx, gy = np.meshgrid(g, g)
        pts = np.c_[gx.ravel(), gy.ravel()][np.hypot(gx, gy).ravel() <= r] + np.asarray(xy, float)[:2]
        idx = self.index(pts)
        return np.unique(idx[idx >= 0])
