"""占用（地基）: which space on the bench is taken and how high, from depth alone.

Depth -> base-frame points -> height above the fitted table plane -> a top-down height map (``CELL_M``
cells over the bench). The arm itself is cut out from its reported joint state (no link meshes): a strip
around the line through its joint centres, base housing -> shoulder -> elbow -> flange -> TCP, with the
shoulder and elbow found from forward kinematics alone (``arm_line``).
Cells nobody sees this frame (depth holes, behind the arm, out of view) are unknown, never empty: the
map keeps their last reading. Whatever stands above the table is something, recognised or not; the
instance layer (``ddc.geomperception``) cuts it into objects. Only what the real rig gives: depth,
intrinsics, calibrated extrinsics and the arm's joint state.

Thresholds follow the depth noise: sigma(d) = ``DEPTH_SIGMA`` * d² (the camera's model; the sim mount uses the
same 0.004), "above the table" is ``K_SIGMA`` sigma with a floor of ``ELEVATED_MIN_M``. Each cell keeps the
median of its readings, not the maximum (a maximum over n noisy readings sits ~1-2 sigma high).

Known limits: the arm is cut out as a strip around its joint line (no link meshes, a held object hanging
far off that line is not cut); things flatter than the threshold (tweezers, paper) are invisible here
and come from YOLOE alone.
"""

from __future__ import annotations

from functools import lru_cache

import logging

import numpy as np
from scipy.ndimage import binary_dilation

from . import robot
from .interfaces import RGBDFrame

log = logging.getLogger(__name__)

CELL_M = 0.003  # height-map cell (3 mm)
X_RANGE = (-0.10, 0.65)  # bench area in the base frame (reach ring 0.15-0.42 m in front, plus margin)
Y_RANGE = (-0.65, 0.65)
DEPTH_SIGMA = 0.004  # depth noise sigma = DEPTH_SIGMA * d² (m): ~1 mm at 0.5 m (sim mount; measure the real camera's)
K_SIGMA = 3.0  # "above the table" = this many sigma
ELEVATED_MIN_M = 0.003  # ...but never less than 3 mm (calibration and plane-fit residue)
ELEVATED_M = 0.0045  # nominal threshold at working distance (~0.6 m), for code without a depth at hand
CHANGE_MIN_M = 0.006  # a cell's median height moved by max(this, 2 K_SIGMA sigma): it changed
COLOUR_CHANGE = 40  # ...or its mean colour by this much in some channel (0-255, after the frame's global shift)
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


def sigma(d: np.ndarray) -> np.ndarray:
    """Depth-noise sigma (m) at depth ``d`` (m)."""
    return DEPTH_SIGMA * d * d


def above(h: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Heights ``h`` read at depths ``d`` that stand clear of the table (NaN: False)."""
    with np.errstate(invalid="ignore"):
        return h > np.maximum(ELEVATED_MIN_M, K_SIGMA * sigma(d))


def fit_plane(pts: np.ndarray) -> np.ndarray | None:
    """(a, b, c) of the table plane z = a x + b y + c from points near z = 0 (the calibration puts the
    table there to within a few mm; this takes the remaining tilt and offset out). Least squares, then
    again on the points within 3 mm of the first fit. None without enough table (callers: z = 0)."""
    p = pts[np.abs(pts[:, 2]) < 0.02]
    coef = np.zeros(3)
    for tol in (None, 0.003):
        if tol is not None:
            p = p[np.abs(p[:, 2] - p[:, :2] @ coef[:2] - coef[2]) < tol]
        if len(p) < 500:
            log.warning("table plane: only %d table points, using z = 0 (the calibration's table)", len(p))
            return None
        coef = np.linalg.lstsq(np.c_[p[:, :2], np.ones(len(p))], p[:, 2], rcond=None)[0]
    return coef


def height(xyz: np.ndarray, plane: np.ndarray, line: np.ndarray | None = None) -> np.ndarray:
    """Height above the table plane of each point in ``xyz`` (..., 3); NaN for no reading and where it is the
    arm (``line``: ``arm_line`` now). Only points above the table can be the arm, so only those are checked."""
    h = xyz[..., 2] - xyz[..., 0] * plane[0] - xyz[..., 1] * plane[1] - plane[2]
    if line is not None:
        flat = h.reshape(-1)
        up = np.flatnonzero(flat > ELEVATED_MIN_M)
        flat[up[arm_points(xyz.reshape(-1, 3)[up], line)]] = np.nan
    return h


def arm_line(arm) -> np.ndarray:
    """(N, 3) joint centres the arm's links run between: base housing top, shoulder, elbow, flange, TCP. The
    shoulder and elbow come from forward kinematics alone: turning joint 2 (3) swings the flange on a circle
    around that joint's axis, and three FK calls give the circle's centre. (At ready the elbow sits below the
    base -> flange line: that line alone left the forearm's underside as objects.)"""
    q = np.asarray(arm.joint_angles(), float)
    F = arm.fk(q)
    out = [np.array([0.0, 0.0, BASE_TOP_M])]
    for j in (1, 2):
        dq = np.zeros(len(q))
        dq[j] = 0.25
        c = _circle_centre(arm.fk(q - dq)[:3, 3], F[:3, 3], arm.fk(q + dq)[:3, 3])
        if c is not None:
            out.append(c)
    return np.array(out + [F[:3, 3], (F @ robot.T_FLANGE_TCP)[:3, 3]])


def _circle_centre(a, b, c) -> np.ndarray | None:
    ab, ac = b - a, c - a
    n = np.cross(ab, ac)
    nn = float(n @ n)
    if nn < 1e-12:  # the flange sits on that joint's axis (or a fake arm): no circle
        return None
    return a + (np.cross(n, ab) * (ac @ ac) + np.cross(ac, n) * (ab @ ab)) / (2 * nn)


def arm_points(pts: np.ndarray, line: np.ndarray) -> np.ndarray:
    """Points that are the arm (or what it holds) along ``line`` (``arm_line``): the base housing, and anything
    near the line seen from above that is no more than ``ARM_DROP_M`` below it; ``HAND_M`` wide around the
    hand (flange -> TCP), ``ARM_M`` elsewhere."""
    out = np.hypot(pts[:, 0], pts[:, 1]) < BASE_M
    for i, (a, b) in enumerate(zip(line, line[1:])):
        w = HAND_M if i == len(line) - 2 else ARM_M
        lo, hi = np.minimum(a, b)[:2] - w, np.maximum(a, b)[:2] + w
        near = np.flatnonzero((pts[:, 0] >= lo[0]) & (pts[:, 0] <= hi[0]) & (pts[:, 1] >= lo[1]) & (pts[:, 1] <= hi[1]))
        p = pts[near]  # the rest is far from this link
        ab = b[:2] - a[:2]
        if float(ab @ ab) < 1e-4:  # (nearly) upright, like the hand pointing down: its lower end counts
            near_xy, z = np.linalg.norm(p[:, :2] - (a[:2] + b[:2]) / 2, axis=1), min(a[2], b[2])
        else:
            t = np.clip((p[:, :2] - a[:2]) @ ab / float(ab @ ab), 0.0, 1.0)
            q = a + t[:, None] * (b - a)
            near_xy, z = np.linalg.norm(p[:, :2] - q[:, :2], axis=1), q[:, 2]
        out[near[(near_xy <= w) & (p[:, 2] >= z - ARM_DROP_M)]] = True
    return out


class HeightMap:
    """Top-down height map of the bench (``world.occupancy``). Per cell: ``height`` the median reading above the
    table last seen (NaN: never seen), ``sigma`` its depth noise, ``colour`` its mean RGB; ``seen``: cells with a
    reading in the latest frame. A cell keeps its last reading while unseen: a depth hole or the arm in front is
    unknown, not empty."""

    def __init__(self):
        self.shape = (round((X_RANGE[1] - X_RANGE[0]) / CELL_M), round((Y_RANGE[1] - Y_RANGE[0]) / CELL_M))
        n = self.shape[0] * self.shape[1]
        self.height = np.full(self.shape, np.nan, np.float32)
        self.sigma = np.full(self.shape, np.nan, np.float32)
        self.colour = np.full((n, 3), np.nan, np.float32)
        self.seen = np.zeros(self.shape, bool)

    def index(self, xy: np.ndarray) -> np.ndarray:
        """Flat cell index of each xy point, -1 outside the map (or NaN)."""
        with np.errstate(invalid="ignore"):
            i = np.floor((xy[:, 0] - X_RANGE[0]) / CELL_M)
            j = np.floor((xy[:, 1] - Y_RANGE[0]) / CELL_M)
            ok = (i >= 0) & (i < self.shape[0]) & (j >= 0) & (j < self.shape[1])
        return np.where(ok, np.nan_to_num(i).astype(int) * self.shape[1] + np.nan_to_num(j).astype(int), -1)

    def update(self, xy: np.ndarray, h: np.ndarray, d: np.ndarray, rgb: np.ndarray | None = None) -> np.ndarray:
        """Take one frame's points (arm already cut out): base xy, height, depth, colour. Returns the cells that
        changed (bool map): seen now and their median height off the last one by more than the noise, or their
        colour off (a 2 mm tweezers put down shows only in colour). A never-seen cell counts as table for height
        (sparse sampling far off) and as unchanged for colour."""
        idx = self.index(xy)
        ok = idx >= 0
        idx, h, d = idx[ok], h[ok], d[ok]
        order = np.argsort(idx + (np.clip(h, -0.4, 0.4) + 0.5))  # by cell, then height
        si = idx[order]
        start = np.flatnonzero(np.r_[True, si[1:] != si[:-1]])
        count = np.diff(np.r_[start, len(si)])
        cells = si[start]
        mid = order[start + count // 2]
        now = np.full(self.height.size, np.nan, np.float32)
        now[cells] = h[mid]
        sig = sigma(d[mid]).astype(np.float32)
        old = self.height.ravel()
        changed = np.zeros(old.size, bool)
        changed[cells] = np.abs(now[cells] - np.nan_to_num(old[cells])) > np.maximum(CHANGE_MIN_M, 2 * K_SIGMA * sig)
        if rgb is not None:
            col = np.add.reduceat(rgb[ok][order].astype(np.float32), start, axis=0) / count[:, None]
            prev = self.colour[cells]
            both = ~np.isnan(prev[:, 0])
            if both.any():
                diff = col[both] - prev[both]
                diff -= np.median(diff, axis=0)  # exposure / lighting shift of the whole frame
                changed[cells[both]] |= np.abs(diff).max(axis=1) > COLOUR_CHANGE
            self.colour[cells] = col
        old[cells] = now[cells]
        self.sigma.ravel()[cells] = sig
        self.seen = np.zeros(self.shape, bool)
        self.seen.ravel()[cells] = True
        return changed.reshape(self.shape)

    def standing(self, cells: np.ndarray) -> np.ndarray:
        """Which of ``cells`` stand above the table (last reading, noise-relative)."""
        h, s = self.height.ravel()[cells], self.sigma.ravel()[cells]
        with np.errstate(invalid="ignore"):
            return h > np.maximum(ELEVATED_MIN_M, K_SIGMA * np.nan_to_num(s))

    def cells(self, xy: np.ndarray) -> np.ndarray:
        """Flat cell indices that points ``xy`` (N, 2) fall in, grown by one cell (sparse points leave gaps)."""
        idx = self.index(np.asarray(xy, float))
        m = np.zeros(self.height.size, bool)
        m[idx[idx >= 0]] = True
        return np.flatnonzero(binary_dilation(m.reshape(self.shape)))

    def disc(self, xy, r: float) -> np.ndarray:
        """Flat cell indices within ``r`` of ``xy``."""
        g = np.arange(-r, r + CELL_M, CELL_M)
        gx, gy = np.meshgrid(g, g)
        pts = np.c_[gx.ravel(), gy.ravel()][np.hypot(gx, gy).ravel() <= r] + np.asarray(xy, float)[:2]
        idx = self.index(pts)
        return np.unique(idx[idx >= 0])
