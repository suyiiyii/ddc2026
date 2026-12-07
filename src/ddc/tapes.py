"""The overhead 335's pose, live, from two red tape squares on the arm's base plate.

主人 2026-12-06「335 的那个东西现在没有固定的位置，只有一个大概的方位，并且是会变动的」「那两个红胶带会一直粘在那里不动」:
the 335 has no fixed mount, so instead of a one-off ``T_base_overhead`` its pose is solved again from what it sees.
One update: the table plane from the 335's depth (RANSAC) gives roll, pitch and height; the two tapes (measured once
in the base frame, ``python -m ddc.calibrate tapes``, ``overhead_tapes`` in calib/handeye.json) give x, y and yaw.
Other red things on the bench (the tape roll, strips on the table edge, the pink keycap) are rejected by size and
shape, by height (the tapes lie on the plate, above the table and flat with the plate around them) and by the pair's
spacing. ``TapeRegistration`` keeps a median of the last good solutions, holds it while the arm covers a tape, and
logs 「335 挪了」 when it jumps. ``LiveOverhead`` is the overhead camera with that pose (``T()``, per frame).
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .geometry import transform_points
from .interfaces import RGBDFrame

log = logging.getLogger(__name__)

TAPE_SIDE_M = (0.006, 0.04)  # tape side as seen (square root of its area); the bench's are ~13 mm
TAPE_H_M = (0.005, 0.02)  # the tapes' height above the table plane: the plate (real 9-10 mm; strips on the table ~2 mm, keycaps 26 mm)
FLAT_M = 0.005  # a tape lies flat on the plate: its depth and the plate around it agree (a keycap stands above the table)
PAIR_M = 0.015  # the pair's spacing may differ this much from the measured one
PAIR_DH_M = 0.005  # both on the same plate
TABLE_H_M = (-0.002, 0.005)  # a tape stuck on the table cloth (overhead_tapes rows 2..)
SEARCH_M = 0.05  # an anchor is looked for this far around where the base pair (or the last pose) puts it
TABLE_TOL_M = 0.005  # a table tape further than this from where the base pair puts it was moved: not used
RING_PX = 5  # the plate around a tape, in pixels
PLANE_TOL_M = 0.004
NEAR_M = 0.5  # plane points: within this of a red candidate (the floor beside the bench is ~0.7 m lower)


@dataclass
class Blob:
    uv: np.ndarray  # pixel centroid
    side_m: float
    inner: np.ndarray  # camera-frame points on the blob (may be empty: no depth on red tape at times)
    ring: np.ndarray  # camera-frame points just around it
    h: float = math.nan  # height above the table plane
    p: np.ndarray | None = None  # camera-frame centre: the centroid's ray on the plane raised by h
    red: bool = True  # red hue (a table tape must be); False: the base tapes' pink-violet as the wrist camera sees them


def red_blobs(frame: RGBDFrame, side=TAPE_SIDE_M, min_fill: float = 0.6, max_aspect: float = 2.5) -> list[Blob]:
    """Red (or, for the base tapes, pink-violet: ``Blob.red`` False), square-ish blobs of a tape's size (from depth),
    not cut by the image border. The base tapes are red to the 335 but pink-violet to the wrist 305 (H ~132, S ~92,
    V ~244 on the blue-lit plate, real 12-06); blue (the plate H ~108, the pliers H ~119) stays out."""
    hsv = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    hue_red = ((h <= 10) | (h >= 165)) & (s >= 90) & (v >= 60)
    red = (hue_red | ((h >= 125) & (h < 165) & (s >= 70) & (v >= 120))).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(red, connectivity=8)
    H, W = red.shape
    k, out = frame.intrinsics, []
    kernel = np.ones((2 * RING_PX + 1,) * 2, np.uint8)
    for i in range(1, n):
        x, y, w, hh, area = st[i]
        if area < 12 or x == 0 or y == 0 or x + w == W or y + hh == H:
            continue
        x0, y0, x1, y1 = max(x - RING_PX, 0), max(y - RING_PX, 0), min(x + w + RING_PX, W), min(y + hh + RING_PX, H)
        sub = lab[y0:y1, x0:x1] == i
        ring = cv2.dilate(sub.astype(np.uint8), kernel).astype(bool) & (red[y0:y1, x0:x1] == 0)
        dep = frame.depth_m[y0:y1, x0:x1]

        def pts(m, dep=dep, x0=x0, y0=y0):
            vv, uu = np.nonzero(m & (dep > 0))
            return k.deproject(uu + x0, vv + y0, dep[vv, uu]).reshape(-1, 3)

        inner, around = pts(sub), pts(ring)
        z = np.median(inner[:, 2]) if len(inner) >= 5 else np.median(around[:, 2]) if len(around) >= 5 else None
        if z is None:
            continue
        side_m = math.sqrt(area) * z / k.fx
        if not side[0] <= side_m <= side[1]:
            continue
        vv, uu = np.nonzero(sub)
        _, (rw, rh), _ = cv2.minAreaRect(np.c_[uu, vv].astype(np.float32))
        rw, rh = max(rw, 1.0), max(rh, 1.0)
        if area / (rw * rh) < min_fill or max(rw, rh) / min(rw, rh) > max_aspect:
            continue
        out.append(Blob(np.asarray(cen[i], float), side_m, inner, around, red=bool(hue_red[y0:y1, x0:x1][sub].mean() > 0.5)))
    return out


def fit_plane(pts: np.ndarray, tol: float = PLANE_TOL_M, iters: int = 300, seed: int = 0):
    """Dominant plane ``n·p + d = 0`` (RANSAC, then least squares on its inliers), ``d > 0``: the camera (the origin)
    on the side ``n`` points to. Returns n, d, inlier fraction, inlier RMS (m)."""
    rng = np.random.default_rng(seed)
    a, b, c = (pts[rng.integers(0, len(pts), iters)] for _ in range(3))
    n = np.cross(b - a, c - a)
    norm = np.linalg.norm(n, axis=1)
    ok = norm > 1e-9
    n, a = n[ok] / norm[ok, None], a[ok]
    d = -(n * a).sum(1)
    sub = pts[rng.integers(0, len(pts), min(len(pts), 3000))]  # hypotheses scored on a sample: the board's CPU
    best = int(np.argmax((np.abs(sub @ n.T + d) < tol).sum(0)))
    inl = np.abs(pts @ n[best] + d[best]) < tol
    c0 = pts[inl].mean(0)
    n = np.linalg.svd(pts[inl] - c0, full_matrices=False)[2][2]
    d = -float(n @ c0)
    if d < 0:
        n, d = -n, -d
    r = pts @ n + d
    inl = np.abs(r) < tol
    return n, d, float(inl.mean()), float(np.sqrt(np.mean(r[inl] ** 2)))


def anchor_names(n: int) -> list[str]:
    """``overhead_tapes`` rows: the two base-plate tapes (+y first), then tapes stuck on the table."""
    return ["base_left", "base_right"] + [f"table_{i}" for i in range(1, n - 1)]


def solve(n: np.ndarray, cam: np.ndarray, base: np.ndarray) -> tuple[np.ndarray, float]:
    """``T_base_cam`` from the table normal ``n`` (camera frame; it is base z) and anchors seen at ``cam`` (camera
    frame) known at ``base`` (base frame), 2 or more: yaw and x, y by 2D least squares (Kabsch) on the table, z from
    the anchors' heights. Also the anchors' RMS residual on the table (m)."""
    ez = n / np.linalg.norm(n)
    a = np.array([1.0, 0.0, 0.0]) if abs(ez[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = a - (a @ ez) * ez
    e1 /= np.linalg.norm(e1)
    R0 = np.stack([e1, np.cross(ez, e1), ez])  # camera -> a frame with base z
    q, Q = (cam @ R0.T)[:, :2], base[:, :2]
    q, Q = q - q.mean(0), Q - Q.mean(0)
    th = math.atan2(float(np.sum(q[:, 0] * Q[:, 1] - q[:, 1] * Q[:, 0])), float(np.sum(q * Q)))
    c, s = math.cos(th), math.sin(th)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ R0
    t = (base - cam @ R.T).mean(0)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    r = base - transform_points(T, cam)
    return T, float(np.sqrt(np.mean(np.sum(r[:, :2] ** 2, axis=1))))


def estimate(frame: RGBDFrame, tapes: np.ndarray, prior: np.ndarray | None = None, stride: int = 6,
             table_out: list | None = None) -> tuple[np.ndarray | None, dict]:
    """One frame's ``T_base_cam`` from the table plane and the anchors (``overhead_tapes``, ``anchor_names``) seen, None
    with fewer than two; and its quality: candidates, plane inliers / RMS, the base pair's spacing error and height,
    the anchors used and dropped, their residual, and why it failed. The base pair is found by its spacing; a table
    tape (not rigid with the arm: the cloth can be bumped) only where the base pair (else ``prior``, the last good pose)
    puts it, and dropped when more than ``TABLE_TOL_M`` off. Without the pair, anchors near where ``prior`` puts them."""
    P = np.asarray(tapes, float).reshape(-1, 3)
    names = anchor_names(len(P))
    q: dict = {"ok": False}
    blobs = red_blobs(frame)
    q["red"] = len(blobs)
    if len(blobs) < 2:
        q["why"] = "红块不到两个"
        return None, q
    k = frame.intrinsics
    dep = frame.depth_m[::stride, ::stride]
    vv, uu = np.nonzero(dep > 0)
    pts = k.deproject(uu * stride, vv * stride, dep[vv, uu])
    centres = np.array([np.median(np.r_[b.inner, b.ring], axis=0) for b in blobs])
    near = np.min(np.linalg.norm(pts[:, None, :] - centres[None], axis=2), axis=1) < NEAR_M
    if near.sum() < 500:
        q["why"] = "桌面深度点太少"
        return None, q
    n, d, frac, rms = fit_plane(pts[near])
    q.update(plane_inliers=round(frac, 3), plane_rms_mm=round(rms * 1000, 2))
    plate, table = [], []
    for b in blobs:
        h_in = float(np.median(b.inner @ n + d)) if len(b.inner) >= 5 else math.nan
        h_ring = float(np.median(b.ring @ n + d)) if len(b.ring) >= 5 else math.nan
        b.h = h_ring if not math.isnan(h_ring) else h_in
        if abs(h_in - h_ring) > FLAT_M:  # nan compares False: one side missing is fine
            continue
        kind = plate if TAPE_H_M[0] <= b.h <= TAPE_H_M[1] else table if TABLE_H_M[0] <= b.h <= TABLE_H_M[1] and b.red else None
        if kind is not None:
            ray = np.array([(b.uv[0] - k.cx) / k.fx, (b.uv[1] - k.cy) / k.fy, 1.0])
            b.p = ray * (b.h - d) / (n @ ray)
            kind.append(b)
    q["on_plate"], q["on_table"] = len(plate), len(table)
    if table_out is not None:  # learn_table: the table-height candidates
        table_out[:] = table
    L = float(np.linalg.norm(P[1] - P[0]))
    best = None
    for i in range(len(plate)):
        for j in range(i + 1, len(plate)):
            a, b = plate[i], plate[j]
            dl, dh = abs(float(np.linalg.norm(a.p - b.p)) - L), abs(a.h - b.h)
            if dl < PAIR_M and dh < PAIR_DH_M and max(a.side_m, b.side_m) / min(a.side_m, b.side_m) < 1.6:
                if best is None or dl + dh < best[0]:
                    best = (dl + dh, a, b, dl)
    seen: dict[int, Blob] = {}
    ref = prior
    if best is not None:
        _, a, b, dl = best
        # Which tape is which: the image centre looks at the table in front of the arm (base +x), never behind it.
        centre = np.array([0.0, 0.0, 1.0]) * -d / n[2] if abs(n[2]) > 1e-6 else np.zeros(3)
        ref, seen = max(((solve(n, np.array([x.p, y.p]), P[:2])[0], {0: x, 1: y}) for x, y in ((a, b), (b, a))),
                        key=lambda c: transform_points(c[0], centre)[0])
        q.update(pair_err_mm=round(dl * 1000, 1), tape_h_mm=round((a.h + b.h) / 2 * 1000, 1),
                 tape_px=[np.round(a.uv, 1).tolist(), np.round(b.uv, 1).tolist()])
    elif prior is not None:  # a base tape covered: the other one where the last pose puts it
        for i in (0, 1):
            if (m := _nearest(plate, transform_points(np.linalg.inv(prior), P[i]), SEARCH_M)) is not None:
                seen[i] = m
    dropped = []
    if ref is not None:
        inv = np.linalg.inv(ref)
        for i in range(2, len(P)):
            want = transform_points(inv, P[i])
            if (m := _nearest(table, want, SEARCH_M)) is not None:
                off = m.p - want
                if np.linalg.norm(off - (off @ n) * n) <= TABLE_TOL_M:  # on the table: a bumped cloth moves it sideways
                    seen[i] = m
                else:
                    dropped.append(names[i])
    q["dropped"] = dropped
    if len(seen) < 2:
        q["why"] = "认出的胶带不到两块"
        return None, q
    idx = sorted(seen)
    T, res = solve(n, np.array([seen[i].p for i in idx]), P[idx])
    q.update(ok=True, anchors={names[i]: np.round(seen[i].uv, 1).tolist() for i in idx}, residual_mm=round(res * 1000, 2))
    return T, q


def _nearest(blobs: list[Blob], p: np.ndarray, within: float) -> Blob | None:
    b = min(blobs, key=lambda b: float(np.linalg.norm(b.p - p)), default=None)
    return b if b is not None and np.linalg.norm(b.p - p) <= within else None


def _median_pose(Ts) -> np.ndarray:
    t = np.median([T[:3, 3] for T in Ts], axis=0)
    qs = Rotation.from_matrix([T[:3, :3] for T in Ts]).as_quat()
    qs *= np.sign(qs @ qs[0])[:, None]  # one hemisphere
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = Rotation.from_quat(np.median(qs, axis=0)).as_matrix(), t
    return T


def pose_delta(A: np.ndarray, B: np.ndarray) -> tuple[float, float]:
    """(mm, deg) between two poses."""
    c = (np.trace(A[:3, :3].T @ B[:3, :3]) - 1) / 2
    return float(np.linalg.norm(A[:3, 3] - B[:3, 3]) * 1000), float(np.degrees(np.arccos(np.clip(c, -1, 1))))


class TapeRegistration:
    """``T`` is the median of the last ``window`` good single-frame solutions; a frame without both tapes (the arm
    over the plate) keeps it. When it moves more than ``jump`` (mm, deg) it logs 「335 挪了」: the median needs most of
    the window on the new pose, so one bad frame never moves it."""

    def __init__(self, tapes, window: int = 5, jump=(20.0, 2.0)):
        self.tapes = np.asarray(tapes, float).reshape(-1, 3)
        self._good: deque = deque(maxlen=window)
        self.jump = jump
        self.T: np.ndarray | None = None
        self.quality: dict = {"ok": False, "why": "还没看过"}
        self.good_at = -math.inf  # time.monotonic() of the last good frame
        self.moves = 0
        self._lock = threading.Lock()

    def _estimate(self, frame: RGBDFrame):  # markers.MarkerRegistration: the ArUco markers first
        return estimate(frame, self.tapes, prior=self.T)

    def update(self, frame: RGBDFrame) -> bool:
        T, q = self._estimate(frame)
        with self._lock:
            if q.get("dropped") and not self.quality.get("dropped"):
                log.warning("桌面胶带被挪了：%s 离底座胶带算出的位置超过 %.0f mm，先不用它", q["dropped"], TABLE_TOL_M * 1000)
            if T is not None:
                self._good.append(T)
                new = _median_pose(self._good)
                if self.T is not None and ((dmm := pose_delta(self.T, new))[0] > self.jump[0] or dmm[1] > self.jump[1]):
                    self.moves += 1
                    log.warning("335 挪了：%.0f mm / %.1f°（胶带重新定位，新 T_base_overhead 位置 %s）", *dmm, np.round(new[:3, 3], 3).tolist())
                self.T, self.good_at = new, time.monotonic()
            q["held"] = T is None and self.T is not None
            q["age_s"] = round(time.monotonic() - self.good_at, 1) if self.T is not None else None
            self.quality = q
        return T is not None


class LiveOverhead:
    """The overhead camera, its pose re-solved from the tapes on a read at most every ``period`` s (the frame the
    caller gets is the one solved on, so ``T()`` right after ``read()`` belongs to that frame)."""

    def __init__(self, camera, registration: TapeRegistration, period: float = 1.0):
        self.camera, self.registration, self.period = camera, registration, period
        self._at = -math.inf

    def __getattr__(self, name):  # name, intrinsics, pause / resume, close ...
        return getattr(self.camera, name)

    def read(self, *a, **kw) -> RGBDFrame:
        frame = self.camera.read(*a, **kw)
        if time.monotonic() - self._at >= self.period:
            self._at = time.monotonic()
            self.registration.update(frame)
        return frame

    def T(self) -> np.ndarray:
        if self.registration.T is None:
            raise RuntimeError(f"335 还没配准上：{self.registration.quality}")
        return self.registration.T

    def register(self, frames: int = 10) -> bool:
        """Read up to ``frames`` frames until one solves (startup: is the 335 usable as the global view?)."""
        for _ in range(frames):
            frame = self.camera.read()
            self._at = time.monotonic()
            if self.registration.update(frame):
                return True
        return False


def learn_table(frames, tapes, reach: float = 0.35) -> list[np.ndarray]:
    """Base-frame positions of the tapes stuck on the table, from the 335 itself: each frame registered by the base pair
    alone (``tapes`` rows 0, 1), every table-height red blob within ``reach`` of the base placed on the table plane;
    the median of each that shows in at least 80 % of the registered frames."""
    pts, ok = [], 0
    for f in frames:
        table: list[Blob] = []
        T, _ = estimate(f, np.asarray(tapes, float).reshape(-1, 3)[:2], table_out=table)
        if T is None:
            continue
        ok += 1
        pts += [p for b in table if np.hypot(*(p := transform_points(T, b.p))[:2]) <= reach]
    return cluster(pts, 2 * math.ceil(0.8 * ok)) if ok else []  # cluster keeps groups seen in half its `frames`


def tapes_seen(frame: RGBDFrame, T_base_cam: np.ndarray, table_z: float, reach: float = 0.35) -> list[np.ndarray]:
    """Base-frame centres of tape-like red blobs in one frame of a camera at a known pose (the wrist camera,
    ``python -m ddc.calibrate tapes``): on the plate (``TAPE_H_M`` above ``table_z``) or on the table (``TABLE_H_M``),
    flat with what is around them, within ``reach`` of the base."""
    out = []
    k = frame.intrinsics
    for b in red_blobs(frame):
        z_in = float(np.median(transform_points(T_base_cam, b.inner)[:, 2])) if len(b.inner) >= 5 else math.nan
        z_ring = float(np.median(transform_points(T_base_cam, b.ring)[:, 2])) if len(b.ring) >= 5 else math.nan
        z = z_ring if not math.isnan(z_ring) else z_in
        if not (TAPE_H_M[0] <= z - table_z <= TAPE_H_M[1] or TABLE_H_M[0] <= z - table_z <= TABLE_H_M[1] and b.red) or abs(z_in - z_ring) > FLAT_M:
            continue
        depth = float(np.median(np.r_[b.inner, b.ring][:, 2]))
        p = transform_points(T_base_cam, k.deproject(b.uv[0], b.uv[1], depth)[None])[0]
        if np.hypot(p[0], p[1]) <= reach:
            out.append(p)
    return out


def cluster(points, frames: int, tol: float = 0.02) -> list[np.ndarray]:
    """Median of each group of ``points`` within ``tol`` of each other that came up in at least half the ``frames``."""
    groups: list[list[np.ndarray]] = []
    for p in points:
        g = next((g for g in groups if np.linalg.norm(np.median(g, axis=0) - p) < tol), None)
        (g.append(p) if g is not None else groups.append([p]))
    return [np.median(g, axis=0) for g in groups if len(g) >= max(1, frames // 2)]
