"""Grasp network (GR-ConvNet, Grasp-Anything / Jacquard weights) as a grip-candidate source for the planning layer.

The network sees a 224 x 224 image and gives, per pixel, a grasp quality (0..1), the closing angle
(as cos 2a / sin 2a: a parallel gripper is the same turned 180 degrees) and the jaw opening. We feed
it a *virtual top-down view*: the RGB-D points (overhead camera, or the wrist camera) re-projected
orthographically onto the table around the object, the highest point per cell, so a pixel is a fixed
size on the table and the angle is a yaw. Its peaks inside the object can become extra grip
candidates and its quality re-ranks the geometric ones (``Hint``); every candidate still goes
through ``planning.plan_grasp``'s width / finger-spot / covered / reach checks.

Planning's default (``candidate_source``, "fallback1"): the Jacquard depth network on a top-down
depth view rendered from the points planning already has, used only for the retries. The first grip
is geometry's best, unchanged; the network's peaks come next and ``Agent.pick`` tries them after a
physical miss (when geometry has no feasible grip at all they are the only ones). Chosen in the sim
(docs/grasp-net.md, 133 objects, the agent's 3-attempt loop): geometry 72, this 85 (+14 / -1);
irregular 28 -> 38, regular 23 -> 26, tapes 21 = 21. Used as the first choice instead (re-ranking or
network-only) it hurt tapes or regular objects. ``DDC_GRASP_NET=off`` (or another model file / path).
No model file or an error: None, planning is geometry only (logged once).

Models: ``scripts/fetch_grasp_net_onnx.sh`` (exported from the official weights; not in git).
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .geometry import transform_points

log = logging.getLogger(__name__)

N = 224  # network input / output size
WIDTH_SCALE = N / 2  # training labels: opening in pixels clipped to N/2, divided by N/2
MODELS = Path(__file__).resolve().parents[2] / "models"
DEFAULT_MODEL = "jacquard-grconvnet3-d.onnx"  # depth only: the view is rendered from points
VIEW_FILL = 0.5  # the object spans this share of the view (Jacquard / Grasp-Anything objects fill about half)
VIEW_MIN_M, VIEW_MAX_M = 0.10, 0.30
NET_WEIGHT = 2.0  # combined score = geometric score - NET_WEIGHT * quality (geometric: ~1 per 2 cm off the centroid)
PEAKS = 8  # network grip candidates per object
NEAR_MIDDLE_M = 0.01  # the network re-ranks only grips this close to the object's middle (view centre)
TABLE_M = 0.003  # lower is the table (as planning.track_points)


# -- the network --------------------------------------------------------------------------------
class GraspNet:
    """An exported GR-ConvNet on CPU onnxruntime. ``channels``: 1 depth, 3 RGB, 4 depth + RGB."""

    def __init__(self, path: str | Path):
        import onnxruntime as ort

        self.path = Path(path)
        so = ort.SessionOptions()
        so.intra_op_num_threads = 2  # ~0.1 s a view; not every core (the sim / console / other processes share them)
        self.sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        self.channels = self.sess.get_inputs()[0].shape[1]

    def __call__(self, rgb: np.ndarray | None, height: np.ndarray | None):
        """(quality, angle rad in image axes x right / y up, opening px) maps, smoothed like the paper's
        post-processing. ``rgb``: N x N x 3 uint8; ``height``: N x N metres above the table."""
        x = net_input(rgb, height, self.channels)
        q, c, s, w = self.sess.run(None, {"x": x})
        return decode(q[0, 0], c[0, 0], s[0, 0], w[0, 0])


def net_input(rgb, height, channels: int) -> np.ndarray:
    """The training normalisation: RGB /255 minus the image mean; depth (a camera above: -height)
    minus its mean, clipped to +-1 m; RGB-D is depth first."""
    parts = []
    if channels in (1, 4):
        d = -np.asarray(height, np.float32)
        parts.append(np.clip(d - d.mean(), -1, 1)[None])
    if channels in (3, 4):
        im = np.asarray(rgb, np.float32) / 255.0
        parts.append((im - im.mean()).transpose(2, 0, 1))
    return np.concatenate(parts)[None].astype(np.float32)


def decode(q, cos2, sin2, width):
    """Raw heads -> quality, angle (rad, in (-pi/2, pi/2]), opening (px); Gaussian smoothing (sigma 2, 2, 1)
    as in GR-ConvNet's post_process_output, except that cos 2a / sin 2a are smoothed, not the angle: it wraps
    at +-90 degrees and averaging across the wrap gives ~0 (review 2026-12-06: a bar along y came out 65 deg off)."""
    blur = lambda a, s: cv2.GaussianBlur(np.asarray(a, np.float32), (0, 0), s)  # noqa: E731
    return blur(q, 2.0), np.arctan2(blur(sin2, 2.0), blur(cos2, 2.0)) / 2.0, blur(width * WIDTH_SCALE, 1.0)


# -- virtual top-down view ------------------------------------------------------------------------
@dataclass
class View:
    """An orthographic top-down image of the table: pixel (u, v) <-> base (x, y). Image up is +x (away
    from the base), image left is +y: a real view from above, not mirrored."""

    centre: np.ndarray  # base xy at the image centre
    size: float  # metres across
    rgb: np.ndarray | None = None  # N x N x 3 uint8
    height: np.ndarray | None = None  # N x N, metres above the table (z of the highest point per cell)
    mask: np.ndarray | None = None  # N x N bool, the target object
    maps: tuple = field(default=(), repr=False)  # (quality, angle, opening) once the net has run

    @property
    def res(self) -> float:
        return self.size / N

    def to_px(self, xy) -> np.ndarray:
        xy = np.asarray(xy, float)
        u = (self.centre[1] - xy[..., 1]) / self.res + (N - 1) / 2
        v = (self.centre[0] - xy[..., 0]) / self.res + (N - 1) / 2
        return np.stack([u, v], -1)

    def to_xy(self, u, v) -> np.ndarray:
        return np.stack([self.centre[0] - (np.asarray(v, float) - (N - 1) / 2) * self.res,
                         self.centre[1] - (np.asarray(u, float) - (N - 1) / 2) * self.res], -1)


def angle_to_yaw(a):
    """Image angle (x right, y up; GR-ConvNet's opening direction) -> base-frame closing yaw."""
    return np.asarray(a) - np.pi / 2  # image right = base -y, image up = base +x


def yaw_to_angle(yaw):
    return np.asarray(yaw) + np.pi / 2


def view_size(obj_pts: np.ndarray) -> float:
    ext = float(np.max(np.ptp(obj_pts[:, :2], axis=0))) if len(obj_pts) else VIEW_MIN_M
    return float(np.clip(ext / VIEW_FILL, VIEW_MIN_M, VIEW_MAX_M))


def topdown(points: np.ndarray, colours: np.ndarray | None, centre, size: float, obj_pts: np.ndarray | None = None) -> View:
    """Render base-frame ``points`` (and their RGB ``colours``) as a top-down ``View``: per cell the
    highest point; cells nothing fell in are the table (height 0) or, for RGB, inpainted from around."""
    v = View(np.asarray(centre, float)[:2], float(size))
    uv = np.floor(v.to_px(points[:, :2]) + 0.5).astype(np.int64)
    ok = ((uv >= 0) & (uv < N)).all(1)
    uv, z = uv[ok], points[ok, 2]
    order = np.argsort(z)  # later writes win: the highest point per cell
    idx = uv[order, 1] * N + uv[order, 0]
    h = np.zeros(N * N, np.float32)
    seen = np.zeros(N * N, bool)
    h[idx], seen[idx] = z[order], True
    h, seen = np.maximum(h.reshape(N, N), 0), seen.reshape(N, N)
    small = cv2.morphologyEx(seen.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)).astype(bool) & ~seen
    # depth dropouts and sub-cell gaps are filled from around; big unseen areas (occlusion shadows) stay table
    h = np.where(small, cv2.dilate(h, np.ones((5, 5), np.uint8)), h)  # (cv2.inpaint is not usable on float heights)
    h = cv2.medianBlur(h, 5)  # depth speckle: the Jacquard nets (trained on clean synthetic depth) fire on it
    v.height = np.where(h < TABLE_M, 0, h)
    if colours is not None:
        rgb = np.zeros((N * N, 3), np.uint8)
        rgb[idx] = colours[ok][order]
        holes = (~seen).astype(np.uint8)
        v.rgb = cv2.inpaint(rgb.reshape(N, N, 3), holes, 3, cv2.INPAINT_TELEA) if holes.any() else rgb.reshape(N, N, 3)
    if obj_pts is not None:
        m = np.zeros((N, N), np.uint8)
        q = np.floor(v.to_px(obj_pts[:, :2]) + 0.5).astype(np.int64)
        q = q[((q >= 0) & (q < N)).all(1)]
        m[q[:, 1], q[:, 0]] = 1
        v.mask = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)).astype(bool)
    return v


def frame_points(frame, T_base_cam: np.ndarray, step: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Every valid depth pixel of an RGB-D frame as base-frame points and their colours."""
    d = frame.depth_m[::step, ::step]
    vs, us = np.nonzero(d > 0)
    P = transform_points(T_base_cam, frame.intrinsics.deproject(us * step, vs * step, d[vs, us]))
    return P, frame.rgb[::step, ::step][vs, us]


# -- candidates -----------------------------------------------------------------------------------
@dataclass
class Hint:
    """What ``planning.plan_grasp`` takes from a candidate source: extra grip seeds (base xy, closing
    yaw), whether to also try its geometric grid, and the final score of a candidate that passed the
    checks (lower is better) from its point, yaw and geometric score."""

    seeds: list[tuple[np.ndarray, float]]
    grid: bool
    view: View
    weight: float = NET_WEIGHT
    near: float = NEAR_MIDDLE_M  # re-rank only grips this close to the middle (inf: all)
    first: int = 0  # fallback: this many geometric candidates first, then the network's (the retries), then the other geometric ones

    def quality(self, xy, yaw: float) -> float:
        q, ang, _ = self.view.maps
        u, v = np.clip(np.floor(self.view.to_px(xy[:2]) + 0.5).astype(int), 0, N - 1)
        return float(q[v, u]) * (1 + np.cos(2 * (yaw_to_angle(yaw) - ang[v, u]))) / 2

    def score(self, xy, yaw: float, geometric: float) -> float:
        if self.first:
            return geometric  # fallback: order() puts the network's after the first geometric ones
        if not self.grid:
            return -self.quality(xy, yaw)
        if np.linalg.norm(np.asarray(xy[:2]) - self.view.centre) > self.near:
            return geometric  # far from the middle it swings when lifted and lands off (a tape held by its wall)
        return geometric - self.weight * self.quality(xy, yaw)


    def order(self, cands: list) -> list:
        """Planning's candidates (sorted by score) in the order to try them; fallback: the first ``first``
        geometric ones unchanged, then the network's seeds by quality (retries after a miss), then the rest."""
        if not self.first:
            return cands
        geo = [c for c in cands if c.source != "net"]
        net = sorted((c for c in cands if c.source == "net"), key=lambda c: -self.quality(c.point, c.yaw))
        return geo[: self.first] + net + geo[self.first :]


def peaks(view: View, k: int = PEAKS, min_q: float = 0.05) -> list[tuple[np.ndarray, float, float]]:
    """Up to ``k`` local maxima of the quality inside the object's mask: (base xy, closing yaw, quality)."""
    q, ang, _ = view.maps
    qm = np.where(view.mask, q, 0).astype(np.float32)
    local = (qm >= cv2.dilate(qm, np.ones((7, 7), np.uint8))) & (qm > min_q)
    vs, us = np.nonzero(local)
    best = np.argsort(-qm[vs, us])[:k]
    return [(view.to_xy(us[i], vs[i]), float(angle_to_yaw(ang[vs[i], us[i]])), float(qm[vs[i], us[i]])) for i in best]


def hint(net: GraspNet, view: View, use: str = "merge") -> Hint:
    """``use``: "net" (network peaks only, ranked by quality), "merge" (peaks + geometric grid, combined
    score), "rescore" (geometric grid only, combined score) or "fallbackK" (the best K geometric
    candidates first, unchanged; the network's peaks next, as the retries after a miss)."""
    view.maps = net(view.rgb, view.height)
    fallback = use.startswith("fallback")
    seeds = [(xy, yaw) for xy, yaw, _ in peaks(view)] if use in ("net", "merge") or fallback else []
    return Hint(seeds, use != "net", view, first=int(use.removeprefix("fallback") or 1) if fallback else 0)


# -- default source for the planning layer -------------------------------------------------------
_net: GraspNet | None = None
_failed = False


def model() -> GraspNet | None:
    """The network ``DDC_GRASP_NET`` names (a file in models/ or a path; default ``DEFAULT_MODEL``, "off": none), loaded once."""
    global _net, _failed
    if _net is None and not _failed:
        name = os.environ.get("DDC_GRASP_NET", DEFAULT_MODEL)
        path = Path(name) if os.sep in name else MODELS / name
        if name == "off":
            _failed = True  # the normal case: nothing to say
            log.debug("DDC_GRASP_NET=off: grip candidates from geometry only")
            return None
        try:
            _net = GraspNet(path)
            if _net.channels != 1:
                raise ValueError(f"{path.name} wants RGB; planning's view is depth only")
        except Exception as e:  # no model / no onnxruntime: geometry only
            _net, _failed = None, True
            log.warning("grasp net unavailable (%s): grip candidates from geometry only", e)
    return _net


def candidate_source(pts: np.ndarray, others: dict[str, np.ndarray], use: str = "fallback1") -> Hint | None:
    """Planning's default: a depth-only virtual top-down view rendered from the object's and its
    neighbours' base-frame points (what ``plan_grasp`` gets; the table is height 0)."""
    net = model()
    if net is None or len(pts) < 5:
        return None
    centre = pts[:, :2].mean(0)
    size = view_size(pts)
    near = [Q for Q in others.values() if len(Q)]
    allp = np.concatenate([pts, *near]) if near else pts
    view = topdown(allp, None, centre, size, obj_pts=pts)
    return hint(net, view, use)
