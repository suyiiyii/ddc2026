"""Grasp network (GR-ConvNet, Jacquard depth weights) as the planning layer's retry grips.

The network sees a 224 x 224 depth image and gives, per pixel, a grasp quality (0..1), the closing
angle (as cos 2a / sin 2a: a parallel gripper is the same turned 180 degrees) and the jaw opening. We
feed it a *virtual top-down view*: the base-frame points planning already has (the object and its
neighbours) rendered orthographically onto the table around the object, the highest point per cell,
so a pixel is a fixed size on the table and the angle is a yaw. Its peaks inside the object become
grip seeds (``Hint``) that go through ``planning.plan_grasp``'s width / finger-spot / covered / reach
checks like the geometric ones.

Off by default (owner, 2026-12-06: the board has neither onnxruntime nor the model; the focus is the
real arm). Opted in with ``DDC_GRASP_NET=jacquard-grconvnet3-d.onnx`` (in models/, from
``scripts/fetch_grasp_net_onnx.sh``, or a path), it is used only where its result is used
(``Agent.pick``): the first try is always geometry's best feasible grip, without the network; after a
physical miss (or when geometry has no feasible grip at all) the plan is made with
``candidate_source`` and the network's grips come first. In the sim (docs/grasp-net.md, the agent's
3-attempt loop, 129 objects): geometry 72, with it 86 (+16 / -2); irregular 27 -> 40, tapes and
regular objects not worse. Unset / "off", no model file, onnxruntime missing or an error: geometry only.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)

N = 224  # network input / output size
WIDTH_SCALE = N / 2  # training labels: opening in pixels clipped to N/2, divided by N/2
MODELS = Path(__file__).resolve().parents[2] / "models"
DEFAULT_MODEL = "jacquard-grconvnet3-d.onnx"  # the model to opt in with (DDC_GRASP_NET): depth only, the view is rendered from points
VIEW_FILL = 0.5  # the object spans this share of the view (Jacquard objects fill about half)
VIEW_MIN_M, VIEW_MAX_M = 0.10, 0.30
PEAKS = 8  # network grip candidates per object
TABLE_M = 0.003  # lower is the table (as planning.track_points)


# -- the network --------------------------------------------------------------------------------
class GraspNet:
    """An exported depth-only GR-ConvNet on CPU onnxruntime."""

    def __init__(self, path: str | Path):
        import onnxruntime as ort

        self.path = Path(path)
        so = ort.SessionOptions()
        so.intra_op_num_threads = 2  # ~0.15 s a view; not every core (the sim / console / other processes share them)
        self.sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        if (c := self.sess.get_inputs()[0].shape[1]) != 1:
            raise ValueError(f"{self.path.name} takes {c} channels; the view is depth only")

    def __call__(self, height: np.ndarray):
        """(quality, angle rad in image axes x right / y up, opening px) maps for an N x N height map
        (metres above the table)."""
        q, c, s, w = self.sess.run(None, {"x": net_input(height)})
        return decode(q[0, 0], c[0, 0], s[0, 0], w[0, 0])


def net_input(height) -> np.ndarray:
    """The training normalisation of depth (a camera above: -height): minus its mean, clipped to +-1 m."""
    d = -np.asarray(height, np.float32)
    return np.clip(d - d.mean(), -1, 1)[None, None].astype(np.float32)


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


def topdown(points: np.ndarray, centre, size: float, obj_pts: np.ndarray | None = None) -> View:
    """Render base-frame ``points`` as a top-down ``View``: per cell the highest point; cells nothing fell in
    are the table (height 0), small gaps filled from around; ``obj_pts`` give the object's mask."""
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
    h = cv2.medianBlur(h, 5)  # depth speckle: the Jacquard net (trained on clean synthetic depth) fires on it
    v.height = np.where(h < TABLE_M, 0, h)
    if obj_pts is not None:
        m = np.zeros((N, N), np.uint8)
        q = np.floor(v.to_px(obj_pts[:, :2]) + 0.5).astype(np.int64)
        q = q[((q >= 0) & (q < N)).all(1)]
        m[q[:, 1], q[:, 0]] = 1
        v.mask = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)).astype(bool)
    return v


# -- candidates -----------------------------------------------------------------------------------
@dataclass
class Hint:
    """What ``planning.plan_grasp`` takes from a candidate source: grip seeds (base xy, closing yaw) to check
    like its own, and ``order``: the network's (by quality) before geometry's."""

    seeds: list[tuple[np.ndarray, float]]
    view: View

    def quality(self, xy, yaw: float) -> float:
        q, ang, _ = self.view.maps
        u, v = np.clip(np.floor(self.view.to_px(xy[:2]) + 0.5).astype(int), 0, N - 1)
        return float(q[v, u]) * (1 + np.cos(2 * (yaw_to_angle(yaw) - ang[v, u]))) / 2

    def order(self, cands: list) -> list:
        """Planning's candidates (geometry's sorted by its score) in the order to try them."""
        net = sorted((c for c in cands if c.source == "net"), key=lambda c: -self.quality(c.point, c.yaw))
        return net + [c for c in cands if c.source != "net"]


def peaks(view: View, k: int = PEAKS, min_q: float = 0.05) -> list[tuple[np.ndarray, float, float]]:
    """Up to ``k`` local maxima of the quality inside the object's mask: (base xy, closing yaw, quality)."""
    q, ang, _ = view.maps
    qm = np.where(view.mask, q, 0).astype(np.float32)
    local = (qm >= cv2.dilate(qm, np.ones((7, 7), np.uint8))) & (qm > min_q)
    vs, us = np.nonzero(local)
    best = np.argsort(-qm[vs, us])[:k]
    return [(view.to_xy(us[i], vs[i]), float(angle_to_yaw(ang[vs[i], us[i]])), float(qm[vs[i], us[i]])) for i in best]


def hint(net: GraspNet, view: View) -> Hint:
    view.maps = net(view.height)
    return Hint([(xy, yaw) for xy, yaw, _ in peaks(view)], view)


# -- default source for the planning layer -------------------------------------------------------
_net: GraspNet | None = None
_failed = False


def model() -> GraspNet | None:
    """The depth model ``DDC_GRASP_NET`` names (a file in models/, e.g. ``DEFAULT_MODEL``, or a path; unset / "off": none), loaded once."""
    global _net, _failed
    if _net is None and not _failed:
        name = os.environ.get("DDC_GRASP_NET", "off")
        path = Path(name) if os.sep in name else MODELS / name
        if name == "off":
            _failed = True  # the normal case: nothing to say
            log.debug("DDC_GRASP_NET unset / off: grip candidates from geometry only")
            return None
        try:
            _net = GraspNet(path)
        except Exception as e:  # no model / no onnxruntime: geometry only
            _net, _failed = None, True
            log.warning("grasp net unavailable (%s): grip candidates from geometry only", e)
    return _net


def candidate_source(pts: np.ndarray, others: dict[str, np.ndarray]) -> Hint | None:
    """The network's grips for the object made of ``pts``, on a top-down depth view of it and its neighbours
    (the table is height 0); None without the model."""
    net = model()
    if net is None or len(pts) < 5:
        return None
    near = [Q for Q in others.values() if len(Q)]
    view = topdown(np.concatenate([pts, *near]) if near else pts, pts[:, :2].mean(0), view_size(pts), obj_pts=pts)
    return hint(net, view)
