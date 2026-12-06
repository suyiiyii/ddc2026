"""Object detection in RGB images and 3D localisation from aligned depth.

``Detector`` implementations return image-space detections; ``locate`` turns one into a base-frame
point using the depth frame and the camera's extrinsics. Detectors are swappable: ``ColorDetector``
is a deterministic baseline for the sim and tests; a vision-LLM detector plugs in behind the same
protocol for open-vocabulary queries on real images.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import cv2
import numpy as np

from .geometry import transform_points
from .interfaces import RGBDFrame


@dataclass
class Detection:
    label: str
    bbox: tuple[int, int, int, int]  # x0, y0, x1, y1 (pixels, exclusive end)
    score: float
    mask: np.ndarray | None = None  # (H, W) bool, optional

    @property
    def center(self) -> tuple[float, float]:
        x0, y0, x1, y1 = self.bbox
        return ((x0 + x1 - 1) / 2, (y0 + y1 - 1) / 2)


SCAN_QUERY = "桌面上所有可以抓取的物体"  # Detector.detect(rgb, SCAN_QUERY) lists everything it can see


class Detector(Protocol):
    def detect(self, rgb: np.ndarray, query: str) -> list[Detection]:
        """Detections matching ``query``, best first. Empty list if nothing matches."""
        ...


# Hue ranges in OpenCV units (0..179). Saturation/value floors reject the table and grey arm.
_HUES: dict[str, list[tuple[int, int]]] = {
    "red": [(0, 8), (172, 179)],
    "yellow": [(20, 35)],
    "green": [(45, 85)],
    "blue": [(100, 130)],
}


class ColorDetector:
    """Finds saturated blobs whose colour word appears in the query ("red block", "找蓝色的")."""

    _ALIASES = {"红": "red", "黄": "yellow", "绿": "green", "蓝": "blue"}

    def __init__(self, min_area: int = 30, min_saturation: int = 120, min_value: int = 60):
        self.min_area = min_area
        self.min_saturation = min_saturation
        self.min_value = min_value

    def _colour(self, query: str) -> str | None:
        q = query.lower()
        for name in _HUES:
            if name in q:
                return name
        for zh, name in self._ALIASES.items():
            if zh in query:
                return name
        return None

    def detect(self, rgb: np.ndarray, query: str) -> list[Detection]:
        colours = list(_HUES) if query == SCAN_QUERY else [c for c in [self._colour(query)] if c]
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        out = []
        for colour in colours:
            mask = np.zeros(h.shape, bool)
            for lo, hi in _HUES[colour]:
                mask |= (h >= lo) & (h <= hi)
            mask &= (s >= self.min_saturation) & (v >= self.min_value)
            n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
            for i in range(1, n):
                x, y, w, hh, area = stats[i]
                if area < self.min_area:
                    continue
                out.append(Detection(label=colour, bbox=(x, y, x + w, y + hh), score=float(area), mask=labels == i))
        out.sort(key=lambda d: d.score, reverse=True)
        return out


@dataclass
class Located:
    position: np.ndarray  # base-frame centre of the object's top-face footprint (m): a ring's is in its hole
    top_z: float  # height of the top surface above the table (m)
    n_points: int  # depth pixels used
    # Top-face footprint from PCA of the top points: extent along its long and short axes (m) and
    # the base-frame yaw of the short axis, i.e. the direction fingers should close along.
    length: float = 0.0
    width: float = 0.0
    grasp_yaw: float = 0.0
    aim: np.ndarray | None = None  # a top-face point on the object itself (not in a ring's hole or a U's gap): where to aim a grip
    footprint: np.ndarray | None = None  # (N, 2) base xy of its top face, one point per 3 mm cell: the area it covers


def locate(
    det: Detection,
    frame: RGBDFrame,
    T_base_cam: np.ndarray,
    erode_px: int = 2,
    table_z: float = 0.0,
    min_height: float = 0.004,
) -> Located | None:
    """Base-frame position of a detected object from aligned depth.

    With a mask: use the mask's depth pixels, eroded to drop edges where depth bleeds onto the
    background. With only a bbox (e.g. from a VLM): keep the bbox pixels standing at least
    ``min_height`` above the table plane, i.e. segment by height. The top surface is the 80th
    percentile of height so a few stray background points cannot pull it down.
    """
    H, W = frame.depth_m.shape
    valid = frame.depth_m > 0
    if det.mask is not None:
        region = det.mask.astype(np.uint8)
        if erode_px > 0:
            eroded = cv2.erode(region, np.ones((2 * erode_px + 1,) * 2, np.uint8))
            if eroded.sum() >= max(5, 0.3 * region.sum()):  # thin things (tweezers) would erode to a speck
                region = eroded
        region = region.astype(bool) & valid
        vs, us = np.nonzero(region)
        if len(us) < 5:
            return None
        pts = transform_points(T_base_cam, frame.intrinsics.deproject(us, vs, frame.depth_m[vs, us]))
    else:
        x0, y0, x1, y1 = (int(c) for c in det.bbox)
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
        box = np.zeros((H, W), bool)
        box[y0:y1, x0:x1] = True
        vs, us = np.nonzero(box & valid)
        if len(us) < 5:
            return None
        pts = transform_points(T_base_cam, frame.intrinsics.deproject(us, vs, frame.depth_m[vs, us]))
        above = pts[:, 2] > table_z + min_height
        if above.sum() < 5:
            return None
        # A loose box can also cover part of a neighbour (or the arm): split the above-table pixels
        # at depth jumps > 1 cm, then keep the blob that holds the most pixels in the box's centre.
        blob = np.zeros((H, W), np.uint8)
        blob[vs[above], us[above]] = 1
        d = frame.depth_m
        jump = np.zeros((H, W), bool)
        jump[:, :-1] |= np.abs(np.diff(d, axis=1)) > 0.01
        jump[:-1, :] |= np.abs(np.diff(d, axis=0)) > 0.01
        blob[jump] = 0
        n, labels = cv2.connectedComponents(blob, connectivity=8)
        if n > 2:
            cx0, cy0, cx1, cy1 = (x0 * 3 + x1) // 4, (y0 * 3 + y1) // 4, (x0 + x1 * 3) // 4 + 1, (y0 + y1 * 3) // 4 + 1
            centre = np.bincount(labels[cy0:cy1, cx0:cx1].ravel(), minlength=n)
            centre[0] = 0
            keep = labels[vs, us] == int(np.argmax(centre))
            above &= keep
        pts, us, vs = pts[above], us[above], vs[above]

    top_z = float(np.percentile(pts[:, 2], 80))
    on_top = pts[:, 2] >= top_z - 0.01  # points on (or near) the top face
    top = pts[on_top]
    aim = _inside_point(us[on_top], vs[on_top], top[:, :2], (H, W))
    length, width, yaw, c = _footprint(top[:, :2])
    _, first = np.unique(np.floor(top[:, :2] / 0.003).astype(np.int64), axis=0, return_index=True)
    return Located(np.array([c[0], c[1], top_z]), top_z, len(pts), length, width, yaw, np.array([aim[0], aim[1], top_z]), top[first, :2])


def _inside_point(us, vs, xy, shape) -> np.ndarray:
    """A top-face point that lies on the object: the centre if it is well inside the top-face mask,
    else, of the pixels deepest inside it (distance transform >= 80 % of its max), the one nearest the
    centre. The centre of pliers or an open U lies in the gap between the handles (task G, 2026-12-05:
    picks missed there; aiming 1-2 cm toward the jaws worked)."""
    m = np.zeros(shape, np.uint8)
    m[vs, us] = 1
    dist = cv2.distanceTransform(np.pad(m, 1), cv2.DIST_L2, 3)[1:-1, 1:-1][vs, us]
    c = np.median(xy, axis=0)
    near = np.linalg.norm(xy - c, axis=1)
    j = int(np.argmin(near))
    if near[j] < 0.003 and dist[j] >= 0.5 * dist.max():
        return c
    cand = xy[dist >= 0.8 * dist.max()]
    return cand[np.argmin(np.linalg.norm(cand - c, axis=1))]


def _footprint(xy: np.ndarray) -> tuple[float, float, float, np.ndarray]:
    """(length, width, yaw of the short axis in [-pi/2, pi/2), centre) of a 2D point set: the extents and the
    middle of its bounding rectangle along the PCA axes (the middle, not the mean: where more of an object shows
    on one side, the mean leans that way)."""
    if len(xy) < 3:
        return 0.0, 0.0, 0.0, (xy.mean(0) if len(xy) else np.zeros(2))
    m = xy.mean(0)
    _, vecs = np.linalg.eigh(np.cov((xy - m).T))  # ascending: vecs[:, 0] is the short axis
    proj = (xy - m) @ vecs
    ext = [float(np.ptp(proj[:, i])) for i in (1, 0)]
    centre = m + vecs @ ((proj.max(0) + proj.min(0)) / 2)
    yaw = float(np.arctan2(vecs[1, 0], vecs[0, 0]))
    yaw = (yaw + np.pi / 2) % np.pi - np.pi / 2  # fingers are symmetric: yaw and yaw+pi are equal
    return ext[0], ext[1], yaw, centre
