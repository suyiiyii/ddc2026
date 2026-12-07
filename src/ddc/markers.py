"""The overhead 335's pose, live, from printed ArUco markers (instead of the red tapes in ``tapes.py``).

主人 2026-12-07 16:2x「你去叫软件会话去写相关代码吧」: markers printed on the thermal printer (cv2.aruco DICT_4X4_50,
ids 0-7; black square 6/8 of the print, one white cell around it) to stick on the bench. The planned layout (may change):
0, 1 base plate left / right (the tapes' place), 2 table centre (the table tape's), 3, 4 drawer cabinet front, 5 the
work zone centre (optional), 6, 7 spare. ``ANCHOR_IDS`` place the 335; the cabinet ones are only located (``locate``).

Each marker's four corners are measured once in the base frame (``python -m ddc.calibrate markers --side-mm <black
square side>``: the wrist camera at the flange pose x ``T_flange_wrist``, as for the tapes) and saved as
``overhead_markers`` in calib/handeye.json, one row per marker: id, then the corners TL, TR, BR, BL (x, y, z each, m).
The printed side (``aruco_side_m``) is only needed to measure them and for ``locate``: placing the 335 is a PnP on the
saved corners, all markers seen at once. Fewer than two anchors in a frame gives no pose (one small marker's tilt is
ambiguous): ``MarkerRegistration`` then tries the tapes, else keeps its last pose, as ``TapeRegistration`` does.
"""

from __future__ import annotations

import cv2
import numpy as np

from .geometry import transform_points
from .interfaces import RGBDFrame
from .tapes import TapeRegistration, estimate as tapes_estimate

ANCHOR_IDS = (0, 1, 2, 5)  # rigid with the bench: base plate L / R, table centre, work zone; 3, 4 the cabinet (moves)
REPROJ_PX = 3.0  # after the joint solve, a marker whose corners land further off than this was moved: dropped
MIN_SEEN = 3  # calibrate: a marker needs this many sightings to be saved

_detector = None


def _det():
    global _detector
    if _detector is None:
        p = cv2.aruco.DetectorParameters()
        p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        _detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), p)
    return _detector


def detect(rgb: np.ndarray) -> dict[int, np.ndarray]:
    """id -> its four image corners (4 x 2: TL, TR, BR, BL of the printed marker)."""
    corners, ids, _ = _det().detectMarkers(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
    return {} if ids is None else {int(i): c.reshape(4, 2).astype(float) for i, c in zip(ids.ravel(), corners)}


def _K(k) -> np.ndarray:
    return np.array([[k.fx, 0, k.cx], [0, k.fy, k.cy], [0, 0, 1]], float)


def square(side: float) -> np.ndarray:
    """The black square's corners in the marker frame (x right, y up the print, z out of it), TL, TR, BR, BL."""
    h = side / 2
    return np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], float)


def _T(rvec, tvec) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = cv2.Rodrigues(rvec)[0], np.ravel(tvec)
    return T


def marker_pose(corners: np.ndarray, side: float, k, depth: np.ndarray | None = None) -> np.ndarray:
    """``T_cam_marker`` of one marker from its image corners (IPPE: the square's own solve). A small square's tilt is
    poorly fixed by its corners (degrees, a few mm at the corners); with ``depth`` (the frame's, m) the print's plane is
    taken from the depth inside it: the marker turned onto that normal, its centre moved onto the plane."""
    _, rvec, tvec = cv2.solvePnP(square(side), corners, _K(k), None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    T = _T(rvec, tvec)
    if depth is None:
        return T
    mask = np.zeros(depth.shape, np.uint8)
    cv2.fillConvexPoly(mask, np.round(corners).astype(np.int32), 1)
    mask = cv2.erode(mask, np.ones((5, 5), np.uint8)).astype(bool) & (depth > 0)
    vv, uu = np.nonzero(mask)
    if len(vv) < 30:
        return T
    pts = k.deproject(uu, vv, depth[vv, uu]).reshape(-1, 3)
    c0 = pts.mean(0)
    n = np.linalg.svd(pts - c0, full_matrices=False)[2][2]
    n = n if n @ T[:3, 2] > 0 else -n
    ax = np.cross(T[:3, 2], n)
    T[:3, :3] = cv2.Rodrigues(ax / (np.linalg.norm(ax) + 1e-12) * np.arcsin(np.clip(np.linalg.norm(ax), 0, 1)))[0] @ T[:3, :3]
    ray = T[:3, 3] / T[2, 3]
    T[:3, 3] = ray * (n @ c0) / (n @ ray)  # the centre's ray meets the depth plane
    return T


def locate(frame: RGBDFrame, T_base_cam: np.ndarray, side: float) -> dict[int, np.ndarray]:
    """id -> ``T_base_marker`` of every marker in a frame of a camera at a known pose (its depth used, see
    ``marker_pose``): the cabinet's 3 and 4 (its front plane and where it stands) for whoever opens drawers."""
    return {i: T_base_cam @ marker_pose(c, side, frame.intrinsics, frame.depth_m) for i, c in detect(frame.rgb).items()}


def table(rows) -> dict[int, np.ndarray]:
    """``overhead_markers`` rows (id, 12 corner coordinates) -> id -> 4 x 3 base-frame corners."""
    return {int(r[0]): np.asarray(r[1:13], float).reshape(4, 3) for r in np.asarray(rows, float).reshape(-1, 13)}


def _solve(obj, img, K):
    _, rvec, tvec = cv2.solvePnP(obj, img, K, None, flags=cv2.SOLVEPNP_SQPNP)
    rvec, tvec = cv2.solvePnPRefineLM(obj, img, K, None, rvec, tvec)
    return rvec, tvec


def estimate(frame: RGBDFrame, markers: dict[int, np.ndarray], prior=None) -> tuple[np.ndarray | None, dict]:
    """One frame's ``T_base_cam`` from the anchor markers seen (two or more, their saved base-frame corners, one PnP);
    a marker off by more than ``REPROJ_PX`` after the solve (moved, or a misread) is dropped and the rest solved again.
    And its quality: ids seen, anchors used / dropped, reprojection RMS (px), why it failed. ``prior`` is unused (the
    ``TapeRegistration`` estimator signature)."""
    seen = detect(frame.rgb)
    use = sorted(i for i in seen if i in markers and i in ANCHOR_IDS)
    q: dict = {"ok": False, "via": "markers", "seen": sorted(seen), "dropped": []}
    K = _K(frame.intrinsics)

    def fit(ids):  # -> (worst corner error px, rvec, tvec, per-corner errors)
        obj, img = np.vstack([markers[i] for i in ids]), np.vstack([seen[i] for i in ids])
        rvec, tvec = _solve(obj, img, K)
        err = np.linalg.norm(cv2.projectPoints(obj, rvec, tvec, K, None)[0].reshape(-1, 2) - img, axis=1)
        return float(err.max()), rvec, tvec, err

    if len(use) < 2:
        q["why"] = "定位码不到两个"
        return None, q
    worst, rvec, tvec, err = fit(use)
    while worst > REPROJ_PX:  # least squares spreads one moved marker over all: drop the one whose removal fits best
        if len(use) < 3:
            q["why"] = "定位码对不上（挪了？）"
            return None, q
        drop = min(use, key=lambda i: fit([j for j in use if j != i])[0])
        use.remove(drop)
        q["dropped"].append(drop)
        worst, rvec, tvec, err = fit(use)
    T = np.linalg.inv(_T(rvec, tvec))
    q.update(ok=True, anchors={i: np.round(seen[i].mean(0), 1).tolist() for i in use},
             reproj_px=round(float(np.sqrt(np.mean(err ** 2))), 2))
    return T, q


class MarkerRegistration(TapeRegistration):
    """``TapeRegistration`` (median of the last good frames, held while covered, 「335 挪了」 on a jump) on the
    markers; a frame without two of them tries the tapes when ``tapes`` are measured too."""

    def __init__(self, markers_rows, tapes=None, **kw):
        super().__init__(np.zeros((2, 3)) if tapes is None else tapes, **kw)
        self.markers, self.has_tapes = table(markers_rows), tapes is not None

    def _estimate(self, frame):
        T, q = estimate(frame, self.markers)
        if T is None and self.has_tapes:
            T, qt = tapes_estimate(frame, self.tapes, prior=self.T)
            q = {**qt, "via": "tapes", "markers": q}
        return T, q


def registration(extrinsics: dict):
    """What places the 335 from calib/handeye.json: the markers (tapes as a per-frame fallback), else the tapes, else
    None (a fixed ``T_base_overhead``, or no 335)."""
    if "overhead_markers" in extrinsics:
        return MarkerRegistration(extrinsics["overhead_markers"], extrinsics.get("overhead_tapes"))
    if "overhead_tapes" in extrinsics:
        return TapeRegistration(extrinsics["overhead_tapes"])
    return None


def measure(frames_and_poses, side: float, min_seen: int = MIN_SEEN):
    """``calibrate markers``: (frame, T_base_cam) pairs -> id -> median base-frame corners (seen at least ``min_seen``
    times); each one's spread (mm, the largest corner distance from the median); and the side the depth camera implies
    (median of side x depth / PnP distance at the markers' centres, None without depth): far from ``side`` means the
    side typed in is wrong, and every corner with it."""
    seen: dict[int, list] = {}
    ratios = []
    for frame, T in frames_and_poses:
        for i, c in detect(frame.rgb).items():
            Tm = marker_pose(c, side, frame.intrinsics, frame.depth_m)
            seen.setdefault(i, []).append(transform_points(T @ Tm, square(side)))
            u, v = np.round(c.mean(0)).astype(int)
            d = frame.depth_m[max(v - 2, 0) : v + 3, max(u - 2, 0) : u + 3]
            if (d > 0).sum() >= 5:  # the corners alone (no depth) put it at a distance proportional to the side
                ratios.append(float(np.median(d[d > 0])) / marker_pose(c, side, frame.intrinsics)[2, 3])
    out = {i: np.median(c, axis=0) for i, c in seen.items() if len(c) >= min_seen}
    spread = {i: float(max(np.linalg.norm(c - out[i], axis=1).max() for c in seen[i]) * 1000) for i in out}
    return out, spread, (side * float(np.median(ratios)) if ratios else None)
