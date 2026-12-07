"""The overhead 335's pose, live, from printed ArUco markers (instead of the red tapes in ``tapes.py``).

主人 2026-12-07 16:2x: markers printed on the thermal printer (cv2.aruco DICT_4X4_50, black square 36 mm, one white
cell around it); 「两个在机械臂底座上，两个在场地中间的桌布上，后来中间又贴了一个」; 「桌布可能有约 1 厘米偏移」;
「腕部相机一次只能看到两个标定点」; 「335 不管放在什么地方，都能快速定位到自己的位置」. So (ops-74's 335 shot 16:24):
``RIGID_IDS`` 1, 2 are on the arm's base plate, measured once in the base frame with the wrist camera (``python -m
ddc.calibrate markers --side-mm 36``, one look sees both); the others (0, 3, 4 on the cloth) are learned by the 335
itself from every frame that shows 1 and 2, and keep being re-learned, so a bumped cloth is followed (seeded from
calib/handeye.json, so a start with ID 1 under the arm works). The cabinet's 5 and 7 are only located.

One frame (``estimate``), as the tapes do: the table plane from the 335's depth gives roll, pitch and height; the
markers' centres (each one's height above that plane from the depth inside it) give x, y and yaw (``tapes.solve``).
A plane and centres, not a PnP on the corners: at 0.8-0.9 m the base markers are 22-27 px, too small for their own
tilt. Which markers place it:
1. both rigid ones seen: those two alone (the cloth ones may be ~1 cm off); the cloth ones seen are learned from it;
2. else any two or more with a position (rigid, or cloth learned before); one off by more than ``CLOTH_TOL_M`` (the
   cloth moved while 1, 2 were hidden) is dropped when three or more are seen, and two that disagree give nothing.
   Only cloth markers seen: the pose is as good as the cloth (~1 cm), ``q["rigid"] == 0`` says so;
3. no depth (an RGB-only frame): a PnP on the centres of four or more known markers;
4. fewer than two: no pose this frame; ``MarkerRegistration`` then tries the tapes if they are measured, else keeps
   its last pose (``TapeRegistration``: median of the last good frames, 「335 挪了」 on a jump).

The printed side (主人 12-07 16:4x: 「36mm 左右，可能有 0.5mm 的误差」; the wrist depth reads 33.5-34.8, unexplained)
never enters placing the 335: only the markers' centres (and, with depth, the table plane) are used. It enters only a
single marker's own pose (``marker_pose`` / ``locate`` / ``calibrate markers``): its distance from the camera scales
with the side, so a side 1 mm off (2.8 %) puts a marker 0.45 m away ~12 mm off along the line of sight; with depth,
``marker_pose`` moves the centre onto the depth plane, which takes that out.
"""

from __future__ import annotations

import math
from collections import deque

import cv2
import numpy as np

from .geometry import transform_points
from .interfaces import RGBDFrame
from .tapes import NEAR_M, TapeRegistration, estimate as tapes_estimate, fit_plane, solve

RIGID_IDS = (1, 2)  # on the arm's base plate
CLOTH_IDS = (0, 3, 4)  # on the table cloth (may shift ~1 cm); learned. Any other id (5, 7 on the drawer cabinet,
# 主人 12-07 16:4x) never places the 335: only located, ``MarkerRegistration.located``
REPROJ_PX = 3.0  # RGB-only frames: a centre further off than this after the PnP
CLOTH_TOL_M = 0.012  # a marker further than this (on the table) from where the others put it has moved
IDS = range(8)  # the ids printed: a misread outside them is dropped
LEARN_N = 10  # a cloth marker's position: median of its last this many sightings with both rigid ones in view
DEPTH_FLAT_M = 0.003  # the depth inside a marker fits its plane this well, or it is not used for the marker
MIN_SEEN = 3  # calibrate: a marker needs this many sightings to be saved

_detector = None


def _det():
    global _detector
    if _detector is None:
        p = cv2.aruco.DetectorParameters()
        p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        p.perspectiveRemovePixelPerCell = 8  # default 4 misread ID 0 under glare on the real wrist preview (12-07 16:3x)
        _detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), p)
    return _detector


def detect(rgb: np.ndarray) -> dict[int, np.ndarray]:
    """id -> its four image corners (4 x 2: TL, TR, BR, BL of the printed marker)."""
    corners, ids, _ = _det().detectMarkers(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
    return {} if ids is None else {int(i): c.reshape(4, 2).astype(float) for i, c in zip(ids.ravel(), corners) if i in IDS}


def centre(c: np.ndarray) -> np.ndarray:
    """The marker's centre in the image: where its diagonals cross (the corners' mean is off under perspective)."""
    h = np.c_[c, np.ones(4)]
    p = np.cross(np.cross(h[0], h[2]), np.cross(h[1], h[3]))
    return p[:2] / p[2]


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


def _inside(depth: np.ndarray, c: np.ndarray, k) -> np.ndarray:
    """Camera-frame points of the depth inside a marker's quad."""
    mask = np.zeros(depth.shape, np.uint8)
    cv2.fillConvexPoly(mask, np.round(c).astype(np.int32), 1)
    vv, uu = np.nonzero(mask.astype(bool) & (depth > 0))
    return k.deproject(uu, vv, depth[vv, uu]).reshape(-1, 3)


def marker_pose(corners: np.ndarray, side: float, k, depth: np.ndarray | None = None) -> np.ndarray:
    """``T_cam_marker`` of one marker from its image corners (IPPE: the square's own solve). A small square's tilt is
    poorly fixed by its corners (degrees, a few mm at the corners); with ``depth`` (the frame's, m) the print's plane is
    taken from the depth inside it: the marker turned onto that normal, its centre moved onto the plane."""
    _, rvec, tvec = cv2.solvePnP(square(side), corners, _K(k), None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    T = _T(rvec, tvec)
    if depth is None:
        return T
    pts = _inside(depth, corners, k)
    if len(pts) < max(30, 0.6 * cv2.contourArea(corners.astype(np.float32))):  # depth holes (image edge, glare): PnP only
        return T
    c0 = pts.mean(0)
    n = np.linalg.svd(pts - c0, full_matrices=False)[2][2]
    if np.sqrt(np.mean(((pts - c0) @ n) ** 2)) > DEPTH_FLAT_M:  # not a flat print in the depth (mixed with what is behind)
        return T
    n = n if n @ T[:3, 2] > 0 else -n
    ax = np.cross(T[:3, 2], n)
    T[:3, :3] = cv2.Rodrigues(ax / (np.linalg.norm(ax) + 1e-12) * np.arcsin(np.clip(np.linalg.norm(ax), 0, 1)))[0] @ T[:3, :3]
    ray = T[:3, 3] / T[2, 3]
    t = ray * (n @ c0) / (n @ ray)  # the centre's ray meets the depth plane
    if np.linalg.norm(t - T[:3, 3]) > 0.1 * T[2, 3]:  # more than a wrong side (~4 %) or noise explains
        return _T(rvec, tvec)
    T[:3, 3] = t
    return T


def locate(frame: RGBDFrame, T_base_cam: np.ndarray, side: float) -> dict[int, np.ndarray]:
    """id -> ``T_base_marker`` of every marker in a frame of a camera at a known pose (its depth used, see
    ``marker_pose``); e.g. a marker on the drawer cabinet, should one be stuck there."""
    return {i: T_base_cam @ marker_pose(c, side, frame.intrinsics, frame.depth_m) for i, c in detect(frame.rgb).items()}


def table(rows) -> dict[int, np.ndarray]:
    """``overhead_markers`` rows (id, x, y, z: the centre in the base frame, m) -> id -> centre."""
    return {int(r[0]): np.asarray(r[1:4], float) for r in np.asarray(rows, float).reshape(-1, 4)}


def observe(frame: RGBDFrame, stride: int = 6):
    """The table plane (n, d: ``n·p + d = 0``, camera frame) and id -> camera-frame centre of each marker seen with
    depth inside it (on the plane raised by its own height); (None, {}) without enough depth."""
    seen = detect(frame.rgb)
    k, dep = frame.intrinsics, frame.depth_m
    inner = {i: p for i, c in seen.items() if len(p := _inside(dep, c, k)) >= 5}
    if not inner:
        return None, {}, seen
    d_ = dep[::stride, ::stride]
    vv, uu = np.nonzero(d_ > 0)
    pts = k.deproject(uu * stride, vv * stride, d_[vv, uu])
    mids = np.array([np.median(p, axis=0) for p in inner.values()])
    near = np.min(np.linalg.norm(pts[:, None, :] - mids[None], axis=2), axis=1) < NEAR_M
    if near.sum() < 500:
        return None, {}, seen
    n, d, _, _ = fit_plane(pts[near])
    out = {}
    for i, p in inner.items():
        h = float(np.median(p @ n + d))
        u, v = centre(seen[i])
        ray = np.array([(u - k.cx) / k.fx, (v - k.cy) / k.fy, 1.0])
        out[i] = ray * (h - d) / (n @ ray)
    return (n, d), out, seen


def _fit(n, cam: dict, known: dict, ids):
    T, _ = solve(n, np.array([cam[i] for i in ids]), np.array([known[i] for i in ids]))
    r = {i: float(np.linalg.norm((known[i] - transform_points(T, cam[i][None])[0])[:2])) for i in ids}
    return T, r


def estimate(frame: RGBDFrame, known: dict[int, np.ndarray], prior=None, obs=None) -> tuple[np.ndarray | None, dict]:
    """One frame's ``T_base_cam`` from the markers seen with a position in ``known`` (id -> base-frame centre), by the
    rules in the module docstring; and its quality: ids seen, used, dropped, how many rigid, residual (mm), why not.
    ``q["cam"]``: id -> camera-frame centre of every marker seen (for learning). ``prior`` is unused (the
    ``TapeRegistration`` estimator signature); ``obs``: ``observe(frame)`` already done."""
    plane, cam, seen = obs if obs is not None else observe(frame)
    q: dict = {"ok": False, "via": "markers", "seen": sorted(seen), "dropped": [], "cam": cam}
    if plane is None:  # an RGB-only frame (the 335 over UVC on a laptop): a PnP on four or more known centres
        ids = sorted(i for i in seen if i in known and i in RIGID_IDS + CLOTH_IDS)
        if len(ids) < 4:
            q["why"] = "定位码处没有深度" if seen else "没看到定位码"
            return None, q
        obj, img, K = np.array([known[i] for i in ids]), np.array([centre(seen[i]) for i in ids]), _K(frame.intrinsics)
        _, rvec, tvec = cv2.solvePnP(obj, img, K, None, flags=cv2.SOLVEPNP_SQPNP)
        rvec, tvec = cv2.solvePnPRefineLM(obj, img, K, None, rvec, tvec)
        err = np.linalg.norm(cv2.projectPoints(obj, rvec, tvec, K, None)[0].reshape(-1, 2) - img, axis=1)
        q.update(via="markers-rgb", used=ids, rigid=sum(i in RIGID_IDS for i in ids), reproj_px=dict(zip(ids, np.round(err, 1).tolist())))
        if err.max() > REPROJ_PX:
            q["why"] = "定位码彼此对不上（桌布挪了？）"
            return None, q
        q["ok"] = True
        return np.linalg.inv(_T(rvec, tvec)), q
    n = plane[0]
    rigid = [i for i in RIGID_IDS if i in cam and i in known]
    use = rigid if len(rigid) == 2 else sorted(i for i in cam if i in known and i in RIGID_IDS + CLOTH_IDS)
    if len(use) < 2:
        q["why"] = "认出的定位码不到两个"
        return None, q
    T, r = _fit(n, cam, known, use)
    while max(r.values()) > CLOTH_TOL_M:
        cloth = [i for i in use if i not in RIGID_IDS]
        if len(use) < 3 or not cloth:
            q["why"] = "定位码彼此对不上（桌布挪了？）"
            return None, q
        drop = min(cloth, key=lambda i: max(_fit(n, cam, known, [j for j in use if j != i])[1].values()))
        use.remove(drop)
        q["dropped"].append(drop)
        T, r = _fit(n, cam, known, use)
    q.update(ok=True, used=use, rigid=sum(i in RIGID_IDS for i in use),
             residual_mm=round(math.sqrt(np.mean(np.square(list(r.values())))) * 1000, 1))
    return T, q


class MarkerRegistration(TapeRegistration):
    """``TapeRegistration`` (median of the last good frames, held while covered, 「335 挪了」 on a jump) on the
    markers; learns the cloth markers from every frame placed by both rigid ones; a frame without a pose tries the
    tapes when they are measured too."""

    def __init__(self, markers_rows, tapes=None, **kw):
        super().__init__(np.zeros((2, 3)) if tapes is None else tapes, **kw)
        self.known, self.has_tapes = table(markers_rows), tapes is not None
        self._seen: dict[int, deque] = {}
        self.located: dict[int, np.ndarray] = {}  # id -> base-frame centre, last seen, of markers that place nothing

    def _estimate(self, frame):
        T, q = estimate(frame, self.known)
        cam = q.pop("cam")
        if T is not None:
            self.located.update({i: transform_points(T, p[None])[0] for i, p in cam.items() if i not in RIGID_IDS + CLOTH_IDS})
        if T is not None and q["rigid"] == 2:
            for i, p in cam.items():
                if i in CLOTH_IDS:
                    self._seen.setdefault(i, deque(maxlen=LEARN_N)).append(transform_points(T, p[None])[0])
                    self.known[i] = np.median(self._seen[i], axis=0)
        if T is None and self.has_tapes:
            T, qt = tapes_estimate(frame, self.tapes, prior=self.T)
            q = {**qt, "via": "tapes", "markers": q}
        return T, q

    def rows(self) -> np.ndarray:
        """``overhead_markers`` rows of what is known now (rigid measured, cloth learned)."""
        return np.array([np.r_[i, p] for i, p in sorted(self.known.items())])


def registration(extrinsics: dict):
    """What places the 335 from calib/handeye.json: the markers (tapes as a per-frame fallback), else the tapes, else
    None (a fixed ``T_base_overhead``, or no 335)."""
    if "overhead_markers" in extrinsics:
        return MarkerRegistration(extrinsics["overhead_markers"], extrinsics.get("overhead_tapes"))
    if "overhead_tapes" in extrinsics:
        return TapeRegistration(extrinsics["overhead_tapes"])
    return None


def measure(frames_and_poses, side: float, min_seen: int = MIN_SEEN):
    """``calibrate markers``: (frame, T_base_cam) pairs -> id -> median base-frame centre (seen at least ``min_seen``
    times); each one's spread (mm, the largest distance from the median); and the side the depth camera implies
    (median of side x depth / PnP distance at the markers' centres, None without depth): far from ``side`` means the
    side typed in is wrong, and every position with it."""
    seen: dict[int, list] = {}
    ratios = []
    for frame, T in frames_and_poses:
        for i, c in detect(frame.rgb).items():
            seen.setdefault(i, []).append((T @ marker_pose(c, side, frame.intrinsics, frame.depth_m))[:3, 3])
            u, v = np.round(centre(c)).astype(int)
            d = frame.depth_m[max(v - 2, 0) : v + 3, max(u - 2, 0) : u + 3]
            if (d > 0).sum() >= 5:  # the corners alone (no depth) put it at a distance proportional to the side
                ratios.append(float(np.median(d[d > 0])) / marker_pose(c, side, frame.intrinsics)[2, 3])
    out = {i: np.median(c, axis=0) for i, c in seen.items() if len(c) >= min_seen}
    spread = {i: float(max(np.linalg.norm(p - out[i]) for p in seen[i]) * 1000) for i in out}
    return out, spread, (side * float(np.median(ratios)) if ratios else None)


def learn(frames, rows) -> np.ndarray:
    """``calibrate markers --from-overhead``: ``rows`` (the rigid ones at least) plus the cloth markers the 335 places
    over ``frames``, as ``overhead_markers`` rows."""
    reg = MarkerRegistration(rows)
    for f in frames:
        reg.update(f)
    return reg.rows()
