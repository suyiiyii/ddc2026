"""规划层: where to grip an object and where a held object can go, decided before the arm moves.

The LLM says what (pick C, put it near me); this layer answers how, or exactly why not, with the
same kinematic check L1 runs (``Feasibility``). Everything works on base-frame 3D points of the
world model's objects (their masks over the depth frame), so sim and real share it.

- ``plan_grasp``: grip candidates on the object itself: points inside its mask, fingers closing
  along 12 directions across a finger-wide band (local width <= ``MAX_GRASP_WIDTH``, so scissors and
  pliers get their narrow pivot / jaws rather than the ring handles), both finger landing spots free
  of anything taller than the fingertips, the object not under another one; ranked (near the
  centroid, width margin, local height) and the best few that pass the full approach / descent /
  lift check returned.
- ``plan_place``: the first point of an ordered list (the region the user named, nearest first)
  where the held object fits without touching anything, the release line is feasible, and it can be
  picked up again (the same line feasible ``REGRASP_MARGIN`` closer to and farther from the base).
- ``Failure``: a structured reason (covered / too_wide / too_flat / no_grip / crowded / out_of_reach /
  no_ik / no_spot)
  plus a suggestion the LLM can act on or pass on.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.spatial import cKDTree

from . import robot
from .feasibility import Approach, Feasibility, Infeasible
from .geometry import transform_points
from .skills import FINGERTIP_BELOW_TCP, MAX_GRASP_WIDTH, grasp_heights, release_height
from .world import Track

FINGER_W = 0.015  # finger pad width across the closing direction
FINGER_T = 0.012  # finger thickness along the closing direction
YAWS = np.arange(12) * np.pi / 12  # closing directions tried (yaw and yaw + pi grip the same)
CENTRE_STEP_M = 0.01  # candidate grip points: a grid of this pitch over the object's top face
FREE_TOL_M = 0.004  # a finger landing spot is free if nothing there is above the fingertips + this (depth noise)
MAX_TAPER = 1.0  # width change per metre sideways across the finger pad: more = the faces slope, it squirts out (a box corner)
COVER_POINTS = 15  # this many 3 mm cells of another object above an object's top, within its outline (see covered_by)
MAX_CHECKS = 12  # feasibility checks per plan (an infeasible one costs ~0.2 s)
REGRASP_MARGIN = 0.02  # a placed object must stay re-graspable this far off its spot, radially
PLACE_CLEAR_M = 0.01  # a placed object (and the fingers around it) keeps this far from everything else

REASONS = {
    "covered": "被 {by} 压着",
    "too_wide": "太宽：最窄处 {width_cm} 厘米，夹爪最多夹 8.8 厘米",
    "crowded": "两边没有下手指的空隙（紧挨着 {by}）",
    "no_grip": "找不到两根手指能夹稳的部位（面都是斜的或圆的，会滑出去）",
    "too_flat": "太薄（{height_mm} 毫米），夹爪指尖最低只能到离桌面 5 毫米",
    "out_of_reach": "够不着：离底座 {r_m} 米，能够到的是 0.15 到 0.42 米",
    "no_ik": "机械臂在这个位置和高度摆不出竖直向下的姿态",
    "no_spot": "那一带没有放得下、放下后还能再抓起来的空位",
}
SUGGEST = {
    "covered": "先把 {by} 挪开再抓",
    "too_wide": "换一个东西，或请用户把它合拢 / 立起来",
    "crowded": "先把 {by} 挪开一点再抓",
    "no_grip": "请用户直接拿，或把它换个姿势放",
    "too_flat": "请用户直接拿，或先把它垫高 / 立起来",
    "out_of_reach": "请用户把它往机械臂这边推一点",
    "no_ik": "请用户把它往中间挪一点",
    "no_spot": "换一个地方放，或先把那里的东西挪开",
}


@dataclass
class Failure:
    reason: str
    detail: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = {k: v for k, v in self.detail.items() if k != "suggestion"}
        return {"ok": False, "reason": self.reason, **d, "error": REASONS[self.reason].format(**d),
                "suggestion": self.detail.get("suggestion") or SUGGEST[self.reason].format(**d)}


@dataclass
class GraspCandidate:
    point: np.ndarray  # base-frame grip point: (x, y, local top z) as ``Skills.grasp`` takes it
    width: float  # object width between the fingers (m)
    yaw: float  # closing direction (base frame)
    score: float  # lower is better
    approach: Approach | None = None


# -- points of objects ------------------------------------------------------------------------
def track_points(t: Track, frame, T_base_cam: np.ndarray, frame_seq: int) -> np.ndarray:
    """Base-frame 3D points of an object: its mask over the depth frame when the mask is from that
    frame, else a 5 mm grid over its footprint rectangle at its top height."""
    if t.mask is not None and frame is not None and t.frame_seq == frame_seq and t.mask.shape == frame.depth_m.shape:
        vs, us = np.nonzero(t.mask & (frame.depth_m > 0))
        if len(us) >= 5:
            return transform_points(T_base_cam, frame.intrinsics.deproject(us, vs, frame.depth_m[vs, us]))
    loc = t.located
    a = np.array([np.cos(loc.grasp_yaw), np.sin(loc.grasp_yaw)])  # short axis
    s, l = np.meshgrid(np.arange(-loc.width / 2, loc.width / 2 + 1e-9, 0.005), np.arange(-loc.length / 2, loc.length / 2 + 1e-9, 0.005))
    xy = loc.position[:2] + s.reshape(-1, 1) * a + l.reshape(-1, 1) * np.array([-a[1], a[0]])
    return np.column_stack([xy, np.full(len(xy), loc.top_z)])


def thin(P: np.ndarray, cell: float = 0.003) -> np.ndarray:
    """One point per ``cell`` square in xy, the highest: same outline and heights, a fraction of the points."""
    if len(P) == 0:
        return P
    P = P[np.argsort(-P[:, 2])]
    _, first = np.unique(np.floor(P[:, :2] / cell).astype(np.int64), axis=0, return_index=True)
    return P[first]


def _outline(xy: np.ndarray, cell: float = 0.002):
    """Convex outline of 2D points as a raster: (origin, cell, mask)."""
    lo = xy.min(0) - 2 * cell
    ij = np.round((xy - lo) / cell).astype(np.int32)
    mask = np.zeros(ij.max(0)[::-1] + 3, np.uint8)
    cv2.fillConvexPoly(mask, cv2.convexHull(ij), 1)
    return lo, cell, mask


def _inside(outline, xy: np.ndarray) -> np.ndarray:
    lo, cell, mask = outline
    ij = np.round((xy - lo) / cell).astype(int)
    ok = (ij >= 0).all(1) & (ij[:, 0] < mask.shape[1]) & (ij[:, 1] < mask.shape[0])
    out = np.zeros(len(xy), bool)
    out[ok] = mask[ij[ok, 1], ij[ok, 0]] > 0
    return out


def covered_by(pts: np.ndarray, others: dict[str, np.ndarray]) -> str | None:
    """Id of an object lying on this one: enough of its points inside this one's outline and above its top,
    and the whole of it off the table (its lowest visible points above half this one's height). The
    last part keeps a taller neighbour in the bend of a banana or between scissor blades (inside the
    convex outline, standing on the table, sides seen down to it) from counting."""
    pts = thin(pts)
    top = np.percentile(pts[:, 2], 80)
    outline = _outline(pts[:, :2])
    best, n_best = None, 0
    for k, P in others.items():
        P = thin(P)
        n = int((_inside(outline, P[:, :2]) & (P[:, 2] > top + 0.002)).sum())  # strictly above: not a piece of it beside it
        if n >= COVER_POINTS and n > n_best and np.percentile(P[:, 2], 10) > max(top / 2, 0.004):
            best, n_best = k, n
    return best


# -- grasp ------------------------------------------------------------------------------------
def _segment(t: np.ndarray, tc: float) -> np.ndarray:
    """Which of the points ``t`` (positions along the closing direction) form the piece around ``tc``:
    split where the gap is wide enough for a fingertip, keep the piece nearest ``tc``."""
    order = np.argsort(t)
    ts = t[order]
    cuts = np.flatnonzero(np.diff(ts) > FINGER_T + 0.004)
    piece = np.searchsorted(cuts, np.arange(len(ts)), side="left")  # piece index of each sorted point
    keep = piece == piece[np.argmin(np.abs(ts - tc))]
    out = np.zeros(len(t), bool)
    out[order] = keep
    return out


def same_grip(a: GraspCandidate, b: GraspCandidate) -> bool:
    """Within 1 cm and 30 degrees of each other: trying one after the other would miss the same way."""
    return np.linalg.norm(a.point[:2] - b.point[:2]) < 0.01 and abs(np.sin(a.yaw - b.yaw)) < 0.5


def plan_grasp(pts: np.ndarray, others: dict[str, np.ndarray], feas: Feasibility, n: int = 3) -> list[GraspCandidate] | Failure:
    """Up to ``n`` feasible grip candidates for the object made of ``pts`` (base frame, N x 3), best first;
    ``others``: id -> points of every other object (obstacles for the fingers, may lie on top)."""
    if (k := covered_by(pts, others)) is not None:
        return Failure("covered", {"by": k})
    top = float(np.percentile(pts[:, 2], 80))
    if grasp_heights(top)[0] - FINGERTIP_BELOW_TCP > top - 0.001:
        return Failure("too_flat", {"height_mm": round(top * 1000, 1)})
    P = thin(pts)
    lo, hi = P[:, :2].min(0) - 0.07, P[:, :2].max(0) + 0.07  # farther than any finger can land
    obst = [(k, Q) for k, Q in ((k, thin(Q[((Q[:, :2] >= lo) & (Q[:, :2] <= hi)).all(1)])) for k, Q in others.items()) if len(Q)]
    O = np.concatenate([P] + [Q for _, Q in obst]) if obst else P
    owner = np.concatenate([np.full(len(P), "")] + [np.full(len(Q), k) for k, Q in obst]) if obst else np.full(len(P), "")
    centroid = P[:, :2].mean(0)
    g = np.mgrid[P[:, 0].min() : P[:, 0].max() + 1e-9 : CENTRE_STEP_M, P[:, 1].min() : P[:, 1].max() + 1e-9 : CENTRE_STEP_M].reshape(2, -1).T
    g = np.vstack([g, centroid])
    d = np.linalg.norm(g[:, None, :] - P[None, :, :2], axis=2)
    g = g[d.min(1) < 0.004]  # on the object, not in a gap of it
    cands, min_width, blockers = [], np.inf, {}
    for yaw in YAWS:
        a, b = np.array([np.cos(yaw), np.sin(yaw)]), np.array([-np.sin(yaw), np.cos(yaw)])
        t, n_ = P[:, :2] @ a, P[:, :2] @ b
        to, no = O[:, :2] @ a, O[:, :2] @ b
        for c in g:
            tc, nc = c @ a, c @ b
            band = np.abs(n_ - nc) < FINGER_W / 2
            if band.sum() < 5:
                continue
            top = float(np.percentile(P[band, 2], 80))
            tip = grasp_heights(top)[0] - FINGERTIP_BELOW_TCP
            band &= P[:, 2] > tip + 0.002  # only what reaches up to the fingertips gets gripped (not a thin blade beside a tall pivot)
            if band.sum() < 5:
                continue
            band[band] = _segment(t[band], tc)  # the piece the fingers close on: a finger fits in the gaps beside it
            side = n_[band] < nc
            if side.all() or not side.any():
                continue  # the pad would hang off the object's edge
            tb = t[band]
            if abs(np.ptp(tb[side]) - np.ptp(tb[~side])) / (FINGER_W / 2) > MAX_TAPER:
                continue  # sloping faces (a corner, the rim of a disc): it slips out
            t0, t1 = tb.min(), tb.max()
            width = t1 - t0
            min_width = min(min_width, width)
            if width > MAX_GRASP_WIDTH:
                continue
            mid = (t0 + t1) / 2
            half_open = min(width + 0.03, robot.GRIPPER_MAX_WIDTH) / 2
            dt = np.abs(to - mid)
            zone = (np.abs(no - nc) < FINGER_W / 2 + 0.003) & (dt > width / 2 + 0.003) & (dt < half_open + FINGER_T) & (O[:, 2] > tip + FREE_TOL_M)
            if zone.sum() >= 3:
                for k in set(owner[zone]) - {""}:
                    blockers[k] = blockers.get(k, 0) + 1
                continue
            p = mid * a + nc * b
            score = np.linalg.norm(p - centroid) / 0.02 + width / MAX_GRASP_WIDTH - min(top, 0.03) / 0.03
            cands.append(GraspCandidate(np.array([p[0], p[1], top]), float(width), float(yaw), float(score)))
    if not cands:
        if min_width == np.inf:
            return Failure("no_grip")
        if min_width > MAX_GRASP_WIDTH:
            return Failure("too_wide", {"width_cm": round(min_width * 100, 1)})
        by = max(blockers, key=blockers.get) if blockers else "旁边的东西"
        return Failure("crowded", {"by": by})
    cands.sort(key=lambda c: c.score)
    out, fails, checked = [], [], 0
    for c in cands:
        if len(out) >= n or checked >= MAX_CHECKS:
            break
        if any(same_grip(c, o) for o in out):
            continue  # alternatives must differ: a miss is retried elsewhere, not 2 mm over
        if any(np.linalg.norm(c.point[:2] - f) < 0.005 for f in fails):
            continue  # shortcut: a point infeasible at one yaw is taken as infeasible at all (reach is mostly r, z); check each yaw if it misses grips
        grip_z, pre_z = grasp_heights(c.point[2])
        ap = feas.top_down(c.point[:2], grip_z, c.yaw, max(pre_z, feas.ws.transit_z))
        checked += 1
        if isinstance(ap, Infeasible):
            fails.append(c.point[:2])
            last = ap
            continue
        c.approach = ap
        out.append(c)
    if not out:
        return Failure(last.reason, {"r_m": round(last.r, 3)})
    return out


# -- place ------------------------------------------------------------------------------------
def held_shape(pts: np.ndarray, grip: np.ndarray) -> np.ndarray:
    """The held object's outline points relative to the grip point (2D, base frame at grasp time)."""
    xy = pts[:, :2] - grip[:2]
    return xy if len(xy) <= 400 else xy[np.random.default_rng(0).choice(len(xy), 400, replace=False)]


def plan_place(spots: np.ndarray, top_z: float, yaw: float, shape: np.ndarray, shape_yaw: float, width: float,
               others: dict[str, np.ndarray], feas: Feasibility, max_checks: int = 40) -> tuple[np.ndarray, Approach] | Failure:
    """First of ``spots`` (N x 2, in order of preference) where the held object fits and can be picked up
    again. ``yaw``: the gripper's yaw now; ``shape``: the held object's outline relative to the grip point
    when the gripper's yaw was ``shape_yaw``; ``width``: its width between the fingers; ``others``: the
    points of everything else on the table."""
    ws = feas.ws
    O = np.concatenate(list(others.values())) if others else np.zeros((0, 3))
    tree = cKDTree(O[:, :2]) if len(O) else None
    release_z, grip_z = release_height(top_z), grasp_heights(top_z)[0]
    tall = O[O[:, 2] > grip_z - FINGERTIP_BELOW_TCP + FREE_TOL_M]  # what the fingertips would hit
    tall_tree = cKDTree(tall[:, :2]) if len(tall) else None
    half_open = min(width + 0.03, robot.GRIPPER_MAX_WIDTH) / 2 + FINGER_T
    fingers = np.mgrid[-half_open : half_open + 1e-9 : 0.004, -FINGER_W / 2 : FINGER_W / 2 + 1e-9 : 0.004].reshape(2, -1).T  # (along, across) the closing direction
    spots = np.asarray(spots, float)
    r = np.hypot(spots[:, 0], spots[:, 1])
    ok = (r >= ws.r_min + REGRASP_MARGIN) & (r <= ws.r_max - REGRASP_MARGIN) & (spots[:, 0] >= ws.min_x + REGRASP_MARGIN)
    if tree is not None:
        ok &= tree.query(spots)[0] >= PLACE_CLEAR_M  # the grip point itself sits on the object: nothing there
    if not ok.any():  # say why for the best spot (an exact x,y is the only one)
        ring = len(spots) and ws.r_min + REGRASP_MARGIN <= r[0] <= ws.r_max - REGRASP_MARGIN and spots[0, 0] >= ws.min_x + REGRASP_MARGIN
        return Failure("no_spot", {"why": "occupied"}) if ring or not len(spots) else Failure("out_of_reach", {"r_m": round(float(r[0]), 3)})
    def clear(xy, t: float) -> bool:
        """At gripper yaw t the object is off everything else, and the fingers' sweep (letting go now,
        gripping it again later) off everything taller than the fingertips."""
        if tree is None:
            return True
        turn = t - shape_yaw  # the object turns with the gripper
        R = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]])
        a, b = np.array([np.cos(t), np.sin(t)]), np.array([-np.sin(t), np.cos(t)])
        if tree.query(shape @ R.T + xy)[0].min() < PLACE_CLEAR_M:
            return False
        return tall_tree is None or tall_tree.query(fingers[:, :1] * a + fingers[:, 1:] * b + xy)[0].min() >= PLACE_CLEAR_M

    checked, last = 0, None
    for xy in spots[ok]:
        if checked >= max_checks:
            break
        if not (clear(xy, yaw) or clear(xy, yaw + np.pi)):
            continue
        checked += 1
        ap = feas.top_down(xy, release_z, yaw)
        if isinstance(ap, Infeasible):
            last = ap
            continue
        if not clear(xy, ap.yaw):
            continue
        u = xy / np.hypot(*xy)
        again = [feas.top_down(xy + s * REGRASP_MARGIN * u, grip_z, ap.yaw) for s in (0, -1, 1)]
        if bad := next((x for x in again if isinstance(x, Infeasible)), None):
            last = bad
            continue
        return xy, ap
    return Failure("no_spot", {"why": last.reason} if last else {})
