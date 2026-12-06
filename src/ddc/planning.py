"""规划层: where to grip an object and where a held object can go, decided before the arm moves.

The LLM says what (pick C, put it near me); this layer answers how, or exactly why not, with the
same kinematic check L1 runs (``Feasibility``). Everything works on base-frame 3D points of the
world model's objects (their masks over the depth frame), so sim and real share it.

- ``plan_grasp``: grip candidates on the object itself: points inside its mask, fingers closing
  along 12 directions across a finger-wide band (local width <= ``MAX_GRASP_WIDTH``, so scissors and
  pliers get their narrow pivot / jaws rather than the ring handles), both finger landing spots free
  of anything taller than the fingertips (the gripper opening the widest of width + 3 / 2 / 1 cm they have
  room for, ``open_w``; narrower than +3 cm only past things lower than the object), the object not under another one; ranked (near the
  centroid, width margin, local height) and the best few that pass the full approach / descent /
  lift check returned.
- ``plan_place``: the first point of an ordered list (the region the user named, nearest first)
  where the held object fits without touching anything, the release line is feasible, and it can be
  picked up again (the same line feasible ``REGRASP_MARGIN`` closer to and farther from the base).
- ``Failure``: a structured reason (covered / too_wide / too_flat / no_grip / crowded / out_of_reach /
  no_ik / no_spot / tight)
  plus a suggestion the LLM can act on or pass on. The planner's own rules of thumb (the reach ring, the 1 cm a placed
  object keeps off the rest) are advice the model may override (owner 12-06); IK and joint limits are not.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import binary_dilation, binary_fill_holes
from scipy.spatial import ConvexHull, QhullError, cKDTree

from . import robot
from .feasibility import Approach, Feasibility, Infeasible, wrap
from .geometry import transform_points
from .skills import FINGERTIP_BELOW_TCP, MAX_GRASP_WIDTH, RELEASE_MARGIN_M, grasp_heights, release_height
from .world import Track, footprint_xy

FINGER_W = 0.015  # finger pad width across the closing direction
FINGER_T = 0.012  # finger thickness along the closing direction
YAWS = np.arange(12) * np.pi / 12  # closing directions tried (yaw and yaw + pi grip the same)
CENTRE_STEP_M = 0.01  # candidate grip points: a grid of this pitch over the object's top face
FREE_TOL_M = 0.004  # a finger landing spot is free if nothing there is above the fingertips + this (depth noise)
MAX_TAPER = 1.0  # width change per metre sideways across the finger pad: more = the faces slope, it squirts out (a box corner)
MAX_CHECKS = 12  # feasibility checks per plan (an infeasible one costs ~0.2 s)
REGRASP_MARGIN = 0.01  # a placed object must stay re-graspable (inside the ring too) this far off its spot, radially
PLACE_CLEAR_M = 0.01  # a placed object (and the fingers around it) keeps this far from everything else (advice: Failure "tight")
TIGHT_CHECKS = 12  # plan_place: feasibility checks of spots closer than that, on top of max_checks
CARRY_TURNS = np.radians([15, -15, 30, -30, 45, -45, 60, -60, 75, -75, 90, -90])  # carrying, where the yaw as carried does not fit (never by pi)
OPEN_MARGINS_M = (0.03, 0.02, 0.01)  # the gripper opens to the object's width + the widest of these its fingers have room for


def open_widths(width: float) -> list[float]:
    """Openings to try for an object ``width`` wide, widest first: wide where there is room, down to 5 mm a side in a
    narrow gap (real-owner 2026-12-06: fingers fixed at +3 cm hit the scissors, the tape itself fitted)."""
    return sorted({min(width + m, robot.GRIPPER_MAX_WIDTH) for m in OPEN_MARGINS_M}, reverse=True)

log = logging.getLogger(__name__)

REASONS = {
    "covered": "被 {by} 压着",
    "too_wide": "太宽：最窄处 {width_cm} 厘米，夹爪最多夹 8.8 厘米",
    "crowded": "两边没有下手指的空隙（紧挨着 {by}）",
    "no_grip": "找不到两根手指能夹稳的部位（面都是斜的或圆的，会滑出去）",
    "too_flat": "太薄（{height_mm} 毫米），夹爪指尖最低只能到离桌面 {floor_mm} 毫米",
    "out_of_reach": "够不着：离底座 {r_m} 米",
    "no_ik": "机械臂在这个位置和高度摆不出竖直向下的姿态",
    "no_spot": "那一带没有放得下、放下后还能再抓起来的空位",
    "not_open": "它不是开着口的容器：{why}",
    "box_too_high": "盒子太高：手里的东西要举到离桌面 {z_cm} 厘米以上才能越过盒沿，机械臂做不到",
    "opening_small": "盒口太小，手里的东西放不进去（离边沿要留 1 厘米）",
    "fingers_hit_rim": "松手时手指张开会碰到盒沿（或盒里的东西）",
    "opening_unseen": "看不清盒口：盒子里面没有深度读数，看不出底在哪里",
    "container_full": "盒子满了，里面的东西占着地方，放不进去",
    "tight": "放得下的位置都离 {by} 只有 {gap_mm} 毫米（常规要留 10 毫米），可能碰到它",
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
    "not_open": "确认盒子开着口，或换一个地方放",
    "box_too_high": "换一个矮一点的盒子，或请用户直接放进去",
    "opening_small": "换一个大点的盒子，或请用户直接放进去",
    "fingers_hit_rim": "换一个盒口大点的盒子，或请用户直接放进去",
    "opening_unseen": "请用户看一下盒子，或直接帮忙放进去",
    "container_full": "先把盒子里的东西拿出来，或换一个盒子",
    "tight": "换个地方放；要放这里就带 override=true 和 reason 再调用（options 按风险从小到大排）",
}


@dataclass
class Failure:
    reason: str
    detail: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = {k: v for k, v in self.detail.items() if k != "suggestion" and not k.startswith("_")}  # _: for the caller only
        return {"ok": False, "reason": self.reason, **d, "error": REASONS[self.reason].format(**d),
                "suggestion": self.detail.get("suggestion") or SUGGEST[self.reason].format(**d)}


@dataclass
class GraspCandidate:
    point: np.ndarray  # base-frame grip point: (x, y, local top z) as ``Skills.grasp`` takes it
    width: float  # object width between the fingers (m)
    yaw: float  # closing direction (base frame)
    score: float  # lower is better
    approach: Approach | None = None
    open_w: float | None = None  # how wide the gripper opens before closing on it (m): the widest its landing spots have room for
    source: str = "geometry"  # or "net": a grasp-network seed (grasp_net)


# -- points of objects ------------------------------------------------------------------------
def track_points(t: Track, frame, T_base_cam: np.ndarray, frame_seq: int) -> np.ndarray:
    """Base-frame 3D points of an object: its mask over the depth frame when the mask is from that
    frame, else its footprint (``world.footprint_xy``: the outline the arm put it down with, or its rectangle)
    at its top height. Table points a mask spills onto (YOLOE masks run a few pixels past the edge; sim
    2026-12-06: a 6.5 cm tape came out 10 cm long) are dropped."""
    if t.mask is not None and frame is not None and t.frame_seq == frame_seq and t.mask.shape == frame.depth_m.shape:
        if (P := mask_points(t.mask, frame, T_base_cam)) is not None:
            return P
    xy = footprint_xy(t)
    return np.column_stack([xy, np.full(len(xy), t.located.top_z)])


def mask_points(mask: np.ndarray, frame, T_base_cam: np.ndarray, table: bool = False) -> np.ndarray | None:
    """Base-frame points of a mask over the depth frame, minus the table points it spills onto; None if < 5.
    ``table``: only those table points instead (an open box's thin floor reads as table, ``plan_into``)."""
    vs, us = np.nonzero(mask & (frame.depth_m > 0))
    if len(us) < 5:
        return None
    P = transform_points(T_base_cam, frame.intrinsics.deproject(us, vs, frame.depth_m[vs, us]))
    up = P[:, 2] > min(0.003, np.percentile(P[:, 2], 80) / 2)
    if table:
        return P[~up] if up.sum() >= 5 else P[:0]
    return P[up] if up.sum() >= 5 else P


THIN_M = 0.003  # planning works on one point per 3 mm cell


def thin(P: np.ndarray, cell: float = THIN_M) -> np.ndarray:
    """One point per ``cell`` square in xy, the highest: same outline and heights, a fraction of the points."""
    if len(P) == 0:
        return P
    P = P[np.argsort(-P[:, 2])]
    _, first = np.unique(np.floor(P[:, :2] / cell).astype(np.int64), axis=0, return_index=True)
    return P[first]


def covered_by(pts: np.ndarray, others: dict[str, np.ndarray], near: float = 0.01, share: float = 0.2) -> str | None:
    """Id of an object lying on this one, judged on this one's own visible 3 mm cells grown by ``near``
    (where it shows, plus the edge it disappears under): another object counts if its points above this
    one's top land there and make up ``share`` of that object. Not the
    convex outline: a can in the bend of a banana or a cup beside a tape would count."""
    P = thin(pts)
    top = np.percentile(P[:, 2], 80)
    r = int(round(near / THIN_M))
    ij = np.floor(P[:, :2] / THIN_M).astype(np.int64)
    lo = ij.min(0) - r - 1
    mask = np.zeros(tuple(ij.max(0) - lo + r + 2), bool)
    mask[tuple((ij - lo).T)] = True
    grown = np.zeros_like(mask)
    for dx in range(-r, r + 1):  # disc dilation, cells
        for dy in range(-r, r + 1):
            if dx * dx + dy * dy <= r * r:
                grown |= np.roll(np.roll(mask, dx, 0), dy, 1)
    best, n_best = None, 0
    for k, Q in others.items():
        Q = thin(Q)
        q = np.floor(Q[:, :2] / THIN_M).astype(np.int64) - lo
        ok = (q >= 0).all(1) & (q < mask.shape).all(1)
        on = np.zeros(len(Q), bool)
        on[ok] = grown[tuple(q[ok].T)]
        on &= Q[:, 2] > top + 0.002
        n = int(on.sum())
        if n >= 5 and n >= share * len(Q) and n > n_best:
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


def _in_hole(xy: np.ndarray, p: np.ndarray, cell: float = THIN_M) -> bool:
    """``p`` lies in a hole the points ``xy`` enclose (their 3 mm occupancy, one cell's gaps closed)."""
    lo = xy.min(0) - 2 * cell
    q = np.floor((xy - lo) / cell).astype(int)
    occ = np.zeros(q.max(0) + 3, bool)
    occ[tuple(q.T)] = True
    occ = binary_dilation(occ)
    i = tuple(np.floor((p - lo) / cell).astype(int))
    return all(0 <= a < n for a, n in zip(i, occ.shape)) and not occ[i] and binary_fill_holes(occ)[i]


def _count(d: dict, who) -> None:
    for k in set(who):
        d[k] = d.get(k, 0) + 1


def same_grip(a: GraspCandidate, b: GraspCandidate) -> bool:
    """Within 1 cm and 30 degrees of each other: trying one after the other would miss the same way."""
    return np.linalg.norm(a.point[:2] - b.point[:2]) < 0.01 and abs(np.sin(a.yaw - b.yaw)) < 0.5


def plan_grasp(pts: np.ndarray, others: dict[str, np.ndarray], feas: Feasibility, n: int = 3,
               source=None) -> list[GraspCandidate] | Failure:
    """Up to ``n`` feasible grip candidates for the object made of ``pts`` (base frame, N x 3), best first;
    ``others``: id -> points of every other object (obstacles for the fingers, may lie on top).
    ``source``: (pts, others) -> a hint (``grasp_net.Hint``: extra seeds checked like the grid's, and the order to
    try them in) or None, e.g. ``candidate_source`` (the grasp network); none: geometry only."""
    if (k := covered_by(pts, others)) is not None:
        return Failure("covered", {"by": k})
    hint = None
    if source:
        try:
            hint = source(pts, others)
        except Exception:  # the network is a bonus: geometry alone still plans
            log.exception("grip candidate source failed; geometry only")
    P = thin(pts)
    lo, hi = P[:, :2].min(0) - 0.07, P[:, :2].max(0) + 0.07  # farther than any finger can land
    obst = [(k, Q) for k, Q in ((k, thin(Q[((Q[:, :2] >= lo) & (Q[:, :2] <= hi)).all(1)])) for k, Q in others.items()) if len(Q)]
    O = np.concatenate([P] + [Q for _, Q in obst]) if obst else P
    owner = np.concatenate([np.full(len(P), "")] + [np.full(len(Q), k) for k, Q in obst]) if obst else np.full(len(P), "")
    centroid = P[:, :2].mean(0)
    g = np.mgrid[P[:, 0].min() : P[:, 0].max() + 1e-9 : CENTRE_STEP_M, P[:, 1].min() : P[:, 1].max() + 1e-9 : CENTRE_STEP_M].reshape(2, -1).T
    d = np.linalg.norm(g[:, None, :] - P[None, :, :2], axis=2)
    g = g[d.min(1) < 0.004]  # on the object, not in a gap of it
    # The middle too when it lies in a hole of the object (a tape, a ring), held across the outside of it. Without it
    # the only grips on a tape were chords ~1 cm off the diameter, which slipped; YOLOE got the middle only from
    # stray points its mask put into the hole (real-owner, geometry layer, 2026-12-06). Not the gap of an open U
    # (pliers): that one is not enclosed.
    # Also with a network source (its own seeds instead of the grid): the middle of a ring is geometry's to offer.
    g = np.vstack([g, centroid]) if np.linalg.norm(P[:, :2] - centroid, axis=1).min() < 0.004 else g
    cands, min_width = [], np.inf
    died = {"covered": {}, "crowded": {}, "too_flat": {}}  # why grips that fit the fingers were dropped: reason -> {who: count}
    groups = [(yaw, g, False, "geometry") for yaw in YAWS]
    groups += [(yaw, centroid[None], True, "geometry") for yaw in YAWS] if _in_hole(P[:, :2], centroid) else []  # across the whole ring
    groups += [(yaw, np.array([xy]), False, "net") for xy, yaw in (hint.seeds if hint else [])]  # network grips go through the same checks
    for yaw, cs, across, src in groups:
        a, b = np.array([np.cos(yaw), np.sin(yaw)]), np.array([-np.sin(yaw), np.cos(yaw)])
        t, n_ = P[:, :2] @ a, P[:, :2] @ b
        to, no = O[:, :2] @ a, O[:, :2] @ b
        for c in cs:
            tc, nc = c @ a, c @ b
            band = np.abs(n_ - nc) < FINGER_W / 2
            if band.sum() < 5:
                continue
            top = float(np.percentile(P[band, 2], 80))
            tip = grasp_heights(top, c)[0] - FINGERTIP_BELOW_TCP
            if not across:
                band[band] = _segment(t[band], tc)  # the piece the fingers close on: a finger fits in the gaps beside it
            side = n_[band] < nc
            if side.all() or not side.any():
                continue  # the pad would hang off the object's edge
            tb = t[band]
            if abs(np.ptp(tb[side]) - np.ptp(tb[~side])) / (FINGER_W / 2) > MAX_TAPER:
                continue  # sloping faces (a corner, the rim of a disc): it slips out
            t0, t1 = tb.min(), tb.max()
            # Another object above the piece gripped, on it or abutting it where it disappears from view (lying
            # on its hidden part): lifting would drag it. Not a taller neighbour a gap away: that one is in a
            # finger's way (crowded, below).
            over = (np.abs(no - nc) < FINGER_W / 2) & (to > t0 - 0.004) & (to < t1 + 0.004) & (owner != "") & (O[:, 2] > top + 0.002)
            if over.sum() >= 3:
                _count(died["covered"], owner[over])
                continue
            width = t1 - t0
            min_width = min(min_width, width)
            if width > MAX_GRASP_WIDTH:
                continue
            mid = (t0 + t1) / 2
            dt = np.abs(to - mid)
            if tip > top - 0.001 + 1e-6:  # 1 mm of it between the fingers (grasp_heights aims for that much; float noise)
                _count(died["too_flat"], [f"{(top - robot.table_z(c)) * 1000:.1f}"])  # over the (measured) table
                continue
            # Anything taller than the object within the widest opening's span may be lying on it, its edge raised
            # past the part in view (clutter-2: the notebook 15-18 mm past the box's visible end): a narrower opening
            # would grip the box under it and drag it along. Only lower things are let into the narrower openings.
            wide = (np.abs(no - nc) < FINGER_W / 2 + 0.003) & (dt < open_widths(width)[0] / 2 + FINGER_T)
            wide &= (dt > width / 2 + 0.003) & (O[:, 2] > top + 0.002)
            if wide.sum() >= 3:
                _count(died["crowded"], owner[wide])
                continue
            for open_w in open_widths(width):  # widest first; the narrowest is the last word on who is in the way
                hand = (np.abs(no - nc) < FINGER_W / 2 + 0.003) & (dt < open_w / 2 + FINGER_T)  # what the open gripper spans here
                zone = hand & (dt > width / 2 + 0.003) & (O[:, 2] > tip + FREE_TOL_M)  # finger landing spots
                if zone.sum() < 3:
                    break
            else:
                _count(died["crowded"], owner[zone])
                continue
            p = mid * a + nc * b
            score = np.linalg.norm(p - centroid) / 0.02 + width / MAX_GRASP_WIDTH - min(top, 0.03) / 0.03  # near the centroid, narrow, tall
            cands.append(GraspCandidate(np.array([p[0], p[1], top]), float(width), float(yaw), float(score), open_w=float(open_w), source=src))
    if not cands:
        n = {r: sum(d.values()) for r, d in died.items()}
        if n["covered"] and not n["too_flat"] + n["crowded"]:  # every grip the fingers fit has something lying on it
            return Failure("covered", {"by": max(died["covered"], key=died["covered"].get)})
        if not sum(n.values()):
            return Failure("no_grip") if min_width == np.inf else Failure("too_wide", {"width_cm": round(min_width * 100, 1)})
        if n["too_flat"] >= n["crowded"]:
            return Failure("too_flat", {"height_mm": max(died["too_flat"], key=float), "floor_mm": f"{robot.tip_clear() * 1000:g}"})
        who = {k: v for k, v in {**died["covered"], **died["crowded"]}.items() if k}
        return Failure("crowded", {"by": max(who, key=who.get) if who else "旁边的东西"})
    cands.sort(key=lambda c: c.score)
    if hint is not None:
        cands = hint.order(cands)
    out, fails, checked = [], [], 0
    for c in cands:
        if len(out) >= n or checked >= MAX_CHECKS:
            break
        if any(same_grip(c, o) for o in out):
            continue  # alternatives must differ: a miss is retried elsewhere, not 2 mm over
        if any(np.linalg.norm(c.point[:2] - f) < 0.005 for f in fails):
            continue  # shortcut: a point infeasible at one yaw is taken as infeasible at all (reach is mostly r, z); check each yaw if it misses grips
        grip_z, pre_z = grasp_heights(c.point[2], c.point[:2])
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
               others: dict[str, np.ndarray], feas: Feasibility, max_checks: int = 40,
               j6: float | None = None) -> tuple[np.ndarray, Approach, np.ndarray] | Failure:
    """(grip point where L1 lets go, its checked approach, the spot) for the first of ``spots`` (N x 2, in
    order of preference) that the held object's middle can go to, fitting and re-graspable. ``yaw``: the
    gripper's yaw now; ``shape``: the held object's outline relative to the grip point when the gripper's
    yaw was ``shape_yaw``; ``width``: the fingers' width on it (gripper feedback): L1 lets go opening to it +
    ``RELEASE_MARGIN_M``, the sweep checked here; ``others``: the points of everything else on the table; ``j6``:
    joint 6 now (carrying: ``yaw``, turned by up to 90 deg at a spot where it does not fit as carried; L1 releases
    at ``ap.yaw``).

    ``PLACE_CLEAR_M`` is a rule of thumb, not a wall: where no spot keeps it, the spots that came closer are checked
    the same way, largest gap first (the caller's order among equals), and returned as Failure("tight") with the best
    few under ``options`` (gap and neighbour each) and their (grip xy, approach, spot) under ``_options``: the caller
    may take one (the model's override)."""
    ws = feas.ws
    O = np.concatenate(list(others.values())) if others else np.zeros((0, 3))
    tree = cKDTree(O[:, :2]) if len(O) else None
    release_z, grip_z = release_height(top_z), grasp_heights(top_z)[0]
    ids = np.concatenate([np.full(len(Q), k) for k, Q in others.items()]) if others else np.zeros(0, str)
    is_tall = O[:, 2] > grip_z - FINGERTIP_BELOW_TCP + FREE_TOL_M  # what the fingertips would hit
    tall, tall_ids = O[is_tall], ids[is_tall]
    tall_tree = cKDTree(tall[:, :2]) if len(tall) else None
    half_open = (width + RELEASE_MARGIN_M) / 2 + FINGER_T  # letting go now; gripping it again later opens at least this
    fingers = np.mgrid[-half_open : half_open + 1e-9 : 0.004, -FINGER_W / 2 : FINGER_W / 2 + 1e-9 : 0.004].reshape(2, -1).T  # (along, across) the closing direction
    spots = np.asarray(spots, float)
    r = np.hypot(spots[:, 0], spots[:, 1])
    ok = (r >= ws.r_min) & (r <= ws.r_max) & (spots[:, 0] >= ws.min_x)
    if tree is not None:
        ok &= tree.query(spots)[0] >= PLACE_CLEAR_M  # the grip point itself sits on the object: nothing there
    if not ok.any():  # say why for the best spot (an exact x,y is the only one)
        inside = not len(spots) or ws.contains_xy(spots[0])
        return Failure("no_spot", {"why": "occupied"}) if inside else Failure("out_of_reach", {"r_m": round(float(r[0]), 3)})
    def gap(xy, t: float) -> tuple[float, str]:
        """At gripper yaw t: the smaller of the object's gap to everything else and the fingers' sweep's (letting go
        now, gripping it again later) to everything taller than the fingertips, and whose it is."""
        if tree is None:
            return np.inf, ""
        turn = t - shape_yaw  # the object turns with the gripper
        R = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]])
        a, b = np.array([np.cos(t), np.sin(t)]), np.array([-np.sin(t), np.cos(t)])
        d, i = tree.query(shape @ R.T + xy)
        best = (float(d.min()), str(ids[i[np.argmin(d)]]))
        if tall_tree is not None:
            d, i = tall_tree.query(fingers[:, :1] * a + fingers[:, 1:] * b + xy)
            best = min(best, (float(d.min()), str(tall_ids[i[np.argmin(d)]])))
        return best

    def line(xy, t: float):
        """L1's release line at yaw t, re-graspable: its Approach, else why not (Infeasible), None: L1 would turn it."""
        ap = feas.top_down(xy, release_z, t, j6=j6)
        if isinstance(ap, Infeasible):
            return ap
        if abs(wrap(ap.yaw - t)) > 1e-6:
            return None  # L1 would turn it the other way round here
        u = xy / np.hypot(*xy)
        again = [feas.top_down(xy + s * REGRASP_MARGIN * u, grip_z, ap.yaw) for s in (0, -1, 1)]
        return next((x for x in again if isinstance(x, Infeasible)), ap)

    c = shape.mean(0) if len(shape) else np.zeros(2)  # the object's middle, from the grip point, at shape_yaw

    checked, last, tight = 0, None, []
    for spot in spots[ok]:
        yaws = feas.yaws(spot, yaw, j6)
        for t in yaws:  # the object turns with the gripper: its middle on the spot either way
            if checked >= max_checks:
                break
            turn = t - shape_yaw
            xy = spot - np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]]) @ c  # where the grip goes
            if not ws.contains_xy(xy):
                continue
            if (g := gap(xy, t))[0] < PLACE_CLEAR_M:
                tight.append((g, spot, t, xy))
                # Carrying, and it does not fit here as carried: turn it, up to 90 deg (a hand turns to slide its fingers
                # into a slot; the wrist lock only had to stop a turn by pi), least joint-6 travel first (top-down,
                # j6 = azimuth - yaw - pi/2; past its limit it is no IK). Not for reach or IK: turning rarely fixes those.
                if j6 is not None and len(yaws) == 1:
                    az = np.arctan2(spot[1], spot[0])
                    yaws += sorted((wrap(yaw + d) for d in CARRY_TURNS), key=lambda t: abs(wrap(az - t - np.pi / 2) - j6))
                continue
            checked += 1
            ap = line(xy, t)
            if isinstance(ap, Approach):
                return xy, ap, spot
            last = ap or last
    if checked >= max_checks:  # spots left unchecked may keep the 1 cm: "only close calls" would not be true
        return Failure("no_spot", {"why": last.reason} if last else {})
    # Nowhere keeps the 1 cm: the closest calls, least risky first, each spot once and 2 cm apart.
    opts = []
    for (g, who), spot, t, xy in sorted(tight, key=lambda c: -round(c[0][0], 3)):
        if len(opts) >= 3 or checked >= max_checks + TIGHT_CHECKS:
            break
        if any(np.linalg.norm(spot - o[2][2]) < 0.02 for o in opts):
            continue
        checked += 1
        ap = line(xy, t)
        if isinstance(ap, Approach):
            opts.append(((g, who), spot, (xy, ap, spot)))
        else:
            last = ap or last
    if opts:
        (g, who), spot, _ = opts[0]
        return Failure("tight", {"by": who, "gap_mm": round(g * 1000, 1), "can_override": True,
                                 "options": [{"position_m": [round(float(v), 3) for v in s], "gap_mm": round(gg * 1000, 1), "by": w}
                                             for (gg, w), s, _ in opts],
                                 "_options": [o[2] for o in opts]})
    return Failure("no_spot", {"why": last.reason} if last else {})


INTO_RIM_M = 0.01  # the opening lies at least this far under the rim; a top no lower than that is closed
INTO_DROP_M = 0.015  # into a container: let go with the held object's bottom this far over the rim
WALL_BAND_M = 0.025  # a container's walls: its points within this of its outline
WALL_T_MAX_M = 0.01  # a wall's top is never thicker: rim-height points deeper in are contents or the depth's smear
WALL_MIN_M = 0.01  # every side of the outline must rise this far over the table: a box, not a board
WALL_SECTORS = 8  # sides checked around the outline
CONTENT_M = 0.01  # inside the opening, anything this far over the floor is in the way


def plan_into(box: np.ndarray, grip_z: float, yaw: float, shape: np.ndarray, shape_yaw: float, width: float,
              others: dict[str, np.ndarray], feas: Feasibility, j6: float | None = None, table: np.ndarray | None = None,
              container: bool = False) -> tuple[np.ndarray, Approach, float] | Failure:
    """(grip point where L1 lets go, its checked approach, the release top z L1 takes) for putting the held object into
    the open container whose points are ``box``.

    The opening comes from the container's own outline, not from which of its points look low: the convex hull of all
    its points; the walls are the band ``WALL_BAND_M`` inside that outline, rising ``WALL_MIN_M`` or more on every one
    of ``WALL_SECTORS`` sides; the rim is the lower quartile of the sides' heights (a lid standing on one edge, a ruler
    leaning on a wall, a tall thing merged into the segment raise a few sides, not the rim; the descent into the opening
    is vertical, so only the height let go at depends on it); the walls' thickness is how far in
    their tops reach. The opening is the outline less the walls, whether its floor is seen or not (a 47 deg camera
    sees half the floor of a deep box; a floor thinner than 3 mm is dropped as table, ``mask_points``: ``table`` holds
    the table-level points of its image box (the catalog's lift drops its floor before ``mask_points`` does): with
    next to nothing seen inside it and no floor there either, the opening is unseen, not assumed. Inside it,
    anything ``CONTENT_M`` over the floor (or another object's points) is in the way, and so is anything over the rim.

    The object's middle goes over the opening point farthest from the walls and from what is in the way, its outline
    ``PLACE_CLEAR_M`` inside the walls and off all of it, the fingers' sweep (letting go) off anything above the
    fingertips, its bottom ``INTO_DROP_M`` over the rim; carried at transit height it must already clear the rim.
    ``grip_z``: the fingers' height over the object's bottom (as gripped on the table); the rest as ``plan_place``.
    Refuses with not_open / opening_unseen / opening_small / container_full / box_too_high / fingers_hit_rim /
    out_of_reach; each with ``_geom`` (sizes, rim, wall, floor) for the run log.
    ``container``: a catalog container (白盒子): never closed (owner 12-06 「盒子不可能是盖着的」), so no lid test; seen
    from the side its inner walls and the depth's smear on white plastic read near rim height (real wrist frame 12-06:
    over half its inner points), they are floor / contents, and its own points in the wall band are walls, not contents."""
    if len(box) < 10:
        return Failure("not_open", {"why": "看到的点太少"})
    try:
        hull = ConvexHull(box[:, :2])
    except QhullError:
        return Failure("not_open", {"why": "看不出它的轮廓"})
    E = hull.equations  # n . xy + d <= 0 inside, |n| = 1

    def depth(xy: np.ndarray) -> np.ndarray:
        """How far inside the outline (negative: outside)."""
        return -(xy @ E[:, :2].T + E[:, 2]).max(1)

    dep = depth(box[:, :2])
    band = box[dep < WALL_BAND_M]
    mid = box[hull.vertices, :2].mean(0)
    side = ((np.arctan2(band[:, 1] - mid[1], band[:, 0] - mid[0]) + np.pi) / (2 * np.pi) * WALL_SECTORS).astype(int) % WALL_SECTORS
    rims = np.array([np.percentile(band[side == k, 2], 95) if (side == k).any() else 0.0 for k in range(WALL_SECTORS)])
    if rims.min() < WALL_MIN_M:
        return Failure("not_open", {"why": "四周没有一圈围边"})
    rim = float(np.percentile(rims, 25))  # a lid or a leaning thing raises a few sides, not this
    tops = (dep < WALL_BAND_M) & (np.abs(box[:, 2] - rim) < 0.005)
    # Capped: on a slanted view rim-height points reach 1.5-1.9 cm in (12-06), eating the opening (false 盒口太小).
    wall_t = min(max(float(np.percentile(dep[tops], 90)), 0.003), WALL_T_MAX_M) if tops.any() else WALL_BAND_M
    inner = box[dep > wall_t + 0.003]  # past the walls' inner faces
    geom = {"points": len(box), "extent_xy_cm": [round(float(v) * 100, 1) for v in np.ptp(box[:, :2], 0)],
            "rim_cm": round(rim * 100, 1), "wall_t_cm": round(wall_t * 100, 1), "tops": int(tops.sum()), "inner": len(inner),
            "held_cm": [round(float(v) * 100, 1) for v in np.ptp(shape, 0)] if len(shape) else [0.0, 0.0]}
    if not container and len(inner) >= 10 and (inner[:, 2] >= rim - INTO_RIM_M).mean() > 0.5:
        return Failure("not_open", {"why": "顶上是平的，像是盖着", "_geom": geom})
    seen_floor = None if table is None else int((depth(table[:, :2]) > wall_t + 0.003).sum()) if len(table) else 0
    # No depth inside it at all: never assume the table shows through. No frame to check (``table`` None: an older
    # look's footprint): the outline decides, as before.
    if len(inner) < 10 and seen_floor is not None and seen_floor < 10:
        return Failure("opening_unseen", {"_geom": geom})
    floor_pts = inner[inner[:, 2] < rim - INTO_RIM_M, 2]
    floor = float(np.percentile(floor_pts, 10)) if len(floor_pts) else 0.0  # only its thin floor seen: the table level
    geom.update(floor_cm=round(floor * 100, 1), floor_seen=seen_floor)
    O = np.concatenate(list(others.values())) if others else np.zeros((0, 3))
    # A catalog container's own points in the wall band are its slanted inner walls, not contents (what lies in it is
    # in ``others`` or further in).
    own = inner[(inner[:, 2] > floor + CONTENT_M) & ~(container & (depth(inner[:, :2]) < WALL_BAND_M))]
    in_way = np.vstack([own, box[box[:, 2] > rim + INTO_RIM_M],
                        O[depth(O[:, :2]) > 0] if len(O) else O])
    c = shape.mean(0) if len(shape) else np.zeros(2)
    turns = [wrap(yaw)] + ([wrap(yaw + d) for d in CARRY_TURNS] if j6 is not None else [])
    lo, hi = box[:, :2].min(0), box[:, :2].max(0)
    grid = np.mgrid[lo[0] : hi[0] : THIN_M, lo[1] : hi[1] : THIN_M].reshape(2, -1).T
    grid = grid[depth(grid) > wall_t]
    geom["room_cm"] = round(float(depth(grid).max() - wall_t) * 100, 1) if len(grid) else 0.0  # widest half-opening

    def fits(obstacles: np.ndarray) -> list[tuple[float, np.ndarray]]:
        """(gripper yaw, grip xy) for each yaw at which the outline, its middle on the opening point farthest from the
        walls and ``obstacles``, sits ``PLACE_CLEAR_M`` inside the walls and off ``obstacles``."""
        if not len(grid):
            return []
        tree = cKDTree(obstacles[:, :2]) if len(obstacles) else None
        room = depth(grid) - wall_t
        if tree is not None:
            room = np.minimum(room, tree.query(grid)[0])
        # The middle of the widest part, not argmax's first point: in a 15 x 10 cm box the 5 cm of room runs 5 cm
        # along its length, and its end put an 8 cm object 2.5 cm off centre into the short wall (盒口太小, 12-06).
        best = grid[room >= room.max() - THIN_M]
        centre = best[int(np.argmin(np.linalg.norm(best - best.mean(0), axis=1)))]
        out = []
        for t in turns:
            R = np.array([[np.cos(t - shape_yaw), -np.sin(t - shape_yaw)], [np.sin(t - shape_yaw), np.cos(t - shape_yaw)]])
            xy = centre - R @ c
            outline = shape @ R.T + xy if len(shape) else xy[None]
            if depth(outline).min() >= wall_t + PLACE_CLEAR_M and (tree is None or tree.query(outline)[0].min() >= PLACE_CLEAR_M):
                out.append((t, xy))
        return out

    if not fits(np.zeros((0, 3))):
        return Failure("opening_small", {"_geom": geom})
    ok = fits(in_way)
    if not ok:
        return Failure("container_full", {"_geom": geom})
    top_z = grip_z + rim + INTO_DROP_M
    release_z = release_height(top_z)
    # Carried at transit height, crossing to it: the object's bottom there is release_z under the TCP less what it is
    # at the release; under the rim + drop it could catch the rim on the way in.
    if release_z > feas.ws.transit_z:
        return Failure("box_too_high", {"z_cm": round((rim + INTO_DROP_M) * 100, 1), "_geom": geom})
    tip_z = release_z - FINGERTIP_BELOW_TCP
    half_open = (width + RELEASE_MARGIN_M) / 2 + FINGER_T
    fingers = np.mgrid[-half_open : half_open + 1e-9 : 0.004, -FINGER_W / 2 : FINGER_W / 2 + 1e-9 : 0.004].reshape(2, -1).T
    high = np.vstack([box, in_way])
    high = high[high[:, 2] > tip_z - FREE_TOL_M]  # what the fingers could catch letting go
    high_tree = cKDTree(high[:, :2]) if len(high) else None
    last = None
    for t, xy in ok:
        a, b = np.array([np.cos(t), np.sin(t)]), np.array([-np.sin(t), np.cos(t)])
        if high_tree is not None and high_tree.query(fingers[:, :1] * a + fingers[:, 1:] * b + xy)[0].min() < PLACE_CLEAR_M:
            last = last or Failure("fingers_hit_rim", {"_geom": geom})
            continue
        ap = feas.top_down(xy, release_z, t, j6=j6)
        if isinstance(ap, Infeasible):
            last = (Failure("out_of_reach", {"r_m": round(ap.r, 3), "_geom": geom}) if ap.reason == "out_of_reach"
                    else Failure("box_too_high", {"z_cm": round((rim + INTO_DROP_M) * 100, 1), "_geom": geom}))
            continue
        if abs(wrap(ap.yaw - t)) > 1e-6:
            continue  # L1 would turn it the other way round here
        return xy, ap, top_z
    return last or Failure("box_too_high", {"z_cm": round((rim + INTO_DROP_M) * 100, 1), "_geom": geom})


from . import grasp_net  # noqa: E402

candidate_source = grasp_net.candidate_source  # the grasp network's grips (Agent.pick's retries); None unless DDC_GRASP_NET opts in
