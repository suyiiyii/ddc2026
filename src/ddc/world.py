"""世界模型（World Model）: what is on the workbench right now, the one source of truth shared by
perception, the Agent, the console and the run log. It only describes the present; it never predicts.

- ``WorldModel``: thread-safe set of 物体 (``Track``: stable letter id, geometry, name), what the
  gripper holds, and a 版本 (``version``) that goes up by one on every change.
- 快层 ``YoloeFastPerception``: segmentation + tracking, geometry only. YOLOE hands over instance masks
  (its names are not used): on the S100P BPU, in the sim the same model as ONNX on the rendered frame
  (仿真只模拟硬件; MuJoCo segmentation rendering is ground truth for tests only); masks + depth + extrinsics give each
  object's position (the centre of its footprint) and size, and ``WorldModel.observe`` associates them with
  known objects by footprint overlap, then distance (plus appearance for objects that moved far). New or moved
  objects become 待命名. An object missing from a frame is gone only when its footprint says so
  (``FastPerception.vacated``): flat, something that does not look like it there, or what another object was
  seen to cover there (a piece split off its whole); a segmenter's miss or a neighbour's mask grown over it is not.
- 慢层 ``Namer``: a background thread that names every pending object with one vision-LLM call per
  batch (numbered crops tiled into one image; qwen4-max via ``DDC_VLM_*``) and writes the names back.

Old on-demand detectors (``--perception color|vlm``) feed the same ``observe`` with named segments.
"""

from __future__ import annotations

import logging
import math
import os
import threading
import time
from collections import Counter, deque
from collections.abc import Callable
from dataclasses import dataclass, field, replace

import cv2
import numpy as np

from . import robot
from .geometry import transform_points
from .interfaces import RGBDFrame
from .occupancy import ELEVATED_M
from .perception import Detection, Located, _footprint, locate

log = logging.getLogger(__name__)

ASSOC_M = 0.03  # an observation overlapping a known object's footprint (or this close, xy) can be that object
KEY_M = 0.005  # footprints are compared on a grid of this pitch
# Moved (world.jsonl "moved"): past MOVED_M in two looks in a row that agree with each other, or past JUMP_M once.
# Stationary jitter of the position (footprint centre), sim real scene, arm cycling, 30 looks (scratchpad jitter.py,
# 2026-12-06): geometry p50 0.06 / p99 0.65 cm; YOLOE p50 0.09 / p90 0.3 cm, but a mask taking in or dropping a part
# flips the box's centre by 3.8 cm and back. The old top-point position: p50 0.3, p90 2.7 cm (console logs: p50 2.2 cm).
MOVED_M = 0.01
JUMP_M = 0.05  # beyond any jitter seen (3.8 cm max, sim and console)
APPEARANCE_SAME = 0.6  # histogram intersection: a far-moved or returning object must look this alike
OCCLUDED = 0.5  # a mask below this share of the object's last full area is partly hidden: keep the old geometry
EVENTS_KEPT = 500  # world events kept in memory for the agent's history tool (world.jsonl has them all)
MISS_LIMIT = 3  # full observations without an object before it is gone
HELD_Z = 0.10  # a top surface this high is in the gripper, not on the table
# A carried object's top sits 0.5-2 cm below the TCP (fingertips 2 cm below it, 1.5 cm or half its height into the
# object, skills.grasp_heights): a segment topping out this close under the TCP, within the held object's reach of
# it, is that object. At the default transit (TCP 0.10 m) a 4 cm block hangs with its top at 0.095, under HELD_Z.
IN_HAND_DZ = 0.025
GONE_STANDING = 0.15  # footprint seen with less than this share still standing: the object left
SAME_SPOT_M = 0.02  # snapshot mode: an object seen this near where the last snapshot had the same thing keeps its id and name


def memory_on() -> bool:
    """``DDC_WORLD_MEMORY=on``: the world model remembers across looks (tracks, misses, moves). Default off, snapshot
    mode (主人 2026-12-06 「嗯，去掉吧」): every utterance and every arm action rebuilds the world from the current frame;
    real arm 12-06 19-21h, 7 of 14 failed picks came from the memory (ghosts, stale positions, duplicates)."""
    return os.environ.get("DDC_WORLD_MEMORY", "off") == "on"
FAST_SCORE = 0.25  # YOLOE score threshold of the fast layer (scripts/eval_perception.py --score to compare)


def letter(n: int) -> str:
    return chr(ord("A") + n % 26) + (str(n // 26) if n >= 26 else "")


@dataclass
class Segment:
    """One object in one frame, as the fast layer (or an old detector) saw it."""

    located: Located
    bbox: tuple[int, int, int, int]
    mask: np.ndarray | None
    appearance: np.ndarray
    crop: np.ndarray | None = None  # RGB close-up for the namer
    name: str | None = None  # only from the old named detectors (color / vlm)
    confidence: float = 0.0
    area: float = 0.0  # visible area in m² (metric, so it compares across positions; see metric_area)


@dataclass
class Track:
    """物体: one object in the world model; ``id`` stays the same while it is on the bench."""

    id: str
    located: Located
    bbox: tuple[int, int, int, int]
    mask: np.ndarray | None
    appearance: np.ndarray
    area: float  # m², from the last full view
    last_seen: float
    source: str  # which frame / model last updated it
    crop: np.ndarray | None = None
    name: str = ""
    category: str = ""
    attributes: dict = field(default_factory=dict)
    name_confidence: float = 0.0
    named_at: float | None = None
    named_by: str = ""
    pending: bool = True  # 待命名
    rev: int = 0  # bumps when the object needs (re)naming; a name for an older rev is dropped
    present: bool = True
    missed: int = 0
    frame_seq: int = -1  # world.frame_seq of the frame its mask came from
    confirmed: bool = False  # inspect() saw it again close up
    asked_turn: int | None = None  # Agent turn in which pick first answered need_confirm
    jump: np.ndarray | None = None  # a look past MOVED_M not yet confirmed by the next one (kept out meanwhile)
    cover: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))  # footprint keys it has been seen on at this place, none of another object's

    @property
    def position(self) -> np.ndarray:
        return self.located.position

    def size_cm(self) -> list[float]:
        return [round(self.located.length * 100, 1), round(self.located.width * 100, 1), round(self.located.top_z * 100, 1)]


class WorldModel:
    def __init__(self):
        self._lock = threading.RLock()
        self.changed = threading.Condition(self._lock)
        self.tracks: dict[str, Track] = {}
        self.held: str | None = None
        self.held_from: np.ndarray | None = None  # top-centre where the held object was picked
        self.version = 0
        self.frame: RGBDFrame | None = None  # the frame of the last full observation
        self.frame_T: np.ndarray | None = None  # T_base_cam of that frame (a camera on the arm moves between frames)
        self.frame_seq = 0
        self.frame_at: float | None = None  # wall time of that frame (sim frames carry sim time)
        self._ids_used = 0
        self.occupancy = None  # the geometry fast layer's height map (ddc.occupancy.HeightMap), else None
        self.listeners: list[Callable[[dict], None]] = []  # e.g. RunLog.world: one dict per change
        self.events: deque[dict] = deque(maxlen=EVENTS_KEPT)  # the last changes, each with its time "t"
        self.snapped = False  # reset() and nothing observed since: the world is being rebuilt
        self.names_before: Counter | None = None  # the previous snapshot's names (with counts): what 多了 / 少了 compares to
        self._reuse: list[Track] = []  # the previous snapshot's objects: one seen again at the same spot keeps its id

    # -- reading ---------------------------------------------------------------------------------
    def get(self, tid: str) -> Track | None:
        with self._lock:
            t = self.tracks.get(tid)
            return t if t is not None and (t.present or tid == self.held) else None

    def objects(self) -> list[Track]:
        """Objects on the bench now, plus the one in the hand."""
        with self._lock:
            return [t for t in self.tracks.values() if t.present or t.id == self.held]

    def pending(self) -> list[Track]:
        with self._lock:
            return [t for t in self.tracks.values() if t.present and t.pending]

    def wait_named(self, timeout: float) -> bool:
        """Block until no object waits for a name (or ``timeout`` s); True if all are named."""
        with self.changed:
            return self.changed.wait_for(lambda: not self.pending(), timeout)

    def names(self) -> Counter:
        """Names of the objects on the bench now (not the one in the hand), with counts."""
        with self._lock:
            return Counter(t.name or "没认出的物体" for t in self.tracks.values() if t.present and t.id != self.held)

    def changes(self) -> dict | None:
        """What is on the bench now and was not in the previous snapshot (多了), and the other way round (少了): names
        with counts, no positions. None before a second snapshot."""
        if self.names_before is None:
            return None
        now = self.names()
        return {"多了": dict(now - self.names_before), "少了": dict(self.names_before - now)}

    # -- writing ---------------------------------------------------------------------------------
    def reset(self) -> None:
        """Snapshot mode: forget every object but the one in the hand; the next observation builds the world afresh. What
        survives: the previous snapshot's names (``changes``) and its objects, only to keep the id (and name) of one seen
        again at the same spot (``_add``). A reset before anything was observed since the last keeps the last's."""
        with self._lock:
            if not self.snapped:
                gone = [t for t in self.tracks.values() if t.present and t.id != self.held]
                self.names_before, self._reuse = self.names(), gone
            self.tracks = {k: t for k, t in self.tracks.items() if k == self.held}
            self.snapped = True
            self._emit("snapshot", kept=self.held)

    def _emit(self, kind: str, t: Track | None = None, **extra) -> None:
        self.version += 1
        ev = {"kind": kind, "version": self.version, **extra}
        if t is not None:
            ev.update(id=t.id, name=t.name, position_m=[round(float(v), 3) for v in t.position], size_cm=t.size_cm())
        self.events.append({"t": time.time(), **ev})
        for fn in self.listeners:
            try:
                fn(ev)
            except Exception:  # noqa: BLE001 - logging must never break perception
                log.exception("world listener failed")
        self.changed.notify_all()

    def observe(self, segs: list[Segment], source: str, full: bool = True, frame: RGBDFrame | None = None,
                miss_limit: int = MISS_LIMIT, hidden: Callable[[Track], bool] | None = None,
                absent: Callable[[Track], bool] | None = None, T_base_cam: np.ndarray | None = None,
                assign: list[str | None] | None = None) -> list[str]:
        """Merge one frame's segments; returns their object ids in order. ``full``: the frame shows
        the whole bench, so known objects missing from ``miss_limit`` such frames in a row are gone,
        unless ``hidden(track)`` says something stands in front of where it was (the arm).
        ``absent(track)`` (geometry fast layer): a missing object only counts a miss when its spot is seen
        empty; things do not vanish, a segmenter just failed to cut it out, so otherwise it stays.
        ``assign`` (catalog fast layer): the known object each segment is, whatever its place (None: match as usual)."""
        with self._lock:
            now = time.time()
            self.snapped = False
            if frame is not None:
                self.frame, self.frame_T, self.frame_seq, self.frame_at = frame, T_base_cam, self.frame_seq + 1, now
            free = {k: t for k, t in self.tracks.items() if k != self.held}
            out: list[str | None] = [None] * len(segs)
            keys = {k: _keys(footprint_xy(t.located)) for k, t in free.items()}
            seg_keys = [_keys(footprint_xy(s.located)) for s in segs]
            for i, k in enumerate(assign or ()):
                if k is not None and (t := free.pop(k, None)) is not None:
                    out[i] = k
                    self._update(t, segs[i], source, now, moved=float(np.linalg.norm(t.position[:2] - segs[i].located.position[:2])) > MOVED_M,
                                 hidden=hidden)
            # Most overlapping footprints first (then nearest): a mask over two objects goes to the one it mostly is,
            # the arm hiding most of a tool leaves a piece on its footprint far from its centre. A gone object only
            # comes back if it also looks the same; nothing is taken for an object it neither looks like nor matches in size.
            pairs = sorted(
                (-_iou(keys[k], seg_keys[i]), float(np.linalg.norm(t.position[:2] - s.located.position[:2])), i, k)
                for i, s in enumerate(segs) for k, t in free.items()
            )
            for neg_iou, d, i, k in pairs:
                t = free.get(k)
                # shortcut: a far piece with no footprint overlap still counts within half the diagonal + 1 cm (synthetic
                # views have no top-face points, only a rectangle); drop the radius once every view carries its footprint.
                if out[i] is not None or t is None or (neg_iou == 0 and d > max(ASSOC_M, math.hypot(t.located.length, t.located.width) / 2 + 0.01)):
                    continue
                s = segs[i]
                if not (_same_size(t, s) or _similarity(t.appearance, s.appearance) >= APPEARANCE_SAME):
                    continue  # a box laid where a tape was is not that tape (a longer view of the same colour can be)
                if t.present or _alike(t, s):
                    out[i] = k
                    free.pop(k)
                    # Fully in view at its spot but looking different: swapped for another object
                    # (red tape out, black tape in). Same id, but the old name no longer holds.
                    if s.name is None and t.present and not _occluded(t, s, hidden) and not _alike(t, s):
                        t.pending, t.rev = True, t.rev + 1
                        self._update(t, s, source, now, moved=False, force=True)
                        self._emit("changed", t, source=source, pending=True)
                    else:
                        self._update(t, s, source, now, moved=d > MOVED_M, hidden=hidden)
            for i, s in enumerate(segs):
                # The uncovered end of an object the arm half hides lies on that object's last full mask
                # (the overhead camera stands still): the same object, however far from its centre.
                # Only while something stands in front of it: otherwise a far piece is a new object.
                if out[i] is not None or s.name is not None or s.mask is None:
                    continue
                k = max((k for k, t in free.items() if t.present and t.mask is not None and t.mask.shape == s.mask.shape),
                        key=lambda k: _overlap(free[k], s), default=None)
                if k is not None and hidden is not None and hidden(free[k]) and _overlap(free[k], s) >= 0.5:
                    out[i] = k
                    self._update(free.pop(k), s, source, now, moved=False, hidden=lambda t: True)  # a piece: keep the geometry
            for i, s in enumerate(segs):
                if out[i] is not None:
                    continue
                # Far from every known object: one that left its spot and looks the same moved here.
                # Not one the arm hides right now: it is still where it was, a look-alike must not take its id.
                k = max((k for k, t in free.items() if _alike(t, s) and not (hidden and hidden(t))),
                        key=lambda k: _similarity(free[k].appearance, s.appearance), default=None)
                if k is not None and s.name is None:
                    out[i] = k
                    t = free.pop(k)
                    t.pending, t.rev = True, t.rev + 1  # moved by someone else: check the name again
                    self._update(t, s, source, now, moved=True, force=True)
                else:
                    out[i] = self._add(s, source, now)
            # What each object has been seen to cover at this place, minus what other objects covered before this
            # frame: a mask over it and a neighbour (a merge) does not make the neighbour part of it.
            for i, k in enumerate(out):
                t = self.tracks[k]
                if t.located is not segs[i].located:
                    continue  # kept its geometry (a partial view)
                mine = np.setdiff1d(seg_keys[i], np.concatenate([c for j, c in keys.items() if j != k and self.tracks[j].present] or [np.zeros(0, np.int64)]))
                # A view mostly on what it covered (a part of it) adds to it; one mostly elsewhere (it moved) starts over.
                same_place = len(np.intersect1d(seg_keys[i], t.cover, assume_unique=True)) >= 0.8 * len(seg_keys[i])
                t.cover = np.union1d(t.cover, mine) if same_place else mine
            if full:
                for t in free.values():
                    if t.present and absent is not None and not absent(t):
                        t.missed = 0  # its spot is still taken (or unseen): it is there
                    elif t.present and not (hidden and hidden(t)):
                        t.missed += 1
                        if t.missed >= miss_limit:
                            t.present = False
                            self._emit("gone", t, source=source)
            return out  # type: ignore[return-value]

    def _add(self, s: Segment, source: str, now: float) -> str:
        p = s.located.position[:2]
        old = min((t for t in self._reuse if t.id not in self.tracks and float(np.linalg.norm(t.position[:2] - p)) <= SAME_SPOT_M
                   and (t.name == s.name if s.name is not None else _similarity(t.appearance, s.appearance) >= APPEARANCE_SAME)),
                  key=lambda t: float(np.linalg.norm(t.position[:2] - p)), default=None)
        if old is None:
            k = letter(self._ids_used)  # never a letter another object had: a namer answer for that one must not land here
            self._ids_used += 1
        else:
            k = old.id
            self._reuse.remove(old)
        t = Track(k, s.located, s.bbox, s.mask, s.appearance, s.area, now, source, s.crop, frame_seq=self.frame_seq)
        if old is not None:  # the same thing at the same spot: its name, and what the user confirmed about it
            t.name, t.category, t.attributes, t.name_confidence = old.name, old.category, old.attributes, old.name_confidence
            t.named_at, t.named_by, t.pending, t.asked_turn, t.confirmed = old.named_at, old.named_by, old.pending, old.asked_turn, old.confirmed
            t.rev = old.rev
        self.tracks[k] = t
        if s.name is not None:
            self._set_name(t, s.name, confidence=s.confidence, by=source)
        self._emit("new", t, source=source, pending=t.pending)
        return k

    def _update(self, t: Track, s: Segment, source: str, now: float, moved: bool, force: bool = False,
                hidden: Callable[[Track], bool] | None = None) -> None:
        """``force``: take the new geometry even if the view looks partial (moved far, swapped)."""
        back = not t.present
        t.present, t.missed, t.last_seen, t.source = True, 0, now, source
        if _occluded(t, s, hidden) and not (back or force):
            return  # partly hidden (the arm in front of it): keep the geometry from the full view
        if not (back or force):
            # Hysteresis: one look past MOVED_M is jitter (a mask taking in a part, then dropping it) until the next
            # look agrees; within MOVED_M the position is smoothed so a pick's aim does not wander.
            p = s.located.position
            d = float(np.linalg.norm(p[:2] - t.position[:2]))
            if d <= MOVED_M:
                s.located.position, moved, t.jump = (t.position + p) / 2, False, None
            elif d < JUMP_M and (t.jump is None or np.linalg.norm(p[:2] - t.jump[:2]) > MOVED_M):
                t.jump = p.copy()
                return
            else:
                moved, t.jump = True, None
        t.located, t.bbox, t.mask, t.area, t.appearance, t.frame_seq = s.located, s.bbox, s.mask, s.area, s.appearance, self.frame_seq
        if s.crop is not None and (t.pending or t.crop is None):
            t.crop = s.crop
        if s.name is not None:
            self._set_name(t, s.name, confidence=s.confidence, by=source)
        if back:
            self._emit("back", t, source=source)
        elif moved:
            self._emit("moved", t, source=source, pending=t.pending)

    def _set_name(self, t: Track, name: str, *, category: str = "", attributes: dict | None = None, confidence: float = 0.0, by: str = "") -> None:
        t.name, t.category, t.attributes = name, category, attributes or {}
        t.name_confidence, t.named_at, t.named_by, t.pending = float(confidence), time.time(), by, False

    def set_name(self, tid: str, rev: int, name: str, *, category: str = "", attributes: dict | None = None,
                 confidence: float = 0.0, by: str = "") -> bool:
        """Slow layer write-back; ignored when the object changed (``rev``) while being named."""
        with self._lock:
            t = self.tracks.get(tid)
            if t is None or t.rev != rev:
                return False
            self._set_name(t, name, category=category or t.category, attributes=t.attributes if attributes is None else attributes,
                           confidence=confidence, by=by)  # a rename alone (resolve) keeps what the namer read off the object
            self._emit("named", t, by=by, category=category, attributes=t.attributes, name_confidence=round(float(confidence), 2))
            return True

    def refine(self, tid: str, located: Located, source: str) -> None:
        """A close-up look measured ``tid`` again (抓前近景复检): position and size now come from there. Its mask
        stays the global view's: the next global look compares masks pixel for pixel."""
        with self._lock:
            t = self.tracks.get(tid)
            if t is None:
                return
            shift = float(np.linalg.norm(located.position[:2] - t.position[:2]))
            t.located, t.source, t.last_seen = located, source, time.time()
            self._emit("refined", t, source=source, shift_m=round(shift, 4))

    def hold(self, tid: str) -> None:
        with self._lock:
            t = self.tracks[tid]
            self.held, self.held_from = tid, t.position.copy()
            self._emit("held", t)

    def release(self, tid: str, at: np.ndarray | None, outline: np.ndarray | None = None) -> None:
        """The arm put ``tid`` down, letting go at ``at`` (the grip point, on its top); None = off the bench (tool
        box). ``outline``: the base xy its footprint covers there (the shape it was picked with, moved as the gripper
        moved). That is a fact, not a guess: its position is the outline's centre, its grip point ``at``, and the
        outline is its footprint (known occupancy, a segmentation seed) until a view of it replaces it. Without an
        outline ``at`` is its new position (and grip point). No renaming: we moved it ourselves."""
        with self._lock:
            t = self.tracks.get(tid)
            self.held = self.held_from = None
            if t is None:
                return
            if at is None:
                t.present = False
                self._emit("gone", t, source="place")
                return
            at = np.asarray(at, float).copy()
            if outline is not None and len(outline) >= 3:
                length, width, yaw, c = _footprint(outline)
                t.located = replace(t.located, position=np.array([c[0], c[1], at[2]]), length=length, width=width, grasp_yaw=yaw,
                                    aim=at, footprint=np.asarray(outline, float))
            else:
                t.located = replace(t.located, position=at, aim=at, footprint=None)
            t.cover, t.jump = _keys(footprint_xy(t.located)), None
            t.present, t.missed, t.last_seen, t.source = True, 0, time.time(), "place"
            t.mask = None  # it was drawn where the object used to be; the next frame brings the new one
            self._emit("placed", t)


def footprint_xy(t: Track | Located, step: float = 0.005) -> np.ndarray:
    """(N, 2) base xy that an object (or one view of it) covers: its top-face points (or the outline the arm put it
    down with), else its footprint rectangle (length x width around its position, along its axes) on a ``step`` grid."""
    loc = t.located if isinstance(t, Track) else t
    if loc.footprint is not None and len(loc.footprint):
        return loc.footprint
    a = np.array([np.cos(loc.grasp_yaw), np.sin(loc.grasp_yaw)])  # short axis
    s, l = np.meshgrid(np.arange(-loc.width / 2, loc.width / 2 + 1e-9, step), np.arange(-loc.length / 2, loc.length / 2 + 1e-9, step))
    return loc.position[:2] + s.reshape(-1, 1) * a + l.reshape(-1, 1) * np.array([-a[1], a[0]])


def _point_keys(xy: np.ndarray) -> np.ndarray:
    """The ``KEY_M`` grid cell (an int64 key) each point of ``xy`` (N, 2) falls in."""
    ij = np.floor(np.asarray(xy, float).reshape(-1, 2) / KEY_M).astype(np.int64) + 100_000
    return ij[:, 0] * 1_000_000 + ij[:, 1]


def _keys(xy: np.ndarray) -> np.ndarray:
    """Sorted unique grid cells the points ``xy`` fall in."""
    return np.unique(_point_keys(xy))


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    n = len(np.intersect1d(a, b, assume_unique=True))
    return n / max(len(a) + len(b) - n, 1)


def _occluded(t: Track, s: Segment, hidden: Callable[[Track], bool] | None) -> bool:
    """``s`` is a partial view of ``t``: much smaller, or a bit smaller with something in front."""
    return s.area < OCCLUDED * t.area or (s.area < 0.9 * t.area and hidden is not None and hidden(t))


def _overlap(t: Track, s: Segment) -> float:
    """Share of ``s``'s mask pixels that lie on ``t``'s last mask."""
    return float((t.mask & s.mask).sum()) / max(int(s.mask.sum()), 1)


def _similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.minimum(a, b).sum())


def _same_size(t: Track, s: Segment) -> bool:
    return 0.6 < (t.located.length + 1e-3) / (s.located.length + 1e-3) < 1.6


def _alike(t: Track, s: Segment) -> bool:
    return _similarity(t.appearance, s.appearance) >= APPEARANCE_SAME and _same_size(t, s)


def appearance(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Normalised 14-bin colour histogram of the masked pixels: 12 hue bins for coloured pixels, then
    dark and light for grey ones. Hue only, no brightness: the arm's shadow must not change it
    (a 12 x 4 hue x saturation histogram flipped a green block's bins under the arm, 2026-12-05)."""
    h, s, v = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[mask.astype(bool)].T.astype(int)
    colour = (s >= 60) & (v >= 40)
    hist = np.concatenate([np.bincount(h[colour] * 12 // 180, minlength=12)[:12], [(~colour & (v < 100)).sum(), (~colour & (v >= 100)).sum()]])
    return hist / max(hist.sum(), 1)


def crop(rgb: np.ndarray, mask: np.ndarray, bbox, margin: int = 12) -> np.ndarray:
    """Close-up of one object with its outline drawn in, for the namer."""
    x0, y0, x1, y1 = bbox
    H, W = mask.shape
    x0, y0, x1, y1 = max(0, x0 - margin), max(0, y0 - margin), min(W, x1 + margin), min(H, y1 + margin)
    img = np.ascontiguousarray(rgb[y0:y1, x0:x1])
    contours = cv2.findContours(mask[y0:y1, x0:x1].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    cv2.drawContours(img, contours, -1, (0, 255, 255), 1)
    return img


def bbox_of(mask: np.ndarray) -> tuple[int, int, int, int]:
    vs, us = np.nonzero(mask)
    return int(us.min()), int(vs.min()), int(us.max()) + 1, int(vs.max()) + 1


def segment_of(frame: RGBDFrame, T_base_cam: np.ndarray, mask: np.ndarray | None, bbox=None, name: str | None = None,
               confidence: float = 0.0, with_crop: bool = True) -> Segment | None:
    """Mask (or box) in ``frame`` -> located segment; None if depth cannot place it."""
    bbox = bbox_of(mask) if bbox is None else tuple(int(c) for c in bbox)
    loc = locate(Detection(name or "", bbox, confidence, mask), frame, T_base_cam)
    if loc is None:
        return None
    region = mask if mask is not None else box_mask(frame.rgb.shape[:2], bbox)
    return Segment(loc, bbox, mask, appearance(frame.rgb, region), crop(frame.rgb, region, bbox) if with_crop else None, name, confidence,
                   metric_area(frame, region))


def metric_area(frame: RGBDFrame, region: np.ndarray) -> float:
    """m² the region's pixels cover at their depth. Pixel counts would not do: the same object covers
    more pixels nearer the camera, so after the arm moves it a half-hidden view could look whole."""
    d = frame.depth_m[region]
    k = frame.intrinsics
    return float(np.sum(d * d) / (k.fx * k.fy))


def box_mask(shape, bbox) -> np.ndarray:
    m = np.zeros(shape, bool)
    x0, y0, x1, y1 = bbox
    m[y0:y1, x0:x1] = True
    return m


def _hidden(t: Track, frame: RGBDFrame, T_base_cam: np.ndarray, claimed: np.ndarray | None = None) -> bool:
    """Something is in front of where ``t`` was (depth there reads > 2 cm nearer than its top), or the
    spot is out of view: not seeing it says nothing about whether it is still there. Not when what stands
    there is one of this frame's objects (``claimed`` pixels): a box laid over its spot is seen, not the arm."""
    p = (np.linalg.inv(T_base_cam) @ np.append(t.position, 1.0))[:3]
    if p[2] <= 0:
        return True
    u, v = frame.intrinsics.project(p[None])[0]
    H, W = frame.depth_m.shape
    if not (0 <= u < W and 0 <= v < H):
        return True
    d = frame.depth_m[int(v), int(u)]
    return 0 < d < p[2] - 0.02 and not (claimed is not None and claimed[int(v), int(u)])


def _claimed(segs: list[Segment], frame: RGBDFrame) -> np.ndarray:
    """Pixels of this frame's segments."""
    out = np.zeros(frame.depth_m.shape, bool)
    for s in segs:
        if s.mask is not None and s.mask.shape == out.shape:
            out |= s.mask
    return out


class FastPerception:
    """快层: one call to ``step()`` reads a frame with unnamed instance masks and updates the world model.

    ``read()`` -> (RGBDFrame, list of (H, W) bool masks); masks carry no names on purpose: YOLOE's names
    are unreliable, the slow layer names. The app uses ``YoloeFastPerception``; a ``read`` from MuJoCo
    segmentation rendering (``SimCamera.read_segmented``) is ground truth for tests and evaluation only.
    The sim steps it on the thread that owns the rig (MuJoCo's GL contexts are bound to it):
    ``Agent`` calls it before each utterance and after each arm motion, the console when idle.
    shortcut: no background thread yet; the real backend gets one with the YOLOE segmenter.
    """

    def __init__(self, world: WorldModel, read: Callable[[], tuple[RGBDFrame, list[np.ndarray]]],
                 T_base_cam: np.ndarray | Callable[[], np.ndarray], period: float = 0.5, min_area: int = 50, name: str = "seg",
                 arm=None):
        self.world, self.read, self.T, self.arm = world, read, T_base_cam, arm
        self.period, self.min_area, self.name = period, min_area, name
        self._last = -math.inf
        self.seconds = 0.0  # duration of the last step

    def segments(self, frame: RGBDFrame, masks: list[np.ndarray], T: np.ndarray) -> list[Segment]:
        """The located segments of one frame that go into the world model."""
        segs = []
        for m in masks:
            if m.sum() < self.min_area:
                continue
            s = segment_of(frame, T, m)
            if s is not None and self.keep(s):
                segs.append(s)
        return segs

    def keep(self, s: Segment) -> bool:
        return s.located.top_z < HELD_Z and not self.in_hand(s)  # higher up it is in the gripper

    def in_hand(self, s: Segment) -> bool:
        """``s`` is (part of) what the gripper holds, wherever the arm carries it: the world model has something in the
        hand, ``s`` tops out within ``IN_HAND_DZ`` under the TCP (from the arm's joint state) or above it, and lies
        within that object's reach of the TCP (it can be gripped at one end). Never a new object on the table.
        shortcut: a disc of the held object's diagonal, not its outline turned with the gripper; take the agent's held
        shape if a neighbour standing as high as the hand gets dropped while carrying."""
        held = self.world.tracks.get(self.world.held) if self.world.held else None
        if self.arm is None or held is None:
            return False
        tcp = (self.arm.flange_pose() @ robot.T_FLANGE_TCP)[:3, 3]
        reach = math.hypot(held.located.length, held.located.width) + 0.01
        return s.located.top_z >= tcp[2] - IN_HAND_DZ and float(np.linalg.norm(s.located.position[:2] - tcp[:2])) <= reach

    def step(self) -> list[str]:
        t0 = time.monotonic()
        frame, masks = self.read()
        T = self.T() if callable(self.T) else self.T
        segs = self.segments(frame, masks, T)
        claimed = _claimed(segs, frame)
        ids = self.world.observe(segs, source=f"{self.name}@{frame.timestamp:.2f}", frame=frame, hidden=lambda t: _hidden(t, frame, T, claimed),
                                 absent=lambda t: self.vacated(t, frame, T), T_base_cam=T)
        self._last = time.monotonic()
        self.seconds = self._last - t0
        return ids

    def vacated(self, t: Track, frame: RGBDFrame, T: np.ndarray) -> bool:
        """``t`` (missing from this frame's segments) has left. Read off its footprint in this frame: nothing there at
        its height (the table, or something taller or lower in its place); what stands there does not look like it
        (taken away, another thing put down); or what stands there lies where another object has been seen at this
        place (a piece YOLOE once split off its whole). Otherwise it stays: a low score, or a neighbour's mask grown
        over it (that neighbour never covered this spot before), is the segmenter, not the object. Unseen (no depth,
        out of view) keeps it too; a flat object (only colour shows it) counts as missing whenever it is not segmented."""
        top = t.located.top_z
        if top < 2 * ELEVATED_M:
            return True
        xy = footprint_xy(t)
        p = transform_points(np.linalg.inv(T), np.c_[xy, np.full(len(xy), top)])
        H, W = frame.depth_m.shape
        uv = np.full((len(p), 2), -1)
        front = p[:, 2] > 0
        uv[front] = np.round(frame.intrinsics.project(p[front])).astype(int).reshape(-1, 2)
        ok = (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
        ok[ok] = frame.depth_m[uv[ok, 1], uv[ok, 0]] > 0
        if ok.sum() < 0.5 * len(xy):
            return False
        u, v = uv[ok, 0], uv[ok, 1]
        z = transform_points(T, frame.intrinsics.deproject(u, v, frame.depth_m[v, u]))[:, 2]
        at = np.abs(z - top) <= max(0.01, top / 2)  # not the table, not the arm over it
        if at.mean() < GONE_STANDING:
            return True
        if _similarity(appearance(frame.rgb[v[at], u[at]][None], np.ones((1, int(at.sum())), bool)), t.appearance) < APPEARANCE_SAME:
            return True
        others = [o.cover for o in self.world.tracks.values() if o is not t and o.present and o.id != self.world.held]
        theirs = np.isin(_point_keys(xy[ok][at]), np.concatenate(others) if others else np.zeros(0, np.int64))
        return float((~theirs).mean()) * at.mean() < GONE_STANDING

    def forget(self) -> None:
        """Snapshot mode (``WorldModel.reset``): drop what this layer keeps about earlier frames; the next step sees afresh."""

    def maybe_step(self) -> list[str] | None:
        """``step()`` unless it ran within ``period`` s; None when skipped."""
        if time.monotonic() - self._last >= self.period:
            return self.step()
        return None


class YoloeFastPerception(FastPerception):
    """快层 on YOLOE, the same on the board (BPU) and in the sim (ONNX): the overhead frame through the
    prompt-free detector, masks only, minus what cannot be an object on the bench: background (a mask over
    ``MAX_SHARE`` of the frame: table, floor), a duplicate (mostly inside a better-scoring mask), anything
    outside the table area around the reach ring, and the arm itself from its reported pose (its base, a
    high segment along the arm, a gripper down at the table). Unlike the old layer, a high segment away from
    the arm stays: the top of a pile is not in the gripper. Only what the real rig gives: camera frames, arm state, calibrated extrinsics."""

    MAX_SHARE = 0.25  # a 30 x 20 cm notebook at 0.45 m covers ~15 % of the 1280 x 720 frame
    DUP = 0.6  # share of a mask inside a better one that makes it a duplicate (a part, a second name)
    BASE_M = 0.10  # within this radius of the base origin it is the arm (the reach ring starts at 0.15 m)
    ARM_M = 0.05  # xy half-width of the arm (and of a gripper down at the table)
    BASE_TOP_M = 0.10  # height of the arm's base housing
    HELD_DROP_M = 0.06  # a held object's top hangs this far below the arm line at most
    BENCH_R_M = 0.62  # objects out to here still count (to say "too far"): old r_max 0.42 + 0.2, the bench, not the reach

    def __init__(self, world: WorldModel, camera, detector, T_base_cam, arm, workspace, **kw):
        self.camera, self.detector, self.arm, self.ws = camera, detector, arm, workspace
        super().__init__(world, self._read, T_base_cam, name="yoloe", arm=arm, **kw)

    def _read(self) -> tuple[RGBDFrame, list[np.ndarray]]:
        frame = self.camera.read()
        return frame, self.masks(frame.rgb)

    def masks(self, rgb: np.ndarray, max_share: float | None = None) -> list[np.ndarray]:
        """``max_share``: background threshold, default ``MAX_SHARE`` (a close-up's object fills more of the frame)."""
        max_share = self.MAX_SHARE if max_share is None else max_share
        out: list[np.ndarray] = []
        taken = np.zeros(rgb.shape[:2], bool)
        for d in self.detector.infer(rgb):  # best first
            m = d.mask
            if m is None or not m.any() or m.mean() > max_share:
                continue
            if (m & taken).sum() > self.DUP * m.sum():
                continue
            out.append(m & ~taken)  # pixels go to the better mask: overlapping masks would double-count depth
            taken |= m
        return out

    def keep(self, s: Segment) -> bool:
        if self.in_hand(s):
            return False  # what the gripper carries, however low it hangs (transit 0.10: under HELD_Z)
        p = s.located.position
        r = float(np.hypot(p[0], p[1]))
        if p[2] < -0.01 or p[0] < self.ws.min_x - 0.1 or r > self.BENCH_R_M:
            return False  # floor, behind the arm, off the bench
        if r < self.BASE_M:
            return False  # the arm's base (and the arm folded over it in the park pose)
        flange = self.arm.flange_pose()
        tcp = (flange @ robot.T_FLANGE_TCP)[:3, 3]
        if s.located.top_z >= HELD_Z:
            # High up: the arm itself (or what it holds) if the arm passes over this spot at about this height, else
            # the top of a pile or a tall object in front of the arm. The arm's height over the table: base top ->
            # flange -> TCP (all links are in the vertical plane of joint 1; the elbow only rises above that line).
            pts = [np.array([0.0, 0.0, self.BASE_TOP_M]), flange[:3, 3], tcp]
            near = [_nearest_on(p[:2], a, b) for a, b in zip(pts, pts[1:])]
            # The gripper hangs from the flange down to the TCP whatever its tilt: its fingers in the wrist camera's view
            # at the scan pose (tool 35 deg off vertical) lie below the flange-TCP line, not at its height.
            near[-1] = (near[-1][0], min(float(flange[2, 3]), float(tcp[2])))
            dist, z = min(near)
            return not (dist <= self.ARM_M + 0.03 and s.located.top_z >= z - self.HELD_DROP_M)
        # Low: only a gripper down at the table can look like an object, and only up where the gripper is: an object under
        # a gripper hovering over it stands well below the TCP (real 12-06: the look pose's TCP is at 0.1496 m, and a
        # charger 3 cm tall 3.7 cm off its xy was dropped as the gripper, every call from that pose).
        return not (tcp[2] < HELD_Z + 0.05 and np.linalg.norm(p[:2] - tcp[:2]) < self.ARM_M and s.located.top_z >= tcp[2] - self.HELD_DROP_M)


def _nearest_on(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """(xy distance from ``p`` to the 3D segment a-b seen from above, the segment's height there; its lower end
    when it stands upright, like a gripper pointing down)."""
    ab = b[:2] - a[:2]
    if float(np.dot(ab, ab)) < 1e-4:
        return float(np.linalg.norm(p - a[:2])), float(min(a[2], b[2]))
    t = float(np.clip(np.dot(p - a[:2], ab) / max(float(np.dot(ab, ab)), 1e-12), 0.0, 1.0))
    q = a + t * (b - a)
    return float(np.linalg.norm(p - q[:2])), float(q[2])


NAME_PROMPT = """You are the eyes of a robot arm on a workbench. The image is a grid of {n} tiles numbered 1 to {n}.
Each tile is a close-up of one object on the table, outlined in cyan (neighbours may show at the edges; describe only the outlined one).
For every tile say what the object is. Read any printed text, brand or model on it; keep it in the name when it identifies the object.
Output JSON only, no prose:
[{{"id": <tile number>, "name": "<short Chinese name, 2-12 characters; add the colour when it tells objects apart, e.g. 红色方块, 黄柄尖嘴钳>",
"text": "<the printed text / brand / model visible on the object, exactly as written; empty string if none legible>",
"category": "<one Chinese word, e.g. 工具, 积木, 胶带, 电子元件, 容器, 其他>", "color": "<main colour in Chinese>",
"material": "<material in Chinese, 未知 if unsure>", "confidence": <0..1, how sure the name is>}}]"""


def mosaic(crops: list[np.ndarray], tile: int = 192) -> np.ndarray:
    """Crops letterboxed into ``tile`` squares on a grid, each numbered from 1 in its corner."""
    cols = math.ceil(math.sqrt(len(crops)))
    rows = math.ceil(len(crops) / cols)
    out = np.full((rows * tile, cols * tile, 3), 255, np.uint8)
    for i, c in enumerate(crops):
        s = (tile - 8) / max(c.shape[:2])
        small = cv2.resize(c, (max(1, round(c.shape[1] * s)), max(1, round(c.shape[0] * s))), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        r, q = divmod(i, cols)
        y, x = r * tile + (tile - small.shape[0]) // 2, q * tile + (tile - small.shape[1]) // 2
        out[y : y + small.shape[0], x : x + small.shape[1]] = small
        cv2.rectangle(out, (q * tile, r * tile), (q * tile + tile - 1, r * tile + tile - 1), (200, 200, 200), 1)
        cv2.rectangle(out, (q * tile + 2, r * tile + 2), (q * tile + 30, r * tile + 26), (255, 255, 0), -1)
        cv2.putText(out, str(i + 1), (q * tile + 6, r * tile + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    return out


class Namer:
    """慢层: names pending objects in the background, one vision-LLM call per batch."""

    def __init__(self, world: WorldModel, vlm, max_batch: int = 12, retry_s: float = 5.0):
        self.world, self.vlm, self.max_batch, self.retry_s = world, vlm, max_batch, retry_s
        self.calls = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> Namer:
        self._thread = threading.Thread(target=self._loop, name="namer", daemon=True)
        self._thread.start()
        return self

    def close(self) -> None:
        self._stop.set()

    def _loop(self) -> None:
        while not self._stop.is_set():
            with self.world.changed:
                self.world.changed.wait_for(lambda: self._stop.is_set() or any(t.crop is not None for t in self.world.pending()), 1.0)
                batch = [(t.id, t.rev, t.crop) for t in self.world.pending() if t.crop is not None][: self.max_batch]
            if not batch:
                continue
            try:
                self.name_batch(batch)
            except Exception as e:  # noqa: BLE001 - network / API down: keep the objects pending, try again
                log.warning("namer: %s; retrying in %.0f s", e, self.retry_s)
                self._stop.wait(self.retry_s)

    def name_batch(self, batch: list[tuple[str, int, np.ndarray]]) -> None:
        from .vlm import parse_names

        self.calls += 1
        text = self.vlm._ask(mosaic([c for _, _, c in batch]), NAME_PROMPT.format(n=len(batch)))
        names = parse_names(text, len(batch))
        if not names:  # not an answer (network hiccup, prose): keep them pending, _loop retries
            from .vlm import VLMError

            raise VLMError(f"namer reply has no names: {text[:200]!r}")
        by = f"namer:{self.vlm.model}"
        for i, (tid, rev, _) in enumerate(batch):
            it = names.get(i)
            if it is None:  # the model skipped the tile: say so instead of asking forever
                self.world.set_name(tid, rev, "没认出的物体", confidence=0.0, by=by)
            else:
                self.world.set_name(tid, rev, it["name"], category=it["category"], attributes=it["attributes"], confidence=it["confidence"], by=by)
