"""快层 on geometry (``DDC_FAST=geometry``): what stands above the table is an object, recognised or not.

Layers (the Agent, planning, the slow-layer namer are unchanged; this only replaces how the fast layer finds
objects):

1. 占用: depth -> height above the fitted table plane, the arm cut out from its joint state
   (``ddc.occupancy``); the height map hangs on the world model as ``world.occupancy``.
2. 物体实例: connected regions standing more than ``ELEVATED_M`` above the table. YOLOE only helps: two of
   its masks on one region split it (watershed on height from those seeds: touching objects), and a YOLOE
   mask on flat table adds what depth cannot see (tweezers 3 mm, paper).
3. 变化: each step the height map is compared with the last one; when nothing changed the step ends there
   (no YOLOE, no segmentation, the world model untouched). Objects stay until their footprint is seen flat
   (``absent``): a region still standing, or unseen (depth hole, the arm in front), keeps its object.

Only what the real rig gives: camera frame (colour + depth + intrinsics), calibrated extrinsics (a matrix
or a function returning it, for a camera that moves) and the arm's joint state.
"""

from __future__ import annotations

import time

import cv2
import numpy as np

from .occupancy import ELEVATED_M, HeightMap, base_xyz, fit_plane, height
from .world import APPEARANCE_SAME, Segment, Track, YoloeFastPerception, _hidden, _similarity, appearance, segment_of

MIN_OBJECT_M2 = 1.5e-4  # a region smaller than 1.5 cm² is noise (a depth speck, a cable edge)
MIN_CHANGED = 8  # changed cells (after a 3 x 3 erosion: single-cell flicker at edges is not a change)
GAP_FILL_PX = 6  # depth holes inside / beside an object (edges, sensor blobs) join it up to this far
SEED_SHARE = 0.5  # a YOLOE mask seeds a region when this share of its standing pixels lies in it
FLAT_SHARE = 0.3  # a YOLOE mask with fewer standing pixels than this is a flat object, if it lies on the table
GONE_STANDING = 0.15  # footprint seen with less than this share still standing: the object left


class GeometryFastPerception(YoloeFastPerception):
    """Geometry-first fast layer; ``detector`` (YOLOE) only splits touching objects and adds flat ones."""

    def __init__(self, world, camera, detector, T_base_cam, arm, workspace, stride: int = 2, **kw):
        super().__init__(world, camera, detector, T_base_cam, arm, workspace, **kw)
        self.name, self.stride = "geom", stride
        self.map = world.occupancy = HeightMap()
        self.plane: np.ndarray | None = None
        self.footprint: dict[str, tuple[np.ndarray, np.ndarray]] = {}  # id -> (cells, position when taken)
        self.ids: list[str] | None = None
        self._fresh: list[tuple[np.ndarray, float, float]] = []  # (cells, area, top) of this frame's segments
        self.skipped = 0  # steps that ended at the change check

    def step(self) -> list[str]:
        t0 = time.monotonic()
        frame = self.camera.read()
        T = self.T() if callable(self.T) else self.T
        flange = self.arm.flange_pose()
        xyz = base_xyz(frame, T, self.stride)
        if self.plane is None:
            self.plane = fit_plane(xyz.reshape(-1, 3))
        h = height(xyz, self.plane, flange).ravel()
        ok = ~np.isnan(h)  # no reading or the arm: unknown, not a change
        changed = self.map.update(xyz.reshape(-1, 3)[ok, :2], h[ok])
        changed = cv2.erode(changed.astype(np.uint8), np.ones((3, 3), np.uint8)).sum() >= MIN_CHANGED
        # A miss only counts on a changed step: keep stepping until a missing object is gone or back.
        if self.ids is not None and not changed and not any(t.missed for t in self.world.objects()):
            self.skipped += 1
        else:
            segs, cells = self.instances(frame, T, flange)
            self._fresh = [(c, s.area, s.located.top_z) for c, s in zip(cells, segs)]
            self.ids = self.world.observe(segs, source=f"{self.name}@{frame.timestamp:.2f}", frame=frame,
                                          hidden=lambda t: _hidden(t, frame, T) or self.unseen(t), absent=self.absent)
            for k, c, s in zip(self.ids, cells, segs):
                self.footprint[k] = (c, s.located.position.copy())
        self._last = time.monotonic()
        self.seconds = self._last - t0
        return self.ids

    def instances(self, frame, T, flange) -> tuple[list[Segment], list[np.ndarray]]:
        """The objects in one frame: standing regions (split by YOLOE seeds) plus flat YOLOE masks, as
        segments, and each one's height-map cells."""
        H, W = frame.depth_m.shape
        xyz = base_xyz(frame, T)
        hmap = height(xyz, self.plane, flange)
        with np.errstate(invalid="ignore"):
            off = (xyz[..., 0] < self.ws.min_x - 0.1) | (np.hypot(xyz[..., 0], xyz[..., 1]) > self.ws.r_max + self.REACH_MARGIN_M)
        hmap[off] = np.nan  # off the bench
        standing = (np.nan_to_num(hmap) > ELEVATED_M).astype(np.uint8)
        standing = cv2.morphologyEx(standing, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        # Depth holes beside a standing region join it (the sensor drops pixels at depth jumps: a spool's rim
        # would cut its top from its side), then take the label of the region next to them: masks stay whole.
        hole = frame.depth_m <= 0
        bridged = standing | (hole & (cv2.dilate(standing, np.ones((5, 5), np.uint8)) > 0))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(bridged.astype(np.uint8), connectivity=8)
        standing = standing.astype(bool)
        lab = labels.astype(np.uint16)
        for _ in range(GAP_FILL_PX):
            lab = np.where(hole & (lab == 0), cv2.dilate(lab, np.ones((3, 3), np.uint8)), lab)
        yolo = [(y, int((y & standing).sum())) for y in self.masks(frame.rgb)]
        regions: list[np.ndarray] = []
        g = GAP_FILL_PX
        for i in range(1, n):
            x, y, w, hh, _ = stats[i]
            sl = np.s_[max(0, y - g) : y + hh + g, max(0, x - g) : x + w + g]
            m = lab[sl] == i
            if self._m2(frame.depth_m[sl][m], frame) < MIN_OBJECT_M2:
                continue
            seeds = [ys & m for Y, up in yolo if (k := int(((ys := Y[sl]) & m & standing[sl]).sum())) >= max(self.min_area, SEED_SHARE * up)]
            for piece in (self._split(frame.rgb[sl], hmap[sl], m, seeds) if len(seeds) >= 2 else [m]):
                full = np.zeros((H, W), bool)
                full[sl] = piece
                regions.append(full)
        taken = np.zeros((H, W), bool)
        for m in regions:
            taken |= m
        for y, up in yolo:  # flat things depth cannot see: on the table, not on a standing region
            on = y & ~np.isnan(hmap)
            if up < FLAT_SHARE * y.sum() and (y & taken).sum() < 0.2 * y.sum() and on.sum() >= self.min_area \
                    and np.median(np.abs(hmap[on])) < 0.01:
                regions.append(y & ~taken)
                taken |= y
        segs, cells = [], []
        for m in regions:
            if m.sum() < self.min_area:
                continue
            s = segment_of(frame, T, m)
            if s is not None and self.keep(s):
                xy = xyz[m][:, :2]
                c = self.map.index(xy[~np.isnan(xy[:, 0])])
                segs.append(s)
                cells.append(np.unique(c[c >= 0]))
        return segs, cells

    @staticmethod
    def _m2(d: np.ndarray, frame) -> float:
        """m² that depth readings ``d`` cover (holes count nothing)."""
        return float(np.sum(d * d) / (frame.intrinsics.fx * frame.intrinsics.fy))

    @staticmethod
    def _split(rgb: np.ndarray, hmap: np.ndarray, m: np.ndarray, seeds: list[np.ndarray]) -> list[np.ndarray]:
        """One standing region holding several YOLOE masks: watershed on height (mm) from those seeds, so the
        cut runs along the valley or step between them. YOLOE also hands out parts of one object (the two
        handles of cutters, a tape's inner rim), so a piece stays apart only if it differs from its
        neighbour in colour or in top height (1.5 cm)."""
        img = np.clip(np.nan_to_num(hmap) * 1000, 0, 255).astype(np.uint8)
        markers = np.where(m, 0, 1).astype(np.int32)  # 1: outside the region
        for j, s in enumerate(seeds):
            core = cv2.erode(s.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
            markers[core if core.any() else s] = j + 2
        cv2.watershed(cv2.merge([img, img, img]), markers)
        pieces = [p for j in range(len(seeds)) if (p := (markers == j + 2) & m).any()]
        k3 = np.ones((3, 3), np.uint8)
        while len(pieces) > 1:
            info = [(p, int(p.sum()), appearance(rgb, p), _top(hmap, p)) for p in pieces]
            for a, (p, n, app, top) in sorted(enumerate(info), key=lambda e: e[1][1]):
                near = cv2.dilate(cv2.dilate(p.astype(np.uint8), k3), k3).astype(bool)
                nb = [b for b in range(len(info)) if b != a and (near & info[b][0]).any()]
                b = max(nb, key=lambda b: info[b][1], default=None)
                if b is not None and _similarity(app, info[b][2]) >= APPEARANCE_SAME and abs(top - info[b][3]) < 0.015:
                    pieces[b] = pieces[b] | p
                    del pieces[a]
                    break
            else:
                return pieces
        return [m]  # one object after all: the whole region (watershed lines included)

    def _cells(self, t: Track) -> np.ndarray:
        cells, at = self.footprint.get(t.id, (None, None))
        if cells is None or np.linalg.norm(at[:2] - t.position[:2]) > 0.01:  # put down elsewhere (release)
            cells = self.map.disc(t.position, 0.01)
        return cells

    def unseen(self, t: Track) -> bool:
        """Most of ``t``'s footprint has no reading this frame (depth hole, the arm in front, out of view)."""
        cells = self._cells(t)
        return len(cells) == 0 or self.map.seen.ravel()[cells].mean() < 0.5

    def absent(self, t: Track) -> bool:
        """``t`` (missing from this frame's segments) has left: its footprint is seen and flat. Unseen, or still
        standing (merged into a neighbour's region, half hidden), keeps it. Two exceptions: a footprint lying
        inside a bigger object seen now, not standing on it, was a piece of that object (a screwdriver's shaft
        cut off by the arm passing over it); a flat object (only YOLOE sees it) counts as missing whenever its
        footprint is in view."""
        if self.unseen(t):
            return False
        cells = self._cells(t)
        for c, area, top in self._fresh:
            if area > t.area and t.located.top_z <= top + 0.015 and np.isin(cells, c).mean() >= 0.8:
                return True
        if t.located.top_z < 2 * ELEVATED_M:
            return True
        seen = self.map.seen.ravel()[cells]
        return float((self.map.height.ravel()[cells][seen] > ELEVATED_M).mean()) < GONE_STANDING

def _top(hmap: np.ndarray, m: np.ndarray) -> float:
    h = hmap[m]
    h = h[~np.isnan(h)]
    return float(np.percentile(h, 80)) if len(h) else 0.0
