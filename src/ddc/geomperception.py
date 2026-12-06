"""快层 on geometry (``DDC_FAST=geometry``): what stands above the table is an object, recognised or not.

Layers (the Agent, planning, the slow-layer namer are unchanged; this only replaces how the fast layer finds
objects):

1. 占用: depth -> height above the fitted table plane, the arm cut out from its joint state
   (``ddc.occupancy``); the height map hangs on the world model as ``world.occupancy``.
2. 物体实例: connected regions standing clear of the table (noise-relative threshold). Seeds cut a region
   into objects by a watershed on height: the footprints of the objects already known there (object
   permanence: two known objects merged into one region stay two) and YOLOE's masks (touching objects seen
   for the first time). Geometry decides first whether two touching pieces are two things: a height valley
   or step between them, or a narrow neck (two round tapes touch at a point); only without that does colour
   decide (YOLOE also hands out parts of one object: the two handles of cutters). A known piece is folded
   into its neighbour only if it was born next to unknown pixels (the arm or a depth hole cut it off),
   looks the same and no valley separates them. A YOLOE mask on flat table adds what depth cannot see.
3. 变化: each step the height map (median height and mean colour per cell) is compared with the last one;
   when nothing changed the step ends there (no YOLOE, no segmentation, the world model untouched), except
   for a full pass every ``FULL_EVERY_S`` (what neither signal shows) that also refits the table plane.
   Objects stay until their footprint is seen flat (``absent``): unseen (depth hole, the arm in front) or
   still standing keeps them. A known footprint seeds only while what stands there looks like that object: a box
   laid where a tape was taken away is not cut in two.

Obstacle is not object: a standing region no YOLOE mask is about becomes an object only if its top clears the
table's measured depth noise (``table_noise``, ``CLEAR_K``); lower ones (real black cloth: wrinkles and sensor blobs
of ~6 mm sigma) stay in the height map for planning.

Known limits: flat objects (below the height threshold) still rely on YOLOE alone, and their removal shows
only in colour; the arm is cut out as a strip around its joint line, no link meshes (``ddc.occupancy``); two
identical objects pressed flush together (no valley, no neck, same colour) are one object until one moves.

Only what the real rig gives: camera frame (colour + depth + intrinsics), calibrated extrinsics (a matrix
or a function returning it, for a camera that moves) and the arm's joint state.
"""

from __future__ import annotations

import time

import cv2
import numpy as np
from scipy.ndimage import find_objects

from . import robot
from .occupancy import ELEVATED_M, HeightMap, above, arm_line, base_xyz, fit_plane, height
from .world import APPEARANCE_SAME, GONE_STANDING, MISS_LIMIT, Segment, Track, YoloeFastPerception, _claimed, _hidden, _similarity, appearance, segment_of

MIN_OBJECT_M2 = 1.5e-4  # a standing region smaller than 1.5 cm² is noise (a depth speck, a cable edge)...
SMALL_OBJECT_M2 = 0.3e-4  # ...unless it is 0.3 cm² or more and a YOLOE mask is about it (a screw, a nut)
MIN_CHANGED = 8  # changed cells (after a 3 x 3 erosion: single-cell flicker at edges is not a change)
FULL_EVERY_S = 10.0  # a full pass at least this often, changed or not
GAP_FILL_PX = 6  # depth holes inside / beside an object (edges, sensor blobs) join it up to this far
SEED_SHARE = 0.5  # a YOLOE mask seeds a region when this share of its standing pixels lies in it
FLAT_SHARE = 0.3  # a YOLOE mask with fewer standing pixels than this is a flat object, if it lies on the table
VALLEY_M = 0.003  # the boundary between two pieces this far below both their tops: two things
STEP_M = 0.015  # tops this far apart: two things
NECK = 0.35  # boundary shorter than this times the smaller piece's size (sqrt of its area): two things touching
JOIN_M = 0.01  # flat masks this close to the same obstacle are parts of one thin object (pliers: handles and joint)
PARTIAL_BORN = 0.2  # share of a new object's outline on unknown pixels (the arm, depth holes): maybe a piece
CLEAR_K = 3.5  # a region no YOLOE mask is about is an object only if its top clears the table noise by this many sigma
CLEAR_M2 = 5e-4  # twice that if smaller than 5 cm² (real black cloth: blobs of 1.5-10 cm² reach 3σ, small ones 5.5σ)


class GeometryFastPerception(YoloeFastPerception):
    """Geometry-first fast layer; ``detector`` (YOLOE) only seeds splits of touching objects and adds flat ones."""

    miss_limit = MISS_LIMIT  # passes an object is missing (``absent``, not hidden) before it is gone

    def __init__(self, world, camera, detector, T_base_cam, arm, workspace, stride: int = 2, **kw):
        super().__init__(world, camera, detector, T_base_cam, arm, workspace, **kw)
        self.name, self.stride = "geom", stride
        self.map = world.occupancy = HeightMap()
        self.plane: np.ndarray | None = None
        self.footprint: dict[str, tuple[np.ndarray, np.ndarray]] = {}  # id -> (cells, position when taken)
        self.partial: set[str] = set()  # ids born next to unknown pixels: may be a piece of a neighbour
        self.absorbed: set[str] = set()  # ids folded into a neighbour (gone through ``absent``)
        self.ids: list[str] | None = None
        self.skipped = 0  # steps that ended at the change check
        self._full_at = -np.inf
        self.changed_at = -np.inf  # time.time() the height map last changed
        self._claimed = np.zeros(0, int)  # cells of this frame's segments
        self.noise = 0.0  # the table's depth noise in the last frame (``table_noise``)

    def forget(self) -> None:
        """A new height map (cells under the arm kept their last reading: not across a snapshot) and no footprints; the
        table plane stays (calibration, not memory)."""
        self.map = self.world.occupancy = HeightMap()
        self.footprint, self.partial, self.absorbed = {}, set(), set()
        self.ids, self._claimed, self._full_at = None, np.zeros(0, int), -np.inf

    def look_changed(self, frame, T, line, t0: float) -> tuple[bool, bool]:
        """Update the height map from ``frame``: (changed since the last frame, due for a full pass). A full pass also
        refits the table plane from the cells confirmed flat."""
        st = self.stride
        xyz = base_xyz(frame, T, st)
        pts = xyz.reshape(-1, 3)
        if self.plane is None:
            fit = fit_plane(pts)
            self.plane = np.zeros(3) if fit is None else fit
            if fit is not None:
                robot.TABLE_PLANE = self.plane  # the measured table every fingertip floor reads
        h = height(xyz, self.plane, line).ravel()
        ok = ~np.isnan(h)  # no reading or the arm: unknown, not a change
        changed = self.map.update(pts[ok, :2], h[ok], frame.depth_m[::st, ::st].ravel()[ok], frame.rgb[::st, ::st].reshape(-1, 3)[ok])
        changed = cv2.erode(changed.astype(np.uint8), np.ones((3, 3), np.uint8)).sum() >= MIN_CHANGED
        if changed:
            self.changed_at = time.time()  # Agent._stale: an object last seen before this may have moved
        full = t0 - self._full_at >= FULL_EVERY_S  # the catch-all for what neither height nor colour shows
        if full and self.ids is not None:
            flat = ok & (np.abs(np.nan_to_num(h, nan=1.0)) < 0.003)  # the plane from cells confirmed flat
            if (d := fit_plane(np.c_[pts[flat, :2], h[flat]])) is not None:
                self.plane = robot.TABLE_PLANE = self.plane + d
        if full:
            self._full_at = t0
        return bool(changed), full

    def step(self) -> list[str]:
        t0 = time.monotonic()
        frame = self.camera.read()
        T = self.T() if callable(self.T) else self.T
        line = arm_line(self.arm)
        changed, full = self.look_changed(frame, T, line, t0)
        # A miss only counts on a changed step: keep stepping until a missing object is gone or back (and a move
        # seen once until the next look confirms or drops it).
        if self.ids is not None and not changed and not full and not any(t.missed or t.jump is not None for t in self.world.objects()):
            self.skipped += 1
        else:
            self.merge(frame, T, *self.instances(frame, T, line))
        self._last = time.monotonic()
        self.seconds = self._last - t0
        return self.ids

    def merge(self, frame, T, segs: list[Segment], cells: list[np.ndarray], partial: list[bool], assign=None) -> None:
        """One frame's objects into the world model (``instances``' answer; ``assign``: ``WorldModel.observe``'s)."""
        self._claimed = np.unique(np.concatenate(cells)) if cells else np.zeros(0, int)
        before = set(self.world.tracks)
        claimed = _claimed(segs, frame)
        self.ids = self.world.observe(segs, source=f"{self.name}@{frame.timestamp:.2f}", frame=frame,
                                      hidden=lambda t: _hidden(t, frame, T, claimed) or self.unseen(t), absent=self.absent, T_base_cam=T, assign=assign,
                                      miss_limit=self.miss_limit)
        for k, c, s, p in zip(self.ids, cells, segs, partial):
            if self.world.tracks[k].located is s.located:  # observe took this view (not a partial one it kept out)
                self.footprint[k] = (c, s.located.position.copy())
            if p and k not in before:
                self.partial.add(k)
        live = {t.id for t in self.world.objects()}
        self.footprint = {k: v for k, v in self.footprint.items() if k in live}
        self.partial &= live
        self.absorbed = (self.absorbed & live) - set(self.ids)

    def instances(self, frame, T, line) -> tuple[list[Segment], list[np.ndarray], list[bool]]:
        """The objects in one frame: standing regions cut by seeds (known objects, YOLOE) plus flat YOLOE masks,
        as segments, each one's height-map cells, and whether its outline runs along unknown pixels."""
        H, W = frame.depth_m.shape
        xyz = base_xyz(frame, T)
        hmap = height(xyz, self.plane, line)
        with np.errstate(invalid="ignore"):
            off = (xyz[..., 0] < self.ws.min_x - 0.1) | (np.hypot(xyz[..., 0], xyz[..., 1]) > self.BENCH_R_M)
        hole = frame.depth_m <= 0
        unknown = hole | (np.isnan(hmap) & ~off)  # no reading, or the arm
        hmap[off] = np.nan  # off the bench
        self.noise = noise = table_noise(hmap)
        standing = above(hmap, frame.depth_m).astype(np.uint8)
        standing = cv2.morphologyEx(standing, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        # Depth holes beside a standing region join it (the sensor drops pixels at depth jumps: a spool's rim
        # would cut its top from its side), then take the label of the region next to them: masks stay whole.
        bridged = standing | (hole & (cv2.dilate(standing, np.ones((5, 5), np.uint8)) > 0))
        n, labels = cv2.connectedComponents(bridged.astype(np.uint8), connectivity=8)
        standing = standing.astype(bool)
        lab = labels.astype(np.uint16)
        for _ in range(GAP_FILL_PX):
            lab = np.where(hole & (lab == 0), cv2.dilate(lab, np.ones((3, 3), np.uint8)), lab)
        yolo = [(y, int((y & standing).sum())) for y in self.masks(frame.rgb)]
        # One connected YOLOE mask over most of two regions joins them: a thin tool (a screwdriver's shaft)
        # breaks up in depth where it runs low or the sensor drops its edges.
        total = np.bincount(lab[standing], minlength=n)
        for y, _ in yolo:
            inside = np.bincount(lab[y & standing], minlength=n)
            parts = [l for l in range(1, n) if total[l] and inside[l] >= SEED_SHARE * total[l]]
            if len(parts) >= 2 and cv2.connectedComponents(y.astype(np.uint8))[0] == 2:
                lab[np.isin(lab, parts[1:])] = parts[0]
        # Seeds from known objects still standing where they were (most of the seen footprint): one moved away
        # must not carve its old shape out of whatever lies there now. Smallest first: where footprints overlap
        # (one grew over a piece of it), the smaller keeps its cells.
        known = sorted(((t.id, c) for t in self.world.objects() if t.id != self.world.held
                        and len(c := self._cells(t, exact=True)) and self._still_there(c, t)), key=lambda e: len(e[1]))
        regions: list[np.ndarray] = []
        obstacles: list[tuple[tuple[slice, slice], np.ndarray]] = []  # standing regions that are no object
        solid = [(Y, ups) for Y, ups in yolo if ups >= FLAT_SHARE * Y.sum()]  # specks under a flat mask are no support
        g = GAP_FILL_PX
        for i, box in enumerate(find_objects(lab), start=1):
            if box is None:
                continue
            sl = np.s_[max(0, box[0].start - g) : box[0].stop + g, max(0, box[1].start - g) : box[1].stop + g]
            m = lab[sl] == i
            up = m & standing[sl]
            m2 = self._m2(frame.depth_m[sl][m], frame)
            # small: kept when a YOLOE mask is about it (most of the mask's standing part lies here, not a thin
            # tool's tip cut off from its body). Height alone does not do: slivers of a tall mug's rim, cut off by
            # depth holes, stand 8 cm tall too (clutter seed 2).
            about = any((Y[sl] & up).sum() >= SEED_SHARE * max(ups, 1) for Y, ups in solid)
            if m2 < MIN_OBJECT_M2 and not (m2 >= SMALL_OBJECT_M2 and about):
                continue
            # Obstacle, not object: what stands no higher than the table's own noise (real depth on black cloth: wrinkles
            # and sensor blobs up to ~15 mm, 2026-12-06) stays in the height map for planning but is no object, unless a
            # YOLOE mask is about it.
            if not about and _top(hmap[sl], up) < CLEAR_K * noise * (1 if m2 >= CLEAR_M2 else 2):
                obstacles.append((sl, m))
                continue
            cell = np.full(m.shape, -1)
            cell[up] = self.map.index(xyz[sl][up][:, :2])
            seeds: list[tuple[str | None, np.ndarray]] = []
            taken = np.zeros_like(m)
            for k, c in known:  # object permanence: a known object standing here seeds its own piece
                sd = up & np.isin(cell, c) & ~taken
                if sd.sum() >= self.min_area // 2:
                    seeds.append((k, sd))
                    taken |= sd
            for Y, ups in yolo:
                ys = Y[sl] & m
                if (ys & up).sum() >= max(self.min_area, SEED_SHARE * ups) and (ys & taken).sum() < 0.5 * ys.sum():
                    seeds.append((None, ys & ~taken))
            for piece in (self._split(frame.rgb[sl], hmap[sl], m, seeds, frame.depth_m[sl], frame) if len(seeds) >= 2 else [m]):
                full = np.zeros((H, W), bool)
                full[sl] = piece
                regions.append(full)
        taken = np.zeros((H, W), bool)
        for m in regions:
            taken |= m
        flat: list[np.ndarray | None] = []
        for y, ups in yolo:  # flat things depth cannot see: on the table, not on a standing region
            on = y & ~np.isnan(hmap)
            if ups < FLAT_SHARE * y.sum() and (y & taken).sum() < 0.2 * y.sum() and on.sum() >= self.min_area \
                    and np.median(np.abs(hmap[on])) < 0.01:
                flat.append(y & ~taken)
                taken |= y
        # A thin dark tool: depth sees only its thickest part (the pliers' joint: an obstacle above), YOLOE only its
        # coloured parts (the two handles). Flat masks that look alike and touch the same obstacle (within ``JOIN_M``) are one
        # object.
        for sl, o in obstacles:
            r = int(JOIN_M * frame.intrinsics.fx / np.median(frame.depth_m[sl][o & (frame.depth_m[sl] > 0)]))
            near = cv2.dilate(o.astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)).astype(bool)
            group = [j for j, y in enumerate(flat) if y is not None and (y[sl] & near).any()]
            if len(group) >= 2 and all(_similarity(appearance(frame.rgb, flat[j]), appearance(frame.rgb, flat[group[0]])) >= APPEARANCE_SAME
                                       for j in group[1:]):
                for j in group[1:]:
                    flat[group[0]] |= flat[j]
                    flat[j] = None
                flat[group[0]][sl] |= o
        regions += [y for y in flat if y is not None]
        segs, cells, partial = [], [], []
        k3 = np.ones((3, 3), np.uint8)
        for m in regions:
            if m.sum() < self.min_area:
                continue
            s = segment_of(frame, T, m)
            if s is not None and self.keep(s):
                xy = xyz[m][:, :2]
                c = self.map.index(xy)
                rim = cv2.dilate(m.astype(np.uint8), k3).astype(bool) & ~m
                segs.append(s)
                cells.append(np.unique(c[c >= 0]))
                partial.append(bool((rim & unknown).sum() >= PARTIAL_BORN * max(rim.sum(), 1)))
        return segs, cells, partial

    @staticmethod
    def _m2(d: np.ndarray, frame) -> float:
        """m² that depth readings ``d`` cover (holes count nothing)."""
        return float(np.sum(d * d) / (frame.intrinsics.fx * frame.intrinsics.fy))

    def _split(self, rgb: np.ndarray, hmap: np.ndarray, m: np.ndarray, seeds: list[tuple[str | None, np.ndarray]],
               depth: np.ndarray, frame) -> list[np.ndarray]:
        """One standing region holding several seeds (known objects' footprints, YOLOE masks): watershed on height
        (mm) from them, so the cut runs along the valley or step between them; then neighbouring pieces are
        joined unless they are two things: a valley, a step, a neck, else a colour difference; a piece below
        ``MIN_OBJECT_M2`` always joins. Two known objects stay two unless the smaller was born
        next to unknown pixels, looks the same and no valley separates them: then it was a piece (``absorbed``)."""
        img = np.clip(np.nan_to_num(hmap) * 1000, 0, 255).astype(np.uint8)
        markers = np.where(m, 0, 1).astype(np.int32)  # 1: outside the region
        for j, (_, sd) in enumerate(seeds):
            core = cv2.erode(sd.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
            markers[core if core.any() else sd] = j + 2
        cv2.watershed(cv2.merge([img, img, img]), markers)
        pieces = [(k, p) for j, (k, _) in enumerate(seeds) if (p := (markers == j + 2) & m).any()]
        k5 = np.ones((5, 5), np.uint8)
        while len(pieces) > 1:
            info = [(k, p, int(p.sum()), appearance(rgb, p), _top(hmap, p)) for k, p in pieces]
            for a, (ka, p, n, app, top) in sorted(enumerate(info), key=lambda e: e[1][2]):
                near = cv2.dilate(p.astype(np.uint8), k5).astype(bool)
                nb = [b for b in range(len(info)) if b != a and (near & info[b][1]).any()]
                b = max(nb, key=lambda b: info[b][2], default=None)
                if b is None:
                    continue
                kb, q, nq, appq, topq = info[b]
                band = (near & q) | (cv2.dilate(q.astype(np.uint8), k5).astype(bool) & p)
                bh = hmap[band]
                bh = float(np.median(bh[~np.isnan(bh)])) if (~np.isnan(bh)).any() else 0.0
                valley = bh <= min(top, topq) - VALLEY_M
                alike = _similarity(app, appq) >= APPEARANCE_SAME
                if self._m2(depth[p], frame) < MIN_OBJECT_M2:  # too small to be an object of its own (a label, a rim)
                    join = True
                    if ka is not None and kb is not None:
                        self.absorbed.add(ka)
                elif ka is not None and kb is not None:  # two known objects: only a piece born at unknown pixels joins
                    join = ka in self.partial and alike and not valley
                    if join:
                        self.absorbed.add(ka)
                else:  # a neck only between pieces of like size (two tapes), not a tool's tip against its body
                    neck = min(n, nq) >= 0.25 * max(n, nq) and band.sum() / 4 < NECK * np.sqrt(min(n, nq))  # band ~4 px across
                    join = alike and not (valley or neck or abs(top - topq) > STEP_M)
                if join:
                    pieces[b] = (kb if kb is not None else ka, q | p)
                    del pieces[a]
                    break
            else:
                return [p for _, p in pieces]
        return [m]  # one object after all: the whole region (watershed lines included)

    def _cells(self, t: Track, exact: bool = False) -> np.ndarray:
        """``t``'s footprint cells: as last seen here, or, put down elsewhere since, the outline the arm put it down
        with (``Located.footprint``: its known shape, a seed like a seen one); without either a 1 cm disc at its
        position, or nothing with ``exact`` (no seed from a guess)."""
        cells, at = self.footprint.get(t.id, (None, None))
        if cells is not None and np.linalg.norm(at[:2] - t.position[:2]) <= 0.01:
            return cells
        if t.located.footprint is not None:
            return self.map.cells(t.located.footprint)
        return np.zeros(0, int) if exact else self.map.disc(t.position, 0.01)

    def _still_there(self, cells: np.ndarray, t: Track) -> bool:
        """Most of ``t``'s seen footprint still stands, in its colours: a box laid where a tape was taken away is no
        reason to cut the tape's shape out of the box."""
        seen = cells[self.map.seen.ravel()[cells]]
        if len(seen) < 0.5 * len(cells):
            return True
        up = seen[self.map.standing(seen)]
        if len(up) < 0.5 * len(seen):
            return False
        col = self.map.colour[up]
        col = col[~np.isnan(col[:, 0])].astype(np.uint8)
        return len(col) < 5 or _similarity(appearance(col[None], np.ones((1, len(col)), bool)), t.appearance) >= APPEARANCE_SAME

    def unseen(self, t: Track) -> bool:
        """Most of ``t``'s footprint has no reading this frame (depth hole, the arm in front, out of view)."""
        cells = self._cells(t)
        return len(cells) == 0 or self.map.seen.ravel()[cells].mean() < 0.5

    def absent(self, t: Track) -> bool:
        """``t`` (missing from this frame's segments) has left: its footprint is seen and flat, or what still stands
        there belongs to other objects seen now (it was moved and partly lies where another one is now; a known
        object merged into a neighbour keeps its own piece through its seed, so it is not missing). Unseen, or
        standing with nobody else on it, keeps it. A piece folded into its neighbour (``_split``) has gone; a flat
        object (only YOLOE sees it) counts as missing whenever its footprint is in view."""
        if t.id in self.absorbed:
            return True
        if self.unseen(t):
            return False
        cells = self._cells(t)
        cells = cells[self.map.seen.ravel()[cells]]
        # What stands there now no higher than the table's noise is an obstacle at most (a cloth wrinkle), no object
        if t.located.top_z < 2 * ELEVATED_M or _top(self.map.height.ravel(), cells) < CLEAR_K * self.noise:
            return True
        free = self.map.standing(cells) & ~np.isin(cells, self._claimed)
        return float(free.mean()) < GONE_STANDING


def table_noise(hmap: np.ndarray) -> float:
    """Depth-noise sigma (m) of the table in this frame, from the spread below its median height (objects only stand
    above it): the sim's ~1 mm, real depth on black cloth ~6 mm."""
    h = hmap[np.abs(np.nan_to_num(hmap, nan=1.0)) < 0.02]
    return float(np.median(h) - np.percentile(h, 16)) if len(h) >= 500 else 0.0


def _top(hmap: np.ndarray, m: np.ndarray) -> float:
    h = hmap[m]
    h = h[~np.isnan(h)]
    return float(np.percentile(h, 80)) if len(h) else 0.0
