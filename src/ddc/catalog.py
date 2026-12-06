"""预定义物品清单（``DDC_FAST=catalog``）：清单定「桌上有什么」，识别只回答「清单里各自在哪 / 在不在」。

Why: geometry guessing objects bottom-up from depth ("what stands above the table is a thing") cannot tell a cloth
wrinkle, a cable or a drawer front from a tool, and assumes a flat table seen from above (side views: boxes
everywhere). Whether something *is* a thing is semantic; the catalog answers it once, by hand.

- ``load``: the catalog file (``calib/catalog.json``); ``for_scene``: the sim's, the same entries from its scene objects.
- ``find``: one vision-LLM call "where is each of these in the image, which are absent" -> boxes per entry.
- ``pixels`` / ``lift``: box (or YOLOE mask) + aligned depth + extrinsics -> base-frame ``Located``, any view (see ``lift``).
- ``CatalogFastPerception``: the fast layer. The height map (occupancy: avoiding, free space, what changed) stays; a
  change starts one catalog call in the background and its answer becomes the world model's objects, named from the
  catalog (no 等命名). Big new bumps no entry claims are reported as 未登记, never objects.
Sizes come from the catalog; depth only places and orients the object.
Real frames 2026-12-06 (top views on the black cloth, side views of the cabinet): 8/8 and 7/7 catalog items found
with qwen4-max in 4-9 s; the geometry layer gave 9 unnamed regions per frame, 1-3 of them cables / boards glued
together, and boxes everywhere on side views.
"""

from __future__ import annotations

import contextvars
import json
import logging
import re
import threading
import time
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import label

from . import robot
from .geometry import transform_points
from .geomperception import GeometryFastPerception
from .interfaces import RGBDFrame
from .occupancy import CELL_M, X_RANGE, Y_RANGE, arm_line, base_xyz
from .perception import Detection, Located, locate
from .vlm import VLMError, downscale
from .world import Segment, appearance, box_mask, crop, footprint_xy, memory_on, segment_of

log = logging.getLogger(__name__)

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "calib" / "catalog.json"


@dataclass(frozen=True)
class Entry:
    id: str
    name: str  # Chinese name the Agent and the user use
    prompt: str  # English words for YOLOE
    look: str  # appearance for the vision LLM
    size_m: tuple[float, float, float]  # length, width, height
    aliases: tuple[str, ...] = ()
    graspable: bool = True
    container: bool = False
    fixture: bool = False  # only avoided (in the height map), never picked
    count: int = 1  # how many of it can be on the bench: one object per entry unless the file says more


def load(path: str | Path = DEFAULT_PATH) -> list[Entry]:
    items = json.loads(Path(path).read_text())["items"]
    out, seen = [], set()
    for it in items:
        e = Entry(str(it["id"]), str(it["name"]), str(it.get("prompt") or it["id"].replace("_", " ")), str(it.get("look", "")),
                  tuple(float(v) for v in it["size_m"]), tuple(it.get("aliases", ())), bool(it.get("graspable", True)),
                  bool(it.get("container", False)), bool(it.get("fixture", False)), int(it.get("count", 1)))
        if e.id in seen or len(e.size_m) != 3 or min(e.size_m) <= 0 or e.count < 1:
            raise ValueError(f"catalog entry {e.id!r}: duplicate id, bad size_m {e.size_m} or count {e.count}")
        if e.fixture and e.graspable:
            raise ValueError(f"catalog entry {e.id!r}: a fixture cannot be graspable")
        seen.add(e.id)
        out.append(e)
    return out


# Sim objects without a real catalog entry of the same id: (Chinese name, look). shortcut: a hand list of the sim's
# scenes; an id missing here is named by its English words (the resolver still matches Chinese requests to it).
SIM_NAMES = {
    "red_tape": ("红胶带", "roll of red tape, a ring with a hole"), "green_tape": ("绿胶带", "roll of green tape, a ring"),
    "phillips_screwdriver": ("十字螺丝刀", "screwdriver with a plastic handle and a metal shaft"),
    "flat_screwdriver": ("一字螺丝刀", "flat-head screwdriver"), "perfboard": ("洞洞板", "flat circuit perfboard with holes"),
    "red_block": ("红色方块", "small red cube"), "blue_cylinder": ("蓝色圆柱", "small blue cylinder"),
    "green_block": ("绿色方块", "small green block"), "yellow_block": ("黄色方块", "small yellow block"),
    "marker": ("记号笔", "marker pen"), "mug": ("杯子", "mug"), "apple": ("苹果", "apple"), "banana": ("香蕉", "banana"),
    "mouse": ("鼠标", "computer mouse"), "notebook": ("笔记本", "notebook"), "usb_cable": ("数据线", "USB cable"),
    "usb_stick": ("U盘", "USB stick"), "rubiks_cube": ("魔方", "Rubik's cube"), "adjustable_wrench": ("扳手", "adjustable wrench"),
    "medium_clamp": ("夹子", "clamp"), "pencil_case": ("笔袋", "pencil case"), "sugar_box": ("糖盒", "sugar box"),
    "gelatin_box": ("小纸盒", "small gelatin box"), "potted_meat_can": ("罐头", "small can"),
}


def for_scene(objects: list[tuple[str, tuple[float, float, float]]], base: list[Entry] | None = None) -> list[Entry]:
    """The sim's catalog: one entry per scene object ((id, (length, width, height) m)); names, looks and flags from the real
    catalog entry of the same id, else ``SIM_NAMES``; sizes from the scene. Graspable: the sim has no fixtures."""
    real = {e.id: e for e in (load() if base is None and DEFAULT_PATH.exists() else base or [])}
    out = []
    for k, size in objects:
        size = tuple(float(v) for v in size)
        if k in real:
            out.append(replace(real[k], size_m=size, graspable=True, fixture=False))
        else:
            name, look = SIM_NAMES.get(k, (k.replace("_", " "), k.replace("_", " ")))
            out.append(Entry(k, name, k.replace("_", " "), look, size))
    return out


PROMPT = """You are the eyes of a robot arm on a workbench. The image is {w}x{h}. These are the only things that can be on the
bench (id: what it looks like):
{items}
For each catalog item, find it in the image. Several of the same kind (two rolls of tape) are separate entries with the same id.
Anything not in the list is ignored (people, hands, cables, the robot's own gripper, the desk, background). If an item is not
visible, list its id under "absent". Do not guess: an item you are unsure about is absent.
Output JSON only, no prose:
{{"found": [{{"id": "<catalog id>", "bbox_2d": [x1, y1, x2, y2]}}], "absent": ["<catalog id>", ...]}}
Coordinates are integers normalised to 0-1000 on both axes (0,0 top-left, 1000,1000 bottom-right)."""


def prompt(entries: list[Entry], w: int, h: int) -> str:
    return PROMPT.format(w=w, h=h, items="\n".join(f"- {e.id}: {e.name}; {e.look}" for e in entries))


def parse(text: str, entries: list[Entry], W: int, H: int) -> tuple[list[tuple[str, tuple[int, int, int, int]]], set[str]]:
    """The model's answer -> ([(entry id, pixel box in a W x H image)], absent ids). Unknown ids, malformed or
    degenerate boxes are dropped; an id both found and absent counts as found."""
    m = re.search(r"\{.*\}", text, re.S)
    try:
        ans = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        ans = {}
    ids = {e.id for e in entries}
    found = []
    for it in ans.get("found", []) if isinstance(ans, dict) and isinstance(ans.get("found"), list) else []:
        try:
            k = str(it["id"])
            x1, y1, x2, y2 = (min(max(float(v), 0.0), 1000.0) for v in it["bbox_2d"])
        except (KeyError, TypeError, ValueError):
            continue
        x1, x2 = sorted((x1 * W / 1000, x2 * W / 1000))
        y1, y2 = sorted((y1 * H / 1000, y2 * H / 1000))
        if k in ids and x2 - x1 >= 2 and y2 - y1 >= 2:
            found.append((k, (int(x1), int(y1), int(np.ceil(x2)), int(np.ceil(y2)))))
    absent = {str(k) for k in ans.get("absent", [])} if isinstance(ans, dict) and isinstance(ans.get("absent"), list) else set()
    return found, (absent & ids) - {k for k, _ in found}


OWN_FINGERS_M = 0.12  # nearer readings are the gripper's own fingers in the wrist camera (real: 6-7 cm), never an object
BAND_PX = 8  # the band around a box that is taken as its background
CLEAR_M = 0.006  # nearer than the background by this much (real depth on black cloth: sigma ~6 mm) ...
CLEAR_SIGMA = 2.5  # ... or this many times the band's own spread, whichever is larger


def find(vlm, rgb: np.ndarray, entries: list[Entry], max_width: int = 848, think: bool = False):
    """One vision-LLM call (``vlm``: a ``VLMDetector``, its ``_ask``) -> ``parse``'s answer for ``rgb``'s pixel grid,
    one box per object (a second box of the same id over the first is the same object). Without thinking: real frames
    2026-12-06, the same items and boxes in 4-9 s instead of 15-35 s."""
    H, W = rgb.shape[:2]
    small = downscale(rgb, max_width)
    text = vlm._ask(small, prompt(entries, small.shape[1], small.shape[0]), body_extra=None if think else {"enable_thinking": False})
    found, absent = parse(text, entries, W, H)
    out: list[tuple[str, tuple[int, int, int, int]]] = []
    for k, box in found:
        if not any(j == k and _box_iou(box, b) > 0.5 for j, b in out):
            out.append((k, box))
    return out, absent


# Wrappers a spoken target comes in (「把那个焊锡丝拿过来」 -> 那个焊锡丝): stripped before the whole-name match.
_WRAP = re.compile(r"^(?:把|那个|这个|那|这)+|(?:一下)$")


def named(query: str, entries: list[Entry]) -> set[str]:
    """Ids of the pickable entries ``query`` names as a whole (name or alias); containers and fixtures never (a box or a
    drawer query keeps its old path). Ambiguous aliases (钳子) name every entry that has them."""
    q = _WRAP.sub("", query.strip(" \t。，,.!！?？\"'“”「」")).strip()
    return {e.id for e in entries if not (e.container or e.fixture) and q in (e.name, *e.aliases)} if q else set()


def ground(vlm, rgb: np.ndarray, query: str, entries: list[Entry] | None = None) -> list[Detection] | None:
    """The teammate's detectors with our catalog (board 12-07 02:47: his open-vocabulary 焊锡丝 boxed the black pen, our
    catalog call found the spool): None when ``query`` names no catalog item (his path as before), else one ``find`` call
    and the boxes of the named entries, [] when absent."""
    entries = load() if entries is None else entries
    ids = named(query, entries)
    if not ids:
        return None
    found, _ = find(vlm, rgb, entries)
    names = {e.id: e.name for e in entries}
    return [Detection(names[k], box, CONFIDENCE, None) for k, box in found if k in ids]


def merge_views(cands: list[tuple]) -> list[tuple]:
    """Multi-view snapshot: ``cands`` (segment, cells, entry, off-centre, note) from every view, deduped: sightings of one
    entry within ``MERGE_M`` are one object, the most confident kept, ties the one nearest its image's centre. Instances of an
    entry farther apart stay apart. Best first, so ``_assign``'s count keeps the best ones."""
    out: list[tuple] = []
    for c in sorted(cands, key=lambda c: (-c[0].confidence, c[3])):
        if not any(o[2].id == c[2].id and np.linalg.norm(o[0].located.position[:2] - c[0].located.position[:2]) < MERGE_M for o in out):
            out.append(c)
    return out


def same_spot(cands: list[tuple], m: float) -> tuple[list[tuple], list[list[str]]]:
    """Different entries within ``m`` (base xy) in one look are one object (real 12-07 04:13: 卷尺 and 焊锡膏 at one spot, a new
    solder spool): the most confident kept (ties: nearest its image's centre, then reported first), the others' names as
    its alternatives. ``cands`` as ``merge_views``'; returns the kept ones and each one's alternatives. Base xy, not 3D: the
    top is lifted to each entry's own height."""
    out: list[tuple] = []
    also: list[list[str]] = []
    for c in sorted(cands, key=lambda c: (-c[0].confidence, c[3])):
        o = next((i for i, o in enumerate(out) if o[2].id != c[2].id
                  and np.linalg.norm(o[0].located.position[:2] - c[0].located.position[:2]) < m), None)
        if o is None:
            out.append(c)
            also.append([])
        else:
            log.info("catalog %s: same spot as %s, kept as its alternative", c[4], out[o][4])
            if c[2].name not in also[o]:
                also[o].append(c[2].name)
    return out, also


def _box_iou(a, b) -> float:
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    return inter / max(1, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def pixels(frame: RGBDFrame, bbox, mask: np.ndarray | None = None) -> np.ndarray | None:
    """The object's pixels in ``bbox`` with a depth reading, or None when fewer than 20 have one (clear plastic, black at a
    grazing angle). ``mask`` (YOLOE's) when it has one, else those standing nearer than what surrounds the box: a depth plane
    fitted (in pixel coordinates) to a band around the box is the local background, whatever the view (top-down table, a
    side view of the cabinet front), so no table plane is needed. A flat object (a card: nothing clears the background
    noise) is the whole box."""
    H, W = frame.depth_m.shape
    x0, y0, x1, y1 = max(0, int(bbox[0])), max(0, int(bbox[1])), min(W, int(bbox[2])), min(H, int(bbox[3]))
    d = np.where(frame.depth_m < OWN_FINGERS_M, 0.0, frame.depth_m)  # the wrist camera sees its own fingertips at 6-7 cm
    region = np.zeros((H, W), bool)
    region[y0:y1, x0:x1] = True
    if mask is not None and (mask & region & (d > 0)).sum() >= 20:
        return mask & region & (d > 0)
    fg = region & (d > 0) & _above_background(d, (x0, y0, x1, y1))
    if fg.sum() < 0.1 * (region & (d > 0)).sum():  # flat: depth cannot tell it from what it lies on
        fg = region & (d > 0)
    return fg if fg.sum() >= 20 else None


def lift(frame: RGBDFrame, T_base_cam: np.ndarray, bbox, entry: Entry, mask: np.ndarray | None = None,
         table_z: float = 0.0) -> Located | None:
    """Base-frame ``Located`` of ``entry`` seen in ``bbox``: from its ``pixels`` (``locate``: position and orientation),
    else (no depth there) where the box centre's ray meets the plane ``table_z`` + half the entry's height."""
    fg = pixels(frame, bbox, mask)
    if fg is not None and (loc := locate(Detection(entry.id, tuple(bbox), 1.0, fg), frame, T_base_cam)) is not None:
        return loc
    k = frame.intrinsics
    x0, y0, x1, y1 = bbox
    ray = T_base_cam[:3, :3] @ np.array([((x0 + x1) / 2 - k.cx) / k.fx, ((y0 + y1) / 2 - k.cy) / k.fy, 1.0])
    o, z = T_base_cam[:3, 3], table_z + entry.size_m[2] / 2
    if abs(ray[2]) < 1e-6 or (s := (z - o[2]) / ray[2]) <= 0:
        return None
    p = o + s * ray
    top = table_z + entry.size_m[2]
    return Located(np.array([p[0], p[1], top]), top, 0, entry.size_m[0], entry.size_m[1], 0.0, None, None)


def _above_background(d: np.ndarray, box) -> np.ndarray:
    """Pixels nearer than the box's surroundings: a plane depth = a u + b v + c through the valid readings of a band
    around the box (refitted once on the readings within 1 cm, so a neighbour cut by the band does not tilt it)."""
    H, W = d.shape
    x0, y0, x1, y1 = box
    X0, Y0, X1, Y1 = max(0, x0 - BAND_PX), max(0, y0 - BAND_PX), min(W, x1 + BAND_PX), min(H, y1 + BAND_PX)
    band = np.zeros((H, W), bool)
    band[Y0:Y1, X0:X1] = True
    band[y0:y1, x0:x1] = False
    band &= d > 0
    if band.sum() < 20:
        return np.zeros((H, W), bool)
    vs, us = np.nonzero(band)
    A, z = np.c_[us, vs, np.ones(len(us))], d[vs, us]
    keep = np.ones(len(z), bool)
    for _ in range(2):
        coef = np.linalg.lstsq(A[keep], z[keep], rcond=None)[0]
        r = z - A @ coef
        keep = np.abs(r - np.median(r)) < 0.01
        if keep.sum() < 10:
            return np.zeros((H, W), bool)
    spread = float(np.median(np.abs(r[keep] - np.median(r[keep])))) * 1.4826
    vv, uu = np.mgrid[y0:y1, x0:x1]
    out = np.zeros((H, W), bool)
    out[y0:y1, x0:x1] = (coef[0] * uu + coef[1] * vv + coef[2]) - d[y0:y1, x0:x1] > max(CLEAR_M, CLEAR_SIGMA * spread)
    return out


CONFIDENCE = 0.9  # a catalog item the vision LLM placed is named: no 等命名, no pick confirmation
REFRESH_EVERY_S = 60.0  # a catalog call at least this often while the fast layer steps, changed or not
REID_M = 0.05  # the close-up's catalog fallback takes a box this near the object's last place (and a sighting of an
# entry with room for more is the known one within this distance)
VIEW_M, VIEW_DEG = 0.03, 10.0  # the camera moved this far / turned this much since the last call: a new view, call again
SETTLE_S = 20.0  # look waits at most this long for a catalog call when the world is empty or the item is missing
UNREG_TOP_M = 0.03  # 未登记: standing this high (black cloth wrinkles reach ~2 cm) ...
UNREG_M2 = 30e-4  # ... over this much area (a cable is narrower) ...
UNREG_SAME_M = 0.03  # ... at the same spot in two catalog calls in a row, with no catalog item on it
SAME_SPOT_M = 0.02  # DDC_PROFILE=xsl: different entries this near (base xy) in one look are one object (same_spot)
MERGE_M = 0.04  # multi-view snapshot: sightings of one entry this near (base xy) in different views are one object
MISSES = 2  # catalog calls in a row that cover an object's spot and do not report it: it is gone (one is VLM flakiness)


class CatalogFastPerception(GeometryFastPerception):
    """``DDC_FAST=catalog``: objects are the catalog's (``entries``), found by ``vlm`` in the background.

    ``step`` only updates the height map (fast; the planners' occupancy) and, when it changed, the camera moved
    (``VIEW_M`` / ``VIEW_DEG``) or every ``REFRESH_EVERY_S``, starts a catalog call on that frame unless one is in flight (then one more follows on the next
    step). The answer goes into the world model when it arrives: each object named from its entry once; a later call
    calling the same object (by place and look, the world model's matching) something else does not rename it (two amber
    tapes: the model's colour word flips between calls). Identity is the entry: an entry has at most ``count`` objects, a
    sighting of one at its count is the known one wherever it lands (a wrist camera seen from another pose lifts it
    elsewhere), never a second object (real 2026-12-06: two 白盒子, 键帽块 and 白色卡片 after the arm moved). An object
    the call does not report although its spot is in view (``unseen``) is missing; ``MISSES`` such calls in a row and it is
    gone (real 2026-12-06 run 20261206-203556: a 白色卡片 seen once stayed for minutes and "压着" the free 斜口钳 next to it). ``settle`` waits for the call in flight (look: empty world, or
    the item asked for missing). YOLOE (``detector``) masks the found boxes when one fits, and serves the close-up."""

    _multi = False  # a multi-view call in flight (refresh_views): it covers the frames steps take meanwhile
    same_spot_m: float | None = None  # DDC_PROFILE=xsl sets SAME_SPOT_M: one object per spot (same_spot)

    def __init__(self, world, camera, detector, T_base_cam, arm, workspace, vlm=None, entries=(), **kw):
        super().__init__(world, camera, detector, T_base_cam, arm, workspace, **kw)
        self.name = "catalog"
        self.vlm, self.entries = vlm, list(entries)
        self._by_id = {e.id: e for e in self.entries}
        self._mx = threading.RLock()  # the height map and the merge: step() and the catalog thread
        self._yolo = threading.Lock()  # one YOLOE run at a time (the catalog thread, the close-up)
        self._job: threading.Thread | None = None
        self._again = False
        self._refresh_at = -np.inf
        self._view: np.ndarray | None = None  # T_base_cam of the last call's frame
        self.latest: tuple | None = None  # (frame, T_base_cam) of the last step
        self.done = threading.Condition()
        self.calls = 0  # finished catalog calls
        self.vlm_seconds = 0.0
        self.unregistered: list[dict] = []  # 未登记 bumps reported: {"position_m", "size_cm"}
        self._bumps: list[np.ndarray] = []  # last call's candidates (base xy)
        self.miss_limit = MISSES if memory_on() else 1  # snapshot mode: what this call does not report is not there
        self.snap_at = -np.inf  # time.time() of the last snapshot (forget): a call on a frame from before it is dropped
        self.merged = 0  # catalog calls whose answer went into the world model
        self._seen: tuple | None = None  # (frame, T_base_cam) of the call being merged
        self._dropped: set[str] = set()  # entries that call reported but whose box was dropped on the way
        self.paused = False  # the arm is lent (Agent._quiet): no call starts, one in flight is dropped
        self._paused_at = -np.inf  # time.time() of the last pause: a frame taken before it shows the bench before the lend

    @property
    def refreshing(self) -> bool:
        return self._job is not None and self._job.is_alive()

    def step(self) -> list[str]:
        t0 = time.monotonic()
        frame = self.camera.read()
        T = self.T() if callable(self.T) else self.T
        self.latest = (frame, T)  # this step's frame: the objects come later (the call), the height map from this one now
        with self._mx:
            changed, _ = self.look_changed(frame, T, arm_line(self.arm), t0)
        if changed or self._again or t0 - self._refresh_at >= REFRESH_EVERY_S or self._moved(T):
            self.refresh(frame, T)
        else:
            self.skipped += 1
        self._last = time.monotonic()
        self.seconds = self._last - t0
        return self.ids if self.ids is not None else []

    def pause(self) -> None:
        self.paused, self._paused_at = True, time.time()

    def resume(self) -> None:
        self.paused = False

    def refresh(self, frame, T) -> None:
        """A catalog call on ``frame`` in the background; one in flight already (or paused): one more on the next step."""
        if self.refreshing or self.paused:
            self._again = self._again or not self._multi
            return
        self._again, self._refresh_at, self._view = False, time.monotonic(), np.array(T, float)
        self._job = threading.Thread(target=self._run, args=(frame, T, time.time()), name="catalog", daemon=True)
        self._job.start()

    def _moved(self, T) -> bool:
        """The camera (on the wrist) moved ``VIEW_M`` or turned ``VIEW_DEG`` since the last call's frame."""
        if self._view is None:
            return False
        c = (np.trace(self._view[:3, :3].T @ T[:3, :3]) - 1) / 2
        return float(np.linalg.norm(T[:3, 3] - self._view[:3, 3])) > VIEW_M or np.degrees(np.arccos(np.clip(c, -1, 1))) > VIEW_DEG

    def settle(self, timeout: float = SETTLE_S) -> bool:
        """Wait for a catalog call that goes into the world model: the one in flight, else a new one on a fresh frame; one
        dropped (a frame from before a snapshot, or a pick during it) is followed by a new one. True if one went in."""
        end, n = time.monotonic() + timeout, self.merged
        while (left := end - time.monotonic()) > 0:
            c = self.calls
            if not self.refreshing:
                self._again = True
                self.step()
            with self.done:
                if not self.done.wait_for(lambda: self.calls > c, left):
                    return False
            if self.merged > n:
                return True
            if not self._again:  # failed (the model is down): asking again now will not help
                return False
        return False

    def forget(self) -> None:
        """Snapshot: the height map afresh, a new call on the next step, and a call in flight on an older frame dropped.
        The last call's bump candidates stay (a 未登记 needs two calls in a row); what was reported goes."""
        super().forget()
        self.snap_at, self._again, self.unregistered = time.time(), True, []

    def masks(self, rgb: np.ndarray, max_share: float | None = None) -> list[np.ndarray]:
        with self._yolo:
            return super().masks(rgb, max_share)

    def reidentify(self, frame, T, t) -> Segment | None:
        """The close-up's fallback when YOLOE's masks miss ``t``: one catalog call for its entry only; the box whose depth
        layer lies within ``REID_M`` of where ``t`` was, nearest first."""
        e = self._by_id.get(t.category)
        if e is None or self.vlm is None:
            return None
        try:
            found, _ = find(self.vlm, frame.rgb, [e])
        except VLMError:
            log.exception("close-up catalog call failed")
            return None
        segs = [s for _, box in found if (fg := pixels(frame, box)) is not None
                and (s := segment_of(frame, T, fg, bbox=box, with_crop=False)) is not None
                and np.linalg.norm(s.located.position[:2] - t.position[:2]) < REID_M]
        return min(segs, key=lambda s: float(np.linalg.norm(s.located.position[:2] - t.position[:2])), default=None)

    def _run(self, frame, T, taken: float) -> None:
        t0 = time.monotonic()
        try:
            found, _ = find(self.vlm, frame.rgb, self.entries)
            self.vlm_seconds = time.monotonic() - t0
            if self._paused_at >= taken:  # lent since this frame: no YOLOE / merge CPU now, and its bench is stale
                self._again = True
                return
            segs, cells, ents = self.instances_of(frame, T, found)
            also = None
            if self.same_spot_m:
                kept, also = same_spot(list(zip(segs, cells, ents, [0.0] * len(segs), self.notes)), self.same_spot_m)
                segs, cells, ents, _, self.notes = (list(v) for v in zip(*kept)) if kept else ([], [], [], [], [])
            self._commit(frame, T, taken, segs, cells, ents, Counter(k for k, _ in found), also)
        except VLMError:
            log.exception("catalog call failed")
        except Exception:  # noqa: BLE001 - a background thread must not die silently
            log.exception("catalog refresh failed")
        finally:
            with self.done:
                self.calls += 1
                self.done.notify_all()

    def start_view(self, name: str) -> dict:
        """Multi-view snapshot: the camera's frame now (with its own T_base_cam) goes to the catalog in the background at
        once, so the arm can move on; ``refresh_views`` merges the views."""
        frame = self.camera.read()
        v = {"name": name, "frame": frame, "T": np.array(self.T() if callable(self.T) else self.T, float), "taken": time.time()}
        t0 = time.monotonic()

        def ask():
            try:
                v["found"], _ = find(self.vlm, frame.rgb, self.entries)
            except Exception:  # noqa: BLE001 - one view's failed call: the others still count
                log.exception("catalog call failed (view %s)", name)
            v["vlm_s"] = round(time.monotonic() - t0, 3)

        v["job"] = threading.Thread(target=ask, name=f"catalog-{name}", daemon=True)
        v["job"].start()
        return v

    def refresh_views(self, views: list[dict], done=None) -> None:
        """The ``start_view`` calls joined and merged in the background as one catalog call (``settle`` waits for it like any
        other; the world frame is the first view's). ``done(info)`` gets per-view seconds and counts."""
        self._multi, self._again, self._refresh_at, self._view = True, False, time.monotonic(), views[0]["T"]
        self._job = threading.Thread(target=contextvars.copy_context().run, args=(self._run_views, views, done), name="catalog", daemon=True)
        self._job.start()

    def _run_views(self, views: list[dict], done) -> None:
        t0 = time.monotonic()
        try:
            for v in views:
                v["job"].join()
            self.vlm_seconds = time.monotonic() - t0
            frame, T, taken = views[0]["frame"], views[0]["T"], views[0]["taken"]
            if self._paused_at >= taken:
                self._again = True
                return
            cands, n_found = [], Counter()
            for i, v in enumerate(views):
                found = v.get("found", [])
                n_found.update(k for k, _ in found)
                segs, cells, ents = self.instances_of(v["frame"], v["T"], found)
                H, W = v["frame"].depth_m.shape
                v["kept"] = len(segs)
                for s, c, e, n in zip(segs, cells, ents, self.notes):
                    off = float(np.hypot((s.bbox[0] + s.bbox[2]) / (2 * W) - 0.5, (s.bbox[1] + s.bbox[3]) / (2 * H) - 0.5))
                    if i:  # its pixels are another image's, not the world frame's: no outline there
                        s = replace(s, mask=None)
                    cands.append((s, c, e, off, f"{v['name']}: {n}"))
            merged = merge_views(cands)
            also = None
            if self.same_spot_m:
                merged, also = same_spot(merged, self.same_spot_m)
            self.notes = [c[4] for c in merged]
            if done is not None:
                done({"views": {v["name"]: {"vlm_s": v.get("vlm_s"), "ok": "found" in v, "found": len(v.get("found", [])),
                                            "kept": v["kept"]} for v in views},
                      "sightings": len(cands), "merged": len(merged), "seconds": round(time.monotonic() - t0, 3)})
            self._commit(frame, T, taken, [c[0] for c in merged], [c[1] for c in merged], [c[2] for c in merged], n_found, also)
        except Exception:  # noqa: BLE001 - a background thread must not die silently
            log.exception("catalog multi-view refresh failed")
        finally:
            self._multi = False
            with self.done:
                self.calls += 1
                self.done.notify_all()

    def _commit(self, frame, T, taken: float, segs, cells, ents, n_found: Counter, also=None) -> None:
        """One call's objects (``instances_of``'s, ``self.notes``) into the world model, unless the bench changed since ``taken``.
        ``also``: per object, other entries' names seen at its spot (``same_spot``), its ``also_maybe``."""
        also = also or [[] for _ in segs]
        n_kept = Counter(e.id for e in ents)
        with self._mx:
            # The arm picked or put something down while the model looked: the frame shows the old bench (a picked
            # object would come back as a ghost where it lay). Drop it; the next step looks again.
            if any(e["t"] >= taken and e["kind"] in ("held", "placed") for e in list(self.world.events)) or taken < self.snap_at:
                self._again = True  # a frame from before the last snapshot is the bench as it was, not as it is
                return
            self._dedupe()
            assign, keep = self._assign(segs, ents)
            for n, a, k in zip(self.notes, assign, keep):
                if not k:
                    log.info("catalog %s: dropped at assign (no room under its count%s)", n, ", the one in the hand" if a else "")
            notes = [n for n, k in zip(self.notes, keep) if k]
            segs, cells, ents, assign, also = ([x for x, k in zip(v, keep) if k] for v in (segs, cells, ents, assign, also))
            before = {k: (t.name, t.category, t.attributes) for k, t in self.world.tracks.items() if t.category}
            present = {k for k, t in self.world.tracks.items() if t.present}
            self._seen, self._dropped = (frame, T), {k for k in n_found if n_found[k] > n_kept[k]}
            self.merge(frame, T, segs, cells, [False] * len(segs), assign)
            for k in present - set(self.ids):
                t = self.world.tracks[k]
                if not t.present:
                    log.info("catalog %s (%s) at %s: gone, not reported by %d calls in a row that saw its spot", k, t.name,
                             np.round(t.position, 3).tolist(), self.miss_limit)
                elif t.missed:
                    log.info("catalog %s (%s): not reported though its spot is in view (%d/%d)", k, t.name, t.missed, self.miss_limit)
            with self.world.changed:
                for k, e, a in zip(self.ids, ents, also):
                    t = self.world.tracks[k]
                    t.last_seen = taken  # seen in this frame, not when the model answered: a change since then is newer (Agent._stale)
                    if k in before:  # named once: the object keeps its name and entry
                        t.name, t.category, t.attributes = before[k]
                    else:
                        t.category = e.id
                        t.attributes = {**t.attributes, "aliases": list(e.aliases), "graspable": e.graspable,
                                        **({"fixture": True} if e.fixture else {}), **({"container": True} if e.container else {})}
                    if a:
                        t.attributes = {**t.attributes, "also_maybe": a}
            for n, k, a in zip(notes, self.ids, assign):
                log.info("catalog %s: kept -> %s%s", n, k, " (assigned by entry)" if a else "")
            self._unregistered(cells)
            self.merged += 1

    def unseen(self, t) -> bool:
        """This call's frame says nothing about ``t``: under half of its footprint (at its top) projects into the frame
        onto a depth reading no nearer than it (out of view, a depth hole, the arm or the fingers in front)."""
        frame, T = self._seen
        xy = footprint_xy(t)
        p = transform_points(np.linalg.inv(T), np.c_[xy, np.full(len(xy), t.located.top_z)])
        H, W = frame.depth_m.shape
        front = p[:, 2] > 0
        uv = np.full((len(p), 2), -1)
        uv[front] = np.round(frame.intrinsics.project(p[front])).astype(int).reshape(-1, 2)
        ok = (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
        d = np.zeros(len(p))
        d[ok] = frame.depth_m[uv[ok, 1], uv[ok, 0]]
        return float(((d > OWN_FINGERS_M) & (d > p[:, 2] - 0.02)).mean()) < 0.5

    def absent(self, t) -> bool:
        """``t`` was not reported by this call (its spot in view: ``unseen``): a miss. Not when the model reported its
        entry and the box was dropped on the way (no depth, in the hand): the model saw it."""
        return t.category not in self._dropped

    def _assign(self, segs: list[Segment], ents: list[Entry]) -> tuple[list[str | None], list[bool]]:
        """Identity by entry: which known object each sighting is (None: a new one or the world model's place matching),
        and which to keep. An entry's sightings take its known objects within ``REID_M`` first (nearest first); the
        rest fill the room left under its ``count``, then take the remaining known ones (nearest), then are dropped.
        A sighting given the object in the hand is dropped (it is not on the bench)."""
        assign: list[str | None] = [None] * len(segs)
        keep = [True] * len(segs)
        for e in {e.id: e for e in ents}.values():
            mine = [i for i, x in enumerate(ents) if x.id == e.id]
            have = [t for t in self.world.tracks.values() if t.category == e.id]
            dist = lambda i, t: float(np.linalg.norm(t.position - segs[i].located.position))
            used: set[str] = set()
            for d, i, k in sorted((dist(i, t), i, t.id) for i in mine for t in have):
                if d <= REID_M and assign[i] is None and k not in used:
                    assign[i] = k
                    used.add(k)
            rest = [i for i in mine if assign[i] is None]
            for i in rest[max(0, e.count - len(have)):]:
                t = min((t for t in have if t.id not in used), key=lambda t: dist(i, t), default=None)
                if t is None:
                    keep[i] = False
                else:
                    assign[i] = t.id
                    used.add(t.id)
            for i in mine:
                keep[i] = keep[i] and (assign[i] is None or assign[i] != self.world.held)
        return assign, keep

    def _dedupe(self) -> None:
        """More objects of an entry than its ``count`` (a world from before identity by entry): keep the one in the hand,
        then present ones, most recently seen first; the rest go."""
        by: dict[str, list] = {}
        for t in self.world.tracks.values():
            if t.category in self._by_id:
                by.setdefault(t.category, []).append(t)
        with self.world.changed:
            for k, ts in by.items():
                ts.sort(key=lambda t: (t.id == self.world.held, t.present, t.last_seen), reverse=True)
                for t in ts[self._by_id[k].count:]:
                    del self.world.tracks[t.id]
                    self.world._emit("gone", t, source="catalog:duplicate")

    def instances_of(self, frame, T, found) -> tuple[list[Segment], list[np.ndarray], list[Entry]]:
        """The catalog call's boxes as segments (named, sized from the catalog), their height-map cells and entries.
        A box dropped here is logged with its stage and numbers; ``self.notes`` (one per segment) is how each kept one was
        placed, for ``_run``'s line."""
        H, W = frame.depth_m.shape
        self.notes: list[str] = []
        xyz = base_xyz(frame, T)
        yolo = self.masks(frame.rgb) if self.detector is not None else []
        segs, cells, ents = [], [], []
        for k, box in found:
            e = self._by_id[k]
            # YOLOE's mask for the box: most of it inside, covering a good part of it (else the depth layer alone)
            area = max(1, (box[2] - box[0]) * (box[3] - box[1]))
            inside = [(m, int(m[box[1]:box[3], box[0]:box[2]].sum()), int(m.sum())) for m in yolo]
            fit = max((x for x in inside if x[1] >= 0.8 * x[2] and x[1] >= 0.3 * area), key=lambda x: x[1], default=None)
            fg = pixels(frame, box, None if fit is None else fit[0])
            s = segment_of(frame, T, fg, bbox=box, name=e.name, confidence=CONFIDENCE) if fg is not None else None
            how = f"px {0 if fg is None else int(fg.sum())} {'depth' if s is not None else 'ray'}"
            if s is None:
                if (loc := lift(frame, T, box, e, table_z=robot.table_z())) is None:
                    log.info("catalog %s %s: dropped at lift (%s: no depth layer, the box's ray misses the table)", k, box, how)
                    continue
                region = box_mask((H, W), box)
                s = Segment(loc, tuple(box), None, appearance(frame.rgb, region), crop(frame.rgb, region, box), e.name, CONFIDENCE,
                            e.size_m[0] * e.size_m[1])
            if not self.keep(s):  # in the hand, the arm, off the bench
                tcp = (self.arm.flange_pose() @ robot.T_FLANGE_TCP)[:3, 3]
                log.info("catalog %s %s: dropped at keep (%s, at %s top %.3f; tcp %s, in hand %s)", k, box, how,
                         np.round(s.located.position, 3).tolist(), s.located.top_z, np.round(tcp, 3).tolist(), self.in_hand(s))
                continue
            top = max(s.located.top_z, robot.table_z(s.located.position[:2]) + e.size_m[2])  # depth reads thin rims low (a tape: 0.6 of 1.8 cm on black cloth)
            s.located = replace(s.located, position=np.array([*s.located.position[:2], top]), top_z=top,
                                length=e.size_m[0], width=e.size_m[1])
            c = self.map.index(xyz[fg][:, :2]) if fg is not None else self.map.disc(s.located.position, min(e.size_m[:2]) / 2)
            segs.append(s)
            cells.append(np.unique(c[c >= 0]))
            ents.append(e)
            self.notes.append(f"{k} {box} ({how}, at {np.round(s.located.position, 3).tolist()})")
        return segs, cells, ents

    def _unregistered(self, cells: list[np.ndarray]) -> None:
        """未登记: a bump standing ``UNREG_TOP_M`` over ``UNREG_M2`` that no catalog item covers, at the same spot in two
        calls in a row, is reported once (a world event, ``self.unregistered``); never an object."""
        hm = self.map
        up = hm.seen & (np.nan_to_num(hm.height, nan=0.0) >= UNREG_TOP_M)
        if cells:
            mine = np.zeros(hm.shape, np.uint8).ravel()
            mine[np.concatenate(cells)] = 1
            mine = cv2.dilate(mine.reshape(hm.shape), np.ones((7, 7), np.uint8)).astype(bool)  # 1 cm round each item
            up &= ~mine
        lab, n = label(up)
        bumps = []
        for i in range(1, n + 1):
            ix, iy = np.nonzero(lab == i)
            if len(ix) * CELL_M**2 < UNREG_M2:
                continue
            xy = np.array([X_RANGE[0] + (ix.mean() + 0.5) * CELL_M, Y_RANGE[0] + (iy.mean() + 0.5) * CELL_M])
            r = float(np.hypot(*xy))
            if xy[0] < self.ws.min_x - 0.1 or r > self.BENCH_R_M or r < self.BASE_M:
                continue  # off the bench, the arm's base
            bumps.append(xy)
            seen_before = any(np.linalg.norm(xy - b) < UNREG_SAME_M for b in self._bumps)
            reported = any(np.linalg.norm(xy - np.array(u["position_m"][:2])) < UNREG_SAME_M for u in self.unregistered)
            if seen_before and not reported:
                u = {"position_m": [round(float(v), 3) for v in xy],
                     "size_cm": [round(float(np.ptp(ix) + 1) * CELL_M * 100, 1), round(float(np.ptp(iy) + 1) * CELL_M * 100, 1),
                                 round(float(np.nanmax(hm.height[ix, iy])) * 100, 1)]}
                self.unregistered.append(u)
                with self.world.changed:
                    self.world._emit("unregistered", note="桌上多了个清单外的东西（未登记，不能抓）", **u)
        self._bumps = bumps
