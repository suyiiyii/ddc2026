"""放完复核 (xsl): after the teammate's pick/put flow says ok, is the object still where it was?

主人 12-07 04:5x「准确优先」, plan item 4 (ddc-ops records/2026-12-07-0450-night-retro-and-iteration-plan.md): his flows
end at the table scan pose (= our calib/poses.json "scan"), so a wrist frame then shows the spot he picked from. Where it
was comes from his own stdout, in the wrist camera's raw pixels: pick-place prints the scan-view box ("Coarse target ...
bbox=(...)" or "Dual detect ... pick=(...)") of the frame he saves as scan_color.jpg; put prints only a base-frame point
("Detected '...' at [x y z] m.") which we project with our extrinsics into our own frame from before the lend.

When the pixels do not say "still" (12-07 05:06: the pliers were dragged 8 cm and dropped, the old spot changed), one
vision-LLM question on a crop of the after frame around where it was (``look_near``: is <target> in it, where) decides via
``left_on_table``. A full catalog look for this took 6-7.5 s on the board (12-07 06:07: verify 7.8 s of a 34.6 s sentence);
a small, centred crop avoids the edge-cut misses target-only prompts have on full frames (12-07 B2 eval).

The pixel test, no VLM, no depth: colour change inside that box, before vs after (best of a few pixel shifts: the scan pose comes back
within ~0.5 deg; the frame's global exposure shift taken out). "still" only when the box shows something distinct from
the table around it AND almost nothing changed; "moved" when much changed; anything else is not judged (None).
Thresholds from the 12-07 02:41-04:45 board runs (his box mapped onto our recorded catalog frames, which are turned
180 deg and not always the same view, so only cases where the box visibly sits on the object count): stayed 焊锡丝 02:47
(contacted=false) changed 0.00 / visible 0.95 -> still; moved 吸锡带 03:12 changed 0.91 -> moved. On the board both
frames are /wrist/color/image_raw at the scan pose, so the box lines up by construction; not yet run there.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import cv2
import numpy as np

SAME = 0.08  # at most this share of the box's pixels changed: nothing was taken (12-07 05:11:48 look vs his 05:12 scan_color.jpg, nothing touched in between: 0.061)
MOVED = 0.15  # at least this share changed: something left (or arrived)
VISIBLE = 0.15  # this share of the box differs from the band around it: there is something to see (a black tape on the black cloth is not)
COLOUR = 40  # a pixel differs: some channel by this much (0-255), as occupancy.COLOUR_CHANGE
PAD_PX, SHIFT_PX, BAND_PX = 10, 4, 12
MIN_PX = 300  # a smaller box (or one mostly out of the frame) is not judged
RADIUS_M = 0.03  # put: half-size of the box around his 3D point
NEAR_M = 0.15  # a look after finds the object this close to where it was (and closer to it than to the release): still on the table
CROP_M = 0.18  # look_near: half-size of the table square around where it was (NEAR_M plus the object's own half-length)
CROP_MIN_PX = 200  # look_near: a smaller crop is grown to this (the model needs some context), a mostly cut-off one not asked

_BOX = re.compile(r"(?:Coarse target.*?bbox|Dual detect.*?pick)=\((\d+), (\d+), (\d+), (\d+)\)")
_POINT = re.compile(r"(?:Detected '.*?' \(.*?\) at|Coarse 3D:) \[\s*([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s*\] m")
_RELEASE = re.compile(r"release=\[\s*([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s*\]")


def box_from(lines: list[str]) -> tuple[int, int, int, int] | None:
    """pick-place: the first scan-view box of the object (later "Close-up target" boxes are another view)."""
    return next((tuple(int(v) for v in m.groups()) for ln in lines if (m := _BOX.search(ln))), None)


def point_from(lines: list[str], pattern=_POINT) -> np.ndarray | None:
    """The object's base-frame point from his table scan (put: "Detected ... at", pick: "Coarse 3D:")."""
    return next((np.array([float(v) for v in m.groups()]) for ln in lines if (m := pattern.search(ln))), None)


def release_from(lines: list[str]) -> np.ndarray | None:
    """pick: where he let go ("... release=[x y z]")."""
    return point_from(lines, _RELEASE)


def left_on_table(found: list, origin: np.ndarray, release: np.ndarray | None = None) -> float | None:
    """Distance (m, in the table plane) from where the object was to the nearest same-named object a look found after,
    when that says it never left the table: within ``NEAR_M`` of it, and nearer to it than to ``release`` (if given:
    the work zone or a box can sit on the table close by). 12-07 05:06 put 斜口钳: dragged 8 cm and dropped, so the
    pixels at the old spot changed ("moved"); only a look finds it."""
    d = lambda a, b: float(np.linalg.norm(np.asarray(a)[:2] - np.asarray(b)[:2]))  # noqa: E731
    near = [d(p, origin) for p in found if release is None or d(p, origin) < d(p, release)]
    best = min(near, default=None)
    return best if best is not None and best <= NEAR_M else None


def project(p: np.ndarray, T_base_cam: np.ndarray, k) -> tuple[int, int, int, int] | None:
    """Box of ``RADIUS_M`` around base-frame point ``p`` in a frame with ``T_base_cam`` and intrinsics ``k``."""
    c = np.linalg.inv(T_base_cam) @ np.r_[p, 1.0]
    if c[2] <= 0.05:
        return None
    u, v, r = k.fx * c[0] / c[2] + k.cx, k.fy * c[1] / c[2] + k.cy, k.fx * RADIUS_M / c[2]
    return int(u - r), int(v - r), int(u + r), int(v + r)


def load_rgb(path: Path, since: float) -> np.ndarray | None:
    """His saved scan frame (BGR JPEG) as RGB, only if written by this run."""
    try:
        if path.stat().st_mtime < since:
            return None
    except OSError:
        return None
    img = cv2.imread(str(path))
    return None if img is None else img[..., ::-1]


def _clip(box, shape, pad: int):
    H, W = shape[:2]
    x0, y0, x1, y1 = box
    return max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(H, y1 + pad)


def changed(before: np.ndarray, after: np.ndarray, box) -> float:
    """Share of the box's pixels whose colour changed, the best over shifts of up to ``SHIFT_PX``."""
    x0, y0, x1, y1 = box
    a = before[y0:y1, x0:x1].astype(np.int16)
    best = 1.0
    for dx in range(-SHIFT_PX, SHIFT_PX + 1, 2):
        for dy in range(-SHIFT_PX, SHIFT_PX + 1, 2):
            if y0 + dy < 0 or x0 + dx < 0 or y1 + dy > after.shape[0] or x1 + dx > after.shape[1]:
                continue
            d = after[y0 + dy:y1 + dy, x0 + dx:x1 + dx].astype(np.int16) - a
            d -= np.median(d.reshape(-1, 3), 0).astype(np.int16)  # exposure / white balance drift
            best = min(best, float((np.abs(d).max(-1) > COLOUR).mean()))
    return best


def visible(img: np.ndarray, box) -> float:
    """Share of the box's pixels whose colour differs from the band around it (the table there)."""
    x0, y0, x1, y1 = box
    X0, Y0, X1, Y1 = _clip(box, img.shape, BAND_PX)
    band = np.ones((Y1 - Y0, X1 - X0), bool)
    band[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0] = False
    if band.sum() < 50:
        return 0.0
    table = np.median(img[Y0:Y1, X0:X1][band].astype(np.int16), 0)
    return float((np.abs(img[y0:y1, x0:x1].astype(np.int16) - table).max(-1) > COLOUR).mean())


def verdict(before: np.ndarray, after: np.ndarray, box) -> tuple[str | None, dict]:
    """("still" | "moved" | None, the numbers). ``before`` / ``after``: RGB frames of one camera at one pose."""
    if before.shape != after.shape:
        return None, {"why": "前后画面大小不同"}
    b = _clip(box, before.shape, PAD_PX)
    if (b[2] - b[0]) * (b[3] - b[1]) < MIN_PX:
        return None, {"why": "原位置不在画面里"}
    ch, vis = changed(before, after, b), visible(before, b)
    info = {"box": list(b), "changed": round(ch, 3), "visible": round(vis, 3)}
    if ch >= MOVED:
        return "moved", info
    if ch <= SAME and vis >= VISIBLE:
        return "still", info
    return None, {**info, "why": "原位置看不清东西" if vis < VISIBLE else "变化不大不小"}


LOOK_PROMPT = """This is a close-up crop of a workbench seen from above. Is there a {name} ({look}) in it? A {name} cut off by
the image edge or partly covered still counts. Anything else (other tools, cables, the robot's gripper) is ignored.
Output JSON only, no prose: {{"boxes": [[x1, y1, x2, y2], ...]}}, one box per {name} you see, integers normalised to 0-1000
(0,0 top-left, 1000,1000 bottom-right); {{"boxes": []}} if there is none."""


def crop_box(origin: np.ndarray, T_base_cam: np.ndarray, k, shape) -> tuple[int, int, int, int] | None:
    """Pixel box of the table square ``CROP_M`` around base-frame ``origin`` (at its height), at least ``CROP_MIN_PX``
    a side, clipped to the frame; None when it is behind the camera or mostly out of the frame."""
    Ti, H, W = np.linalg.inv(T_base_cam), shape[0], shape[1]
    uv = []
    for dx in (-CROP_M, CROP_M):
        for dy in (-CROP_M, CROP_M):
            c = Ti @ np.r_[origin[:2] + (dx, dy), origin[2], 1.0]
            if c[2] <= 0.05:
                return None
            uv.append((k.fx * c[0] / c[2] + k.cx, k.fy * c[1] / c[2] + k.cy))
    (x0, y0), (x1, y1) = np.min(uv, 0), np.max(uv, 0)
    gx, gy = max(0.0, CROP_MIN_PX - (x1 - x0)) / 2, max(0.0, CROP_MIN_PX - (y1 - y0)) / 2
    x0, y0, x1, y1 = max(0, int(x0 - gx)), max(0, int(y0 - gy)), min(W, int(x1 + gx)), min(H, int(y1 + gy))
    return (x0, y0, x1, y1) if x1 - x0 >= CROP_MIN_PX / 2 and y1 - y0 >= CROP_MIN_PX / 2 else None


def table_point(u: float, v: float, T_base_cam: np.ndarray, k, z: float) -> np.ndarray | None:
    """Base-frame point where pixel (u, v)'s ray meets the plane at height ``z``."""
    d = T_base_cam[:3, :3] @ np.array([(u - k.cx) / k.fx, (v - k.cy) / k.fy, 1.0])
    o = T_base_cam[:3, 3]
    if abs(d[2]) < 1e-6 or (s := (z - o[2]) / d[2]) <= 0:
        return None
    return o + s * d


def parse_boxes(text: str, W: int, H: int) -> list[tuple[float, float, float, float]] | None:
    """``LOOK_PROMPT``'s answer -> pixel boxes in a W x H image; None when it is not that JSON."""
    m = re.search(r"\{.*\}", text or "", re.S)
    try:
        out = [[min(max(float(v), 0.0), 1000.0) for v in b] for b in json.loads(m.group(0))["boxes"]]
        return [(x0 * W / 1000, y0 * H / 1000, x1 * W / 1000, y1 * H / 1000) for x0, y0, x1, y1 in out]
    except (AttributeError, KeyError, TypeError, ValueError):
        return None


def look_near(ask, rgb: np.ndarray, T_base_cam: np.ndarray, k, name: str, look: str, origin: np.ndarray,
              release: np.ndarray | None = None) -> tuple[str | None, dict]:
    """One question (``ask(image, prompt) -> text``) on the after frame cropped around ``origin``: "still" when a
    ``name`` lies within ``NEAR_M`` of it (``left_on_table``), "moved" when none does, None when not asked or no answer."""
    box = crop_box(origin, T_base_cam, k, rgb.shape)
    if box is None:
        return None, {"look_why": "原位置不在画面里"}
    x0, y0, x1, y1 = box
    t0 = time.monotonic()
    try:
        text = ask(np.ascontiguousarray(rgb[y0:y1, x0:x1]), LOOK_PROMPT.format(name=name, look=look or name))
    except Exception as e:  # noqa: BLE001 - the gateway down or slow: not judged
        return None, {"look_s": round(time.monotonic() - t0, 2), "look_why": f"复核看一眼失败：{type(e).__name__}"}
    info = {"look_s": round(time.monotonic() - t0, 2), "crop": list(box)}
    boxes = parse_boxes(text, x1 - x0, y1 - y0)
    if boxes is None:
        return None, {**info, "look_why": "复核看一眼没答上来"}
    pts = [p for b in boxes if (p := table_point(x0 + (b[0] + b[2]) / 2, y0 + (b[1] + b[3]) / 2, T_base_cam, k, origin[2])) is not None]
    d = left_on_table(pts, origin, release)
    info["seen"] = [[round(float(v), 3) for v in p[:2]] for p in pts]
    return ("moved", info) if d is None else ("still", {**info, "left_on_table_m": round(d, 3)})
