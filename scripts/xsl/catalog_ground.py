"""Catalog-first grounding for the teammate's detectors (2026-12-07, owner: 「改」).

Board 12-07 02:47: 「把那个焊锡丝拿到我这边来」 -> his open-vocabulary detector boxed the black pen; our catalog call
(the list of what can be on the desk, each with how it looks, plus "absent") found the spool. When the query names a
pickable catalog item as a whole, ``ground`` makes that catalog call and returns its box ([] when absent: not found,
no guess); otherwise None and the caller's old path runs. Standalone copy of ddc2026 ``catalog.ground`` for the 12-05
package on the S100P (no catalog.py there). Catalog: DDC_CATALOG, default the arm checkout's calib/catalog.json; when
it cannot be read, None (old behaviour).

Prefetch (12-07 「D 继续压延迟」): ddc2026's agent makes this same call (this module, run by scripts/xsl/catalog_prefetch.py)
on its own scan-pose wrist frame while his process starts, into PREFETCH. ``ground`` returns that answer instead of
calling again when it is for the same query, under PREFETCH_AGE_S old, and its frame matches this one (same size; on
64 px wide greys no cell differs by more than PREFETCH_MAX_DIFF); a running one is waited for up to PREFETCH_WAIT_S.
Anything else: the normal call. DDC_CATALOG_PREFETCH=0 turns the reading off (the prefetch process itself has it)."""

from __future__ import annotations

import base64
import json
import os
import re
import time
from pathlib import Path

import cv2
import numpy as np

from .perception import Detection

PATH = os.environ.get("DDC_CATALOG", "/root/ddc-wt/arm/calib/catalog.json")
MAX_WIDTH = 848
SCORE = 0.9
PROMPT = """You are the eyes of a robot arm on a workbench. The image is {w}x{h}. These are the only things that can be on the
bench (id: what it looks like):
{items}
For each catalog item, find it in the image. Several of the same kind (two rolls of tape) are separate entries with the same id.
Anything not in the list is ignored (people, hands, cables, the robot's own gripper, the desk, background). If an item is not
visible, list its id under "absent". Do not guess: an item you are unsure about is absent.
Output JSON only, no prose:
{{"found": [{{"id": "<catalog id>", "bbox_2d": [x1, y1, x2, y2]}}], "absent": ["<catalog id>", ...]}}
Coordinates are integers normalised to 0-1000 on both axes (0,0 top-left, 1000,1000 bottom-right).
The user now wants: {target}. Report that one first; the rest of the list only tells it apart from look-alikes."""
# The last line: on the 12-07 02:56 scan qwen4-max (no thinking) called the spool absent in 9 of 22 calls without it,
# 0 of 4 with it (absent items still absent); thinking found it 6/6 but took 16-24 s.
_WRAP = re.compile(r"^(?:把|那个|这个|那|这)+|(?:一下)$")
_last = None  # (rgb, query, result): HybridDetector's [] is followed by VLMDetector.detect on the same frame
PREFETCH = "/run/ddc-catalog-prefetch.json"
PREFETCH_AGE_S, PREFETCH_WAIT_S = 30.0, 6.0
# Board 12-07, wrist at the scan pose, 64 px greys, largest cell difference: nothing touched 10-11 (05:47:36 his
# table_scan_miss vs 05:47:45 our frame, after his drawer check moved the arm away and back; 04:32:28/29); one object
# moved 15-40 px or taken away 59-181 (pen, tape, pliers, card pasted on 05:47:36); the whole-frame mean misses those
# (0.2-1.4 vs 0.8-2.0 unchanged).
PREFETCH_MAX_DIFF = 30
PREFETCH_EDGE_PX = 5  # a box this close to the image border is a miss


def _items() -> list[dict] | None:
    try:
        return [it for it in json.loads(Path(PATH).read_text())["items"] if it.get("id") and it.get("name")]
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def named(query, items: list[dict]) -> set[str]:
    """Ids of the pickable items ``query`` names as a whole (name or alias); containers / fixtures never (box and
    drawer queries keep the old path)."""
    if not isinstance(query, str):
        return set()
    q = _norm(query)
    return {it["id"] for it in items if not (it.get("container") or it.get("fixture"))
            and q in (it["name"], *it.get("aliases", ()))} if q else set()


def _norm(query: str) -> str:
    return _WRAP.sub("", query.strip(" \t。，,.!！?？\"'“”「」")).strip()


def _thumb(grey: np.ndarray) -> np.ndarray:
    h, w = grey.shape
    return cv2.resize(grey, (64, max(1, round(64 * h / w))), interpolation=cv2.INTER_AREA).astype(np.int16)


def prefetched(rgb: np.ndarray, query: str) -> list[Detection] | None:
    """The prefetched answer for this frame and query, or None (why printed): see the module doc."""
    if os.environ.get("DDC_CATALOG_PREFETCH") == "0":
        return None
    end = time.monotonic() + PREFETCH_WAIT_S
    while True:
        try:
            p = json.loads(Path(PREFETCH).read_text())
            age = time.time() - float(p["ts"])
            same = _norm(str(p["query"])) == _norm(query)
        except FileNotFoundError:
            return None
        except (OSError, ValueError, KeyError, TypeError) as e:
            return _miss(query, f"unreadable ({e!r})")
        if not same:
            return _miss(query, f"for '{p['query']}'")
        if not 0 <= age <= PREFETCH_AGE_S:
            return _miss(query, f"{age:.0f} s old")
        if p.get("done") or time.monotonic() >= end:
            break
        time.sleep(0.1)
    if not p.get("done"):
        return _miss(query, f"not done in {PREFETCH_WAIT_S:.0f} s")
    boxes = p.get("boxes")
    if p.get("error") or not isinstance(boxes, list):
        return _miss(query, f"it failed ({p.get('error') or 'no catalog answer'})")
    grey = cv2.imread(str(p.get("frame")), cv2.IMREAD_GRAYSCALE)
    if grey is None or grey.shape != rgb.shape[:2]:
        return _miss(query, "its frame is missing or another size")
    diff = int(np.abs(_thumb(grey) - _thumb(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))).max())
    if diff > PREFETCH_MAX_DIFF:
        return _miss(query, f"the view changed (max diff {diff} > {PREFETCH_MAX_DIFF})")
    try:
        out = [Detection(str(label), tuple(int(v) for v in box), float(score), None) for label, box, score in boxes]
    except (TypeError, ValueError) as e:
        return _miss(query, f"bad boxes ({e!r})")
    H, W = grey.shape
    # real arm 12-07 06:1x: boxes cut by the view edge (斜口钳 x1=0, 镊子 x1=14) gave bad grasps; his own call decides
    if cut := [d.bbox for d in out if min(d.bbox[0], d.bbox[1], W - d.bbox[2], H - d.bbox[3]) <= PREFETCH_EDGE_PX]:
        return _miss(query, f"box at the image border {cut}")
    print(f"  [catalog] prefetch hit '{query}' ({age:.1f} s old, max diff {diff}) -> "
          f"{[(d.label, d.bbox) for d in out] or 'absent (not found)'}", flush=True)
    return out


def _miss(query, why: str) -> None:
    print(f"  [catalog] prefetch miss '{query}': {why}", flush=True)
    return None


def parse(text: str, ids: set[str], W: int, H: int) -> list[tuple[str, tuple[int, int, int, int]]]:
    """The catalog answer -> [(id, pixel box)] for ``ids``, first box per id."""
    m = re.search(r"\{.*\}", text or "", re.S)
    try:
        ans = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        ans = {}
    out, seen = [], set()
    for it in ans.get("found", []) if isinstance(ans, dict) and isinstance(ans.get("found"), list) else []:
        try:
            k = str(it["id"])
            x1, y1, x2, y2 = (min(max(float(v), 0.0), 1000.0) for v in it["bbox_2d"])
        except (KeyError, TypeError, ValueError):
            continue
        x1, x2 = sorted((x1 * W / 1000, x2 * W / 1000))
        y1, y2 = sorted((y1 * H / 1000, y2 * H / 1000))
        if k in ids and k not in seen and x2 - x1 >= 2 and y2 - y1 >= 2:
            seen.add(k)
            out.append((k, (int(x1), int(y1), int(np.ceil(x2)), int(np.ceil(y2)))))
    return out


def ground(vlm, rgb: np.ndarray, query) -> list[Detection] | None:
    global _last
    items = _items() if hasattr(vlm, "_post") else None  # the 12-05 VLMDetector's client
    ids = named(query, items) if items else set()
    if not ids:
        return None
    if _last is not None and _last[0] is rgb and _last[1] == query:
        return list(_last[2])
    if (hit := prefetched(rgb, query)) is not None:
        _last = (rgb, query, hit)
        return list(hit)
    H, W = rgb.shape[:2]
    s = min(1.0, MAX_WIDTH / W)
    small = cv2.resize(rgb, (round(W * s), round(H * s)), interpolation=cv2.INTER_AREA) if s < 1.0 else rgb
    ok, png = cv2.imencode(".png", cv2.cvtColor(small, cv2.COLOR_RGB2BGR))
    text = PROMPT.format(w=small.shape[1], h=small.shape[0], target=", ".join(f"{it['id']} ({it['name']})" for it in items if it['id'] in ids), items="\n".join(
        f"- {it['id']}: {it['name']}; {it.get('look', '')}" for it in items))
    body = {"model": vlm.model, "enable_thinking": False,  # qwen4-max: 4-9 s instead of 15-35 s, same boxes (12-06)
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}},
                {"type": "text", "text": text}]}]}
    if not ok:
        return None
    try:
        found = parse(vlm._post(vlm.url, vlm._headers, body, vlm.timeout)["choices"][0]["message"]["content"], ids, W, H)
    except (OSError, KeyError, IndexError, TypeError, ValueError, AttributeError) as e:
        print(f"  [catalog] '{query}': catalog call failed ({e!r}), old detector", flush=True)
        return None
    names = {it["id"]: it["name"] for it in items}
    out = [Detection(names[k], box, SCORE, None) for k, box in found]
    print(f"  [catalog] '{query}' -> {[(d.label, d.bbox) for d in out] or 'absent (not found)'}", flush=True)
    _last = (rgb, query, out)
    return list(out)
