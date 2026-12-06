"""Open-vocabulary detection with a vision LLM behind an OpenAI-compatible /chat/completions API.

Configured from the environment (never hard-code keys)::

    DDC_VLM_BASE_URL   e.g. https://<openai-compatible-gateway>/v1
    DDC_VLM_API_KEY
    DDC_VLM_MODEL      default gpt-6-luna (bbox IoU 0.80-0.91 vs. ground truth on sim frames, ~5 s)
"""

from __future__ import annotations

import base64
import json
import os
import random
import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable

import cv2
import numpy as np

from .perception import Detection

PROMPT = """You are a visual grounding model for a robot arm on a workbench.
The image is {w}x{h} pixels. The user asks: "{query}"
Return every object in the image that satisfies the request, best match first.
Output JSON only, no prose:
[{{"label": "<short name of the object>", "bbox_2d": [x1, y1, x2, y2], "confidence": <0..1>}}]
Coordinates are integer pixels in this image (x right, y down). If nothing matches, output []."""

# Qwen3-style models answer in 0-1000 normalised coordinates whatever the prompt says, sometimes
# mixing in pixels (2026-12-05, qwen4-max: boxes clamped into a corner); asking for 0-1000 outright
# makes them consistent. Select with DDC_VLM_COORDS=norm1000.
PROMPT_NORM1000 = PROMPT.replace(
    "Coordinates are integer pixels in this image (x right, y down).",
    "Coordinates are integers normalised to 0-1000 on both axes (0,0 top-left, 1000,1000 bottom-right).",
)

PICK_PROMPT = """You are the eyes of a robot arm on a workbench. The image shows {n} candidate objects,
each outlined in cyan with its number (1 to {n}) written inside it. The user asks: "{query}"
Return the numbered objects that satisfy the request, best match first, each with a short Chinese
name for what the object is (2 to 12 characters, e.g. 剪刀, 黑色充电宝).
Output JSON only, no prose:
[{{"id": <box number>, "name": "<short Chinese name>"}}]
Pick only objects that really are what the user asks for; if none is, output []. Printed text, brand or model
on an object is evidence: read it and keep it in the name when it identifies the object.{closeups}"""

CLOSEUPS_NOTE = """
A second image shows close-ups of the same numbered objects (tile numbers = box numbers); read printed text there."""

Transport = Callable[[str, dict, dict, float], dict]


RETRY_STATUS = frozenset({429, 500, 502, 503, 504})
RETRY_BUDGET_S = 60.0  # total waiting per call; then the gateway's error goes up as before


def _http_post_once(url: str, headers: dict, body: dict, timeout: float) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def retrying(inner: Transport, on_retry: Callable[[int, float], None] | None = None, budget_s: float = RETRY_BUDGET_S,
             sleep: Callable[[float], None] = time.sleep) -> Transport:
    """``inner`` retried on 429 / 5xx (the shared gateway rate-limits): Retry-After when given, else exponential
    backoff 0.5, 1, 2 ... 8 s with +-50 % jitter, until ``budget_s`` of waiting is spent."""

    def post(url: str, headers: dict, body: dict, timeout: float) -> dict:
        waited, attempt = 0.0, 0
        while True:
            try:
                return inner(url, headers, body, timeout)
            except urllib.error.HTTPError as e:
                if e.code not in RETRY_STATUS:
                    raise
                try:
                    wait = float(e.headers.get("Retry-After"))
                except (AttributeError, TypeError, ValueError):
                    wait = min(8.0, 0.5 * 2**attempt) * random.uniform(0.5, 1.5)
                if waited + wait > budget_s:
                    raise
                if on_retry is not None:
                    on_retry(e.code, wait)
                sleep(wait)
                waited, attempt = waited + wait, attempt + 1

    return post


_http_post = retrying(_http_post_once)


class VLMError(RuntimeError):
    pass


class VLMDetector:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str = "gpt-6-luna",
        timeout: float = 60.0,
        transport: Transport = _http_post,
        max_width: int = 640,
        coords: str = "pixel",
    ):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self._headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        self.model = model
        self.timeout = timeout
        self._post = transport
        # Wider frames are downscaled before upload: on RDK X3 Wi-Fi a 1280x720 PNG took ~9 s per call
        # with gpt-6.2-sol, 640x360 ~3 s, and the boxes (scaled back) agreed to a few pixels.
        self.max_width = max_width
        if coords not in ("pixel", "norm1000"):
            raise ValueError(f"coords must be 'pixel' or 'norm1000', got {coords!r}")
        self.coords = coords

    @classmethod
    def from_env(cls, **kw) -> VLMDetector:
        try:
            return cls(os.environ["DDC_VLM_BASE_URL"], os.environ["DDC_VLM_API_KEY"], os.environ.get("DDC_VLM_MODEL", "gpt-6-luna"),
                       coords=os.environ.get("DDC_VLM_COORDS", "pixel"), **kw)
        except KeyError as e:
            raise VLMError(f"missing environment variable {e.args[0]}") from None

    def detect(self, rgb: np.ndarray, query: str) -> list[Detection]:
        H, W = rgb.shape[:2]
        rgb = downscale(rgb, self.max_width)
        h, w = rgb.shape[:2]
        text = self._ask(rgb, (PROMPT_NORM1000 if self.coords == "norm1000" else PROMPT).format(w=w, h=h, query=query))
        if self.coords == "norm1000":
            dets = parse_detections(text, 1000, 1000)
            w = h = 1000  # rescaled to the caller's grid below
        else:
            dets = parse_detections(text, w, h)
        if (w, h) != (W, H):  # back to the caller's pixel grid
            for d in dets:
                x0, y0, x1, y1 = d.bbox
                d.bbox = (int(x0 * W / w), int(y0 * H / h), min(W, int(np.ceil(x1 * W / w))), min(H, int(np.ceil(y1 * H / h))))
        return dets

    def pick(self, rgb: np.ndarray, dets: list[Detection], query: str, closeups: np.ndarray | None = None) -> list[tuple[int, str]]:
        """(index into ``dets``, short Chinese name) of the detected objects matching ``query``, best first.

        The model sees each detection outlined (mask contour, else box) with its number from 1 written
        inside it: numbers at box corners got matched to the wrong one of two overlapping boxes. ``closeups``: the
        objects' own close-up tiles (same numbering), a second image, since printed text is unreadable at 640 px."""
        small = numbered(rgb, dets, [str(i) for i in range(1, len(dets) + 1)], self.max_width)
        prompt = PICK_PROMPT.format(n=len(dets), query=query, closeups=CLOSEUPS_NOTE if closeups is not None else "")
        return parse_picks(self._ask(small, prompt, closeups), len(dets))

    def _ask(self, rgb: np.ndarray, prompt: str, extra: np.ndarray | None = None, body_extra: dict | None = None) -> str:
        """The model's text answer about one image (plus an optional second one); ``body_extra`` joins the request
        body (``{"enable_thinking": False}``: qwen4-max without its ~1 k reasoning tokens, 18 s -> 6 s)."""
        urls = []
        for im in (rgb, extra):
            if im is None:
                continue
            ok, png = cv2.imencode(".png", cv2.cvtColor(im, cv2.COLOR_RGB2BGR))
            if not ok:
                raise VLMError("failed to encode image")
            urls.append({"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}})
        body = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": [*urls, {"type": "text", "text": prompt}],
                }
            ],
            **(body_extra or {}),
        }
        try:
            resp = self._post(self.url, self._headers, body, self.timeout)
            return resp["choices"][0]["message"]["content"]
        except (OSError, KeyError, IndexError, TypeError, ValueError) as e:
            raise VLMError(f"VLM request failed: {e!r}") from e


def downscale(rgb: np.ndarray, max_width: int) -> np.ndarray:
    H, W = rgb.shape[:2]
    s = min(1.0, max_width / W)
    return cv2.resize(rgb, (round(W * s), round(H * s)), interpolation=cv2.INTER_AREA) if s < 1.0 else rgb


def numbered(rgb: np.ndarray, dets: list[Detection], labels: list[str], max_width: int = 640) -> np.ndarray:
    """``rgb`` downscaled to ``max_width``, each detection outlined in cyan (mask contour, else box) with its label
    written inside it at the point deepest inside the region: labels at box corners got matched to the wrong one of
    two overlapping boxes."""
    small = downscale(rgb, max_width).copy()
    h, w = small.shape[:2]
    regions = []
    for d in dets:
        m = np.zeros((h, w), np.uint8)
        if d.mask is not None:
            m = cv2.resize(d.mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
        if not m.any():
            x0, y0, x1, y1 = (round(c * w / rgb.shape[1]) for c in d.bbox)
            m[y0:max(y1, y0 + 1), x0:max(x1, x0 + 1)] = 1
        regions.append(m)
        cv2.drawContours(small, cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], -1, (255, 255, 0), 2)
    for label, m in zip(labels, regions):  # labels last so no outline crosses them
        dist = cv2.distanceTransform(np.pad(m, 1), cv2.DIST_L2, 3)[1:-1, 1:-1]
        cy, cx = np.unravel_index(np.argmax(dist), dist.shape)  # the point deepest inside the region
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        x, y = int(cx) - tw // 2, int(cy) + th // 2
        cv2.rectangle(small, (x - 3, y - th - 3), (x + tw + 3, y + 4), (255, 255, 0), -1)
        cv2.putText(small, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    return small


def parse_picks(text: str, n: int) -> list[tuple[int, str]]:
    """Parse ``[{"id": 3, "name": "剪刀"}, ...]`` into (0-based index, name); drops ids outside 1..n and repeats."""
    m = re.search(r"\[.*\]", text, re.S)
    try:
        items = json.loads(m.group(0)) if m else []
    except json.JSONDecodeError:
        return []
    out, seen = [], set()
    for it in items if isinstance(items, list) else []:
        try:
            i = int(it["id"]) - 1
        except (KeyError, TypeError, ValueError):
            continue
        if 0 <= i < n and i not in seen:
            seen.add(i)
            out.append((i, str(it.get("name") or "")))
    return out


def parse_detections(text: str, width: int, height: int) -> list[Detection]:
    """Parse the model's JSON answer. Tolerates code fences and prose around the array; drops
    malformed or degenerate boxes instead of failing the whole answer."""
    m = re.search(r"\[.*\]", text, re.S)
    if not m:
        return []
    try:
        items = json.loads(m.group(0))
    except json.JSONDecodeError:
        return []
    out = []
    for i, it in enumerate(items if isinstance(items, list) else []):
        try:
            x1, y1, x2, y2 = (float(v) for v in it["bbox_2d"])
        except (KeyError, TypeError, ValueError):
            continue
        x1, x2 = sorted((min(max(x1, 0), width), min(max(x2, 0), width)))
        y1, y2 = sorted((min(max(y1, 0), height), min(max(y2, 0), height)))
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        conf = it.get("confidence")
        score = float(conf) if isinstance(conf, (int, float)) else 1.0 / (i + 1)
        out.append(Detection(label=str(it.get("label", "")), bbox=(int(x1), int(y1), int(np.ceil(x2)), int(np.ceil(y2))), score=score))
    return out  # keep the model's ranking ("best match first")


NO_TEXT = frozenset({"none", "null", "n/a", "na", "无", "没有", "未知", "不详", "unknown"})  # the model's "nothing printed"


def parse_names(text: str, n: int) -> dict[int, dict]:
    """Parse the namer's ``[{"id": 1, "name": ..., "category": ..., "color": ..., "material": ..., "text": ..., "confidence": ...}]``
    into {0-based tile index: {name, category, attributes, confidence}}; drops tiles outside 1..n and nameless items."""
    m = re.search(r"\[.*\]", text, re.S)
    try:
        items = json.loads(m.group(0)) if m else []
    except json.JSONDecodeError:
        return {}
    out: dict[int, dict] = {}
    for it in items if isinstance(items, list) else []:
        try:
            i, name = int(it["id"]) - 1, str(it["name"]).strip()
        except (KeyError, TypeError, ValueError):
            continue
        if not (0 <= i < n) or i in out or not name:
            continue
        conf = it.get("confidence")
        attrs = {k: str(it[k]) for k in ("color", "material") if it.get(k)}
        txt = it.get("text")
        if isinstance(txt, str) and len(txt := txt.strip()) >= 2 and not txt.isdigit() and txt.lower() not in NO_TEXT:
            attrs["text"] = txt
        out[i] = {"name": name, "category": str(it.get("category") or ""), "attributes": attrs,
                  "confidence": min(1.0, max(0.0, float(conf))) if isinstance(conf, (int, float)) else 0.5}
    return out
