"""Open-vocabulary detection with a vision LLM behind an OpenAI-compatible /chat/completions API.

Configured from the environment (never hard-code keys)::

    DDC_VLM_BASE_URL   e.g. https://sub.99.suyiiyii.top/v1
    DDC_VLM_API_KEY
    DDC_VLM_MODEL      default gpt-6-luna (bbox IoU 0.80-0.91 vs. ground truth on sim frames, ~5 s)
"""

from __future__ import annotations

import base64
import json
import os
import re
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

Transport = Callable[[str, dict, dict, float], dict]


def _http_post(url: str, headers: dict, body: dict, timeout: float) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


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
        s = min(1.0, self.max_width / W)
        if s < 1.0:
            rgb = cv2.resize(rgb, (round(W * s), round(H * s)), interpolation=cv2.INTER_AREA)
        h, w = rgb.shape[:2]
        ok, png = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        if not ok:
            raise VLMError("failed to encode image")
        body = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}},
                        {"type": "text", "text": (PROMPT_NORM1000 if self.coords == "norm1000" else PROMPT).format(w=w, h=h, query=query)},
                    ],
                }
            ],
        }
        try:
            resp = self._post(self.url, self._headers, body, self.timeout)
            text = resp["choices"][0]["message"]["content"]
        except (OSError, KeyError, IndexError, TypeError, ValueError) as e:
            raise VLMError(f"VLM request failed: {e!r}") from e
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
