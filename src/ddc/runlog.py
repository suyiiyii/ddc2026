"""Run log: one directory per start, ``runs/<YYYYmmdd-HHMMSS>/``, for finding out afterwards what happened.

- ``events.jsonl``  one line per step: user input, model thinking, tool start / result (args, result,
  seconds), naming waits, reply, and a per-utterance timing summary. Every line has ``ts``,
  ``utterance_id`` and ``step``.
- ``llm.jsonl``     every chat / vision model call: model, purpose (agent / namer / resolve / inspect /
  detect), request messages (images replaced by their file under ``frames/``), response, seconds,
  token usage. Never the API key (headers are not logged).
- ``world.jsonl``   every world-model change (new / moved / gone / back / named / held / placed) with its version.
- ``frames/``       images sent to vision models and the overhead view before / after every tool.
- ``run.log``       Python ``logging`` output.

``python -m ddc.trace runs/<run> [utterance_id]`` prints one utterance as a timeline.
A ``RunLog()`` without a directory writes nothing but still sums up timings (tests, library use).
"""

from __future__ import annotations

import base64
import hashlib
import contextvars
import json
import logging
import os
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from .vlm import Transport, _http_post_once, retrying

RUNS_DIR = Path(os.environ.get("DDC_RUNS_DIR", "runs"))  # relative to where you start it, the repo root as in README
MOTION_TOOLS = frozenset({"pick", "place", "point", "inspect", "go_home", "open_drawer", "close_drawer", "settle",
                          "move_tcp", "nudge", "push", "slide", "pull", "set_gripper", "go_pose",
                          "pick_into_box", "put_into_drawer"})
_utterance: contextvars.ContextVar[str | None] = contextvars.ContextVar("utterance", default=None)


class RunLog:
    def __init__(self, path: Path | None = None):
        self.path = path
        self._lock = threading.Lock()
        self._n = 0  # utterances so far
        self._frames = 0
        self._stats: dict[str, dict] = {}  # utterance id -> running totals
        if path is not None:
            (path / "frames").mkdir(parents=True, exist_ok=True)

    @classmethod
    def create(cls, base: Path | None = None) -> RunLog:
        path = (base or RUNS_DIR) / time.strftime("%Y%m%d-%H%M%S")
        rl = cls(path)
        handler = logging.FileHandler(path / "run.log", encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(threadName)s %(name)s: %(message)s"))
        logging.getLogger().addHandler(handler)
        logging.getLogger(__name__).info("run log in %s", path)
        return rl

    @property
    def enabled(self) -> bool:
        return self.path is not None

    def _write(self, name: str, rec: dict) -> None:
        if self.path is None:
            return
        line = json.dumps(rec, ensure_ascii=False, default=_jsonable)
        with self._lock, open(self.path / f"{name}.jsonl", "a", encoding="utf-8") as f:
            f.write(line + "\n")

    # -- utterances ------------------------------------------------------------------------------
    def begin(self, text: str) -> str:
        with self._lock:
            self._n += 1
            uid = f"u{self._n:03d}"
            self._stats[uid] = {"t0": time.monotonic(), "calls": {}, "tools": {}, "wait_naming": 0.0, "perceive": 0.0, "log_frame": 0.0}
        _utterance.set(uid)
        self.event("user", text=text)
        return uid

    def event(self, step: str, **data) -> None:
        uid = _utterance.get()
        if uid in self._stats:
            st = self._stats[uid]
            if step == "tool":
                st["tools"].setdefault(data["name"], []).append(data["seconds"])
            elif step in ("wait_naming", "perceive", "log_frame"):
                st[step] += data["seconds"]
        self._write("events", {"ts": time.time(), "utterance_id": uid, "step": step, **data})

    def end(self, reply: str) -> dict:
        """Write the reply and this utterance's timing summary; returns the summary (``text`` is for people)."""
        uid = _utterance.get()
        self.event("reply", text=reply)
        st = self._stats.pop(uid, None) or {"t0": time.monotonic(), "calls": {}, "tools": {}, "wait_naming": 0.0, "perceive": 0.0, "log_frame": 0.0}
        calls = {p: {"n": len(v), "seconds": round(sum(v), 2)} for p, v in st["calls"].items()}
        tools = {k: {"n": len(v), "seconds": round(sum(v), 2)} for k, v in st["tools"].items()}
        action = sum(sum(v) for k, v in st["tools"].items() if k in MOTION_TOOLS)
        s = {"total_s": round(time.monotonic() - st["t0"], 2), "llm": calls, "tools": tools,
             "action_s": round(action, 2), "wait_naming_s": round(st["wait_naming"], 2), "perceive_s": round(st["perceive"], 2),
             "log_frames_s": round(st["log_frame"], 2)}
        parts = [f"耗时 {s['total_s']:.1f} s"]
        parts += [f"{_PURPOSE.get(p, p)} {c['n']} 次 {c['seconds']:.1f} s" for p, c in calls.items()]
        if st["wait_naming"]:
            parts.append(f"等命名 {s['wait_naming_s']:.1f} s")
        if st["perceive"]:
            parts.append(f"快层 {s['perceive_s']:.1f} s")
        parts.append(f"动作 {s['action_s']:.1f} s")
        if st["log_frame"]:
            parts.append(f"日志截图 {s['log_frames_s']:.1f} s")
        s["text"] = "，".join(parts)
        self.event("summary", **s)
        _utterance.set(None)
        return s

    # -- model calls -----------------------------------------------------------------------------
    def transport(self, purpose: str, inner: Transport = _http_post_once) -> Transport:
        """A transport for ``LLM`` / ``VLMDetector`` that logs every call to llm.jsonl, retrying 429 / 5xx
        (``vlm.retrying``; each retry logged under ``retries``)."""

        def post(url: str, headers: dict, body: dict, timeout: float) -> dict:
            uid, t0, resp, err, retries = _utterance.get(), time.monotonic(), None, None, []
            try:
                resp = retrying(inner, lambda code, wait: retries.append({"status": code, "wait_s": round(wait, 2)}))(url, headers, body, timeout)
                return resp
            except Exception as e:
                err = f"{type(e).__name__}: {e}"
                raise
            finally:
                msg = None
                try:
                    msg = resp["choices"][0]["message"] if resp else None
                except (KeyError, IndexError, TypeError):
                    msg = resp
                self.llm_call(purpose, time.monotonic() - t0, model=body.get("model"), messages=body.get("messages", []),
                              tools=[t["function"]["name"] for t in body.get("tools", [])], response=msg,
                              usage=(resp or {}).get("usage") if isinstance(resp, dict) else None, error=err, retries=retries, uid=uid)

        return post

    def llm_call(self, purpose: str, seconds: float, *, messages: list[dict], uid: str | None = None, **rec) -> None:
        """One model call into llm.jsonl and the utterance's summary (``transport``, and the SDK engine's hooks)."""
        uid = uid or _utterance.get()
        if uid in self._stats:
            self._stats[uid]["calls"].setdefault(purpose, []).append(seconds)
        self._write("llm", {"ts": time.time(), "utterance_id": uid, "purpose": purpose, "model": rec.pop("model", None),
                            "seconds": round(seconds, 3), "request": self._strip(messages, purpose), **rec})

    def _strip(self, messages: list[dict], purpose: str) -> list[dict]:
        """Messages with inline images saved under frames/ and replaced by the file name."""
        out = []
        for m in messages:
            if isinstance(m.get("content"), list):
                parts = []
                for p in m["content"]:
                    url = (p.get("image_url") or {}).get("url", "") if p.get("type") == "image_url" else ""
                    if url.startswith("data:"):
                        parts.append({"type": "image", "file": self._save_once(purpose, base64.b64decode(url.split(",", 1)[1]), ".jpg" if url.startswith("data:image/jpeg") else ".png")})
                    else:
                        parts.append(p)
                m = {**m, "content": parts}
            out.append(m)
        return out

    def _save_bytes(self, tag: str, data: bytes, ext: str) -> str | None:
        if self.path is None:
            return None
        with self._lock:
            self._frames += 1
            name = f"frames/{self._frames:04d}-{_utterance.get() or 'bg'}-{tag}{ext}"
        (self.path / name).write_bytes(data)
        return name

    def _save_once(self, tag: str, data: bytes, ext: str) -> str | None:
        """Save ``data`` under a name from its content: an image resent on every call of a tool loop is stored once."""
        if self.path is None:
            return None
        name = f"frames/{tag}-{hashlib.sha1(data).hexdigest()[:16]}{ext}"
        if not (self.path / name).exists():
            (self.path / name).write_bytes(data)
        return name

    def frame(self, tag: str, rgb: np.ndarray | None, max_width: int = 480) -> str | None:
        """Save a downscaled view (JPEG) under frames/; returns its name."""
        if self.path is None or rgb is None:
            return None
        s = min(1.0, max_width / rgb.shape[1])
        small = cv2.resize(rgb, (round(rgb.shape[1] * s), round(rgb.shape[0] * s)), interpolation=cv2.INTER_AREA) if s < 1 else rgb
        ok, jpg = cv2.imencode(".jpg", cv2.cvtColor(small, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 75])
        return self._save_bytes(tag, jpg.tobytes(), ".jpg") if ok else None

    # -- world model -----------------------------------------------------------------------------
    def world(self, ev: dict) -> None:
        self._write("world", {"ts": time.time(), "utterance_id": _utterance.get(), **ev})


_PURPOSE = {"agent": "对话模型", "namer": "命名", "resolve": "resolve", "inspect": "近看识别", "detect": "视觉识别"}


def _jsonable(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    return str(o)
