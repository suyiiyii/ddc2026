"""Team-conversation memory from alldayrec (live-record), for the agent's ``recall`` tool.

Only the last ``window_min`` minutes of transcript are read (default 30): the recorder runs all
day, and the bench assistant should only see the session at hand, not the owner's whole day.

Env: ALLDAYREC_URL / ALLDAYREC_TOKEN (or LIVE_RECORD_URL / LIVE_RECORD_TOKEN), ALLDAYREC_WINDOW_MIN.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import urllib.parse
import urllib.request
from collections.abc import Callable
from zoneinfo import ZoneInfo

TZ = ZoneInfo("Asia/Shanghai")  # alldayrec timestamps are Beijing wall time; the board may run on UTC

Fetch = Callable[[str, dict], list]


class AlldayrecMemory:
    def __init__(self, url: str, token: str, window_min: float = 30, max_chars: int = 6000, fetch: Fetch | None = None, now=None):
        self.url, self.token = url.rstrip("/"), token
        self.window = dt.timedelta(minutes=window_min)
        self.max_chars = max_chars
        self._fetch = fetch or self._http
        self._now = now or (lambda: dt.datetime.now(TZ))

    @classmethod
    def from_env(cls) -> AlldayrecMemory:
        env = os.environ.get
        url, token = env("ALLDAYREC_URL") or env("LIVE_RECORD_URL"), env("ALLDAYREC_TOKEN") or env("LIVE_RECORD_TOKEN")
        if not url or not token:
            raise RuntimeError("ALLDAYREC_URL / ALLDAYREC_TOKEN not set")
        return cls(url, token, float(env("ALLDAYREC_WINDOW_MIN", "30")))

    def _http(self, path: str, params: dict) -> list:
        req = urllib.request.Request(f"{self.url}{path}?{urllib.parse.urlencode(params)}", headers={"Authorization": f"Bearer {self.token}"})
        with urllib.request.urlopen(req, timeout=10) as r:
            return json.load(r)

    def recent(self) -> list[dict]:
        now = self._now()
        lo = now - self.window
        rows = []
        for day in sorted({lo.date(), now.date()}):  # a window across midnight spans two days
            rows += self._fetch("/api/sentences", {"date": day.isoformat()})
        lo_s, hi_s = lo.strftime("%Y-%m-%dT%H:%M:%S"), now.strftime("%Y-%m-%dT%H:%M:%S.999")
        return sorted((r for r in rows if lo_s <= r["start"] <= hi_s), key=lambda r: r["start"])

    def __call__(self, question: str) -> str:
        rows = self.recent()
        if not rows:
            return f"最近 {int(self.window.total_seconds() // 60)} 分钟没有对话记录。"
        lines = [f"{r['start'][11:19]} {r.get('speaker') or '?'}：{r.get('text', '')}" for r in rows]
        text = "\n".join(lines)
        if len(text) > self.max_chars:  # keep the most recent part
            text = "…\n" + text[-self.max_chars :].split("\n", 1)[-1]
        return f"最近 {int(self.window.total_seconds() // 60)} 分钟的对话转写（实时识别，可能有错字；'我'是主人）：\n{text}"
