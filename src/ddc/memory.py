"""Team-conversation memory from alldayrec (live-record), for the agent's ``recall`` tool.

Always: the last ``window_min`` minutes of transcript (default 30), the session at hand. Older days only on request:
the conversations that the agent's ``keywords`` find (``/api/search``, substring match, newest first, with the summary
points and lines that contain them), the open todos for plan / todo questions, a day's conversations for "what did we do
yesterday", and the conversations without 我 for "anything while I was away".

Env: ALLDAYREC_URL / ALLDAYREC_TOKEN (or LIVE_RECORD_URL / LIVE_RECORD_TOKEN), ALLDAYREC_WINDOW_MIN.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import urllib.parse
import urllib.request
from collections.abc import Callable
from typing import Any
from zoneinfo import ZoneInfo

TZ = ZoneInfo("Asia/Shanghai")  # alldayrec timestamps are Beijing wall time; the board may run on UTC

Fetch = Callable[[str, dict], Any]

MAX_KEYWORDS = 3
PER_KEYWORD = 5  # conversations per keyword, newest first
MAX_CONVS = 8
LINES_PER_CONV = 4
TODO_WORDS = ("待办", "没做", "要做", "该做", "还有什么", "计划", "安排", "提醒", "截止")
OVERVIEW_WORDS = ("总结", "回顾", "干了什么", "做了什么", "干了啥", "做了啥", "聊了什么", "聊了啥")
DAY_WORDS = {"今天": 0, "昨天": 1, "前天": 2}


def _ago(day: str, today: dt.date) -> str:
    n = (today - dt.date.fromisoformat(day)).days
    return {0: "今天", 1: "昨天", 2: "前天"}.get(n, f"{n} 天前" if n > 0 else day)


def _cap(lines: list[str], n: int, more: str = "…（更早的省略）") -> str:
    """The first lines that fit in n characters (history is newest first: the oldest go)."""
    out, size = [], 0
    for line in lines:
        if out and size + len(line) > n:
            out.append(more)
            break
        out.append(line)
        size += len(line) + 1
    return "\n".join(out)


def _points(s: dict, keywords: list[str] | None = None) -> list[str]:
    """A summary's topic points, only the topics that mention a keyword when keywords are given."""
    out = []
    for t in s.get("topics") or []:
        text = "；".join(t.get("points") or [])
        if not keywords or any(k.lower() in f"{t.get('title')}{text}".lower() for k in keywords):
            out.append(f"    要点（{t.get('title') or ''}）：{text}")
    return out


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

    def _http(self, path: str, params: dict) -> Any:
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

    def _recent_text(self, budget: int) -> str:
        minutes = int(self.window.total_seconds() // 60)
        rows = self.recent()
        if not rows:
            return f"最近 {minutes} 分钟没有对话记录。"
        text = "\n".join(f"{r['start'][11:19]} {r.get('speaker') or '?'}：{r.get('text', '')}" for r in rows)
        if len(text) > budget:  # keep the most recent part
            text = "…\n" + text[-budget:].split("\n", 1)[-1]
        return f"最近 {minutes} 分钟的对话转写（实时识别，可能有错字；'我'是主人）：\n{text}"

    def _history(self, keywords: list[str], today: dt.date) -> list[str]:
        convs: dict[str, dict] = {}
        for kw in keywords:
            for c in self._fetch("/api/search", {"q": kw, "limit": PER_KEYWORD}):
                convs.setdefault(c["id"], c)
        if not convs:
            return [f"历史对话里没搜到「{'」「'.join(keywords)}」（搜索按原文连续字匹配，可以换更短的词或同义词再查）。"]
        lines = [f"历史对话里搜「{'」「'.join(keywords)}」的结果，新的在前；同一件事前后说法不同时以最新的为准（'我'是主人）："]
        for c in sorted(convs.values(), key=lambda c: c["start"], reverse=True)[:MAX_CONVS]:
            s = c.get("summary") or {}
            day = c["start"][:10]
            lines.append(f"- {day[5:]}（{_ago(day, today)}）{c['start'][11:16]}「{s.get('title') or '无标题'}」{s.get('summary') or ''}")
            lines += _points(s, keywords)
            rows = self._fetch(f"/api/conversation/{c['id']}", {}).get("rows") or []
            hits = [r for r in rows if any(k.lower() in (r.get("text") or "").lower() for k in keywords)]
            lines += [f"    {r['start'][11:19]} {r.get('speaker') or '?'}：{r.get('text', '')}" for r in hits[:LINES_PER_CONV]]
        return lines

    def _todos(self, today: dt.date) -> list[str]:
        todos = [t for t in self._fetch("/api/todos/due", {}) if not t.get("stale")]
        if not todos:
            return ["主人没有到期未完成的待办。"]
        lines = ["主人到今天为止到期、还没标完成的待办："]
        for t in todos:
            hint = (t.get("done_hint") or {}).get("quote")
            lines.append(f"- {t.get('text')}（截止 {t['due_date'][5:]} {t.get('due') or ''}；{_ago(t['at'][:10], today)}在「{t.get('title') or ''}」里说的"
                         + (f"；后来有人说过「{hint}」，可能已经做了" if hint else "") + "）")
        return lines

    def _day(self, day: dt.date, today: dt.date) -> list[str]:
        convs = self._fetch("/api/conversations", {"date": day.isoformat()})
        lines = [f"{day.isoformat()[5:]}（{_ago(day.isoformat(), today)}）的对话 {len(convs)} 段："]
        for c in sorted(convs, key=lambda c: c["start"]):
            s = c.get("summary") or {}
            lines.append(f"- {c['start'][11:16]}「{s.get('title') or '无标题'}」{s.get('summary') or ''}")
        return lines

    def _away(self, today: dt.date) -> list[str]:
        """Today's and yesterday's conversations without 我: what was said while the owner was away."""
        lines = []
        for day in (today, today - dt.timedelta(days=1)):
            for c in sorted(self._fetch("/api/conversations", {"date": day.isoformat()}), key=lambda c: c["start"], reverse=True):
                # A conversation still in progress has no id or participants yet: the recent-window transcript covers it.
                if c.get("id") and "我" not in (c.get("participants") or []):
                    s = c.get("summary") or {}
                    lines.append(f"- {c['start'][5:10]}（{_ago(c['start'][:10], today)}）{c['start'][11:16]} {'、'.join(c.get('participants') or [])}"
                                 f"「{s.get('title') or '无标题'}」{s.get('summary') or ''}")
                    # The whole transcript: these are the messages left, and a summary may drop one.
                    rows = self._fetch(f"/api/conversation/{c['id']}", {}).get("rows") or []
                    lines += [f"    {r['start'][11:19]} {r.get('speaker') or '?'}：{r.get('text', '')}" for r in rows]
        return ["今天和昨天主人不在场时（参与者里没有'我'）的对话，新的在前：" if lines else "今天和昨天没有主人不在场的对话。", *lines]

    def __call__(self, question: str, keywords: list[str] | str | None = None) -> str:
        if isinstance(keywords, str):
            keywords = keywords.replace("，", " ").replace(",", " ").split()
        keywords = [k.strip() for k in keywords or [] if k and k.strip()][:MAX_KEYWORDS]
        today = self._now().date()
        parts = []
        if keywords:
            parts.append(self._history(keywords, today))
        if any(w in question for w in TODO_WORDS):
            parts.append(self._todos(today))
        if "不在" in question:
            parts.append(self._away(today))
        if any(w in question for w in OVERVIEW_WORDS):
            parts += [self._day(today - dt.timedelta(days=n), today) for w, n in DAY_WORDS.items() if w in question]
        # The recent window keeps at least half the budget; history sections share the rest.
        budget = self.max_chars // (2 * len(parts)) if parts else 0
        return "\n\n".join([_cap(p, budget) for p in parts] + [self._recent_text(self.max_chars - budget * len(parts))])
