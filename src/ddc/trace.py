"""Replay a run log (``ddc.runlog``) as a timeline.

    python -m ddc.trace runs/20261205-213000          # one line per utterance with its timing summary
    python -m ddc.trace runs/20261205-213000 u002     # everything that happened during u002, in order
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _load(run: Path, name: str) -> list[dict]:
    p = run / f"{name}.jsonl"
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()] if p.exists() else []


def _short(o, n: int = 160) -> str:
    s = o if isinstance(o, str) else json.dumps(o, ensure_ascii=False)
    return s if len(s) <= n else s[: n - 1] + "…"


def utterances(run: Path) -> list[str]:
    out = []
    for e in _load(run, "events"):
        if e["step"] == "user":
            out.append(f"{e['utterance_id']}  {e['text']}")
        elif e["step"] == "summary" and out:
            out[-1] += f"\n      {e['text']}"
    return out


def timeline(run: Path, uid: str) -> list[str]:
    events = [e for e in _load(run, "events") if e["utterance_id"] == uid]
    if not events:
        raise SystemExit(f"{uid}: not in {run}/events.jsonl")
    t0, t1 = events[0]["ts"], events[-1]["ts"]
    rows = [(e["ts"], "event", e) for e in events]
    # Model calls end at ts; background (namer) calls and world changes count if they overlap the utterance.
    rows += [(c["ts"] - c["seconds"], "llm", c) for c in _load(run, "llm") if c["utterance_id"] == uid or (c["utterance_id"] is None and c["ts"] >= t0 and c["ts"] - c["seconds"] <= t1)]
    rows += [(w["ts"], "world", w) for w in _load(run, "world") if w.get("utterance_id") == uid or t0 <= w["ts"] <= t1]
    lines = []
    for ts, kind, r in sorted(rows, key=lambda x: x[0]):
        at = f"{ts - t0:+7.2f}s"
        if kind == "llm":
            usage = r.get("usage") or {}
            tok = f" tokens {usage.get('prompt_tokens', '?')}/{usage.get('completion_tokens', '?')}" if usage else ""
            msg = r["response"] if isinstance(r.get("response"), dict) else {}
            calls = ", ".join(c["function"]["name"] + c["function"].get("arguments", "") for c in msg.get("tool_calls") or [])
            what = r["error"] or calls or msg.get("content") or ""
            images = [p["file"] for m in r["request"] if isinstance(m.get("content"), list) for p in m["content"] if p.get("type") == "image"]
            lines.append(f"{at}  LLM[{r['purpose']}] {r['model']} {r['seconds']:.2f}s{tok}{' img ' + ','.join(map(str, images)) if images else ''} -> {_short(what)}")
        elif kind == "world":
            lines.append(f"{at}  world v{r['version']} {r['kind']} {r.get('id', '')} {r.get('name', '')} {r.get('position_m', '')}")
        else:
            step = r["step"]
            if step in ("user", "reply", "think", "preface"):
                lines.append(f"{at}  {step}: {r['text']}")
            elif step == "tool_start":
                lines.append(f"{at}  -> {r['name']} {_short(r['args'])}")
            elif step == "tool":
                lines.append(f"{at}  <- {r['name']} {r['seconds']:.2f}s {_short(r['result'])}{'  [' + r['frame'] + ']' if r.get('frame') else ''}")
            elif step == "summary":
                lines.append(f"{at}  summary: {r['text']}")
            else:
                lines.append(f"{at}  {step} {_short({k: v for k, v in r.items() if k not in ('ts', 'utterance_id', 'step')})}")
    return lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("utterance", nargs="?")
    args = ap.parse_args(argv)
    lines = timeline(args.run, args.utterance) if args.utterance else utterances(args.run)
    sys.stdout.write("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
