"""Build a fictional alldayrec live.db from the scenario scripts (persona.json, scenarios/d*.json).

Sentences and conversations are written with the server's own db module; every summary, the todo resolve pass after
it (todo_auto.py: todos a later conversation shows done) and the daily recaps are written by the server's own code against the LLM_* endpoint (OpenAI-compatible, base URL ending in /v1). Each
model answer is cached in --cache by its full request, so a rerun with the same anchor makes no calls; another anchor
changes the dates in the prompts and so makes new calls (≈ two per conversation plus one per recap day).

    cd <alldayrec>/server && LLM_BASE_URL=... LLM_API_KEY=... LLM_MODEL=... \\
        uv run --no-sync python <this dir>/build.py --anchor 2026-12-07 --out <dir>/live.db

--anchor is the demo day (offset 0); scenario files hold offsets in days and HH:MM, never dates. Writes beside the db:
index.json (scenario key -> conversation id, time, scenes) and truth.json (who each anonymous label really is).
"""
import argparse
import asyncio
import datetime as dt
import hashlib
import json
import os
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, os.getcwd())  # run from the alldayrec server dir
from alldayrec import db, recap, summary, todo_auto  # noqa: E402

TERMS = ["ESP32-S3", "有求臂应", "小臂", "XH2.5", "PETG", "PLA", "洞洞板", "斜口钳", "尖嘴钳", "吸锡带", "示波器探头"]
SCENES = [f"A{i}" for i in range(1, 13)]
LLM = {"calls": 0, "hits": 0}


def load():
    persona = json.loads((HERE / "persona.json").read_text())
    days = sorted((json.loads(p.read_text()) for p in (HERE / "scenarios").glob("d*.json")), key=lambda d: d["offset"])
    return persona, days


def rows_of(conv: dict, day: dt.date, key: str, device: str) -> list[dict]:
    """A conversation's lines as sentence rows: ~4 characters a second, short gaps, "+N" an N-second pause."""
    rng = random.Random(key)
    h, m = map(int, conv["at"].split(":"))
    t = dt.datetime.combine(day, dt.time(h, m)) + dt.timedelta(seconds=rng.uniform(0, 50))
    out = []
    for line in conv["lines"]:
        if re.fullmatch(r"\+\d+", line):
            t += dt.timedelta(seconds=int(line[1:]))
            continue
        who, text = line.split(": ", 1)
        assert who == "我" or re.fullmatch(r"S\d", who) or who in NAMES, f"{key}: unknown speaker {who}"
        end = t + dt.timedelta(seconds=0.35 + 0.28 * len(text) + rng.uniform(-0.2, 0.4))
        iso = lambda x: x.isoformat(timespec="milliseconds")
        out.append({"id": "f" + t.strftime("%Y%m%d%H%M%S") + f"{t.microsecond // 1000:03d}", "start": iso(t), "end": iso(end),
                    "speaker": who, "speaker_confidence": round(rng.uniform(0.62, 0.8) if who.startswith("S") else rng.uniform(0.78, 0.93), 3),
                    "text": text, "source": device, "engine": "qwen", "shown_at": iso(end + dt.timedelta(seconds=rng.uniform(1.5, 4)))})
        t = end + dt.timedelta(seconds=rng.uniform(0.4, 1.8))
    return out


def cached_complete(cache: Path):
    orig = summary.complete

    async def complete(messages, timeout=300, kind="summary", **extra):
        key = hashlib.sha256(json.dumps([os.environ["LLM_MODEL"], kind, messages, extra], ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        f = cache / f"{key}.json"
        if f.exists():
            LLM["hits"] += 1
            return tuple(json.loads(f.read_text()))
        LLM["calls"] += 1
        res, raw = await orig(messages, timeout, kind, **extra)
        f.write_text(json.dumps([res, raw], ensure_ascii=False))
        return res, raw
    return complete


async def summarize_all(convs: list[dict], par: int):
    sem = asyncio.Semaphore(par)
    tags: dict[str, int] = {}

    async def one(c):
        async with sem:
            rows = db.sentences(c["start"], c["end"], inclusive=True, source=c["device"])
            known = [t for t, _ in sorted(tags.items(), key=lambda kv: -kv[1])][:60]
            for delay in (10, 60, 120, None):  # HTTP error (429), a reply that is not JSON: try again, as the server's worker
                try:
                    return await summary.summarize(c, rows, known)
                except Exception as e:
                    print(f"summary {c['id']}: {e!r}", flush=True)
                    if delay is None:
                        raise
                    await asyncio.sleep(delay)

    for day in sorted({c["start"][:10] for c in convs}):  # a day's tags known to the next day, as tag_counts on the server
        todo = [c for c in convs if c["start"][:10] == day]
        for s in await asyncio.gather(*map(one, todo)):
            db.put_summary(s)
            for t in s.get("tags") or []:
                tags[t] = tags.get(t, 0) + 1
            print(f"{s['conversation']} {s.get('title')!r}", flush=True)
        for c in todo:  # in time order, as the server's worker does after each summary (summaries.resolve_todos)
            await resolve(c)


async def resolve(c: dict):
    """The todos this conversation shows done, dropped or the same as an earlier one (todo_auto.py)."""
    rows = [r for r in db.sentences(c["start"], c["end"], inclusive=True, source=c["device"]) if r.get("text")]
    cands, own = todo_auto.candidates(c)
    if not rows or not cands:
        return
    for delay in (10, 60, None):
        try:
            res, raw = await todo_auto.call(c, rows, cands, own)
            break
        except Exception as e:
            print(f"resolve {c['id']}: {e!r}", flush=True)
            if delay is None:
                return  # as the server: a failed resolve is logged, the todos stay open
            await asyncio.sleep(delay)
    took = todo_auto.keep(c, rows, cands, own, res, raw)
    print(f"resolve {c['id']}: " + "; ".join(f"{r['kind']} {r['todo']}" for r in took), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--anchor", default="2026-12-07", help="the demo day (offset 0), YYYY-MM-DD")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache", type=Path, default=HERE / ".cache")
    ap.add_argument("--par", type=int, default=4)
    ap.add_argument("--no-llm", action="store_true", help="sentences and conversations only")
    a = ap.parse_args()
    persona, days = load()
    global NAMES
    NAMES = {t["label"] for t in persona["teammates"]}
    device, anchor = persona["device"], dt.date.fromisoformat(a.anchor)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    for p in (a.out, Path(f"{a.out}-wal"), Path(f"{a.out}-shm")):
        p.unlink(missing_ok=True)
    db.open_db(a.out.resolve())

    index, truth, seen = [], {}, set()
    with db.tx() as c:
        for d in days:
            day = anchor + dt.timedelta(days=d["offset"])
            for n, conv in enumerate(sorted(d["conversations"], key=lambda x: x["at"]), 1):
                key = f"d{d['offset']}-{n}"
                rows = rows_of(conv, day, key, device)
                cid = "c" + rows[0]["start"][:19].replace("-", "").replace(":", "").replace("T", "")
                db.insert_sentences(c, rows)
                db.insert_conversation(c, {"id": cid, "start": rows[0]["start"], "end": rows[-1]["end"],
                                           "participants": sorted({r["speaker"] for r in rows}),
                                           "speech_s": round(sum(db.seconds(r) for r in rows), 1), "sentences": len(rows), "device": device})
                labels = {r["speaker"] for r in rows}
                t = persona["speaker_truth"].get(key, {})
                assert set(t) <= labels and {x for x in labels if x.startswith("S")} <= set(t), f"{key}: truth {t} vs labels {labels}"
                if t:
                    truth[cid] = t
                seen |= set(conv["scenes"])
                index.append({"key": key, "id": cid, "start": rows[0]["start"], "end": rows[-1]["end"], "scenes": conv["scenes"]})
        assert not set(persona["speaker_truth"]) - {"note"} - {x["key"] for x in index}, "truth for a conversation that is not there"
        assert set(SCENES) <= seen, f"scenes not covered: {set(SCENES) - seen}"
        last = max(x["end"] for x in index)
        for k in ("finalized_to", "draft_to"):  # nothing left for a pipeline to redo
            db.put_kv(f"{k}:{device}", last, c)
        now = dt.datetime.now().isoformat(timespec="seconds")
        c.executemany("INSERT OR REPLACE INTO terms VALUES (?, ?)", [(t, now) for t in TERMS])
    (a.out.parent / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=1))
    (a.out.parent / "truth.json").write_text(json.dumps(truth, ensure_ascii=False, indent=1))
    print(f"{len(index)} conversations, {sum(1 for _ in db.conn().execute('SELECT 1 FROM sentences'))} sentences", flush=True)
    if a.no_llm:
        return

    a.cache.mkdir(parents=True, exist_ok=True)
    summary.complete = cached_complete(a.cache)
    asyncio.run(summarize_all(db.conversations(index[0]["start"], "9999"), a.par))
    for d in days:
        if d["offset"] < 0:  # the demo day is still going on: its recap comes the morning after, as on the server
            day = (anchor + dt.timedelta(days=d["offset"])).isoformat()
            r = asyncio.run(recap.make(day))
            db.put_kv(f"recap:{day}", r)
            print(f"recap {day}: {r and r['headline']!r}", flush=True)
    print(f"LLM: {LLM['calls']} calls, {LLM['hits']} cached", flush=True)
    db.conn().execute("PRAGMA journal_mode=DELETE")  # one file to copy; the server turns WAL on again


if __name__ == "__main__":
    main()
