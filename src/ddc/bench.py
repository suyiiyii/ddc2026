"""Regression benchmark: fixed sim scenarios, judged with the sim's ground truth.

    python -m ddc.bench                                   # every scenario in bench/scenarios/
    python -m ddc.bench --only real-owner --repeat 3
    python -m ddc.bench --compare bench/results/<old>.json

A scenario (``bench/scenarios/<name>.json``) is a scene (``scene`` / ``seed`` / ``perception``, as for
``ddc.assistant``) plus utterances handled in order in one session, each with checks on where objects
really ended up. Every utterance must also end with nothing in the hand, the arm parked and no error.
Only the benchmark reads ground truth (``SimWorld.object_pose``); the agent sees what the real rig would.

Each run writes ``runs/<time>/`` (``python -m ddc.trace``) and the whole benchmark
``bench/results/<time>-<git sha>.json``.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SCENARIOS = ROOT / "bench" / "scenarios"
RESULTS = ROOT / "bench" / "results"
# Base-frame boxes (x0, x1, y0, y1) an object's centre must end in. "user" is the agent's user zone
# (agent.py at 01a37e5: centre 0.365, 0; rows ±1.5 x 3.5 cm, columns ±1.5 x 10 cm) with ~1 cm slack;
# image down = base +x (towards the user), image right = base +y.
REGIONS = {
    "user": (0.305, 0.425, -0.16, 0.16),
    "user_top_right": (0.305, 0.375, 0.05, 0.16),  # 我的右上角: the user zone's right end, its upper (arm-side) rows
}
PARK_TOL = 0.05  # rad, as the agent's settle


def load(path: Path) -> dict:
    """One scenario file, validated so a typo fails before a 10-minute run."""
    s = json.loads(path.read_text(encoding="utf-8"))
    s.setdefault("name", path.stem)
    s.setdefault("seed", None)
    s.setdefault("perception", "world")
    assert s.get("scene") in ("default", "tools", "real", "clutter"), f"{path}: scene"
    assert s.get("utterances"), f"{path}: no utterances"
    for u in s["utterances"]:
        assert u.get("text"), f"{path}: utterance without text"
        for c in u.get("checks", []):
            assert (("in" in c and c["in"] in REGIONS and "obj" in c) or ("away" in c and c.get("from")) or len(c.get("line", [])) >= 3
                    or ("near" in c and c.get("to")) or c.get("still") or "back" in c or c.get("reply")), f"{path}: bad check {c}"
    return s


def objects(s: dict) -> set[str]:
    """Every sim body a scenario's checks look at (snapshotted at the start and before each utterance)."""
    out = set()
    for u in s["utterances"]:
        for c in u.get("checks", []):
            for k in ("obj", "away", "near", "to", "back"):
                if isinstance(c.get(k), str):
                    out.add(c[k])
            out.update(c.get("from", []) + c.get("line", []) + c.get("still", []))
    return out


def judge(check: dict, pos, *, before: dict | None = None, start: dict | None = None, reply: str = "") -> str | None:
    """Why ``check`` failed, or None. ``pos(name)`` is an object's true base-frame position; ``before`` / ``start``:
    positions before this utterance / at the scenario start; ``reply``: what the agent said."""
    xy = lambda a, b: float(np.linalg.norm(np.asarray(a)[:2] - np.asarray(b)[:2]))
    if "near" in check:
        d, lim = xy(pos(check["near"]), pos(check["to"])), check.get("max", 0.12)
        return None if d <= lim else f"{check['near']} 离 {check['to']} {d:.3f} m，超过 {lim}"
    if "still" in check:  # 没乱动: the listed objects are where they were before this utterance
        moved = {o: v for o in check["still"] if (v := xy(pos(o), before[o])) > check.get("tol", 0.02)}
        return None if not moved else "动了不该动的：" + "、".join(f"{o} {v:.3f} m" for o, v in moved.items())
    if "back" in check:  # 放回去: near where it was at the scenario start
        d, lim = xy(pos(check["back"]), start[check["back"]]), check.get("tol", 0.05)
        return None if d <= lim else f"{check['back']} 没放回原处：差 {d:.3f} m"
    if "reply" in check:  # the reply names the reason: any one of the words
        return None if any(w in reply for w in check["reply"]) else "回复没说原因（" + "/".join(check["reply"]) + "）"
    if "in" in check:
        p, (x0, x1, y0, y1) = pos(check["obj"]), REGIONS[check["in"]]
        return None if x0 <= p[0] <= x1 and y0 <= p[1] <= y1 else f"{check['obj']} 不在 {check['in']}：({p[0]:.3f}, {p[1]:.3f})"
    if "away" in check:
        p, lim = pos(check["away"]), check.get("min", 0.08)
        d = {o: float(np.linalg.norm(pos(o)[:2] - p[:2])) for o in check["from"]}
        near = {o: v for o, v in d.items() if v < lim}
        return None if not near else f"{check['away']} 离 " + "、".join(f"{o} {v:.3f}" for o, v in near.items()) + f" 不到 {lim} m"
    xy = np.array([pos(o)[:2] for o in check["line"]])
    c = xy - xy.mean(0)
    off = np.abs(c @ np.linalg.svd(c)[2][1])  # distance from the best-fit line
    gap = min(np.linalg.norm(a - b) for i, a in enumerate(xy) for b in xy[i + 1 :])
    if off.max() > check.get("tol", 0.02):
        return f"没排成一条线：偏离 {off.max():.3f} m"
    return None if gap >= check.get("gap", 0.04) else f"排得太挤：最近两个相距 {gap:.3f} m"


@contextlib.contextmanager
def committed_clutter_layout():
    """Clutter scenes exactly as committed in ``CLUTTER_CACHE``, on any machine. The cache key hashes the spawn
    poses' repr, which differs off the Mac (x86 float noise), so Linux re-settled seed 7 with objects up to 11 cm
    elsewhere than the layout the scenarios were picked on, and rewrote the file. Bench-only: the app never sees this."""
    from .sim import scene as sc

    settle, objects_ = sc._settle, sc.clutter_objects

    def settled(objs, seed):
        path = sc.CLUTTER_CACHE / f"seed_{seed}.json"
        return json.loads(path.read_text())["poses"] if path.exists() else settle(objs, seed)

    sc._settle, sc.clutter_objects = settled, lambda seed=sc.CLUTTER_SEED, cache=True: objects_(seed, cache=False)
    try:
        yield
    finally:
        sc._settle, sc.clutter_objects = settle, objects_


def run_scenario(s: dict, rep: int = 0) -> dict:
    """Open the sim rig, build the agent the way ``ddc.assistant`` does, handle every utterance."""
    from .assistant import build_agent
    from .backend import open_rig
    from .runlog import RunLog

    root = logging.getLogger()
    handlers = list(root.handlers)
    with committed_clutter_layout():
        rig = open_rig("sim", scene=s["scene"], seed=s["seed"])
    agent = None
    try:
        rig.world.settle(0.3)
        rl = RunLog.create()
        agent = build_agent(rig, s["perception"], runlog=rl)
        t0 = time.monotonic()
        named = agent.world.wait_named(60) if agent.fast is not None else True
        out = {"scenario": s["name"], "rep": rep, "run_dir": str(rl.path), "naming_s": round(time.monotonic() - t0, 2),
               "named": named, "utterances": []}
        pos = lambda name: rig.world.object_pose(name)[:3, 3].copy()  # ground truth: the bench only
        start = {o: pos(o) for o in objects(s)}
        for i, u in enumerate(s["utterances"]):
            before, error = {o: pos(o) for o in objects(s)}, None
            try:
                reply = agent.handle(u["text"])
            except Exception as e:  # noqa: BLE001 - record it and go on with the next utterance
                reply, error = "", f"{type(e).__name__}: {e}"
            out["utterances"].append(score(i, u, reply, error, agent.summary, pos, agent, rl.path, before=before, start=start))
            out["utterances"][-1]["tags"] = s.get("tags", []) + u.get("tags", [])
            r = out["utterances"][-1]
            print(f"  [{s['name']}#{rep} {i}] {'OK ' if r['ok'] else 'FAIL'} {r['seconds']:.1f} s，{r['llm_rounds']} 轮：{u['text']}"
                  + ("" if r["ok"] else f"  — {'；'.join(r['failures'])}"), flush=True)
        return out
    finally:
        if agent is not None and agent.namer is not None:
            agent.namer.close()
        rig.close()
        for h in root.handlers[:]:  # RunLog.create adds a run.log handler per run: keep runs apart
            if h not in handlers:
                root.removeHandler(h)
                h.close()


def score(i: int, u: dict, reply: str, error: str | None, summary: dict, pos, agent, run_dir: Path | None,
          before: dict | None = None, start: dict | None = None) -> dict:
    failures = [error] if error else []
    failures += [f for c in u.get("checks", []) if (f := judge(c, pos, before=before, start=start, reply=reply))]
    if agent.m.state()["holding"]:
        failures.append("手里还拿着东西")
    park = agent.skills.poses.get("park")
    if park is not None and np.max(np.abs(agent.skills.arm.joint_angles() - park)) > PARK_TOL:
        failures.append("机械臂没回 park")
    tools = summary.get("tools", {})
    return {"i": i, "text": u["text"], "ok": not failures, "failures": failures, "reply": reply,
            "seconds": summary.get("total_s", 0.0), "llm_rounds": summary.get("llm", {}).get("agent", {}).get("n", 0),
            "tool_calls": sum(t["n"] for t in tools.values()), "tool_errors": tool_errors(run_dir, i),
            "summary": {k: v for k, v in summary.items() if k != "text"}}


def tool_errors(run_dir: Path | None, i: int) -> list[str]:
    """Failed tool calls of utterance ``i`` from ``events.jsonl`` (why the agent struggled, not the verdict)."""
    p = run_dir / "events.jsonl" if run_dir else None
    if p is None or not p.exists():
        return []
    uid = f"u{i + 1:03d}"
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        e = json.loads(line)
        if e["utterance_id"] == uid and e["step"] == "tool" and not e["result"].get("ok", True):
            out.append(f"{e['name']}({json.dumps(e['args'], ensure_ascii=False)}): {e['result'].get('error') or e['result'].get('reason') or ''}"[:200])
    return out


def rows(result: dict) -> dict[tuple[str, int], dict]:
    """Per (scenario, utterance): success count, runs and means over repeats."""
    acc: dict[tuple[str, int], list[dict]] = {}
    for run in result["runs"]:
        for u in run["utterances"]:
            acc.setdefault((run["scenario"], u["i"]), []).append(u)
    return {k: {"text": v[0]["text"], "ok": sum(u["ok"] for u in v), "n": len(v),
                "seconds": float(np.mean([u["seconds"] for u in v])), "rounds": float(np.mean([u["llm_rounds"] for u in v])),
                "tools": float(np.mean([u["tool_calls"] for u in v])),
                "why": next((u["failures"][0] for u in v if u["failures"]), "")} for k, v in acc.items()}


def table(result: dict) -> str:
    r = rows(result)
    lines = ["场景 / 句子 | 成功 | 耗时 s | 对话轮数 | 工具次数 | 失败原因（第一条）", "---|---|---|---|---|---"]
    lines += [f"{s}#{i} {v['text']} | {v['ok']}/{v['n']} | {v['seconds']:.1f} | {v['rounds']:.1f} | {v['tools']:.1f} | {v['why']}"
              for (s, i), v in r.items()]
    ok, n = sum(v["ok"] for v in r.values()), sum(v["n"] for v in r.values())
    lines.append(f"合计 | {ok}/{n} | {sum(v['seconds'] for v in r.values()):.1f} | {sum(v['rounds'] for v in r.values()):.1f} | "
                 f"{sum(v['tools'] for v in r.values()):.1f} |")
    return "\n".join(lines)


def compare(old: dict, new: dict) -> str:
    a, b = rows(old), rows(new)
    lines = [f"对比：旧 {old.get('sha')} → 新 {new.get('sha')}",
             "场景 / 句子 | 成功 旧→新 | 耗时 s 旧→新 | 对话轮数 旧→新", "---|---|---|---"]
    for k in [*a, *(k for k in b if k not in a)]:
        x, y = a.get(k), b.get(k)
        f = lambda v, key, fmt: "—" if v is None else format(v[key], fmt)
        ok = lambda v: "—" if v is None else f"{v['ok']}/{v['n']}"
        lines.append(f"{k[0]}#{k[1]} {(y or x)['text']} | {ok(x)} → {ok(y)} | {f(x, 'seconds', '.1f')} → {f(y, 'seconds', '.1f')} | "
                     f"{f(x, 'rounds', '.1f')} → {f(y, 'rounds', '.1f')}")
    return "\n".join(lines)


def git_sha() -> str:
    def git(*a):
        return subprocess.run(["git", *a], check=False, cwd=ROOT, capture_output=True, text=True).stdout.strip()

    sha = git("rev-parse", "--short", "HEAD") or "nogit"
    return sha + ("-dirty" if git("status", "--porcelain", "--untracked-files=no") else "")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", action="append", default=[], help="scenario name (repeatable); default all")
    ap.add_argument("--repeat", type=int, default=1, help="runs of each scenario, each from a fresh scene")
    ap.add_argument("--compare", type=Path, nargs="+", help="earlier results JSON(s) to print a before/after table against")
    ap.add_argument("--scenarios", type=Path, default=SCENARIOS)
    ap.add_argument("--out", type=Path, help="results JSON (default bench/results/<time>-<sha>.json); scripts/bench_matrix.py sets it")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    root = logging.getLogger()
    root.handlers[0].setLevel(logging.WARNING)  # the terminal gets the table; run.log keeps INFO

    scenarios = [load(p) for p in sorted(args.scenarios.glob("*.json"))]
    if args.only:
        missing = set(args.only) - {s["name"] for s in scenarios}
        if missing:
            ap.error(f"unknown scenario {', '.join(sorted(missing))}")
        scenarios = [s for s in scenarios if s["name"] in args.only]
    result = {"sha": git_sha(), "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "argv": sys.argv[1:] if argv is None else argv, "runs": []}
    t0 = time.monotonic()
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = args.out or RESULTS / f"{time.strftime('%Y%m%d-%H%M%S')}-{result['sha']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    for s in scenarios:
        for rep in range(args.repeat):
            print(f"== {s['name']} ({s['scene']}, seed {s['seed']}, {s['perception']}) #{rep}", flush=True)
            result["runs"].append(run_scenario(s, rep))
            result["seconds"] = round(time.monotonic() - t0, 1)
            path.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")  # each run: a kill keeps the rest
    print(table(result))
    if args.compare:
        print()
        old = [json.loads(p.read_text(encoding="utf-8")) for p in args.compare]  # several: e.g. one file per --only run
        print(compare({"sha": ",".join(dict.fromkeys(o["sha"] for o in old)), "runs": [r for o in old for r in o["runs"]]}, result))
    print(f"\n结果：{path}（共 {result['seconds']:.0f} s）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
