"""Scheme comparison matrix: schemes (sets of env vars) x scenarios x repeats, run in parallel, ranked.

    python scripts/bench_matrix.py bench/matrix/models.json                 # every scheme, every scenario
    python scripts/bench_matrix.py bench/matrix/models.json --schemes base,glm --only real-owner --repeat 1 --jobs 4
    python scripts/bench_matrix.py bench/matrix/models.json --dry-run       # list the jobs (and skipped schemes)
    python scripts/bench_matrix.py --report bench/results/matrix-<time>     # re-rank finished (or killed) runs

Config (JSON): ``{"repeat": 2, "jobs": 8, "scenarios": [...] (default all), "env": {shared env},
"schemes": {"<name>": {"env": {...}, "note": "...", "needs": ["DDC_FAST"]}}}``. A scheme whose ``needs``
names an env var that ``src/ddc`` does not read yet is skipped (placeholders for switches still on a branch).

Every job is one ``python -m ddc.bench --only <scenario>`` process under ``nice -n 10`` with its own
``DDC_RUNS_DIR`` and results file ``<out>/<scheme>/<scenario>-<rep>.json``; ``<out>/summary.md`` and
``summary.json`` hold the ranking (success rate, then seconds per utterance).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ddc import bench  # noqa: E402

JOB_TIMEOUT_S = 40 * 60
RATE_LIMIT_RETRIES = 3  # a run where a 429 got through the transport's own retries (naming too) says nothing about the scheme
# failure text (bench.judge / score) -> category, first match wins
CATEGORIES = [("没放到位", r"不在 |没放回|超过 |没排成|太挤|不到 .* m"), ("乱动", r"动了不该动"), ("没说原因", r"回复没说原因"),
              ("手里有东西", r"手里还拿着"), ("没回 park", r"没回 park"), ("限流", r"429|Too Many Requests"), ("异常", r"Error|Exception|Timeout|超时")]


def category(failure: str) -> str:
    return next((c for c, pat in CATEGORIES if re.search(pat, failure)), "其他")


def available(var: str) -> bool:
    """Whether the app reads ``var`` (a scheme switch merged to this checkout)."""
    return any(var in p.read_text(encoding="utf-8") for p in (ROOT / "src" / "ddc").rglob("*.py") if p.name != "bench.py")


def jobs(cfg: dict, schemes: list[str], only: list[str], repeat: int, out: Path) -> tuple[list[dict], dict[str, str]]:
    names = only or cfg.get("scenarios") or [p.stem for p in sorted(bench.SCENARIOS.glob("*.json"))]
    for n in names:
        bench.load(bench.SCENARIOS / f"{n}.json")  # a typo fails now, not after an hour
    todo, skipped = [], {}
    for sn in schemes:
        sch = cfg["schemes"][sn]
        if missing := [v for v in sch.get("needs", []) if not available(v)]:
            skipped[sn] = f"代码里还没有 {', '.join(missing)}"
            continue
        env = {**cfg.get("env", {}), **sch.get("env", {})}
        todo += [{"scheme": sn, "scenario": n, "rep": r, "env": env, "out": out / sn / f"{n}-{r}.json",
                  "runs": out / "runs" / sn / f"{n}-{r}"} for r in range(repeat) for n in names]
    # first repeat of everything before any second one, scenario by scenario across schemes: a cut-short matrix still compares
    todo.sort(key=lambda j: (j["rep"], names.index(j["scenario"])))
    return todo, skipped


def rate_limited(runs: Path) -> bool:
    return any("429" in (json.loads(line).get("error") or "") for p in runs.glob("*/llm.jsonl")
               for line in p.read_text(encoding="utf-8").splitlines())


def run(job: dict, threads: int) -> int:
    """One job; rerun (after a pause) while the gateway rate-limited it, the limited attempt's run dirs kept aside."""
    for attempt in range(RATE_LIMIT_RETRIES + 1):
        rc = run_once(job, threads)
        if rc != 0 or not rate_limited(job["runs"]) or attempt == RATE_LIMIT_RETRIES:
            return rc
        job["out"].unlink()
        n = next(i for i in range(1000) if not job["runs"].with_name(f"{job['runs'].name}.429-{i}").exists())
        job["runs"].rename(job["runs"].with_name(f"{job['runs'].name}.429-{n}"))
        print(f"  {job['scheme']} / {job['scenario']}#{job['rep']}: 429，{60 * (attempt + 1)} s 后重跑", flush=True)
        time.sleep(60 * (attempt + 1))
    return rc


def run_once(job: dict, threads: int) -> int:
    if job["out"].exists():  # resume: a finished job is not paid for twice
        return 0
    job["out"].parent.mkdir(parents=True, exist_ok=True)
    job["runs"].mkdir(parents=True, exist_ok=True)
    # llvmpipe (LP_*) and BLAS spawn a thread per core in every process: 10 sims took a 48-core host to load 270
    env = {**os.environ, **{k: str(threads) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "LP_NUM_THREADS")},
           **{k: str(v) for k, v in job["env"].items()}, "DDC_RUNS_DIR": str(job["runs"]),
           "PYTHONPATH": str(ROOT / "src")}  # this checkout's code, not wherever the venv's editable install points
    tmp = job["out"].with_suffix(".part.json")
    cmd = ["nice", "-n", "10", sys.executable, "-m", "ddc.bench", "--only", job["scenario"], "--out", str(tmp)]
    t0 = time.monotonic()
    with open(job["runs"] / "bench.log", "w", encoding="utf-8") as log:
        try:
            rc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=JOB_TIMEOUT_S).returncode
        except subprocess.TimeoutExpired:
            rc = -1
    if rc == 0 and tmp.exists():
        tmp.rename(job["out"])
    print(f"[{time.strftime('%H:%M:%S')}] {job['scheme']} / {job['scenario']}#{job['rep']}: rc {rc}, {time.monotonic() - t0:.0f} s", flush=True)
    return rc


def collect(out: Path) -> dict[str, list[dict]]:
    """scheme -> utterance results (each with scenario, rep); killed jobs' ``.part.json`` count for what they finished."""
    acc: dict[str, list[dict]] = {}
    for p in sorted(out.glob("*/*.json")):
        res = json.loads(p.read_text(encoding="utf-8"))
        rep = int(p.name.split(".")[0].rsplit("-", 1)[1])
        for r in res["runs"]:
            acc.setdefault(p.parent.name, []).extend({**u, "scenario": r["scenario"], "rep": rep} for u in r["utterances"])
    return acc


def usage(out: Path) -> dict[str, dict]:
    """scheme -> model calls from every run's ``llm.jsonl`` (the slow layer names in the background, outside utterances)."""
    acc: dict[str, dict] = {}
    for p in out.glob("runs/*/*/*/llm.jsonl"):
        a = acc.setdefault(p.parts[-4], {"calls": Counter(), "tokens": 0, "errors": 0})
        for line in p.read_text(encoding="utf-8").splitlines():
            e = json.loads(line)
            a["calls"][f"{e['purpose']}:{e['model']}"] += 1
            a["tokens"] += (e.get("usage") or {}).get("total_tokens") or 0
            a["errors"] += bool(e.get("error"))
    return {k: {**v, "calls": dict(v["calls"])} for k, v in acc.items()}


def summarize(acc: dict[str, list[dict]], cfg: dict | None = None, usage: dict | None = None) -> tuple[str, list[dict]]:
    rows = []
    for sn, us in acc.items():
        rate = lambda xs: (sum(u["ok"] for u in xs), len(xs))
        tags = sorted({t for u in us for t in u.get("tags", [])})
        fails = Counter(category(f) for u in us for f in u["failures"])
        rows.append({"scheme": sn, "ok": rate(us), **{f"tag:{t}": rate([u for u in us if t in u.get("tags", [])]) for t in tags},
                     "seconds": sum(u["seconds"] for u in us) / len(us), "rounds": sum(u["llm_rounds"] for u in us) / len(us),
                     "failures": dict(fails.most_common()), "llm": (usage or {}).get(sn, {}), "env": ((cfg or {}).get("schemes", {}).get(sn) or {}).get("env", {})})
    rows.sort(key=lambda r: (-r["ok"][0] / max(r["ok"][1], 1), r["seconds"]))
    tags = sorted({k for r in rows for k in r if k.startswith("tag:")})
    pct = lambda x: f"{x[0]}/{x[1]} ({100 * x[0] / x[1]:.0f}%)" if x and x[1] else "—"
    lines = ["排名 | 方案 | 总成功 | " + " | ".join(t[4:] for t in tags) + " | 每句耗时 s | 对话轮数 | 模型调用（次 / 千 token / 出错） | 失败原因",
             "---|---|---|" + "---|" * len(tags) + "---|---|---|---"]
    for i, r in enumerate(rows, 1):
        lines.append(f"{i} | {r['scheme']} | {pct(r['ok'])} | " + " | ".join(pct(r.get(t)) for t in tags)
                     + f" | {r['seconds']:.1f} | {r['rounds']:.1f} | {sum(r['llm'].get('calls', {}).values())} / {r['llm'].get('tokens', 0) / 1000:.0f} / {r['llm'].get('errors', 0)} | "
                     + "、".join(f"{k} {v}" for k, v in r["failures"].items()))
    return "\n".join(lines), rows


def per_scenario(acc: dict[str, list[dict]]) -> str:
    """scheme x scenario success, to see where a scheme wins or loses."""
    scen = sorted({u["scenario"] for us in acc.values() for u in us})
    lines = ["方案 | " + " | ".join(scen), "---|" + "---|" * len(scen)]
    for sn, us in acc.items():
        cell = lambda s: (lambda xs: f"{sum(u['ok'] for u in xs)}/{len(xs)}" if xs else "—")([u for u in us if u["scenario"] == s])
        lines.append(f"{sn} | " + " | ".join(cell(s) for s in scen))
    return "\n".join(lines)


def report(out: Path, cfg: dict | None = None) -> str:
    acc = collect(out)
    text, rows = summarize(acc, cfg, usage(out))
    text += "\n\n" + per_scenario(acc)
    (out / "summary.md").write_text(text + "\n", encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return text


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", type=Path, nargs="?")
    ap.add_argument("--schemes", help="comma-separated scheme names (default all in the config)")
    ap.add_argument("--only", action="append", default=[], help="scenario (repeatable; default the config's list or all)")
    ap.add_argument("--repeat", type=int)
    ap.add_argument("--jobs", type=int, help="parallel bench processes (default the config's, else 8)")
    ap.add_argument("--out", type=Path, help="default bench/results/matrix-<time>; an existing one resumes (finished jobs skipped)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--report", type=Path, help="only re-rank an existing matrix directory")
    args = ap.parse_args(argv)
    if args.report:
        print(report(args.report, json.loads(p.read_text()) if (p := args.report / "config.json").exists() else None))
        return 0
    if args.config is None:
        ap.error("config required")
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    schemes = args.schemes.split(",") if args.schemes else list(cfg["schemes"])
    if unknown := set(schemes) - set(cfg["schemes"]):
        ap.error(f"unknown scheme {', '.join(sorted(unknown))}")
    out = args.out or bench.RESULTS / f"matrix-{time.strftime('%Y%m%d-%H%M%S')}"
    n_jobs = args.jobs or cfg.get("jobs", 8)
    todo, skipped = jobs(cfg, schemes, args.only, args.repeat or cfg.get("repeat", 1), out)
    for sn, why in skipped.items():
        print(f"跳过 {sn}：{why}")
    print(f"{len(todo)} 个任务，并行 {n_jobs}，输出 {out}")
    if args.dry_run:
        for j in todo:
            print(f"  {j['scheme']} / {j['scenario']}#{j['rep']}  " + " ".join(f"{k}={v}" for k, v in j["env"].items()))
        return 0
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({**cfg, "argv": sys.argv[1:] if argv is None else argv, "sha": bench.git_sha()},
                                                ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    threads = max(1, min(4, (os.cpu_count() or 8) // n_jobs))
    t0 = time.monotonic()
    with ThreadPoolExecutor(n_jobs) as pool:
        rcs = list(pool.map(lambda j: run(j, threads), todo))
    print(f"\n{len(todo)} 个任务，{sum(rc != 0 for rc in rcs)} 个失败，共 {time.monotonic() - t0:.0f} s\n")
    print(report(out, cfg))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
