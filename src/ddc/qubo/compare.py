"""The side-by-side for the quantum track, on made-up data only: alldayrec's greedy speakers.cluster (and the
connected components of a model's same-todo pairs) against the best grouping by exhaustive search and the QUBO solved
classically. python -m ddc.qubo.compare [--solver metis] prints the markdown tables of docs/quantum.md.
"""
import argparse
import importlib.util
import time
from pathlib import Path

import numpy as np

from ddc.qubo import cluster as cc

SPEAKERS_PY = Path(__file__).resolve().parents[3] / "vendor/alldayrec/server/alldayrec/speakers.py"


def greedy_module():
    """The vendored speakers.py on its own (re and numpy only), not the alldayrec package (it would pull the server)."""
    spec = importlib.util.spec_from_file_location("alldayrec_speakers", SPEAKERS_PY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def voices(seed=0, people=4, convs=5, per_conv=(2, 3), dim=16, noise=0.6):
    """A day of conversations: each picks 2-3 people, each person in it one voice (its anonymous label), the voice
    their direction on the unit sphere plus noise. (voices as speakers.cluster takes them, unit vectors, truth)."""
    rng = np.random.default_rng(seed)
    dirs = rng.normal(size=(people, dim))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    out, V, truth = [], [], []
    for c in range(convs):
        for s, p in enumerate(rng.choice(people, rng.integers(per_conv[0], per_conv[1] + 1), replace=False)):
            v = dirs[p] + noise * rng.normal(size=dim) / np.sqrt(dim)
            V.append(v / np.linalg.norm(v))
            out.append({"conv": f"c{c}", "label": f"S{s + 1}", "n": int(rng.integers(1, 30))})
            truth.append(int(p))
    return out, np.array(V), truth


def trap():
    """Greedy goes wrong here by order: the loudest voice (most sentences, so first) is person 0's at 22 deg, the
    next one person 1's at 45 deg joins it (23 < 25 deg) and drags the group's centre to 33.5 deg; person 0's other
    voices then start a group of their own, the loudest voice stays with person 1, and person 1's farthest voice (70
    deg) ends up alone. 2-D for reading: angles in degrees, link cos 25 deg."""
    ang = [(22, 9, 0), (45, 8, 1), (0, 7, 0), (-8, 6, 0), (52, 5, 1), (60, 4, 1), (70, 3, 1), (8, 2, 0)]  # angle, n, person
    vs = [{"conv": f"c{i}", "label": "S1", "n": n} for i, (_, n, _) in enumerate(ang)]
    V = np.array([[np.cos(np.radians(a)), np.sin(np.radians(a))] for a, _, _ in ang])
    return vs, V, [p for *_, p in ang], float(np.cos(np.radians(25)))


def todos(seed=0, sizes=(3, 2, 2, 1, 1, 1), hit=0.8, miss=0.2, spread=0.15, chains=3):
    """Pairwise same-todo judgments as a model would give them: high within a group, low across, noisy, and `chains`
    wrong highs (distinct pairs, each across two groups) that bridge two groups: A=B, B=C, so components merge A with
    an unlike C. chains=0: noise only. (P, truth)."""
    rng = np.random.default_rng(seed)
    truth = [g for g, s in enumerate(sizes) for _ in range(s)]
    n = len(truth)
    t = np.array(truth)
    P = np.triu(np.where(t[:, None] == t[None, :], hit, miss) + rng.normal(scale=spread, size=(n, n)), 1)
    P = np.clip(P + P.T, 0.01, 0.99)
    cross = [(i, j) for i in range(n) for j in range(i + 1, n) if truth[i] != truth[j]]
    for k in rng.choice(len(cross), chains, replace=False):
        i, j = cross[k]
        P[i, j] = P[j, i] = 0.75
    np.fill_diagonal(P, 1)
    return P, truth


def chain():
    """The textbook chain: A=B sure, B=C on the fence (wrongly yes), A=C clearly no."""
    P = np.array([[1, .9, .1], [.9, 1, .6], [.1, .6, 1]])
    return P, [0, 0, 1]


def row(name, labels, truth, W, cannot, n_vars, secs, note=""):
    return {"方法": name, "ARI": round(cc.ari(labels, truth), 3), "目标值": round(cc.score(labels, W), 3),
            "违反约束": cc.violations(labels, cannot), "组数": len(set(labels)), "变量数": n_vars,
            "耗时ms": round(secs * 1000, 1), "备注": note, "_score": cc.score(labels, W)}  # _: kept, not printed


def apart_case():
    """A manual pin: the user split voices B and C (apart). Greedy reads a pin as (voice, group leader) and only checks
    it against the leader, so C still joins A's group, where B already is; the QUBO takes it as a cannot pair between
    the two voices, wherever they go. Angles: A 0 deg (loudest), B 10 deg, C -14 deg, link cos 25 deg."""
    ang = [(0, 9, 0), (10, 5, 0), (-14, 3, 1)]  # angle, n, person
    vs = [{"conv": f"c{i}", "label": "S1", "n": n} for i, (_, n, _) in enumerate(ang)]
    V = np.array([[np.cos(np.radians(a)), np.sin(np.radians(a))] for a, _, _ in ang])
    return vs, V, [p for *_, p in ang], float(np.cos(np.radians(25))), [(1, 2)]


def qubo_row(W, cannot, truth, K, solver):
    r = cc.solve(W, cannot, K, solver)
    note = f"K={K}" + (f", 退回：{r['fallback_reason']}" if r["fallback_reason"] else "")
    note += f", 修复{r['repaired']}" if r["repaired"] else ""
    return row(f"QUBO（{r['solver_used']}）", r["labels"], truth, W, cannot, r["n_vars"], r["seconds"], note) | {
        "_solver_used": r["solver_used"], "_fallback_reason": r["fallback_reason"]}


def exact_rows(W, cannot, truth, K):
    """The best grouping within the QUBO's K, and with any number of groups: K can cut the best one off."""
    out = []
    for name, k in ((f"穷举最优（K={K}，同 QUBO）", K), ("穷举最优（不限 K）", None)):
        t = time.perf_counter()
        out.append(row(name, cc.exact(W, cannot, k), truth, W, cannot, "-", time.perf_counter() - t))
    return out


def speakers_case(vs, V, truth, link, solver="classical", apart=()):
    """Greedy, exact and QUBO on one set of voices. cannot: two labels of one conversation, and the apart pins (voice
    index pairs); greedy gets the pins both ways round, as (voice key, leader key) is all it checks."""
    mod = greedy_module()
    keys = [mod.key(v) for v in vs]
    vec = dict(zip(keys, V))
    pins = {(keys[i], keys[j]) for a, b in apart for i, j in ((a, b), (b, a))}
    t = time.perf_counter()
    groups = mod.cluster(vs, vec, link, pins)
    secs = time.perf_counter() - t
    at = {mod.key(v): g for g, vs_ in enumerate(groups) for v in vs_}
    greedy = cc.canon([at[k] for k in keys])
    W = V @ V.T - link
    cannot = [(i, j) for i in range(len(vs)) for j in range(i + 1, len(vs)) if vs[i]["conv"] == vs[j]["conv"]]
    cannot += [tuple(sorted(p)) for p in apart]
    K = min(len(vs), len(groups) + 2)
    return [row("贪心 cluster()", greedy, truth, W, cannot, "-", secs), *exact_rows(W, cannot, truth, K),
            qubo_row(W, cannot, truth, K, solver)]


def todos_case(P, truth, solver="classical"):
    t = time.perf_counter()
    comp = cc.components(P)
    secs = time.perf_counter() - t
    W = P - 0.5
    np.fill_diagonal(W, 0)
    K = min(len(P), len(set(comp)) + 2)
    return [row("连通分量", comp, truth, W, [], "-", secs), *exact_rows(W, [], truth, K), qubo_row(W, [], truth, K, solver)]


def cases(solver="classical"):
    """The worked examples: built to show a failure mode, not an average."""
    trap_vs, trap_V, trap_t, trap_link = trap()
    out = {"声纹：顺序陷阱（构造，8 个声音，2 人）": speakers_case(trap_vs, trap_V, trap_t, trap_link, solver)}
    vs, V, t, link, apart = apart_case()
    out["声纹：手动拆开 apart（构造，3 个声音）"] = speakers_case(vs, V, t, link, solver, apart)
    vs, V, t = voices(3, people=3, convs=2, per_conv=(2, 2))
    out["声纹：小规模（4 个声音，QUBO 走暴力枚举）"] = speakers_case(vs, V, t, 0.5, solver)
    out["待办：链式（构造，3 条）"] = todos_case(*chain(), solver)
    for seed in (1, 2):
        P, t = todos(seed)
        out[f"待办：注入 3 处误判桥接 seed={seed}（{len(P)} 条）"] = todos_case(P, t, solver)
    return out


SEEDS = range(10)  # fixed before looking at any result; every seed is listed, wins and losses alike


def sweep(solver="classical", seeds=SEEDS) -> dict:
    """Nothing built to trip anyone: voices(seed) and todos(seed, chains=0) for every seed, one line each. Each line
    says which solver answered and why Metis did not, so a classical line is never read as Metis's."""
    out = {}
    for name, data, case in (("声纹（voices，4 人 5 段对话，link 0.5）", voices, lambda d: speakers_case(*d, 0.5, solver)),
                             ("待办（todos，只有噪声，不注入误判）", lambda s: todos(s, chains=0),
                              lambda d: todos_case(*d, solver))):
        rows = []
        for seed in seeds:
            d = data(seed)
            base, ek, eall, q = case(d)
            rows.append({"seed": seed, "条数": len(d[-1]), "基线 ARI": base["ARI"], "QUBO ARI": q["ARI"],
                         "基线目标值": base["目标值"], "QUBO 目标值": q["目标值"], "穷举(同K)": ek["目标值"],
                         "穷举(不限K)": eall["目标值"], "变量数": q["变量数"], "QUBO 耗时ms": q["耗时ms"],
                         "QUBO 违反约束": q["违反约束"], "求解器": q["_solver_used"],
                         "退回原因": q["_fallback_reason"] or "-",
                         "_qubo": q["_score"], "_ek": ek["_score"], "_eall": eall["_score"]})
        out[name] = rows
    return out


def tally(rows) -> str:
    ari = [(r["QUBO ARI"] > r["基线 ARI"]) - (r["QUBO ARI"] < r["基线 ARI"]) for r in rows]
    hit = sum(abs(r["_qubo"] - r["_ek"]) < 1e-9 for r in rows)  # raw scores: 1.0001 and 1.0004 both print 1.0
    cut = sum(r["_ek"] < r["_eall"] - 1e-9 for r in rows)
    used = sorted({r["求解器"] for r in rows})
    return (f"求解器：{'、'.join(used)}；ARI 对基线：QUBO 好 {ari.count(1)} 次、平 {ari.count(0)} 次、差 {ari.count(-1)} 次；"
            f"QUBO 达到同 K 穷举最优 {hit}/{len(rows)} 次；K 截掉了更优分组 {cut}/{len(rows)} 次。")


def markdown(res: dict) -> str:
    lines = []
    for name, rows in res.items():
        cols = [c for c in rows[0] if not c.startswith("_")]
        lines += [f"### {name}", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        lines += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows]
        lines.append("")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m ddc.qubo.compare", description=__doc__.split("\n\n")[0])
    ap.add_argument("--solver", choices=("classical", "metis"), default="classical")
    ap.add_argument("--seeds", default=f"{SEEDS.start}-{SEEDS.stop - 1}", help="固定种子：0-9 或 1,4,6")
    a = ap.parse_args(argv)
    lo, _, hi = a.seeds.partition("-")
    seeds = range(int(lo), int(hi) + 1) if hi else [int(x) for x in a.seeds.split(",")]
    print("## 构造的例子\n\n" + markdown(cases(a.solver)))
    print(f"## 固定合成分布上的结果：种子 {a.seeds}，全部列出\n")
    for name, rows in sweep(a.solver, seeds).items():
        print(markdown({name: rows}) + tally(rows) + "\n")


if __name__ == "__main__":
    main()
