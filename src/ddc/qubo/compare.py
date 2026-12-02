"""The side-by-side for the quantum track, on made-up data only: alldayrec's greedy speakers.cluster (and the
connected components of a model's same-todo pairs) against the best grouping by exhaustive search and the QUBO solved
classically. python -m ddc.qubo.compare [--solver metis] prints the markdown tables of docs/quantum.md.
"""
import importlib.util
import sys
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
    wrong highs that bridge two groups (A=B, B=C: components then merge A with an unlike C). (P, truth)."""
    rng = np.random.default_rng(seed)
    truth = [g for g, s in enumerate(sizes) for _ in range(s)]
    n = len(truth)
    t = np.array(truth)
    P = np.where(t[:, None] == t[None, :], hit, miss) + rng.normal(scale=spread, size=(n, n))
    for _ in range(chains):
        i, j = rng.choice(n, 2, replace=False)
        while truth[i] == truth[j]:
            i, j = rng.choice(n, 2, replace=False)
        P[i, j] = 0.75
    P = np.clip(np.triu(P, 1), 0.01, 0.99)
    P = P + P.T
    np.fill_diagonal(P, 1)
    return P, truth


def chain():
    """The textbook chain: A=B sure, B=C on the fence (wrongly yes), A=C clearly no."""
    P = np.array([[1, .9, .1], [.9, 1, .6], [.1, .6, 1]])
    return P, [0, 0, 1]


def row(name, labels, truth, W, cannot, n_vars, secs, note=""):
    return {"方法": name, "ARI": round(cc.ari(labels, truth), 3), "目标值": round(cc.score(labels, W), 3),
            "违反约束": cc.violations(labels, cannot), "组数": len(set(labels)), "变量数": n_vars,
            "耗时ms": round(secs * 1000, 1), "备注": note}


def qubo_row(W, cannot, truth, K, solver):
    r = cc.solve(W, cannot, K, solver)
    note = f"K={K}, {r['solver_used']}" + (f", 退回：{r['fallback_reason']}" if r["fallback_reason"] else "")
    note += f", 修复{r['repaired']}" if r["repaired"] else ""
    return row("QUBO", r["labels"], truth, W, cannot, r["n_vars"], r["seconds"], note)


def exact_row(W, cannot, truth):
    t = time.perf_counter()
    return row("经典最优（穷举）", cc.exact(W, cannot), truth, W, cannot, "-", time.perf_counter() - t)


def speakers_case(vs, V, truth, link, solver="classical"):
    """Greedy, exact and QUBO on one set of voices; cannot: two labels of one conversation."""
    mod = greedy_module()
    keys = [mod.key(v) for v in vs]
    vec = dict(zip(keys, V))
    t = time.perf_counter()
    groups = mod.cluster(vs, vec, link, set())
    secs = time.perf_counter() - t
    at = {mod.key(v): g for g, vs_ in enumerate(groups) for v in vs_}
    greedy = cc.canon([at[k] for k in keys])
    W = V @ V.T - link
    cannot = [(i, j) for i in range(len(vs)) for j in range(i + 1, len(vs)) if vs[i]["conv"] == vs[j]["conv"]]
    K = min(len(vs), len(groups) + 2)
    return [row("贪心 cluster()", greedy, truth, W, cannot, "-", secs), exact_row(W, cannot, truth),
            qubo_row(W, cannot, truth, K, solver)]


def todos_case(P, truth, solver="classical"):
    t = time.perf_counter()
    comp = cc.components(P)
    secs = time.perf_counter() - t
    W = P - 0.5
    np.fill_diagonal(W, 0)
    K = min(len(P), len(set(comp)) + 2)
    return [row("连通分量", comp, truth, W, [], "-", secs), exact_row(W, [], truth), qubo_row(W, [], truth, K, solver)]


def cases(solver="classical"):
    trap_vs, trap_V, trap_t, trap_link = trap()
    out = {"声纹：顺序陷阱（8 个声音，2 人）": speakers_case(trap_vs, trap_V, trap_t, trap_link, solver)}
    for seed in (1, 2):
        vs, V, t = voices(seed)
        out[f"声纹：合成 seed={seed}（{len(vs)} 个声音，4 人，5 段对话）"] = speakers_case(vs, V, t, 0.5, solver)
    vs, V, t = voices(3, people=3, convs=2, per_conv=(2, 2))
    out["声纹：小规模（4 个声音，QUBO 走暴力枚举）"] = speakers_case(vs, V, t, 0.5, solver)
    out["待办：链式（3 条）"] = todos_case(*chain(), solver)
    for seed in (1, 2):
        P, t = todos(seed)
        out[f"待办：合成 seed={seed}（{len(P)} 条，3 处误判桥接）"] = todos_case(P, t, solver)
    return out


def markdown(res: dict) -> str:
    lines = []
    for name, rows in res.items():
        cols = list(rows[0])
        lines += [f"### {name}", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        lines += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows]
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    print(markdown(cases("metis" if "--solver" in sys.argv and sys.argv[-1] == "metis" else "classical")))
