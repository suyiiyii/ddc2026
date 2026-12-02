"""Constrained correlation clustering as a QUBO, for the two uses of the quantum track: voices across conversations
(alldayrec speakers.cluster) and todos that are one and the same (alldayrec todo_auto / db.todo_same).

W[i, j] is what putting i and j in one group gains (> 0: alike, < 0: not); cannot holds pairs never in one group. The
best grouping maximises score = sum of W[i, j] over the pairs in one group. As a QUBO, x[i*K + k] = 1 puts i in group k:

    E(x) = - sum_{i<j} W_ij sum_k x_ik x_jk  +  C sum_{(i,j) in cannot} sum_k x_ik x_jk  +  P sum_i (sum_k x_ik - 1)^2

so a valid x (each item in exactly one group, no cannot pair together) has E = -score - P*n (offset). Only valid
answers are ever handed back or compared (see penalties): an empty W is an empty grouping; a K that the cannot pairs
do not fit in raises qubo.Infeasible.
"""
import numpy as np

from ddc import qubo


def penalties(W: np.ndarray, cannot) -> tuple[float, float]:
    """(C, P), each just over the most any item can gain in one group (its positive W). That makes the QUBO minimum
    valid when K leaves a group empty (moving the offending item there always lowers E), not otherwise: with every
    group taken, dropping an item from all of them can cost less than any valid arrangement (3 items that all repel,
    K=2). Penalties that cover that (the sum of |W|) froze the annealer into near-random groups (measured: x2, x3, x10
    took the score of voices seed=1 from 3.596 to 3.359 / 2.833 / 1.086). So the minimum is only a candidate: solve()
    keeps valid answers only (brute force: the lowest valid state; annealing: repaired, then polished)."""
    n = len(W)
    off = np.asarray(W, float) - np.diag(np.diag(W))
    w = float(np.max(np.maximum(off, 0).sum(1))) if n else 0.0
    return w * 1.1 + 0.01, w * 1.1 + 0.01


def build(W: np.ndarray, cannot, K: int) -> tuple[np.ndarray, float]:
    """(Q, offset): upper-triangular Q over n*K variables; E(x) + offset = -score for a valid x."""
    W = np.asarray(W, float)
    n = len(W)
    C, P = penalties(W, cannot)
    bad = {tuple(sorted(p)) for p in cannot}
    Q = np.zeros((n * K, n * K))
    for i in range(n):
        for k in range(K):
            a = i * K + k
            Q[a, a] -= P
            for l in range(k + 1, K):
                Q[a, i * K + l] += 2 * P
            for j in range(i + 1, n):
                Q[a, j * K + k] += -W[i, j] + (C if (i, j) in bad else 0)
    return Q, P * n


def score(labels, W) -> float:
    lab = np.asarray(labels)
    same = np.triu(lab[:, None] == lab[None, :], 1)
    return float(np.asarray(W)[same].sum())


def violations(labels, cannot) -> int:
    return sum(labels[i] == labels[j] for i, j in cannot)


def canon(labels) -> list[int]:
    """Groups numbered by first appearance: equal groupings read equal."""
    seen = {}
    return [seen.setdefault(g, len(seen)) for g in labels]


def valid(x, n: int, K: int, cannot) -> bool:
    X = np.asarray(x).reshape(n, K)
    return bool((X.sum(1) == 1).all()) and not violations(list(X.argmax(1)), cannot)


def encode(labels, K: int) -> np.ndarray:
    x = np.zeros((len(labels), K), np.int8)
    x[np.arange(len(labels)), labels] = 1
    return x.ravel()


def neighbours(n: int, cannot) -> list[set]:
    adj = [set() for _ in range(n)]
    for i, j in cannot:
        adj[i].add(j)
        adj[j].add(i)
    return adj


def color(n: int, cannot, K: int) -> list[int] | None:
    """Some grouping into at most K groups with no cannot pair together, or None when there is none. Each connected
    piece of the cannot graph on its own (an item with no cannot pair: group 0), visited breadth-first from its most
    constrained item, by backtracking on an explicit stack: no recursion limit; exponential only in a piece that is
    both large and hard to colour (conversations give small pieces)."""
    adj = neighbours(n, cannot)
    lab = [0 if not adj[i] else None for i in range(n)]
    for root in sorted(range(n), key=lambda i: -len(adj[i])):
        if lab[root] is not None:
            continue
        order, seen = [root], {root}
        for i in order:
            for j in sorted(adj[i] - seen, key=lambda j: -len(adj[j])):
                seen.add(j)
                order.append(j)
        nxt, top, t = [0] * len(order), [-1] * (len(order) + 1), 0
        while 0 <= t < len(order):
            i = order[t]
            used = {lab[j] for j in adj[i]}
            g = nxt[t]
            while g < min(K, top[t] + 2) and g in used:  # a new group only once: the rest renumber the same grouping
                g += 1
            if g < min(K, top[t] + 2):
                lab[i], nxt[t], top[t + 1] = g, g + 1, max(top[t], g)
                t += 1
                if t < len(order):
                    nxt[t] = 0
            else:
                lab[i] = None
                t -= 1
        if t < 0:
            return None
    return lab


def polish(labels, W, cannot, K: int) -> list[int]:
    """Local search: move one item at a time to the allowed group (any of the K, empty ones too) where it gains most,
    while that raises the score."""
    W = np.asarray(W, float)
    n, adj, lab = len(W), neighbours(len(W), cannot), np.array(labels)
    for _ in range(100 * n):  # each move raises the score, so it ends; the cap only bounds the time
        best = (1e-12, None, None)
        for i in range(n):
            g = np.bincount(lab, weights=W[i], minlength=K)
            g[lab[i]] -= W[i, i]
            g[[lab[j] for j in adj[i]]] = -np.inf
            if (k := int(g.argmax())) != lab[i] and g[k] - g[lab[i]] > best[0]:
                best = (g[k] - g[lab[i]], i, k)
        if best[1] is None:
            break
        lab[best[1]] = best[2]
    return lab.tolist()


def repair(x, W, cannot, K: int) -> tuple[list[int], int]:
    """(labels within K and the cannot pairs, items fixed) from any x: an item in exactly one group and clear of its
    cannot partners stays; the rest go, most constrained first, to the allowed group they gain most in. If one has
    none left, the grouping starts over from color(). Then polish(). Raises qubo.Infeasible if K cannot hold them."""
    W = np.asarray(W, float)
    n = len(W)
    X = np.asarray(x).reshape(n, K)
    adj = neighbours(n, cannot)
    lab = [int(r.argmax()) if r.sum() == 1 else None for r in X]
    for i, j in sorted(tuple(sorted(p)) for p in cannot):
        if lab[i] is not None and lab[i] == lab[j]:
            lab[j] = None
    fix = sorted((i for i in range(n) if lab[i] is None), key=lambda i: -len(adj[i]))
    for i in fix:
        opts = [k for k in range(K) if k not in {lab[j] for j in adj[i]}]
        if not opts:
            if (lab := color(n, cannot, K)) is None:
                raise qubo.Infeasible(f"K={K} 组放不下：不能同组的约束需要更多组")
            break
        gain = {k: sum(W[i][j] for j in range(n) if lab[j] == k) for k in opts}
        lab[i] = max(gain, key=gain.get)
    return polish(lab, W, cannot, K), len(fix)


def solve(W, cannot=(), K: int | None = None, solver: str = "classical", seed: int = 0, timeout: float = 60.0) -> dict:
    """Group the items of W through the QUBO into at most K groups (default: one per item). The answer is always a
    valid grouping: labels within K, no cannot pair together, and x / energy / valid are those of these labels.
    An empty W gives an empty grouping; a K the cannot pairs do not fit in raises qubo.Infeasible."""
    W = np.asarray(W, float).reshape(len(W), len(W))
    n = len(W)
    if not np.allclose(W, W.T):
        raise ValueError("W 必须对称：W[i,j] 和 W[j,i] 是同一对的收益")  # the QUBO and exact read the upper triangle, polish rows
    W = (W + W.T) / 2  # within the tolerance: one set of weights for the QUBO, exact and polish alike
    cannot = [tuple(p) for p in cannot]
    if K is not None and K < 1:
        raise ValueError(f"K 至少是 1，不是 {K}")
    K = n if K is None else min(K, n)
    if n == 0:
        return {"x": np.zeros(0, np.int8), "energy": 0.0, "valid": True, "solver_used": "classical",
                "fallback_reason": None if solver == "classical" else "空输入，没有调用 metis", "n_vars": 0,
                "seconds": 0.0, "labels": [], "score": 0.0, "violations": 0, "repaired": 0, "K": 0, "offset": 0.0}
    if color(n, cannot, K) is None:
        raise qubo.Infeasible(f"K={K} 组放不下：不能同组的约束需要更多组")
    Q, offset = build(W, cannot, K)
    fixed = {"n": 0}

    def fix(x):
        labels, fixed["n"] = repair(x, W, cannot, K)
        return encode(labels, K)

    res = qubo.solve(Q, solver, check=lambda x: valid(x, n, K, cannot), repair=fix, timeout=timeout, seed=seed)
    labels = canon(res["x"].reshape(n, K).argmax(1).tolist())
    x = encode(labels, K)  # the same grouping, numbered as labels are; every group number costs the same
    assert valid(x, n, K, cannot)
    return res | {"x": x, "energy": qubo.energy(Q, x), "labels": labels, "score": score(labels, W), "violations": violations(labels, cannot),
                  "repaired": fixed["n"] if res["solver_used"] == "classical" else 0, "K": K, "offset": offset}


def exact(W, cannot=(), K: int | None = None) -> list[int] | None:
    """The best grouping into at most K groups (None: any number) by search over every set partition (branch and
    bound); for n up to about 12. None when the cannot pairs do not fit in K."""
    W = np.asarray(W, float)
    n = len(W)
    bad = {tuple(sorted(p)) for p in cannot}
    pos = np.triu(np.maximum(W, 0), 1).sum(0)  # pos[i]: the most i can still gain with the earlier items
    rest = np.concatenate([np.cumsum(pos[::-1])[::-1], [0]])
    best = [-np.inf, None]
    lab = [0] * n

    def go(i: int, groups: int, cur: float):
        if cur + rest[i] <= best[0] + 1e-12:
            return
        if i == n:
            best[:] = [cur, lab.copy()]
            return
        for g in range(min(groups + 1, K or n)):
            if any(lab[j] == g and (j, i) in bad for j in range(i)):
                continue
            lab[i] = g
            go(i + 1, max(groups, g + 1), cur + sum(W[j, i] for j in range(i) if lab[j] == g))

    go(0, 0, 0.0)
    return best[1] if n else []


def components(P, at: float = 0.5) -> list[int]:
    """Every pair judged the same (P >= at) linked, the connected components as groups: what merging the model's
    pairs one by one does (db.merge_same unions the groups)."""
    n = len(P)
    root = list(range(n))

    def find(i):
        while root[i] != i:
            root[i] = root[root[i]]
            i = root[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            if P[i][j] >= at:
                root[find(i)] = find(j)
    return canon([find(i) for i in range(n)])


def ari(a, b) -> float:
    """Adjusted Rand index of two groupings (1: the same, about 0: chance)."""
    a, b = np.unique(a, return_inverse=True)[1], np.unique(b, return_inverse=True)[1]
    t = np.zeros((a.max() + 1, b.max() + 1))
    np.add.at(t, (a, b), 1)
    c2 = lambda v: (v * (v - 1) / 2).sum()
    s, sa, sb, n2 = c2(t), c2(t.sum(1)), c2(t.sum(0)), c2(np.array([len(a)]))
    exp = sa * sb / n2 if n2 else 0
    top = (sa + sb) / 2 - exp
    return 1.0 if top == 0 else float((s - exp) / top)
