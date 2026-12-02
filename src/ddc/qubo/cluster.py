"""Constrained correlation clustering as a QUBO, for the two uses of the quantum track: voices across conversations
(alldayrec speakers.cluster) and todos that are one and the same (alldayrec todo_auto / db.todo_same).

W[i, j] is what putting i and j in one group gains (> 0: alike, < 0: not); cannot holds pairs never in one group. The
best grouping maximises score = sum of W[i, j] over the pairs in one group. As a QUBO, x[i*K + k] = 1 puts i in group k:

    E(x) = - sum_{i<j} W_ij sum_k x_ik x_jk  +  C sum_{(i,j) in cannot} sum_k x_ik x_jk  +  P sum_i (sum_k x_ik - 1)^2

so a valid x (each item in exactly one group, no cannot pair together) has E = -score - P*n (offset).
"""
import numpy as np

from ddc import qubo


def penalties(W: np.ndarray, cannot) -> tuple[float, float]:
    """(C, P), each just over the most any item can gain in one group (its positive W): from a state that breaks a
    cannot pair or has an item in two groups or none, moving that item to an empty group (or dropping its second one)
    then always lowers E, so the minimum is valid as long as K leaves a group empty. Any larger only raises the walls
    the annealer has to climb (measured: 2-3x the gain sum froze it into near-random groups)."""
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


def decode(x, W, cannot, K: int) -> tuple[list[int], int]:
    """(labels, repaired): an item in exactly one group stays; one in none or several goes to the allowed group (of
    its set ones, else any) it gains most in, else a group of its own. Repairs keep the output a grouping, always."""
    n = len(W)
    X = np.asarray(x).reshape(n, K)
    bad = {tuple(sorted(p)) for p in cannot}
    lab = [int(r.argmax()) if r.sum() == 1 else None for r in X]
    fix = [i for i in range(n) if lab[i] is None]
    for i in fix:
        opts = [k for k in (np.flatnonzero(X[i]) if X[i].any() else range(K))
                if not any(lab[j] == k and tuple(sorted((i, j))) in bad for j in range(n))]
        gain = {k: sum(W[i][j] for j in range(n) if lab[j] == k) for k in opts}
        lab[i] = max(gain, key=gain.get) if gain else K + i
    return canon(lab), len(fix)


def solve(W, cannot=(), K: int | None = None, solver: str = "classical", seed: int = 0, timeout: float = 60.0) -> dict:
    """Group the items of W through the QUBO; labels, score and violations are worked out here from the decoded
    grouping, whichever solver answered."""
    W = np.asarray(W, float)
    n = len(W)
    K = n if K is None else min(K, n)
    cannot = [tuple(p) for p in cannot]
    Q, offset = build(W, cannot, K)
    res = qubo.solve(Q, solver, check=lambda x: valid(x, n, K, cannot), timeout=timeout, seed=seed)
    labels, repaired = decode(res["x"], W, cannot, K)
    return res | {"labels": labels, "score": score(labels, W), "violations": violations(labels, cannot),
                  "repaired": repaired, "K": K, "offset": offset}


def exact(W, cannot=()) -> list[int]:
    """The best grouping by search over every set partition (branch and bound); for n up to about 12."""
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
        for g in range(groups + 1):
            if any(lab[j] == g and (j, i) in bad for j in range(i)):
                continue
            lab[i] = g
            go(i + 1, max(groups, g + 1), cur + sum(W[j, i] for j in range(i) if lab[j] == g))

    go(0, 0, 0.0)
    return best[1]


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
