"""Tidy-desk object-to-slot assignment as a QUBO for the Metis special prize (toby's plan A, ddc-ops record
2026-12-05-2107). Items come from the world model (id, name, category, position, size, graspable / reachable),
slots are discrete candidate spots with a zone and a "near the user" flag.

1. Classical pre-filter (problem): drop items that cannot be grasped or reached, and item-slot pairs whose slot is
   unreachable or too small. Only the pairs left become variables x[i,s].
2. Cost c[i,s] (metres-equivalent, >= 0): move distance + W_ZONE if the slot's zone is not the one the item's
   category prefers + W_NEAR if a frequently used item does not get a near slot.
3. QUBO (build_qubo): f(x) = sum c x + P sum_i (sum_s x[i,s] - 1)^2 + P sum_s sum_{i<j} x[i,s] x[j,s], costs rounded
   to integers. Linear terms on the diagonal, each pair coefficient split in half over Q[k,l] and Q[l,k]; P is even so
   the halves stay integers, and P > sum_i max_s c[i,s] so every valid assignment beats every invalid state
   (costs >= 0: an invalid state pays at least P). x @ Q @ x = f(x) - P * n_items.
4. Solvers: exact (enumerates every valid assignment, original costs), sa (local simulated annealing on Q, ddc.qubo),
   metis (HTTP client, METIS_API_KEY from the environment). Whatever answered is decoded and validated here, and its
   cost recomputed from the original (unrounded) costs; an invalid answer is reported as such, never used.
"""
from __future__ import annotations

import itertools
import json
import math
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field

import numpy as np

from ddc import qubo

W_ZONE = 0.50  # a slot in the wrong zone costs as much as moving 50 cm
W_NEAR = 0.15  # a frequently used item away from the user costs as much as moving 15 cm
QUBO_MAX = 8191  # Metis: QUBO entries -8192..8191, Ising J/h -8191..8191, 1-999 variables
QUBO_DIM = 999
EXACT_MAX = 2_000_000  # assignments enumerated before exact() refuses


@dataclass(frozen=True)
class Item:
    id: str  # world-model object id (A, B, ...)
    name: str
    category: str
    xy: tuple[float, float]  # base frame, m
    size: float  # longest footprint side, m
    graspable: bool = True
    reachable: bool = True
    frequent: bool = False


@dataclass(frozen=True)
class Slot:
    id: str
    xy: tuple[float, float]
    zone: str
    capacity: float  # longest footprint side it holds, m
    reachable: bool = True
    near: bool = False  # near the user


@dataclass
class Problem:
    items: list[Item]  # kept after the pre-filter
    slots: list[Slot]
    pairs: list[tuple[int, int]]  # variable k <-> (item index, slot index)
    cost: dict[tuple[int, int], float]
    skipped: dict[str, str] = field(default_factory=dict)  # item id -> why it is not in the problem


def problem(items: list[Item], slots: list[Slot], prefer: dict[str, str]) -> Problem:
    """prefer: category -> zone. Items without any usable slot are skipped (with the reason), not forced in."""
    kept, skipped = [], {}
    for it in items:
        if not it.graspable:
            skipped[it.id] = "不可抓"
        elif not it.reachable:
            skipped[it.id] = "不可达"
        elif not any(s.reachable and it.size <= s.capacity for s in slots):
            skipped[it.id] = "没有放得下的可达槽位"
        else:
            kept.append(it)
    pairs, cost = [], {}
    for i, it in enumerate(kept):
        for j, s in enumerate(slots):
            if s.reachable and it.size <= s.capacity:
                pairs.append((i, j))
                cost[i, j] = (math.dist(it.xy, s.xy) + W_ZONE * (prefer.get(it.category) not in (None, s.zone))
                              + W_NEAR * (it.frequent and not s.near))
    return Problem(kept, list(slots), pairs, cost, skipped)


def ising_range(Q: np.ndarray) -> int:
    """Largest |J| or |h| of the integer Ising form of x @ Q @ x (x = (1 + s) / 2, times 4 to stay integral):
    J[k,l] = 2 Q[k,l], h[k] = 2 sum_l Q[k,l]. Metis checks this too, apart from the QUBO's own range."""
    off = Q - np.diag(np.diag(Q))
    return int(max(np.abs(2 * off).max(initial=0), np.abs(2 * Q.sum(1)).max(initial=0)))


def build_qubo(p: Problem, limit: int = QUBO_MAX) -> dict:
    """Integer symmetric Q over len(p.pairs) variables, at the finest cost resolution (units per metre) whose Q and
    Ising form both fit in +-limit. Returns Q, scale, penalty, offset (x @ Q @ x + offset = rounded cost of a valid
    x, in scale units) and the worst rounding error in metres."""
    n = len(p.pairs)
    if not 1 <= n <= QUBO_DIM:
        raise ValueError(f"{n} 个变量，Metis 只收 1–{QUBO_DIM} 个")
    scale = 1000
    while scale >= 1:
        c = {k: round(v * scale) for k, v in p.cost.items()}
        worst = {i: 0 for i, _ in p.pairs}
        for (i, _), v in c.items():
            worst[i] = max(worst[i], v)
        P = sum(worst.values()) + 1
        P += P % 2  # even: the same-slot halves P/2 stay integers
        Q = np.zeros((n, n), np.int64)
        for k, (i, s) in enumerate(p.pairs):
            Q[k, k] = c[i, s] - P
            for l in range(k + 1, n):
                i2, s2 = p.pairs[l]
                if i2 == i:  # one item in two slots: 2P x_k x_l
                    Q[k, l] = Q[l, k] = P
                elif s2 == s:  # two items in one slot: P x_k x_l
                    Q[k, l] = Q[l, k] = P // 2
        if np.abs(Q).max() <= limit and ising_range(Q) <= limit:
            err = max(abs(c[k] / scale - v) for k, v in p.cost.items())
            return {"Q": Q, "scale": scale, "penalty": P, "offset": P * len(p.items), "round_err_m": err}
        scale = int(scale * 0.9)
    raise ValueError(f"QUBO 放不进 ±{limit}：槽位或物品太多")


def check(p: Problem, x) -> tuple[list[tuple[str, str]], list[str]]:
    """Independent check of an answer x (one bit per pair): ([(item id, slot id)], errors). Valid iff no errors."""
    x = np.asarray(x)
    errors = []
    if x.shape != (len(p.pairs),) or not np.isin(x, (0, 1)).all():
        return [], [f"解不是长度 {len(p.pairs)} 的 0/1 向量"]
    chosen = [p.pairs[k] for k in np.flatnonzero(x)]
    for i, it in enumerate(p.items):
        n = sum(1 for a, _ in chosen if a == i)
        if n != 1:
            errors.append(f"{it.id} {it.name} 放了 {n} 个槽位")
    for j, s in enumerate(p.slots):
        n = sum(1 for _, b in chosen if b == j)
        if n > 1:
            errors.append(f"槽位 {s.id} 放了 {n} 件")
    for i, j in chosen:  # pairs are pre-filtered; re-check against the items and slots themselves
        it, s = p.items[i], p.slots[j]
        if not (it.graspable and it.reachable and s.reachable and it.size <= s.capacity):
            errors.append(f"{it.id}→{s.id} 不是允许的组合")
    return [(p.items[i].id, p.slots[j].id) for i, j in chosen], errors


def cost(p: Problem, x) -> float:
    """The original task cost (unrounded) of x."""
    return float(sum(p.cost[p.pairs[k]] for k in np.flatnonzero(np.asarray(x))))


def exact(p: Problem) -> np.ndarray:
    """The valid assignment with the lowest original cost, by enumerating every one (the baseline)."""
    allowed = {}
    for k, (i, j) in enumerate(p.pairs):
        allowed[i, j] = k
    n_items, n_slots = len(p.items), len(p.slots)
    if math.perm(n_slots, n_items) > EXACT_MAX:
        raise ValueError(f"{n_items} 件 × {n_slots} 槽太多，不做穷举")
    best, best_c = None, math.inf
    for perm in itertools.permutations(range(n_slots), n_items):
        ks = [allowed.get((i, j)) for i, j in enumerate(perm)]
        if None in ks:
            continue
        c = sum(p.cost[p.pairs[k]] for k in ks)
        if c < best_c - 1e-12:
            best, best_c = ks, c
    if best is None:
        raise qubo.Infeasible("没有合法分配：槽位不够或尺寸都不合")
    x = np.zeros(len(p.pairs), np.int8)
    x[best] = 1
    return x


# --- Metis over HTTP -------------------------------------------------------------------------------------------------
# Endpoints from toby's record (POST /v0/optimization-tasks, GET .../{id}, GET .../{id}/result; 202 = accepted only).
# ASSUMED, not checked against the real OpenAPI (/v3/api-docs): the auth header, the body fields, the status values and
# the result shape. Check them in _body/_status/_samples before the first real call (docs/metis.md).
METIS_URL = "https://metis.quantsparkle.cn"
DONE, FAILED = {"SUCCEEDED", "COMPLETED", "DONE"}, {"FAILED", "CANCELLED", "CANCELED", "REJECTED"}


class MetisError(RuntimeError):
    """Message holds the HTTP status / task status and task id only: never the URL's query, headers or key."""


def _body(Q: np.ndarray, backend: str, sample_number: int) -> dict:
    body = {"backend": backend, "model": {"type": "QUBO", "matrix": Q.astype(int).tolist()}}
    if backend != "sa":
        body["sample_number"] = sample_number  # CIM Fast charges 10 samples per task unless told otherwise
    return body


def _status(task: dict) -> str:
    return str(task.get("status", "")).upper()


def _samples(result: dict) -> list:
    return [s["values"] for s in result.get("solutions", [])]


def _call(method: str, url: str, key: str, body: dict | None, timeout: float) -> dict:
    req = urllib.request.Request(url, method=method, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json",
                                          "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=max(timeout, 0.1)) as r:
            return json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        raise MetisError(f"metis HTTP {e.code}（{method} {url.rsplit('/v0/', 1)[-1]}）") from None


def metis(Q: np.ndarray, backend: str = "sa", sample_number: int = 1, *, base_url: str | None = None,
          timeout: float = 600.0, poll: float = 2.0) -> dict:
    """Submit Q, wait for the task (one overall deadline), return {task_id, samples (0/1 arrays), seconds}.
    backend "sa" uses no CIM quota (10 submissions/min); a CIM backend charges sample_number samples (default 1 here,
    the platform's own default is 10). Key from METIS_API_KEY, URL from METIS_BASE_URL (default the real service)."""
    key = os.environ.get("METIS_API_KEY")
    if not key:
        raise MetisError("METIS_API_KEY 未设置")
    Q = np.asarray(Q)
    if not (Q.ndim == 2 and Q.shape[0] == Q.shape[1] and (Q == Q.T).all() and np.issubdtype(Q.dtype, np.integer)):
        raise ValueError("Q 必须是对称整数方阵")
    if not (1 <= len(Q) <= QUBO_DIM and np.abs(Q).max() <= QUBO_MAX and ising_range(Q) <= QUBO_MAX):
        raise ValueError("Q 超出 Metis 的维度或取值范围")
    base = (base_url or os.environ.get("METIS_BASE_URL") or METIS_URL).rstrip("/") + "/v0/optimization-tasks"
    t0 = time.monotonic()
    left = lambda: timeout - (time.monotonic() - t0)
    tid = _call("POST", base, key, _body(Q, backend, sample_number), left())["id"]
    while (st := _status(_call("GET", f"{base}/{tid}", key, None, left()))) not in DONE:
        if st in FAILED:
            raise MetisError(f"metis 任务 {tid} {st}")
        if left() <= poll:
            raise TimeoutError(f"metis 任务 {tid} 超过 {timeout:g}s 未完成")
        time.sleep(poll)
    raw = _samples(_call("GET", f"{base}/{tid}/result", key, None, left()))
    samples = [y for y in (qubo.bits_or_none(r, len(Q)) for r in raw) if y is not None]
    return {"task_id": tid, "samples": samples, "returned": len(raw), "seconds": time.monotonic() - t0}


def solve(p: Problem, solver: str = "exact", *, seed: int = 0, **metis_kw) -> dict:
    """Run one solver and validate its answer here. Returns assignment [(item id, slot id)], valid, errors, cost
    (original), energy (QUBO), solver, seconds, plus task_id for metis (its best valid sample is kept)."""
    t0 = time.perf_counter()
    q = build_qubo(p)
    extra = {}
    if solver == "exact":
        x = exact(p)
    elif solver == "sa":
        x = qubo.anneal(q["Q"], seed=seed, sweeps=2000, reads=8)
    elif solver == "metis":
        r = metis(q["Q"], **metis_kw)
        extra = {"task_id": r["task_id"], "samples": len(r["samples"]), "returned": r["returned"]}
        good = [y for y in r["samples"] if not check(p, y)[1]]
        x = min(good, key=lambda y: cost(p, y)) if good else (r["samples"][0] if r["samples"] else np.zeros(0))
    else:
        raise ValueError(f"solver: exact, sa or metis, not {solver!r}")
    assignment, errors = check(p, x)
    return {"assignment": assignment, "valid": not errors, "errors": errors,
            "cost": cost(p, x) if not errors else None,
            "energy": qubo.energy(q["Q"], x) if len(x) == len(q["Q"]) else None,
            "solver": solver, "n_vars": len(p.pairs), "seconds": time.perf_counter() - t0, **extra}
