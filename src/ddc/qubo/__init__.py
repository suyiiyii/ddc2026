"""QUBO: minimise x @ Q @ x over binary x. One entry point, solve(Q, solver), for the hackathon's quantum track
(数耀量生 Metis). "classical" is exact by enumeration up to BRUTE_MAX variables (the best state that passes the
caller's check), else simulated annealing with a fixed seed followed by the caller's repair; "metis" is a stub until
the organisers hand out the access code and the API doc. Whatever answered is re-scored here (energy) and checked here
(check); an answer that breaks the constraints is never handed back. A Metis answer that errs, times out, is not a
0/1 vector of the right length, breaks a constraint or loses to the classical one is replaced by the classical one,
saying why (fallback_reason).
"""
import threading
import time

import numpy as np

BRUTE_MAX = 20
CHUNK = 1 << 16


class MetisUnavailable(RuntimeError):
    """Raised by the stub; its message is ours, so it is safe to show."""


class Infeasible(ValueError):
    """No answer meets the constraints (for clustering: the cannot pairs need more than K groups)."""


def energy(Q: np.ndarray, x: np.ndarray) -> float:
    x = np.asarray(x, float)
    return float(x @ Q @ x)


def brute(Q: np.ndarray, check=None) -> np.ndarray:
    """The exact minimum over every 2**n assignment; with check, the lowest state that passes it (none passing: the
    lowest of all). Ties go to the smallest index."""
    n = len(Q)
    assert n <= BRUTE_MAX, f"brute force over {n} variables"
    bits = np.arange(n)
    states = lambda idx: ((idx[:, None] >> bits) & 1).astype(np.int8)
    e = []
    for lo in range(0, 1 << n, CHUNK):
        X = states(np.arange(lo, min(lo + CHUNK, 1 << n))).astype(float)
        e.append(np.einsum("ij,jk,ik->i", X, Q, X))
    order = np.argsort(np.concatenate(e), kind="stable")
    if check is not None:
        for i in order:  # the constraints usually hold near the bottom; worst case 2**20 checks
            if check(x := states(np.array([i]))[0]):
                return x
    return states(order[:1])[0]


def anneal(Q: np.ndarray, seed: int = 0, sweeps: int = 1000, reads: int = 4) -> np.ndarray:
    """Single-flip simulated annealing, geometric cooling, the best state seen over `reads` restarts."""
    Q = np.asarray(Q, float)
    n = len(Q)
    S = Q + Q.T
    d = np.diag(Q).copy()
    np.fill_diagonal(S, 0)
    rng = np.random.default_rng(seed)
    scale = float(np.max(np.abs(Q))) or 1.0
    temps = scale * np.geomspace(1.0, 1e-3, sweeps)
    best, best_e = None, np.inf
    for _ in range(reads):
        x = rng.integers(0, 2, n).astype(float)
        f = S @ x  # f[i]: what the others add to flipping i
        e = energy(Q, x)
        for t in temps:
            for i, u in zip(rng.permutation(n), rng.random(n)):
                de = (1 - 2 * x[i]) * (d[i] + f[i])
                if de <= 0 or u < np.exp(-de / t):
                    f += S[:, i] * (1 - 2 * x[i])
                    x[i] = 1 - x[i]
                    e += de
                    if e < best_e - 1e-12:
                        best, best_e = x.copy(), e
        if best is None:
            best, best_e = x.copy(), e
    return best.astype(np.int8)


def classical(Q: np.ndarray, seed: int = 0, check=None) -> np.ndarray:
    return brute(Q, check) if len(Q) <= BRUTE_MAX else anneal(Q, seed)


def metis(Q: np.ndarray, timeout: float) -> np.ndarray:
    """数耀量生 Metis. Not wired yet: the access code comes at the event, with the API doc. Credentials will come from
    environment variables only (names fixed once the doc is in); never from the repo. The adapter must spend at most
    `timeout` seconds in all (connect, submit, poll, read): solve() stops waiting then, but cannot stop the call."""
    raise MetisUnavailable("Metis 未接入：等比赛现场的兑换码和接口文档（见 docs/quantum.md 的接入清单）")


def bits_or_none(raw, n: int):
    """raw as an int8 0/1 vector of length n, or None: checked as it came, before any conversion (nan, 256.0 or 1.49
    must not round into a valid bit)."""
    try:
        y = np.asarray(raw)
        ok = y.shape == (n,) and y.dtype.kind in "biuf" and bool(np.isfinite(y).all()) and bool(np.isin(y, (0, 1)).all())
    except (TypeError, ValueError):
        return None
    return y.astype(np.int8) if ok else None


def call_metis(Q: np.ndarray, timeout: float):
    """metis(Q) on a daemon thread, waited for at most timeout: a hung call neither blocks solve() nor the process's
    exit (a ThreadPoolExecutor's worker would hold the exit until it returns). Raises TimeoutError."""
    out = {}

    def run():
        try:
            out["x"] = metis(Q, timeout)
        except BaseException as e:  # handed to the caller's thread
            out["e"] = e

    t = threading.Thread(target=run, name="metis", daemon=True)
    t.start()
    t.join(timeout)
    if t.is_alive():
        raise TimeoutError
    if "e" in out:
        raise out["e"]
    return out["x"]


def solve(Q, solver: str = "classical", *, check=None, repair=None, timeout: float = 60.0, seed: int = 0) -> dict:
    """x minimising x @ Q @ x among those passing check(x) -> bool. repair(x) -> x turns the classical answer into one
    that passes (annealing can end in a state that does not), or raises Infeasible. Returns x, energy (recomputed
    here), valid, solver_used, fallback_reason (None unless Metis was asked for and not used), n_vars and seconds.
    Raises Infeasible rather than hand back an x that fails check."""
    Q = np.asarray(Q, float)
    assert Q.ndim == 2 and Q.shape[0] == Q.shape[1], Q.shape
    if solver not in ("classical", "metis"):
        raise ValueError(f"solver: classical or metis, not {solver!r}")
    ok = (lambda x: True) if check is None else (lambda x: bool(check(x)))
    t0 = time.perf_counter()
    x = classical(Q, seed, check)
    if repair is not None:
        x = np.asarray(repair(x), np.int8)
    used, reason = "classical", None
    if solver == "metis":
        try:
            y = bits_or_none(call_metis(Q, timeout), len(Q))
        except TimeoutError:
            reason = f"metis 超时（>{timeout:g}s）"
        except MetisUnavailable as e:
            reason = f"metis 出错：{e}"
        except Exception as e:  # the type only: an HTTP error's text can carry the request, headers, the key
            reason = f"metis 出错：{type(e).__name__}"
        else:
            if y is None:
                reason = "metis 解不是长度对的 0/1 向量"
            elif not ok(y):
                reason = "metis 解违反约束"
            elif ok(x) and energy(Q, y) > energy(Q, x) + 1e-9:
                reason = f"metis 解比经典解差（{energy(Q, y):.4g} > {energy(Q, x):.4g}）"
            else:
                x, used = y, "metis"
    if not ok(x):
        raise Infeasible("经典解法没有找到满足约束的解" + (f"；{reason}" if reason else ""))
    return {"x": x, "energy": energy(Q, x), "valid": True, "solver_used": used, "fallback_reason": reason,
            "n_vars": len(Q), "seconds": time.perf_counter() - t0}
