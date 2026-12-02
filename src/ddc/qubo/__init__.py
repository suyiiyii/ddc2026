"""QUBO: minimise x @ Q @ x over binary x. One entry point, solve(Q, solver), for the hackathon's quantum track
(数耀量生 Metis). "classical" is exact by enumeration up to BRUTE_MAX variables, else simulated annealing with a fixed
seed; "metis" is a stub until the organisers hand out the access code and the API doc. Whatever answered, the answer is
re-scored here (energy) and checked here (check), and a Metis answer that errs, times out, breaks a constraint or loses
to the classical one is replaced by the classical one, saying why (fallback_reason).
"""
import concurrent.futures as cf
import time

import numpy as np

BRUTE_MAX = 20
CHUNK = 1 << 16


class MetisUnavailable(RuntimeError):
    pass


def energy(Q: np.ndarray, x: np.ndarray) -> float:
    x = np.asarray(x, float)
    return float(x @ Q @ x)


def brute(Q: np.ndarray) -> np.ndarray:
    """The exact minimum, every 2**n assignment in chunks; ties go to the smallest index."""
    n = len(Q)
    assert n <= BRUTE_MAX, f"brute force over {n} variables"
    bits = np.arange(n)
    best, best_e = None, np.inf
    for lo in range(0, 1 << n, CHUNK):
        X = ((np.arange(lo, min(lo + CHUNK, 1 << n))[:, None] >> bits) & 1).astype(float)
        e = np.einsum("ij,jk,ik->i", X, Q, X)
        i = int(np.argmin(e))
        if e[i] < best_e - 1e-12:
            best, best_e = X[i], float(e[i])
    return best.astype(np.int8)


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


def classical(Q: np.ndarray, seed: int = 0) -> np.ndarray:
    return brute(Q) if len(Q) <= BRUTE_MAX else anneal(Q, seed)


def metis(Q: np.ndarray, timeout: float) -> np.ndarray:
    """数耀量生 Metis. Not wired yet: the access code comes at the event, with the API doc. Credentials will come from
    environment variables only (names fixed once the doc is in); never from the repo."""
    raise MetisUnavailable("Metis 未接入：等比赛现场的兑换码和接口文档（见 docs/quantum.md 的接入清单）")


def solve(Q, solver: str = "classical", *, check=None, timeout: float = 60.0, seed: int = 0) -> dict:
    """x minimising x @ Q @ x. check(x) -> bool is the caller's constraint test, run on every answer here. Returns x,
    energy (recomputed here), valid, solver_used, fallback_reason (None unless Metis was asked for and not used),
    n_vars and seconds."""
    Q = np.asarray(Q, float)
    assert Q.ndim == 2 and Q.shape[0] == Q.shape[1], Q.shape
    if solver not in ("classical", "metis"):
        raise ValueError(f"solver: classical or metis, not {solver!r}")
    t0 = time.perf_counter()
    x = classical(Q, seed)
    used, reason = "classical", None
    if solver == "metis":
        # shortcut: a timed-out call keeps its thread until it returns; fine for a few calls on stage
        pool = cf.ThreadPoolExecutor(1)
        try:
            y = np.asarray(pool.submit(metis, Q, timeout).result(timeout=timeout)).round().astype(np.int8)
        except cf.TimeoutError:
            reason = f"metis 超时（>{timeout:g}s）"
        except Exception as e:  # anything Metis does wrong falls back; the reason says what
            reason = f"metis 出错：{type(e).__name__}: {e}"
        else:
            if y.shape != x.shape or not np.isin(y, (0, 1)).all():
                reason = f"metis 解的形状或取值不对：{y.shape}"
            elif check is not None and not check(y):
                reason = "metis 解违反约束"
            elif energy(Q, y) > energy(Q, x) + 1e-9:
                reason = f"metis 解比经典解差（{energy(Q, y):.4g} > {energy(Q, x):.4g}）"
            else:
                x, used = y, "metis"
        finally:
            pool.shutdown(wait=False)
    return {"x": x, "energy": energy(Q, x), "valid": bool(check(x)) if check is not None else True,
            "solver_used": used, "fallback_reason": reason, "n_vars": len(Q), "seconds": time.perf_counter() - t0}
