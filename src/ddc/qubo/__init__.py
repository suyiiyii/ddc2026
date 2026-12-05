"""QUBO: minimise x @ Q @ x over binary x. One entry point, solve(Q, solver), for the hackathon's quantum track
(数耀量生 Metis). "classical" is exact by enumeration up to BRUTE_MAX variables (the best state that passes the
caller's check), else simulated annealing with a fixed seed followed by the caller's repair; "metis" sends the QUBO
to the platform (metis(), configured by environment variables, see README). Whatever answered is re-scored here (energy) and checked here
(check); an answer that breaks the constraints is never handed back. A Metis answer that errs, times out, is not a
0/1 vector of the right length, breaks a constraint or loses to the classical one is replaced by the classical one,
saying why (fallback_reason).
"""
import contextlib
import json
import os
import threading
import time
import urllib.error
import urllib.request

import numpy as np

BRUTE_MAX = 20
CHUNK = 1 << 16
METIS_URL = "https://metis.quantsparkle.cn"
INT_MAX = 8191  # the platform's range for the integer QUBO and for its Ising form (14 bits)
VARS_MAX = 999


class MetisUnavailable(RuntimeError):
    """Raised by the stub. solve() shows its own fixed text for it, never the message."""


class MetisBusy(RuntimeError):
    """A timed-out Metis call is still running: no second one is started beside it."""


class MetisError(RuntimeError):
    """The platform said no (HTTP error or a failed task). The text carries the status, the platform's error code and
    the task id, never the URL, the headers or the key."""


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


def ising_range(Q: np.ndarray) -> int:
    """Largest |J| or |h| of the integer Ising form of x @ Q @ x (x = (1 + s) / 2, times 4 to stay integral):
    J[k,l] = 2 Q[k,l], h[k] = 2 sum_l Q[k,l]. Metis checks this too, apart from the QUBO's own range."""
    off = Q - np.diag(np.diag(Q))
    return int(max(np.abs(2 * off).max(initial=0), np.abs(2 * Q.sum(1)).max(initial=0)))


def to_int(Q: np.ndarray) -> tuple[np.ndarray, float]:
    """(M, s): the symmetric integer matrix Metis takes for a square Q (upper-triangular is fine), M = round(s * (Q +
    Q.T)) at the largest s that keeps M and its Ising form within INT_MAX. x @ M @ x is about 2 s (x @ Q @ x): the
    same minimum up to rounding, which grows as s falls."""
    S = np.asarray(Q, float)
    S = S + S.T
    s = INT_MAX / max(np.abs(S).max(), ising_range(S), 1e-12)
    while True:
        M = np.rint(s * S).astype(np.int64)
        if np.abs(M).max() <= INT_MAX and ising_range(M) <= INT_MAX:
            return M, s
        s *= 0.98


def _http(method: str, url: str, key: str, body, deadline: float, headers: dict | None = None) -> dict:
    left = deadline - time.monotonic()
    if left <= 0:
        raise TimeoutError("metis 超时")
    req = urllib.request.Request(url, method=method, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"} | (headers or {}))
    try:
        with urllib.request.urlopen(req, timeout=left) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        try:
            code = str(json.loads(e.read()).get("error_code", ""))
        except (ValueError, AttributeError):
            code = ""
        raise MetisError(f"HTTP {e.code} {code}".strip()) from None
    except urllib.error.URLError as e:
        if isinstance(e.reason, TimeoutError):
            raise TimeoutError("metis 超时") from None
        raise MetisError(f"连不上 metis：{type(e.reason).__name__}") from None


def submit(M: np.ndarray, optimizer: str = "sa", *, level: str = "fast", samples: int = 10, timeout: float = 300.0,
           parameters: dict | None = None, poll: float = 1.0) -> dict:
    """Send integer M (to_int) to Metis and wait for it: the finished task as the API gives it (task_id, outcome,
    value.values = the best answer, value.meta.samples = every sample with its energy, the times). One deadline over
    submitting and polling; past it an SA task is killed (CIM cannot be) and TimeoutError raised. The key comes from
    METIS_API_KEY only, the address from METIS_BASE_URL (default METIS_URL). optimizer "cim" spends the team's quota on
    every call: level "fast" takes `samples` (at least 10), "ultra" one task."""
    key = os.environ.get("METIS_API_KEY")
    if not key:
        raise MetisUnavailable("没有设置 METIS_API_KEY")
    if optimizer not in ("sa", "cim") or level not in ("fast", "ultra"):
        raise ValueError(f"optimizer sa|cim、level fast|ultra，不是 {optimizer!r} {level!r}")
    M = np.asarray(M)
    if not (M.ndim == 2 and M.shape[0] == M.shape[1] and 1 <= len(M) <= VARS_MAX and (M == M.T).all()
            and M.dtype.kind in "iu" and np.abs(M).max() <= INT_MAX and ising_range(M) <= INT_MAX):
        raise ValueError(f"metis 要 1–{VARS_MAX} 维、对称、整数、在 ±{INT_MAX} 内的矩阵（先用 to_int）")
    url = os.environ.get("METIS_BASE_URL", METIS_URL).rstrip("/") + "/v0/optimization-tasks"
    deadline = time.monotonic() + timeout
    body = {"optimizer": optimizer, "type": "qubo", "matrix": M.tolist(), "offset": 0}
    if optimizer == "cim":
        body |= {"level": level} | ({"sample_number": samples} if level == "fast" else {})
    elif parameters:
        body["parameters"] = parameters
    tid = _http("POST", url, key, body, deadline)["task_id"]
    try:
        while (task := _http("GET", f"{url}/{tid}", key, None, deadline))["status"] != "completed":
            if time.monotonic() + poll >= deadline:
                raise TimeoutError(f"metis 任务 {tid} 超时")
            time.sleep(poll)
    except TimeoutError:
        if optimizer == "sa":  # CIM cannot be killed
            with contextlib.suppress(MetisError, OSError):  # the timeout is what the caller needs to hear about
                _http("POST", f"{url}/{tid}/kill", key, None, time.monotonic() + 5)
        raise
    return task


def metis(Q: np.ndarray, timeout: float) -> np.ndarray:
    """数耀量生 Metis SA: Q made integer (to_int), sent, the best answer's 0/1 values back. SA only: solve() and the
    comparison tables call this for every case, and CIM spends the team's quota on each call, so CIM is only ever
    asked for by name, submit(M, "cim"). Raises MetisUnavailable without METIS_API_KEY, MetisError on a refused or
    failed task, TimeoutError past `timeout`; solve() turns each into the classical answer with the reason."""
    M, _ = to_int(Q)
    task = submit(M, "sa", timeout=timeout)
    if task.get("outcome") != "succeeded":
        raise MetisError(f"任务 {task.get('task_id')} {task.get('error_code') or task.get('outcome')}")
    return task["value"]["values"]


def bits_or_none(raw, n: int):
    """raw as an int8 0/1 vector of length n, or None: checked as it came, before any conversion (nan, 256.0 or 1.49
    must not round into a valid bit)."""
    try:
        y = np.asarray(raw)
        ok = y.shape == (n,) and y.dtype.kind in "biuf" and bool(np.isfinite(y).all()) and bool(np.isin(y, (0, 1)).all())
    except (TypeError, ValueError):
        return None
    return y.astype(np.int8) if ok else None


_inflight: threading.Thread | None = None
_lock = threading.Lock()


def call_metis(Q: np.ndarray, timeout: float):
    """metis(Q) on a daemon thread, waited for at most timeout: a hung call neither blocks solve() nor the process's
    exit (a ThreadPoolExecutor's worker would hold the exit until it returns). Raises TimeoutError, or MetisBusy while
    an earlier call has not ended (its late answer is dropped)."""
    global _inflight
    deadline = time.monotonic() + timeout
    out = {}

    def run():
        try:
            r = ("x", metis(Q, timeout))
        except BaseException as e:  # handed to the caller's thread
            r = ("e", e)
        out["r"] = (time.monotonic(), r)  # one atomic write: when it ended, with what

    with _lock:
        if _inflight is not None and _inflight.is_alive():
            raise MetisBusy
        t = _inflight = threading.Thread(target=run, name="metis", daemon=True)
        t.start()
    t.join(timeout)
    done = out.get("r")
    if done is None or done[0] > deadline:  # ended after the deadline: late, whenever this line runs
        raise TimeoutError
    kind, val = done[1]
    if kind == "e":
        raise val
    return val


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
        except MetisBusy:
            reason = "metis 另一个调用尚未结束，这次没有调用"
        except MetisUnavailable:
            reason = "metis 未接入"
        except MetisError as e:  # built here from the status, the platform's error code and the task id only
            reason = f"metis 出错：{e}"
        except Exception as e:  # never the message: an adapter's error text can carry the request, headers, the key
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
