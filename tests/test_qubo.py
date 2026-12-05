import itertools
import json
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

from ddc import qubo
from ddc.qubo import cluster as cc
from ddc.qubo import compare as cp


def rand_q(n, seed):
    return np.triu(np.random.default_rng(seed).normal(size=(n, n)))


def test_brute_is_the_minimum():
    Q = rand_q(8, 0)
    best = min(qubo.energy(Q, x) for x in itertools.product((0, 1), repeat=8))
    assert qubo.energy(Q, qubo.brute(Q)) == pytest.approx(best)


def test_anneal_finds_the_minimum_and_repeats_itself():
    Q = rand_q(14, 1)
    a = qubo.anneal(Q, seed=3)
    assert qubo.energy(Q, a) == pytest.approx(qubo.energy(Q, qubo.brute(Q)))
    assert (a == qubo.anneal(Q, seed=3)).all()


def test_classical_picks_brute_up_to_the_limit():
    r = qubo.solve(rand_q(qubo.BRUTE_MAX, 2))
    assert r["solver_used"] == "classical" and r["fallback_reason"] is None and r["n_vars"] == 20


def test_metis_not_wired_falls_back_saying_so():
    Q = rand_q(6, 3)
    r = qubo.solve(Q, "metis")
    assert r["solver_used"] == "classical" and r["fallback_reason"] == "metis 未接入"
    assert r["energy"] == pytest.approx(qubo.energy(Q, qubo.brute(Q)))
    with pytest.raises(ValueError):
        qubo.solve(Q, "dwave")


@pytest.mark.parametrize("fake, why", [
    (lambda Q, t: 1 - qubo.brute(Q), "比经典解差"),
    (lambda Q, t: np.ones(len(Q)), "违反约束"),
    (lambda Q, t: np.zeros(3), "0/1 向量"),
    (lambda Q, t: 1 / 0, "出错"),
    (lambda Q, t: time.sleep(0.5), "超时"),
])
def test_metis_answers_that_are_not_used(monkeypatch, fake, why):
    monkeypatch.setattr(qubo, "metis", fake)
    Q = rand_q(6, 4)
    r = qubo.solve(Q, "metis", check=lambda x: x.sum() < 6, timeout=0.2)
    assert r["solver_used"] == "classical" and why in r["fallback_reason"], r["fallback_reason"]
    assert r["valid"]
    if qubo._inflight is not None:
        qubo._inflight.join()  # the timed-out call ends before the next test's Metis call


def test_a_good_metis_answer_is_used(monkeypatch):
    monkeypatch.setattr(qubo, "metis", lambda Q, t: qubo.brute(Q))
    r = qubo.solve(rand_q(6, 5), "metis")
    assert r["solver_used"] == "metis" and r["fallback_reason"] is None


def test_qubo_energy_is_minus_the_score_on_valid_groupings():
    rng = np.random.default_rng(6)
    W = rng.normal(size=(5, 5))
    W = (W + W.T) / 2
    cannot = [(0, 1)]
    Q, offset = cc.build(W, cannot, 3)
    for _ in range(20):
        lab = rng.integers(0, 3, 5)
        if lab[0] == lab[1]:
            continue
        x = np.zeros((5, 3))
        x[np.arange(5), lab] = 1
        assert cc.valid(x.ravel(), 5, 3, cannot)
        assert qubo.energy(Q, x.ravel()) + offset == pytest.approx(-cc.score(lab, W))


def test_exact_matches_enumeration():
    rng = np.random.default_rng(7)
    W = rng.normal(size=(6, 6))
    W = (W + W.T) / 2
    cannot = [(0, 2), (3, 4)]
    best = max(cc.score(l, W) for l in itertools.product(range(6), repeat=6) if not cc.violations(l, cannot))
    assert cc.score(cc.exact(W, cannot), W) == pytest.approx(best)


def test_repair_always_gives_a_grouping_within_the_rules():
    W = np.full((4, 4), 0.3)
    cannot = [(0, 1), (2, 3)]
    for x in (np.zeros(12), np.ones(12)):
        lab, fixed = cc.repair(x, W, cannot, 3)
        assert fixed == 4 and cc.violations(lab, cannot) == 0 and len(lab) == 4 and max(lab) < 3


# --- review SU-455, must fix 1: never a grouping that breaks a cannot pair or has more than K groups


def sym(upper, n):
    W = np.zeros((n, n))
    W[np.triu_indices(n, 1)] = upper
    return W + W.T


def check_answer(r, W, cannot, K):
    n = len(W)
    assert r["valid"] and r["violations"] == 0 and max(r["labels"]) < K
    assert (r["x"] == cc.encode(r["labels"], K)).all()  # x, energy and valid are the labels'
    Q, offset = cc.build(W, cannot, K)
    assert r["energy"] == pytest.approx(qubo.energy(Q, r["x"])) == pytest.approx(-r["score"] - offset)
    assert r["score"] == pytest.approx(cc.score(cc.exact(W, cannot, K), W))


def test_review_case_tight_k_gives_the_best_valid_grouping():
    W, cannot = sym([.4, -.3, .05, -.5, .05, .25], 4), [(0, 1), (1, 2)]
    check_answer(cc.solve(W, cannot, 2), W, cannot, 2)  # was [0,0,1,1], valid False


def test_all_repelling_items_in_too_few_groups_still_valid():
    W = sym([-.5] * 3, 3)  # dropping an item from every group used to beat any valid grouping
    check_answer(cc.solve(W, [], 2), W, [], 2)


def test_annealed_answers_are_valid_too():
    rng = np.random.default_rng(8)
    for seed in range(5):
        W = sym(rng.normal(size=28), 8)
        cannot = [(0, 1), (2, 3), (1, 5)]
        r = cc.solve(W, cannot, 3, seed=seed)
        assert r["n_vars"] > qubo.BRUTE_MAX
        assert r["valid"] and r["violations"] == 0 and max(r["labels"]) < 3
        assert (r["x"] == cc.encode(r["labels"], 3)).all()


def test_repair_stays_within_k():
    lab, _ = cc.repair(np.array([1, 0, 0, 1, 0, 0]), np.zeros((3, 3)), [(0, 2), (1, 2)], 2)  # used to make 3 groups
    assert max(lab) < 2 and cc.violations(lab, [(0, 2), (1, 2)]) == 0


def test_k_the_cannot_pairs_do_not_fit_in_raises():
    with pytest.raises(qubo.Infeasible):
        cc.solve(np.zeros((3, 3)), [(0, 1), (1, 2), (0, 2)], 2)
    with pytest.raises(qubo.Infeasible):
        qubo.solve(rand_q(4, 9), check=lambda x: False)


def test_a_valid_metis_answer_is_not_judged_against_an_invalid_one(monkeypatch):
    W, cannot = sym([.4, -.3, .05, -.5, .05, .25], 4), [(0, 1), (1, 2)]
    monkeypatch.setattr(qubo, "metis", lambda Q, t: cc.encode(cc.exact(W, cannot, 2), 2))
    r = cc.solve(W, cannot, 2, "metis")
    assert r["solver_used"] == "metis" and r["fallback_reason"] is None
    check_answer(r, W, cannot, 2)


# --- must fix 2: Metis's answer is checked as it came, before any conversion


@pytest.mark.parametrize("Q, raw", [([[1.0]], [256.0]), ([[1.0]], [np.nan]), ([[-1.0]], [1.49]), ([[1.0]], ["0"]),
                                     ([[1.0]], None), ([[1.0]], [[0]]), ([[1.0]], [np.inf])])
def test_metis_values_that_are_not_bits_fall_back(monkeypatch, Q, raw):
    monkeypatch.setattr(qubo, "metis", lambda Q, t: raw)
    r = qubo.solve(np.array(Q), "metis")
    assert r["solver_used"] == "classical" and "0/1 向量" in r["fallback_reason"]


def test_metis_bools_and_floats_that_are_bits_are_taken(monkeypatch):
    for raw in ([True], [1.0]):
        monkeypatch.setattr(qubo, "metis", lambda Q, t: raw)
        assert qubo.solve(np.array([[-1.0]]), "metis")["solver_used"] == "metis"


# --- should fix: a hung Metis call holds neither solve() nor the process; errors do not leak the request


def test_hung_metis_does_not_hold_the_exit():
    code = ("import threading, numpy as np\nfrom ddc import qubo\ncalls = []\n"
            "qubo.metis = lambda Q, t: calls.append(1) or threading.Event().wait()\n"
            "for _ in range(3): print(qubo.solve(np.eye(3), 'metis', timeout=0.1)['fallback_reason'])\n"
            "print('starts', len(calls))\n")
    t = time.perf_counter()
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    first, second, third, starts = out.stdout.splitlines()
    assert first == "metis 超时（>0.1s）"
    assert second == third == "metis 另一个调用尚未结束，这次没有调用"
    assert starts == "starts 1"
    assert time.perf_counter() - t < 20


class AdapterError(qubo.MetisUnavailable):
    pass


@pytest.mark.parametrize("kind, reason", [(RuntimeError, "metis 出错：RuntimeError"), (ValueError, "metis 出错：ValueError"),
                                          (qubo.MetisUnavailable, "metis 未接入"), (AdapterError, "metis 未接入")])
def test_metis_error_reason_carries_no_exception_text(monkeypatch, kind, reason):
    def boom(Q, t):
        raise kind("URL_OR_HEADER_REVIEW_CANARY POST https://metis.example/api?key=SECRET123")
    monkeypatch.setattr(qubo, "metis", boom)
    r = qubo.solve(rand_q(3, 10), "metis")
    assert r["fallback_reason"] == reason


def test_at_most_one_metis_call_in_flight(monkeypatch):
    import threading
    gate, calls = threading.Event(), []

    def slow(Q, t):
        calls.append(1)
        gate.wait()
        return np.zeros(len(Q))

    monkeypatch.setattr(qubo, "metis", slow)
    Q = rand_q(3, 11)
    try:
        assert "超时" in qubo.solve(Q, "metis", timeout=0.05)["fallback_reason"]
        assert qubo.solve(Q, "metis", timeout=0.05)["fallback_reason"] == "metis 另一个调用尚未结束，这次没有调用"
        assert len(calls) == 1
    finally:
        gate.set()
        qubo._inflight.join(5)
    assert not qubo._inflight.is_alive()
    monkeypatch.setattr(qubo, "metis", lambda Q, t: qubo.brute(Q))
    assert qubo.solve(Q, "metis")["solver_used"] == "metis"  # a late answer is dropped, the next call goes ahead


def test_an_answer_that_lands_after_the_deadline_is_late(monkeypatch):
    """The worker ends between join() returning and the verdict: still a timeout (is_alive() there took it)."""
    import threading
    gate = threading.Event()

    class Racy(threading.Thread):
        def join(self, timeout=None):
            super().join(timeout)
            if timeout is not None:  # call_metis's wait: let the worker finish now, past the deadline
                gate.set()
                super().join(5)

    monkeypatch.setattr(qubo, "metis", lambda Q, t: gate.wait() and np.ones(len(Q)))
    monkeypatch.setattr(qubo.threading, "Thread", Racy)
    try:
        r = qubo.solve(np.array([[-1.0]]), "metis", timeout=0.02)
    finally:
        gate.set()
        qubo._inflight.join(5)
    assert not qubo._inflight.is_alive()
    assert r["solver_used"] == "classical" and r["fallback_reason"] == "metis 超时（>0.02s）"


# --- should fix: K can cut the best grouping off, and the tables show both


def test_k_cut_is_reported():
    P = np.full((5, 5), .10)
    P[0, :] = P[:, 0] = .60
    np.fill_diagonal(P, 1)
    comp, ek, eall, q = cp.todos_case(P, [0, 1, 2, 3, 4])
    assert comp["组数"] == 1 and "K=3" in ek["方法"] and "不限 K" in eall["方法"]
    assert ek["目标值"] == pytest.approx(-0.2) and eall["目标值"] == pytest.approx(0.1) and eall["组数"] == 4
    assert q["目标值"] == pytest.approx(ek["目标值"])


# --- should fix: the todo generator writes every bridge it says it does


def test_todos_bridges_are_all_written_and_symmetric():
    for seed in range(5):
        P, truth = cp.todos(seed, chains=3, spread=0)
        assert (P == P.T).all()
        cross = [(i, j) for i in range(len(P)) for j in range(i + 1, len(P)) if truth[i] != truth[j]]
        assert sum(P[i, j] == .75 for i, j in cross) == 3
        assert not (cp.todos(seed, chains=0, spread=0)[0] == .75).any()


# --- should fix: unbiased seeds, losses listed


# --- round 2: every line says which solver answered; hits counted on raw scores; W symmetric; colouring at scale


def test_sweep_lines_name_the_solver_and_the_fallback():
    for rows in cp.sweep("metis", seeds=[0]).values():
        assert all(r["求解器"] == "classical" and r["退回原因"] == "metis 未接入" for r in rows)
    for rows in cp.sweep(seeds=[0]).values():
        assert all(r["求解器"] == "classical" and r["退回原因"] == "-" for r in rows)


def test_cli_tables_show_the_solver_on_every_qubo_line(capsys):
    cp.main(["--solver", "metis", "--seeds", "0"])
    out = capsys.readouterr().out
    qubo_lines = [l for l in out.splitlines() if l.startswith("| QUBO") or l.startswith("| 0 |")]
    assert len(qubo_lines) == 8 and all("metis 未接入" in l and "classical" in l for l in qubo_lines)
    assert "| 求解器 | 退回原因 |" in out and "固定合成分布上的结果" in out


def test_tally_counts_hits_on_raw_scores():
    r = {"QUBO ARI": 1, "基线 ARI": 1, "求解器": "classical", "_qubo": 1.0001, "_ek": 1.0004, "_eall": 1.0004}
    assert "达到同 K 穷举最优 0/1 次" in cp.tally([r])


def test_nearly_symmetric_w_is_made_symmetric_first():
    M = np.array([[0, -4, 0, 4], [2, 0, -2, -3], [2, 0, 0, -4], [3, 4, -1, 0]])
    W = 1e-9 * M  # within np.allclose: accepted
    S = (W + W.T) / 2
    r = cc.solve(W, K=2)
    assert r["score"] == pytest.approx(cc.score(cc.exact(S, [], 2), S), abs=1e-15)  # was 2e-9 best, -3e-9 handed back
    assert r["labels"] == cc.solve(S, K=2)["labels"]


def test_asymmetric_w_is_refused():
    with pytest.raises(ValueError):
        cc.solve(np.array([[0, -2, 0], [-4, 0, 1], [4, -1, 0]]), K=2)


def test_colouring_has_no_recursion_limit_and_splits_pieces():
    assert cc.color(1000, [], 1) == [0] * 1000
    cannot = [p for b in range(0, 996, 4) for p in ((b, b + 1), (b + 1, b + 2), (b + 2, b + 3), (b + 3, b))]
    cannot += [(996, 997), (997, 998), (996, 998)]
    t = time.perf_counter()
    assert cc.color(1000, cannot, 2) is None
    with pytest.raises(qubo.Infeasible):
        cc.solve(np.zeros((1000, 1000)), cannot, 2)
    lab = cc.color(1000, cannot, 3)
    assert lab and max(lab) < 3 and cc.violations(lab, cannot) == 0
    assert time.perf_counter() - t < 10


def test_colouring_matches_enumeration():
    rng = np.random.default_rng(12)
    for _ in range(300):
        n, K = int(rng.integers(1, 7)), int(rng.integers(1, 4))
        cannot = [(i, j) for i in range(n) for j in range(i + 1, n) if rng.random() < .4]
        feasible = any(not cc.violations(l, cannot) for l in itertools.product(range(K), repeat=n))
        lab = cc.color(n, cannot, K)
        assert (lab is not None) == feasible
        assert lab is None or (cc.violations(lab, cannot) == 0 and max(lab) < K)


def test_sweep_lists_losses_too():
    sw = cp.sweep(seeds=[6])
    (voice,), (todo,) = sw.values()
    assert voice["QUBO ARI"] < voice["基线 ARI"]  # seed 6: QUBO scores higher, yet groups worse than greedy
    assert voice["QUBO 目标值"] >= voice["基线目标值"] and "差 1 次" in cp.tally([voice])
    assert voice["QUBO 违反约束"] == todo["QUBO 违反约束"] == 0


# --- should fix: a manual apart pin, as each side reads it


def test_apart_pin_greedy_checks_only_the_leader_qubo_keeps_it():
    vs, V, truth, link, apart = cp.apart_case()
    greedy, _, _, q = cp.speakers_case(vs, V, truth, link, apart=apart)
    assert greedy["违反约束"] == 1 and greedy["组数"] == 1
    assert q["违反约束"] == 0 and q["ARI"] == 1


# --- small ones


def test_empty_input_is_an_empty_grouping():
    r = cc.solve(np.zeros((0, 0)))
    assert r["labels"] == [] and r["score"] == 0 and r["valid"]
    assert "空输入" in cc.solve([], solver="metis")["fallback_reason"]
    assert cc.exact(np.zeros((0, 0))) == []
    with pytest.raises(ValueError):
        cc.solve(np.zeros((2, 2)), K=0)


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(not (ROOT / ".git").exists(), reason="not a git checkout")
def test_fork_secrets_and_databases_stay_out_of_git():
    for path in ("server/.env", "server/live.db", "server/data/live.db", "server/alldayrec/.env", "server/x.db-wal"):
        assert subprocess.run(["git", "check-ignore", "-q", f"vendor/alldayrec/{path}"], cwd=ROOT).returncode == 0, path
    assert subprocess.run(["git", "check-ignore", "-q", "vendor/alldayrec/server/alldayrec/speakers.py"], cwd=ROOT).returncode == 1


def test_docs_penalty_matches_the_code():
    C, P = cc.penalties(np.array([[0, .5], [.5, 0]]), [])
    assert C == P == pytest.approx(.5 * 1.1 + .01)
    assert "1.1 + 0.01" in (ROOT / "docs/quantum.md").read_text()


def test_ari():
    assert cc.ari([0, 0, 1, 1], [5, 5, 2, 2]) == 1
    assert cc.ari([0, 0, 1, 1], [0, 1, 0, 1]) < 0


def test_trap_greedy_errs_qubo_does_not():
    greedy, best, _, q = cp.speakers_case(*cp.trap())
    assert greedy["ARI"] < 1 and greedy["目标值"] < best["目标值"]
    assert q["ARI"] == best["ARI"] == 1 and q["目标值"] == best["目标值"] and q["违反约束"] == 0


def test_synthetic_voices_qubo_reaches_the_best_and_keeps_conversations_apart():
    vs, V, truth = cp.voices(1)
    greedy, best, _, q = cp.speakers_case(vs, V, truth, 0.5)
    assert q["目标值"] == pytest.approx(best["目标值"]) and q["违反约束"] == 0
    assert q["ARI"] >= greedy["ARI"]


def test_chain_components_merge_all_qubo_splits():
    comp, best, _, q = cp.todos_case(*cp.chain())
    assert comp["组数"] == 1 and comp["ARI"] == 0
    assert q["ARI"] == best["ARI"] == 1


def test_synthetic_todos_qubo_beats_components():
    comp, best, _, q = cp.todos_case(*cp.todos(1))
    assert q["目标值"] == pytest.approx(best["目标值"]) and q["ARI"] > comp["ARI"]


def test_vendored_greedy_loads_without_the_server():
    mod = cp.greedy_module()
    assert mod.cluster and "alldayrec" not in __import__("sys").modules


# -- the Metis client against a fake platform, and the recorded real run --------------------------------------------
@pytest.fixture
def platform(monkeypatch):
    """A fake /v0/optimization-tasks: answers the best state of each task as values, or what the test sets."""
    st = {"seen": [], "status": "completed", "http": 202, "answer": None}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def reply(self, code, body):
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n)) if n else None
            st["seen"].append(("POST", self.path, self.headers["Authorization"], body))
            if self.path.endswith("/kill"):
                return self.reply(200, {})
            if st["http"] != 202:
                return self.reply(st["http"], {"error_code": "MATRIX_NOT_SYMMETRIC", "error_message": "no"})
            st["M"] = np.array(body["matrix"])
            self.reply(202, {"task_id": "t-1"})

        def do_GET(self):
            st["seen"].append(("GET", self.path, self.headers["Authorization"], None))
            if st["status"] != "completed":
                return self.reply(200, {"task_id": "t-1", "status": st["status"]})
            x = st["answer"] if st["answer"] is not None else qubo.brute(st["M"]).tolist()
            self.reply(200, {"task_id": "t-1", "status": "completed", "outcome": "succeeded",
                             "value": {"type": "qubo", "values": x, "energy": int(np.array(x) @ st["M"] @ np.array(x))}})

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setenv("METIS_API_KEY", "test-key")
    monkeypatch.setenv("METIS_BASE_URL", f"http://127.0.0.1:{srv.server_port}/")
    yield st
    srv.shutdown()
    srv.server_close()


def test_to_int_fits_and_keeps_the_minimum():
    Q = rand_q(10, 4)
    M, _ = qubo.to_int(Q)
    assert (M == M.T).all() and np.abs(M).max() <= qubo.INT_MAX and qubo.ising_range(M) <= qubo.INT_MAX
    assert qubo.energy(Q, qubo.brute(M.astype(float))) == pytest.approx(qubo.energy(Q, qubo.brute(Q)))


def test_metis_through_solve_sends_sa_by_default(platform):
    Q = rand_q(8, 5)
    r = qubo.solve(Q, "metis")
    assert r["solver_used"] == "metis" and r["fallback_reason"] is None
    post = platform["seen"][0]
    assert post[1] == "/v0/optimization-tasks" and post[2] == "Bearer test-key"
    assert {k: post[3][k] for k in ("optimizer", "type", "offset")} == {"optimizer": "sa", "type": "qubo", "offset": 0}


def test_metis_cim_fast_asks_for_samples_only_by_name(platform, monkeypatch):
    monkeypatch.setenv("METIS_OPTIMIZER", "cim")  # not read: metis() is SA only
    qubo.metis(rand_q(4, 6), 10)
    assert platform["seen"][0][3]["optimizer"] == "sa"
    qubo.submit(qubo.to_int(rand_q(4, 6))[0], "cim", timeout=10)
    body = platform["seen"][-2][3]
    assert body["optimizer"] == "cim" and body["level"] == "fast" and body["sample_number"] == 10 and "parameters" not in body


def test_metis_refusal_names_the_code_not_the_key(platform):
    platform["http"] = 422
    with pytest.raises(qubo.MetisError) as e:
        qubo.metis(rand_q(4, 7), 10)
    assert "MATRIX_NOT_SYMMETRIC" in str(e.value) and "test-key" not in str(e.value) and "127.0.0.1" not in str(e.value)
    r = qubo.solve(rand_q(4, 7), "metis")
    assert r["solver_used"] == "classical" and r["fallback_reason"] == "metis 出错：HTTP 422 MATRIX_NOT_SYMMETRIC"


def test_metis_timeout_kills_the_sa_task(platform):
    platform["status"] = "running"
    with pytest.raises(TimeoutError):
        qubo.submit(np.array([[-2, 1], [1, -2]]), "sa", timeout=0.5, poll=0.05)
    assert platform["seen"][-1][:2] == ("POST", "/v0/optimization-tasks/t-1/kill")


def test_metis_without_key_is_not_wired():
    with pytest.raises(qubo.MetisUnavailable):
        qubo.metis(rand_q(3, 8), 10)


def test_recorded_cim_run_is_this_repo_s_qubo():
    """data/metis: the real voices window sent to CIM Fast. Rebuilt here, the platform's energies of all 10 samples
    match, so the matrix is the one it solved; its best sample is valid with ARI 0.862."""
    case = json.loads((Path(__file__).resolve().parents[1] / "data/metis/voice-2026-09-18.json").read_text())
    W = np.array(case["cos"]) - case["threshold"]
    np.fill_diagonal(W, 0)
    n, K, conv = len(W), case["K"], case["conversation"]
    cannot = [(i, j) for i in range(n) for j in range(i + 1, n) if conv[i] == conv[j]]
    M, _ = qubo.to_int(cc.build(W, cannot, K)[0])
    X = [np.array([int(c) for c in r["values"]]) for r in case["metis_cim"]["samples"]]
    assert [int(x @ M @ x) for x in X] == [r["energy"] for r in case["metis_cim"]["samples"]]
    best = X[0]
    assert cc.valid(best, n, K, cannot)
    lab = cc.canon(best.reshape(n, K).argmax(1).tolist())
    assert cc.ari(lab, case["truth"]) == pytest.approx(0.862, abs=1e-3) and cc.score(lab, W) == pytest.approx(115.17, abs=0.01)
    assert sum(cc.valid(x, n, K, cannot) for x in X) == 6
