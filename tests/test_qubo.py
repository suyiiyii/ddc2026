import itertools
import time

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
    assert r["solver_used"] == "classical" and "未接入" in r["fallback_reason"]
    assert r["energy"] == pytest.approx(qubo.energy(Q, qubo.brute(Q)))
    with pytest.raises(ValueError):
        qubo.solve(Q, "dwave")


@pytest.mark.parametrize("fake, why", [
    (lambda Q, t: 1 - qubo.brute(Q), "比经典解差"),
    (lambda Q, t: np.ones(len(Q)), "违反约束"),
    (lambda Q, t: np.zeros(3), "形状"),
    (lambda Q, t: 1 / 0, "出错"),
    (lambda Q, t: time.sleep(1), "超时"),
])
def test_metis_answers_that_are_not_used(monkeypatch, fake, why):
    monkeypatch.setattr(qubo, "metis", fake)
    Q = rand_q(6, 4)
    r = qubo.solve(Q, "metis", check=lambda x: x.sum() < 6, timeout=0.2)
    assert r["solver_used"] == "classical" and why in r["fallback_reason"], r["fallback_reason"]
    assert r["valid"]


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


def test_decode_always_gives_a_grouping_within_the_rules():
    W = np.full((4, 4), 0.3)
    cannot = [(0, 1), (2, 3)]
    for x in (np.zeros(12), np.ones(12)):
        lab, fixed = cc.decode(x, W, cannot, 3)
        assert fixed == 4 and cc.violations(lab, cannot) == 0 and len(lab) == 4


def test_ari():
    assert cc.ari([0, 0, 1, 1], [5, 5, 2, 2]) == 1
    assert cc.ari([0, 0, 1, 1], [0, 1, 0, 1]) < 0


def test_trap_greedy_errs_qubo_does_not():
    greedy, best, q = cp.speakers_case(*cp.trap())
    assert greedy["ARI"] < 1 and greedy["目标值"] < best["目标值"]
    assert q["ARI"] == best["ARI"] == 1 and q["目标值"] == best["目标值"] and q["违反约束"] == 0


def test_synthetic_voices_qubo_reaches_the_best_and_keeps_conversations_apart():
    vs, V, truth = cp.voices(1)
    greedy, best, q = cp.speakers_case(vs, V, truth, 0.5)
    assert q["目标值"] == pytest.approx(best["目标值"]) and q["违反约束"] == 0
    assert q["ARI"] >= greedy["ARI"]


def test_chain_components_merge_all_qubo_splits():
    comp, best, q = cp.todos_case(*cp.chain())
    assert comp["组数"] == 1 and comp["ARI"] == 0
    assert q["ARI"] == best["ARI"] == 1


def test_synthetic_todos_qubo_beats_components():
    comp, best, q = cp.todos_case(*cp.todos(1))
    assert q["目标值"] == pytest.approx(best["目标值"]) and q["ARI"] > comp["ARI"]


def test_vendored_greedy_loads_without_the_server():
    mod = cp.greedy_module()
    assert mod.cluster and "alldayrec" not in __import__("sys").modules
