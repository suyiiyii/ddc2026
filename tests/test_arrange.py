import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

from ddc import arrange, qubo
from ddc.arrange import Item, Slot


def rand_problem(n_items, n_slots, seed):
    rng = np.random.default_rng(seed)
    items = [Item(chr(65 + i), f"o{i}", "tool" if i % 2 else "daily", tuple(rng.uniform(0.15, 0.4, 2)),
                  float(rng.uniform(0.03, 0.15)), frequent=bool(i % 3 == 0)) for i in range(n_items)]
    slots = [Slot(f"S{j}", tuple(rng.uniform(0.15, 0.4, 2)), "左" if j % 2 else "右", 0.10 if j % 4 == 0 else 0.2,
                  near=j < n_slots // 2) for j in range(n_slots)]
    return arrange.problem(items, slots, {"tool": "左", "daily": "右"})


def test_prefilter_says_why_and_drops_pairs():
    items = [Item("A", "a", "tool", (0.3, 0), 0.05), Item("B", "b", "tool", (0.3, 0), 0.05, graspable=False),
             Item("C", "c", "tool", (0.6, 0), 0.05, reachable=False), Item("D", "d", "tool", (0.3, 0), 0.3)]
    slots = [Slot("S1", (0.3, 0.1), "左", 0.2), Slot("S2", (0.3, -0.1), "右", 0.04), Slot("S3", (0.5, 0), "左", 0.5, reachable=False)]
    p = arrange.problem(items, slots, {"tool": "左"})
    assert [it.id for it in p.items] == ["A"] and p.pairs == [(0, 0)]
    assert p.skipped == {"B": "不可抓", "C": "不可达", "D": "没有放得下的可达槽位"}
    assert p.cost[0, 0] == pytest.approx(0.1)  # right zone, not frequent: distance only


def test_qubo_minimum_is_the_exact_assignment():
    p = rand_problem(3, 5, 0)
    q = arrange.build_qubo(p)
    Q = q["Q"]
    assert Q.dtype == np.int64 and (Q == Q.T).all() and len(Q) <= qubo.BRUTE_MAX
    x = qubo.brute(Q)  # the true minimum over every 0/1 state, valid or not
    assert arrange.check(p, x)[1] == []
    rounded = lambda y: sum(round(p.cost[p.pairs[k]] * q["scale"]) for k in np.flatnonzero(y))
    assert qubo.energy(Q, x) + q["offset"] == rounded(x)  # x @ Q @ x + offset = rounded cost
    e = arrange.exact(p)
    assert rounded(x) == rounded(e) and arrange.cost(p, x) == pytest.approx(arrange.cost(p, e), abs=1e-2)


@pytest.mark.parametrize("n_items, n_slots", [(4, 6), (6, 8), (10, 12)])
def test_qubo_fits_metis_ranges(n_items, n_slots):
    q = arrange.build_qubo(rand_problem(n_items, n_slots, 1))
    Q = q["Q"]
    assert np.abs(Q).max() <= arrange.QUBO_MAX and arrange.ising_range(Q) <= arrange.QUBO_MAX
    assert q["penalty"] % 2 == 0 and q["round_err_m"] <= 0.5 / q["scale"] + 1e-12


def test_qubo_range_too_tight_raises_and_ising_is_checked():
    p = rand_problem(4, 6, 2)
    assert arrange.build_qubo(p, limit=2000)["scale"] < arrange.build_qubo(p)["scale"]
    with pytest.raises(ValueError):
        arrange.build_qubo(p, limit=3)
    Q = np.array([[-5, 3], [3, -5]])
    assert arrange.ising_range(Q) == 6  # J = 2*3, h = 2*(-2)


def test_check_catches_every_violation():
    p = rand_problem(3, 4, 3)
    x = arrange.exact(p)
    assert arrange.check(p, x)[1] == []
    assert "长度" in arrange.check(p, x[:-1])[1][0]
    assert arrange.check(p, np.zeros_like(x))[1] == [f"{it.id} {it.name} 放了 0 个槽位" for it in p.items]
    two = x.copy()
    two[[k for k, (i, _) in enumerate(p.pairs) if i == 0]] = 1
    assert any("放了" in e and "个槽位" in e for e in arrange.check(p, two)[1])
    shared = np.zeros_like(x)
    j = p.pairs[0][1]
    shared[[k for k, (_, s) in enumerate(p.pairs) if s == j]] = 1
    assert any(e.startswith(f"槽位 {p.slots[j].id}") for e in arrange.check(p, shared)[1])


def test_exact_and_local_sa_agree():
    for seed in range(3):
        p = rand_problem(5, 7, 10 + seed)
        ex, sa = arrange.solve(p, "exact"), arrange.solve(p, "sa", seed=seed)
        assert ex["valid"] and sa["valid"], sa["errors"]
        assert sa["cost"] <= ex["cost"] * 1.05 + 0.02  # SA is a heuristic: close, not guaranteed equal


def test_no_valid_assignment_is_infeasible():
    p = arrange.problem([Item("A", "a", "t", (0.3, 0), 0.05), Item("B", "b", "t", (0.3, 0), 0.05)],
                        [Slot("S1", (0.3, 0.1), "左", 0.2)], {})
    with pytest.raises(qubo.Infeasible):
        arrange.exact(p)


# --- Metis client against a fake server (never the real one) ----------------------------------------------------------

class Fake:
    def __init__(self, statuses=("RUNNING", "SUCCEEDED"), result=None, code=202):
        self.statuses, self.result, self.code, self.seen = list(statuses), result, code, []


@pytest.fixture
def fake(monkeypatch):
    f = Fake()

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
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            f.seen.append(("POST", self.path, self.headers["Authorization"], body))
            self.reply(f.code, {"id": "task-1"} if f.code == 202 else {"error": "no"})

        def do_GET(self):
            f.seen.append(("GET", self.path, self.headers["Authorization"], None))
            if self.path.endswith("/result"):
                self.reply(200, f.result)
            else:
                self.reply(200, {"id": "task-1", "status": f.statuses.pop(0) if len(f.statuses) > 1 else f.statuses[0]})

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setenv("METIS_API_KEY", "test-key")
    monkeypatch.setenv("METIS_BASE_URL", f"http://127.0.0.1:{srv.server_port}/")
    yield f
    srv.shutdown()
    srv.server_close()


def test_metis_request_and_result(fake):
    p = rand_problem(4, 6, 4)
    q = arrange.build_qubo(p)
    good = arrange.exact(p)
    bad = good.copy()
    bad[:] = 1
    fake.result = {"solutions": [{"values": bad.tolist()}, {"values": [0, 1]}, {"values": good.tolist()}]}
    r = arrange.solve(p, "metis", backend="cim_fast", sample_number=1, poll=0.01)
    assert r["valid"] and r["task_id"] == "task-1" and r["returned"] == 3 and r["samples"] == 2  # the short one dropped
    assert r["cost"] == pytest.approx(arrange.cost(p, good))
    method, path, auth, body = fake.seen[0]
    assert (method, path, auth) == ("POST", "/v0/optimization-tasks", "Bearer test-key")
    assert body["backend"] == "cim_fast" and body["sample_number"] == 1
    assert np.array_equal(np.array(body["model"]["matrix"]), q["Q"]) and body["model"]["type"] == "QUBO"
    assert [s[1] for s in fake.seen[1:]] == ["/v0/optimization-tasks/task-1"] * 2 + ["/v0/optimization-tasks/task-1/result"]


def test_metis_sa_sends_no_sample_number_and_invalid_answer_is_reported(fake):
    p = rand_problem(3, 4, 5)
    fake.result = {"solutions": [{"values": [1] * len(p.pairs)}]}
    r = arrange.solve(p, "metis", poll=0.01)
    assert "sample_number" not in fake.seen[0][3] and fake.seen[0][3]["backend"] == "sa"
    assert not r["valid"] and r["cost"] is None and r["errors"]


@pytest.mark.parametrize("setup, err", [
    (lambda f: setattr(f, "statuses", ["FAILED"]), "task-1 FAILED"),
    (lambda f: setattr(f, "code", 401), "HTTP 401"),
])
def test_metis_failures_name_no_key(fake, setup, err):
    setup(fake)
    with pytest.raises(arrange.MetisError) as e:
        arrange.metis(np.array([[-2, 1], [1, -2]]), poll=0.01)
    assert err in str(e.value) and "test-key" not in str(e.value)


def test_metis_times_out(fake):
    fake.statuses = ["RUNNING"]
    with pytest.raises(TimeoutError):
        arrange.metis(np.array([[-2, 1], [1, -2]]), timeout=0.3, poll=0.05)


def test_metis_refuses_without_key_or_out_of_range(monkeypatch):
    monkeypatch.delenv("METIS_API_KEY", raising=False)
    with pytest.raises(arrange.MetisError, match="METIS_API_KEY"):
        arrange.metis(np.array([[1]]))
    monkeypatch.setenv("METIS_API_KEY", "k")
    monkeypatch.setenv("METIS_BASE_URL", "http://127.0.0.1:9")  # never reached: checked before any request
    for Q in (np.array([[1, 2], [3, 1]]), np.array([[0.5]]), np.array([[9000]]), np.array([[-1, 5000], [5000, -1]])):
        with pytest.raises(ValueError):
            arrange.metis(Q)


def test_demo_on_clutter_seed7(tmp_path, capsys):
    sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
    import arrange_demo

    assert arrange_demo.main(["--out", str(tmp_path / "a.png")]) == 0
    assert (tmp_path / "a.png").stat().st_size > 0
    runs = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith("{")]
    assert [r["solver"] for r in runs] == ["exact", "sa"] and all(r["valid"] for r in runs)
    assert runs[1]["cost"] <= runs[0]["cost"] * 1.05
