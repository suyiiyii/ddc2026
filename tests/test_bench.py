import json

import numpy as np
import pytest

from ddc import bench
from ddc.runlog import RunLog


def test_shipped_scenarios_load():
    names = {bench.load(p)["name"] for p in bench.SCENARIOS.glob("*.json")}
    assert {"real-owner", "default-blocks", "clutter-7", "clutter-2"} <= names


def test_load_rejects_a_bad_check(tmp_path):
    p = tmp_path / "x.json"
    p.write_text(json.dumps({"scene": "default", "utterances": [{"text": "hi", "checks": [{"in": "kitchen", "obj": "a"}]}]}))
    with pytest.raises(AssertionError, match="bad check"):
        bench.load(p)


def test_judge():
    pos = {"a": np.array([0.36, 0.0, 0.02]), "b": np.array([0.2, 0.1, 0.02]), "c": np.array([0.2, 0.2, 0.02]),
           "d": np.array([0.2, 0.3, 0.02]), "e": np.array([0.25, 0.2, 0.02]), "f": np.array([0.2, 0.22, 0.02])}.__getitem__
    assert bench.judge({"in": "user", "obj": "a"}, pos) is None
    assert "b 不在 user" in bench.judge({"in": "user", "obj": "b"}, pos)
    assert bench.judge({"away": "a", "from": ["b", "c"], "min": 0.08}, pos) is None
    assert "c 0.100" in bench.judge({"away": "b", "from": ["c", "a"], "min": 0.15}, pos)
    assert bench.judge({"line": ["b", "c", "d"]}, pos) is None
    assert "没排成一条线" in bench.judge({"line": ["b", "c", "d", "e"]}, pos)
    assert "太挤" in bench.judge({"line": ["b", "c", "f"]}, pos)


def _result(sha, oks, seconds):
    return {"sha": sha, "runs": [{"scenario": "s", "rep": r, "utterances": [
        {"i": 0, "text": "把它给我", "ok": ok, "failures": [] if ok else ["red_block 不在 user"], "seconds": seconds, "llm_rounds": 3, "tool_calls": 2}]}
        for r, ok in enumerate(oks)]}


def test_table_and_compare():
    old, new = _result("aaa", [False, False], 40.0), _result("bbb", [True, False], 20.0)
    assert "s#0 把它给我 | 1/2 | 20.0 | 3.0 | 2.0 | red_block 不在 user" in bench.table(new)
    assert "s#0 把它给我 | 0/2 → 1/2 | 40.0 → 20.0 | 3.0 → 3.0" in bench.compare(old, new)


def test_run_scenario_with_fake_llm(tmp_path, monkeypatch):
    """The real run path on the sim (color perception, no network): rounds, settle, ground-truth verdict, run dir."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DDC_LLM_BASE_URL", "http://llm.invalid/v1")
    monkeypatch.setenv("DDC_LLM_API_KEY", "test")
    for k in ("ALLDAYREC_URL", "LIVE_RECORD_URL"):
        monkeypatch.delenv(k, raising=False)
    replies = iter([{"tool_calls": [{"id": "1", "function": {"name": "look", "arguments": "{}"}}]}, {"content": "好的。"}])
    orig = RunLog.transport
    monkeypatch.setattr(RunLog, "transport", lambda self, purpose, inner=None: orig(self, purpose, lambda *a: {"choices": [{"message": next(replies)}]}))
    s = {"name": "t", "scene": "default", "seed": None, "perception": "color",
         "utterances": [{"text": "把蓝色圆柱递给我", "checks": [{"in": "user", "obj": "blue_cylinder"}]}]}

    out = bench.run_scenario(s)

    [u] = out["utterances"]
    assert (u["ok"], u["llm_rounds"]) == (False, 2)
    assert u["failures"] == [f for f in u["failures"] if "blue_cylinder 不在 user" in f]  # parked, hands empty, no error
    assert u["tool_calls"] >= 1 and u["seconds"] > 0
    assert (tmp_path / out["run_dir"] / "events.jsonl").exists()


def test_shipped_new_scenarios_and_their_objects():
    for p in bench.SCENARIOS.glob("*.json"):
        s = bench.load(p)
        assert bench.objects(s), p  # every scenario checks something on the bench
    s = bench.load(bench.SCENARIOS / "world-real.json")
    assert {"red_tape", "black_tape", "phillips_screwdriver"} <= bench.objects(s)


def test_judge_new_checks():
    now = {"a": np.array([0.30, 0.00, 0.02]), "b": np.array([0.30, 0.10, 0.02])}
    pos = now.__getitem__
    before = {"a": np.array([0.30, 0.01, 0.02]), "b": np.array([0.20, 0.10, 0.02])}
    assert bench.judge({"near": "a", "to": "b", "max": 0.12}, pos) is None
    assert "超过 0.05" in bench.judge({"near": "a", "to": "b", "max": 0.05}, pos)
    assert bench.judge({"still": ["a"]}, pos, before=before) is None
    assert "动了不该动的：b 0.100" in bench.judge({"still": ["a", "b"]}, pos, before=before)
    assert bench.judge({"back": "a", "tol": 0.05}, pos, start=before) is None
    assert "b 没放回原处" in bench.judge({"back": "b"}, pos, start=before)
    assert bench.judge({"reply": ["够不着", "太远"]}, pos, reply="那个夹子太远了，我够不到") is None
    assert "回复没说原因" in bench.judge({"reply": ["够不着"]}, pos, reply="好的")


def test_matrix_report(tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location("bench_matrix", bench.ROOT / "scripts" / "bench_matrix.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    u = lambda ok, fail, tags=(): {"i": 0, "text": "x", "ok": ok, "failures": fail, "seconds": 10.0, "llm_rounds": 2, "tool_calls": 1, "tags": list(tags)}
    for scheme, utts in {"a": [u(True, []), u(False, ["red_tape 不在 user：(0.1, 0.2)"], ["irregular"])],
                         "b": [u(True, []), u(True, [], ["irregular"])]}.items():
        (tmp_path / scheme).mkdir()
        (tmp_path / scheme / "s-x-0.json").write_text(json.dumps({"runs": [{"scenario": "s-x", "utterances": utts}]}))
    run = tmp_path / "runs" / "b" / "s-x-0" / "20261206-000000"
    run.mkdir(parents=True)
    (run / "llm.jsonl").write_text(json.dumps({"purpose": "agent", "model": "m", "usage": {"total_tokens": 1500}, "error": None}) + "\n")
    text = m.report(tmp_path)
    assert text.splitlines()[2].startswith("1 | b | 2/2 (100%) | 1/1 (100%) | 10.0 | 2.0 | 1 / 2 / 0 |")
    assert text.splitlines()[3].startswith("2 | a | 1/2 (50%) | 0/1 (0%) |") and "没放到位 1" in text
    assert m.category("手里还拿着东西") == "手里有东西" and m.category("动了不该动的：a 0.1 m") == "乱动"
    assert (tmp_path / "summary.md").exists()


def test_matrix_retries_rate_limited_jobs(tmp_path, monkeypatch):
    import importlib.util

    spec = importlib.util.spec_from_file_location("bench_matrix", bench.ROOT / "scripts" / "bench_matrix.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    job = {"scheme": "a", "scenario": "s", "rep": 0, "env": {}, "out": tmp_path / "a" / "s-0.json", "runs": tmp_path / "runs" / "a" / "s-0"}
    calls = []

    def fake(j, threads):  # first attempt rate-limited, second clean
        (j["runs"] / f"r{len(calls)}").mkdir(parents=True)
        err = "HTTPError: HTTP Error 429: Too Many Requests" if not calls else None
        (j["runs"] / f"r{len(calls)}" / "llm.jsonl").write_text(json.dumps({"error": err}) + "\n")
        j["out"].parent.mkdir(parents=True, exist_ok=True)
        j["out"].write_text("{}")
        calls.append(1)
        return 0

    (tmp_path / "runs" / "a" / "s-0.429-0").mkdir(parents=True)  # left by an earlier matrix: pick the next suffix
    monkeypatch.setattr(m, "run_once", fake)
    monkeypatch.setattr(m.time, "sleep", lambda s: None)
    assert m.run(job, 1) == 0 and len(calls) == 2
    assert (tmp_path / "runs" / "a" / "s-0.429-1" / "r0").exists() and not m.rate_limited(job["runs"])
    assert m.category("HTTPError: HTTP Error 429: Too Many Requests") == "限流"


def test_clutter_layout_is_the_committed_one_even_when_the_key_differs(tmp_path, monkeypatch):
    from ddc.sim import scene as sc

    saved = json.loads((sc.CLUTTER_CACHE / "seed_7.json").read_text())
    (tmp_path / "seed_7.json").write_text(json.dumps({**saved, "key": "other-platform"}))
    monkeypatch.setattr(sc, "CLUTTER_CACHE", tmp_path)
    monkeypatch.setattr(sc, "_settle", lambda objs, seed: pytest.fail("re-settled"))
    with bench.committed_clutter_layout():
        objs = sc.clutter_objects(7)
    assert {o.name: list(o.pose) for o in objs} == saved["poses"]
    assert json.loads((tmp_path / "seed_7.json").read_text())["key"] == "other-platform"  # not rewritten
