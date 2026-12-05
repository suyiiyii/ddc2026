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
