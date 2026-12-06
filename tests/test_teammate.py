"""The teammate's flows as agent tools (teammate.py, RosArm.lend) with a fake task.sh: no board, no arm."""

import json
import os
import sys
import threading
import time
from types import SimpleNamespace

import pytest

from ddc import teammate
from ddc.agent import TEAMMATE_TOOLS

from .test_agent import Script, make_agent  # noqa: F401 - fixture
from .test_ros_arm import fake_ros_modules, make  # noqa: F401 - fixture

FAKE = """#!{py}
import json, os, sys, time
print("fake task.sh", *sys.argv[1:], flush=True)
time.sleep(float(os.environ.get("FAKE_SLEEP", "0")))
if os.environ.get("FAKE_JSON"):
    open(os.environ["FAKE_OUT"], "w").write(os.environ["FAKE_JSON"])
sys.exit(int(os.environ.get("FAKE_CODE", "0")))
"""

PICK = {"action": "pick-place", "query": "黄色大笔", "destination_box": {"label": "白色小盒子"},
        "execution": {"gripper_close": {"actual_m": 0.0303}, "total_time_s": 33.09}}
PUT = {"query": "积木玩具", "drawer": "右上", "inspection": {"summary": "抽屉里只有白色衬纸"}, "drawer_closed": {"ok": True}, "total_time_s": 81.95}


@pytest.fixture
def fake(tmp_path, monkeypatch):
    """A fake task.sh under a fake DDC_XSL_ROOT (his finger setting = ours) and result files under tmp_path."""
    for sub in ("grasp_anything", "drawer_pull"):
        (tmp_path / sub).mkdir()
        sh = tmp_path / sub / "task.sh"
        sh.write_text(FAKE.format(py=sys.executable))
        sh.chmod(0o755)
    (tmp_path / "grasp_anything/cloud_scene.py").write_text(f"FINGER_EXT_M = {teammate.robot.FINGER_EXT_M}\n")
    (tmp_path / "drawer_pull/drawers_state.json").write_text(json.dumps({"右上": {}, "左上": {}, "左下": {}}))
    monkeypatch.setattr(teammate, "ROOT", tmp_path)
    monkeypatch.setattr(teammate, "PICK_JSON", tmp_path / "plan.json")
    monkeypatch.setattr(teammate, "PUT_JSON", tmp_path / "result.json")

    def set_(out=None, data=None, code=0, sleep=0.0):
        env = {"FAKE_CODE": str(code), "FAKE_SLEEP": str(sleep), "FAKE_OUT": str(out or ""), "FAKE_JSON": json.dumps(data) if data else ""}
        for k, v in env.items():
            monkeypatch.setenv(k, v)

    return set_


# -- RosArm.lend -----------------------------------------------------------------------------------

def test_lend_sends_nothing_while_it_runs_and_takes_over_after(fake, monkeypatch):
    fake()
    arm, state, ros = make()
    seen = []
    code = arm.lend(teammate.pick_cmd("黄色大笔", "白色小盒子"), 10, on_line=lambda l: seen.append((l, arm.status()["arm_status"])), settle=0.01)
    assert code == 0
    assert seen == [("fake task.sh pick-place 黄色大笔 白色小盒子", "ARM_LENT")]
    assert ros.calls[-2:] == [("/enable_agx_arm", True), ("/control_enable", True)]  # taken over again
    assert arm.status()["arm_status"] == "NORMAL" and arm.move_j(arm.joint_angles()) is True


def test_lend_refuses_our_moves_and_a_take_over_meanwhile(fake):
    fake(sleep=0.5)
    arm, state, ros = make()
    out = {}

    def probe():
        time.sleep(0.2)
        out["move"] = arm.move_j(arm.joint_angles())
        try:
            arm.take_over()
        except teammate_busy() as e:
            out["take_over"] = str(e)

    t = threading.Thread(target=probe)
    t.start()
    arm.lend(teammate.put_cmd("积木", "右上"), 10, settle=0.01)
    t.join()
    assert out == {"move": False, "take_over": "arm lent to another program (lend)"}


def teammate_busy():
    from ddc.ros_backend import ArmBusy

    return ArmBusy


def test_lend_kills_it_after_the_timeout_and_still_takes_over(fake):
    fake(sleep=30)
    arm, state, ros = make()
    t0 = time.monotonic()
    assert arm.lend(teammate.pick_cmd("笔", "盒子"), 0.3, settle=0.01) is None
    assert time.monotonic() - t0 < 5 and arm.status()["arm_status"] == "NORMAL"


def test_estop_kills_it_and_nothing_is_taken_over(fake):
    fake(sleep=30)
    arm, state, ros = make()
    threading.Timer(0.3, arm.stop).start()
    t0 = time.monotonic()
    code = arm.lend(teammate.pick_cmd("笔", "盒子"), 60, settle=0.01)
    assert time.monotonic() - t0 < 5 and code != 0
    assert ros.calls[-1] == ("/emergency_stop", None) and arm.halted
    assert arm.status()["arm_status"] == "EMERGENCY_STOP"


# -- result verdicts -------------------------------------------------------------------------------

def test_verdicts(tmp_path):
    p = tmp_path / "r.json"
    since = time.time() - 1
    p.write_text(json.dumps(PICK))
    r = teammate.pick_result(0, since, p)
    assert r["ok"] and r["summary"] == "已把黄色大笔放进白色小盒子，用时 33 秒"
    assert not teammate.pick_result(1, since, p)["ok"] and "退出码 1" in teammate.pick_result(1, since, p)["error"]
    assert "超过" in teammate.pick_result(None, since, p)["error"]
    assert "没有写出" in teammate.pick_result(0, time.time() + 5, p)["error"]  # an older run's file
    empty = json.loads(json.dumps(PICK))
    empty["execution"]["gripper_close"]["actual_m"] = 0.001
    p.write_text(json.dumps(empty))
    assert "没夹住" in teammate.pick_result(0, since, p)["error"]
    p.write_text(json.dumps(PUT))
    r = teammate.put_result(0, since, p)
    assert r["ok"] and r["drawer_before"] == "放之前抽屉里：抽屉里只有白色衬纸" and "右上" in r["summary"]
    p.write_text(json.dumps({**PUT, "drawer_closed": {"ok": False}}))
    assert not teammate.put_result(0, since, p)["ok"]


def test_finger_sleeve_mismatch_refuses(fake, tmp_path):
    assert teammate.finger_mismatch() is None
    (tmp_path / "grasp_anything/cloud_scene.py").write_text(f"FINGER_EXT_M = {teammate.robot.FINGER_EXT_M + 0.05}\n")
    assert "指尖套设置对不上" in teammate.finger_mismatch()


def test_flag_like_arguments_are_refused():
    with pytest.raises(ValueError):
        teammate.pick_cmd("--skip-scan", "盒子")


# -- the agent -------------------------------------------------------------------------------------

def names(agent):
    return [t[0] for t in agent._prompt()[1]]


def test_hidden_in_sim_and_read_only(make_agent, fake):
    sim = make_agent(Script())
    assert not TEAMMATE_TOOLS & set(names(sim))
    assert "真机" in sim.run_tool("pick_into_box", {"object": "笔", "box": "盒子"})["error"]
    sim.skills.arm.lend = lambda *a, **k: 0
    try:
        ro = make_agent(Script(), readonly=True)
        assert not TEAMMATE_TOOLS & set(names(ro))
        real = make_agent(Script())
        assert TEAMMATE_TOOLS <= set(names(real)) and "open_drawer" not in names(real)
        assert "左下" in dict((n, d) for n, d, _ in real._prompt()[1])["put_into_drawer"]
        assert "put_into_drawer" in real._prompt()[0]
    finally:
        del sim.skills.arm.lend


def test_agent_runs_the_flow_and_looks_again(make_agent, fake, tmp_path):
    agent = make_agent(Script())
    calls = []

    def lend(cmd, timeout, on_line=None):
        calls.append(cmd)
        fake(out=tmp_path / "result.json", data=PUT)
        os.environ["FAKE_SLEEP"] = "0"
        import subprocess

        code = subprocess.run(cmd, capture_output=True, text=True).returncode
        on_line("done")
        return code

    agent.skills.arm.lend = lend
    looked = []
    agent._perceive = lambda why, **k: looked.append(why)
    try:
        r = agent.run_tool("put_into_drawer", {"object": "积木玩具", "drawer": "右上"})
        assert r["ok"], r
        assert calls == [[str(tmp_path / "drawer_pull/task.sh"), "put", "积木玩具", "右上", "--close"]]
        assert looked == ["put_into_drawer"] and agent.log[-1].ok
        fake(code=3)
        agent.skills.arm.lend = lambda cmd, timeout, on_line=None: 3
        r = agent.run_tool("pick_into_box", {"object": "笔", "box": "盒子"})
        assert not r["ok"] and "退出码 3" in r["error"]
    finally:
        del agent.skills.arm.lend


def test_lend_pauses_our_perception_and_resumes_it_after(make_agent, fake, tmp_path):
    """Board 12-06: the teammate's flow failed at its close-up move (max joint error 13.5 deg) with the CPU saturated.
    While the arm is lent: the background jobs are done, the cameras unsubscribed, the fast layer starts nothing; all
    back after, also when lend raises, then one fresh look."""


    agent = make_agent(Script())
    log: list[str] = []

    class Pausable(SimpleNamespace):
        def pause(self):
            log.append(f"pause {self.name}")

        def resume(self):
            log.append(f"resume {self.name}")

    cams = Pausable(name="overhead"), Pausable(name="wrist")
    saved = agent.skills.overhead, agent.skills.wrist, agent.fast
    agent.skills.overhead, agent.skills.wrist = cams
    agent.fast = Pausable(name="fast", refreshing=False)
    done = threading.Event()
    agent._heights_job = threading.Thread(target=lambda: (time.sleep(0.2), done.set()))
    agent._heights_job.start()
    looked = []
    agent._perceive = lambda why, **k: looked.append(why)

    def lend(cmd, timeout, on_line=None):
        assert done.is_set()  # the height-map job finished first
        assert log == ["pause overhead", "pause wrist", "pause fast"]
        log.append("lent")
        if fail:
            raise RuntimeError("boom")
        return 0

    agent.skills.arm.lend = lend
    try:
        fail = False
        agent.run_tool("pick_into_box", {"object": "笔", "box": "盒子"})
        assert log[4:] == ["resume overhead", "resume wrist", "resume fast"]
        assert looked == ["pick_into_box"]  # one fresh look, after
        log.clear()
        fail = True
        with pytest.raises(RuntimeError):
            agent._lend("pick_into_box", ["x"], teammate.pick_result, "笔", "盒子")
        assert log[4:] == ["resume overhead", "resume wrist", "resume fast"]
    finally:
        del agent.skills.arm.lend
        agent.skills.overhead, agent.skills.wrist, agent.fast = saved


def test_catalog_paused_starts_no_call_and_drops_one_in_flight(monkeypatch):
    """Lent arm: refresh() starts nothing; a call whose frame was taken before the pause is dropped after the model
    answers (no YOLOE / merge, its bench is stale) and asks for one more."""
    from ddc import catalog

    fl = catalog.CatalogFastPerception.__new__(catalog.CatalogFastPerception)
    fl._job, fl._again, fl.paused, fl._paused_at, fl.calls, fl.done = None, False, False, -1e18, 0, threading.Condition()
    fl.pause()
    fl.refresh(None, None)
    assert fl._job is None and fl._again
    fl.resume()
    fl._again = False
    monkeypatch.setattr(catalog, "find", lambda *a: ([], None))
    fl.vlm, fl.entries = None, []
    fl.instances_of = lambda *a: pytest.fail("merged a call from before the lend")
    fl._run(SimpleNamespace(rgb=None), None, fl._paused_at - 1)
    assert fl._again and fl.calls == 1
