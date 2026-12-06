"""The teammate's flows as agent tools (teammate.py, RosArm.lend) with a fake task.sh: no board, no arm."""

import json
import os
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from ddc import teammate
from ddc.agent import TEAMMATE_TOOLS, _env_engine

from .test_agent import Script, call, make_agent  # noqa: F401 - fixture
from .test_world import fast, world_agent  # noqa: F401 - fixtures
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
    monkeypatch.setenv("DDC_XSL_NO_CONTAINERS", "0")  # the drawer flows' own tests; tonight's gate has its own test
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
    assert seen == [("fake task.sh pick-place 黄色大笔 白色小盒子 --grip-force=1.2", "ARM_LENT")]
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
    assert ("/emergency_stop", None) in ros.calls and arm.halted
    assert arm.status()["arm_status"] == "EMERGENCY_STOP"


@pytest.mark.parametrize("estop", [False, True])
def test_lend_deactivates_arm_controller_its_program_left_active(fake, estop):
    """12-07 02:56: SIGINT broke his release_arm_controller, arm_controller kept streaming and 恢复 failed ARM_BUSY."""
    fake(sleep=30 if estop else 0)
    arm, state, ros = make()
    ros.arm_controller = True
    done = threading.Event()

    def stream():  # arm_controller's /control/joint_states while it is active
        while not done.is_set():
            if ros.arm_controller:
                ros.subs["/control/joint_states"](teammate_msg())
            time.sleep(0.02)

    threading.Thread(target=stream, daemon=True).start()
    if estop:
        threading.Timer(0.3, arm.stop).start()
    try:
        arm.lend(teammate.pick_cmd("笔", "盒子"), 60, settle=0.01)
    finally:
        done.set()
    assert ("/controller_manager/switch_controller", ["arm_controller"]) in ros.calls and ros.arm_controller is False
    if estop:
        time.sleep(arm.stale + 0.1)  # someone says 恢复 later: its last /control/joint_states has aged out
        arm.take_over()  # the console's / the agent's 恢复 now works
    assert arm.status()["arm_status"] == "NORMAL"


def teammate_msg():
    from .test_ros_arm import Msg

    return Msg()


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
        assert TEAMMATE_TOOLS <= set(names(real)) and names(real).count("open_drawer") == 1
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
        assert calls == [[str(tmp_path / "drawer_pull/task.sh"), "put", "积木玩具", "右上", "--close", "--no-inspect"]]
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


# -- drawers: open / close / memory (12-07) ---------------------------------------------------------

STATE_1207 = Path(__file__).parent / "data/xsl-drawers-state-1207.json"  # read-only copy of his drawers_state.json, 12-07 00:50
PULL = {"action": "pull", "drawer": "右中", "execution": {"total_time_s": 41.2},
        "inspection": {"is_open": True, "open_cm_est": 12.0, "is_empty": False, "summary": "一卷黑色电工胶带和一个红色小盒",
                       "items": [{"name": "黑色电工胶带", "count": 1, "detail": "黑色卷状"}, {"name": "红色小盒", "count": 1, "detail": ""}]}}


@pytest.fixture
def state_1207(fake, tmp_path):
    (tmp_path / "drawer_pull/drawers_state.json").write_text(STATE_1207.read_text())
    return tmp_path / "drawer_pull/drawers_state.json"


def test_drawer_commands_and_names(fake, tmp_path):
    sh = str(tmp_path / "drawer_pull/task.sh")
    assert teammate.pull_cmd(" 左下 ") == [sh, "pull", "左下"]  # his default looks inside after pulling
    assert teammate.push_cmd("右上") == [sh, "push", "右上"]
    for bad in ("右中", "--inspect", "", None):  # 右中 is not in this memory file
        with pytest.raises(ValueError):
            teammate.pull_cmd(bad)
    with pytest.raises(ValueError, match="现有：右上、左上、左下"):
        teammate.put_cmd("积木", "柜子")
    put = [sh, "put", "积木", "右上", "--close", "--no-inspect"]
    assert teammate.put_cmd("积木", "右上") == put  # no recorded pose: his fresh scan
    pose = {"p_handle_closed_m": [0.4, 0.0, 0.1], "pull_axis_xy": [-1.0, 0.0]}
    for rec, mem in (({**pose, "is_open": False}, True), ({**pose, "is_open": True}, False), ({"is_open": False}, False)):
        (tmp_path / "drawer_pull/drawers_state.json").write_text(json.dumps({"右上": rec, "左上": {}, "左下": {}}))
        assert teammate.put_cmd("积木", "右上") == put + ["--use-memory"] * mem  # "open" in memory would skip the pull unchecked
    (tmp_path / "drawer_pull/drawers_state.json").unlink()
    assert teammate.drawer_names() == list(teammate.DRAWERS)


def test_pull_verdict(tmp_path):
    p, since = tmp_path / "plan.json", time.time() - 1
    p.write_text(json.dumps(PULL, ensure_ascii=False))
    r = teammate.pull_result(0, since, p)
    assert r["ok"] and r["inside"] == PULL["inspection"]["summary"] and "右中" in r["summary"] and "开着" in r["summary"]
    assert r["items"] == [{"name": "黑色电工胶带", "count": 1}, {"name": "红色小盒", "count": 1}]
    p.write_text(json.dumps({"action": "pull", "drawer": "右中"}))  # written after planning, before any motion
    assert not teammate.pull_result(0, since, p)["ok"]
    p.write_text(json.dumps({**PULL, "inspection": {"is_open": False, "open_reason": "柜顶闭合"}}))
    assert "还是没开：柜顶闭合" in teammate.pull_result(0, since, p)["error"]
    p.write_text(json.dumps(PULL))
    assert not teammate.pull_result(0, time.time() + 5, p)["ok"]  # an older run's file
    assert "退出码 2" in teammate.pull_result(2, since, p)["error"]


def test_push_verdict_reads_his_memory(fake, tmp_path):
    f, since = tmp_path / "drawer_pull/drawers_state.json", time.time() - 1
    f.write_text(json.dumps({"右上": {"is_open": False, "last_source": "drawer_pull.push", "updated_ts": time.time()}}))
    assert teammate.push_result(0, since, "右上")["ok"]
    assert "退出码 1" in teammate.push_result(1, since, "右上")["error"]
    assert not teammate.push_result(0, time.time() + 5, "右上")["ok"]  # an older close
    f.write_text(json.dumps({"右上": {"is_open": True, "last_source": "drawer_pull.inspect_refreshed", "updated_ts": time.time()}}))
    assert "没有这次关上的记录" in teammate.push_result(0, since, "右上")["error"]


def test_put_verdict_carries_what_was_inside(tmp_path):
    p = tmp_path / "r.json"
    p.write_text(json.dumps({**PUT, "inspection": {"summary": "胶带", "items": [{"name": "黑色电工胶带", "count": 2, "detail": "x"}]}}))
    assert teammate.put_result(0, time.time() - 1, p)["drawer_before_items"] == [{"name": "黑色电工胶带", "count": 2}]


def test_lookup_dedupes_and_dates_the_memory(state_1207):
    r = teammate.lookup()
    assert r["ok"] and list(r["drawers"]) == ["右上", "左上", "右中"] and "不是现在看到的" in r["note"]
    up = r["drawers"]["右上"]
    assert "红色胶带×7" in up["placed_history"] and "白色插头×5" in up["placed_history"] and "苹果干零食" in up["placed_history"]
    assert up["memory_as_of"] == "2026-12-07 00:19:14" and up["is_open"] is False and up["last_placed"] == "红色胶带"
    assert {"name": "钳子", "count": 1} in up["last_seen_items"]
    r = teammate.lookup("胶带")
    assert {"drawer": "右上", "item": "红色胶带", "how": "放进去过", "at": "2026-12-07 00:19:08"} in r["found"]
    assert {"drawer": "右中", "item": "黑色电工胶带", "how": "上次拉开时看到", "at": "2026-12-07 00:50:24"} in r["found"]
    assert set(r["drawers"]) == {"右上", "右中"}
    r = teammate.lookup("螺丝刀")
    assert not r["ok"] and "螺丝刀" in r["error"] and len(r["drawers"]) == 3


@pytest.mark.parametrize("cmd", [teammate.pull_cmd, teammate.push_cmd])
def test_estop_kills_a_drawer_flow(fake, cmd):
    fake(sleep=30)
    arm, state, ros = make()
    threading.Timer(0.3, arm.stop).start()
    t0 = time.monotonic()
    assert arm.lend(cmd("右上"), 60, settle=0.01) != 0
    assert time.monotonic() - t0 < 5 and arm.halted and ros.calls[-1] == ("/emergency_stop", None)


def test_agent_drawer_tools_on_the_real_arm(make_agent, fake, state_1207, tmp_path, monkeypatch):
    monkeypatch.setattr(teammate, "PULL_JSON", tmp_path / "pull.json")
    agent = make_agent(Script())
    calls = []

    def lend(cmd, timeout, on_line=None):
        calls.append(cmd)
        if cmd[1] == "pull":
            (tmp_path / "pull.json").write_text(json.dumps(PULL, ensure_ascii=False))
        else:  # what his push does to the memory file
            d = json.loads(state_1207.read_text())
            d[cmd[2]].update(is_open=False, last_source="drawer_pull.push", updated_ts=time.time())
            state_1207.write_text(json.dumps(d, ensure_ascii=False))
        return 0

    agent.skills.arm.lend = lend
    agent._perceive = lambda why, **k: None
    sh = str(tmp_path / "drawer_pull/task.sh")
    try:
        got = [n for n, _, _ in agent._prompt()[1]]
        assert all(got.count(n) == 1 for n in ("open_drawer", "close_drawer", "drawer_lookup"))
        assert "开抽屉" in agent._prompt()[0]
        r = agent.run_tool("open_drawer", {"drawer": "右中"})
        assert r["ok"] and r["items"][0]["name"] == "黑色电工胶带" and calls == [[sh, "pull", "右中"]]
        r = agent.run_tool("close_drawer", {"drawer": "右中"})
        assert r["ok"] and calls[-1] == [sh, "push", "右中"]
        n = len(calls)
        assert agent.run_tool("drawer_lookup", {"query": "插头"})["found"] and len(calls) == n  # no motion
        assert "没有叫「左下」的抽屉" in agent.run_tool("open_drawer", {"drawer": "左下"})["error"] and len(calls) == n
        state = agent.m.state
        agent.m.state = lambda: {**state(), "holding": "笔"}
        assert "手里还拿着东西" in agent.run_tool("close_drawer", {"drawer": "右上"})["error"] and len(calls) == n
    finally:
        del agent.skills.arm.lend
        agent.__dict__.pop("_perceive", None)
        agent.m.__dict__.pop("state", None)


def test_sim_keeps_its_own_drawer_tools(make_agent, fake):
    sim = make_agent(Script())  # no drawer box, no lend: never the teammate's flow
    assert sim.run_tool("open_drawer", {"drawer": "右上"})["error"] == "未启用抽屉模式"
    assert sim.run_tool("drawer_lookup", {"query": ""})["error"] == "未启用抽屉模式"


# -- tidy_desk, 工作区, thin grips (12-07) -----------------------------------------------------------

TIDY_1207 = Path(__file__).parent / "data/xsl-tidy-result-1207.json"  # read-only copy of his tidy_result.json, 12-07 02:06 (grid, 8 moves)


def test_tidy_command_and_timeout(fake, tmp_path):
    sh = str(tmp_path / "grasp_anything/task.sh")
    assert teammate.tidy_cmd() == [sh, "tidy", "--layout", "line", "--max-items", "4"]
    assert teammate.tidy_cmd("grid", "20") == [sh, "tidy", "--layout", "grid", "--max-items", "8"]
    assert teammate.tidy_cmd(None, 0)[-1] == "4" and teammate.tidy_cmd("line", -3)[-1] == "1"
    for bad in ("--skip-scan", "circle"):
        with pytest.raises(ValueError):
            teammate.tidy_cmd(bad)
    assert teammate.tidy_timeout(4) == 240 and teammate.tidy_timeout(None) == 240 and teammate.tidy_timeout(99) == 420


def test_tidy_verdict_with_partial_failures(tmp_path):
    p, since = tmp_path / "t.json", time.time() - 1
    p.write_text(TIDY_1207.read_text())
    r = teammate.tidy_result(0, since, p)
    assert r["ok"] and r["summary"] == "整理桌面：挪成功 7 / 8 件，用时 106 秒（grid 版式）"
    assert r["failed"] == [{"label": "crayon", "error": json.loads(TIDY_1207.read_text())["results"][6]["error"]}]
    assert "TORQUE_SPIKE" in r["failed"][0]["error"] and r["items"].count("tape") == 3 and len(r["items"]) == 8
    assert r["grip_unconfirmed"] == ["tape", "tape", "crayon"]  # contacted=false: maybe nothing was picked
    assert "没有写出" in teammate.tidy_result(0, time.time() + 5, p)["error"]  # an older run's file
    assert "超过 240 秒" in teammate.tidy_result(None, since, p, timeout=240)["error"]
    assert "退出码 2" in teammate.tidy_result(2, since, p)["error"]
    d = json.loads(TIDY_1207.read_text())
    p.write_text(json.dumps({**d, "results": [{**x, "ok": False, "error": "e"} for x in d["results"]]}))
    r = teammate.tidy_result(0, since, p)
    assert not r["ok"] and len(r["failed"]) == 8 and "一件都没" in r["error"]
    p.write_text(json.dumps({**d, "action": "plan"}))  # a plan-tidy preview is not a tidy
    assert not teammate.tidy_result(0, since, p)["ok"]
    p.write_text(json.dumps({**d, "planned_moves": [], "results": []}))
    assert teammate.tidy_result(0, since, p)["ok"]


def test_estop_kills_tidy(fake):
    fake(sleep=30)
    arm, state, ros = make()
    threading.Timer(0.3, arm.stop).start()
    t0 = time.monotonic()
    assert arm.lend(teammate.tidy_cmd(), 60, settle=0.01) != 0
    assert time.monotonic() - t0 < 5 and arm.halted and ros.calls[-1] == ("/emergency_stop", None)


def test_agent_tidy_desk_uses_its_own_timeout(make_agent, fake, tmp_path, monkeypatch):
    monkeypatch.setattr(teammate, "TIDY_JSON", tmp_path / "tidy.json")
    agent = make_agent(Script())
    calls = []

    def lend(cmd, timeout, on_line=None):
        calls.append((cmd, timeout))
        (tmp_path / "tidy.json").write_text(TIDY_1207.read_text())
        return 0

    agent.skills.arm.lend = lend
    agent._perceive = lambda why, **k: None
    try:
        assert "tidy_desk" in names(agent) and "整理桌面" in agent._prompt()[0] and "工作区" in agent._prompt()[0]
        r = agent.run_tool("tidy_desk", {})
        assert r["ok"] and calls == [([str(tmp_path / "grasp_anything/task.sh"), "tidy", "--layout", "line", "--max-items", "4"], 240.0)]
        agent.run_tool("tidy_desk", {"layout": "work_zone", "max_items": 6})
        assert calls[-1][0][3] == "work_zone" and calls[-1][1] == 60 + 45 * 6
        agent.skills.arm.lend = lambda cmd, timeout, on_line=None: None  # timed out
        assert "超过 240 秒" in agent.run_tool("tidy_desk", {})["error"]
    finally:
        del agent.skills.arm.lend
        agent.__dict__.pop("_perceive", None)


def test_work_zone_and_a_thin_grip(fake, tmp_path):
    """His 手机 into 工作区 (12-07 02:0x plan.json): the gripper closed at 3.8 mm, which the old 3 mm floor passed only just."""
    assert teammate.pick_cmd("手机", "工作区")[3:] == ["工作区", "--grip-force=1.2"]  # his max force (0.5..1.2 N)
    p, since = tmp_path / "plan.json", time.time() - 1
    phone = {"action": "pick-place", "query": "手机", "destination_box": {"mode": "work_zone_7cm", "label": "工作区"},
             "execution": {"gripper_close": {"actual_m": 0.0038, "contacted": True}, "total_time_s": 22.36}}
    p.write_text(json.dumps(phone))
    r = teammate.pick_result(0, since, p)
    assert r["ok"] and r["summary"] == "已把手机放进工作区，用时 22 秒"
    phone["execution"]["gripper_close"]["actual_m"] = 0.0025
    p.write_text(json.dumps(phone))
    assert teammate.pick_result(0, since, p)["ok"] and teammate.MIN_GRIP_M == 0.002
    phone["execution"]["gripper_close"]["actual_m"] = 0.0015
    p.write_text(json.dumps(phone))
    assert "没夹住" in teammate.pick_result(0, since, p)["error"]


# -- DDC_PROFILE=xsl: teammate mode ---------------------------------------------------------------

OURS = {"pick", "place", "point", "inspect", "push", "slide", "pull", "nudge", "move_tcp", "go_pose", "go_home", "set_gripper",
        "save_pose", "dry_run", "view", "history", "get_state", "height_at", "grasp_options"}


def test_xsl_offers_look_recall_and_his_flows_only(make_agent, fake, monkeypatch):
    sim = make_agent(Script(), xsl=True)  # no lend: the profile changes nothing
    assert names(sim) == names(make_agent(Script()))
    monkeypatch.setattr(sim.skills.arm, "lend", lambda *a, **k: 0, raising=False)
    default, xsl = make_agent(Script()), make_agent(Script(), xsl=True)
    assert {"pick", "place", "point", "move_tcp"} <= set(names(default)) and TEAMMATE_TOOLS <= set(names(default))  # unchanged
    assert names(xsl) == ["look", "recall", "estop", "resume", "pick_into_box", "tidy_desk", "put_into_drawer", "open_drawer", "close_drawer", "drawer_lookup"]
    system, _, image = xsl._prompt()
    assert "工作区" in system and "做不到" in system and "place" not in system and not image
    assert not OURS & set(names(xsl))
    assert "没有这个工具" in xsl.run_tool("pick", {"target": "笔"})["error"]
    assert not make_agent(Script(), xsl=True, readonly=True)._xsl
    monkeypatch.setenv("DDC_PROFILE", "xsl")  # the env turns it on, and the engine that hears a sentence mid-run
    assert make_agent(Script())._xsl and _env_engine() == "sdk"


def test_xsl_estop_and_resume_on_the_users_word(make_agent, fake, monkeypatch):
    """主人 12-07: the agent e-stops and resumes on our command; resume is gated in code on the latest sentence."""
    from ddc.real.arm import ArmError

    agent = make_agent(Script(), xsl=True)
    monkeypatch.setattr(agent.skills.arm, "lend", lambda *a, **k: 0, raising=False)
    agent._utterance = "急停"
    assert agent.run_tool("estop", {})["stop"] and agent.skills.arm.halted
    for said in ("把笔放进盒子", "别恢复，停", "先别动，等会儿恢复", "恢复\n停"):  # the last line is the latest sentence
        agent._utterance = said
        assert not agent.run_tool("resume", {})["ok"] and agent.skills.arm.halted, said
    agent._utterance = "把笔放进盒子\n解除急停"
    assert agent.run_tool("resume", {})["ok"] and not agent.skills.arm.halted
    agent.run_tool("estop", {})
    monkeypatch.setattr(agent.skills.arm, "resume", lambda: (_ for _ in ()).throw(ArmError("busy", "机械臂正被别的程序控制：x")))
    agent._utterance = "恢复一下，把钳子给我"
    assert agent.run_tool("resume", {}) == {"ok": False, "error": "机械臂正被别的程序控制：x"}
    assert "unknown tool" in make_agent(Script()).run_tool("resume", {})["error"]  # default profile: no such tool


def test_xsl_uses_no_world_memory_and_never_parks(world, world_agent, fake, monkeypatch):
    s = Script({"content": "我看一下。", "tool_calls": [call("look")]}, {"content": "桌上有四样东西。"})
    agent = world_agent(s)
    agent.xsl = True
    monkeypatch.setattr(agent.skills.arm, "lend", lambda *a, **k: 0, raising=False)
    for f in ("_world_note", "_can_pick", "_changes_text", "_leftover_order"):
        monkeypatch.setattr(agent, f, lambda *a, f=f, **k: pytest.fail(f"xsl called {f}"))
    monkeypatch.setattr(agent.world, "changes", lambda: pytest.fail("xsl compared snapshots"))
    monkeypatch.setattr(agent.m, "move_to", lambda *a: pytest.fail("xsl parked the arm"))
    whys, perceive = [], agent._perceive
    monkeypatch.setattr(agent, "_perceive", lambda why, **kw: (whys.append(why), perceive(why, **kw))[1])
    assert agent.handle("桌上有什么") == "桌上有四样东西。"
    assert whys == ["look"]  # the look's own snapshot; none at the sentence start, no settle look after it
    res = json.loads(s.requests[-1]["messages"][-1]["content"])
    assert len(res["objects"]) == 4 and not any("can_pick" in o for o in res["objects"]) and "changes" not in res
    assert agent._note_job is None and agent._snapping


def test_xsl_looks_only_when_the_model_does(world, world_agent, fake, monkeypatch):
    """主人 12-07「现在每一次操作，都要视觉理解，太慢了」: no look at the sentence start or after his flow; look is one view
    unless full=true, and a second look in the same sentence reuses it until a flow moved things."""
    s = Script({"content": "放笔。", "tool_calls": [call("pick_into_box", object="笔", box="工作区")]},
               {"content": "看一下。", "tool_calls": [call("look", "c2")]},
               {"content": "再看。", "tool_calls": [call("look", "c3")]},
               {"content": "看全桌。", "tool_calls": [call("look", "c4", full=True)]},
               {"content": "好了。"})
    agent = world_agent(s)
    agent.xsl = True
    monkeypatch.setattr(agent.skills.arm, "lend", lambda *a, **k: 0, raising=False)
    monkeypatch.setattr(teammate, "pick_result", lambda code, since: {"ok": True})
    looks, perceive = [], agent._perceive
    monkeypatch.setattr(agent, "_perceive", lambda why, **kw: (looks.append((why, kw.get("multi", True))), perceive(why, **kw))[1])
    assert agent.handle("把笔给我，再看看桌面") == "好了。"
    assert looks == [("look", False), ("look", True)]  # nothing before the flow or after it; the repeat look reused the snapshot
    assert "full" in dict((n, p) for n, _, p in agent._prompt()[1])["look"]


def test_xsl_hears_a_sentence_between_two_flows(make_agent, fake, monkeypatch):
    from .test_sdk_engine import sdk

    s = Script({"content": "先放笔。", "tool_calls": [call("pick_into_box", object="笔", box="白色小盒子")]},
               {"content": "笔放好了，接着放胶带。", "tool_calls": [call("pick_into_box", "c2", object="胶带", box="白色小盒子")]},
               {"content": "好，胶带不放了。"})
    agent = make_agent(s, xsl=True)
    said, ran = [], []
    agent.on_speech_chunk = said.append
    monkeypatch.setattr(agent.skills.arm, "lend", lambda cmd, timeout, on_line=None: (ran.append(cmd[2]), 0)[1], raising=False)
    monkeypatch.setattr(teammate, "pick_result", lambda code, since: {"ok": True, "seconds": 30})
    # the user speaks while the model chooses its second flow: that flow must not start
    sdk(agent, s, on_request=lambda n: n == 1 and agent.sdk.interject("胶带不用了"))
    assert agent.handle("把笔和胶带放进白色小盒子") == "好，胶带不放了。"
    assert ran == ["笔"]
    third = s.requests[2]["messages"]
    assert third[-1] == {"role": "user", "content": "胶带不用了"}
    assert "没有执行" in [m for m in third if m["role"] == "tool"][-1]["content"]
    assert "先放笔。" in said and "笔放好了，接着放胶带。" in said  # a line before each flow


def test_xsl_a_sentence_during_a_flow_reaches_the_model_before_the_next(make_agent, fake, monkeypatch):
    from .test_sdk_engine import sdk

    s = Script({"content": "先放笔。", "tool_calls": [call("pick_into_box", object="笔", box="工作区")]}, {"content": "好的，不放了。"})
    agent = make_agent(s, xsl=True)

    def lend(cmd, timeout, on_line=None):
        assert agent.sdk.interject("别放了")  # said while his flow runs
        return 0

    monkeypatch.setattr(agent.skills.arm, "lend", lend, raising=False)
    monkeypatch.setattr(teammate, "pick_result", lambda code, since: {"ok": True})
    sdk(agent, s)
    assert agent.handle("把笔和胶带给我") == "好的，不放了。"
    second = s.requests[1]["messages"]
    assert second[-1] == {"role": "user", "content": "别放了"} and json.loads(second[-2]["content"])["ok"] is True


def test_drawer_flow_runs_once_more_when_the_planning_scene_was_unavailable(make_agent, fake, tmp_path):
    """Board 12-07 02:45: his drawer_pull died at /apply_planning_scene (3 s wait) before moving; once more, never twice."""
    agent = make_agent(Script())
    calls = []

    def lend(cmd, timeout, on_line=None):
        calls.append(cmd)
        on_line("RuntimeError: /apply_planning_scene service unavailable")
        return 1

    agent.skills.arm.lend = lend
    agent._perceive = lambda why, **k: None
    try:
        r = agent.run_tool("put_into_drawer", {"object": "积木玩具", "drawer": "右上"})
        assert not r["ok"] and len(calls) == 2
        calls.clear()
        agent.run_tool("pick_into_box", {"object": "笔", "box": "盒子"})  # not a drawer flow: as before
        assert len(calls) == 1
        calls.clear()
        agent.skills.arm.lend = lambda cmd, timeout, on_line=None: calls.append(cmd) or (on_line("other error") or 1)
        agent.run_tool("put_into_drawer", {"object": "积木玩具", "drawer": "右上"})
        assert len(calls) == 1
    finally:
        del agent.skills.arm.lend


def test_pick_into_box_refuses_a_drawer_target():
    """12-07 04:13: box=「右中抽屉」 went to his pick-place, which grounded it onto pliers and set the tape on them."""
    from ddc.agent import Agent

    called = []
    fake = SimpleNamespace(_lend=lambda *a, **k: called.append(a) or {"ok": True})
    for box in ("右中抽屉", "左上", "抽屉"):
        r = Agent._t_pick_into_box(fake, "卷尺", box)
        assert r["ok"] is False and "put_into_drawer" in r["error"]
    assert not called
    assert Agent._t_pick_into_box(fake, "卷尺", "工作区") == {"ok": True} and called


# -- 放完复核 (verify.py): his flow said ok; is the object still where it was? ---------------------------

def _table(seed=0):
    rng = np.random.default_rng(seed)
    return np.clip(rng.normal(60, 6, (530, 848, 3)), 0, 255).astype(np.uint8)  # the black cloth, noisy


def test_verify_still_moved_and_unsure():
    from ddc import verify

    box = (400, 200, 470, 260)
    before = _table()
    before[200:260, 400:470] = (230, 230, 225)  # a white spool
    still = np.roll(before, (1, 2), (0, 1)).astype(np.int16) + 12  # the scan pose comes back ~0.5 deg off, exposure drifts
    still = np.clip(still + np.random.default_rng(1).normal(0, 4, still.shape), 0, 255).astype(np.uint8)
    assert verify.verdict(before, still, box)[0] == "still"
    assert verify.verdict(before, _table(2), box)[0] == "moved"
    dark = _table()
    dark[200:260, 400:470] = 50  # black tape on the black cloth: colour cannot tell it from the table
    v, info = verify.verdict(dark, dark.copy(), box)
    assert v is None and info["why"] == "原位置看不清东西"
    assert verify.verdict(before, still, (845, 527, 900, 600))[0] is None  # out of the frame


def test_verify_reads_where_it_was_from_his_log():
    from ddc import verify

    pick = ["      Coarse target (4574 ms): label='斜口钳' score=0.90 bbox=(357, 435, 489, 530)",
            "      Close-up target (92 ms, bpu_proj(s=25)): bbox=(318, 195, 557, 410) score=0.30"]
    assert verify.box_from(pick) == (357, 435, 489, 530)
    assert verify.box_from(["      Dual detect (21812 ms): pick=(315, 253, 376, 310) | box=(430, 179, 547, 353) -> world=[0.301, -0.047]"]) == (315, 253, 376, 310)
    p = verify.point_from(["      Detected '卷尺' (卷尺, 0.90) at [ 0.207 -0.077  0.05 ] m."])
    assert np.allclose(p, [0.207, -0.077, 0.05])
    k = SimpleNamespace(fx=400.0, fy=400.0, cx=424.0, cy=265.0)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = np.diag([1.0, -1.0, -1.0]), [0.2, -0.08, 0.35]  # looking straight down, 30 cm above the point
    x0, y0, x1, y1 = verify.project(np.array([0.2, -0.08, 0.05]), T, k)
    assert (x0 + x1) / 2 == pytest.approx(424, abs=1) and (y0 + y1) / 2 == pytest.approx(265, abs=1) and x1 - x0 == pytest.approx(80, abs=2)


def test_xsl_pick_reported_ok_but_still_there_is_a_failure(make_agent, fake, tmp_path, monkeypatch):
    """12-07 02:47: his pick-place said done (contacted=false, 14 mm), the 焊锡丝 never left; the model was told ok."""
    import cv2
    monkeypatch.setenv("DDC_VERIFY_AFTER", "on")  # the default "note" only logs until checked on the real arm

    agent = make_agent(Script(), xsl=True)
    before = _table()
    before[200:260, 400:470] = (230, 230, 225)
    cv2.imwrite(str(tmp_path / "scan_color.jpg"), before[..., ::-1])
    log = ["      Coarse target (5716 ms): label='焊锡丝' score=0.27 bbox=(400, 200, 470, 260)"]

    def lend(cmd, timeout, on_line=None):
        for ln in log:
            on_line(ln)
        return 0

    monkeypatch.setattr(agent.skills.arm, "lend", lend, raising=False)
    monkeypatch.setattr(teammate, "pick_result", lambda code, since: {"ok": True, "summary": "已把焊锡丝放进工作区，用时 27 秒", "seconds": 26.9})
    after = {"rgb": before.copy()}
    monkeypatch.setattr(agent, "_scan_frame", lambda: (SimpleNamespace(rgb=after["rgb"], intrinsics=None), np.eye(4)))
    r = agent.run_tool("pick_into_box", {"object": "焊锡丝", "box": "工作区"})
    assert r["ok"] is False and r["error"] == "东西还在桌上，没夹起来" and r["teammate_said"].startswith("已把焊锡丝") and not agent.log[-1].ok
    after["rgb"] = _table(3)  # it left
    r = agent.run_tool("pick_into_box", {"object": "焊锡丝", "box": "工作区"})
    assert r["ok"] and r["verified"] is True
    monkeypatch.setattr(agent, "_scan_frame", lambda: None)  # not back at the scan pose: not judged
    r = agent.run_tool("pick_into_box", {"object": "焊锡丝", "box": "工作区"})
    assert r["ok"] and r["verified"] is False and "扫描位" in r["verify_note"]
    log[:] = []  # no box in his output
    monkeypatch.setattr(agent, "_scan_frame", lambda: (SimpleNamespace(rgb=before, intrinsics=None), np.eye(4)))
    r = agent.run_tool("pick_into_box", {"object": "焊锡丝", "box": "工作区"})
    assert r["ok"] and r["verified"] is False


# -- 12-07 05:06 / 05:12 false successes on the real arm: 斜口钳 stayed on the table ------------------------------

V1207 = Path(__file__).parent / "data/xsl-verify-1207"


def _rgb(name):
    import cv2
    return cv2.imread(str(V1207 / name))[..., ::-1]


def test_verify_real_1207_frames_and_numbers():
    """Crops of the board's wrist frames at the scan pose. 05:06 put: his log said picked (contacted, 49 mm) and released
    in 右上; the pliers were dragged 8 cm and dropped, so the old spot changed: pixels say "moved", only a look after
    finds them (05:11:48 look: 斜口钳 at [0.379, 0.225]). 05:11:48 look vs his 05:12 scan_color.jpg: nothing touched."""
    from ddc import verify

    v, info = verify.verdict(_rgb("0506-put-before.jpg"), _rgb("0511-after-put.jpg"), (46, 46, 124, 124))
    assert v == "moved" and info["changed"] > 0.3
    v, info = verify.verdict(_rgb("0511-look.jpg"), _rgb("0512-pick-scan.jpg"), (73, 87, 200, 259))
    assert v == "still" and info["changed"] < verify.SAME
    put = ["      Detected '斜口钳' (斜口钳, 0.90) at [ 0.31   0.181 -0.002] m."]
    assert verify.left_on_table([[0.379, 0.225, 0.021]], verify.point_from(put)) == pytest.approx(0.082, abs=0.002)
    assert verify.left_on_table([[0.6, 0.3, 0.02]], verify.point_from(put)) is None  # another one far off
    pick = ["      Coarse target (11862 ms): label='斜口钳' score=0.90 bbox=(73, 87, 200, 259)",
            "      Coarse 3D: [0.385 0.227 0.002] m (dist=0.33 m)",
            "      Work-Zone '工作区' spot #1 (r=4.4/7cm, free=False, clr=0.4cm): pre=[0.365 0.291 0.135] -> release=[0.365 0.291 0.04 ] (to_zone 0.62s)"]
    o, rel = verify.point_from(pick), verify.release_from(pick)
    assert np.allclose(o, [0.385, 0.227, 0.002]) and np.allclose(rel, [0.365, 0.291, 0.04])
    assert verify.left_on_table([[0.38, 0.225, 0.02]], o, rel) == pytest.approx(0.005, abs=0.002)  # never left
    assert verify.left_on_table([[0.367, 0.288, 0.02]], o, rel) is None  # in the work zone, 6.7 cm away: done


# The board's wrist camera at the scan pose (calib/poses.json "scan" x handeye.json, 12-07) and its intrinsics fitted from
# the 05:11:48 / 06:07:41 catalog boxes vs their 3D points (no camera_info offline).
T_SCAN = np.array([[-0.034873, -0.984596, 0.17133, 0.248667], [-0.999358, 0.035755, 0.002068, 0.002584],
                   [-0.008162, -0.171148, -0.985212, 0.307289], [0, 0, 0, 1.0]])
K_SCAN = SimpleNamespace(fx=394.7, fy=399.2, cx=419.1, cy=278.9)


@pytest.mark.parametrize("case, origin, release, answer, verdict, crop", [
    # 05:06 put 斜口钳: dragged 8 cm and dropped (05:11:48 frame; the catalog look put it 0.082 m off)
    ("0506 put", [0.31, 0.181, -0.002], None, '{"boxes": [[187, 54, 466, 420]]}', "still", [0, 65, 430, 530]),
    # 06:11 pick 斜口钳: contacted, still next to where it was (the catalog look after: 0.042 m)
    ("0611 pick", [0.324, 0.292, -0.002], [0.402, 0.344, 0.04], '{"boxes": [[0, 194, 342, 536]]}', "still", [0, 56, 288, 518]),
    # 06:10 pick 吸锡带: gone
    ("0610 pick", [0.307, -0.109, 0.032], [0.358, 0.334, 0.04], '{"boxes": []}', "moved", [321, 25, 848, 530]),
    # 06:07 pick 黑笔: the one it saw lies in the work zone (nearer the release than where it was)
    ("0607 pick", [0.294, 0.102, 0.001], [0.396, 0.292, 0.04], '{"boxes": [[0, 42, 51, 398]]}', "moved", [34, 76, 543, 530]),
])
def test_look_near_real_1207_answers(case, origin, release, answer, verdict, crop):
    """qwen4-max's answers (no thinking, 2.1-2.6 s from the MBA) on crops of the board's after frames, 12-07."""
    from ddc import verify

    asked = []
    v, info = verify.look_near(lambda im, p: asked.append((im.shape, p)) or answer, np.zeros((530, 848, 3), np.uint8),
                               T_SCAN, K_SCAN, "斜口钳", "blue pliers", np.array(origin), None if release is None else np.array(release))
    assert v == verdict and info["crop"] == crop and asked[0][0] == (crop[3] - crop[1], crop[2] - crop[0], 3)
    if case == "0506 put":
        assert info["left_on_table_m"] == pytest.approx(0.10, abs=0.01) and "cut off by\nthe image edge" in asked[0][1]
    if case == "0611 pick":
        assert info["left_on_table_m"] == pytest.approx(0.037, abs=0.005)


def test_look_near_unsure_and_crop():
    from ddc import verify

    frame, o = np.zeros((530, 848, 3), np.uint8), np.array([0.31, 0.181, -0.002])
    assert verify.look_near(lambda im, p: 1 / 0, frame, T_SCAN, K_SCAN, "x", "", o)[0] is None  # gateway error
    assert verify.look_near(lambda im, p: "我看不清", frame, T_SCAN, K_SCAN, "x", "", o)[0] is None  # no JSON
    assert verify.look_near(lambda im, p: '{"boxes": [[1, 2]]}', frame, T_SCAN, K_SCAN, "x", "", o)[0] is None
    v, info = verify.look_near(lambda im, p: "", frame, T_SCAN, K_SCAN, "x", "", np.array([0.3, 0.6, 0.0]))
    assert v is None and info["look_why"] == "原位置不在画面里"
    far = np.eye(4)
    far[:3, :3], far[:3, 3] = np.diag([1.0, -1.0, -1.0]), [0.3, 0.1, 1.5]  # 1.5 m up: the square is small, grown to 200 px
    x0, y0, x1, y1 = verify.crop_box(np.array([0.3, 0.1, 0.0]), far, K_SCAN, frame.shape)
    assert x1 - x0 == pytest.approx(200, abs=2) and y1 - y0 == pytest.approx(200, abs=2)
    p = verify.table_point(K_SCAN.cx, K_SCAN.cy, far, K_SCAN, 0.0)
    assert np.allclose(p, [0.3, 0.1, 0.0])


def test_xsl_put_dropped_on_the_table_is_a_failure_and_the_history_says_so(make_agent, fake, monkeypatch):
    monkeypatch.setenv("DDC_VERIFY_AFTER", "on")
    s = Script({"content": "好，放进右上抽屉。", "tool_calls": [call("put_into_drawer", object="斜口钳", drawer="左上")]},
               {"content": "东西还在桌上，没夹起来。"})
    agent = make_agent(s, xsl=True)
    lines = ["      Detected '斜口钳' (斜口钳, 0.90) at [ 0.31   0.181 -0.002] m.", "[DONE] Complete in 38.00s!"]

    def lend(cmd, timeout, on_line=None):
        for ln in lines:
            on_line(ln)
        return 0

    monkeypatch.setattr(agent.skills.arm, "lend", lend, raising=False)
    monkeypatch.setattr(teammate, "put_result", lambda code, since: {"ok": True, "summary": "已把斜口钳放进左上抽屉并关上，用时 38 秒"})
    frames = iter([_table(0), *[_table(2)] * 9])  # before, then after: the old spot changed, the crop question decides
    monkeypatch.setattr(agent, "_scan_frame", lambda: (SimpleNamespace(rgb=next(frames), intrinsics=K_SCAN), T_SCAN))
    answer, asked = ['{"boxes": [[187, 54, 466, 420]]}'], []  # 05:11:48: dragged ~8-10 cm
    agent.fast = SimpleNamespace(vlm=SimpleNamespace(timeout=60.0, _ask=lambda im, p, body_extra=None: asked.append(
        (threading.current_thread().name, body_extra)) or answer[0]), entries=[])
    assert agent.handle("把斜口钳放进左上抽屉") == "东西还在桌上，没夹起来。"
    assert asked == [("verify", {"enable_thinking": False})]  # one question, started on his "[DONE]" line
    r = json.loads([m for m in s.requests[-1]["messages"] if m["role"] == "tool"][-1]["content"])
    assert r["ok"] is False and r["error"] == "东西还在桌上，没夹起来" and r["teammate_said"].startswith("已把斜口钳")
    assert "put_into_drawer 斜口钳→左上：失败，东西还在桌上" in agent._history[-1]["content"]
    # none in the crop: it left; verified, his ok stands
    answer[0], lines[1:] = '{"boxes": []}', []  # no "[DONE]": checked after his flow
    frames = iter([_table(0), _table(2)])
    r = agent.run_tool("put_into_drawer", {"object": "斜口钳", "drawer": "左上"})
    assert r["ok"] and r["verified"] is True and asked[-1][0] != "verify"
    # no answer: not judged
    agent.fast.vlm._ask = lambda *a, **k: 1 / 0
    frames = iter([_table(0), _table(2)])
    r = agent.run_tool("put_into_drawer", {"object": "斜口钳", "drawer": "左上"})
    assert r["ok"] and r["verified"] is False


def test_xsl_system_says_the_latest_look_wins():
    from ddc.agent import XSL_SYSTEM
    assert "以最新一次 look 看到的为准" in XSL_SYSTEM and "不要只凭之前的对话拒绝抓、放" in XSL_SYSTEM


def test_drawer_full_gate(fake, tmp_path, make_agent, monkeypatch):
    """主人 12-07「右上角的柜子里面已经塞满了东西，他不可能再去放东西进去」: refuse, ask which drawer, never pick one."""
    state = json.loads((Path(__file__).parent / "data/xsl-drawers-state-1207-0507.json").read_text())
    img = tmp_path / "drawer_inside.jpg"
    img.write_bytes(b"x")
    seen = time.mktime(time.strptime("2026-12-07 04:44:00", "%Y-%m-%d %H:%M:%S"))
    os.utime(img, (seen, seen))
    for rec in state.values():
        rec["inspection"]["image"] = str(img)
    path = tmp_path / "drawer_pull/drawers_state.json"
    path.write_text(json.dumps(state, ensure_ascii=False))
    full = teammate.drawer_full("右上")  # his 04:44 look: 7 things
    assert full.startswith("黑色胶带卷、红色胶带卷") and "黄色小物件×2" in full and full.endswith("斜口钳")  # + the 05:07 put
    assert teammate.drawer_full("右中") is None and teammate.drawer_full("左上") is None and teammate.drawer_full("没有") is None
    rz = state["右中"]  # 3 seen at its last look (before 04:44): puts before the look do not count, after it they do
    rz["placed_items"] = [{"item": "旧的", "at": "2026-12-07 04:00:00"}, {"item": "红色胶带", "at": "2026-12-07 05:00:00"}]
    path.write_text(json.dumps(state, ensure_ascii=False))
    assert teammate.drawer_full("右中") is None  # 3 + 1
    rz["placed_items"].append({"item": "白色卡片", "at": "2026-12-07 05:01:00"})
    path.write_text(json.dumps(state, ensure_ascii=False))
    assert teammate.drawer_full("右中").endswith("红色胶带、白色卡片")  # 3 + 2 = 5
    rz["placed_items"] = []
    rz["inspection"]["summary"] = "抽屉已经塞满了"
    path.write_text(json.dumps(state, ensure_ascii=False))
    assert teammate.drawer_full("右中")
    rz["inspection"]["summary"] = "抽屉未满，还有空位"
    path.write_text(json.dumps(state, ensure_ascii=False))
    assert teammate.drawer_full("右中") is None
    agent = make_agent(Script(), xsl=True)
    monkeypatch.setattr(agent.skills.arm, "lend", lambda *a, **k: pytest.fail("must not lend"), raising=False)
    r = agent.run_tool("put_into_drawer", {"object": "斜口钳", "drawer": "右上"})
    assert r["ok"] is False and r["error"].startswith("右上抽屉已经放满了（里面有黑色胶带卷") and r["error"].endswith("），放哪个抽屉？")


def test_xsl_table_flows_start_from_our_scan_pose_and_a_torque_trip_is_said_plainly(make_agent, fake, monkeypatch):
    """12-07 05:36: tidy from the drawer front pose tripped his joint2 22 Nm watchdog on his own move to the table scan."""
    agent = make_agent(Script(), xsl=True)
    moves, scan = [], np.zeros(6)
    monkeypatch.setattr(agent.skills, "poses", {**(agent.skills.poses or {}), "scan": scan}, raising=False)
    q = {"now": np.radians([0, 30, -30, 0, 0, 0])}
    monkeypatch.setattr(agent.skills.arm, "joint_angles", lambda: q["now"], raising=False)
    monkeypatch.setattr(agent.m, "move_to", lambda t: moves.append(t) or True)
    trip = "      [OVERLOAD TRIPPED] TORQUE_LIMIT(joint2=-22.04Nm > 22.0Nm)"
    monkeypatch.setattr(agent.skills.arm, "lend", lambda cmd, timeout, on_line=None: (on_line(trip), 1)[1], raising=False)
    r = agent.run_tool("tidy_desk", {})
    assert moves == ["scan"] and r["ok"] is False and "力矩超限" in r["error"]
    q["now"] = scan  # already there: no move
    agent.run_tool("tidy_desk", {})
    assert moves == ["scan"]


def test_xsl_pick_and_put_aim_the_scan_pose_at_the_object(make_agent, fake, monkeypatch):
    """Real arm 12-07 06:10 r1: 斜口钳 and 镊子 were cut by the left edge of the fixed scan view, bad grasps. With the last
    look's position joint 1 faces the object (clamped) for our move, our frames and his flow (--scan-deg); else as before."""
    agent = make_agent(Script(), xsl=True)
    scan = np.radians([-1.4, 40, -46, 61.7, 0, 2.6])
    monkeypatch.setattr(agent.skills, "poses", {**(agent.skills.poses or {}), "scan": scan}, raising=False)
    agent.fast = SimpleNamespace()
    objs = {"A": SimpleNamespace(id="A", position=np.array([0.30, 0.15, 0.02]), last_seen=time.time() - 5, source="catalog")}
    names = {"斜口钳": ["A"]}
    monkeypatch.setattr(agent, "_named", lambda q: names.get(q, []))
    monkeypatch.setattr(agent.world, "get", objs.get)
    q, cmds, moves, js, events = {"now": np.radians([0, 30, -30, 0, 0, 0])}, [], [], [], []
    monkeypatch.setattr(agent.skills.arm, "joint_angles", lambda: q["now"], raising=False)
    monkeypatch.setattr(agent.m, "move_to", lambda t: moves.append(t) or q.update(now=scan) or True)
    monkeypatch.setattr(agent.skills.arm, "move_j", lambda j: js.append(np.degrees(j)) or q.update(now=j) or True)
    monkeypatch.setattr(agent.skills.arm, "lend", lambda cmd, timeout, on_line=None: cmds.append(cmd) or 1, raising=False)
    monkeypatch.setattr(agent.runlog, "event", lambda kind, **kw: events.append((kind, kw)))
    monkeypatch.setattr(teammate, "prefetch", lambda q, rgb: None)
    agent.run_tool("pick_into_box", {"object": " 斜口钳 ", "box": "工作区"})
    az = np.degrees(np.arctan2(0.15, 0.30))  # 26.6
    assert moves == ["scan"] and len(js) == 1 and js[0][0] == pytest.approx(az) and np.allclose(js[0][1:], np.degrees(scan[1:]))
    assert cmds[-1][2] == "斜口钳" and cmds[-1][-1] == f"--scan-deg={az:.2f},40.00,-46.00,61.70,0.00,2.60"
    aim = next(kw for k, kw in events if k == "aim")
    assert aim["azimuth_deg"] == round(az, 1) and aim["source"] == "catalog" and aim["age_s"] >= 5
    # _scan_frame takes the aimed pose: at it, a frame; the fixed scan pose is then not "there"
    monkeypatch.setattr(agent.skills, "T_base_wrist", lambda: np.eye(4))
    assert agent._scan_frame() is not None and np.allclose(agent._aimed, q["now"])
    q["now"] = scan
    assert agent._scan_frame() is None
    agent._aimed = None
    assert agent._scan_frame() is not None
    # put_into_drawer: his --table-scan-deg; far to the side: clamped at 35 deg
    objs["A"].position = np.array([0.10, -0.30, 0.02])
    agent.run_tool("put_into_drawer", {"object": "斜口钳", "drawer": "右上"})
    assert cmds[-1][-1].startswith("--table-scan-deg=-35.00,40.00,") and js[-1][0] == pytest.approx(-35)
    # no position: a stale look (not this sentence), an unknown name, or two of them: the fixed pose, no flag
    n = len(js)
    objs["A"].last_seen = time.time() - 120
    agent.run_tool("pick_into_box", {"object": "斜口钳", "box": "工作区"})
    objs["A"].last_seen = time.time()
    agent.run_tool("pick_into_box", {"object": "镊子", "box": "工作区"})
    names["斜口钳"] = ["A", "A"]
    agent.run_tool("pick_into_box", {"object": "斜口钳", "box": "工作区"})
    assert len(js) == n and all("scan-deg" not in c[-1] for c in cmds[-3:]) and moves[-1] == "scan" and agent._aimed is None
    # the turn blocked (a stop word): the fixed pose, no flag
    names["斜口钳"], agent._utterance = ["A"], "停"
    agent.run_tool("pick_into_box", {"object": "斜口钳", "box": "工作区"})
    assert len(js) == n and "scan-deg" not in cmds[-1][-1] and ("aim_skipped", {"name": "pick_into_box", "why": "停"}) in events


def test_scan_frame_waits_for_the_arm_to_settle_then_takes_a_fresh_frame(make_agent, fake, monkeypatch):
    """Real arm 12-07 06:24: our frame grabbed right after our turn (move_j returns within 1.15 deg; read() gives the newest
    buffered frame) missed his by max diff 203-216 / 41; unmoved it hit (4). Now: within 0.3 deg or stopped, 0.15 s, the
    buffered frame dropped."""
    agent = make_agent(Script(), xsl=True)
    scan = np.radians([-1.4, 40, -46, 61.7, 0, 2.6])
    monkeypatch.setattr(agent.skills, "poses", {**(agent.skills.poses or {}), "scan": scan}, raising=False)
    monkeypatch.setattr(agent.skills, "T_base_wrist", lambda: np.eye(4))
    reads = []
    monkeypatch.setattr(agent.skills, "wrist", SimpleNamespace(read=lambda: reads.append(time.monotonic()) or len(reads)))
    off = lambda *deg: scan + np.radians([deg[0], 0, 0, 0, 0, 0]) if len(deg) == 1 else scan
    seq = iter([off(1.0), off(0.6), off(0.2)])  # still turning in, then within 0.3
    last = {"q": None}
    monkeypatch.setattr(agent.skills.arm, "joint_angles", lambda: last.update(q=next(seq, last["q"])) or last["q"], raising=False)
    t0 = time.monotonic()
    frame, _ = agent._scan_frame()
    assert frame == 2 and len(reads) == 2 and reads[0] - t0 >= 0.2 + 0.15  # two 0.1 s polls, the settle, then a drain
    for q in (off(0.45), off(10.0)):  # his flows end 0.3-0.46 deg off and stay: taken; parked elsewhere: none
        monkeypatch.setattr(agent.skills.arm, "joint_angles", lambda q=q: q, raising=False)
        reads.clear()
        t0 = time.monotonic()
        got = agent._scan_frame()
        assert time.monotonic() - t0 < 0.5 and (got is not None) == (q is not None and abs(q[0] - scan[0]) < np.radians(1.5))


def test_xsl_moves_onto_the_aimed_pose_even_when_close(make_agent, fake, monkeypatch):
    """Real arm 12-07 06:27 黑胶带: at 35 deg, aimed 33: the old 3 deg "there" skipped the turn, our 1.5 deg frame gate took
    no frame (no prefetch) and his flow ran from 2.45 deg off. Past 0.5 deg we turn."""
    agent = make_agent(Script(), xsl=True)
    scan = np.radians([-1.4, 40, -46, 61.7, 0, 2.6])
    monkeypatch.setattr(agent.skills, "poses", {**(agent.skills.poses or {}), "scan": scan}, raising=False)
    q = {"now": scan.copy()}
    q["now"][0] = np.radians(35)
    js = []
    monkeypatch.setattr(agent.skills.arm, "joint_angles", lambda: q["now"], raising=False)
    monkeypatch.setattr(agent.skills.arm, "move_j", lambda j: js.append(np.degrees(j)) or q.update(now=j) or True)
    agent._aimed = scan.copy()
    agent._aimed[0] = np.radians(33)
    assert agent._to_scan_first("pick_into_box") is None and len(js) == 1 and js[0][0] == pytest.approx(33)
    q["now"] = agent._aimed + np.radians([0.4, 0, 0, 0, 0, 0])  # where his flow leaves it: no move
    assert agent._to_scan_first("pick_into_box") is None and len(js) == 1


def test_xsl_work_zone_object_already_there(make_agent, fake, monkeypatch):
    """「把X放到工作区」 when the last look has X inside his work zone (+1 cm): said so, his flow not run."""
    agent = make_agent(Script(), xsl=True)
    agent.fast = SimpleNamespace()
    objs = {"A": SimpleNamespace(id="A", position=np.array([0.39, 0.37, 0.02]), last_seen=time.time() - 5, source="catalog")}
    monkeypatch.setattr(agent, "_named", lambda q: ["A"] if q == "斜口钳" else [])
    monkeypatch.setattr(agent.world, "get", objs.get)
    monkeypatch.setattr(teammate, "work_zone", lambda: (0.3994, 0.3181, 0.07))
    cmds = []
    monkeypatch.setattr(agent.skills.arm, "lend", lambda cmd, timeout, on_line=None: cmds.append(cmd) or 1, raising=False)
    monkeypatch.setattr(teammate, "pick_result", lambda code, since: {"ok": False, "error": "x"})
    monkeypatch.setattr(agent, "_to_scan_first", lambda name: None)
    monkeypatch.setattr(agent, "_scan_frame", lambda: None)
    r = agent.run_tool("pick_into_box", {"object": "斜口钳", "box": "工作区"})  # 5.3 cm from the centre
    assert r["ok"] and "已经在工作区了" in r["summary"] and cmds == []
    objs["A"].position = np.array([0.30, 0.05, 0.02])  # outside; or a stale look; or no zone file: his flow
    agent.run_tool("pick_into_box", {"object": "斜口钳", "box": "工作区"})
    objs["A"].position, objs["A"].last_seen = np.array([0.39, 0.37, 0.02]), time.time() - 120
    agent.run_tool("pick_into_box", {"object": "斜口钳", "box": "工作区"})
    objs["A"].position, objs["A"].last_seen = np.array([0.30, 0.05, 0.02]), time.time()  # reachable, not in front of the user
    monkeypatch.setattr(teammate, "work_zone", lambda: None)
    agent.run_tool("pick_into_box", {"object": "斜口钳", "box": "工作区"})
    assert len(cmds) == 3


def test_work_zone_reads_his_file(tmp_path, monkeypatch):
    (tmp_path / "grasp_anything").mkdir()
    monkeypatch.setattr(teammate, "ROOT", tmp_path)
    assert teammate.work_zone() is None
    (tmp_path / "grasp_anything/work_zone.json").write_text(json.dumps({"radius_m": 0.07, "center_xy_m": [0.3994, 0.3181]}))
    assert teammate.work_zone() == (0.3994, 0.3181, 0.07)


def test_xsl_tonight_leaves_drawers_and_boxes_alone(make_agent, fake, monkeypatch):
    """主人 12-07 05:5x: no drawer or box tonight; only the work zone. DDC_XSL_NO_CONTAINERS=0 brings them back."""
    monkeypatch.setenv("DDC_XSL_NO_CONTAINERS", "1")
    monkeypatch.setattr(make_agent(Script()).skills.arm.__class__, "lend", lambda *a, **k: 0, raising=False)
    agent = make_agent(Script(), xsl=True)
    names = {t[0] for t in agent._prompt()[1]}
    assert "pick_into_box" in names and not names & {"open_drawer", "close_drawer", "put_into_drawer", "drawer_lookup"}
    assert "今晚这个先不做" in agent._prompt()[0]
    assert agent.run_tool("put_into_drawer", {"object": "黑胶带", "drawer": "左上"})["ok"] is False
    r = agent.run_tool("pick_into_box", {"object": "黑胶带", "box": "透明零件盒"})
    assert r["ok"] is False and "工作区" in r["error"]
    monkeypatch.setenv("DDC_XSL_NO_CONTAINERS", "0")
    assert "put_into_drawer" in {t[0] for t in agent._prompt()[1]}


# -- catalog prefetch (12-07 「D 继续压延迟」): the board's catalog call made while his process starts --------------------

XSL = Path(__file__).resolve().parents[1] / "scripts/xsl"


@pytest.fixture
def board(tmp_path, monkeypatch):
    """scripts/xsl/catalog_ground.py (the board's patched copy) as ddc_board.catalog_ground, with a stand-in perception."""
    import importlib

    pkg = tmp_path / "ddc_board"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "perception.py").write_text("from dataclasses import dataclass\n\n\n@dataclass\nclass Detection:\n"
                                       "    label: str\n    bbox: tuple\n    score: float\n    mask: object = None\n")
    (pkg / "catalog_ground.py").write_text((XSL / "catalog_ground.py").read_text())
    monkeypatch.syspath_prepend(str(tmp_path))
    for m in [m for m in sys.modules if m.startswith("ddc_board")]:
        monkeypatch.delitem(sys.modules, m)
    cg = importlib.import_module("ddc_board.catalog_ground")
    monkeypatch.setattr(cg, "PREFETCH", str(tmp_path / "prefetch.json"))
    monkeypatch.setattr(cg, "PREFETCH_WAIT_S", 0.5)
    monkeypatch.delenv("DDC_CATALOG_PREFETCH", raising=False)
    return cg


def _prefetch_file(cg, rgb, query="焊锡丝", age=2.0, **kw):
    import cv2

    frame = Path(cg.PREFETCH).with_suffix(".png")
    cv2.imwrite(str(frame), rgb[..., ::-1])
    p = {"query": query, "ts": time.time() - age, "frame": str(frame), "done": True, "boxes": [["焊锡丝", [400, 200, 470, 260], 0.9]], **kw}
    Path(cg.PREFETCH).write_text(json.dumps(p, ensure_ascii=False))
    return p


def test_board_ground_uses_the_prefetch_only_for_this_query_and_view(board, capsys):
    cg, rgb = board, _table()
    rgb[200:260, 400:470] = (230, 230, 225)
    assert cg.prefetched(rgb, "焊锡丝") is None and capsys.readouterr().out == ""  # no file: silent
    _prefetch_file(cg, rgb)
    hit = cg.prefetched(rgb.copy(), "把那个焊锡丝")  # his normalisation: 把/那个 dropped
    assert [(d.label, d.bbox, d.score) for d in hit] == [("焊锡丝", (400, 200, 470, 260), 0.9)] and "prefetch hit" in capsys.readouterr().out
    _prefetch_file(cg, rgb, boxes=[])
    assert cg.prefetched(rgb, "焊锡丝") == []  # absent is an answer too
    _prefetch_file(cg, rgb, query="斜口钳")
    assert cg.prefetched(rgb, "焊锡丝") is None and "for '斜口钳'" in capsys.readouterr().out
    _prefetch_file(cg, rgb, age=31)
    assert cg.prefetched(rgb, "焊锡丝") is None and "31 s old" in capsys.readouterr().out
    _prefetch_file(cg, rgb, boxes=[["斜口钳", [0, 169, 99, 333], 0.9]])  # real arm 12-07 06:1x: cut by the view edge
    assert cg.prefetched(rgb, "焊锡丝") is None and "image border" in capsys.readouterr().out
    _prefetch_file(cg, rgb, boxes=[["焊锡丝", [400, 200, 843, 260], 0.9]])
    assert cg.prefetched(rgb, "焊锡丝") is None
    _prefetch_file(cg, rgb, boxes=[["焊锡丝", [6, 6, 842, 524], 0.9]])  # 6 px in: kept
    assert cg.prefetched(rgb, "焊锡丝") is not None
    _prefetch_file(cg, rgb, boxes=None)  # the call failed or no catalog item: his detector calls
    assert cg.prefetched(rgb, "焊锡丝") is None
    _prefetch_file(cg, rgb, error="OSError()")
    assert cg.prefetched(rgb, "焊锡丝") is None
    moved = rgb.copy()
    moved[200:260, 400:470] = _table(1)[200:260, 400:470]  # the spool taken away, the rest the same
    moved[200:260, 440:510] = (230, 230, 225)
    _prefetch_file(cg, rgb)
    assert cg.prefetched(moved, "焊锡丝") is None and "view changed" in capsys.readouterr().out
    assert cg.prefetched(rgb[:500], "焊锡丝") is None and "another size" in capsys.readouterr().out
    noisy = _table(2)
    noisy[200:260, 400:470] = (230, 230, 225)
    assert cg.prefetched(noisy, "焊锡丝") is not None  # sensor noise alone is the same view
    os.environ["DDC_CATALOG_PREFETCH"] = "0"  # the prefetch process itself
    try:
        assert cg.prefetched(rgb, "焊锡丝") is None
    finally:
        del os.environ["DDC_CATALOG_PREFETCH"]


def test_board_ground_waits_for_a_running_prefetch_then_gives_up(board, monkeypatch):
    cg, rgb = board, _table()
    p = _prefetch_file(cg, rgb, done=False, boxes=None)
    t0 = time.monotonic()
    assert cg.prefetched(rgb, "焊锡丝") is None and time.monotonic() - t0 >= 0.5  # not done in time: his own call
    _prefetch_file(cg, rgb, done=False, boxes=None)
    threading.Timer(0.2, lambda: Path(cg.PREFETCH).write_text(json.dumps({**p, "done": True, "boxes": []}))).start()
    assert cg.prefetched(rgb, "焊锡丝") == []
    # ground: a hit makes no call and is kept for VLMDetector.detect on the same frame
    _prefetch_file(cg, rgb)
    monkeypatch.setattr(cg, "_items", lambda: [{"id": "spool", "name": "焊锡丝"}])
    vlm = SimpleNamespace(_post=lambda *a: pytest.fail("called the model"))
    assert [d.label for d in cg.ground(vlm, rgb, "焊锡丝")] == ["焊锡丝"]
    Path(cg.PREFETCH).unlink()
    assert [d.label for d in cg.ground(vlm, rgb, "焊锡丝")] == ["焊锡丝"]


def test_prefetch_runs_the_boards_call_like_his_task_sh(tmp_path, monkeypatch):
    """teammate.prefetch: frame + done:false stub, then scripts/xsl/catalog_prefetch.py with ddc.env sourced and the board
    package first on PYTHONPATH (a stand-in here), reading-off flag set; its answer replaces the stub."""
    src = tmp_path / "src"
    (src / "ddc").mkdir(parents=True)
    (src / "ddc/__init__.py").write_text("")
    (src / "ddc/vlm.py").write_text("import os\nclass VLMDetector:\n    @classmethod\n    def from_env(cls):\n"
                                    "        return os.environ['DDC_VLM_MODEL'], os.environ['DDC_CATALOG_PREFETCH']\n")
    (src / "ddc/catalog_ground.py").write_text(
        "from types import SimpleNamespace as D\n"
        "def ground(vlm, rgb, query):\n"
        "    assert vlm == ('from-ddc-env', '0') and rgb.shape == (530, 848, 3) and rgb[0, 0, 0] == 200, (vlm, rgb.shape)\n"
        "    return [D(label=query, bbox=(1, 2, 3, 4), score=0.9)]\n")
    (tmp_path / "ddc.env").write_text("DDC_VLM_MODEL=from-ddc-env\n")
    for k, v in {"PREFETCH_SRC": src, "PREFETCH_ENV": tmp_path / "ddc.env", "PREFETCH_JSON": tmp_path / "p.json",
                 "PREFETCH_PNG": tmp_path / "p.png"}.items():
        monkeypatch.setattr(teammate, k, v)
    monkeypatch.setenv("DDC_VLM_MODEL", "ours")
    monkeypatch.setenv("PATH", f"{Path(sys.executable).parent}:{os.environ['PATH']}")  # a python3 with cv2, as on the board
    rgb = np.zeros((530, 848, 3), np.uint8)
    rgb[..., 0] = 200  # red: RGB order kept through the PNG
    child = teammate.prefetch("焊锡丝", rgb)
    assert child.wait(20) == 0, (tmp_path / "p.log").read_text()
    out = json.loads((tmp_path / "p.json").read_text())
    assert out["done"] and out["query"] == "焊锡丝" and out.get("boxes") == [["焊锡丝", [1, 2, 3, 4], 0.9]], out.get("error")
    monkeypatch.setenv("DDC_CATALOG_PREFETCH", "0")
    assert teammate.prefetch("焊锡丝", rgb) is None
    monkeypatch.delenv("DDC_CATALOG_PREFETCH")
    monkeypatch.setattr(teammate, "PREFETCH_SRC", tmp_path / "nowhere")  # not the board
    assert teammate.prefetch("焊锡丝", rgb) is None


def test_xsl_pick_and_put_start_the_prefetch_on_our_scan_frame(make_agent, fake, monkeypatch):
    monkeypatch.setenv("DDC_XSL_NO_CONTAINERS", "0")  # put_into_drawer back
    started = []
    monkeypatch.setattr(teammate, "prefetch", lambda q, rgb: started.append((q, rgb.shape)) or None)
    monkeypatch.setattr(teammate, "pick_result", lambda code, since: {"ok": False, "error": "x"})
    monkeypatch.setattr(teammate, "put_result", lambda code, since: {"ok": False, "error": "x"})
    for xsl in (True, False):
        agent = make_agent(Script(), xsl=xsl)
        monkeypatch.setattr(agent.skills.arm, "lend", lambda cmd, timeout, on_line=None: 1, raising=False)
        monkeypatch.setattr(agent, "_scan_frame", lambda: (SimpleNamespace(rgb=_table(), intrinsics=None), np.eye(4)))
        agent.run_tool("pick_into_box", {"object": " 焊锡丝 ", "box": "工作区"})
        agent.run_tool("put_into_drawer", {"object": "斜口钳", "drawer": "右上"})
        agent.run_tool("tidy_desk", {})
    assert started == [("焊锡丝", (530, 848, 3)), ("斜口钳", (530, 848, 3))]  # xsl only; tidy has no single query
    agent = make_agent(Script(), xsl=True)
    monkeypatch.setattr(agent.skills.arm, "lend", lambda cmd, timeout, on_line=None: 1, raising=False)
    monkeypatch.setattr(agent, "_scan_frame", lambda: (SimpleNamespace(rgb=_table(), intrinsics=None), np.eye(4)))
    monkeypatch.setattr(teammate, "prefetch", lambda q, rgb: 1 / 0)
    assert agent.run_tool("pick_into_box", {"object": "焊锡丝", "box": "工作区"})["error"] == "x"  # a failure blocks nothing


def test_xsl_pick_already_in_front_of_the_user_or_too_far(make_agent, fake, monkeypatch):
    """12-07 06:40 「把焊锡丝放到工作区」: solder at (0.466, 0.246), r 0.53 m, already in the user zone; his grasp hit a
    torque spike and knocked the rosin over. In front of the user: done; out of reach: say so, don't lend."""
    monkeypatch.setenv("DDC_XSL_NO_CONTAINERS", "1")
    monkeypatch.setattr(make_agent(Script()).skills.arm.__class__, "lend", lambda *a, **k: 0, raising=False)
    agent = make_agent(Script(), xsl=True)
    lent = []
    monkeypatch.setattr(agent, "_lend", lambda *a, **k: lent.append(a) or {"ok": True})
    monkeypatch.setattr(teammate, "work_zone", lambda: (0.3994, 0.3181, 0.07))
    import dataclasses
    monkeypatch.setattr(agent.skills, "ws", dataclasses.replace(agent.skills.ws, user_zone_x=0.40))
    at = {"p": (0.466, 0.246, 0.02)}
    monkeypatch.setattr(agent, "_fresh", lambda obj: [SimpleNamespace(id="A", position=np.array(at["p"]))])
    r = agent.run_tool("pick_into_box", {"object": "焊锡丝", "box": "工作区"})
    assert r["ok"] and "已经在工作区" in r["summary"] and not lent
    at["p"] = (0.30, -0.42, 0.02)  # r 0.52, not in front of the user
    r = agent.run_tool("pick_into_box", {"object": "焊锡丝", "box": "工作区"})
    assert r["ok"] is False and "太远" in r["error"] and not lent
    at["p"] = (0.30, -0.20, 0.02)
    assert agent.run_tool("pick_into_box", {"object": "焊锡丝", "box": "工作区"})["ok"] and lent


def test_xsl_pick_refuses_an_item_inside_the_clear_box(make_agent, fake, monkeypatch):
    """12-07 06:5x: 剥线钳 at (0.16, -0.064, z 0.044) inside the clear box; his grasp hit the box (no containers tonight)."""
    monkeypatch.setenv("DDC_XSL_NO_CONTAINERS", "1")
    monkeypatch.setattr(make_agent(Script()).skills.arm.__class__, "lend", lambda *a, **k: 0, raising=False)
    agent = make_agent(Script(), xsl=True)
    lent = []
    monkeypatch.setattr(agent, "_lend", lambda *a, **k: lent.append(a) or {"ok": True})
    monkeypatch.setattr(teammate, "work_zone", lambda: None)
    pos = {"剥线钳": (0.16, -0.064, 0.044), "透明零件盒": (0.18, -0.10, 0.03)}
    monkeypatch.setattr(agent, "_fresh", lambda obj: [SimpleNamespace(id=obj, position=np.array(pos[obj]))] if obj in pos else [])
    r = agent.run_tool("pick_into_box", {"object": "剥线钳", "box": "工作区"})
    assert r["ok"] is False and "透明零件盒里" in r["error"] and not lent
    pos["剥线钳"] = (0.16, -0.064, 0.01)  # on the table beside it
    assert agent.run_tool("pick_into_box", {"object": "剥线钳", "box": "工作区"})["ok"] and lent
    lent.clear()
    del pos["剥线钳"]  # merged into the box by the look: 「透明零件盒（也可能是剥线钳）」
    box = SimpleNamespace(id="C", position=np.array(pos["透明零件盒"]), attributes={"also_maybe": ["剥线钳"]})
    monkeypatch.setattr(agent, "_fresh", lambda obj: [box] if obj == "透明零件盒" else [])
    r = agent.run_tool("pick_into_box", {"object": "剥线钳", "box": "工作区"})
    assert r["ok"] is False and "透明零件盒里" in r["error"] and not lent
