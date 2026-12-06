import json
import queue
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from ddc import assistant, drawers, poses, robot
from ddc.assistant import FallbackDetector
from ddc.perception import Detection
from ddc.vlm import VLMError
from ddc.voice import Listener


class Boom:
    def detect(self, rgb, q):
        raise VLMError("timeout")


class Fixed:
    def __init__(self, dets):
        self.dets = dets

    def detect(self, rgb, q):
        return self.dets


def test_fallback_on_error_and_empty():
    rgb = np.zeros((4, 4, 3), np.uint8)
    d = Detection("red", (0, 0, 2, 2), 1.0)
    assert FallbackDetector(Boom(), Fixed([d])).detect(rgb, "红色") == [d]
    assert FallbackDetector(Fixed([]), Fixed([d])).detect(rgb, "红色") == [d]
    v = Detection("vlm", (0, 0, 3, 3), 0.9)
    assert FallbackDetector(Fixed([v]), Fixed([d])).detect(rgb, "红色") == [v]


@pytest.mark.parametrize(
    ("backend", "pick", "hand_over"),
    [
        pytest.param("real", True, False, id="real-pick-without-handover"),
        pytest.param("real", True, True, id="real-pick-with-handover"),
        pytest.param("real", False, False, id="real-open-close-only"),
        pytest.param("sim", True, False, id="sim-default-handover"),
    ],
)
def test_drawer_startup_handover(tmp_path, monkeypatch, backend, pick, hand_over):
    monkeypatch.chdir(tmp_path)
    path = drawers.TAUGHT_ROUTINES_PATH if backend == "real" else drawers.ROUTINES_PATH
    keys = [[*robot.READY_JOINTS, 0.03], [*robot.READY_JOINTS, 0.0]]
    actions = {"open": keys, "close": keys}
    if pick:
        actions["pick"] = keys
    path.parent.mkdir()
    path.write_text(json.dumps({"r1c1": actions}))
    if hand_over:
        poses.save("hand_over", robot.READY_JOINTS)
    monkeypatch.setenv("DDC_LLM_BASE_URL", "http://llm.invalid/v1")
    monkeypatch.setenv("DDC_LLM_API_KEY", "test")
    monkeypatch.delenv("ALLDAYREC_URL", raising=False)
    monkeypatch.delenv("LIVE_RECORD_URL", raising=False)
    args = ["--backend", backend, "--drawers", "--perception", "color"]

    if backend == "real":
        args.append("--confirm-drawer-start")

        def open_without_hardware(*args, **kwargs):
            if pick and not hand_over:
                pytest.fail("real rig opened before rejecting missing hand_over")
            return SimpleNamespace(
                backend="real", world=None, arm=FakeArm(), cameras={"overhead": None},
                T_base_overhead=lambda: np.eye(4), close=lambda: None,
            )

        monkeypatch.setattr(assistant, "open_rig", open_without_hardware)

    if backend == "real" and pick and not hand_over:
        with pytest.raises(SystemExit, match=r"hand_over.*calib/poses\.json"):
            assistant.main(args)
    else:
        assert assistant.main(args) == 0


class HandoverArm:
    halted = False

    def __init__(self):
        self.q = robot.READY_JOINTS
        self.commands = []

    def joint_angles(self):
        return self.q

    def flange_pose(self):
        T = np.eye(4)
        T[2, 3] = 1.0  # already above transit height
        return T

    def move_p(self, T):
        self.commands.append(("move_p", T))
        return True

    def move_j(self, q):
        self.commands.append(("move_j", q))
        self.q = q
        return True

    def set_gripper(self, width):
        self.commands.append(("grip", width))
        return True

    def status(self):
        return {"arm_status": "NORMAL", "motion_status": "REACH_TARGET_POS_SUCCESSFULLY", "gripper_width": None, "gripper_force": None}


@pytest.mark.parametrize(
    ("backend", "taught"),
    [("real", False), ("real", True), ("sim", False)],
    ids=["real-missing", "real-taught", "sim-default"],
)
def test_drawer_handover(tmp_path, monkeypatch, backend, taught):
    """Drawer mode's place(where="user") replays the taught hand_over pose (the tabletop one puts it on the table)."""
    monkeypatch.chdir(tmp_path)
    q = np.array([0.2, 0, 0, 0, 0, 0])
    if taught:
        poses.save("hand_over", q)
    calls = [{"id": "1", "function": {"name": "place", "arguments": '{"where": "user"}'}}]
    if backend == "real" and not taught:
        # A second tool in the same model response must not run after refusal.
        calls.append({"id": "2", "function": {"name": "close_drawer", "arguments": "{}"}})
    llm = Mock(chat=Mock(side_effect=[{"tool_calls": calls}, {"content": "递好了。"}]))
    monkeypatch.setattr(assistant.LLM, "from_env", lambda **kw: llm)
    monkeypatch.delenv("ALLDAYREC_URL", raising=False)
    monkeypatch.delenv("LIVE_RECORD_URL", raising=False)
    arm = HandoverArm()
    rig = SimpleNamespace(backend=backend, arm=arm, cameras={"overhead": None}, T_base_overhead=lambda: np.eye(4))
    agent = assistant.build_agent(rig, "color", drawer_routines={"r1c1": {"open": None, "close": None}})
    agent.skills.holding = True
    tools = []
    agent.on_tool = lambda name, args, result: tools.append((name, result))

    reply = agent.handle("把镊子递给我")

    if backend == "real" and not taught:
        assert "calib/poses.json" in reply and "hand_over" in reply, reply
        assert [name for name, _ in tools] == ["place"]
        assert tools[0][1]["ok"] is False
        assert llm.chat.call_count == 1
        assert arm.commands == []
        assert agent.skills.holding
    else:
        assert tools[0][1]["ok"] is True
        assert [name for name, _ in arm.commands] == ["move_j", "grip", "move_j"]
        np.testing.assert_allclose(arm.commands[0][1], q if taught else poses.SIM_DEFAULTS["hand_over"])
        assert not agent.skills.holding


@pytest.mark.parametrize(
    ("backend", "taught"),
    [("real", False), ("real", True), ("sim", False)],
    ids=["real-missing", "real-taught", "sim-default"],
)
def test_poses_cli_handover(tmp_path, monkeypatch, capsys, backend, taught):
    from ddc import backend as rig_backend

    monkeypatch.chdir(tmp_path)
    q = [0.2, 0, 0, 0, 0, 0]
    if taught:
        poses.save("hand_over", q)
    arm = HandoverArm()
    open_rig = Mock(return_value=SimpleNamespace(arm=arm, close=lambda: None))
    monkeypatch.setattr(rig_backend, "open_rig", open_rig)
    args = ["goto", "hand_over", "--backend", backend]

    if backend == "real" and not taught:
        with pytest.raises(SystemExit) as exc:
            poses.main(args)
        assert exc.value.code != 0
        err = capsys.readouterr().err
        assert "calib/poses.json" in err and "hand_over" in err
        open_rig.assert_not_called()
        assert arm.commands == []
        assert poses.main(["list", "--backend", "real"]) == 0
        assert "hand_over" not in capsys.readouterr().out
    else:
        assert poses.main(args) == 0
        assert [name for name, _ in arm.commands] == ["move_j"]
        np.testing.assert_allclose(arm.commands[0][1], q if taught else poses.SIM_DEFAULTS["hand_over"])


# -- Session: e-stop, resume, overhearing --------------------------------------------------------


class FakeArm:
    def __init__(self):
        self.halted = False
        self.stops = 0

    def stop(self):
        self.halted, self.stops = True, self.stops + 1

    def resume(self):
        self.halted = False
        return True


class FakeAgent:
    drawers = None

    def __init__(self, reply="好的。", during=None):
        self.skills = SimpleNamespace(arm=FakeArm())
        self.m = self.skills.arm  # Session stops / resumes through L1 (agent.m)
        self.reply, self.during, self.heard, self.timings = reply, during, [], []
        self.on_tool_start = None

    def handle(self, text):
        self.heard.append(text)
        if self.during:
            self.during()
        return self.reply


def test_stop_word_halts_only_while_busy(capsys):
    agent = FakeAgent()
    s = assistant.Session(agent)
    s.on_partial("停")  # idle: nothing to stop
    assert agent.skills.arm.stops == 0
    agent.during = lambda: s.on_partial("停下")
    s.handle("把镊子递给我")
    assert agent.skills.arm.halted and agent.skills.arm.stops == 1


def test_halted_ignores_until_resume(capsys):
    agent = FakeAgent()
    agent.skills.arm.halted = True
    s = assistant.Session(agent)
    s.handle("把镊子递给我")
    assert agent.heard == [] and agent.skills.arm.halted
    s.handle("小臂恢复")
    assert not agent.skills.arm.halted and agent.heard == []
    s.handle("把镊子递给我")
    assert agent.heard == ["把镊子递给我"]


def test_ctrl_c_during_command_is_an_estop(capsys):
    def interrupt():
        raise KeyboardInterrupt

    agent = FakeAgent(during=interrupt)
    assistant.Session(agent).handle("把镊子递给我")
    assert agent.skills.arm.halted
    assert "已急停" in capsys.readouterr().out


def test_overheard_chatter_is_not_spoken(capsys):
    spoken = []
    s = assistant.Session(FakeAgent(reply=""), speak=spoken.append)
    s.handle("我们晚上吃什么")
    assert spoken == []


def test_listen_loop_drops_stale_short_and_unaddressed():
    q = SimpleNamespace(sentences=queue.Queue())
    now = time.monotonic()
    for t, text in [(now - 30, "小臂，旧指令"), (now, "嗯"), (now, "帮我拿一下"), (now, "小臂，把镊子递给我"), (now, "小B，过来"), (now, "恢复")]:
        q.sentences.put((t, text))
    it = assistant.listen_loop(q, wake="小臂")
    assert [next(it), next(it), next(it)] == ["小臂，把镊子递给我", "小B，过来", "恢复"]
    it = assistant.listen_loop(q, wake=None)
    q.sentences.put((time.monotonic(), "帮我拿一下"))
    assert next(it) == "帮我拿一下"


def msg(text, end):
    return {"header": {"event": "result-generated"}, "payload": {"output": {"sentence": {"text": text, "sentence_end": end}}}}


def test_listener_messages_partial_final_and_muted():
    partial = []
    li = Listener.__new__(Listener)  # parsing only: no mic, no socket
    li.sentences, li.on_partial, li.muted = queue.Queue(), partial.append, threading.Event()
    li.on_message(msg("停", False))
    li.on_message(msg("停下来", True))
    assert partial == ["停", "停下来"] and li.sentences.get_nowait()[1] == "停下来"
    li.muted.set()
    li.on_message(msg("好，我看一下", True))
    assert li.sentences.empty() and len(partial) == 2


@pytest.mark.skipif(not __import__("ddc.yoloe", fromlist=["ONNX_PATH"]).ONNX_PATH.exists(), reason="YOLOE ONNX not fetched")
def test_overview_default_by_backend_and_close_up_switch(monkeypatch, tmp_path):
    """DDC_OVERVIEW unset: overhead whenever the rig has that camera (sim; ros once the 335 is calibrated), else wrist
    (the scan pose); the env / argument always wins. DDC_CLOSEUP=off skips the close-up."""
    from ddc.backend import Rig, open_rig

    monkeypatch.chdir(tmp_path)
    for k, v in {"DDC_LLM_BASE_URL": "http://llm.invalid/v1", "DDC_LLM_API_KEY": "test",
                 "DDC_VLM_BASE_URL": "http://llm.invalid/v1", "DDC_VLM_API_KEY": "test"}.items():
        monkeypatch.setenv(k, v)
    for k in ("DDC_OVERVIEW", "DDC_CLOSEUP", "ALLDAYREC_URL", "LIVE_RECORD_URL"):
        monkeypatch.delenv(k, raising=False)
    rig = open_rig("sim")
    agents = []
    try:
        def build(r, **kw):
            agents.append(assistant.build_agent(r, "world", **kw))
            return agents[-1]

        a = build(rig)
        assert a.scan_pose is None and a.close_up and a.skills.overhead is rig.cameras["overhead"]
        monkeypatch.setenv("DDC_OVERVIEW", "wrist")
        monkeypatch.setenv("DDC_CLOSEUP", "off")
        a = build(rig)
        assert a.scan_pose == "scan" and not a.close_up and a.skills.overhead is rig.cameras["wrist"]
        assert build(rig, overview="overhead").scan_pose is None  # the argument wins over the env
        monkeypatch.setenv("DDC_CLOSEUP", "maybe")
        with pytest.raises(ValueError):
            build(rig)
        monkeypatch.delenv("DDC_OVERVIEW")
        monkeypatch.delenv("DDC_CLOSEUP")
        # The ros backends' one camera is the wrist one: wrist by default, but only with a taught scan pose.
        ros = Rig("ros", rig.arm, {"wrist": rig.cameras["wrist"]}, rig.world)  # rig.world: the sim's wrist calibration
        with pytest.raises(SystemExit, match="scan"):
            build(ros)  # the sim default scan pose is never used on the real arm
        taught = {**poses.load(include_sim_handover=False), "scan": np.array(poses.SIM_DEFAULTS["scan"])}
        a = build(ros, arm_poses=taught)
        assert a.scan_pose == "scan" and a.skills.wrist is rig.cameras["wrist"] and a.skills.overhead is rig.cameras["wrist"]
        assert callable(a.skills.T_base_wrist)
        ro = Rig("ros-readonly", rig.arm, {"wrist": rig.cameras["wrist"]}, rig.world)
        a = build(ro)
        assert a.scan_pose is None and a.skills.overhead is rig.cameras["wrist"] and a.skills.wrist is None  # read-only: never moves to scan
        # A ros rig with the calibrated 335: overhead by default, no scan pose needed.
        top = Rig("ros", rig.arm, {"wrist": rig.cameras["wrist"], "overhead": rig.cameras["overhead"]}, rig.world)
        a = build(top)
        assert a.scan_pose is None and a.skills.overhead is rig.cameras["overhead"] and a.skills.wrist is rig.cameras["wrist"]
        # An explicit choice wins over what the rig has: wrist with the 335 present, overhead refused without it.
        monkeypatch.setenv("DDC_OVERVIEW", "wrist")
        a = build(top, arm_poses=taught)
        assert a.scan_pose == "scan" and a.skills.overhead is rig.cameras["wrist"]
        a = build(Rig("ros-readonly", rig.arm, dict(top.cameras), rig.world))
        assert a.scan_pose is None and a.skills.overhead is rig.cameras["wrist"]  # read-only: wrist where it stands
        monkeypatch.setenv("DDC_OVERVIEW", "overhead")
        with pytest.raises(SystemExit, match="via-wrist"):
            build(ros, arm_poses=taught)
    finally:
        for a in agents:
            a.namer.close()
        rig.close()


def test_preface_is_spoken_while_the_tools_run_and_before_the_reply(capsys):
    spoken, go = [], threading.Event()

    def speak(text):
        if text == "我先看一下。":
            go.wait(5)
        spoken.append(text)

    agent = FakeAgent(reply="看完了。")
    s = assistant.Session(agent, speak=speak)
    agent.during = lambda: (agent.on_preface("我先看一下。"), spoken.append("tool"), go.set())
    s.handle("桌上有什么")
    assert spoken == ["tool", "我先看一下。", "看完了。"]
