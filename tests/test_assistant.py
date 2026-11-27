import json
import queue
import threading
import time
from types import SimpleNamespace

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
    args = ["--backend", backend, "--drawers", "--detector", "color"]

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


# -- Session: e-stop, resume, overhearing --------------------------------------------------------


class FakeArm:
    def __init__(self):
        self.halted = False
        self.stops = 0

    def stop(self):
        self.halted, self.stops = True, self.stops + 1

    def resume(self):
        self.halted = False


class FakeAgent:
    drawers = None

    def __init__(self, reply="好的。", during=None):
        self.skills = SimpleNamespace(arm=FakeArm())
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
