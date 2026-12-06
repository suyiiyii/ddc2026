"""Console HTTP API against a fake agent (no sim, no network)."""

import json
import logging
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from types import SimpleNamespace

from ddc import console as console_mod
from ddc.console import Console, console_token, make_handler
from ddc.world import WorldModel


class FakeArm:
    halted = False
    stuck = False  # resume fails, e.g. the arm does not re-enable

    def stop(self):
        self.halted = True

    def resume(self):
        self.halted = self.stuck
        return not self.halted

    def status(self):
        return {"arm_status": "EMERGENCY_STOP" if self.halted else "NORMAL"}

    def recover(self, name):
        self.recovered = name
        return True


class FakeAgent:
    def __init__(self):
        self.skills = SimpleNamespace(arm=FakeArm(), overhead=None, wrist=None)
        self.m = self.skills.arm
        self.world = WorldModel()
        self.on_tool = self.on_tool_start = self.on_think = None

    def handle(self, text):
        self.on_think("先看看")
        self.on_tool_start("look", {})
        self.on_tool("look", {}, {"ok": True})
        return f"收到：{text}"

    def _world_note(self):
        return ""


def serve(token=None, build=FakeAgent, backend="sim", tts=False):
    console = Console(build, tts=tts)
    threading.Thread(target=console.run, daemon=True).start()
    console.ready.wait(5)
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(console, token, backend))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return console, f"http://127.0.0.1:{server.server_address[1]}"


def req(url, data=None, token=None):
    r = urllib.request.Request(url, data=None if data is None else json.dumps(data).encode(), headers={"X-Token": token or ""}, method="GET" if data is None else "POST")
    with urllib.request.urlopen(r, timeout=5) as resp:
        return json.load(resp)


def test_say_runs_agent_and_streams_steps():
    console, base = serve()
    assert req(base + "/api/say", {"text": "桌上有什么"})["ok"]
    deadline = time.time() + 5
    while time.time() < deadline and not any(e["kind"] == "reply" for e in console.events):
        time.sleep(0.05)
    kinds = [e["kind"] for e in req(base + "/api/events?after=-1")]
    assert kinds == ["user", "think", "tool_start", "tool", "reply"]
    assert req(base + "/api/events?after=3")[0]["text"] == "收到：桌上有什么"


def test_estop_and_resume():
    console, base = serve()
    req(base + "/api/estop", {})
    assert req(base + "/api/state")["halted"] is True and req(base + "/api/state")["arm_status"] == "EMERGENCY_STOP"
    assert req(base + "/api/resume", {}) == {"ok": True}
    assert req(base + "/api/state")["halted"] is False and req(base + "/api/state")["arm_status"] == "NORMAL"


def test_ready_button_runs_recover_on_the_agent_thread():
    console, base = serve()
    assert req(base + "/api/ready", {}) == {"ok": True}
    wait_for(lambda: any(e["kind"] == "ready_pose" for e in req(base + "/api/events?after=-1")))
    assert console.agent.m.recovered == "ready"


def test_ready_button_is_refused_while_busy():
    console, base = serve()
    console.busy = True
    try:
        req(base + "/api/ready", {})
        raise AssertionError("expected 409")
    except urllib.error.HTTPError as e:
        assert e.code == 409
    console.busy = False


def test_failed_resume_is_reported():
    console, base = serve()
    req(base + "/api/estop", {})
    console.agent.skills.arm.stuck = True
    r = req(base + "/api/resume", {})
    assert r["ok"] is False and r["reason"]
    ev = req(base + "/api/events?after=-1")
    assert [e["kind"] for e in ev][-2:] == ["estop", "resume_failed"] and ev[-1]["reason"] == r["reason"]
    assert req(base + "/api/state")["halted"] is True


def test_token_required_when_set():
    _, base = serve(token="s3cret")
    try:
        req(base + "/api/state")
        raise AssertionError("expected 401")
    except urllib.error.HTTPError as e:
        assert e.code == 401
    assert req(base + "/api/state", token="s3cret")["ready"] is True


class RestartingCam:
    def read(self):
        raise TimeoutError  # the console keeps serving the last frame


def test_mjpeg_stream_sends_the_current_frame():
    def build():
        agent = FakeAgent()
        agent.skills.overhead = RestartingCam()
        return agent

    console, base = serve(build=build)
    console.frames["overhead"] = b"\xff\xd8fake-jpeg\xff\xd9"
    with urllib.request.urlopen(base + "/api/stream/overhead", timeout=5) as resp:
        assert resp.headers["Content-Type"].startswith("multipart/x-mixed-replace")
        head = resp.read(70)  # one part is ~72 bytes; the stream then waits for the next frame
    assert head.startswith(b"--frame\r\nContent-Type: image/jpeg") and b"fake-jpeg" in head
    try:
        urllib.request.urlopen(base + "/api/stream/wrist", timeout=5)  # no wrist camera: the page hides that view
        raise AssertionError("expected 404")
    except urllib.error.HTTPError as e:
        assert e.code == 404


def page_of(base):
    with urllib.request.urlopen(base + "/", timeout=5) as resp:
        return resp.read().decode()


def test_banner_and_title_follow_the_backend():
    sim = page_of(serve()[1])
    assert '<p class="banner sim">仿真 · MBA</p>' in sim and "<title>仿真 · MBA · " in sim
    ro = page_of(serve(backend="ros-readonly")[1])
    assert '<p class="banner real">真机 · S100P · 只读</p>' in ro and "<title>真机 · S100P · 只读 · " in ro
    assert '<p class="banner real live">真机 · S100P</p>' in page_of(serve(backend="real")[1])


def test_sim_and_real_tokens_are_separate(monkeypatch, caplog):
    for k in ("DDC_CONSOLE_TOKEN", "DDC_CONSOLE_TOKEN_SIM", "DDC_CONSOLE_TOKEN_REAL"):
        monkeypatch.delenv(k, raising=False)
    assert console_token("sim") is None
    monkeypatch.setenv("DDC_CONSOLE_TOKEN_SIM", "s")
    monkeypatch.setenv("DDC_CONSOLE_TOKEN_REAL", "r")
    assert (console_token("sim"), console_token("ros-readonly"), console_token("real")) == ("s", "r", "r")
    monkeypatch.delenv("DDC_CONSOLE_TOKEN_REAL")
    monkeypatch.setenv("DDC_CONSOLE_TOKEN", "old")
    with caplog.at_level(logging.WARNING, logger="ddc.console"):
        assert console_token("ros-readonly") == "old" and console_token("sim") == "s"
    assert [r.getMessage().split(":")[0] for r in caplog.records] == ["DDC_CONSOLE_TOKEN_REAL not set"]


class PausableCam:
    """Stands in for RosCamera: read() only works while subscribed."""

    def __init__(self):
        self.subscribed, self.reads = True, 0

    def pause(self):
        self.subscribed = False

    def resume(self):
        self.subscribed = True

    def read(self):
        assert self.subscribed, "read while unsubscribed"
        self.reads += 1
        return SimpleNamespace(rgb=__import__("numpy").zeros((4, 4, 3), "uint8"))


def wait_for(cond, timeout=3.0):
    deadline = time.time() + timeout
    while time.time() < deadline and not cond():
        time.sleep(0.02)
    return cond()


def test_ros_cameras_subscribe_only_while_watched_or_talking(monkeypatch):
    monkeypatch.setattr(console_mod, "IDLE_S", 0.3)
    cam = PausableCam()

    def build():
        agent = FakeAgent()
        agent.skills.overhead = agent.skills.wrist = cam  # ros-readonly: one camera serves both views
        return agent

    console, base = serve(build=build, backend="ros-readonly")
    assert wait_for(lambda: not cam.subscribed) and req(base + "/api/state")["cameras_paused"] is True  # nobody watching
    with urllib.request.urlopen(base + "/api/stream/overhead", timeout=5) as resp:
        assert wait_for(lambda: cam.subscribed) and resp.read(9) == b"--frame\r\n"  # a viewer brings the frames back
        time.sleep(0.5)
        assert cam.subscribed  # and keeps them past IDLE_S
    assert wait_for(lambda: console.viewers == 0)  # noticed on the next frame write
    assert wait_for(lambda: not cam.subscribed)
    reads = cam.reads
    assert req(base + "/api/say", {"text": "桌上有什么"})["ok"]  # an utterance resubscribes before the agent looks
    assert wait_for(lambda: any(e["kind"] == "reply" for e in console.events)) and cam.reads > reads
    assert wait_for(lambda: not cam.subscribed)
    assert req(base + "/api/hear", {"text": "焊锡丝快用完了"})["ok"]  # people talking (no wake word): cameras wake and stay
    assert wait_for(lambda: cam.subscribed)
    time.sleep(0.5)
    assert cam.subscribed
    console._talk -= console_mod.TALK_S
    assert wait_for(lambda: not cam.subscribed)


class SimCam:
    """Stands in for a sim camera: always readable, counts renders."""

    def __init__(self):
        self.reads = 0

    def read(self):
        self.reads += 1
        return SimpleNamespace(rgb=__import__("numpy").zeros((4, 4, 3), "uint8"))


def test_idle_renders_only_for_a_viewer_and_slows_the_fast_layer(monkeypatch):
    monkeypatch.setattr(console_mod, "IDLE_S", 0.3)
    monkeypatch.setattr(console_mod, "IDLE_FAST_S", 0.5)
    cam, steps = SimCam(), []

    def build():
        agent = FakeAgent()
        agent.skills.overhead = cam
        agent.fast = SimpleNamespace(maybe_step=lambda: steps.append(time.monotonic()))
        return agent

    console, base = serve(build=build)
    time.sleep(0.5)  # past IDLE_S with nobody watching
    reads, n = cam.reads, len(steps)
    time.sleep(1.2)
    assert cam.reads == reads  # no viewer: no idle renders
    assert 1 <= len(steps) - n <= 3  # every IDLE_FAST_S, not every 0.1 s tick
    with urllib.request.urlopen(base + "/api/stream/overhead", timeout=5) as resp:
        assert wait_for(lambda: cam.reads > reads + 2, timeout=1.0)  # a viewer gets fresh frames at once
        assert resp.read(9) == b"--frame\r\n"


class FakeASR:
    """Streaming ASR stand-in for ``voice._asr_session``: hears ``words`` as a partial on the first audio
    chunk and as the final sentence on finish-task."""

    def __init__(self, words):
        self.words, self.out, self.audio = words, __import__("queue").Queue(), 0

    def __call__(self, rate):
        self.out, self.started = __import__("queue").Queue(), False  # a fresh session
        return self, "task"

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.out.put(None)

    def _say(self, end):
        self.out.put(json.dumps({"header": {"event": "result-generated"}, "payload": {"output": {"sentence": {"text": self.words, "sentence_end": end}}}}))

    def send(self, data):
        if isinstance(data, bytes):
            if not self.started:
                self.started = True
                self._say(False)
            self.audio += len(data)
        else:  # finish-task
            self._say(True)
            self.out.put(json.dumps({"header": {"event": "task-finished"}}))

    def __iter__(self):
        return iter(self.out.get, None)


def fake_voice(monkeypatch, words):
    import sys

    from ddc import voice

    asr = FakeASR(words)
    monkeypatch.setattr(voice, "_asr_session", asr)
    monkeypatch.setattr(voice, "record_command", lambda: [sys.executable, "-c", "import sys,time\nwhile 1: sys.stdout.buffer.write(bytes(3200)); sys.stdout.flush(); time.sleep(0.05)"])
    monkeypatch.setattr(voice.PushToTalk, "TAIL_S", 0)
    return asr


def test_push_to_talk_goes_to_the_agent_and_the_reply_is_spoken(monkeypatch):
    asr = fake_voice(monkeypatch, "桌上有什么")
    spoken = []
    fake_tts(monkeypatch, lambda text: spoken.append(text))
    console = Console(FakeAgent, tts=True)
    threading.Thread(target=console.run, daemon=True).start()
    console.ready.wait(5)
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(console, None))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    assert req(base + "/api/state")["tts"] is True
    assert req(base + "/api/ptt/start", {})["ok"]
    assert wait_for(lambda: req(base + "/api/state")["listening"] == "桌上有什么")  # the page shows the running transcript
    assert req(base + "/api/ptt/stop", {}) == {"ok": True, "text": "桌上有什么"}
    assert asr.audio > 0 and console.mic._p is None  # the recorder stops with the last tap
    assert wait_for(lambda: spoken == ["收到：桌上有什么"])
    assert [e["text"] for e in console.events if e["kind"] == "user"] == ["桌上有什么"]
    assert req(base + "/api/tts", {"on": False})["tts"] is False  # page toggle: typed text now gets no voice
    req(base + "/api/say", {"text": "再说一次"})
    assert wait_for(lambda: sum(e["kind"] == "reply" for e in console.events) == 2) and spoken == ["收到：桌上有什么"]


def test_stop_word_halts_the_arm_while_the_button_is_held(monkeypatch):
    fake_voice(monkeypatch, "停停停")
    go = threading.Event()

    class SlowAgent(FakeAgent):
        def handle(self, text):
            go.wait(5)
            return "好了"

    console, base = serve(build=SlowAgent)
    req(base + "/api/say", {"text": "把红色胶带拿给我"})
    assert wait_for(lambda: console.busy)
    req(base + "/api/ptt/start", {})
    assert wait_for(lambda: console.agent.m.halted)  # before the release
    assert req(base + "/api/ptt/stop", {}) == {"ok": True, "text": "停停停"}
    assert [e["kind"] for e in console.events].count("estop") == 1 and console.inbox.empty()
    go.set()


def test_a_press_never_released_ends_without_acting(monkeypatch):
    fake_voice(monkeypatch, "把红色胶带拿给我")
    monkeypatch.setattr(console_mod, "MAX_PTT_S", 0.3)
    console, base = serve()
    assert req(base + "/api/ptt/start", {})["ok"]  # ...and the tab closes
    assert wait_for(lambda: any(e["kind"] == "ptt_expired" for e in console.events))
    assert console.ptt is None and console.mic._p is None  # card released, ASR stream ended
    assert not any(e["kind"] == "user" for e in console.events)  # nobody watching: not handed to the agent
    monkeypatch.setattr(console_mod, "MAX_PTT_S", 30)
    assert req(base + "/api/ptt/start", {})["ok"]  # the next press works
    time.sleep(0.3)
    r = req(base + "/api/ptt/stop", {})
    assert r["ok"], r


def test_a_failed_start_says_why_and_leaves_nothing_behind(monkeypatch):
    from ddc import voice

    fake_voice(monkeypatch, "你好")
    monkeypatch.setattr(voice, "record_command", lambda: ["/nonexistent/arecord"])
    console, base = serve()
    threads = threading.active_count()
    try:
        req(base + "/api/ptt/start", {})
        assert False, "expected 409"
    except urllib.error.HTTPError as e:
        assert e.code == 409 and "录音启动失败" in json.load(e)["error"]
    assert console.ptt is None and console.mic._taps == [] and console.mic._p is None
    assert threading.active_count() <= threads  # no ASR thread or socket left


def test_no_press_while_speaking(monkeypatch):
    fake_voice(monkeypatch, "你好")
    console, base = serve()
    console.speaking = True
    try:
        req(base + "/api/ptt/start", {})
        assert False, "expected 409"
    except urllib.error.HTTPError as e:
        assert "正在播报" in json.load(e)["error"]


def fake_tts(monkeypatch, on_play):
    """voice.synthesize yields the text's bytes; voice.play calls ``on_play(text)``."""
    from ddc import voice

    monkeypatch.setattr(voice, "synthesize", lambda text: iter([text.encode()]))
    monkeypatch.setattr(voice, "play", lambda pieces: on_play(b"".join(pieces).decode()))


def test_preface_is_spoken_at_once_and_the_reply_after_it(monkeypatch):
    log, go = [], threading.Event()

    class PrefaceAgent(FakeAgent):
        def handle(self, text):
            self.on_preface("好的，我把红胶带拿给你。")
            log.append(("tool", time.monotonic()))  # the tool starts while the preface is still being spoken
            return "给你了。"

    def speak(text):
        log.append((f"start {text}", time.monotonic(), console.mic.muted.is_set()))
        if text.startswith("好的"):
            go.wait(5)  # slow TTS: must not hold the arm
        log.append((f"end {text}", time.monotonic()))

    fake_tts(monkeypatch, speak)
    console = Console(PrefaceAgent, tts=True)
    threading.Thread(target=console.run, daemon=True).start()
    console.ready.wait(5)
    console.inbox.put("把红色胶带拿给我")
    assert wait_for(lambda: any(e[0] == "tool" for e in log))
    assert wait_for(lambda: any(e["kind"] == "reply" for e in console.events))  # the agent is not held by the voice
    time.sleep(0.2)
    assert not any(e[0].startswith("start 给你") for e in log)  # the reply waits for the preface
    go.set()
    assert wait_for(lambda: any(e[0] == "end 给你了。" for e in log))
    steps = [e[0] for e in log]
    assert [e for e in steps if e != "tool"] == ["start 好的，我把红胶带拿给你。", "end 好的，我把红胶带拿给你。", "start 给你了。", "end 给你了。"]
    assert steps.index("tool") < steps.index("end 好的，我把红胶带拿给你。")  # the tool did not wait for the voice
    assert all(e[2] for e in log if e[0].startswith("start"))  # mic muted while either plays
    assert [e["kind"] for e in console.events if e["kind"] in ("preface", "reply")] == ["preface", "reply"]
    console.tts, log[:] = False, []
    console.inbox.put("再来")
    assert wait_for(lambda: sum(e["kind"] == "preface" for e in console.events) == 2 and sum(e["kind"] == "reply" for e in console.events) == 2)
    assert [e[0] for e in log] == ["tool"]  # toggle off: text only


def test_a_new_utterance_or_the_estop_drops_unspoken_segments(monkeypatch):
    played, go = [], threading.Event()

    def play(text):
        played.append(text)
        if text == "一":
            go.wait(5)

    fake_tts(monkeypatch, play)
    console, base = serve(tts=True)
    for t in ("一", "二", "三"):
        console.on_speech_chunk(t)
    assert wait_for(lambda: played == ["一"] and console.speaking and console.mic.muted.is_set())
    req(base + "/api/estop", {})
    console.on_speech_chunk("四")
    go.set()
    assert wait_for(lambda: played == ["一", "四"] and not console.speaking and not console.mic.muted.is_set())
    go.clear()
    console.on_speech_chunk("一")
    console.on_speech_chunk("五")
    assert wait_for(lambda: played[-1] == "一")
    req(base + "/api/say", {"text": "再来"})  # a new utterance: 五 is stale; its reply is spoken
    go.set()
    assert wait_for(lambda: played == ["一", "四", "一", "收到：再来"])


def test_sdk_engine_speaks_itself_takes_a_sentence_mid_run_and_halts_on_estop(monkeypatch):
    monkeypatch.setenv("DDC_AGENT_ENGINE", "sdk")
    played, go, calls = [], threading.Event(), []

    class Sdk:
        def interject(self, text):
            calls.append(("interject", text))
            return True

        def halt(self):
            calls.append(("halt",))

    class SdkAgent(FakeAgent):
        sdk = Sdk()

        def handle(self, text):
            self.on_speech_chunk("好，")
            self.on_preface("好，我看看。")
            go.wait(5)
            self.on_speech_chunk("看完了。")
            return "看完了。"

    fake_tts(monkeypatch, played.append)
    console, base = serve(build=SdkAgent, tts=True)
    req(base + "/api/say", {"text": "看看"})
    assert wait_for(lambda: console.busy and played == ["好，"])
    assert req(base + "/api/say", {"text": "换个地方"})["ok"] and calls == [("interject", "换个地方")]
    req(base + "/api/estop", {})
    assert calls[-1] == ("halt",)
    go.set()
    assert wait_for(lambda: any(e["kind"] == "reply" for e in console.events))
    time.sleep(0.2)
    assert played == ["好，", "看完了。"]  # the engine spoke the reply; the console does not say it again
    assert [e["text"] for e in console.events if e["kind"] == "preface"] == ["好，我看看。"]


def test_the_native_reply_is_spoken_without_its_detail_or_numbers(monkeypatch):
    class DetailAgent(FakeAgent):
        def handle(self, text):
            return "剪刀 B 在你右手边，位置 (0.31, 0.12) 米。\n详情：B 剪刀 (0.31, 0.12) 米"

    said = []
    fake_tts(monkeypatch, said.append)
    console = Console(DetailAgent, tts=True)
    threading.Thread(target=console.run, daemon=True).start()
    console.ready.wait(5)
    console.inbox.put("剪刀在哪")
    assert wait_for(lambda: said == ["剪刀在你右手边。"])
    assert [e["text"] for e in console.events if e["kind"] == "reply"] == ["剪刀 B 在你右手边，位置 (0.31, 0.12) 米。\n详情：B 剪刀 (0.31, 0.12) 米"]


def test_wake_word_spellings():
    from ddc import voice

    for text in ["小B，帮我们准备一下", "小 b 过来", "小臂，拿镊子", "小比你好", "晓B帮个忙", "那个小笔"]:
        assert voice.woke(text), text
    for text in ["明天要把这块板子焊好", "B 端口接好了", "小心烫"]:
        assert not voice.woke(text), text


def test_heard_sentences_wait_for_the_wake_word_then_go_with_the_conversation():
    console, base = serve()
    assert req(base + "/api/hear", {"text": "明天要把这块板子焊好", "who": "A"}) == {"ok": True, "woke": False}
    req(base + "/api/hear", {"text": "排针还没焊", "who": "B"})
    time.sleep(0.2)
    assert not any(e["kind"] == "user" for e in console.events)  # chatter alone runs nothing
    assert req(base + "/api/hear", {"text": "小B，帮我们准备一下", "who": "B"})["woke"]
    assert wait_for(lambda: any(e["kind"] == "reply" for e in console.events))
    said = next(e["text"] for e in console.events if e["kind"] == "user")
    assert said.startswith(console_mod.HEARD_HEAD) and said.index("板子焊好") < said.index("排针") < said.index("小B")
    req(base + "/api/hear", {"text": "小臂，再看一眼"})
    assert wait_for(lambda: sum(e["kind"] == "reply" for e in console.events) == 2)
    said = [e["text"] for e in console.events if e["kind"] == "user"][1]
    assert "小臂，再看一眼" in said and "板子" not in said  # the next round gets only what is new
    assert [e["woke"] for e in console.events if e["kind"] == "heard"] == [False, False, True, True]


def test_heard_while_busy_joins_the_run_a_stop_word_halts_and_our_own_voice_is_not_heard(monkeypatch):
    monkeypatch.setenv("DDC_AGENT_ENGINE", "sdk")
    go, calls = threading.Event(), []

    class Sdk:
        def interject(self, text):
            calls.append(text)
            return True

        def halt(self):
            calls.append("halt")

    class SdkAgent(FakeAgent):
        sdk = Sdk()

        def handle(self, text):
            go.wait(5)
            return "好了"

    console, base = serve(build=SdkAgent)
    req(base + "/api/hear", {"text": "小B，准备焊板子"})
    assert wait_for(lambda: console.busy)
    req(base + "/api/hear", {"text": "焊接明天再说吧"})
    assert req(base + "/api/hear", {"text": "小B，不对，先理线"})["joined"]
    assert "焊接明天再说吧" in calls[0] and "先理线" in calls[0] and "准备焊板子" not in calls[0]
    console.speaking = True
    assert req(base + "/api/hear", {"text": "小B，这是我自己说的"})["speaking"]
    console.speaking = False
    assert req(base + "/api/hear", {"text": "停一下"}) == {"ok": True, "woke": False}
    assert console.agent.m.halted and calls[-1] == "halt"
    go.set()
    assert "这是我自己说的" not in json.dumps(list(console.heard), ensure_ascii=False)


class ListeningASR:
    """Continuous ASR stand-in: on the first audio of a session, hears each of ``sentences`` as a finished sentence."""

    def __init__(self, sentences):
        self.sentences, self.sessions = sentences, 0

    def __call__(self, rate):
        self.sessions += 1
        self.out, self.started = __import__("queue").Queue(), False
        return self, "task"

    def send(self, data):
        if isinstance(data, bytes) and not self.started:
            self.started = True
            for s in self.sentences:
                self.out.put(json.dumps({"header": {"event": "result-generated"}, "payload": {"output": {"sentence": {"text": s, "sentence_end": True}}}}))

    def close(self):
        self.out.put(None)

    def __iter__(self):
        return iter(self.out.get, None)


def test_listening_feeds_the_mic_s_sentences_down_the_same_path(monkeypatch):
    fake_voice(monkeypatch, "")  # the recorder
    from ddc import voice

    monkeypatch.setattr(voice, "_asr_session", ListeningASR(["明天焊板子", "小B，准备一下"]))
    console, base = serve()
    assert req(base + "/api/listen", {"on": True})["listen"] and req(base + "/api/state")["listen"]
    assert wait_for(lambda: any(e["kind"] == "reply" for e in console.events))
    said = next(e["text"] for e in console.events if e["kind"] == "user")
    assert "有人：明天焊板子" in said and said.endswith("有人：小B，准备一下")
    li = console.listener
    assert req(base + "/api/listen", {"on": False})["listen"] is False
    assert wait_for(lambda: console.mic._p is None)  # the recorder stops with the listener's tap
    n = len(console.heard)
    li.on_sentence("a sentence the closed session still finished")  # 旁听 off: not heard
    assert len(console.heard) == n


def test_script_lines_and_the_demo_script_parse():
    from pathlib import Path

    from ddc import script

    assert script.parse("# 注释\n0 A：明天焊板子\n\n2.5 B: 小B，帮个忙  # 叫它\n3 没人说是谁") == [
        (0.0, "A", "明天焊板子"), (2.5, "B", "小B，帮个忙"), (3.0, "", "没人说是谁")]
    assert sum(1 for *_, text in script.parse(Path("docs/demo-script-solder.txt").read_text(encoding="utf-8")) if text.startswith("小B")) == 2


def test_resume_says_why_while_initialising():
    console = Console(FakeAgent, tts=False)  # worker not started: no agent yet
    r = console.resume()
    assert r["ok"] is False and "初始化" in r["reason"]
    assert console.events[-1]["kind"] == "resume_failed" and console.events[-1]["reason"] == r["reason"]


def test_resume_carries_the_manipulators_reason():
    console, base = serve()
    console.agent.m.resume_reason = "机械臂在示教模式（ctrl_mode=2），请在臂上按示教键退出后再点恢复"
    console.agent.skills.arm.stuck = True
    r = req(base + "/api/resume", {})
    assert r == {"ok": False, "reason": console.agent.m.resume_reason}


def test_the_name_mid_sentence_primes_a_look_and_the_woken_sentence_gets_an_ack(monkeypatch):
    """12-06 latency: "小臂" in a partial transcript makes the agent look while the sentence goes on (once per
    sentence), and the woken sentence is acknowledged at once, before the model's first words."""
    primed = []

    class Priming(FakeAgent):
        def prime(self):
            primed.append(time.monotonic())

    console, base = serve(build=Priming)
    said = []
    console.speaker = SimpleNamespace(clear=lambda: None, say=said.append)
    console.tts = True
    console._heard("小臂，帮")
    console._heard("小臂，帮我把")  # the same sentence's next partial: no second look
    assert wait_for(lambda: len(primed) == 1) and any(e["kind"] == "waking" for e in console.events)
    req(base + "/api/hear", {"text": "小臂，帮我把剪刀拿过来"})
    assert wait_for(lambda: any(e["kind"] == "reply" for e in console.events))
    assert said and said[0] == console_mod.WAKE_ACK
    console._heard("小臂再来")  # a new sentence primes again
    assert wait_for(lambda: len(primed) == 2)


def test_partials_from_another_mic_cut_our_speech_on_a_hush_word():
    """12-07: the worn mic on the X5 still hears while the board speaks; 别说了 there stops the speech."""
    console, base = serve()
    cut = []
    console.speaker = SimpleNamespace(clear=lambda: None, say=lambda t: None, hush=lambda: cut.append(1) or True)
    console.speaking = True
    assert req(base + "/api/partial", {"text": "小臂别说了"}) == {"ok": True, "hushed": True} and cut
    console.speaking = False
    assert req(base + "/api/partial", {"text": "别说了"}) == {"ok": True, "hushed": False}


def test_depth_jpeg_colours_near_far_and_marks_missing_black():
    """12-07: the page shows the wrist depth beside the colour frame."""
    import cv2
    import numpy as np

    from ddc.console import depth_jpeg

    d = np.zeros((40, 60), "float32")
    d[:, 20:40], d[:, 40:] = 0.2, 0.7
    img = cv2.imdecode(np.frombuffer(depth_jpeg(d), "uint8"), cv2.IMREAD_COLOR)
    assert img.shape[:2] == (40, 60) and img[20, 5].max() < 30  # no reading: black
    assert not np.array_equal(img[20, 30], img[20, 50])  # near and far differ


def test_clear_context_forgets_the_conversation_but_not_the_arm():
    """12-07 owner: 「网页上点个按钮，把当前的上下文都清理掉」."""
    events = []
    console, base = serve()
    a = console.agent
    a._history, a.log, a._failed_where, a._primed_at = [{"role": "user", "content": "x"}], ["e"], {"p"}, 1.0
    a.fast, a.runlog = None, SimpleNamespace(event=lambda k, **kw: events.append(k))
    console.heard.append([0, "我", "焊锡放左边", False])
    console.frames["detect"] = b"jpg"
    console.busy = True
    assert req(base + "/api/clear", {})["ok"] is False and a._history  # refused mid-sentence
    console.busy = False
    assert req(base + "/api/clear", {}) == {"ok": True}
    assert a._history == [] and a.log == [] and not console.heard and "detect" not in console.frames
    assert a.world.names_before is None and events == ["context_cleared"] and not a.m.halted
