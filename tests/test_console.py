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


def serve(token=None, build=FakeAgent, backend="sim"):
    console = Console(build)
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


def test_failed_resume_is_reported():
    console, base = serve()
    req(base + "/api/estop", {})
    console.agent.skills.arm.stuck = True
    assert req(base + "/api/resume", {}) == {"ok": False}
    assert [e["kind"] for e in req(base + "/api/events?after=-1")][-2:] == ["estop", "resume_failed"]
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
