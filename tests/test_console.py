"""Console HTTP API against a fake agent (no sim, no network)."""

import json
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from types import SimpleNamespace

from ddc.console import Console, make_handler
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


def serve(token=None):
    console = Console(FakeAgent)
    threading.Thread(target=console.run, daemon=True).start()
    console.ready.wait(5)
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(console, token))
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


def test_mjpeg_stream_sends_the_current_frame():
    console, base = serve()
    console.frames["overhead"] = b"\xff\xd8fake-jpeg\xff\xd9"
    with urllib.request.urlopen(base + "/api/stream/overhead", timeout=5) as resp:
        assert resp.headers["Content-Type"].startswith("multipart/x-mixed-replace")
        head = resp.read(70)  # one part is ~72 bytes; the stream then waits for the next frame
    assert head.startswith(b"--frame\r\nContent-Type: image/jpeg") and b"fake-jpeg" in head
