"""Voice: command construction offline; a TTS -> ASR round trip only with DDC_LIVE=1 (network, keys)."""

import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import pytest

from ddc import voice


def test_record_command_per_platform(monkeypatch):
    monkeypatch.setattr(voice.platform, "system", lambda: "Linux")
    monkeypatch.setenv("DDC_AUDIO_IN", "plughw:1,0")
    cmd = voice.record_command()
    assert cmd[:2] == ["arecord", "-q"] and "plughw:1,0" in cmd and "16000" in cmd
    monkeypatch.setattr(voice.platform, "system", lambda: "Darwin")
    monkeypatch.delenv("DDC_AUDIO_IN")
    assert voice.record_command()[:1] == ["ffmpeg"] and ":0" in voice.record_command()
    assert voice.player_command()[-3:] == ["-f", "audiotoolbox", "-"]
    monkeypatch.setattr(voice.platform, "system", lambda: "Linux")
    monkeypatch.setenv("DDC_AUDIO_OUT", "plughw:1,0")
    assert voice.player_command() == ["aplay", "-q", "-D", "plughw:1,0", "-f", "S16_LE", "-r", "16000", "-c", "1", "-t", "raw"]


def test_missing_key_is_clear(monkeypatch):
    monkeypatch.delenv("VOLCENGINE_TTS_API_KEY", raising=False)
    monkeypatch.delenv("DDC_TTS_API_KEY", raising=False)
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="DDC_TTS_API_KEY"):
        next(voice.synthesize("你好"))


@pytest.mark.skipif(not os.environ.get("DDC_LIVE"), reason="network round trip; set DDC_LIVE=1 and keys")
def test_tts_asr_round_trip():
    pieces = list(voice.synthesize("帮我把螺丝刀递给我"))
    assert len(pieces) > 1  # streamed, not one blob
    assert "螺丝刀" in voice.transcribe(b"".join(pieces))
    assert list(voice.synthesize("帮我把螺丝刀递给我")) == [b"".join(pieces)]  # a repeat comes from the cache


def test_play_streams_pieces_and_ends_with_silence(monkeypatch, tmp_path):
    out = tmp_path / "played"
    monkeypatch.setattr(voice, "player_command", lambda: [sys.executable, "-c", f"import shutil,sys; shutil.copyfileobj(sys.stdin.buffer, open({str(out)!r}, 'wb'))"])
    voice.play(iter([b"\x01\x02" * 10, b"\x03\x04"]))
    assert out.read_bytes() == b"\x01\x02" * 10 + b"\x03\x04" + bytes(6400)  # Jieli: never close mid-sound
    out.unlink()
    voice.play(iter([]))
    assert not out.exists()  # no audio, no player: the card stays free


def test_speaker_plays_in_order_one_at_a_time_and_clears(monkeypatch, capsys):
    log, gate, busy = [], threading.Event(), []

    def synthesize(text):
        log.append(f"synth {text}")
        if text == "坏":
            raise RuntimeError("down")
        yield text.encode()

    def play(pieces):
        pieces = iter(pieces)
        first = next(pieces)  # the player starts with the first piece
        log.append(f"start {first.decode()}")
        if first == "一".encode():
            gate.wait(5)  # slow playback: what queues meanwhile is synthesised, not played
        log.append(f"end {(first + b''.join(pieces)).decode()}")

    monkeypatch.setattr(voice, "synthesize", synthesize)
    monkeypatch.setattr(voice, "play", play)
    monkeypatch.setattr(voice.platform, "system", lambda: "Linux")
    sp = voice.Speaker(busy.append)
    sp.say("一")
    assert wait_for(lambda: "start 一" in log)
    for t in ("二", "三", "四"):
        sp.say(t)
    assert wait_for(lambda: "synth 二三四" in log)  # synthesised while 一 plays, merged into one request
    assert "start 二三四" not in log  # never two at once
    sp.clear()  # 二三四 not started: dropped; 一 finishes
    sp.say("五")
    gate.set()
    assert wait_for(lambda: "end 五" in log and busy[-1] is False)
    assert [e for e in log if not e.startswith("synth")] == ["start 一", "end 一", "start 五", "end 五"]
    sp.say("坏")
    assert wait_for(lambda: "(tts failed: down)" in capsys.readouterr().out)  # no audio at all: the text still shows


def test_a_long_reply_is_one_request_ahead_merged_and_429_is_retried(monkeypatch):
    import io
    import urllib.error

    lock, live, peak, played, failed = threading.Lock(), [0], [0], [], set()

    def synthesize(text):
        with lock:
            live[0] += 1
            peak[0] = max(peak[0], live[0])
        try:
            time.sleep(0.02)
            if "句子3，" in text and text not in failed:
                failed.add(text)
                raise urllib.error.HTTPError("http://x", 429, "Too Many Requests", {"Retry-After": "0.05"}, io.BytesIO(b""))
            yield text.encode()
        finally:
            with lock:
                live[0] -= 1

    def play(pieces):
        played.append(b"".join(pieces).decode())
        time.sleep(0.05)  # playback is slower than synthesis

    monkeypatch.setattr(voice, "synthesize", synthesize)
    monkeypatch.setattr(voice, "play", play)
    sp = voice.Speaker()
    segs = [f"句子{i}，内容差不多十几个字。" for i in range(15)]
    for t in segs:
        sp.say(t)
    assert wait_for(lambda: "".join(played) == "".join(segs), 10)  # in order, the 429'd one included
    assert peak[0] <= 2 and played[0] == segs[0]  # never a burst; the first goes out alone
    assert len(played) < len(segs) and all(len(p) <= voice.Speaker.MERGE for p in played[1:])  # merged
    assert failed  # the 429 happened and was retried


def test_recording_failure_is_loud(monkeypatch):
    monkeypatch.setattr(voice, "record_command", lambda: ["false"])
    rec = voice.Recording()
    with pytest.raises(RuntimeError, match="no audio"):
        rec.stop()


COUNTER_MIC = "import sys,time\ni=0\nwhile 1: sys.stdout.buffer.write(bytes([i%256])*3200); sys.stdout.flush(); i+=1; time.sleep(0.1)"  # real time, chunk i = byte i


def wait_for(cond, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.02)
    return False


def counter_mic(monkeypatch):
    monkeypatch.setattr(voice, "record_command", lambda: [sys.executable, "-c", COUNTER_MIC])
    return voice.Mic()


def test_a_new_tap_gets_the_pre_roll_but_never_an_earlier_run(monkeypatch):
    mic = counter_mic(monkeypatch)
    a, b = [], []
    mic.tap(a.append)
    assert wait_for(lambda: len(a) >= 6)
    seen = len(a)
    mic.tap(b.append)
    assert wait_for(lambda: len(b) >= 6)
    vals = [c[0] for c in b]
    assert vals == list(range(vals[0], vals[0] + len(vals)))  # no gap, no repeat between pre-roll and live
    assert vals[0] in (seen - 3, seen - 2)  # ~0.3 s from before the press
    mic.untap(a.append), mic.untap(b.append)
    assert mic._p is None
    c = []
    mic.tap(c.append)  # a fresh recorder: no stale audio from the last press
    assert wait_for(lambda: c) and c[0][0] == 0
    mic.untap(c.append)


def test_uploader_sends_in_order_retries_and_follows_the_slice(monkeypatch):
    got = []

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            q = {k: v[0] for k, v in parse_qs(urlparse(self.path).query).items()}
            first = not got
            got.append((q, self.headers["Authorization"], body, first))
            self.send_response(503 if first else 200)  # the first try fails: same piece again
            self.end_headers()
            self.wfile.write(json.dumps({"slice": {"background": 0.2}}).encode())

    server = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(voice, "encode_ogg", lambda pcm: b"ogg" + pcm[:1])
    monkeypatch.setattr(voice.Uploader, "RETRY_S", 0.05)
    mic = counter_mic(monkeypatch)
    up = voice.Uploader(mic, f"http://127.0.0.1:{server.server_address[1]}/", "tok", slice_s=0.3)
    assert wait_for(lambda: len(got) >= 5)
    mic.untap(up._on_chunk)
    server.shutdown()
    assert got[0][0] == got[1][0] and got[0][3]  # retried, not skipped
    ok = [g for g in got if not g[3]]
    assert all(q["device"] == "DDC-S100P" and auth == "Bearer tok" and body.startswith(b"ogg") for q, auth, body, _ in ok)
    starts, ns = [int(q["start"]) for q, *_ in ok], [int(q["n"]) for q, *_ in ok]
    assert ns[0] == 4800 and ns[-1] == 3200  # 0.3 s, then the server's 0.2 s slice
    assert all(abs(starts[i + 1] - starts[i] - ns[i] / 16) <= 1 for i in range(len(ok) - 1))  # back to back
    assert abs(starts[0] - time.time() * 1000) < 10_000


def test_dead_upload_never_blocks_push_to_talk(monkeypatch):
    from tests.test_console import fake_voice

    asr = fake_voice(monkeypatch, "把红色胶带拿给我")
    monkeypatch.setattr(voice, "encode_ogg", lambda pcm: b"ogg")
    monkeypatch.setattr(voice.Uploader, "RETRY_S", 0.05)
    mic = voice.Mic()
    up = voice.Uploader(mic, "http://127.0.0.1:9", "tok", slice_s=0.1, maxsize=1)  # nothing listens there
    time.sleep(0.5)
    ptt = voice.PushToTalk(mic)
    time.sleep(0.2)
    t0 = time.monotonic()
    assert ptt.finish() == "把红色胶带拿给我" and time.monotonic() - t0 < 2
    assert asr.audio >= 3 * 3200  # the pre-roll went to the ASR too
    assert wait_for(lambda: up.dropped > 0)  # bounded backlog
    mic.untap(up._on_chunk)


def test_a_recorder_that_dies_under_a_tap_is_restarted(monkeypatch):
    monkeypatch.setattr(voice, "record_command", lambda: [sys.executable, "-c", "import sys; sys.stdout.buffer.write(bytes(6400))"])
    monkeypatch.setattr(voice.Mic, "RESTART_S", 0.05)
    mic, got = voice.Mic(), []
    mic.tap(got.append)
    assert wait_for(lambda: len(got) >= 6)  # three runs of two chunks
    mic.untap(got.append)


def test_upload_pieces_never_overlap(monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(voice.time, "time", lambda: clock[0])
    monkeypatch.setattr(voice.Uploader, "_send_loop", lambda self: None)  # keep the pieces here
    up = voice.Uploader(type("NoMic", (), {"tap": lambda self, fn: None})(), "http://127.0.0.1:9", "t", slice_s=100)
    chunk = bytes(3200)  # 100 ms
    for _ in range(5):  # real time
        clock[0] += 0.1
        up._on_chunk(chunk)
    clock[0] += 3  # the recorder stalled: a gap, then a burst of buffered audio
    for _ in range(30):
        up._on_chunk(chunk)
    up._cut()
    pieces = [up.pieces.get_nowait() for _ in range(up.pieces.qsize())]
    assert len(pieces) == 2
    (s0, n0, _), (s1, n1, _) = pieces
    assert n0 == 5 * 1600 and s1 >= s0 + n0 / 16 + 1000  # re-anchored after the gap, forward only


def test_no_audio_wins_over_the_asr_error(monkeypatch):
    class DeadASR:
        def __call__(self, rate):
            raise RuntimeError("asr: task-failed (empty audio)")

    monkeypatch.setattr(voice, "_asr_session", DeadASR())
    monkeypatch.setattr(voice, "record_command", lambda: [sys.executable, "-c", "import time; time.sleep(5)"])  # a mic that never sends
    monkeypatch.setattr(voice.PushToTalk, "TAIL_S", 0)
    ptt = voice.PushToTalk(voice.Mic())
    time.sleep(0.2)
    with pytest.raises(RuntimeError, match="no audio .*DDC_AUDIO_IN"):
        ptt.finish()


def test_hush_cuts_the_segment_being_heard_and_drops_the_rest(monkeypatch):
    """12-06: replies ran long and nothing could stop them; the page's 别说了 cuts playback now, then a short
    silence (the Jieli mic stays muted when playback stops on sound)."""
    import subprocess as sp
    import time as _t

    from ddc import voice

    def slow(text):
        for _ in range(50):
            _t.sleep(0.05)
            yield bytes(3200)

    monkeypatch.setattr(voice, "synthesize", slow)
    monkeypatch.setattr(voice, "_player", None)  # an earlier test's player
    ran = []
    monkeypatch.setattr(voice, "player_command", lambda: ["sh", "-c", "cat >/dev/null"])
    real_run = sp.run
    monkeypatch.setattr(voice.subprocess, "run", lambda cmd, **kw: (ran.append(kw.get("input")), real_run(cmd, **kw))[1])
    busy = []
    s = voice.Speaker(on_busy=busy.append)
    s.say("很长的一句")
    s.say("后面还有一句")
    deadline = _t.time() + 3
    while (voice._player is None or not s._playing) and _t.time() < deadline:
        _t.sleep(0.02)
    assert s.hush()
    deadline = _t.time() + 3
    while busy[-1:] != [False] and _t.time() < deadline:
        _t.sleep(0.02)
    assert busy[-1:] == [False] and ran and set(ran[0]) == {0}  # idle, the second sentence never played; silence after the cut


def _server_frame(mtype: int, event: int, payload: bytes, sid: str = "s") -> bytes:
    import struct
    return bytes([0x11, (mtype << 4) | 0x4, 0x10, 0]) + struct.pack(">iI", event, len(sid)) + sid.encode() + struct.pack(">I", len(payload)) + payload


def test_volc_frames_round_trip():
    f = voice._volc_frame(200, {"text": "你好"}, "abc")
    assert f[:4] == bytes([0x11, 0x14, 0x10, 0]) and voice._volc_parse(f) == (1, 200, '{"text": "你好"}'.encode())
    assert voice._volc_parse(_server_frame(0xB, 352, b"\x01\x02")) == (0xB, 352, b"\x01\x02")
    import struct
    assert voice._volc_parse(bytes([0x11, 0xF0, 0x10, 0]) + struct.pack(">II", 45000001, 3) + b"bad") == (0xF, 45000001, b"bad")


class _FakeVolc:
    """Answers StartConnection / StartSession, then two audio pieces and SessionFinished after FinishSession."""

    def __init__(self, dead=False):
        self.dead, self.sent, self.out, self.closed = dead, [], [], False

    def send(self, b):
        if self.dead:
            raise ConnectionError("closed by peer")
        ev = int.from_bytes(b[4:8], "big")
        self.sent.append(ev)
        if ev in (100, 200):
            n = int.from_bytes(b[8:12], "big")
            self.params = json.loads(b[16 + n:])["req_params"]
        self.out += {1: [_server_frame(9, 50, b"{}")], 100: [_server_frame(9, 150, b"{}")],
                     102: [_server_frame(0xB, 352, b"ab"), _server_frame(0xB, 352, b"cd"), _server_frame(9, 152, b"{}")]}.get(ev, [])

    def recv(self, timeout=None):
        return self.out.pop(0)

    def close(self):
        self.closed = True


def test_volc_keeps_one_connection_and_reconnects_once(monkeypatch):
    monkeypatch.setenv("VOLCENGINE_TTS_API_KEY", "k")
    monkeypatch.setenv("VOLCENGINE_TTS_SPEAKER_ID", "S_x")
    conns = []

    def connect():
        ws = _FakeVolc()
        ws.send(voice._volc_frame(1, {}))
        ws.recv()
        conns.append(ws)
        return ws

    monkeypatch.setattr(voice, "_volc_connect", connect)
    monkeypatch.setattr(voice, "_volc_ws", None)
    voice._cache.clear()
    assert list(voice.synthesize("一")) == [b"ab", b"cd"]
    assert list(voice.synthesize("二")) == [b"ab", b"cd"] and len(conns) == 1  # kept open: one connection, two sessions
    assert conns[0].sent == [1, 100, 200, 102, 100, 200, 102]
    assert conns[0].params["model"] == "seed-tts-2.0-omni" and conns[0].params["text"] == "二"
    assert conns[0].params["audio_params"]["speech_rate"] == 30 and "语速快一点" in conns[0].params["additions"]
    conns[0].dead = True  # the server dropped the idle connection
    assert list(voice.synthesize("三")) == [b"ab", b"cd"] and len(conns) == 2 and conns[0].closed
    g = voice.synthesize("四")
    assert next(g) == b"ab"
    g.close()  # abandoned mid-session: its leftover frames must not reach the next session
    assert conns[1].closed and voice._volc_ws is None
