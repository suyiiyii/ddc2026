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


def test_missing_key_is_clear(monkeypatch):
    monkeypatch.delenv("DDC_TTS_API_KEY", raising=False)
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="DDC_TTS_API_KEY"):
        voice.synthesize("你好")


@pytest.mark.skipif(not os.environ.get("DDC_LIVE"), reason="network round trip; set DDC_LIVE=1 and keys")
def test_tts_asr_round_trip():
    import io
    import wave

    wav = voice.synthesize("帮我把螺丝刀递给我")
    pcm = wave.open(io.BytesIO(wav)).readframes(10**9)
    text = voice.transcribe(pcm)
    assert "螺丝刀" in text


def test_pad_silence_appends_zeros():
    import io
    import wave

    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(16000)
        w.writeframes(b"\x01\x02" * 1600)
    with wave.open(io.BytesIO(voice.pad_silence(buf.getvalue(), 0.2))) as r:
        assert (r.getframerate(), r.getnchannels(), r.getsampwidth()) == (16000, 1, 2)
        frames = r.readframes(r.getnframes())
    assert frames[:3200] == b"\x01\x02" * 1600 and frames[3200:] == bytes(6400)
    assert voice.pad_silence(b"not a wav") == b"not a wav"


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
