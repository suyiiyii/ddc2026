"""Speech in and out for the assistant (Alibaba Bailian / DashScope).

ASR: qwen-audio-3.1-asr-flash-streaming over WebSocket (same as alldayrec); ~1.6 s from end of
audio to final text for a 4 s command. TTS: qwen-audio-3.1-tts-flash over HTTP, ~0.8 s for a short
reply. ``Listener`` streams the mic continuously (the server splits sentences); push-to-talk is the
fallback for a noisy hall: Enter to start, Enter to stop.

Env: DASHSCOPE_API_KEY (ASR), DDC_TTS_API_KEY (falls back to DASHSCOPE_API_KEY),
DDC_AUDIO_IN / DDC_AUDIO_OUT (ALSA device, e.g. plughw:1,0 for the USB card; `arecord -l`).
"""

from __future__ import annotations

import functools
import io
import json
import os
import platform
import queue
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.request
import uuid
import wave

ASR_MODEL = "qwen-audio-3.1-asr-flash-streaming"
ASR_URL = "wss://dashscope.aliyuncs.com/api-ws/v1/inference"
TTS_MODEL = "qwen-audio-3.1-tts-flash"
TTS_URL = "https://dashscope.aliyuncs.com/api/v1/services/audio/tts/SpeechSynthesizer"
TTS_VOICE = os.environ.get("DDC_TTS_VOICE", "longanhuan_v3.1")
RATE = 16000


def _key(*names: str) -> str:
    for n in names:
        if os.environ.get(n):
            return os.environ[n]
    raise RuntimeError(f"set {names[0]}")


def _asr_session(rate: int):
    """Open a streaming ASR task; returns (ws, task_id) once the server has started it."""
    from websockets.sync.client import connect

    task = uuid.uuid4().hex
    ws = connect(ASR_URL, additional_headers={"Authorization": f"Bearer {_key('DASHSCOPE_API_KEY')}"}, max_size=None, compression=None)
    ws.send(json.dumps({"header": {"action": "run-task", "task_id": task, "streaming": "duplex"}, "payload": {
        "task_group": "audio", "task": "asr", "function": "recognition", "model": ASR_MODEL,
        "parameters": {"format": "pcm", "sample_rate": rate, "language_hints": ["zh", "en"]}, "input": {}}}))
    started = json.loads(ws.recv())
    if started["header"]["event"] != "task-started":
        ws.close()
        raise RuntimeError(f"asr: {started['header'].get('error_message')}")
    return ws, task


def transcribe(pcm: bytes, rate: int = RATE) -> str:
    """16-bit mono PCM -> text (final sentences joined)."""
    texts = []
    ws, task = _asr_session(rate)
    with ws:
        for k in range(0, len(pcm), 6400):
            ws.send(pcm[k : k + 6400])
        ws.send(json.dumps({"header": {"action": "finish-task", "task_id": task, "streaming": "duplex"}, "payload": {"input": {}}}))
        for raw in ws:
            m = json.loads(raw)
            ev = m["header"]["event"]
            if ev == "task-failed":
                raise RuntimeError(f"asr: {m['header'].get('error_message')}")
            if ev == "task-finished":
                break
            s = m.get("payload", {}).get("output", {}).get("sentence") or {}
            if s.get("sentence_end") and s.get("text"):
                texts.append(s["text"])
    return "".join(texts).strip()


@functools.lru_cache(maxsize=32)  # acks like "好，我找一下" repeat: synthesize once
def synthesize(text: str) -> bytes:
    """Text -> WAV bytes (16 kHz mono)."""
    body = {"model": TTS_MODEL, "input": {"text": text, "voice": TTS_VOICE, "format": "wav", "sample_rate": RATE}}
    req = urllib.request.Request(TTS_URL, data=json.dumps(body).encode(), headers={
        "Authorization": f"Bearer {_key('DDC_TTS_API_KEY', 'DASHSCOPE_API_KEY')}", "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=20) as r:
        url = json.load(r)["output"]["audio"]["url"]
    with urllib.request.urlopen(url, timeout=20) as r:
        return r.read()


def pad_silence(wav: bytes, secs: float = 0.2) -> bytes:
    """Append ``secs`` of silence to a PCM wav; returns the input unchanged if it is not one.

    The Jieli USB speakerphone (4c4a:4155) mutes its mic while it plays sound and stays muted if the
    playback stream closes mid-sound, which would deafen the always-on listener after we speak.
    """
    try:
        with wave.open(io.BytesIO(wav)) as r:
            p, frames = r.getparams(), r.readframes(r.getnframes())
        out = io.BytesIO()
        with wave.open(out, "wb") as w:
            w.setparams(p)
            w.writeframes(frames + bytes(int(p.framerate * secs) * p.sampwidth * p.nchannels))
        return out.getvalue()
    except (wave.Error, EOFError):
        return wav


def play(wav: bytes) -> None:
    with tempfile.NamedTemporaryFile(suffix=".wav") as f:
        f.write(pad_silence(wav))
        f.flush()
        if platform.system() == "Darwin":
            cmd = ["afplay", f.name]
        else:
            cmd = ["aplay", "-q"] + (["-D", os.environ["DDC_AUDIO_OUT"]] if os.environ.get("DDC_AUDIO_OUT") else []) + [f.name]
        subprocess.run(cmd, check=False)


def speak(text: str) -> None:
    """Best effort: cloud TTS, else macOS `say`, else print only."""
    try:
        play(synthesize(text))
    except Exception as e:  # noqa: BLE001 - never let speech break the assistant
        if platform.system() == "Darwin" and shutil.which("say"):
            subprocess.run(["say", "-v", "Tingting", text], check=False)
        else:
            print(f"(tts failed: {e})")


def record_command() -> list[str]:
    """Command that writes 16 kHz s16le mono PCM to stdout until terminated."""
    dev = os.environ.get("DDC_AUDIO_IN")
    if platform.system() == "Darwin":
        return ["ffmpeg", "-loglevel", "quiet", "-f", "avfoundation", "-i", f":{dev or 0}", "-ac", "1", "-ar", str(RATE), "-f", "s16le", "-"]
    return ["arecord", "-q", *(["-D", dev] if dev else []), "-f", "S16_LE", "-r", str(RATE), "-c", "1", "-t", "raw"]


class Recording:
    def __init__(self):
        self._cmd = record_command()
        self._p = subprocess.Popen(self._cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self._buf = bytearray()
        self._th = threading.Thread(target=self._pump, daemon=True)
        self._th.start()

    def _pump(self) -> None:
        while chunk := self._p.stdout.read(3200):
            self._buf += chunk

    def stop(self) -> bytes:
        self._p.terminate()
        self._p.wait(timeout=3)
        self._th.join(timeout=3)
        if not self._buf:
            raise RuntimeError(f"no audio from {self._cmd[0]}: microphone present and permitted? DDC_AUDIO_IN? (`arecord -l`)")
        return bytes(self._buf)


def listen_push_to_talk() -> str:
    input("[回车开始说话] ")
    rec = Recording()
    input("[说完按回车] ")
    pcm = rec.stop()
    if len(pcm) < RATE * 2 * 0.3:  # under 0.3 s: nothing said
        return ""
    text = transcribe(pcm)
    print(f"(听到: {text})")
    return text


class Listener:
    """Continuous mic -> streaming ASR, reconnecting on errors.

    Finished sentences go to ``sentences`` as (monotonic time, text); ``on_partial(text)`` sees every
    interim result too, so a shouted "停" acts before the sentence ends. While ``muted`` is set (we
    are speaking) silence is streamed instead, so our own voice never becomes a command.
    """

    def __init__(self, on_partial=None, rate: int = RATE):
        self.sentences: queue.Queue = queue.Queue()
        self.on_partial = on_partial
        self.muted = threading.Event()
        self.rate = rate
        self._closed = threading.Event()
        threading.Thread(target=self._run, daemon=True).start()

    def close(self) -> None:
        self._closed.set()

    def _run(self) -> None:
        while not self._closed.is_set():
            try:
                self._session()
            except Exception as e:  # noqa: BLE001 - network or mic hiccup: say so and reconnect
                print(f"(收音中断，2 秒后重连: {type(e).__name__}: {e})", flush=True)
                time.sleep(2)

    def _session(self) -> None:
        cmd = record_command()
        mic = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        ws, task = _asr_session(self.rate)
        got_audio = threading.Event()

        def pump():
            try:
                while not self._closed.is_set() and (chunk := mic.stdout.read(3200)):
                    got_audio.set()
                    ws.send(bytes(len(chunk)) if self.muted.is_set() else chunk)
            finally:
                ws.close()  # ends the receive loop below

        th = threading.Thread(target=pump, daemon=True)
        th.start()
        try:
            for raw in ws:
                self.on_message(json.loads(raw))
        finally:
            mic.terminate()
            th.join(timeout=2)
        if not got_audio.is_set():
            raise RuntimeError(f"no audio from {cmd[0]}: microphone present and permitted? DDC_AUDIO_IN? (`arecord -l`)")

    def on_message(self, m: dict) -> None:
        ev = m["header"]["event"]
        if ev == "task-failed":
            raise RuntimeError(f"asr: {m['header'].get('error_message')}")
        s = m.get("payload", {}).get("output", {}).get("sentence") or {}
        text = (s.get("text") or "").strip()
        if not text or self.muted.is_set():
            return
        if self.on_partial:
            self.on_partial(text)
        if s.get("sentence_end"):
            self.sentences.put((time.monotonic(), text))


class Mic:
    """The one reader of DDC_AUDIO_IN: every consumer taps its 100 ms PCM chunks, so the push-to-talk ASR and a
    later always-on upload share one recorder (ALSA lets only one process open the USB card). The recorder runs
    only while someone taps. While ``muted`` is set (we are speaking) taps get silence: the Jieli card hears the
    speaker, and our own voice must never become a command.
    """

    def __init__(self):
        self.muted = threading.Event()
        self._taps: list = []
        self._lock = threading.Lock()
        self._p: subprocess.Popen | None = None

    def tap(self, fn) -> None:
        with self._lock:
            self._taps.append(fn)
            if self._p is None:
                self._p = subprocess.Popen(record_command(), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
                threading.Thread(target=self._pump, args=(self._p,), daemon=True).start()

    def untap(self, fn) -> None:
        with self._lock:
            self._taps.remove(fn)
            if not self._taps and self._p is not None:
                self._p.terminate()
                self._p = None

    def _pump(self, p: subprocess.Popen) -> None:
        while (chunk := p.stdout.read(3200)) and p is self._p:
            if self.muted.is_set():
                chunk = bytes(len(chunk))
            for fn in list(self._taps):
                fn(chunk)
        p.wait()


class PushToTalk:
    """One press of the talk button: taps ``mic`` into a streaming ASR session from construction until
    ``finish()``, which returns the recognised text. ``on_partial(text)`` sees the running transcript, so a
    "停" acts before the button is released. Audio that arrives while the session connects is queued, not lost.
    """

    TAIL_S = 0.2  # people let go on their last syllable

    def __init__(self, mic: Mic, on_partial=None):
        self.partial = ""
        self._mic, self._on_partial = mic, on_partial
        self._q: queue.Queue = queue.Queue()
        self._feed = self._q.put
        self._texts: list[str] = []
        self._bytes = 0
        self._error: Exception | None = None
        self._th = threading.Thread(target=self._run, daemon=True)
        self._th.start()
        mic.tap(self._feed)

    def _run(self) -> None:
        try:
            ws, task = _asr_session(RATE)
            with ws:
                rx = threading.Thread(target=self._receive, args=(ws,), daemon=True)
                rx.start()
                while (chunk := self._q.get()) is not None:
                    self._bytes += len(chunk)
                    ws.send(chunk)
                ws.send(json.dumps({"header": {"action": "finish-task", "task_id": task, "streaming": "duplex"}, "payload": {"input": {}}}))
                rx.join(timeout=10)
        except Exception as e:  # noqa: BLE001 - reported by finish()
            self._error = e

    def _receive(self, ws) -> None:
        try:
            for raw in ws:
                m = json.loads(raw)
                ev = m["header"]["event"]
                if ev == "task-failed":
                    raise RuntimeError(f"asr: {m['header'].get('error_message')}")
                if ev == "task-finished":
                    return
                s = m.get("payload", {}).get("output", {}).get("sentence") or {}
                text = (s.get("text") or "").strip()
                if s.get("sentence_end") and text:
                    self._texts.append(text)
                    text = ""
                self.partial = "".join(self._texts) + text
                if self._on_partial and self.partial:
                    self._on_partial(self.partial)
        except Exception as e:  # noqa: BLE001 - reported by finish()
            self._error = e

    def finish(self, timeout: float = 10) -> str:
        time.sleep(self.TAIL_S)
        self._mic.untap(self._feed)
        self._q.put(None)
        self._th.join(timeout)
        if self._error:
            raise self._error
        if self._th.is_alive():
            raise RuntimeError("asr: no final result in time")
        if not self._bytes:
            raise RuntimeError(f"no audio from {record_command()[0]}: microphone present and permitted? DDC_AUDIO_IN? (`arecord -l`)")
        return "".join(self._texts).strip()
