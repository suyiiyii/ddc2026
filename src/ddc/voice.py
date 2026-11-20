"""Speech in and out for the assistant (Alibaba Bailian / DashScope).

ASR: qwen-audio-3.1-asr-flash-streaming over WebSocket (same as alldayrec); ~1.6 s from end of
audio to final text for a 4 s command. TTS: qwen-audio-3.1-tts-flash over HTTP, ~0.8 s for a short
reply. Push-to-talk keeps it robust in a noisy hall: Enter to start, Enter to stop.

Env: DASHSCOPE_API_KEY (ASR), DDC_TTS_API_KEY (falls back to DASHSCOPE_API_KEY),
DDC_AUDIO_IN / DDC_AUDIO_OUT (ALSA device, e.g. plughw:1,0 for the USB card; `arecord -l`).
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import tempfile
import threading
import urllib.request
import uuid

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


def transcribe(pcm: bytes, rate: int = RATE) -> str:
    """16-bit mono PCM -> text (final sentences joined)."""
    from websockets.sync.client import connect

    task = uuid.uuid4().hex
    texts = []
    with connect(ASR_URL, additional_headers={"Authorization": f"Bearer {_key('DASHSCOPE_API_KEY')}"}, max_size=None, compression=None) as ws:
        ws.send(json.dumps({"header": {"action": "run-task", "task_id": task, "streaming": "duplex"}, "payload": {
            "task_group": "audio", "task": "asr", "function": "recognition", "model": ASR_MODEL,
            "parameters": {"format": "pcm", "sample_rate": rate, "language_hints": ["zh", "en"]}, "input": {}}}))
        started = json.loads(ws.recv())
        if started["header"]["event"] != "task-started":
            raise RuntimeError(f"asr: {started['header'].get('error_message')}")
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


def synthesize(text: str) -> bytes:
    """Text -> WAV bytes (16 kHz mono)."""
    body = {"model": TTS_MODEL, "input": {"text": text, "voice": TTS_VOICE, "format": "wav", "sample_rate": RATE}}
    req = urllib.request.Request(TTS_URL, data=json.dumps(body).encode(), headers={
        "Authorization": f"Bearer {_key('DDC_TTS_API_KEY', 'DASHSCOPE_API_KEY')}", "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=20) as r:
        url = json.load(r)["output"]["audio"]["url"]
    with urllib.request.urlopen(url, timeout=20) as r:
        return r.read()


def play(wav: bytes) -> None:
    with tempfile.NamedTemporaryFile(suffix=".wav") as f:
        f.write(wav)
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
