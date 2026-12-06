"""Speech in and out for the assistant (Alibaba Bailian / DashScope).

ASR: qwen-audio-3.1-asr-flash-streaming over WebSocket (same as alldayrec); ~1.6 s from end of
audio to final text for a 4 s command. TTS: qwen-audio-3.1-tts-flash over HTTP SSE, PCM piped to the
player as it streams in (~0.8 s to the first sound); ``Speaker`` queues segments and synthesises the next
while one plays. ``Listener`` streams the mic continuously (the server splits sentences); push-to-talk is the
fallback for a noisy hall: Enter to start, Enter to stop.

With VOLCENGINE_TTS_API_KEY / _SPEAKER_ID / _RESOURCE_ID set, TTS is Doubao's bidirectional streaming TTS
(the team's cloned voice) on one kept-open WebSocket instead; VOLCENGINE_TTS_MODEL (default seed-tts-2.0-omni,
empty for a 1.0 voice) picks the model; _SPEECH_RATE (default 30) and _HINT (a spoken-style hint) set the pace.

Env: DASHSCOPE_API_KEY (ASR), DDC_TTS_API_KEY (falls back to DASHSCOPE_API_KEY),
DDC_AUDIO_IN / DDC_AUDIO_OUT (ALSA device, e.g. plughw:1,0 for the USB card; `arecord -l`).
"""

from __future__ import annotations

import base64
import collections
import contextlib
import json
import logging
import os
import platform
import queue
import shutil
import struct
import subprocess
import threading
import time
import urllib.error
import urllib.request
import uuid

ASR_MODEL = "qwen-audio-3.1-asr-flash-streaming"
ASR_URL = "wss://dashscope.aliyuncs.com/api-ws/v1/inference"
TTS_MODEL = "qwen-audio-3.1-tts-flash"
TTS_URL = "https://dashscope.aliyuncs.com/api/v1/services/audio/tts/SpeechSynthesizer"
TTS_VOICE = os.environ.get("DDC_TTS_VOICE", "longanhuan_v3.1")
RATE = 16000
# What the ASR makes of "小臂" / "小 B" (seen live: 小B; matched after dropping spaces and lowercasing): the one table
WAKE_WORDS = ("小臂", "小b", "小比", "小碧", "小必", "小贝", "小背", "小笔", "小毕", "晓b", "小度", "小弟", "小迪", "小d", "小布")  # 12-06 17:4x real arm: 小B was heard as 小度 / 小弟
log = logging.getLogger(__name__)


def woke(text: str) -> bool:
    """The sentence calls the arm by name."""
    t = "".join(text.split()).lower()
    return any(w in t for w in WAKE_WORDS)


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


_cache: dict[str, bytes] = {}  # acks like "好，我找一下" repeat: synthesize once (the 32 newest)


VOLC_URL = "wss://openspeech.bytedance.com/api/v3/tts/bidirection"
_volc_lock = threading.Lock()
_volc_ws = None  # one connection kept open (connect ~0.2 s); a session per text


def _volc_frame(event: int, payload: dict, session: str | None = None) -> bytes:
    """A v3 client frame: full request with an event number, JSON, no compression."""
    body = json.dumps(payload, ensure_ascii=False).encode()
    sid = b"" if session is None else struct.pack(">I", len(session)) + session.encode()
    return bytes([0x11, 0x14, 0x10, 0x00]) + struct.pack(">i", event) + sid + struct.pack(">I", len(body)) + body


def _volc_parse(b: bytes) -> tuple[int, int | None, bytes]:
    """A server frame -> (message type, event, payload); type 0xF is an error (event = its code)."""
    p, mtype = (b[0] & 0x0F) * 4, b[1] >> 4
    if mtype == 0xF:
        code, n = struct.unpack(">II", b[p:p + 8])
        return mtype, code, b[p + 8:p + 8 + n]
    event = None
    if b[1] & 0x4:
        event, n = struct.unpack(">iI", b[p:p + 8])
        p += 8 + n  # skip the session / connection id
    (n,) = struct.unpack(">I", b[p:p + 4])
    return mtype, event, b[p + 4:p + 4 + n]


def _volc_connect():
    from websockets.sync.client import connect
    ws = connect(VOLC_URL, max_size=None, compression=None, additional_headers={
        "X-Api-Key": _key("VOLCENGINE_TTS_API_KEY"), "X-Api-Resource-Id": os.environ.get("VOLCENGINE_TTS_RESOURCE_ID", "seed-icl-2.0"),
        "X-Api-Connect-Id": str(uuid.uuid4())})
    ws.send(_volc_frame(1, {}))
    t, ev, msg = _volc_parse(ws.recv(timeout=10))
    if ev != 50:
        ws.close()
        raise RuntimeError(f"tts connection: {ev}: {msg.decode(errors='replace')}")
    return ws


def _volc_synthesize(text: str):
    """Doubao bidirectional TTS (cloned voice): first audio ~0.3 s after the text on a warm connection."""
    global _volc_ws
    with _volc_lock:
        # owner 12-07 picked by ear: omni, speech_rate +30 plus a "speak faster" hint (omni alone sounded real but slow)
        rate = int(os.environ.get("VOLCENGINE_TTS_SPEECH_RATE", "30"))
        params = {"speaker": _key("VOLCENGINE_TTS_SPEAKER_ID"),
                  "audio_params": {"format": "pcm", "sample_rate": RATE, "speech_rate": rate}}
        if model := os.environ.get("VOLCENGINE_TTS_MODEL", "seed-tts-2.0-omni"):  # empty for a cloned 1.0 voice
            params["model"] = model
        if hint := os.environ.get("VOLCENGINE_TTS_HINT", "语速快一点，干脆利落"):
            params["additions"] = json.dumps({"context_texts": [hint]}, ensure_ascii=False)
        for attempt in (0, 1):
            fresh, done, got = _volc_ws is None, False, False
            try:
                if fresh:
                    _volc_ws = _volc_connect()
                ws, sid = _volc_ws, uuid.uuid4().hex
                ws.send(_volc_frame(100, {"user": {"uid": "ddc"}, "event": 100, "namespace": "BidirectionalTTS", "req_params": params}, sid))
                t, ev, msg = _volc_parse(ws.recv(timeout=10))
                if ev != 150:
                    raise RuntimeError(f"tts session: {ev}: {msg.decode(errors='replace')}")
                ws.send(_volc_frame(200, {"event": 200, "namespace": "BidirectionalTTS", "req_params": {**params, "text": text}}, sid))
                ws.send(_volc_frame(102, {}, sid))
                while True:
                    t, ev, msg = _volc_parse(ws.recv(timeout=20))
                    if t == 0xB and msg:
                        got = True
                        yield msg
                    elif ev == 152:
                        done = True
                        return
                    elif t == 0xF or ev in (151, 153):
                        raise RuntimeError(f"tts: {ev}: {msg.decode(errors='replace')}")
            except Exception as e:  # noqa: BLE001 - a stale kept-open connection: reconnect once
                if fresh or got or attempt or isinstance(e, RuntimeError):
                    raise
                log.info("tts: kept-open connection failed (%s), reconnecting", e)
            finally:
                if not done and _volc_ws is not None:  # an abandoned or failed session leaves frames behind
                    with contextlib.suppress(Exception):
                        _volc_ws.close()
                    _volc_ws = None


def synthesize(text: str):
    """Text -> 16 kHz s16le mono PCM pieces, yielded as the server streams them: Doubao (VOLCENGINE_TTS_API_KEY set,
    ~0.3 s to the first piece) or Bailian (SSE; ~0.4 s)."""
    if text in _cache:
        yield _cache[text]
        return
    if os.environ.get("VOLCENGINE_TTS_API_KEY"):
        pieces = []
        for pcm in _volc_synthesize(text):
            pieces.append(pcm)
            yield pcm
        if pieces:
            if len(_cache) >= 32:
                del _cache[next(iter(_cache))]
            _cache[text] = b"".join(pieces)
        return
    body = {"model": TTS_MODEL, "input": {"text": text, "voice": TTS_VOICE, "format": "pcm", "sample_rate": RATE}}
    req = urllib.request.Request(TTS_URL, data=json.dumps(body).encode(), headers={
        "Authorization": f"Bearer {_key('DDC_TTS_API_KEY', 'DASHSCOPE_API_KEY')}", "Content-Type": "application/json",
        "X-DashScope-SSE": "enable"})
    pieces = []
    with urllib.request.urlopen(req, timeout=20) as r:
        for line in r:
            if not line.startswith(b"data:"):
                continue
            m = json.loads(line[5:])
            if m.get("code"):
                raise RuntimeError(f"tts: {m.get('code')}: {m.get('message')}")
            if pcm := base64.b64decode(((m.get("output") or {}).get("audio") or {}).get("data") or ""):
                pieces.append(pcm)
                yield pcm
    if pieces:
        if len(_cache) >= 32:
            del _cache[next(iter(_cache))]
        _cache[text] = b"".join(pieces)


def player_command() -> list[str]:
    """Command that plays 16 kHz s16le mono PCM from stdin as it arrives."""
    if platform.system() == "Darwin":
        return ["ffmpeg", "-loglevel", "error", "-f", "s16le", "-ar", str(RATE), "-ch_layout", "mono", "-i", "pipe:0", "-f", "audiotoolbox", "-"]
    dev = os.environ.get("DDC_AUDIO_OUT")
    return ["aplay", "-q", *(["-D", dev] if dev else []), "-f", "S16_LE", "-r", str(RATE), "-c", "1", "-t", "raw"]


_player = None  # the player process of the segment being heard (Speaker.hush stops it)


def play(pieces) -> None:
    """Pipe PCM pieces to the player as they come; the player starts with the first piece.

    Ends with 0.2 s of silence: the Jieli USB speakerphone (4c4a:4155) mutes its mic while it plays sound and stays
    muted if the playback stream closes mid-sound, which would deafen the always-on listener after we speak.
    """
    p = None
    try:
        for pcm in pieces:
            if p is None:
                global _player
                p = _player = subprocess.Popen(player_command(), stdin=subprocess.PIPE)
            p.stdin.write(pcm)
    finally:
        if p is not None:
            with contextlib.suppress(BrokenPipeError):
                p.stdin.write(bytes(int(RATE * 0.2) * 2))
                p.stdin.close()
            p.wait()


def speak(text: str, pieces=None) -> None:
    """Best effort: ``pieces`` (default: synthesize(text)) played as they arrive; no audio at all -> macOS `say`, else print only."""
    heard = False

    def counted():
        nonlocal heard
        for pcm in synthesize(text) if pieces is None else pieces:
            heard = True
            yield pcm

    try:
        play(counted())
    except Exception as e:  # noqa: BLE001 - never let speech break the assistant
        if heard:
            log.warning("tts cut short: %s", e)
        elif platform.system() == "Darwin" and shutil.which("say"):
            subprocess.run(["say", "-v", "Tingting", text], check=False)
        else:
            print(f"(tts failed: {e})")


class Speaker:
    """Says text segments in order, one at a time, with one synthesis request at a time: the next segment is
    synthesised while one plays, never more (the key is shared with the ASR and other consoles: a long reply sent as
    a burst got 429 for most of it). The first segment of a burst goes out alone, for a fast first sound; the ones
    that queue up meanwhile are merged to about MERGE characters, so a long reply costs few requests. A 429 is
    retried after Retry-After (else backoff) for up to RETRY_S; then that segment is text only (logged).
    ``clear()`` drops the segments not yet started (the one playing finishes). ``on_busy(True)`` is called before
    each segment and ``on_busy(False)`` once nothing is left (mute the mic).
    """

    MERGE = 50
    RETRY_S = 10.0

    def __init__(self, on_busy=None):
        self.on_busy = on_busy or (lambda busy: None)
        self._texts: collections.deque = collections.deque()  # said, not yet being synthesised
        self._cv = threading.Condition()
        self._gen = 0  # bumped by clear(): older segments are stale
        self._room = threading.Semaphore(2)  # the segment playing + the one synthesised ahead
        self._ready: queue.Queue = queue.Queue()  # (gen, text, pieces) in order
        self._playing = False
        threading.Thread(target=self._fetch, name="speaker-tts", daemon=True).start()
        threading.Thread(target=self._run, name="speaker", daemon=True).start()

    def say(self, text: str) -> None:
        with self._cv:
            self._texts.append(text)
            self._cv.notify()

    def clear(self) -> None:
        with self._cv:
            self._texts.clear()
            self._gen += 1

    def hush(self) -> bool:
        """Stop talking now (the page's 别说了): drop what is queued and cut the segment being heard. The Jieli
        speakerphone keeps its mic muted when playback stops on sound (12-06), so a short silence follows the cut."""
        self.clear()
        global _player
        p, _player = _player, None
        if not self._playing or p is None or p.poll() is not None:
            return False
        p.kill()
        with contextlib.suppress(Exception):
            subprocess.run(player_command(), input=bytes(int(RATE * 0.06) * 2), timeout=5, check=False)
        return True

    def _next(self) -> tuple[int, str]:
        with self._cv:
            while not self._texts:
                self._cv.wait()
            text = self._texts.popleft()
            if self._playing or not self._ready.empty():  # not the first of a burst: latency is hidden, merge
                while self._texts and len(text) + len(self._texts[0]) <= self.MERGE:
                    text += self._texts.popleft()
            return self._gen, text

    def _fetch(self) -> None:
        while True:
            self._room.acquire()
            gen, text = self._next()
            buf: queue.Queue = queue.Queue()
            self._ready.put((gen, text, buf))
            waited, attempt = 0.0, 0
            try:
                while gen == self._gen:  # cleared while backing off: give up
                    try:
                        for pcm in synthesize(text):
                            buf.put(pcm)
                        break
                    except urllib.error.HTTPError as e:
                        if e.code != 429:
                            raise
                        try:
                            wait = float(e.headers.get("Retry-After"))
                        except (AttributeError, TypeError, ValueError):
                            wait = min(4.0, 0.5 * 2**attempt)
                        if waited + wait > self.RETRY_S:
                            log.warning("tts: still 429 after %.0f s, text only: %s", waited, text)
                            break
                        time.sleep(wait)
                        waited, attempt = waited + wait, attempt + 1
            except Exception as e:  # noqa: BLE001 - handed to speak(), which falls back
                buf.put(e)
            buf.put(None)

    @staticmethod
    def _drain(buf: queue.Queue):
        while (pcm := buf.get()) is not None:
            if isinstance(pcm, Exception):
                raise pcm
            yield pcm

    def _run(self) -> None:
        while True:
            gen, text, buf = self._ready.get()
            if gen == self._gen:
                self._playing = True
                self.on_busy(True)
                speak(text, self._drain(buf))
            else:
                while buf.get() is not None:  # stale: let its fetch finish, unheard
                    pass
            self._playing = False
            self._room.release()
            with self._cv:
                idle = not self._texts and self._ready.empty()
            if idle:
                self.on_busy(False)


def record_command() -> list[str]:
    """Command that writes 16 kHz s16le mono PCM to stdout until terminated."""
    dev = os.environ.get("DDC_AUDIO_IN")
    if platform.system() == "Darwin":
        return ["ffmpeg", "-nostdin", "-loglevel", "quiet", "-f", "avfoundation", "-i", f":{dev or 0}", "-ac", "1", "-ar", str(RATE), "-f", "s16le", "-"]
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

    Finished sentences go to ``on_sentence(text)``, by default to ``sentences`` as (monotonic time, text);
    ``on_partial(text)`` sees every interim result too, so a shouted "停" acts before the sentence ends. While
    ``muted`` is set (we are speaking) silence is streamed instead, so our own voice never becomes a command.
    With ``mic`` (a ``Mic``) it taps that recorder instead of starting its own, and shares its ``muted``.
    """

    on_sentence = None

    def __init__(self, on_partial=None, rate: int = RATE, mic: Mic | None = None, on_sentence=None):
        self.sentences: queue.Queue = queue.Queue()
        self.on_partial = on_partial
        self.on_sentence = on_sentence
        self.mic = mic
        self.muted = mic.muted if mic else threading.Event()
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
        if self.mic is None:
            rec = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            read, stop = (lambda: rec.stdout.read(3200)), rec.terminate
        else:
            chunks: queue.Queue = queue.Queue()
            feed = chunks.put
            self.mic.tap(feed)
            read = chunks.get

            def stop():
                self.mic.untap(feed)
                chunks.put(b"")  # ends the pump
        try:
            ws, task = _asr_session(self.rate)
        except BaseException:
            stop()
            raise
        got_audio = threading.Event()

        def pump():
            try:
                while not self._closed.is_set() and (chunk := read()):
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
            stop()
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
            self.on_sentence(text) if self.on_sentence else self.sentences.put((time.monotonic(), text))


class Mic:
    """The one reader of DDC_AUDIO_IN: every consumer taps its 100 ms PCM chunks, so the push-to-talk ASR and the
    always-on alldayrec upload share one recorder (ALSA lets only one process open the USB card). The recorder runs
    only while someone taps, and is restarted if it dies under a tap. A new tap first gets the last PREROLL_S
    already recorded: with the upload keeping the mic open, push-to-talk keeps the syllable said as the button
    went down. While ``muted`` is set (we are speaking) taps get silence: the Jieli card hears the speaker, and
    our own voice must never become a command.
    """

    PREROLL_S = 0.3
    RESTART_S = 2.0

    def __init__(self):
        self.muted = threading.Event()
        self._taps: list = []
        self._recent: collections.deque = collections.deque(maxlen=round(self.PREROLL_S * 10))  # 100 ms chunks
        self._lock = threading.Lock()
        self._p: subprocess.Popen | None = None

    def tap(self, fn) -> None:
        with self._lock:  # pre-roll under the lock, so the pump's next chunk comes after it
            if self._p is None:
                self._spawn()  # raises before ``fn`` is added; clears the pre-roll: an earlier run is not "just now"
            self._taps.append(fn)
            for chunk in self._recent:
                fn(chunk)

    def untap(self, fn) -> None:
        with self._lock:
            self._taps.remove(fn)
            if not self._taps and self._p is not None:
                p, self._p = self._p, None
                p.terminate()
                try:
                    p.wait(timeout=1)  # the card is free when we return: a quick re-press must not hit EBUSY
                except subprocess.TimeoutExpired:
                    p.kill()

    def _spawn(self) -> None:
        self._recent.clear()
        self._p = subprocess.Popen(record_command(), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        threading.Thread(target=self._pump, args=(self._p,), daemon=True).start()

    def _pump(self, p: subprocess.Popen) -> None:
        while (chunk := p.stdout.read(3200)) and p is self._p:
            if self.muted.is_set():
                chunk = bytes(len(chunk))
            with self._lock:
                self._recent.append(chunk)
                taps = list(self._taps)
            for fn in taps:
                fn(chunk)
        p.wait()
        if p is self._p:  # died under a tap (card unplugged or busy): retry while someone listens
            log.warning("recorder %s exited (rc=%s), restarting in %.0f s", record_command()[0], p.returncode, self.RESTART_S)
            time.sleep(self.RESTART_S)
            with self._lock:
                if p is self._p:
                    self._spawn()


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
        self._feed = self._on_audio  # one bound object, for untap
        self._texts: list[str] = []
        self._bytes = 0
        self._error: Exception | None = None
        mic.tap(self._feed)  # first: a recorder that will not start leaves no ASR thread or socket behind
        self._th = threading.Thread(target=self._run, daemon=True)
        self._th.start()

    def _run(self) -> None:
        try:
            ws, task = _asr_session(RATE)
            with ws:
                rx = threading.Thread(target=self._receive, args=(ws,), daemon=True)
                rx.start()
                while (chunk := self._q.get()) is not None:
                    ws.send(chunk)
                ws.send(json.dumps({"header": {"action": "finish-task", "task_id": task, "streaming": "duplex"}, "payload": {"input": {}}}))
                rx.join(timeout=10)
        except Exception as e:  # noqa: BLE001 - reported by finish()
            self._error = e

    def _on_audio(self, chunk: bytes) -> None:
        self._bytes += len(chunk)  # counted here, not when sent: a dead ASR must not hide a dead mic
        self._q.put(chunk)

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
        if not self._bytes:  # first: with no audio the ASR fails too, and its error would point the wrong way
            raise RuntimeError(f"no audio from {' '.join(record_command())}: microphone present and permitted? DDC_AUDIO_IN? (`arecord -l`)")
        if self._error:
            raise self._error
        if self._th.is_alive():
            raise RuntimeError("asr: no final result in time")
        return "".join(self._texts).strip()


def encode_ogg(pcm: bytes) -> bytes:
    """16 kHz s16le mono PCM -> Ogg Opus (what alldayrec stores)."""
    return subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "s16le", "-ar", str(RATE), "-ac", "1", "-i", "-",
                           "-c:a", "libopus", "-b:a", "24k", "-f", "ogg", "-"], input=pcm, capture_output=True, check=True).stdout


class Uploader:
    """Always-on capture to alldayrec, the X5 uploader's protocol: POST /api/chunks?device=&start=&n= (start = ms of
    the first sample, n = 16 kHz samples, body Ogg Opus, Bearer token), slices as long as the server's reply says.
    Taps ``mic`` for good, so push-to-talk audio goes up too. The tap only appends bytes and queues cut pieces; a
    background thread encodes and sends them in time order, retrying a failed piece. The queue is bounded and drops
    its oldest piece when full, so a dead network never blocks the mic, push-to-talk or the console.
    """

    DEVICE = "DDC-S100P"
    RETRY_S = 5.0

    def __init__(self, mic: Mic, url: str, token: str, slice_s: float = 10.0, maxsize: int = 60):
        self.url, self.token, self.slice_s = url.rstrip("/"), token, slice_s
        self.pieces: queue.Queue = queue.Queue(maxsize)
        self.dropped = 0
        self._buf = bytearray()
        self._start: float | None = None  # wall ms of _buf[0]
        threading.Thread(target=self._send_loop, name="alldayrec", daemon=True).start()
        mic.tap(self._on_chunk)

    def _on_chunk(self, chunk: bytes) -> None:
        per_ms = RATE * 2 / 1000
        now = time.time() * 1000
        # Re-anchor only when the audio falls behind the clock (a recorder restart, lost samples: the macOS ffmpeg
        # delivers ~87 % of real time); a burst after a stall runs ahead and must not, or pieces would overlap.
        if self._start is None or now - (self._start + (len(self._buf) + len(chunk)) / per_ms) > 1000:
            self._cut()
            self._start = now - len(chunk) / per_ms
        self._buf += chunk
        if len(self._buf) >= self.slice_s * RATE * 2:
            self._cut()

    def _cut(self) -> None:
        if not self._buf:
            return
        piece = (int(self._start), len(self._buf) // 2, bytes(self._buf))
        self._start += len(self._buf) / (RATE * 2 / 1000)
        self._buf.clear()
        while True:
            try:
                return self.pieces.put_nowait(piece)
            except queue.Full:
                try:
                    self.pieces.get_nowait()
                    self.dropped += 1
                    log.warning("alldayrec: upload backlog full, dropped the oldest piece (%d so far)", self.dropped)
                except queue.Empty:
                    pass

    def _send_loop(self) -> None:
        while True:
            start, n, pcm = self.pieces.get()
            try:
                body = encode_ogg(pcm)
            except Exception as e:  # noqa: BLE001 - no ffmpeg / bad input: lose this piece, keep the rest
                log.warning("alldayrec: encode failed, piece %d dropped: %s", start, e)
                continue
            while not self._send(start, n, body):
                time.sleep(self.RETRY_S)  # keep order: the oldest piece first

    def _send(self, start: int, n: int, body: bytes) -> bool:
        """True when the piece is done with (sent, or undecodable and dropped)."""
        req = urllib.request.Request(f"{self.url}/api/chunks?device={self.DEVICE}&start={start}&n={n}", data=body,
                                     headers={"Authorization": f"Bearer {self.token}", "Content-Type": "audio/ogg"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                s = json.load(r).get("slice") or {}
            self.slice_s = float(s.get("background") or self.slice_s)  # a fixed recorder is a phone in the background
            return True
        except urllib.error.HTTPError as e:
            body_text = e.read().decode(errors="replace")
            if e.code == 400 and "could not decode" in body_text:
                log.warning("alldayrec: piece %d dropped: %s", start, body_text[:200])
                return True
            log.warning("alldayrec: piece %d: HTTP %d %s", start, e.code, body_text[:200])
        except Exception as e:  # noqa: BLE001 - network down: retry later
            log.warning("alldayrec: piece %d: %r", start, e)
        return False
