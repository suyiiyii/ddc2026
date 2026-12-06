"""Web console for the workbench assistant: camera views, the agent's every step, text or voice input, e-stop.

    python -m ddc.console --backend sim                           # http://127.0.0.1:8080/ (--perception world)
    python -m ddc.console --backend sim --perception vlm          # old: whole-frame VLM per question
    DDC_CONSOLE_TOKEN_REAL=... python -m ddc.console --backend ros --i-am-at-estop --perception hybrid   # S100P, moves the arm (docs/real-arm.md)
    DDC_CONSOLE_TOKEN_SIM=... python -m ddc.console --host 0.0.0.0    # LAN: open /?token=...
    DDC_CONSOLE_TOKEN_REAL=... python -m ddc.console --backend ros-readonly --perception hybrid --host 0.0.0.0 --port 8090

A banner (and the tab title) says which rig the page drives: sim blue, real arm red. ROS cameras are
subscribed only while a page shows a video stream or an utterance runs, and dropped after
DDC_CONSOLE_IDLE_S (10) idle seconds: the 30 fps colour + depth callbacks cost a core on the S100P.
Idle, the previews are rendered only while a page watches them, and the fast layer (YOLOE + world-model
update) runs at most every DDC_CONSOLE_IDLE_FAST_S (5) seconds instead of every 0.5 s.

One worker thread owns the rig (MuJoCo's GL contexts are bound to the thread that made them) and
runs one utterance at a time; HTTP threads only queue text, read cached JPEGs and events, and call
the manipulator's ``stop()`` / ``resume()``, which are thread-safe. Standard library only.

Voice: the page's hold-to-talk button (or the space bar) records on the machine the console runs on
(DDC_AUDIO_IN, e.g. the S100P's USB card), not in the browser; the recognised sentence goes to the agent
like typed text, and "停" heard while the arm works e-stops it before the button is released (only a supplement:
it needs the button held, the network and the ASR; the page's e-stop button and the hardware e-stop are the
e-stops). Replies are
spoken through DDC_AUDIO_OUT (page toggle, on by default) segment by segment (``on_speech_chunk``), each streamed to
the speaker as it is synthesised; a new utterance or the e-stop drops the segments not yet started. The mic hears
silence while we speak. With
ALLDAYREC_UPLOAD_URL and ALLDAYREC_UPLOAD_TOKEN set, the mic stays on and everything it hears (push-to-talk
included, with ~0.3 s before the press) goes up to alldayrec as device DDC-S100P.

Listening (旁听; page toggle, DDC_LISTEN=on to start with it on): the mic streams to the ASR all the time and every
finished sentence joins a buffer of the table's conversation (HEAR_S / HEAR_N). Only a sentence that calls the arm
(voice.woke: "小B", "小臂", ...) does anything: idle, it starts a round with the conversation since the last round;
busy, it and the new lines join the running one (SDK engine; native: queued after it). A stop word e-stops as
always. ``POST /api/hear {"text", "who"}`` (and ``python -m ddc.script``) feeds a sentence down the same path.
"""

from __future__ import annotations

import argparse
import collections
import hmac
import json
import logging
import os
import platform
import queue
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

from . import voice
from .agent import PRIME_S, STOP_WORDS, _env_engine, spoken

log = logging.getLogger(__name__)
FRAME_PERIOD = 1 / float(os.environ.get("DDC_CONSOLE_FPS", "10"))  # preview refresh; set DDC_CONSOLE_FPS=0.3 on slow boards (a sim render costs ~1.1 s on the X5 CPU)
IDLE_S = float(os.environ.get("DDC_CONSOLE_IDLE_S", "10"))
TALK_S = 120.0  # cameras stay subscribed this long after the last sentence heard at the table: resubscribing costs ~2 s  # stop previews / unsubscribe pausable (ROS) cameras after this long with no viewer and no utterance
IDLE_FAST_S = float(os.environ.get("DDC_CONSOLE_IDLE_FAST_S", "5"))  # idle: fast layer at most this often (utterances still step it at once)
MAX_PTT_S = 30.0  # a press longer than this lost its release (tab closed, network gone): end it, do not act on it
HEAR_S, HEAR_N = 180.0, 40  # listening: the conversation a woken round gets, at most this old / this many sentences
HEARD_HEAD = "以下是刚才桌边的对话，最后一句叫了你："
PRIME = object()  # inbox marker: the name heard mid-sentence; look at the table while the sentence goes on (12-06 latency)
HUSH_WORDS = ("别说了", "等一下", "停")  # said over our speech (a separate mic, 12-07): stop talking at once
WAKE_ACK = os.environ.get("DDC_WAKE_ACK", "嗯，")  # spoken the moment a woken sentence ends, while the model thinks ("" = off)
BANNERS = {"sim": ("仿真 · MBA", "sim"), "ros-readonly": ("真机 · S100P · 只读", "real"), "real": ("真机 · S100P", "real live"), "ros": ("真机 · S100P · ROS 可动", "real live")}  # backend -> (text, css class)


def depth_jpeg(depth_m, near: float = 0.15, far: float = 0.8) -> bytes:
    """Depth (metres, 0 = no reading) as a colour JPEG: near warm, far cool, no reading black."""
    d = np.nan_to_num(np.asarray(depth_m, dtype="float32"))
    v = np.clip((far - d) / (far - near), 0, 1)
    img = cv2.applyColorMap((v * 255).astype("uint8"), cv2.COLORMAP_TURBO)
    img[d <= 0] = 0
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 70])[1].tobytes()


class Console:
    def __init__(self, build, tts: bool = False):
        """``build()`` -> Agent, called inside the worker thread; ``tts``: voice replies (voice.Speaker)."""
        self._build = build
        self.mic = voice.Mic()
        self.speaker = voice.Speaker(self._speaking) if tts else None
        self.tts = tts  # page toggle
        self.speaking = False
        self.ptt: voice.PushToTalk | None = None  # the press in progress
        self.listener: voice.Listener | None = None  # listening (旁听) on
        self.heard: collections.deque = collections.deque(maxlen=HEAR_N)  # [time, who, text, handed to the agent]
        self._hear_lock = threading.Lock()
        self._primed = False  # PRIME sent for the sentence being spoken
        self._ptt_lock = threading.Lock()
        self.inbox: queue.Queue[str] = queue.Queue()
        self.events: list[dict] = []
        self.frames: dict[str, bytes] = {}
        self.busy = False
        self.agent = None
        self._lock = threading.Lock()
        self._last_frame = 0.0
        self._world = None
        self._preview: dict = {}
        self._anchor = None  # (wall, sim) time pair for _pace
        self._annotated = None  # world-model version already drawn into frames["detect"]
        self.views: set[str] = set()  # camera views this rig has ("overhead", "wrist")
        self.viewers = 0  # open /api/stream/ responses
        self._active = 0.0  # monotonic time someone last watched or talked
        self._talk = -TALK_S  # monotonic time a sentence (or partial) was last heard at the table
        self._paused = False  # pausable cameras unsubscribed
        self._last_fast = 0.0  # monotonic time of the last idle fast-layer step
        self.ready = threading.Event()

    # -- worker thread -----------------------------------------------------------------------------
    def emit(self, kind: str, **data) -> None:
        with self._lock:
            self.events.append({"seq": len(self.events), "t": time.time(), "kind": kind, **data})

    def _grab(self, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self._last_frame < FRAME_PERIOD:
            return
        self._last_frame = now
        skills = self.agent.skills
        for name, cam in (("overhead", skills.overhead), ("wrist", skills.wrist)):
            if cam is None:
                continue
            if name in self._preview:  # sim: small RGB-only render; a full RGB-D read costs >1 s on the X5 CPU
                r = self._preview[name]
                r.update_scene(self._world.data, camera=name)
                rgb = r.render()
            else:
                try:
                    frame = cam.read()
                except TimeoutError:  # ROS camera restarting: keep the last frame, keep serving
                    continue
                rgb = frame.rgb
                if name == "wrist" and "depth" in self.views and getattr(frame, "depth_m", None) is not None:
                    self.frames["depth"] = depth_jpeg(frame.depth_m)
            ok, jpg = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 70])
            if ok:
                self.frames[name] = jpg.tobytes()

    def _watched(self) -> bool:
        """True while a stream is open or an utterance is queued or running, and IDLE_S after the last of
        those. Pausable cameras (RosCamera) are subscribed only then."""
        now = time.monotonic()
        if self.viewers or self.busy or not self.inbox.empty():
            self._active = now
        live = now - self._active < IDLE_S or now - self._talk < TALK_S  # owner 12-07: no sleeping while people talk
        skills = self.agent.skills
        cams = {id(c): c for c in (skills.overhead, skills.wrist) if hasattr(c, "pause")}.values()
        if cams and live == self._paused:
            for c in cams:
                c.resume() if live else c.pause()
            self._paused = not live
            log.info("cameras %s", "subscribed" if live else f"unsubscribed after {IDLE_S:.0f} s idle")
        return live

    def _pace(self) -> None:
        """Hold the sim to wall-clock speed. After an idle gap (LLM thinking) re-anchor instead of catching up."""
        now, t = time.monotonic(), self._world.data.time
        if self._anchor is None or (now - self._anchor[0]) - (t - self._anchor[1]) > 0.1:
            self._anchor = (now, t)
            return
        ahead = (t - self._anchor[1]) - (now - self._anchor[0])
        if ahead > 0.005:
            time.sleep(ahead)

    def _annotate(self) -> None:
        """Draw the world model's objects (mask outline, box, id and name confidence) on the frame it
        last saw into frames["detect"]; redrawn whenever its version changes. Catalog mode: only those seen in that frame."""
        w = self.agent.world
        if w.version == self._annotated or w.frame is None:
            return
        self._annotated = w.version
        img = cv2.cvtColor(w.frame.rgb, cv2.COLOR_RGB2BGR)
        # catalog (a wrist camera that moves): only what this frame's pass saw; an older box is in another view's pixels
        now = getattr(getattr(self.agent, "fast", None), "name", "") == "catalog"
        for t in w.objects():
            if t.id == w.held or (now and t.frame_seq != w.frame_seq):
                continue
            colour = (0, 160, 255) if t.pending else (0, 220, 255)
            if t.mask is not None:
                contours = cv2.findContours(t.mask.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
                cv2.drawContours(img, contours, -1, colour, 2)
            x0, y0, x1, y1 = (int(c) for c in t.bbox)
            cv2.rectangle(img, (x0, y0), (x1 - 1, y1 - 1), colour, 1)
            text = f"{t.id} " + ("..." if t.pending else f"{t.name_confidence:.2f}")  # cv2 cannot draw CJK names
            cv2.putText(img, text, (x0 + 3, max(y0 - 6, 16)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2)
        ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if ok:
            self.frames["detect"] = jpg.tobytes()

    def run(self) -> None:
        self.agent = agent = self._build()
        self.views = {n for n in ("overhead", "wrist") if getattr(agent.skills, n) is not None}
        if "wrist" in self.views and "wrist" not in self._preview:  # 12-07: the page shows the wrist depth beside the colour
            self.views.add("depth")
        agent.on_think = lambda text: self.emit("think", text=text)
        agent.on_preface = self._preface
        sdk = _env_engine() == "sdk"  # that engine speaks every segment itself (on_speech_chunk), the reply included
        if sdk:
            agent.on_speech_chunk = self.on_speech_chunk
            agent.on_preface = lambda text: self.emit("preface", text=text)  # shown; its words are already in the queue
        agent.on_tool_start = lambda name, args: self.emit("tool_start", name=name, args=args)
        agent.on_tool = lambda name, args, res: (self.emit("tool", name=name, args=args, result=res), self._annotate(), self._grab(force=True))
        world = self._world = getattr(agent.skills.arm, "world", None)
        if world is not None:  # sim: refresh the preview while the arm moves
            import mujoco

            self._preview = {n: mujoco.Renderer(world.model, 360, 640) for n in ("overhead", "wrist")}
            world.add_step_hook(self._pace)  # before _grab: play motions at real speed so the preview is smooth
            world.add_step_hook(self._grab)
        self._grab(force=True)
        self._annotate()
        self._active = time.monotonic()
        if WAKE_ACK and self.tts and self.speaker:
            threading.Thread(target=self._warm_ack, daemon=True).start()
        self.ready.set()
        while True:
            try:
                text = self.inbox.get(timeout=FRAME_PERIOD)
            except queue.Empty:
                text = None
            if text is PRIME:  # not busy: the sentence that called us is still being spoken
                cold = self._paused
                self._watched()  # wake the cameras now; a cold camera has no frame for ~2 s, so no early look then
                if not cold and (prime := getattr(agent, "prime", None)) is not None:
                    try:
                        prime()
                    except Exception:  # noqa: BLE001 - a failed early look: the utterance looks as before
                        log.exception("prime failed")
                continue
            if text is None:
                if self._watched():
                    self._grab(force=True)  # a page is watching: keep the views current
                now = time.monotonic()
                if (getattr(agent, "fast", None) is not None and not getattr(agent, "scan_pose", None)  # a wrist scan would move the arm
                        and not getattr(agent, "_xsl", False)  # teammate mode: only the look tool and his flows look
                        and not self._paused and now - self._last_fast >= IDLE_FAST_S):
                    self._last_fast = now
                    agent.fast.maybe_step()  # 快层: someone may move things while nobody talks; slow while idle
                    agent._world_note()  # the planner's verdicts for this world ready before anyone speaks (cached per version)
                self._annotate()
                continue
            self.busy = True
            if callable(text):  # a console button's motion (ready_pose)
                text()
                self.busy = False
                continue
            self._watched()  # resubscribe before the agent looks
            if self.speaker:
                self.speaker.clear()  # a new utterance: the last one's unspoken segments are stale
            if WAKE_ACK and isinstance(text, str) and text.startswith(HEARD_HEAD):
                self.on_speech_chunk(WAKE_ACK)  # heard at once; the model's first words follow
            self.emit("user", text=text)
            t0 = time.monotonic()
            failed = False
            try:
                reply = agent.handle(text)
            except Exception as e:  # noqa: BLE001 - LLM/network failure: show it, keep serving
                log.exception("utterance failed")
                reply, failed = f"出错了：{type(e).__name__}: {e}", True
            self.emit("reply", text=reply, seconds=round(time.monotonic() - t0, 1))
            if getattr(agent, "summary", None):
                self.emit("summary", text=agent.summary["text"])
            self.busy = False
            self._grab(force=True)
            if not sdk or failed:
                self.on_speech_chunk(spoken(reply))  # after the preface, never over it: one queue

    def _warm_ack(self) -> None:
        try:
            list(voice.synthesize(WAKE_ACK))  # cached: the ack plays without a TTS round trip
        except Exception:  # noqa: BLE001 - no network yet: the first ack pays the round trip
            log.warning("wake ack not cached", exc_info=True)

    def on_speech_chunk(self, text: str) -> None:
        """Queue one segment to be spoken (in order, never overlapping); text only while the page toggle is off."""
        if text and self.tts and self.speaker:
            self.speaker.say(text)

    def _speaking(self, busy: bool) -> None:
        self.speaking = busy
        self.mic.muted.set() if busy else self.mic.muted.clear()

    def _preface(self, text: str) -> None:
        """The agent's line before its first tool: shown as the robot's, spoken in the background so the tools start at once."""
        self.emit("preface", text=text)
        self.on_speech_chunk(spoken(text))

    # -- called from HTTP threads ------------------------------------------------------------------
    def estop(self) -> None:
        if self.agent is not None:
            self.agent.m.stop()
            if self.speaker:
                self.speaker.clear()
            if (sdk := getattr(self.agent, "sdk", None)) is not None:  # DDC_AGENT_ENGINE=sdk: end the model run too
                sdk.halt()
            self.emit("estop")

    def interject(self, text: str) -> bool:
        """A sentence while the agent works (DDC_AGENT_ENGINE=sdk): a stop word e-stops; anything else joins the run
        after the current tool. False when it cannot (native engine, or nothing running)."""
        sdk = getattr(self.agent, "sdk", None)
        if not self.busy or sdk is None:
            return False
        if any(w in text for w in STOP_WORDS):
            self.estop()
            return True
        if not sdk.interject(text):
            return False
        if self.speaker:
            self.speaker.clear()  # the user spoke over it: the segments not yet started are stale
        self.emit("user", text=text)
        return True

    def resume(self) -> dict:
        """{"ok", "reason"}: reason (Chinese) says why a failed resume failed; also in the event and run.log."""
        if self.agent is None:
            reason = "控制台还在初始化，几秒后再点"
        elif self.agent.m.resume():
            self.emit("resume")
            return {"ok": True}
        else:
            reason = getattr(self.agent.m, "resume_reason", "") or "恢复失败，机械臂仍在急停"
        log.warning("resume failed: %s", reason)
        self.emit("resume_failed", reason=reason)
        return {"ok": False, "reason": reason}

    def clear_context(self) -> dict:
        """The page's 清空上下文 (owner 12-07): forget the conversation as a fresh start would — the model's history, the
        arm's action log, overheard lines, the last look (the world snapshot, keeping what is in the hand). Refused while a
        sentence runs or waits. The arm, take-over, drawers, alldayrec and the run log stay."""
        a = self.agent
        if a is None:
            return {"ok": False, "error": "控制台还在初始化"}
        if self.busy or not self.inbox.empty():
            return {"ok": False, "error": "正在处理一句话，等它做完再清空（要立刻停就按急停）"}
        n = len(a._history)
        a._history, a._failed_where, a._primed_at = [], set(), -PRIME_S
        a.log.clear()
        self.heard.clear()
        w = a.world
        w.reset()
        with w._lock:
            w.names_before, w._reuse = None, []
        if hasattr(a.fast, "forget"):
            a.fast.forget()
        self.frames.pop("detect", None)
        a.runlog.event("context_cleared", history_messages=n)
        self.emit("context_cleared")
        return {"ok": True}

    def _heard(self, text: str) -> None:
        """Running transcript of the press: a stop word while the arm works halts it at once."""
        if self.busy and self.agent is not None and not self.agent.skills.arm.halted and any(w in text for w in STOP_WORDS):
            self.estop()
        if not self.busy and not self._primed and voice.woke(text):  # once per sentence: the partials repeat it
            self._primed = True
            self.emit("waking", text=text)
            self.inbox.put(PRIME)

    def partial(self, text: str) -> dict:
        """An interim transcript from a mic that is not ours (the worn mic on the X5, 12-07): the name primes a look,
        a stop word halts a moving arm, and a hush word cuts our speech (that mic still hears while we speak)."""
        self._talk = time.monotonic()
        hushed = bool(self.speaking and self.speaker and any(w in text for w in HUSH_WORDS) and self.speaker.hush())
        self._heard(text)
        return {"ok": True, "hushed": hushed}

    def hear(self, text: str, who: str = "") -> dict:
        """A sentence heard at the table (the listener's, or /api/hear's): into the buffer; a stop word e-stops; one that
        calls the arm hands it the conversation since its last round (new round when idle, else joins the running one)."""
        text = text.strip()
        self._talk = time.monotonic()
        self._primed = False  # the sentence is over: the next one may prime again
        if not text:
            return {"ok": False, "error": "empty"}
        if self.speaking:  # our own voice (the mic hears silence then); a script line waits and retries
            return {"ok": False, "speaking": True, "error": "正在播报"}
        stop = any(w in text for w in STOP_WORDS)
        if stop:
            self._heard(text)
        woke = voice.woke(text) and not stop
        now = time.time()
        with self._hear_lock:
            self.heard.append([now, who, text, False])
            self.emit("heard", text=text, who=who, woke=woke)
            if not woke:
                return {"ok": True, "woke": False}
            lines = [h for h in self.heard if not h[3] and now - h[0] <= HEAR_S]
            for h in lines:
                h[3] = True
        convo = "\n".join(time.strftime("%H:%M:%S", time.localtime(t)) + f" {w or '有人'}：{x}" for t, w, x, _ in lines)
        if self.busy or not self.inbox.empty():
            if self.interject("这段时间桌边又说了这些，最后一句叫了你：\n" + convo):
                return {"ok": True, "woke": True, "joined": True}
        self.inbox.put(HEARD_HEAD + "\n" + convo)  # native engine busy: the next round
        return {"ok": True, "woke": True}

    def listen(self, on: bool) -> bool:
        """旁听 on / off: the mic (shared with push-to-talk) streams to the ASR, every sentence to ``hear``."""
        with self._hear_lock:
            if on and self.listener is None:
                li = self.listener = voice.Listener(on_partial=self._heard, mic=self.mic)
                # Only while it is the one on: a closed listener's ASR session still finishes its last sentence (旁听 off, 12-06).
                li.on_sentence = lambda text: self.hear(text) if self.listener is li else None
            elif not on and self.listener is not None:
                self.listener.close()
                self.listener = None
        return self.listener is not None

    def ptt_start(self) -> str | None:
        """Start recording; returns an error message, or None."""
        with self._ptt_lock:
            if self.ptt is not None:
                return "已经在听了"
            if self.speaking:
                return "正在播报，播完再说"  # the mic hears silence while we speak
            try:
                self.ptt = ptt = voice.PushToTalk(self.mic, self._heard)
            except Exception as e:  # noqa: BLE001 - recorder missing or refused: say so, keep serving
                log.exception("push-to-talk start failed")
                return f"录音启动失败：{e}"
        timer = threading.Timer(MAX_PTT_S, self._expire, args=(ptt,))
        timer.daemon = True
        timer.start()
        return None

    def _expire(self, ptt) -> None:
        """A press never released (tab closed, network dropped, focus lost with the space bar down) would hold the
        card and stream to the ASR for good: end it, and do not hand its words to the agent, nobody may be watching."""
        with self._ptt_lock:
            if self.ptt is not ptt:
                return
            self.ptt = None
        try:
            text = ptt.finish()
        except Exception as e:  # noqa: BLE001
            text = f"（识别失败：{e}）"
        log.warning("push-to-talk held over %.0f s, ended without acting: %s", MAX_PTT_S, text)
        self.emit("ptt_expired", text=text)

    def ptt_stop(self) -> dict:
        """Stop recording, recognise, and queue the sentence for the agent like typed text."""
        with self._ptt_lock:
            ptt, self.ptt = self.ptt, None
        if ptt is None:
            return {"ok": False, "error": "没有在录音"}
        try:
            text = ptt.finish()
        except Exception as e:  # noqa: BLE001 - mic or ASR failure: show it, keep serving
            log.exception("push-to-talk failed")
            return {"ok": False, "error": f"语音识别失败：{e}"}
        if not text:
            return {"ok": False, "error": "没听清，请再说一次"}
        if self.busy or not self.inbox.empty():
            if any(w in text for w in STOP_WORDS):
                return {"ok": True, "text": text}  # _heard has stopped the arm
            if self.interject(text):
                return {"ok": True, "text": text}
            return {"ok": False, "text": text, "error": f"听到“{text}”，但机械臂正忙，等这一句做完"}
        self.inbox.put(text)
        return {"ok": True, "text": text}

    def ready_pose(self) -> bool:
        """回到 READY: queued like an utterance, so it never runs beside one (the agent thread drives the arm)."""
        if self.agent is None:
            return False
        self.inbox.put(self._ready_pose)
        return True

    def _ready_pose(self) -> None:
        m = self.agent.m
        try:
            ok = (getattr(m, "recover", None) or m.move_to)("ready")
        except Exception:  # noqa: BLE001 - e.g. ArmError from the real arm: report, keep serving
            log.exception("ready pose failed")
            ok = False
        self.emit("ready_pose" if ok else "ready_pose_failed", arm_status=self.agent.skills.arm.status()["arm_status"])

    def state(self) -> dict:
        a = self.agent
        if a is None:
            return {"ready": False}
        w = a.world
        objects = [{"id": t.id, "name": t.name or "命名中", "position_m": [round(float(v), 3) for v in t.position]} for t in w.objects()]
        # Not a.m.state(): its tcp_pose read can block on a ROS arm, and this runs on every poll; status() never blocks.
        return {"ready": True, "readonly": bool(getattr(a, "readonly", False)), "busy": self.busy, "halted": bool(a.skills.arm.halted),
                "arm_status": a.skills.arm.status()["arm_status"], "holding": w.held is not None, "objects": objects, "version": w.version,
                "cameras_paused": self._paused, "global_cam": getattr(a.skills.overhead, "name", "overhead"),
                "tts": self.tts if self.speaker else None, "speaking": self.speaking, "listening": ptt.partial if (ptt := self.ptt) else None,
                "listen": self.listener is not None}

    def events_after(self, after: int) -> list[dict]:
        with self._lock:
            return self.events[after + 1 :]


def page(backend: str) -> str:
    text, cls = BANNERS[backend]
    return PAGE.replace("{{BANNER}}", text).replace("{{BANNER_CLASS}}", cls)


def console_token(backend: str) -> str | None:
    """Sim and real consoles have separate tokens, so a sim link never opens the real arm."""
    key = "DDC_CONSOLE_TOKEN_SIM" if backend == "sim" else "DDC_CONSOLE_TOKEN_REAL"
    if token := os.environ.get(key):
        return token
    # shortcut: migration fallback to the old shared token; delete once ddc-ops secrets.env has both new keys
    if token := os.environ.get("DDC_CONSOLE_TOKEN"):
        log.warning("%s not set: falling back to DDC_CONSOLE_TOKEN (shared by sim and real; this fallback will be removed)", key)
    return token or None


def make_handler(console: Console, token: str | None, backend: str = "sim"):
    html = page(backend).encode()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # quiet
            pass

        def _authorised(self) -> bool:
            if not token:
                return True
            got = self.headers.get("X-Token") or parse_qs(urlparse(self.path).query).get("token", [""])[0]
            return hmac.compare_digest(got, token)

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code: int = 200) -> None:
            self._send(code, json.dumps(obj, ensure_ascii=False).encode(), "application/json; charset=utf-8")

        def do_GET(self):
            if not self._authorised():
                return self._json({"error": "token"}, 401)
            url = urlparse(self.path)
            if url.path == "/":
                return self._send(200, html, "text/html; charset=utf-8")
            if url.path == "/api/state":
                return self._json(console.state())
            if url.path == "/api/events":
                after = int(parse_qs(url.query).get("after", ["-1"])[0])
                return self._json(console.events_after(after))
            if url.path.startswith("/api/stream/"):  # MJPEG: one long response, a new part whenever the frame changes
                return self._stream(url.path.rsplit("/", 1)[-1])
            if url.path.startswith("/api/frame/"):
                jpg = console.frames.get(url.path.rsplit("/", 1)[-1].removesuffix(".jpg"))
                return self._send(200, jpg, "image/jpeg") if jpg else self._json({"error": "no frame"}, 404)
            return self._json({"error": "not found"}, 404)

        def _stream(self, name: str) -> None:
            if name not in console.views:  # a stream that never sends would never notice its tab closing, and keep the cameras subscribed
                return self._json({"error": "no such view"}, 404)
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            last = None
            with console._lock:
                console.viewers += 1
            try:
                while True:
                    jpg = console.frames.get(name)
                    if jpg is not None and jpg is not last:
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(jpg) + jpg + b"\r\n")
                        self.wfile.flush()
                        last = jpg
                    time.sleep(min(FRAME_PERIOD, 0.5) / 2)
            except (BrokenPipeError, ConnectionResetError):  # viewer closed the tab
                pass
            finally:
                # shortcut: a closed tab is only noticed on the next frame write; if the camera stops sending, a gone viewer still counts
                with console._lock:
                    console.viewers -= 1

        def do_POST(self):
            if not self._authorised():
                return self._json({"error": "token"}, 401)
            path = urlparse(self.path).path
            if path == "/api/estop":
                console.estop()
                return self._json({"ok": True})
            if path == "/api/clear":
                return self._json(console.clear_context())
            if path == "/api/resume":
                return self._json(console.resume())
            if path == "/api/ptt/start":
                err = console.ptt_start()
                return self._json({"ok": not err, **({"error": err} if err else {})}, 409 if err else 200)
            if path == "/api/ptt/stop":
                return self._json(console.ptt_stop())
            if path in ("/api/hear", "/api/listen"):
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n) or b"{}")
                if path == "/api/listen":
                    return self._json({"ok": True, "listen": console.listen(bool(body.get("on")))})
                r = console.hear(str(body.get("text") or ""), str(body.get("who") or ""))
                return self._json(r, 200 if r["ok"] or r.get("speaking") else 400)
            if path == "/api/partial":
                n = int(self.headers.get("Content-Length") or 0)
                return self._json(console.partial(str(json.loads(self.rfile.read(n) or b"{}").get("text") or "")))
            if path == "/api/hush":
                return self._json({"ok": True, "cut": bool(console.speaker and console.speaker.hush())})
            if path == "/api/tts":
                n = int(self.headers.get("Content-Length") or 0)
                console.tts = bool(json.loads(self.rfile.read(n) or b"{}").get("on"))
                return self._json({"ok": True, "tts": console.tts})
            if path == "/api/ready":
                if console.busy or not console.inbox.empty():  # never queued behind an utterance
                    return self._json({"ok": False, "error": "机械臂正忙，等这一句做完"}, 409)
                return self._json({"ok": console.ready_pose()})
            if path == "/api/say":
                n = int(self.headers.get("Content-Length") or 0)
                text = (json.loads(self.rfile.read(n) or b"{}").get("text") or "").strip()
                if not text:
                    return self._json({"ok": False, "error": "empty"}, 400)
                if console.busy or not console.inbox.empty():
                    if console.interject(text):
                        return self._json({"ok": True})
                    return self._json({"ok": False, "error": "机械臂正忙，等这一句做完"}, 409)
                console.inbox.put(text)
                return self._json({"ok": True})
            return self._json({"error": "not found"}, 404)

    return Handler


PAGE = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{{BANNER}} · 有求臂应 控制台</title>
<style>
:root{--bg:#f6f6f4;--card:#fff;--ink:#1d1d1f;--mute:#6b6b70;--line:#dcdce0;--accent:#3b6fd8;--ok:#2f9a57;--bad:#c0392b}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--bg:#121214;--card:#1c1c20;--ink:#ececf0;--mute:#9a9aa3;--line:#34343a;--accent:#6d95ea;--ok:#5cc283;--bad:#ff7a6b}}
:root[data-theme="dark"]{--bg:#121214;--card:#1c1c20;--ink:#ececf0;--mute:#9a9aa3;--line:#34343a;--accent:#6d95ea;--ok:#5cc283;--bad:#ff7a6b}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 -apple-system,"PingFang SC","Microsoft YaHei",sans-serif}
header{display:flex;gap:12px;align-items:center;flex-wrap:wrap;padding:12px 16px;border-bottom:1px solid var(--line)}
h1{font-size:18px;margin:0;flex:1}#status{color:var(--mute);font-size:14px}
button{font:inherit;border:0;border-radius:8px;padding:8px 14px;cursor:pointer}
#estop{background:var(--bad);color:#fff;font-weight:700;padding:10px 22px}#resume,#ready,#clear{background:var(--line);color:var(--ink)}#resume.hot{background:var(--accent);color:#fff;font-weight:700;outline:3px solid var(--accent);outline-offset:2px}#ntnote{font-weight:700}
main{display:grid;grid-template-columns:minmax(0,3fr) minmax(0,2fr);gap:14px;padding:14px 16px}
@media (max-width:820px){main{grid-template-columns:1fr}}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px}
.cams{display:grid;grid-template-columns:2fr 1fr;gap:10px}.cams:has(>div[hidden]){grid-template-columns:1fr}.cams img{width:100%;border-radius:6px;background:#000;display:block}
.side{display:flex;flex-direction:column;gap:8px;min-height:0}.side>div{display:flex;flex-direction:column;min-height:0;flex:1}.side>div[hidden]{display:none}
.cams p,.det p{margin:0 0 4px;font-size:13px;color:var(--mute)}.det{margin-top:10px}.det.off{display:none}.det img{width:100%;border-radius:6px;display:block}
#log{flex:1;min-height:0;overflow-y:auto;font-size:14px}#log div{padding:5px 2px;border-bottom:1px dashed var(--line);overflow-wrap:anywhere}
.user{font-weight:600}.reply{color:var(--accent)}.think{color:var(--mute);font-style:italic}.bad{color:var(--bad)}.okc{color:var(--ok)}
form{display:flex;gap:8px;margin-top:10px}input{flex:1;font:inherit;padding:8px 10px;border:1px solid var(--line);border-radius:8px;background:var(--bg);color:var(--ink);min-width:0}
#send{background:var(--accent);color:#fff}#ptt{background:var(--ok);color:#fff;touch-action:none;user-select:none;-webkit-user-select:none}#ptt.on{background:var(--bad)}
#voice{display:flex;gap:10px;align-items:center;margin-top:8px;font-size:13px;color:var(--mute)}#heard{flex:1;min-width:0;overflow-wrap:anywhere}#objs{font-size:13px;color:var(--mute);margin-top:8px}
#log div{white-space:pre-wrap}.cams>div:first-child{position:relative}#subs{position:absolute;left:8px;right:8px;bottom:8px;font-size:18px;line-height:1.5;color:#fff;pointer-events:none}#subs:empty{display:none}
#subs div{width:fit-content;max-width:100%;margin-top:4px;padding:2px 10px;border-radius:6px;background:rgba(0,0,0,.6)}#subs .who{opacity:.7;font-size:13px;margin-right:8px}#subs .woke{background:#2f6fd8;font-weight:700}
.banner{margin:0;padding:6px 16px;text-align:center;font-weight:700;letter-spacing:2px;color:#fff}.banner.sim{background:#2f6fd8}.banner.real{background:#c0392b}
.banner.live{padding:12px 16px;font-size:22px;background:repeating-linear-gradient(135deg,#c0392b 0 24px,#a52a1f 24px 48px)}
/* one screen (12-07): the page fills the window, the left previews shrink to fit, only the log scrolls */
@media (min-width:821px){body{height:100vh;height:100dvh;display:flex;flex-direction:column;overflow:hidden}
main{flex:1;min-height:0;grid-template-rows:minmax(0,1fr)}main>.card{display:flex;flex-direction:column;min-height:0;overflow:hidden}
.cams{flex:1;min-height:0}.cams>div{display:flex;flex-direction:column;min-height:0}
.cams img{flex:1;min-height:0;height:100%;object-fit:contain}.det img{max-height:28vh;object-fit:contain}
#objs{flex:none;max-height:4.5em;overflow:hidden}}
</style></head><body>
<p class="banner {{BANNER_CLASS}}">{{BANNER}}</p>
<header><h1>有求臂应 · 控制台</h1><span id="status">连接中…</span><span id="ronote" class="bad" hidden>只读：本页不能停机械臂，真机急停请用硬件急停按钮或队友控制端</span><span id="ntnote" class="bad" hidden></span><button id="resume">恢复</button><button id="ready">回到 READY</button><button id="clear">清空上下文</button><button id="hush">别说了</button><button id="estop">急停</button></header>
<main>
<section class="card"><div class="cams"><div><p id="overhead-label">俯拍</p><img id="overhead" alt="俯拍画面"><div id="subs" aria-live="polite"></div></div><div class="side"><div id="wristbox"><p>腕部</p><img id="wrist" alt="腕部画面"></div><div id="depthbox" hidden><p>深度（近红远蓝，黑 = 没读数）</p><img id="depth" alt="深度画面"></div><div id="lookbox" hidden><p>上次 look 的识别</p><img id="look" alt="上次识别结果"></div></div></div>
<div class="det" hidden><p>世界模型（框上是编号和名字置信度，... = 命名中）</p><img id="detect" alt="识别结果"></div>
<div id="objs"></div></section>
<section class="card"><div id="log" aria-live="polite"></div>
<form id="f"><input id="t" placeholder="对机械臂说点什么，例如：桌上有什么？把红色方块递给我" autocomplete="off"><button id="send">发送</button><button type="button" id="ptt" title="按住说话，松开发送（也可按住空格键）。动作中说“停”会急停，但这只是补充，急停请用急停按钮或硬件急停">按住说话</button></form>
<div id="voice"><span id="heard">按住按钮或空格键说话，录音用控制台所在机器的麦克风</span><label title="一直听桌边的对话，说到“小B”才动手，带上最近的对话"><input type="checkbox" id="listen"> 旁听</label><label id="ttsl" hidden><input type="checkbox" id="tts"> 朗读回复</label></div></section>
</main>
<script>
const token=new URLSearchParams(location.search).get('token')||'';
const H={'X-Token':token,'Content-Type':'application/json'};
const q=s=>token?s+(s.includes('?')?'&':'?')+'token='+encodeURIComponent(token):s;
let after=-1;const log=document.getElementById('log');
function line(cls,text){const d=document.createElement('div');d.className=cls;d.textContent=text;log.appendChild(d);log.scrollTop=log.scrollHeight}
const fmt=o=>JSON.stringify(o);
const subs=document.getElementById('subs');
function sub(e,t){const d=document.createElement('div');d.className=e.woke?'woke':'';const w=document.createElement('span');w.className='who';w.textContent=t+' '+(e.who||'');
 d.append(w,e.text);subs.appendChild(d);while(subs.children.length>4)subs.firstChild.remove()}
function show(e){const t=new Date(e.t*1000).toLocaleTimeString();
 if(e.kind==='heard')sub(e,t);
 else if(e.kind==='user')line('user',t+' 你：'+e.text);
 else if(e.kind==='think')line('think','想法：'+e.text);
 else if(e.kind==='tool_start')line('','→ 调用 '+e.name+' '+fmt(e.args));
 else if(e.kind==='tool')line(e.result&&e.result.ok?'okc':'bad','← '+e.name+' '+fmt(e.result));
 else if(e.kind==='preface')line('reply',t+' 机械臂：'+e.text);
 else if(e.kind==='reply')line('reply',t+' 机械臂：'+e.text+'（'+e.seconds+' s）');
 else if(e.kind==='summary')line('think',e.text);
 else if(e.kind==='ptt_expired')line('bad',t+' 按住说话超过 30 秒没有松开，已自动结束，没有交给机械臂：'+e.text);
 else if(e.kind==='estop')line('bad',t+' 已急停');else if(e.kind==='resume')line('okc',t+' 已恢复');else if(e.kind==='resume_failed')line('bad',t+' 恢复失败：'+(e.reason||'仍在急停'));
 else if(e.kind==='ready_pose')line('okc',t+' 已回到 READY');else if(e.kind==='ready_pose_failed')line('bad',t+' 没回到 READY：机械臂 '+e.arm_status);}
async function poll(){try{const ev=await (await fetch(q('/api/events?after='+after),{headers:H})).json();
 if(Array.isArray(ev))for(const e of ev){show(e);after=e.seq}
 const s=await (await fetch(q('/api/state'),{headers:H})).json();
 document.getElementById('status').textContent=(s.readonly?'只读 · ':'')+(!s.ready?'启动中…':s.halted?'已急停':s.busy?'执行中…':'空闲'+(s.holding?' · 手里有东西':''))+(s.arm_status?' · 机械臂 '+s.arm_status:'');
 const nt={NOT_TAKEN_OVER:'机械臂未接管',NOT_CAN_CONTROL:'机械臂控制被切走了',NOT_ENABLED:'电机没使能'}[s.arm_status],nn=document.getElementById('ntnote');
 nn.hidden=!nt;nn.textContent=nt?nt+'，点「恢复」':'';document.getElementById('resume').classList.toggle('hot',!!nt);
 const same=s.global_cam==='wrist';  // one camera: the side shows its depth and the last look instead of a second copy
 if(same&&!s.readonly)document.getElementById('overhead-label').textContent='腕部相机（当全局相机用，每句话先到扫描位拍）';
 document.getElementById('wristbox').hidden=same;document.getElementById('lookbox').hidden=!same;document.querySelector('.det').classList.toggle('off',same);
 if(same&&!depthOn){depthOn=true;document.getElementById('depth').src=q('/api/stream/depth')}
 if(s.readonly){document.getElementById('overhead-label').textContent='腕部相机（实时，只读模式下当桌面相机用）';
  for(const id of ['estop','resume','ready'])document.getElementById(id).hidden=true;document.getElementById('ronote').hidden=false}
 if(s.tts!==null&&s.tts!==undefined){document.getElementById('ttsl').hidden=false;document.getElementById('tts').checked=s.tts}
 if(s.speaking)document.getElementById('status').textContent+=' · 播报中';
 if(s.listen!==undefined&&document.activeElement.id!=='listen')document.getElementById('listen').checked=s.listen;
 if(s.listen)document.getElementById('status').textContent+=' · 旁听中';
 document.getElementById('objs').textContent=s.objects&&s.objects.length?'世界模型 v'+s.version+'：'+s.objects.map(o=>o.id+' '+o.name+' '+o.position_m.join(',')).join('　'):'';
 const dj=q('/api/frame/detect.jpg?'+Date.now());document.getElementById('detect').src=dj;if(same)document.getElementById('look').src=dj;
}catch(e){document.getElementById('status').textContent='连接断开'}}
let depthOn=false;
for(const n of ['overhead','detect','depth']){const i=document.getElementById(n);i.onerror=()=>{i.parentElement.hidden=true};i.onload=()=>{i.parentElement.hidden=false}}
{const l=document.getElementById('look');l.onerror=()=>{l.style.visibility='hidden'};l.onload=()=>{l.style.visibility=''}}
setInterval(poll,700);poll();
for(const n of ['overhead','wrist'])document.getElementById(n).src=q('/api/stream/'+n);  // MJPEG; the browser keeps the connection open
document.getElementById('f').onsubmit=async ev=>{ev.preventDefault();const i=document.getElementById('t');const text=i.value.trim();if(!text)return;
 const r=await (await fetch(q('/api/say'),{method:'POST',headers:H,body:JSON.stringify({text})})).json();if(r.ok)i.value='';else line('bad',r.error)};
const ptt=document.getElementById('ptt'),heard=document.getElementById('heard');let pttP=null;
function pttReset(){ptt.classList.remove('on');ptt.textContent='按住说话'}
async function pttStart(){if(pttP)return;ptt.classList.add('on');ptt.textContent='松开发送';heard.textContent='正在听…';
 const p=pttP=fetch(q('/api/ptt/start'),{method:'POST',headers:H}).then(r=>r.json()).catch(()=>({ok:false,error:'连接断开'}))
  .then(s=>{if(!s.ok){heard.textContent=s.error;pttReset();if(pttP===p)pttP=null}return s})}  // a failed start frees the button at once
async function pttStop(){if(!pttP)return;const p=pttP;pttReset();
 const s=await p;pttP=null;if(!s.ok)return;heard.textContent='识别中…';
 try{const r=await (await fetch(q('/api/ptt/stop'),{method:'POST',headers:H})).json();heard.textContent=r.text?'听到：'+r.text:'';if(!r.ok)line('bad',r.error)}
 catch(e){heard.textContent='连接断开'}}
ptt.onpointerdown=e=>{e.preventDefault();ptt.setPointerCapture(e.pointerId);pttStart()};
ptt.onpointerup=ptt.onpointercancel=pttStop;
addEventListener('blur',pttStop);document.addEventListener('visibilitychange',()=>{if(document.hidden)pttStop()});  // no keyup / pointerup will come
addEventListener('pagehide',()=>{if(pttP)navigator.sendBeacon(q('/api/ptt/stop'))});ptt.oncontextmenu=e=>e.preventDefault();
const typing=()=>document.activeElement&&document.activeElement.tagName==='INPUT'&&document.activeElement.type==='text';
addEventListener('keydown',e=>{if(e.code==='Space'&&!typing()){e.preventDefault();if(!e.repeat)pttStart()}});
addEventListener('keyup',e=>{if(e.code==='Space'&&!typing()){e.preventDefault();pttStop()}});
document.getElementById('listen').onchange=e=>fetch(q('/api/listen'),{method:'POST',headers:H,body:JSON.stringify({on:e.target.checked})});
document.getElementById('tts').onchange=e=>fetch(q('/api/tts'),{method:'POST',headers:H,body:JSON.stringify({on:e.target.checked})});
setInterval(async()=>{if(!pttP)return;try{const s=await (await fetch(q('/api/state'),{headers:H})).json();if(s.listening)heard.textContent='正在听：'+s.listening}catch(e){}},300);
document.getElementById('estop').onclick=()=>fetch(q('/api/estop'),{method:'POST',headers:H});
document.getElementById('clear').onclick=async()=>{if(!confirm('清空当前对话上下文？（对话记录、旁听内容、上次看到的桌面都会忘掉；机械臂状态不变）'))return;
 const r=await (await fetch(q('/api/clear'),{method:'POST',headers:H})).json();if(r.ok){log.textContent='';line('think','（上下文已清空）')}else line('bad',r.error)};
document.getElementById('hush').onclick=()=>fetch(q('/api/hush'),{method:'POST',headers:H});
document.getElementById('resume').onclick=()=>fetch(q('/api/resume'),{method:'POST',headers:H});
document.getElementById('ready').onclick=async()=>{const r=await (await fetch(q('/api/ready'),{method:'POST',headers:H})).json();if(!r.ok)line('bad',r.error||'没能回 READY')};
</script></body></html>
"""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["sim", "real", "ros-readonly", "ros"], default="sim")
    ap.add_argument("--i-am-at-estop", action="store_true", help="--backend ros: someone stands at the arm's e-stop (required to move it)")
    ap.add_argument("--perception", choices=["world", "color", "vlm", "yoloe", "hybrid"],
                    help="world (sim default: world model) | color | vlm (board default) | yoloe | hybrid")
    ap.add_argument("--scene", choices=["default", "tools", "real", "clutter"], default="default")
    ap.add_argument("--seed", type=int, help="--scene clutter layout (default fixed)")
    ap.add_argument("--table", choices=["wood", "black"], help="sim table colour (default black for clutter)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    args = ap.parse_args(argv)
    args.perception = args.perception or ("world" if args.backend == "sim" else "vlm")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(threadName)s %(name)s: %(message)s")
    if args.backend == "ros" and not args.i_am_at_estop:
        ap.error("--backend ros moves the real arm: pass --i-am-at-estop with someone at the e-stop")
    token = console_token(args.backend)
    if args.host not in ("127.0.0.1", "localhost", "::1") and not token:
        ap.error(f"listening beyond localhost moves a real arm: set DDC_CONSOLE_TOKEN_{'SIM' if args.backend == 'sim' else 'REAL'} first")

    def build():
        from .assistant import build_agent
        from .backend import open_rig
        from .runlog import RunLog

        return build_agent(open_rig(args.backend, scene=args.scene, seed=args.seed, table=args.table, confirm_motion=args.i_am_at_estop), args.perception, runlog=RunLog.create())

    console = Console(build, tts=True)
    if os.environ.get("DDC_LISTEN", "off") == "on":
        console.listen(True)
        log.info("listening (旁听) on: sentences that call 小B start a round")
    if platform.system() == "Linux" and not os.environ.get("DDC_AUDIO_IN"):
        log.warning("DDC_AUDIO_IN unset: arecord records from the default card (card 0), not the USB card; set e.g. plughw:1,0 (`arecord -l`)")
    log.info("voice: capture %s, playback %s", " ".join(voice.record_command()), os.environ.get("DDC_AUDIO_OUT") or "default device")
    if os.environ.get("ALLDAYREC_UPLOAD_URL") and os.environ.get("ALLDAYREC_UPLOAD_TOKEN"):
        voice.Uploader(console.mic, os.environ["ALLDAYREC_UPLOAD_URL"], os.environ["ALLDAYREC_UPLOAD_TOKEN"])
        log.info("mic always on, uploading to alldayrec as %s", voice.Uploader.DEVICE)
    threading.Thread(target=console.run, name="rig", daemon=True).start()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(console, token, args.backend))
    log.info("console: http://%s:%s/%s", args.host, args.port, "?token=<token>" if token else "")
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
