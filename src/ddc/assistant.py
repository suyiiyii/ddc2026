"""Run the workbench assistant.

    python -m ddc.assistant --backend sim -c "红色方块在哪？指给我看" -c "把它递给我"
    python -m ddc.assistant --backend sim --scene tools --detector vlm -c "找黄色尖嘴钳"
    python -m ddc.assistant --backend sim --text
    python -m ddc.assistant --backend real --detector hybrid -c "杯子在哪"               # S100P: YOLOE + vision LLM
    python -m ddc.assistant --backend ros-readonly --detector hybrid -c "桌上有什么"     # S100P beside the ROS stack: look only
    python -m ddc.assistant --backend real --voice --tts
    python -m ddc.assistant --backend real --voice --wake 小臂 --tts                     # only "小臂 ..." sentences
    python -m ddc.assistant --backend real --ptt --tts                                  # push-to-talk

E-stop while the arm moves: say "停" (with --voice), or Ctrl+C. Say or type "恢复" to move again.

Env: DDC_LLM_* / DDC_VLM_* (LLM + vision), DASHSCOPE_API_KEY (speech), ALLDAYREC_* (memory).
"""

from __future__ import annotations

import argparse
import json
import queue
import sys
import threading
import time
from pathlib import Path

from . import poses
from .agent import LLM, Agent
from .backend import open_rig
from .drawers import ROUTINES_PATH, TAUGHT_ROUTINES_PATH, DrawerBox, DrawerSkills, Inventory, load_routines
from .perception import ColorDetector
from .skills import Skills


STOP_WORDS = ("停", "别动", "stop", "Stop", "STOP")
RESUME_WORDS = ("恢复", "继续")
# shortcut: ASR hears "小臂" as these homophones (seen live: 小B); add a DashScope hotword list if it drifts
WAKE_ALIASES = {"小臂": ("小臂", "小B", "小b", "小比", "小碧", "小必", "小贝", "小背")}
MAX_AGE = 10.0  # s: a sentence that waited longer (the arm was busy) is stale, drop it


class Session:
    """One utterance at a time through the agent, with an e-stop that works from any thread."""

    def __init__(self, agent: Agent, speak=None, listener=None):
        self.agent, self.speak, self.listener = agent, speak, listener
        self.arm = agent.skills.arm
        self.busy = threading.Event()
        self._ack: threading.Thread | None = None
        if speak:
            agent.on_tool_start = self._acknowledge

    def on_partial(self, text: str) -> None:
        """Listener hook: a stop word while the arm works halts it at once."""
        if self.busy.is_set() and not self.arm.halted and any(w in text for w in STOP_WORDS):
            self.estop(f"听到“{text}”")

    def estop(self, why: str) -> None:
        self.arm.stop()
        print(f"  (急停: {why}。说或输入“恢复”后继续)", flush=True)

    def say(self, text: str) -> None:
        print(f"< {text}", flush=True)
        if self.speak:
            self._muted(self.speak, text)

    def _muted(self, fn, *a) -> None:
        if self.listener:
            self.listener.muted.set()
        try:
            fn(*a)
        finally:
            if self.listener:
                self.listener.muted.clear()

    def _acknowledge(self, name: str, args: dict) -> None:
        if self._ack is None:  # once per command, while the first tool runs
            phrase = {"recall": "我想想。"}.get(name, "好，我看一下。" if name in ("look", "point", "inspect", "pick") else "好的。")
            self._ack = threading.Thread(target=self._muted, args=(self.speak, phrase), daemon=True)
            self._ack.start()

    def handle(self, text: str) -> None:
        print(f"> {text}", flush=True)
        if self.arm.halted:
            if any(w in text for w in RESUME_WORDS):
                if self.agent.drawers and self.agent.drawers.faulted:
                    self.say("抽屉动作中断，不能语音恢复。请人工复位后重启。")
                    return
                self.arm.resume()
                self.say("好的，恢复了。")
            else:
                print("  (已急停，忽略；说“恢复”继续)", flush=True)
            return
        self._ack = None
        self.busy.set()
        t0 = time.monotonic()
        try:
            reply = self.agent.handle(text)
        except KeyboardInterrupt:
            self.estop("Ctrl+C")
            reply = "已急停。"
        except Exception as e:  # noqa: BLE001 - LLM down: say so and keep the session alive
            print(f"  (大模型调用失败: {type(e).__name__}: {e})", flush=True)
            reply = "抱歉，我的大脑暂时连不上网络，请再说一次。"
        finally:
            self.busy.clear()
        steps = ", ".join(f"{k} {v:.1f}s" for k, v in self.agent.timings)
        print(f"  (耗时 {time.monotonic() - t0:.1f}s: {steps})", flush=True)
        if self._ack:
            self._ack.join()
        if reply:
            self.say(reply)
        else:
            print("  (不是对我说的，忽略)", flush=True)


def listen_loop(listener, wake: str | None):
    """Sentences from the continuous listener, minus stale ones and (with ``wake``) unaddressed ones."""
    while True:
        try:
            t, text = listener.sentences.get(timeout=0.5)
        except queue.Empty:
            continue
        if time.monotonic() - t > MAX_AGE:
            print(f"(太久之前的话，忽略: {text})", flush=True)
        elif len(text) < 2:
            continue  # "嗯", "啊"
        elif wake and not any(w in text for w in (*WAKE_ALIASES.get(wake, (wake,)), *RESUME_WORDS)):
            print(f"(没叫“{wake}”，忽略: {text})", flush=True)
        else:
            yield text


class FallbackDetector:
    """VLM first; on a network/API error or no match, the offline colour detector (it only answers
    queries that name a colour, so it cannot invent a screwdriver)."""

    def __init__(self, primary, backup):
        self.primary, self.backup = primary, backup

    def detect(self, rgb, query):
        try:
            dets = self.primary.detect(rgb, query)
        except RuntimeError as e:  # VLMError
            print(f"  (视觉大模型不可用，改用颜色识别: {e})", flush=True)
            dets = []
        return dets or self.backup.detect(rgb, query)


def build_agent(rig, detector: str, *, arm_poses=None, drawer_routines=None) -> Agent:
    if detector == "vlm":
        from .vlm import VLMDetector

        det = FallbackDetector(VLMDetector.from_env(), ColorDetector())
    elif detector == "yoloe":  # RDK S100P BPU only
        from .yoloe import YoloeDetector

        det = YoloeDetector()
    elif detector == "hybrid":  # YOLOE finds and segments, the vision LLM picks and names
        from .vlm import VLMDetector
        from .yoloe import HybridDetector, YoloeDetector

        det = HybridDetector(YoloeDetector(), VLMDetector.from_env())
    else:
        det = ColorDetector()
    if arm_poses is None:
        arm_poses = poses.load(include_sim_handover=rig.backend == "sim")
    skills = Skills(rig.arm, rig.cameras["overhead"], rig.T_base_overhead(), det, wrist=rig.cameras.get("wrist"),
                    poses=arm_poses)
    memory = None
    try:
        from .memory import AlldayrecMemory

        memory = AlldayrecMemory.from_env()
    except (ImportError, RuntimeError):
        pass
    agent = Agent(skills, LLM.from_env(), memory=memory, readonly=rig.backend == "ros-readonly")
    if drawer_routines is not None:
        agent.drawers = DrawerSkills(skills, DrawerBox(), drawer_routines, Inventory())
        if not agent.drawers.available():
            path = TAUGHT_ROUTINES_PATH if rig.backend == "real" else ROUTINES_PATH
            raise SystemExit(f"no paired drawer routines in {path}; teach on the real arm or run drawer_plan write for sim")
    agent.on_tool = lambda name, args, res: print(f"  [{name}] {json.dumps(args, ensure_ascii=False)} -> {json.dumps(res, ensure_ascii=False)}", flush=True)
    return agent


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["sim", "real", "ros-readonly"], default="sim")
    ap.add_argument("--detector", choices=["vlm", "color", "yoloe", "hybrid"], default="vlm")
    ap.add_argument("--scene", choices=["default", "tools", "real"], default="default", help="sim tabletop: default blocks, detailed 2026-11-27 tools, or real-object meshes")
    ap.add_argument("-c", "--command", action="append", default=[], help="utterance to run (repeatable)")
    ap.add_argument("-w", "--wav", action="append", default=[], type=Path, help="16 kHz mono WAV to transcribe as a command")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--text", action="store_true", help="read commands from stdin")
    mode.add_argument("--voice", action="store_true", help="listen continuously; the LLM decides what was meant for it")
    mode.add_argument("--ptt", action="store_true", help="push-to-talk microphone input")
    ap.add_argument("--wake", help='with --voice: only handle sentences containing this word, e.g. 小臂')
    ap.add_argument("--tts", action="store_true", help="speak replies")
    ap.add_argument("--record", type=Path, help="sim only: write a third-person MP4 of the session")
    ap.add_argument("--drawers", action="store_true", help="drawer-only mode; use sim or separately taught drawer keyframes")
    ap.add_argument("--confirm-drawer-start", action="store_true", help="real drawer mode: operator verified ready pose, empty gripper and all drawers closed")
    args = ap.parse_args(argv)
    arm_poses = drawer_routines = None
    if args.drawers and args.backend == "real":
        if not args.confirm_drawer_start:
            ap.error("real drawer mode requires --confirm-drawer-start")
        # open_rig enables the real arm; check the taught configuration before connecting.
        drawer_routines = load_routines(TAUGHT_ROUTINES_PATH)
        arm_poses = poses.load(include_sim_handover=False)
        if "hand_over" not in arm_poses and any("pick" in actions for actions in drawer_routines.values()):
            raise SystemExit(f"real drawer pick requires a taught hand_over pose in {poses.DEFAULT_PATH}")

    rig = open_rig(args.backend, drawers=args.drawers, scene=args.scene)
    recorder = listener = None
    try:
        if args.record and rig.world is not None:
            from .demo import Recorder

            args.record.parent.mkdir(parents=True, exist_ok=True)
            recorder = Recorder(rig.world, args.record, azimuth=315 if args.drawers else 215)
        if rig.world is not None:
            rig.world.settle(0.3)
        if args.drawers and args.backend == "sim":
            drawer_routines = load_routines(ROUTINES_PATH)
        agent = build_agent(rig, args.detector, arm_poses=arm_poses, drawer_routines=drawer_routines)
        agent.overhear = args.voice and not args.wake
        speak = None
        if args.tts:
            from .voice import speak
        session = Session(agent, speak)
        if args.voice:
            from .voice import Listener

            listener = session.listener = Listener(on_partial=session.on_partial)
            print("(持续收音中；机械臂动作时说“停”急停)", flush=True)

        def utterances():
            yield from args.command
            for path in args.wav:
                import wave

                from .voice import transcribe

                with wave.open(str(path)) as w:
                    text = transcribe(w.readframes(w.getnframes()), w.getframerate())
                print(f"(听到: {text})")
                yield text
            if args.text:
                for line in sys.stdin:
                    if line.strip():
                        yield line.strip()
            elif args.voice:
                yield from listen_loop(listener, args.wake)
            elif args.ptt:
                from .voice import listen_push_to_talk

                while True:
                    try:
                        text = listen_push_to_talk()
                    except RuntimeError as e:  # mic or network hiccup: report and keep listening
                        print(f"(语音出错: {e})")
                        continue
                    if text:
                        yield text

        for text in utterances():
            session.handle(text)
        return 0
    except KeyboardInterrupt:
        return 0
    finally:
        if listener:
            listener.close()
        if recorder:
            recorder.close()
        rig.close()


if __name__ == "__main__":
    raise SystemExit(main())
