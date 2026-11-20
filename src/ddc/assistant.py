"""Run the workbench assistant.

    python -m ddc.assistant --backend sim -c "红色方块在哪？指给我看" -c "把它递给我"   # scripted
    python -m ddc.assistant --backend sim --text                                       # type commands
    python -m ddc.assistant --backend real --voice --tts                                # push-to-talk

Env: DDC_LLM_* / DDC_VLM_* (LLM + vision), DASHSCOPE_API_KEY (speech), ALLDAYREC_* (memory).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import poses
from .agent import LLM, Agent
from .backend import open_rig
from .perception import ColorDetector
from .skills import Skills


def build_agent(rig, detector: str) -> Agent:
    if detector == "vlm":
        from .vlm import VLMDetector

        det = VLMDetector.from_env()
    else:
        det = ColorDetector()
    skills = Skills(rig.arm, rig.cameras["overhead"], rig.T_base_overhead(), det, wrist=rig.cameras.get("wrist"), poses=poses.load())
    memory = None
    try:
        from .memory import AlldayrecMemory

        memory = AlldayrecMemory.from_env()
    except (ImportError, RuntimeError):
        pass
    agent = Agent(skills, LLM.from_env(), memory=memory)
    agent.on_tool = lambda name, args, res: print(f"  [{name}] {json.dumps(args, ensure_ascii=False)} -> {json.dumps(res, ensure_ascii=False)}", flush=True)
    return agent


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["sim", "real"], default="sim")
    ap.add_argument("--detector", choices=["vlm", "color"], default="vlm")
    ap.add_argument("-c", "--command", action="append", default=[], help="utterance to run (repeatable)")
    ap.add_argument("-w", "--wav", action="append", default=[], type=Path, help="16 kHz mono WAV to transcribe as a command")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--text", action="store_true", help="read commands from stdin")
    mode.add_argument("--voice", action="store_true", help="push-to-talk microphone input")
    ap.add_argument("--tts", action="store_true", help="speak replies")
    ap.add_argument("--record", type=Path, help="sim only: write a third-person MP4 of the session")
    args = ap.parse_args(argv)

    rig = open_rig(args.backend)
    recorder = None
    try:
        if args.record and rig.world is not None:
            from .demo import Recorder

            args.record.parent.mkdir(parents=True, exist_ok=True)
            recorder = Recorder(rig.world, args.record)
        if rig.world is not None:
            rig.world.settle(0.3)
        agent = build_agent(rig, args.detector)
        speak = None
        if args.tts:
            from .voice import speak
        listen = None
        if args.voice:
            from .voice import listen_push_to_talk as listen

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
                while True:
                    try:
                        text = listen()
                    except RuntimeError as e:  # mic or network hiccup: report and keep listening
                        print(f"(语音出错: {e})")
                        continue
                    if text:
                        yield text

        for text in utterances():
            print(f"> {text}", flush=True)
            reply = agent.handle(text)
            print(f"< {reply}", flush=True)
            if speak:
                speak(reply)
        return 0
    except KeyboardInterrupt:
        return 0
    finally:
        if recorder:
            recorder.close()
        rig.close()


if __name__ == "__main__":
    raise SystemExit(main())
