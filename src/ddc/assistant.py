"""Run the workbench assistant.

    python -m ddc.assistant --backend sim -c "红色方块在哪？指给我看" -c "把它递给我"      # sim default: --perception world
    python -m ddc.assistant --backend sim --scene tools --perception vlm -c "找黄色尖嘴钳"  # old: whole-frame VLM per question
    python -m ddc.assistant --backend sim --text
    python -m ddc.assistant --backend real --perception hybrid -c "杯子在哪"               # S100P: YOLOE + vision LLM
    python -m ddc.assistant --backend ros-readonly --perception hybrid -c "桌上有什么"     # S100P beside the ROS stack: look only
    python -m ddc.assistant --backend ros --i-am-at-estop --perception hybrid --text     # S100P through the ROS driver: moves the arm (docs/real-arm.md)
    python -m ddc.assistant --backend real --voice --tts
    python -m ddc.assistant --backend real --voice --wake 小臂 --tts                     # only "小臂 ..." sentences
    python -m ddc.assistant --backend real --ptt --tts                                  # push-to-talk

E-stop while the arm moves: say "停" (with --voice), or Ctrl+C. Say or type "恢复" to move again.

--perception: world = 世界模型 (YOLOE fast layer + background naming); color / vlm / yoloe / hybrid = the
detector looks on demand when the Agent asks.
--overview (env DDC_OVERVIEW): which camera the world model's global view comes from. overhead = the
overhead camera with the arm parked out of its view (default whenever the rig has one: sim, real, and ros once
calib/handeye.json has overhead_markers, overhead_tapes or T_base_overhead; with overhead_markers the 335's pose is solved
live from the ArUco markers (markers.py, the tapes as a fallback), with overhead_tapes from the two red tapes on the base plate, and if they cannot be found at start the global view falls back to wrist); wrist = the arm's wrist camera from the taught "scan" pose at the start
of every utterance (default on a rig without the overhead camera). DDC_CLOSEUP=on|off (default on): the close-up look before each grasp.
Every run logs to runs/<time>/ (see ddc.runlog; replay with ``python -m ddc.trace runs/<time>``).

Env: DDC_LLM_* / DDC_VLM_* (LLM + vision), DDC_NAMER_MODEL (slow-layer model, default qwen4-max),
DDC_FAST (world-mode fast layer: yoloe, default, geometry = depth occupancy first, or catalog = the predefined item list
(calib/catalog.json, DDC_CATALOG; model DDC_CATALOG_MODEL, default qwen4-max) found by a vision LLM in the background),
DASHSCOPE_API_KEY (speech), ALLDAYREC_* (memory).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import queue
import sys
import threading
import time
from pathlib import Path

from . import poses, voice
from .agent import LLM, STOP_WORDS, Agent, _env_xsl, spoken
from .backend import open_rig
from .drawers import ROUTINES_PATH, TAUGHT_ROUTINES_PATH, DrawerBox, DrawerSkills, Inventory, load_routines
from .perception import ColorDetector
from .runlog import RunLog
from .skills import Skills

log = logging.getLogger(__name__)
PERCEPTIONS = ["world", "color", "vlm", "yoloe", "hybrid"]
OVERVIEWS = ["wrist", "overhead"]


RESUME_WORDS = ("恢复", "继续")
MAX_AGE = 10.0  # s: a sentence that waited longer (the arm was busy) is stale, drop it


class Session:
    """One utterance at a time through the agent, with an e-stop that works from any thread."""

    def __init__(self, agent: Agent, speak=None, listener=None):
        self.agent, self.speak, self.listener = agent, speak, listener
        self.arm = agent.skills.arm  # halted flag only; stop / resume go through L1 (agent.m)
        self.busy = threading.Event()
        self._ack: threading.Thread | None = None
        agent.on_preface = self._preface

    def on_partial(self, text: str) -> None:
        """Listener hook: a stop word while the arm works halts it at once."""
        if self.busy.is_set() and not self.arm.halted and any(w in text for w in STOP_WORDS):
            self.estop(f"听到“{text}”")

    def estop(self, why: str) -> None:
        self.agent.m.stop()
        log.warning("急停: %s。说或输入“恢复”后继续", why)

    def say(self, text: str) -> None:
        print(f"< {text}", flush=True)  # shown whole; only its spoken part is said
        if self.speak and (text := spoken(text)):
            self._muted(self.speak, text)

    def _muted(self, fn, *a) -> None:
        if self.listener:
            self.listener.muted.set()
        try:
            fn(*a)
        finally:
            if self.listener:
                self.listener.muted.clear()

    def _preface(self, text: str) -> None:
        """The agent's line before its first tool: spoken while the tools run; the reply waits for it (handle)."""
        print(f"< {text}", flush=True)
        if self.speak and (text := spoken(text)):
            self._ack = threading.Thread(target=self._muted, args=(self.speak, text), daemon=True)
            self._ack.start()

    def handle(self, text: str) -> None:
        print(f"> {text}", flush=True)
        if self.arm.halted:
            if any(w in text for w in RESUME_WORDS):
                if self.agent.drawers and self.agent.drawers.faulted:
                    self.say("抽屉动作中断，不能语音恢复。请人工复位后重启。")
                    return
                self.say("好的，恢复了。" if self.agent.m.resume() else "没能恢复，机械臂还在急停，请检查机械臂。")
            else:
                log.info("已急停，忽略：%s（说“恢复”继续）", text)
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
            log.error("大模型调用失败: %s: %s", type(e).__name__, e)
            reply = "抱歉，我的大脑暂时连不上网络，请再说一次。"
        finally:
            self.busy.clear()
        summary = getattr(self.agent, "summary", None) or {"text": f"耗时 {time.monotonic() - t0:.1f} s"}
        print(f"  ({summary['text']})", flush=True)
        if self._ack:
            self._ack.join()
        if reply:
            self.say(reply)
        else:
            log.info("不是对我说的，忽略")


def listen_loop(listener, wake: str | None):
    """Sentences from the continuous listener, minus stale ones and (with ``wake``) unaddressed ones."""
    while True:
        try:
            t, text = listener.sentences.get(timeout=0.5)
        except queue.Empty:
            continue
        if time.monotonic() - t > MAX_AGE:
            log.info("太久之前的话，忽略: %s", text)
        elif len(text) < 2:
            continue  # "嗯", "啊"
        elif wake and not (voice.woke(text) if wake == "小臂" else wake in text) and not any(w in text for w in RESUME_WORDS):
            log.info("没叫“%s”，忽略: %s", wake, text)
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
            log.warning("视觉大模型不可用，改用颜色识别: %s", e)
            dets = []
        return dets or self.backup.detect(rgb, query)


def build_agent(rig, perception: str, *, arm_poses=None, drawer_routines=None, runlog: RunLog | None = None,
                overview: str | None = None) -> Agent:
    """``perception``: one of PERCEPTIONS. ``overview``: one of OVERVIEWS (else env DDC_OVERVIEW, else overhead when
    the rig has that camera and wrist otherwise: 主人 2026-12-06「我们还是会用 335 看全局，…现在是让臂上的摄像头去看一下」,
    the ros rigs get the 335 once it is calibrated); wrist applies to the world model on an arm that
    may move (not read-only, not drawer mode). Model calls go through ``runlog`` (llm.jsonl), tagged by purpose."""
    overview = overview or os.environ.get("DDC_OVERVIEW") or ("overhead" if "overhead" in rig.cameras else "wrist")
    if overview not in OVERVIEWS:
        raise ValueError(f"overview must be one of {OVERVIEWS}, got {overview!r}")
    if overview not in rig.cameras:  # only an explicit choice gets here: the default picks a camera the rig has
        raise SystemExit(f"全局视角 {overview}：{rig.backend} 没有这台相机（有 {sorted(rig.cameras)}）"
                         + ("；335 要先标定 python -m ddc.calibrate overhead --via-wrist" if overview == "overhead" else ""))
    live = rig.cameras.get("overhead")
    if overview == "overhead" and hasattr(live, "register") and not live.register():
        # The 335 is placed from the base-plate tapes (tapes.py): not seen now (moved, covered) -> the wrist camera.
        if "wrist" not in rig.cameras:
            raise SystemExit(f"335 配准不上（{live.registration.quality}），也没有腕部相机可替")
        log.warning("335 配准不上（%s）：全局视角改用腕部相机", live.registration.quality)
        overview = "wrist"
    close_up = os.environ.get("DDC_CLOSEUP", "on")
    if close_up not in ("on", "off"):
        raise ValueError(f"DDC_CLOSEUP must be on or off, got {close_up!r}")
    wrist_cam = rig.cameras.get("wrist")
    moving = rig.backend != "ros-readonly"
    scan = perception == "world" and overview == "wrist" and wrist_cam is not None and drawer_routines is None and moving
    if _env_xsl() and rig.backend == "ros" and (perception != "world" or os.environ.get("DDC_FAST") != "catalog"):
        raise SystemExit("DDC_PROFILE=xsl 的 look 是清单识别的快照：用 --perception world 和 DDC_FAST=catalog")
    rl = runlog or RunLog()
    if perception in ("world", "vlm", "hybrid"):
        from .vlm import VLMDetector

        def vlm(purpose: str, **kw) -> VLMDetector:
            return VLMDetector.from_env(transport=rl.transport(purpose), **kw)
    if perception == "world":
        det = vlm("inspect")  # only inspect() asks a detector in world mode: the wrist close-up
    elif perception == "vlm":
        det = FallbackDetector(vlm("detect"), ColorDetector())
    elif perception == "yoloe":  # RDK S100P BPU only
        from .yoloe import YoloeDetector

        det = YoloeDetector()
    elif perception == "hybrid":  # YOLOE finds and segments, the vision LLM picks and names
        from .yoloe import HybridDetector, YoloeDetector

        det = HybridDetector(YoloeDetector(), vlm("detect"))
    else:
        det = ColorDetector()
    if arm_poses is None:
        arm_poses = poses.load(include_sim_handover=rig.backend == "sim")
    if scan and "scan" not in arm_poses:
        raise SystemExit(f"{poses.DEFAULT_PATH} 缺少示教点 scan（腕部相机当全局时每句话先到这里看桌面）：先在真机上示教"
                         "（python -m ddc.poses record scan），或用 --overview overhead")
    # The global view: the overhead camera, or the wrist camera (from the scan pose when the arm may move), its pose
    # from the flange on every frame (Rig.T_base_wrist).
    wrist_global = overview == "wrist"
    T_wrist = rig.T_base_wrist() if wrist_cam is not None and (wrist_global or (perception == "world" and moving)) else None
    view, T_view = (wrist_cam, T_wrist) if wrist_global else (rig.cameras["overhead"], rig.T_base_overhead())
    skills = Skills(rig.arm, view, T_view, det, wrist=wrist_cam if moving else None, poses=arm_poses,
                    T_base_wrist=T_wrist if perception == "world" and moving else None)
    memory = None
    try:
        from .memory import AlldayrecMemory

        memory = AlldayrecMemory.from_env()
    except (ImportError, RuntimeError):
        pass
    agent = Agent(skills, LLM.from_env(transport=rl.transport("agent")), memory=memory, readonly=rig.backend == "ros-readonly", runlog=rl,
                  close_up=close_up == "on", poses_file=None if rig.backend == "sim" else poses.DEFAULT_PATH)  # sim: save_pose in memory only
    agent.world.listeners.append(rl.world)
    if perception == "world":
        from .world import Namer, YoloeFastPerception
        from .yoloe import YoloeDetector

        # 快层: YOLOE on the board's BPU, the same model as ONNX in the sim (仿真只模拟硬件: no segmentation rendering);
        # DDC_FAST=geometry: depth occupancy finds the objects, YOLOE only splits touching ones and adds flat ones.
        # DDC_FAST=catalog: the predefined item list (calib/catalog.json; the sim's from its scene objects) is what can be on
        # the bench, one vision-LLM call in the background finds them; the height map stays for avoiding and changes.
        fast = os.environ.get("DDC_FAST", "yoloe")
        kw = {}
        if fast == "geometry":
            from .geomperception import GeometryFastPerception as fast_layer
        elif fast == "yoloe":
            fast_layer = YoloeFastPerception
        elif fast == "catalog":
            from . import catalog
            from .catalog import CatalogFastPerception as fast_layer

            if rig.world is not None:  # sim: the scene's objects are its catalog (as calib/catalog.json is the bench's)
                objs = [(o.name, tuple(2 * v for v in (o.size if o.shape != "cylinder" else (o.size[0], o.size[0], o.size[1]))))
                        for o in rig.world.cfg.objects]
                entries = catalog.for_scene(objs)
            else:
                entries = catalog.load(os.environ.get("DDC_CATALOG", catalog.DEFAULT_PATH))
            finder = vlm("catalog")
            finder.model = os.environ.get("DDC_CATALOG_MODEL", "qwen4-max")
            kw = {"vlm": finder, "entries": entries}
        else:
            raise SystemExit(f"DDC_FAST must be geometry, yoloe or catalog, not {fast!r}")
        agent.fast = fast_layer(agent.world, view, YoloeDetector(), skills.T_base_overhead, rig.arm, skills.ws, **kw)
        if fast == "catalog" and agent.xsl:  # teammate mode: two entries at one spot are one object (12-07 04:13 卷尺/焊锡膏)
            agent.fast.same_spot_m = catalog.SAME_SPOT_M
        agent.scan_pose = "scan" if scan else None
        agent.resolver = vlm("resolve")
        if fast != "catalog":  # catalog items come named
            namer = vlm("namer")
            namer.model = os.environ.get("DDC_NAMER_MODEL", "qwen4-max")
            agent.namer = Namer(agent.world, namer).start()
        if rig.backend != "ros":  # the real arm moves only after the operator's take-over (恢复)
            skills.go_pose(agent.scan_pose or "park")  # first look: from the scan pose, or with the arm out of the overhead's view
        if rig.backend != "ros" or not agent.scan_pose:  # ros + wrist: the first utterance's scan is the first look
            agent.fast.step()  # the slow layer starts naming what is on the bench right away
    if drawer_routines is not None:
        agent.drawers = DrawerSkills(skills, DrawerBox(), drawer_routines, Inventory())
        if not agent.drawers.available():
            path = TAUGHT_ROUTINES_PATH if rig.backend == "real" else ROUTINES_PATH
            raise SystemExit(f"no paired drawer routines in {path}; teach on the real arm or run drawer_plan write for sim")
    agent.on_tool = lambda name, args, res: log.info("[%s] %s -> %s", name, json.dumps(args, ensure_ascii=False), json.dumps(res, ensure_ascii=False))
    return agent


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["sim", "real", "ros-readonly", "ros"], default="sim")
    ap.add_argument("--i-am-at-estop", action="store_true", help="--backend ros: someone stands at the arm's e-stop (required to move it)")
    ap.add_argument("--perception", choices=PERCEPTIONS,
                    help="world (sim default: world model) | color | vlm (board default) | yoloe | hybrid")
    ap.add_argument("--scene", choices=["default", "tools", "real", "clutter"], default="default", help="sim tabletop: default blocks, detailed 2026-11-27 tools, real-object meshes, or a messy desk of 26 real objects")
    ap.add_argument("--seed", type=int, help="--scene clutter layout (default fixed)")
    ap.add_argument("--table", choices=["wood", "black"], help="sim table colour; black = the venue desk (default for clutter)")
    ap.add_argument("--overview", choices=OVERVIEWS, help="global view for --perception world (env DDC_OVERVIEW; default overhead if the rig has it, else wrist)")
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
    args.perception = args.perception or ("world" if args.backend == "sim" else "vlm")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    arm_poses = drawer_routines = None
    if args.drawers and args.backend == "real":
        if not args.confirm_drawer_start:
            ap.error("real drawer mode requires --confirm-drawer-start")
        # open_rig enables the real arm; check the taught configuration before connecting.
        drawer_routines = load_routines(TAUGHT_ROUTINES_PATH)
        arm_poses = poses.load(include_sim_handover=False)
        if "hand_over" not in arm_poses and any("pick" in actions for actions in drawer_routines.values()):
            raise SystemExit(f"real drawer pick requires a taught hand_over pose in {poses.DEFAULT_PATH}")

    rig = open_rig(args.backend, drawers=args.drawers, scene=args.scene, seed=args.seed, table=args.table, confirm_motion=args.i_am_at_estop)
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
        agent = build_agent(rig, args.perception, arm_poses=arm_poses, drawer_routines=drawer_routines, runlog=RunLog.create(),
                            overview=args.overview)
        if agent.fast is not None:
            t0 = time.monotonic()
            done = agent.world.wait_named(60)
            agent._world_note()  # the planner's verdicts ready before the first utterance (cached per world version)
            log.info("慢层命名%s，用时 %.1f s：%s", "完成" if done else "超时", time.monotonic() - t0,
                     "，".join(f"{t.id}={t.name or '命名中'}" for t in agent.world.objects()))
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
                        log.warning("语音出错: %s", e)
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
