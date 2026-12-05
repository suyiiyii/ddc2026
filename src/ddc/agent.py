"""The workbench assistant: an LLM with tool calls over ``Skills``.

One ``handle(utterance)`` call runs the tool loop and returns a short Chinese reply for TTS. The LLM
is any OpenAI-compatible /chat/completions endpoint with function calling (``DDC_LLM_*``, falling
back to ``DDC_VLM_*``); tests inject a scripted transport.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from . import poses
from .drawers import DrawerSkills
from .manipulator import Manipulator
from .perception import Located
from .skills import Skills
from .vlm import Transport, _http_post

SYSTEM = """你是焊接/装配工作台上的机械臂助手"小臂"，队友用语音和你说话。
你能用工具在桌面上找东西、用夹爪指给人看、用腕部相机拍特写、抓起来递给人、放回原处，还能查队友刚才的对话记录。
规则：
- 涉及桌上物体时必须调用工具，不要凭空回答位置。工具参数里用简短的中文描述物体（颜色、形状、用途），例如"红色方块""螺丝刀"。
- 不确定桌上有什么、或要从几样东西里挑时，先调用 look 看物品清单，再用清单里的编号（如 "A"）作为 query 调用 point / photo / pick。
- 一次只处理用户这句话要求的事；需要几步就依次调用几个工具。
- 工具失败时如实告诉用户原因，不要编造成功。
- 回复会被语音播报：一到两句中文，口语化，不要列表、不要 markdown、不要报坐标数字。"""

IGNORE = "<忽略>"
OVERHEAR = f"""
- 你在持续收音，会听到队友之间的闲聊，转写可能有错字。只有当这句话是对你说的（叫了"小臂"，或明显是要机械臂做事、在问你问题）才处理；否则不要调用工具，只回复 {IGNORE}"""

TOOLS = [
    ("look", "看一眼整个工作台，列出能看到的所有物体（编号、名称、位置、大小、够不够得着）。只看不动。", {}),
    ("find", "在工作台上找某个物体，返回是否找到、位置和大小。只看不动。", {"query": "物体描述"}),
    ("point", "找到物体并把夹爪悬停在它正上方，指给用户看。", {"query": "物体描述，或 look 清单里的编号"}),
    ("photo", "找到物体，用腕部相机近距离拍一张照片并保存。", {"query": "物体描述，或 look 清单里的编号"}),
    ("pick", "找到物体并用夹爪抓起来（宽度 8 厘米以内）。", {"query": "物体描述，或 look 清单里的编号"}),
    ("put_back", "把手里的物体放回它被抓起的位置。", {}),
    ("hand_over", "把手里的物体递到交接位置并松开，让人接过去。", {}),
    ("put_in_slot", "把手里的物体放进工具盒的某个示教格位（如 slot_1）。可用格位见 recall 返回的 slots。", {"slot": "格位名，如 slot_1"}),
    ("go_home", "机械臂回到待命姿态。", {}),
    ("recall", "查询记忆：机械臂自己的操作记录，以及队友最近的对话记录（alldayrec）。用于回答'刚才X放哪了''进度到哪了'这类问题。", {"question": "要回忆的问题"}),
]
# Only offered when a drawer box is set up (Agent.drawers).
DRAWER_TOOLS = [
    ("drawer_lookup", "查零件箱清单：某样东西在哪个抽屉（抽屉编号如 r1c2：第1行=最下面一行，第2列）。query 为空时列出全部抽屉的内容。", {"query": "物品描述，可为空"}),
    ("open_drawer", "重放某个抽屉的开合示教。只能开一个；只有 can_pick_from 里的抽屉可用 pick。完成轨迹不等于传感器确认位置。", {"drawer": "抽屉编号，如 r1c2"}),
    ("close_drawer", "重放当前抽屉的关合示教。手里拿着东西时先递出去。完成轨迹不等于传感器确认位置。", {"drawer": "当前抽屉编号，如 r1c2"}),
]
DRAWER_TOOL_NAMES = frozenset({"pick", "hand_over", "recall"})
# Read-only backend (the teammate's stack drives the arm): look, never move.
READONLY_TOOL_NAMES = frozenset({"look", "find", "recall"})
READONLY = """
- 现在机械臂只读，只能看不能动：只有 look、find、recall 可用。要求移动、指、拍特写、抓取时，直接说明现在是只读模式做不到。
- 画面来自机械臂腕部相机。这是网页文字控制台，不播报语音，这条覆盖上面"不要报坐标数字"：每个物体都照抄工具返回的 position_m，写成"基座坐标 (x, y, z) 米"，保留两位小数；不要自己换算成前后左右的方位词。
- 物体名字由大模型从检测框里挑选，画面里没有要找的东西时也可能硬挑一个；score 是检测框的置信度（0-1）。score 低于 0.5 或名字和要找的东西对不上时，说"不太确定"。"""


def tool_schemas(tools=TOOLS) -> list[dict]:
    return [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": desc,
                "parameters": {"type": "object", "properties": {k: {"type": "string", "description": v} for k, v in params.items()}, "required": list(params)},
            },
        }
        for name, desc, params in tools
    ]


class LLM:
    def __init__(self, base_url: str, api_key: str, model: str, timeout: float = 60.0, transport: Transport = _http_post):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self._headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        self.model, self.timeout, self._post = model, timeout, transport

    @classmethod
    def from_env(cls, **kw) -> LLM:
        env = os.environ.get
        url, key = env("DDC_LLM_BASE_URL") or env("DDC_VLM_BASE_URL"), env("DDC_LLM_API_KEY") or env("DDC_VLM_API_KEY")
        if not url or not key:
            raise RuntimeError("set DDC_LLM_BASE_URL / DDC_LLM_API_KEY (or the DDC_VLM_* pair)")
        return cls(url, key, env("DDC_LLM_MODEL", "gpt-6-luna"), **kw)

    def chat(self, messages: list[dict], tools: list[dict]) -> dict:
        resp = self._post(self.url, self._headers, {"model": self.model, "messages": messages, "tools": tools}, self.timeout)
        return resp["choices"][0]["message"]


@dataclass
class Event:
    t: float
    action: str
    query: str
    ok: bool
    position: list[float] | None = None

    def describe(self) -> str:
        where = "" if self.position is None else f" 位置({self.position[0]:.2f},{self.position[1]:.2f})"
        return f"{time.strftime('%H:%M:%S', time.localtime(self.t))} {self.action} {self.query} {'成功' if self.ok else '失败'}{where}"


@dataclass
class Agent:
    skills: Skills
    llm: LLM
    manip: Manipulator | None = None  # L1: grasp/place; None = the Skills motions (sim, option A)
    memory: Callable[[str], str] | None = None  # team-conversation recall (alldayrec), optional
    photo_dir: Path = Path("recordings/photos")
    max_steps: int = 6
    history_turns: int = 6
    log: list[Event] = field(default_factory=list)
    _history: list[dict] = field(default_factory=list)
    _held: tuple[str, np.ndarray] | None = None  # (query, original position) of the held object
    on_tool: Callable[[str, dict, dict], None] | None = None  # UI hook: (name, args, result)
    on_tool_start: Callable[[str, dict], None] | None = None  # e.g. say "好，我找一下" while it runs
    on_think: Callable[[str], None] | None = None  # UI hook: the LLM's text alongside its tool calls
    overhear: bool = False  # continuous listening: the LLM decides whether it was addressed
    timings: list[tuple[str, float]] = field(default_factory=list)  # last handle(): (step, seconds)
    drawers: DrawerSkills | None = None  # the drawer parts box, when it is on the bench
    readonly: bool = False  # arm is read-only: offer only READONLY_TOOL_NAMES
    _scene: dict[str, Located] = field(default_factory=dict)  # last look(): id -> object

    @property
    def m(self) -> Manipulator:
        return self.manip or self.skills

    def handle(self, utterance: str) -> str:
        """Reply to speak; "" when overhearing and the utterance was not for us."""
        system = SYSTEM + (OVERHEAR if self.overhear else "")
        tools = TOOLS
        if self.drawers:
            tools = [tool for tool in TOOLS if tool[0] in DRAWER_TOOL_NAMES] + DRAWER_TOOLS
            system += "\n- 当前是抽屉模式：先查清单，按请求开抽屉；取物时按开、取、递、关的顺序。不要把轨迹执行完说成实物已确认。"
        if self.readonly:
            tools = [tool for tool in tools if tool[0] in READONLY_TOOL_NAMES]
            system += READONLY
        messages = [{"role": "system", "content": system}, *self._history, {"role": "user", "content": utterance}]
        reply = "抱歉，这件事我没能在限定步数内完成。"
        self.timings = []
        for _ in range(self.max_steps):
            t0 = time.monotonic()
            msg = self.llm.chat(messages, tool_schemas(tools))
            self.timings.append(("llm", time.monotonic() - t0))
            calls = msg.get("tool_calls") or []
            if calls and msg.get("content") and self.on_think:
                self.on_think(msg["content"])
            messages.append({"role": "assistant", "content": msg.get("content") or "", **({"tool_calls": calls} if calls else {})})
            if not calls:
                reply = (msg.get("content") or "").strip() or "好的。"
                break
            for call in calls:
                name = call["function"]["name"]
                try:
                    args = json.loads(call["function"].get("arguments") or "{}")
                except json.JSONDecodeError:
                    args = {}
                if self.on_tool_start:
                    self.on_tool_start(name, args)
                t0 = time.monotonic()
                result = self.run_tool(name, args)
                self.timings.append((name, time.monotonic() - t0))
                if self.on_tool:
                    self.on_tool(name, args, result)
                if result.get("stop"):
                    # End this utterance without trying another movement or release.
                    reply = result["error"]
                    break
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps(result, ensure_ascii=False)})
            else:
                continue
            break
        if self.overhear and IGNORE in reply:
            return ""  # not for us: keep it out of the history too
        # Keep only user/assistant text across turns: tool chatter would bloat every later request.
        self._history = (self._history + [{"role": "user", "content": utterance}, {"role": "assistant", "content": reply}])[-2 * self.history_turns :]
        return reply

    # -- tools -----------------------------------------------------------------------------------
    def run_tool(self, name: str, args: dict) -> dict:
        if self.readonly and name not in READONLY_TOOL_NAMES:
            return {"ok": False, "error": "只读模式：机械臂不能动"}
        if self.skills.arm.halted and name != "recall":
            return {"ok": False, "error": "机械臂已急停，需要先恢复"}
        if self.drawers:
            if name not in DRAWER_TOOL_NAMES and all(name != tool[0] for tool in DRAWER_TOOLS):
                return {"ok": False, "error": "抽屉模式只允许示教过的抽屉动作"}
            if self.drawers.faulted and name not in ("recall", "drawer_lookup"):
                return {"ok": False, "error": "上一次抽屉动作中断，需人工复位后重启"}
        fn = getattr(self, f"_t_{name}", None)
        if fn is None:
            return {"ok": False, "error": f"unknown tool {name}"}
        try:
            return fn(**args)
        except TypeError as e:
            return {"ok": False, "error": f"bad arguments: {e}"}
        except Exception as e:  # noqa: BLE001 - a hardware/perception failure becomes a tool error the LLM can explain
            return {"ok": False, "error": f"{type(e).__name__}: {e}"}

    def _record(self, action: str, query: str, ok: bool, loc: Located | None = None) -> None:
        pos = None if loc is None else [round(float(v), 3) for v in loc.position]
        self.log.append(Event(time.time(), action, query, ok, pos))

    def _find(self, query: str) -> Located | None:
        if query.strip().upper() in self._scene:  # an id from the last look()
            return self._scene[query.strip().upper()]
        res = self.skills.find(query)
        return None if res is None else res.located

    def _t_look(self) -> dict:
        found = self.skills.scan(park=not self.readonly)  # read-only: never try to move
        self._scene = {chr(ord("A") + i): r.located for i, r in enumerate(found[:26])}
        self._record("look", f"{len(self._scene)} 个物体", True)
        objects = [
            {
                "id": k,
                "name": r.detection.label,
                "score": round(float(r.detection.score), 2),
                "position_m": [round(float(v), 3) for v in r.located.position],
                "size_cm": [round(r.located.length * 100, 1), round(r.located.width * 100, 1)],
                "reachable": bool(self.skills.ws.contains_xy(r.located.position)),
            }
            for k, r in zip(self._scene, found)
        ]
        return {"ok": True, "objects": objects} if objects else {"ok": False, "error": "桌面上没看到物体"}

    def _t_find(self, query: str) -> dict:
        loc = self._scene.get(query.strip().upper())  # an id from the last look()
        res = None if loc else self.skills.find(query, park=not self.readonly)
        loc = loc or (res and res.located)
        self._record("find", query, loc is not None, loc)
        if loc is None:
            return {"ok": False, "error": "没有在桌面上找到"}
        reachable = bool(self.skills.ws.contains_xy(loc.position))  # numpy bool is not JSON
        seen = {"name": res.detection.label, "score": round(float(res.detection.score), 2)} if res else {}
        return {
            "ok": True,
            **seen,
            "position_m": [round(float(v), 3) for v in loc.position],
            "size_cm": [round(loc.length * 100, 1), round(loc.width * 100, 1)],
            "reachable": reachable,
        }

    def _t_point(self, query: str) -> dict:
        loc = self._find(query)
        ok = loc is not None and self.m.point_at(loc)
        self._record("point", query, ok, loc)
        if loc is None:
            return {"ok": False, "error": "没有在桌面上找到"}
        return {"ok": ok} if ok else {"ok": False, "error": "找到了但够不到（超出机械臂工作范围）"}

    def _t_photo(self, query: str) -> dict:
        loc = self._find(query)
        if loc is None:
            self._record("photo", query, False)
            return {"ok": False, "error": "没有在桌面上找到"}
        frame = self.skills.photo(loc)
        self._record("photo", query, frame is not None, loc)
        if frame is None:
            return {"ok": False, "error": "拍照失败（没有腕部相机或够不到）"}
        self.photo_dir.mkdir(parents=True, exist_ok=True)
        path = self.photo_dir / f"{time.strftime('%Y%m%d-%H%M%S')}.jpg"
        cv2.imwrite(str(path), cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR))
        return {"ok": True, "saved": str(path)}

    def _t_pick(self, query: str) -> dict:
        if self.m.holding:
            return {"ok": False, "error": "手里已经拿着东西了，先放下或递出去"}
        d = self.drawers
        if d:
            if d.open_id is None:
                return {"ok": False, "error": "先查清单并打开对应抽屉"}
            ok = d.pick(query)
            self._record(f"pick:{d.open_id}", query, ok)
            if ok:
                self._held = (query, d.box.inside_point(d.open_id, d.box.max_pull))
                return {"ok": True}
            return {"ok": False, "error": "没能从抽屉里夹起来"}
        loc = self._find(query)
        if loc is None:
            self._record("pick", query, False)
            return {"ok": False, "error": "没有在桌面上找到"}
        ok = self.m.pick(loc)
        self._record("pick", query, ok, loc)
        if ok:
            self._held = (query, loc.position.copy())
            return {"ok": True}
        return {"ok": False, "error": "没抓住（可能太宽、够不到或滑落）"}

    def _t_put_back(self) -> dict:
        if not self.m.holding or self._held is None:
            return {"ok": False, "error": "手里没有东西"}
        query, pos = self._held
        ok = self.m.place(pos[:2])
        self._record("put_back", query, ok)
        if ok:
            self._held = None
        return {"ok": ok}

    def _t_hand_over(self) -> dict:
        query = self._held[0] if self._held else "物体"
        try:
            if not self.m.holding:
                poses.require_handover(self.skills.poses)
                return {"ok": False, "error": "手里没有东西"}
            ok = self.drawers.hand_over() if self.drawers else self.m.hand_over()
        except poses.MissingHandover as e:
            self._record("hand_over", query, False)
            return {"ok": False, "error": str(e), "stop": True}
        self._record("hand_over", query, ok)
        if ok:
            self._held = None
        return {"ok": ok}

    def _t_put_in_slot(self, slot: str) -> dict:
        if not self.m.holding:
            return {"ok": False, "error": "手里没有东西"}
        if slot not in self.skills.poses:
            return {"ok": False, "error": f"没有示教过 {slot}", "slots": self._slots()}
        query = self._held[0] if self._held else "物体"
        ok = self.skills.put_in_slot(slot)
        self._record(f"put_in_slot:{slot}", query, ok)
        if ok:
            self._held = None
        return {"ok": ok}

    def _slots(self) -> list[str]:
        return sorted(k for k in self.skills.poses if k.startswith("slot"))

    def _t_go_home(self) -> dict:
        return {"ok": self.m.go_ready()}

    def _t_drawer_lookup(self, query: str = "") -> dict:
        inv = self.drawers.inventory
        if not query.strip():
            return {"ok": True, "drawers": inv.items, "can_open": self.drawers.available(), "can_pick_from": self.drawers.pickable()}
        hits = inv.where(query)
        if not hits:
            return {"ok": False, "error": "清单里没有这样东西", "drawers": inv.items}
        return {"ok": True, "found": [{"drawer": d, "item": it} for d, it in hits], "can_open": self.drawers.available(), "can_pick_from": self.drawers.pickable()}

    def _t_open_drawer(self, drawer: str) -> dict:
        if self.drawers is None:
            return {"ok": False, "error": "未启用抽屉模式"}
        ok, why = self.drawers.open(drawer)
        self._record(f"open_drawer:{drawer}", drawer, ok)
        return {"ok": True, "note": why or "开合轨迹完成；未读取抽屉位置"} if ok else {"ok": False, "error": why}

    def _t_close_drawer(self, drawer: str = "") -> dict:
        if self.drawers is None:
            return {"ok": False, "error": "未启用抽屉模式"}
        target = drawer or self.drawers.open_id
        ok, why = self.drawers.close(drawer or None)
        self._record(f"close_drawer:{target}", drawer, ok)
        return {"ok": True, "note": why or "关合轨迹完成；未读取抽屉位置"} if ok else {"ok": False, "error": why}

    def _t_recall(self, question: str) -> dict:
        out: dict = {"ok": True, "robot_log": [e.describe() for e in self.log[-20:]], "slots": self._slots()}
        if self.memory is not None:
            try:
                out["conversation"] = self.memory(question)
            except Exception as e:  # noqa: BLE001 - memory is best-effort
                out["conversation_error"] = f"{type(e).__name__}: {e}"
        return out
