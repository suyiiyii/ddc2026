"""The workbench assistant: an LLM with tool calls over ``Skills``.

One ``handle(utterance)`` call runs the tool loop and returns a short Chinese reply for TTS. The LLM
is any OpenAI-compatible /chat/completions endpoint with function calling (``DDC_LLM_*``, falling
back to ``DDC_VLM_*``); tests inject a scripted transport.
"""

from __future__ import annotations

import base64
import copy
import json
import logging
import os
import re
import threading
import time
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from . import kinematics, planning, poses, robot, teammate, verify
from .drawers import DrawerSkills
from .manipulator import Manipulator
from .perception import SCAN_QUERY, Detection
from .runlog import MOTION_TOOLS, RunLog
from .skills import FINGERTIP_BELOW_TCP, GRIP_FORCE_MIN_N, REACH_LIMIT_M, FindResult, Skills, tool_angles, tool_rotation
from .vlm import Transport, _http_post, numbered
from .geometry import invert, make_transform, transform_points
from .occupancy import CELL_M, ELEVATED_M, X_RANGE, Y_RANGE, HeightMap, arm_line, base_xyz, fit_plane, height
from .world import FastPerception, mosaic, Segment, Track, WorldModel, _alike, appearance, box_mask, memory_on, metric_area, segment_of, bbox_of

LOOK_TIMEOUT_S = 6.0  # 放完复核's crop question (12-07 real frames: 2.1-2.6 s): slower is no answer, not judged
VERIFY_JOIN_S = 15.0  # 放完复核 started on his "[DONE]" line: wait this long for it after his flow, then not judged
PRIME_S = 10.0  # a look made while the user said the arm's name stands for the utterance this long
log = logging.getLogger(__name__)

def _env_confident() -> float:
    v = float(os.environ.get("DDC_PICK_CONFIDENT", "0.5"))
    if not 0.0 <= v <= 1.0:
        raise ValueError(f"DDC_PICK_CONFIDENT must be in [0, 1], got {v}")
    return v


def _env_xsl() -> bool:
    """DDC_PROFILE=xsl: teammate mode (主人 12-07「把我们自己那些复杂的世界模型、记忆等功能全部禁用掉，只使用它里面的基础功能」):
    on the real arm the model gets look / recall and the teammate's flows only (Agent._xsl)."""
    v = os.environ.get("DDC_PROFILE", "default")
    if v not in ("default", "xsl"):
        raise ValueError(f"DDC_PROFILE must be default or xsl, got {v!r}")
    if v == "xsl" and memory_on():
        raise ValueError("DDC_PROFILE=xsl looks in snapshots only: unset DDC_WORLD_MEMORY")
    return v == "xsl"


def _env_engine() -> str:
    v = os.environ.get("DDC_AGENT_ENGINE", "sdk" if _env_xsl() else "native")  # xsl: a sentence mid-run reaches the model
    if v not in ("native", "sdk"):
        raise ValueError(f"DDC_AGENT_ENGINE must be native or sdk, got {v!r}")
    return v


def _env_auto_park() -> bool:
    v = os.environ.get("DDC_AUTO_PARK", "on")
    if v not in ("on", "off"):
        raise ValueError(f"DDC_AUTO_PARK must be on or off, got {v!r}")
    return v == "on"


# pick refuses an object whose name_confidence is below this until inspect or the user confirms (ColorDetector scores are pixel areas, >1000 in sim)
CONFIDENT = _env_confident()  # DDC_PICK_CONFIDENT, default 0.5
log.info("DDC_PICK_CONFIDENT=%g DDC_AUTO_PARK=%s", CONFIDENT, "on" if _env_auto_park() else "off")

SYSTEM = """你是焊接/装配工作台上的机械臂助手"小臂"，站在工作台边和队友当面用语音交流。
怎么说话（最重要）：
- 你的回复会被直接念出来，要像真人当面随口说的：一句话说完（最多两句、40 字以内），口语化，不要列表、不要 markdown；做完了就说结果，不复述过程。
- 不要念坐标、编号、置信度、米数；位置用人话说，比如"剪刀左边""你右手边""最里面那个透明盒子"。
- 东西多时最多说三样，再问一句，比如"还有几样小东西，要我细说吗？"
- 屏幕上值得看的细节（编号、坐标）可以另起一行、以"详情："开头写在最后，这部分只显示、不念；没必要就不写。工具调用里照常用编号和坐标。
- 好："桌上有米色板材、白木板、一个透明盒子和黑色喇叭，还有几样小东西，要我细说吗？" 不好："米色板材，位置 (0.59, -0.04, 0.22) 米；透明塑料盒 C……"
你能用工具看桌面、用夹爪指给人看、用腕部相机凑近看清、抓起东西放到桌上任意位置，还能查队友刚才的对话记录。
规则：
- 涉及桌上物体时必须调用工具，不要凭空回答位置。
- 不确定桌上有什么、或要从几样东西里挑时，先调用 look，再用清单里的编号（如 "A"）作为 target 调用 pick / point / inspect。编号跨轮不变，同一个物体一直是同一个编号。
- 下面有世界模型清单时，它由感知持续更新：要的东西清单里有就直接用编号，不必先 look；名字对不上、还在命名中、或清单为空时再调用 look（带 query 时会让视觉模型在画面里挑）。
- "递给我""拿过来"= pick 后 place(where="user")，放在桌上靠近用户的一侧，不是空中松手。"放到我的右上角"之类 = place(where="我的右上")：带"我的/我这边/我面前"的是靠近用户那条区域里的方位；不带的（如"放到右上"）是整张桌面的方位。方位都按俯拍画面。"它"指下面世界模型里手里拿着或最近操作的那个物体。
- pick 返回 need_confirm 时不要硬抓：先 inspect 这个编号；inspect 确认了再 pick；还不确定就问用户是不是它，等用户下一句确认后再带 confirmed=true 调 pick（同一轮里带了也无效）。
- 一次只处理用户这句话要求的事；需要几步就依次调用几个工具。
- 消息以"以下是刚才桌边的对话"开头时，是你在旁听队友聊天、最后一句叫到了你（"小B"就是叫你"小臂"，转写可能有错字）：先从对话推理大家接下来要做什么、要用到桌上哪些东西，动手前开口那句话说清打算（如"要焊板子，我拿烙铁和焊锡丝。"），再去做；对话里只是聊到、没叫你做的事不要做。中途又收到"这段时间桌边又说了这些"时，按最新的意思调整，已经不需要的就别做了。桌边的麦克风也会录到你自己从喇叭说出的话：对话里标成「我」或「有人」的句子，可能其实是你刚才的回复被录了进去（内容和你说过的话重合），自己判断，这种当作你说的，别当成用户的新要求或回答。
- 工具失败时如实告诉用户原因，不要编造成功。
- pick / place 背后有规划层：它按真实关节限位和桌面几何自己挑抓取部位和朝向、找放得下且放下后还能再抓起来的空位，失败了会自己换下一个候选。工具返回 reason 和 suggestion 时照 suggestion 做（比如先把压着它的东西挪开），不要原样重试同一个动作。只有规划层判定做不到时才请用户帮忙，并说清具体原因（被谁压着、太宽、够不着）。世界模型清单里每个物体的「能抓 / 不能抓」就是规划层的判断；被问「你能做什么」时以工具和这些判断为准。
- 工具返回 can_override=true 和 risk 时，那是规划层的经验规则（常用范围、离旁边留 1 厘米、用户指定的那一侧、单步 10 厘米 / 45 度），不是做不到：你自己判断值不值得，值得就带 override=true 和 reason 再调用（不限次数）；越过了就在回复里说清冒了什么险。够不着、关节限位、安全区的拒绝不能越过。
- 只要这句话要调用工具（只查不动的 look、history、recall 也算），第一次调用工具的那条消息内容必须写一句开口说的话（20 字以内，第一人称，像真人动手前随口说的），如"好的，我把红胶带拿给你。""我先看一下桌上有什么。"；不提工具名、编号。它会马上播出去，所以之后再调用工具时消息内容留空，最后的回复也不要重复这句话。"""

IGNORE = "<忽略>"
STOP_WORDS = ("停", "别动", "stop", "Stop", "STOP")  # a sentence with one of these never makes the arm move on its own
# The resume tool runs only if the user's latest sentence has one of these and, with them taken out, no stop word
RESUME_WORDS = ("解除急停", "取消急停", "恢复", "可以动了", "继续", "接着动")
SETTLE_OK = ("NORMAL", "NO_SOLUTION")  # arm_status in which the agent still moves on its own (put down, park)
LEFTOVER_SPOT = {"user": "你面前的桌上", "back": "原来拿起它的位置"}  # where _settle's put-down goes, in words
MOVED_RAD = 0.01  # a joint further than this from where it was before a tool: the tool moved the arm
# Snapshot mode (DDC_WORLD_MEMORY off): the lines of SYSTEM that promised a world remembered across looks, made honest.
SNAPSHOT_LINES = {
    "编号跨轮不变，同一个物体一直是同一个编号。":
        "编号只在最新这次看到的清单里有效：每句话开始、每个动作之后都会重新看桌面，挪过的东西编号会变，别沿用之前的编号，以最新的清单或 look 为准。",
    "下面有世界模型清单时，它由感知持续更新：":
        "下面的清单只是这一刻相机看得见的东西（没有记忆：看不见的就是不知道，被挡住的不在清单里）：",
}
STILL_MOVES = frozenset({"point", "move_tcp", "nudge", "go_pose"})  # touch nothing: the height map under the hand stays
NO_WORLD_TOOLS = frozenset({"recall", "get_state", "set_gripper", "go_home", "go_pose", "save_pose", "drawer_lookup",
                            "open_drawer", "close_drawer"})  # need no objects: never wait for the snapshot's catalog call
VIEW_NOTE = "\n- 用户消息里附的俯拍图上，物体轮廓里写的编号就是世界模型清单的编号；位置、尺寸以清单数字为准，图用来看清单里没有的信息（乱不乱、倒没倒、是什么样子）和核对清单。"
OVERHEAR = f"""
- 你在持续收音，会听到队友之间的闲聊，转写可能有错字。只有当这句话是对你说的（叫了"小臂"，或明显是要机械臂做事、在问你问题）才处理；否则不要调用工具，只回复 {IGNORE}"""


DETAIL = "详情："  # the reply after this marker is shown only, never spoken
_DETAIL = re.compile(r"\s*详情[：:]\s*")
_NUM = r"-?\d+(?:\.\d+)?"
_UNSPOKEN = [  # what the model was told not to say aloud: the net under the prompt
    re.compile(rf"(?:(?:位置|坐标)\s*[：:]?\s*(?:在|是)?\s*)?[（(]\s*{_NUM}(?:\s*[,，]\s*{_NUM}){{1,2}}\s*[)）]\s*(?:厘米|毫米|米|cm|mm|m)?"),
    re.compile(rf"[，,]?\s*[（(]?(?:名字)?置信度?\s*[:：]?\s*{_NUM}[)）]?"),
    re.compile(r"[（(]\s*(?:编号\s*)?[A-Z]\s*[)）]|编号\s*[A-Z](?![A-Za-z0-9])|(?<=[\u4e00-\u9fff])\s?[A-Z](?![A-Za-z0-9])\s?"),
]


def split_reply(reply: str) -> tuple[str, str]:
    """(what is spoken, the detail shown only): the reply before / after the 详情： marker."""
    parts = _DETAIL.split(reply, maxsplit=1)
    return parts[0].rstrip(), (parts[1].strip() if len(parts) > 1 else "")


def spoken(text: str) -> str:
    """What TTS says of a reply (or a streamed piece of one): its spoken part minus coordinates, confidences and ids."""
    said = split_reply(text)[0]
    out = said
    for r in _UNSPOKEN:
        out = r.sub("", out)
    out = re.sub(r"[，,、]+([；;。！？])", r"\1", re.sub(r"\s+([，。；！？、,;])", r"\1", out)).lstrip("，,；;、 ")
    if out != said:
        log.info("speech: dropped what is not for the ear: %r -> %r", said, out)
    return out if re.search(r"\w", out) else ""


def ack(tool: str) -> str:
    """What to say before the first tool when the model said nothing."""
    return {"recall": "我想想。"}.get(tool, "好，我看一下。" if tool in ("look", "point", "inspect", "pick") else "好的。")


TARGET = "look 清单里的编号（如 A），或物体描述"
TOOLS = [
    ("look", "看一眼工作台，列出物体（编号、名称、名字置信度、位置、大小、能不能抓及原因）。query 不填列出全部，填了只列匹配的。只看不动。",
     {"query": {"type": "string", "description": "可选：物体描述，如 红色方块"}}),
    ("pick", "抓起物体：自动挑夹得住的部位（最窄处 8.8 厘米以内）和朝向，没抓住会自动换下一个。认得不确定时不动，返回 need_confirm；做不到时返回 reason 和 suggestion。",
     {"target": TARGET, "confirmed": {"type": "boolean", "description": "可选：上一轮问过用户、用户回答确认就是它时填 true"}}),
    ("place", ("把手里的东西放到桌上并松开，会在那一带自动找放得下、不压别的东西、放下后还能再抓起来的空位。where 写法：user（桌上靠近用户的一侧，递给用户用它）；"
     "我的右上/我的左下…（靠近用户那条区域里的九宫格方位，用户说\"我的…\"时原样带上\"我的\"）；左上/上/右上/左/中/右/左下/下/右下（整张桌面的九宫格方位）；方位都按俯拍画面；back（放回抓起的位置）；slot_N（工具盒格位，可用格位见 recall 的 slots）；"
     "next_to:编号（放到某物体旁边，哪一侧都行）；next_to:编号:方位（放到它的某一侧：另一边=越过它、和手里东西原来所在相反的那侧，"
     "左/右/上/下=俯拍画面里它的那一侧，我这边=靠用户那侧，机械臂那边；用户说了哪一侧就必须带方位；那一侧够不着或放不下时返回 risk（最近的可放点在哪一侧）和 can_override，如实告诉用户，带 override 才会改放到它旁边最近的可放点）；into:编号（放进某个开着口的盒子 / 容器里：对准盒口中心，在边沿上方松手；盒口太小、盒子满了、盒子太高、够不着时失败并说明原因，如实告诉用户）；x,y（基座坐标，米；精确点位，放不了就失败并说明原因、不自动挪）。"), {"where": "放置位置，写法见说明"}),
    ("point", "把夹爪悬停在物体正上方，指给用户看。", {"target": TARGET}),
    ("inspect", "用腕部相机凑近看物体并再认一次，返回看到的名字和是否确认（confirmed）。会移动机械臂。", {"target": TARGET}),
    ("go_home", "机械臂回到待命姿态。", {}),
    ("recall", ("查询记忆：机械臂自己的操作记录、队友最近 30 分钟的对话，以及按关键词搜到的以前几天的对话记录（alldayrec）。用于回答'刚才X放哪了''进度到哪了'"
     "'那块板子放哪了''昨天说要备什么料''今天还有什么没做''总结一下昨天'这类问题。问到以前的事、物品放哪、借给谁、某人交代过什么时一定要填 keywords。"
     "搜到多次说法时以日期最新的为准，回答时说清是哪天说的。"),
     {"question": "要回忆的问题（原话）",
      "keywords": {"type": "array", "items": {"type": "string"},
                   "description": "可选：1-3 个搜历史用的短词，2-4 个字，是对话原文里会出现的说法，如 ESP32、斜口钳、探头、灯板、转接件；搜索按连续字匹配、不分词，整句搜不到"}}),
    ("view", ("看一眼相机当前的画面：图会附在下一条用户消息里，物体轮廓里写着世界模型清单的编号。用来看清单里没有的信息（颜色、样子、上面印的字、摆得乱不乱、倒没倒、某块地方有什么）"
     "和核对清单对不对。位置、尺寸仍以清单数字为准。只看不动。"),
     {"camera": {"type": "string", "enum": ["overhead", "wrist"], "description": "可选：overhead（俯拍全桌，默认）或 wrist（腕部相机，机械臂现在对着哪就看哪）"},
      "region": {"type": "string", "description": "可选：只看一块并放大：物体编号（如 A），或基座坐标框 x0,y0,x1,y1（米）"}}),
    ("history", ("查世界模型的变化时间线：物体什么时候出现（new）、被挪动（moved）、认出名字（named）、被机械臂拿起（held）、放下（placed）、不见了（gone）、又回来（back），"
     "带时间和来源，外加机械臂的动作记录。用来回答「刚才谁动了它」「它原来在哪」「刚才那个东西去哪了」。id 不填时给最近的变化。只看不动。"),
     {"id": {"type": "string", "description": "可选：物体编号（如 A）或名字，已经不在桌上的也能查"},
      "since_s": {"type": "number", "description": "可选：只看最近这么多秒"}}),
]
HISTORY_SNAPSHOT = ("查桌上多了 / 少了什么：现在看得见的东西（名字和个数）和上一次看时的对比（多了、少了），外加机械臂自己的动作记录。"
                    "不跟踪单个物体，没有位置历史。用来回答「桌上多了什么」「少了什么」「刚才你动了什么」。只看不动。",
                    {"id": {"type": "string", "description": "不用填"}, "since_s": {"type": "number", "description": "可选：机械臂动作记录只看最近这么多秒"}})
# Only offered when a drawer box is set up (Agent.drawers).
DRAWER_TOOLS = [
    ("drawer_lookup", "查零件箱清单：某样东西在哪个抽屉（抽屉编号如 r1c2：第1行=最下面一行，第2列）。query 为空时列出全部抽屉的内容。", {"query": "物品描述，可为空"}),
    ("open_drawer", "重放某个抽屉的开合示教。只能开一个；只有 can_pick_from 里的抽屉可用 pick。完成轨迹不等于传感器确认位置。", {"drawer": "抽屉编号，如 r1c2"}),
    ("close_drawer", "重放当前抽屉的关合示教。手里拿着东西时先递出去。完成轨迹不等于传感器确认位置。", {"drawer": "当前抽屉编号，如 r1c2"}),
]
DRAWER_TOOL_NAMES = frozenset({"pick", "place", "recall"})
TABLE_FLOWS = frozenset({"pick_into_box", "put_into_drawer", "tidy_desk"})  # his flows that start at the table scan pose
# Real arm 12-07 06:10 r1: 斜口钳 and 镊子 sat at the left edge of the fixed scan view, cut boxes, bad grasps. pick / put
# turn joint 1 of the scan pose to face the object when the last look placed it: at most this far (the multi-view look turns 24)
AIM_MAX_DEG = 35.0
AIM_FRESH_S = 60.0  # a look older than this (and not this sentence's) does not aim
# Our scan-pose frame (catalog prefetch, 放完复核) must be his frame: real arm 12-07 06:24, grabbed right after our turn
# (move_j stops waiting within 1.15 deg; read() gives the newest buffered frame) it missed his by max diff 203-216 and 41,
# hit (4) whenever we had not moved. Now: within SCAN_GRAB_DEG of the pose, or stopped (his flows end 0.3-0.46 deg off,
# SCAN_STILL_DEG in 0.1 s), at most SCAN_WAIT_S; then SCAN_SETTLE_S (his capture_fresh_rgbd's 0.15 s) and a frame newer than that.
SCAN_AT_DEG = 0.5  # closer than this to the scan / aimed pose: no move before his flow (he moves himself only past 2.5)
SCAN_GRAB_DEG, SCAN_STILL_DEG, SCAN_NEAR_DEG = 0.3, 0.05, 1.5
SCAN_WAIT_S, SCAN_SETTLE_S = 1.0, 0.15
ZONE_MARGIN_M = 0.01  # 「把X放到工作区」: the last look has X this close inside his work-zone circle: already there
TEAMMATE_TOOLS = frozenset({"pick_into_box", "put_into_drawer", "tidy_desk"})  # teammate.tools(), real arm only
# On the real arm these names run the teammate's drawer flow / read his memory (teammate.tools()), not our replay
TEAMMATE_DRAWER = frozenset({"open_drawer", "close_drawer", "drawer_lookup"})
# DDC_PROFILE=xsl on the real arm: of ours only these, then teammate.tools(); no motion of our own, no world note or view
XSL_TOOL_NAMES = frozenset({"look", "recall"})
REACH_MAX_M = 0.48  # 12-07 06:40: at r 0.53 m his grasp hit a torque spike
IN_BOX_M, IN_BOX_Z_M = 0.12, 0.03  # an object this near a seen clear parts box and this high is in it (tonight: not picked)
# 主人 12-07 05:5x「透明的盒子和一整个白色的抽屉都是比较难搞的，需要复位……今天晚上我们就不测试这些相关的了」「不要让 Agent 去处理那个盒子」
CONTAINER_FLOWS = frozenset({"open_drawer", "close_drawer", "put_into_drawer", "drawer_lookup"})
XSL_NO_CONTAINERS = """
- 抽屉柜和透明零件盒（还有白盒子）是背景，不要去动、不要开、不要往里放东西。用户要往抽屉或盒子里放、要开关抽屉，就说"今晚这个先不做"。拿东西只放到工作区（用户面前）：pick_into_box 的 box 一律填"工作区"。"""


def _no_containers() -> bool:
    return os.environ.get("DDC_XSL_NO_CONTAINERS", "1") != "0"
# xsl: look takes the snapshot itself (主人 12-07「现在每一次操作，都要视觉理解，太慢了」); three views only when asked
XSL_LOOK = ("look", "看一眼桌上现在有什么，列出物体（编号、名称、名字置信度、位置、大小）。query 不填列出全部，填了只列匹配的。"
            "full=true 转三个角度看全桌（慢约 10 秒），只在用户问桌上整体有什么时用；平时不填，只看正前方一眼。",
            {"query": {"type": "string", "description": "可选：物体描述，如 红色方块"},
             "full": {"type": "boolean", "description": "可选：用户问桌上都有什么、看看桌面时填 true"}})
# DDC_PROFILE=xsl: the model can e-stop and resume the arm on the user's word (主人 12-07「Agent 可以根据我们的命令触发急停，
# 也可以通过命令让 Agent 主动去恢复」); same paths as the console's /api/estop and /api/resume
ESTOP_TOOLS = [
    ("estop", "急停：机械臂立刻停在原地（正在跑的队友流程也会中止）。用户让你停、急停时调用。", {}),
    ("resume", "解除急停、重新接管机械臂：只保持当前位置，不会动。只有用户这句话明确要求恢复（恢复、可以动了、继续、解除急停）时才能调用；"
     "失败时返回原因，照原因告诉用户。", {}),
]
XSL_SYSTEM = SYSTEM.split("你能用工具")[0] + """你的手就是队友写好的几套流程：每个工具一次只处理一样东西，自己找物体、抓取、放好，一次要 30 到 80 秒。
你能用：look 看一眼桌上现在有什么（只是这一刻的画面，没有记忆）；pick_into_box 把一样东西放进一个盒子，box 写「工作区」就是放到用户面前的工作区（递东西给用户就放这里）；put_into_drawer 放进抽屉；open_drawer、close_drawer 开关抽屉；drawer_lookup 查抽屉记忆；tidy_desk 整理桌面；recall 查自己的操作记录和队友以前的对话。
规则：
- "给我 X""拿给我 X""递给我 X" = pick_into_box(object=X, box=工作区)。
- 只在需要时 look；用户问桌上都有什么、看看桌面、都有哪些时用 look(full=true)，其余不填 full。抓、放之前不用 look：队友的工具会按名字自己找物体。
- 要处理几样东西时：不确定桌上有什么就先 look 一次，想好哪几样、各放到哪（某个盒子、工作区、某个抽屉），然后一件一件调用工具，一次一个。
- 每次调用工具，消息内容都写一句会马上念出来的短话（20 字以内，口语）：第一次说要做什么，之后说上一件的结果和这一件要做什么，如"笔放好了，接着放胶带。"；全部做完再用一句话说结果。
- 每次调下一个工具之前，先看用户这期间有没有说新的话（会作为新的用户消息出现）：说了"不用了""别放了""算了"就停下，剩下的不做；说"换成…""放到…"就按新的意思改剩下的计划。工具返回"没有执行：用户刚说了新的话"时，按新话重新决定。
- 工具参数写中文描述（如 黄色大笔、白色小盒子），不是 look 清单的编号。
- 做不到的直接说做不到：放到桌上任意指定位置或某物旁边、指给人看、凑近看、直接递到人手里、推拉挪动。能用工作区或盒子代替时提一句。
- 涉及桌上物体时用工具，不要凭空回答；工具失败如实说原因，不要编造成功；失败原因只照工具返回的说，不要自己猜（比如说「太重了」）。
- 以最新一次 look 看到的为准：之前工具说放好了、但后来 look 还在桌上看到它，就是没放成，按 look 说。不要只凭之前的对话拒绝抓、放（如"它刚放进抽屉了"）：照样调用工具，让工具去判断，它找不到会返回失败。
- 工作区就在桌上、用户面前：东西在工作区（或 pick_into_box 说已经在工作区了）就是已经放好了，不要再说"还在桌上、没放成"。
- put_into_drawer 说抽屉已经放满时，照原话问用户放哪个抽屉，不要自己换别的抽屉。
- 用户让你停、急停就调用 estop。用户说恢复、可以动了、继续、解除急停时调用 resume；它只解除急停、不动臂。resume 成功后，只有同一句话里还要求了动作（如"恢复一下，把钳子给我"）才接着调用对应工具，否则只说已恢复。resume 失败就把返回的原因告诉用户。"""
# Read-only backend (the teammate's stack drives the arm): look, never move.
READONLY_TOOL_NAMES = frozenset({"look", "recall", "view", "history"})
READONLY = f"""
- 现在机械臂只读，只能看不能动：只有 look、recall、view、history 可用。要求移动、指、凑近看、抓取时，直接说明现在是只读模式做不到。
- 画面来自机械臂腕部相机。这是网页文字控制台，不播报语音，这条覆盖上面"不要报坐标数字"：每个物体都照抄工具返回的 position_m，写成"基座坐标 (x, y, z) 米"，保留两位小数；不要自己换算成前后左右的方位词。
- 物体名字由大模型从检测框里挑选，画面里没有要找的东西时也可能硬挑一个；name_confidence 是名字的置信度（0-1）。低于 {CONFIDENT:g} 或名字和要找的东西对不上时，说"不太确定"。"""
# Mid-level tools (主人 12-06 via the hardware session: the agent's tools were too high-level, "move the arm to a
# state"): state, small straight TCP moves, the gripper, named poses, two perception queries. Read-only: the queries.
TOOLS += [
    ("get_state", ("查机械臂现在的状态：TCP（夹爪抓取点）和指尖的基座坐标（米）、夹爪朝向 yaw / tilt / roll（度）、是否竖直朝下、夹爪开口（厘米）和力、"
     "手里有没有东西、arm_status、是否已接管（null = 不适用）、正在哪个命名位姿（不在任何位姿时为 null）。只查不动。"), {}),
]
TOOLS += [
    ("height_at", "查桌上某点的顶面高度（离桌面多少米，按看到的物体点和占用高度图，半径 1 厘米内最高处），以及那里是什么。夹爪往下移前先查。只查不动。",
     {"x": {"type": "number", "description": "基座坐标 x，米"}, "y": {"type": "number", "description": "基座坐标 y，米"}}),
    ("grasp_options", ("列出规划层给某个物体算出的可行抓法（抓取点、物体在指间的宽度、张开宽度、夹爪 yaw、接近方式），按 pick 会试的顺序；"
     "一个都没有时返回 reason 和 suggestion（被压着、太宽、太薄、够不着……）。只查不动。"), {"target": TARGET}),
]
_MOVE = ("；tilt（绕夹爪自身 y 轴前后倾）、roll（绕自身 x 轴侧倾）度可选，不填保持现在的，0 = 竖直朝下，合起来最多偏离竖直 30 度。"
         "常规每次不超过 10 厘米、45 度，更远分几次调用（超过时返回 risk 和 can_override）。走直线；路径上较低那根指尖要比下面的东西（或桌面）高 2 厘米以上，否则拒绝并说明原因。")
_TILT = {"tilt": {"type": "number", "description": "可选：前后倾，度"}, "roll": {"type": "number", "description": "可选：侧倾，度"}}
TOOLS += [
    ("move_tcp", "把 TCP（夹爪抓取点，get_state 的 tcp_m）直线移到基座坐标 (x, y, z) 米，yaw 度可选（不填保持现在的朝向）" + _MOVE,
     {"x": {"type": "number"}, "y": {"type": "number"}, "z": {"type": "number"}, "yaw": {"type": "number", "description": "可选：夹爪 yaw，度"}, **_TILT}),
    ("nudge", "从现在的位置相对移动 TCP：dx、dy、dz 米（基座坐标轴），dyaw 度（都可选，不填为 0）" + _MOVE,
     {**{k: {"type": "number"} for k in ("dx", "dy", "dz", "dyaw")}, **_TILT}),
]
_SHOVE = ("，沿水平方向 direction_deg（基座坐标系，0 = +x 离开底座，90 = +y）直线走 distance_m 米（常规不超过 0.10），夹爪朝向保持现在的。"
          "height_m 可选：先竖直降 / 升到指尖离桌这么高（不低于指尖下限：实测桌面上 0.0005，没测到桌面时 0.005）再走，不填保持现在的高度。降的那一段和走的那一段都要求指尖不低于这个下限、"
          "离其他物体顶面 2 厘米以上；走的那一段不算 target 这个物体（它就是被推的那个），但必须真的碰到它（指尖低于它的顶面、路径经过它）。"
          "做法：先 move_tcp / nudge 到它旁边的空地上方（离它 2 厘米以上），再调用这个工具并用 height_m 降到比它顶面低。做不到就拒绝并说明原因。")
TOOLS += [
    ("push", "合上手指，用指尖把 target 这个物体推走" + _SHOVE,
     {"target": TARGET, "direction_deg": {"type": "number"}, "distance_m": {"type": "number"}, "height_m": {"type": "number", "description": "可选：指尖离桌高度，米"}}),
    ("slide", "保持夹爪现在的开口，带着 target 这个物体（手指跨在它两侧或压在它上面）平移" + _SHOVE,
     {"target": TARGET, "direction_deg": {"type": "number"}, "distance_m": {"type": "number"}, "height_m": {"type": "number", "description": "可选：指尖离桌高度，米"}}),
    ("pull", "保持夹爪现在的开口往回拉（比如手指勾住或夹着的东西），target 可选：拉的是哪个物体" + _SHOVE.replace("direction_deg（", "direction_deg（不填 = 朝底座；"),
     {"distance_m": {"type": "number"}, "direction_deg": {"type": "number", "description": "可选：不填朝底座"}, "target": {"type": "string", "description": "可选：" + TARGET},
      "height_m": {"type": "number", "description": "可选：指尖离桌高度，米"}}),
]
TOOLS += [
    ("set_gripper", ("把夹爪开到 width_m 米（0 = 合上，最大 0.098），force_n 牛可选（夹紧力，真机限制在 0.5 到 1.5）。返回动作后实测开口；"
     "合上时停在比目标宽的地方 = 夹到了东西。手里拿着东西时不能张开（要放下用 place）。"),
     {"width_m": {"type": "number"}, "force_n": {"type": "number", "description": "可选：夹紧力，牛"}}),
]
TOOLS += [
    ("go_pose", "机械臂去一个命名位姿（低于过渡高度时先竖直升上去再转关节）。", {"name": "位姿名，见说明末尾的现有位姿"}),
    ("save_pose", "把机械臂现在的关节角存成命名位姿（写进 calib/poses.json，之后 go_pose 可用）；ready、park、scan 不能覆盖。", {"name": "位姿名，如 slot_3、看板子"}),
]
# A successful one leaves the arm where it is (settle does not park): the pose is the answer. set_gripper too: sim,
# 「张开夹爪到 5 厘米」 parked the arm the user was positioning.
KEEP_POSE = frozenset({"point", "move_tcp", "nudge", "push", "slide", "pull", "go_pose", "set_gripper"})
DRY_TOOLS = ("move_tcp", "nudge", "push", "slide", "pull", "go_pose", "pick", "place")
TOOLS += [
    ("dry_run", ("只检查不动：对 " + "、".join(DRY_TOOLS) + " 做和真调用一样的检查（步长和角度上限、离障碍物的高度下限、工作范围、关节解、"
     "真机的安全区；pick / place 跑规划层），返回 ok 或拒绝原因。拿不准一个动作做不做得到时先用它。"),
     {"tool": "要检查的工具名", "args": {"type": "object", "description": "那个工具的参数，和直接调用时一样"}}),
]
# The planner's rules of thumb are advice (owner 12-06「允许大模型控制超过规划器允许的范围」「不用限制越过的次数」): these
# tools take override + reason; IK, joint limits and the arm's safety region still refuse (run_tool).
OVERRIDE_TOOLS = frozenset({"pick", "place", "move_tcp", "nudge", "push", "slide", "pull"})
OVERRIDE = {"override": {"type": "boolean", "description": "可选：上次返回 can_override 的风险你判断可以接受时填 true，按你给的目标执行"},
            "reason": {"type": "string", "description": "可选：带 override 时写为什么冒这个险"}}
TOOLS[:] = [(n, d, {**p, **OVERRIDE}) if n in OVERRIDE_TOOLS else (n, d, p) for n, d, p in TOOLS]  # in place: tool_schemas' default
READONLY_TOOL_NAMES |= {"get_state", "height_at", "grasp_options"}
READONLY += "\n- 另外 get_state、height_at、grasp_options 也可用（只查不动）。"

MAX_STEP_M = 0.10  # move_tcp / nudge v1 (主人同意的安全约束): per call
UNKNOWN_GRIP = "手里夹的不是 pick 拿起的物体（set_gripper 合上时夹住的）：place 只在原地张开夹爪"
GRIP_SHORT_M = 0.003  # set_gripper closing that settles this much wider than asked stopped on something
LIFT_XY_M, LIFT_DEG = 0.002, 1.0  # move_tcp / nudge this close to straight up as it is = a lift, done exactly vertical
MAX_TURN_DEG = 45.0
FLOOR_M = 0.02  # ...fingertips at least this far over whatever is under the open gripper, along the path
FIXED_POSES = frozenset({"ready", "park", "scan", "hand_over"})  # save_pose never overwrites them: go_home, settle, every look, the hand-over
HALF_OPEN_M = robot.GRIPPER_MAX_WIDTH / 2  # the floor checks the fingers fully open: an opening later must not land in anything
FOOT_MARGIN_M = 0.01  # footprint: past the fingers along the closing direction
FOOT_ACROSS_M = 0.035  # ...and across it. shortcut: the housing's ~6 cm + margin by eye; measure the real gripper
UNKNOWN_MAX = 0.1  # share of never-seen cells in a footprint above which it counts as unknown (refused); depth holes at edges
# _heights: the hand's own points lie within this of the TCP, seen from above (fingers 6 cm, camera mount ~8 cm); a
# finger sleeve puts the housing that much farther up the tool axis, sin(MAX_TILT_DEG 30) of it sideways.
HAND_REACH_M = 0.13 + robot.FINGER_EXT_M / 2
SKIP_M = 0.015  # push: cells this close to the pushed object's points are its own (mask edges, the unseen sliver along its sides)
MAP_STRIDE = 2  # pixels per height-map sample (3 mm cells: 1-2 mm pixels at the mounts)
PROBE_R_M = 0.01  # height_at: highest point within this radius
DOWN_TOL_DEG = 10.0  # get_state pointing_down
MAX_TILT_DEG = 30.0  # move_tcp / nudge v1: the tool at most this far off straight down (and refused from a pose tilted more: scan, park)
# name_confidence of a name that came from resolve: the pick prompt gives no confidence, so stay under
# CONFIDENT and let pick's confirm path (inspect / ask) run; names below it may be overwritten by resolve.
RESOLVED_CONFIDENCE = 0.4
VIEW_PX = 800  # view(): longest side of the picture; a region is cropped and enlarged towards this
VIEW_ZOOM = 3.0  # ...but at most this many times: more only blurs
HISTORY_N = 30  # history() without an id: this many latest world events
LOOK_WAIT_S = 8.0  # look() waits this long for the slow layer to name new objects, then lists them as 命名中
PLACE_STEP_M = 0.01  # pitch of the candidate spots place() hands the planner
GRID_STEP_M = 0.10  # pitch of the 3x3 placing grid on the table
GRID = {"左上": (-1, -1), "上": (0, -1), "右上": (1, -1), "左": (-1, 0), "中": (0, 0), "右": (1, 0), "左下": (-1, 1), "下": (0, 1), "右下": (1, 1)}
# (column, row) in the overhead image. People sit at its bottom edge: the sim camera at x=0.55 looks
# back at the arm, so image down = base +x (away from the arm) and image right = base +y.
# 主人 2026-12-05：「放到桌子上，靠近人的地方，比如说"放到我的右上角"」— "我的X" is X within the
# user zone, a strip along the image bottom edge; plain X is X on the whole-table grid.
GRID_CENTRE_X_M = 0.285  # table grid centre: (r_min 0.15 + r_max 0.42) / 2, pinned so a longer reach (DDC_REACH_M) keeps "near me" put
# user-zone centre: Workspace.user_zone_x (DDC_USER_ZONE_X, default 0.365 = grid centre + 0.08 image-down)
USER_ROW_M = 0.035  # row pitch inside the (shallow) user zone; columns keep GRID_STEP_M
# 抓前近景复检: fingertips this high over the object's top put it mid-image ~19 cm under the wrist camera (its axis
# crosses the tool axis ~12 cm past the stock fingertips); lower ones are fallbacks, as for inspect(). The camera stays
# put on a finger sleeve, so the tips go that much lower; heights leaving them under 4 cm over the top are dropped.
CLOSE_UP_M = tuple(c - robot.FINGER_EXT_M for c in (0.12, 0.09, 0.06) if c - robot.FINGER_EXT_M >= 0.04 - 1e-9)
CLOSE_SHARE = 0.6  # a close-up's background threshold (YOLOE masks over this share of the frame: the table)
CLOSE_MATCH = 0.3  # share of the global view's points of the object that must project into a close-up mask
# The close-up mask's area (m², so views compare) over the global view's: YOLOE close up sometimes masks one handle of
# a pair of cutters (centre 3 cm off, sim 2026-12-06) or runs into a neighbour; then the global view's geometry stays.
CLOSE_AREA = (0.6, 1.5)
ID = re.compile(r"[A-Z]\d*")  # a scene id as look() hands them out (see _letter)
# next_to:编号:方位 — None: across the reference from where the held object was picked; else (right, down) in the
# overhead image, as GRID. 我这边 = image bottom (people sit there), 机械臂那边 = image top.
ELONGATED = 1.5  # length / width past which "across" a reference means over its short axis
SIDES = {"另一边": None, "另一侧": None, "对面": None, "左": (-1, 0), "右": (1, 0), "上": (0, -1), "下": (0, 1), "我这边": (0, 1), "机械臂那边": (0, -1)}
USER_WORDS = ("user", "me", "我", "我的", "我这里", "我这边", "我面前", "给我")
# Why an L1 action failed: state()["arm_status"] (pyAgxArm names) in words the model can pass on.
ARM_STATUS_ZH = {
    "EMERGENCY_STOP": "急停中",
    "NOT_TAKEN_OVER": "机械臂还没接管，请先在控制台点「恢复」",
    "NOT_CAN_CONTROL": "机械臂的控制被切走了（比如有人拖动示教），请在控制台点「恢复」",
    "NOT_ENABLED": "有关节电机没使能，请在控制台点「恢复」",
    "ARM_BUSY": "有别的程序在控制机械臂",
    "NO_FEEDBACK": "收不到机械臂的关节反馈",
    "OUTSIDE_SAFETY_BOX": "超出安全区",
    "TRACKING_ERROR": "机械臂跟不上指令，可能被挡住了",
    "TIMEOUT": "超时没到位",
    "SEED_TOO_FAR": "这条直线要大幅转关节，做不到",
    "IK_TOO_FAR": "要大幅翻转关节，做不到",
    "NO_SOLUTION": "够不着或这个朝向做不到",
    "SINGULARITY_POINT": "姿态接近奇异点，做不到",
    "TARGET_POS_EXCEEDS_LIMIT": "超出关节限位",
    "JOINT_COMMUNICATION_ERR": "关节通信异常",
    "JOINT_BRAKE_NOT_RELEASED": "关节抱闸没松开",
    "COLLISION_OCCURRED": "碰撞防护触发",
    "JOINT_STATUS_ERR": "关节状态异常",
}


def tool_schemas(tools=TOOLS) -> list[dict]:
    return [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": desc,
                # A str is a required string parameter; a dict is an optional parameter's schema.
                "parameters": {"type": "object", "properties": {k: v if isinstance(v, dict) else {"type": "string", "description": v} for k, v in params.items()},
                               "required": [k for k, v in params.items() if not isinstance(v, dict)]},
            },
        }
        for name, desc, params in tools
    ]


for _code, _zh in {"NOT_TAKEN_OVER": "还没接管机械臂（控制台点恢复）", "OUTSIDE_SAFETY_BOX": "会出安全区",
                   "SEED_TOO_FAR": "离现在的姿态太远，走不成直线：分小步", "IK_TOO_FAR": "解出的姿态离现在太远",
                   "TRACKING_ERROR": "跟踪误差太大（可能被挡住了），已停下", "TIMEOUT": "超时没到位", "ARM_BUSY": "别的程序在控制机械臂",
                   "NO_FEEDBACK": "收不到关节反馈", "NOT_CAN_CONTROL": "机械臂不在 CAN 控制模式：重新接管", "NOT_ENABLED": "有电机没使能"}.items():
    ARM_STATUS_ZH.setdefault(_code, _zh)  # RosArm's own refusals (ros_backend), for the mid-level tools' answers


class LLM:
    def __init__(self, base_url: str, api_key: str, model: str, timeout: float = 60.0, transport: Transport = _http_post):
        self.base_url, self.api_key = base_url.rstrip("/"), api_key  # the SDK engine's client (sdk_engine)
        self.url = self.base_url + "/chat/completions"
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



def _not_graspable(t: Track) -> str | None:
    """Why the catalog says ``t`` cannot be picked (a fixture, or too thin), or None."""
    if t.attributes.get("fixture"):
        return f"{t.name}是固定设施，只避开、不抓"
    if t.attributes.get("graspable") is False:
        return f"{t.name}抓不了（太薄或太大），只能指给用户看"
    return None


@dataclass


class Agent:
    skills: Skills
    llm: LLM
    manip: Manipulator | None = None  # L1 v2 (grasp/release_at/move_to/stop/state); None = Skills (sim, option A)
    memory: Callable[[str, list[str] | None], str] | None = None  # team-conversation recall (alldayrec): (question, keywords)
    max_steps: int = 60  # model rounds per utterance: "tidy the desk into a row" needs ~2 per object; e-stop stays out of band
    history_turns: int = 6
    log: list[Event] = field(default_factory=list)
    _history: list[dict] = field(default_factory=list)
    _lent: list[str] = field(default_factory=list)  # xsl: what his flows really did this utterance (after 放完复核), kept in the history
    on_tool: Callable[[str, dict, dict], None] | None = None  # UI hook: (name, args, result)
    on_tool_start: Callable[[str, dict], None] | None = None  # e.g. say "好，我找一下" while it runs
    on_think: Callable[[str], None] | None = None  # UI hook: the LLM's text alongside its later tool calls
    on_preface: Callable[[str], None] | None = None  # speak it: the model's line before its first tool call (else ack()); must not block
    overhear: bool = False  # continuous listening: the LLM decides whether it was addressed
    timings: list[tuple[str, float]] = field(default_factory=list)  # last handle(): (step, seconds)
    drawers: DrawerSkills | None = None  # the drawer parts box, when it is on the bench
    readonly: bool = False  # arm is read-only: offer only READONLY_TOOL_NAMES
    world: WorldModel = field(default_factory=WorldModel)  # 世界模型: the objects, what is held
    fast: FastPerception | None = None  # 快层 (--perception world); None = the detector looks on demand (color / vlm / hybrid)
    namer: object | None = None  # 慢层 world.Namer (background thread), with ``fast``
    resolver: object | None = None  # VLMDetector: with ``fast``, picks the object a description means from the numbered view
    scan_pose: str | None = None  # --overview wrist: the fast layer's camera rides on the arm; every look is taken from this pose
    auto_park: bool = field(default_factory=_env_auto_park)  # DDC_AUTO_PARK: _settle parks (and re-perceives) after each reply
    close_up: bool = True  # DDC_CLOSEUP: look again close up before each grasp (_close_up)
    snapshots: bool = field(default_factory=lambda: not memory_on())  # DDC_WORLD_MEMORY off: the world is the latest look (_snapshot)
    xsl: bool = field(default_factory=_env_xsl)  # DDC_PROFILE=xsl: teammate mode, in effect on the real arm only (_xsl)
    # Multi-view snapshot (_scan_views): also look with joint 1 turned this many degrees each way from the scan pose; 0 = one view.
    # DDC_SCAN_VIEWS_DEG, default 24 in the xsl profile (tidy_desk.build_explore_views' left / right), else 0.
    scan_views_deg: float = field(default_factory=lambda: float(os.environ.get("DDC_SCAN_VIEWS_DEG", "24" if _env_xsl() else "0")))
    _snap_waited: bool = True  # snapshot mode: a tool already waited for this snapshot's catalog call (or there is none)
    _utterance: str = ""  # the one being handled (a stop word in it: the arm never moves to look)
    _seen: str | None = None  # xsl: what this sentence's look saw since the last flow (None, "one", "full")
    _prefetch_child: object | None = None  # xsl: teammate.prefetch's process (the board's catalog call ahead of his detector)
    _aimed: np.ndarray | None = None  # xsl: this flow's scan pose turned to the object (_aim), else None: the fixed one
    _look_due: bool = False  # scan mode, overhearing: the utterance's look waits until a tool shows it was for us
    runlog: RunLog = field(default_factory=RunLog)
    summary: dict = field(default_factory=dict)  # last handle(): RunLog timing summary
    _turn: int = 0  # handle() calls so far: confirmed=true counts only after the user has spoken again
    _refusal: tuple[str | None, int] = (None, 0)  # (the last refusal's error, how many times in a row): _tool_step's loop guard
    _full_look: bool = False  # on-demand mode: the world model holds a look at everything, not only queried objects
    _last: str | None = None  # id of the object most recently picked or placed ("它")
    _drawer_item: str | None = None  # drawer mode: what the gripper took out of a drawer
    _failed_where: set[str] = field(default_factory=set)  # this utterance: places the model's place() failed at
    _asked_where: str | None = None  # this utterance: the last place the model asked for (where to put a leftover)
    _pointed: bool = False  # this utterance ended pointing at something: leave the arm there
    _stopped: bool = False  # a tool asked to stop: nothing more may move
    _beyond: dict | None = None  # this place: the out_of_reach failure for the part of a side out of reach
    _side: tuple | None = None  # this place: (reference, side) of a next_to:X:side
    _over: dict | None = None  # this tool call was made with override: tool, reason, dry, the workspace before widening
    _held_shape: tuple | None = None  # (outline relative to the grip point, gripper yaw, width, grip z) of what pick took
    poses_file: Path | None = poses.DEFAULT_PATH  # save_pose writes here; None (sim): only in memory
    _hmap: HeightMap = field(default_factory=HeightMap)  # mid-level floor checks: _heights
    _free: np.ndarray | None = None  # per cell never seen: the lowest height any view saw through its column (_see_through)
    _pts_cache: dict = field(default_factory=dict)  # id -> (frame key, its 3D points): one deprojection per frame
    _pick_notes: dict = field(default_factory=dict)  # (id, world version, held) -> the planner's 能抓 / 不能抓 for the world note
    _close: dict = field(default_factory=dict)  # id -> (world frame_seq, its 3D points from the close-up look before the grasp)
    _missed: dict = field(default_factory=dict)  # id -> time.time() a grasp at it missed: where it was is stale until seen again
    _heights_job: threading.Thread | None = None  # the utterance look's height-map update, run while the LLM thinks
    _note_job: threading.Thread | None = None  # after a reply: the planner's verdicts for the next world note, ahead of time
    sdk: object | None = None  # sdk_engine.SdkEngine when DDC_AGENT_ENGINE=sdk (built on the first handle); None: the loop below

    @property
    def m(self) -> Manipulator:
        return self.manip or self.skills

    @property
    def _snapping(self) -> bool:
        """Snapshot mode in effect: world mode (a fast layer); the on-demand detectors look at everything each time anyway."""
        return self.snapshots and self.fast is not None

    @property
    def _lendable(self) -> bool:
        """The teammate's flows can run: the real arm (``RosArm.lend``), not read-only."""
        return not self.readonly and hasattr(self.skills.arm, "lend")

    @property
    def _xsl(self) -> bool:
        """Teammate mode in effect: DDC_PROFILE=xsl on an arm the teammate's flows can drive."""
        return self.xsl and self._lendable

    def handle(self, utterance: str) -> str:
        """Reply to speak; "" when overhearing and the utterance was not for us."""
        self._turn += 1
        uid = self.runlog.begin(utterance)
        reply = ""
        try:
            if self.sdk is None and _env_engine() == "sdk":
                from .sdk_engine import SdkEngine  # only then: a board without openai-agents still runs native

                self.sdk = SdkEngine(self)
            reply = self.sdk.run(utterance) if self.sdk is not None else self._handle(utterance)
        except Exception as e:  # not KeyboardInterrupt: after Ctrl+C (the e-stop) nothing may move
            reply = f"出错了：{type(e).__name__}: {e}"
            try:  # the LLM / network died mid-task: still do not leave the arm holding something
                reply += self._settle("", utterance)
            except Exception:  # noqa: BLE001 - best effort; the original error is the one to report
                log.exception("settle after a failed utterance")
            raise
        finally:
            self._join("_heights_job")
            if not self._snapping and not self._xsl and (self.fast is not None or self.world.objects()):  # planning per object (~0.7 s each in the sim), off the next utterance's path
                self._note_job = threading.Thread(target=self._world_note, name="world-note", daemon=True)
                self._note_job.start()
            self.summary = self.runlog.end(reply)
            log.info("%s %s", uid, self.summary["text"])
        return reply

    def _handle(self, utterance: str) -> str:
        self._begin(utterance)
        system, tools, image = self._prompt()
        messages = [{"role": "system", "content": system}, *self._history, {"role": "user", "content": utterance}]
        reply = "抱歉，这件事我没能在限定步数内完成。"
        n, view = 0, None  # tools so far; the overhead view after the last one
        seen = None  # world.frame_seq of the view attached to messages
        prefaced = False  # one spoken line per utterance, before its first tool
        for _ in range(self.max_steps):
            if image and self.world.frame_seq != seen:
                seen = self.world.frame_seq
                self._attach_view(messages)
            t0 = time.monotonic()
            msg = self.llm.chat(messages, tool_schemas(tools))
            self.timings.append(("llm", time.monotonic() - t0))
            calls = msg.get("tool_calls") or []
            if calls and not prefaced:
                prefaced = True
                line = (msg.get("content") or "").strip() or ack(calls[0]["function"]["name"])
                self.runlog.event("preface", text=line)
                if self.on_preface:
                    self.on_preface(line)
            elif calls and msg.get("content"):
                self.runlog.event("think", text=msg["content"])
                if self.on_think:
                    self.on_think(msg["content"])
            messages.append({"role": "assistant", "content": msg.get("content") or "", **({"tool_calls": calls} if calls else {})})
            if not calls:
                reply = (msg.get("content") or "").strip() or "好的。"
                break
            shown = None  # view()'s picture: a tool message carries text only, so it follows the tool results via _show
            for call in calls:
                name = call["function"]["name"]
                try:
                    args = json.loads(call["function"].get("arguments") or "{}")
                except json.JSONDecodeError:
                    args = {}
                n += 1
                result, view, img = self._tool_step(name, args, n, view)
                shown = img if img is not None else shown
                if result.get("stop"):
                    # End this utterance without trying another movement or release.
                    reply = result["error"]
                    self._stopped = True
                    break
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps(result, ensure_ascii=False)})
            else:
                if shown is not None:
                    self._show(messages, shown, "（view 看到的画面）")
                    seen = self.world.frame_seq  # the zoom is the image in context: no whole-table view over it until the world changes
                continue
            break
        return self._finish(reply, [utterance])

    def _begin(self, utterance: str) -> None:
        """Per utterance, either engine: reset its state and look at the table."""
        self._asked_where, self._pointed, self._stopped = None, False, False
        self._failed_where, self._utterance = set(), utterance
        self._lent = []
        self.timings = []
        # The world as it is when the user speaks. Overheard chatter must not move the arm to the scan pose:
        # then the look waits for the first tool call (the model took it as meant for us).
        self._look_due = bool(self.scan_pose and self.overhear) and not self._xsl
        self._seen = None  # xsl: what this sentence's look saw (None, "one", "full"); look snapshots lazily
        if not self._look_due and not self._xsl:
            primed = time.monotonic() - getattr(self, "_primed_at", -PRIME_S) < PRIME_S
            if primed:  # looked while the user was still saying it (prime)
                self.runlog.event("perceive_primed", ago_s=round(time.monotonic() - self._primed_at, 2))
            else:  # the preface does not wait for the height map; a snapshot always looks (a console idle step is not this utterance's)
                self._perceive("utterance", fresh=bool(self.scan_pose) or self._snapping, wait=False, snapshot=True)
        self._primed_at = -PRIME_S

    def prime(self) -> None:
        """The console heard the arm's name mid-sentence: look now, while the sentence goes on, so the utterance need not
        (12-06: the look at the start of an utterance took up to 3.6 s on the board). Never with a scan pose: that
        would move the arm before anyone asked."""
        if self.scan_pose or self.fast is None or self._xsl:
            return
        self._perceive("prime", wait=False, snapshot=True)
        self._primed_at = time.monotonic()

    def _prompt(self) -> tuple[str, list, bool]:
        """(system prompt, the TOOLS entries offered, whether each round sees the newest overhead view)."""
        if self._xsl:  # no motion of ours, no world note, no per-round view: the model looks with look
            flows = [t for t in teammate.tools() if not (_no_containers() and t[0] in CONTAINER_FLOWS)]
            return (XSL_SYSTEM + (XSL_NO_CONTAINERS if _no_containers() else "") + (OVERHEAR if self.overhear else ""),
                    [XSL_LOOK if t[0] == "look" else t for t in TOOLS if t[0] in XSL_TOOL_NAMES] + ESTOP_TOOLS + flows, False)
        system = SYSTEM + (OVERHEAR if self.overhear else "")
        if self._snapping:
            for old, new in SNAPSHOT_LINES.items():
                system = system.replace(old, new)
        tools = TOOLS
        if self.drawers:
            tools = [tool for tool in TOOLS if tool[0] in DRAWER_TOOL_NAMES] + DRAWER_TOOLS
            system += "\n- 当前是抽屉模式：先查清单，按请求开抽屉；取物时按开、取、递（place where=user）、关的顺序。不要把轨迹执行完说成实物已确认。"
        if self._lendable:  # the real arm: the teammate's flows, and his drawer flow instead of our replayed ones
            tools = [tool for tool in tools if tool[0] not in TEAMMATE_DRAWER] + teammate.tools()
            system += teammate.PROMPT
        if self.readonly:
            tools = [tool for tool in tools if tool[0] in READONLY_TOOL_NAMES]
            system += READONLY
        tools = [(n, d + "现有位姿：" + "、".join(sorted(self.skills.poses)) + "。" if n == "go_pose" else d, p) for n, d, p in tools]
        if self._snapping:
            tools = [(n, *HISTORY_SNAPSHOT) if n == "history" else (n, d, p) for n, d, p in tools]
        image = os.environ.get("DDC_AGENT_IMAGE", "on") != "off"  # each round sees the newest overhead view
        system += (VIEW_NOTE if image else "") + self._world_note()
        return system, tools, image

    def _tool_step(self, name: str, args: dict, n: int, view) -> tuple[dict, object, np.ndarray | None]:
        """Run the n-th tool call of the utterance, logged, either engine: (result, the view after it, view()'s picture or None)."""
        if self.on_tool_start:
            self.on_tool_start(name, args)
        # The view before a tool is the one after the previous tool; only the first needs its own.
        view = view or self.runlog.frame(f"{n:02d}-{name}-before", self._view())
        self.runlog.event("tool_start", name=name, args=args, frame=view)
        if self._look_due and name != "recall":
            self._look_due = False
            self._perceive("utterance", snapshot=True)
        q0 = self.skills.arm.joint_angles() if name in MOTION_TOOLS else None
        t0 = time.monotonic()
        result = self.run_tool(name, args)
        self._repeated(name, result)
        shown = result.pop("_image", None)
        if shown is not None:
            self.runlog.frame(f"{n:02d}-{name}-image", shown)
        dt = time.monotonic() - t0
        self.timings.append((name, dt))
        moved = q0 is not None and np.max(np.abs(self.skills.arm.joint_angles() - q0)) > MOVED_RAD
        if self._xsl:  # his flows: no look after them (_lend marks the snapshot stale; the next look takes a new one)
            pass
        elif (self._snapping and q0 is not None and (moved or result.get("ok")) and not (self.scan_pose and name in KEEP_POSE)
                and not self.m.state()["holding"]):
            # Snapshot mode: after every arm action the world is rebuilt from a new look (with the camera on the arm not
            # after a move that is to stay where it is: the look would take the arm away from there). Not while holding:
            # the arm over the bench hides part of it, and the look before the pick is what placing must plan on
            # (sim bench clutter-2 12-06: a snapshot right after the pick lost the hidden objects, place failed 3 times).
            self._perceive(name, snapshot=True, keep_heights=name in STILL_MOVES)
        elif moved and not result.get("ok"):
            # The arm moved and something went wrong (missed grasp, knocked object): look again before the next
            # try. A failure that moved nothing (a lookup that found nothing, a refused target) changed nothing
            # to look at. After a success the world model is already right (hold / release), and the next
            # utterance's look confirms it: ~0.4 s of sim rendering saved per motion.
            self._perceive(name)
        view = self.runlog.frame(f"{n:02d}-{name}-after", self._view())
        self.runlog.event("tool", name=name, args=args, result=result, seconds=round(dt, 3), frame=view)
        if self.on_tool:
            self.on_tool(name, args, result)
        if name in MOTION_TOOLS:
            self._pointed = name in KEEP_POSE and bool(result.get("ok"))
        return result, view, shown

    def _repeated(self, name: str, result: dict) -> None:
        """Loop guard: the same refusal (same error, whatever tool or dry_run asked) again gets a plain note and the
        refusal's own way out, so the model stops rephrasing the same call (真机 12-06：同一句「只能先竖直往上抬」被拒约
        20 次). Successful queries in between do not reset it; a successful motion does. No cap: the model still decides."""
        err = None if result.get("ok", True) else result.get("error")
        if not err:
            if name in MOTION_TOOLS:  # the arm moved (or the gripper did): a fresh start
                self._refusal = (None, 0)
            return
        n = self._refusal[1] + 1 if self._refusal[0] == err else 1
        self._refusal = (err, n)
        if n >= 2:
            way = err.rsplit("：", 1)[1] if "：" in err else "先 get_state / height_at 看清现在的状态再换一种做法"
            result["repeated"] = (f"同样的原因已经连续 {n} 次被拒：换个说法或只改数字再调还会被拒。改做这个：{way}；"
                                  "做不到就换别的做法，或者告诉用户卡在哪里")

    def _finish(self, reply: str, said: list[str]) -> str:
        """Settle, then keep the exchange (``said``: what the user said, in order) for the next utterance."""
        speech, detail = split_reply(reply)  # what settle did is spoken, so it goes before the detail
        reply = self._settle(speech, "\n".join(said)) + (f"\n{DETAIL}{detail}" if detail else "")
        if self.overhear and IGNORE in reply:
            return ""  # not for us: keep it out of the history too
        # Keep only user/assistant text across turns: tool chatter would bloat every later request.
        # xsl: the checked tool outcomes go in too, so a later turn never builds on a success the check took back (12-07 05:12)
        kept = reply + (f"\n（工具结果：{'；'.join(lent)}）" if (lent := self._lent) else "")
        self._history = (self._history + [{"role": "user", "content": u} for u in said] + [{"role": "assistant", "content": kept}])[-2 * self.history_turns :]
        return reply

    def _settle(self, reply: str, utterance: str) -> str:
        """End every utterance with empty hands and the table in view (主人 2026-12-05：「我期望他所有东西的话都应该
        是放在某个地方，而不是拿在手里」): put down whatever is still held, then park out of the overhead
        camera's view and look once. Returns ``reply`` with what it did (or could not do) appended.

        Nothing moves in teammate mode (DDC_PROFILE=xsl), read-only, in drawer mode, halted, after a tool asked to stop, for chatter that was
        not for us, for a sentence with a stop word, or once the arm reports a fault (collision, ...). After a
        successful point only the park is skipped (DDC_AUTO_PARK=off skips the park and the look after it): the pose is the answer, but nothing stays in the hand."""
        if (self._xsl or self.readonly or self.drawers or self._stopped or self.skills.arm.halted or IGNORE in reply
                or any(w in utterance for w in STOP_WORDS)):
            return reply
        if self.m.state()["holding"]:
            k = self.world.held
            if k is None:
                return reply + "（夹爪里好像还夹着东西，但我不知道是什么，没有自动放下，请看一下。）"
            t = self.world.get(k)
            name = t.name if t is not None and t.name else "东西"
            res: dict = {}
            for where in self._leftover_order():
                if (why := self._fault()) is not None:
                    return reply + f"（{why}，我没有再动，手里还拿着{name}。）"
                spot = LEFTOVER_SPOT.get(where, where)

                def put(where=where, spot=spot) -> dict:  # the logged result says how it ended, not only ok
                    r = self.run_tool("place", {"where": where})
                    return {**r, "final_state": f"已放下，手里空了：{name}在{spot}" if r.get("ok") else f"没放下，手里还拿着{name}"}

                res = self._auto("place", {"where": where, "auto": True}, put)
                if res.get("ok"):
                    reply += f"（{name}没能留在手里，" + (f"{res['note']}了。）" if res.get("note") else f"我已经把它放到{spot}了。）")
                    break
            else:
                return reply + f"（我手里还拿着{name}，没能放下：{res.get('error', '')}。请帮我接一下。）"
        if not self.auto_park:  # DDC_AUTO_PARK=off: stay where the last action left the arm, no park, no re-look
            return reply
        park = self.skills.poses.get("park")
        if not self._pointed and park is not None and np.max(np.abs(self.skills.arm.joint_angles() - park)) > 0.05:
            if (why := self._fault()) is not None:
                out = "请点「回到 READY」。" if self.m.state()["arm_status"] == "OUTSIDE_SAFETY_BOX" else ""
                return reply + f"（{why}，没有回待命位置。{out}）"
            res = self._auto("settle", {"to": "park"}, lambda: {"ok": self.m.move_to("park")})
            if not res["ok"] and self.m.state()["arm_status"] == "OUTSIDE_SAFETY_BOX":  # never recovers on its own
                return reply + "（超出安全区，没有回待命位置。请点「回到 READY」。）"
        if not self.scan_pose:  # a look from the scan pose would leave the arm there: the next utterance looks first
            self._perceive("settle", snapshot=True)
        return reply

    def _leftover_order(self) -> list[str]:
        """Where ``_settle`` tries to put down what is still held, in order: the place last asked for, then the
        user's side or back where it was (a side of something that did not work: back first, review 12-06);
        never a place that already failed this utterance."""
        rest = ("back", "user") if (self._asked_where or "").replace("：", ":").count(":") >= 2 else ("user", "back")
        return list(dict.fromkeys(w for w in (self._asked_where, *rest) if w and w not in self._failed_where))

    def _fault(self) -> str | None:
        """The arm's fault in words, or None while it may still move (NORMAL, or only a refused target)."""
        status = self.m.state()["arm_status"]
        return None if status in SETTLE_OK else ARM_STATUS_ZH.get(status, f"机械臂报 {status}")

    def _auto(self, name: str, args: dict, fn) -> dict:
        """A motion the agent makes on its own, logged like a tool call; an exception becomes a failed result."""
        t0 = time.monotonic()
        try:
            result = fn()
        except Exception as e:  # noqa: BLE001 - e.g. ArmError from the real arm: report, never lose the reply
            result = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        dt = time.monotonic() - t0
        self.timings.append((name, dt))
        self.runlog.event("tool", name=name, args=args, result=result, seconds=round(dt, 3))
        if self.on_tool:
            self.on_tool(name, args, result)
        return result

    def _perceive(self, why: str, fresh: bool = True, wait: bool = True, snapshot: bool = False, keep_heights: bool = False,
                  multi: bool = True) -> None:
        """Run the fast layer; ``multi=False``: one view even with ``scan_views_deg``; ``fresh=False`` skips it when it ran within its period (console idle loop).
        ``wait=False``: the height map updates in the background (the arm is not moving); ``_heights`` waits for it.
        With ``scan_pose`` the arm first goes there (the camera's pose comes from the flange, per frame); the
        time it takes is logged as ``scan_s``. No look if it cannot get there: another pose's view would not
        line up with the masks of earlier looks. ``snapshot`` (snapshot mode only): the world is rebuilt from this look
        (``_snapshot``), only when the look happens: a look that cannot happen (holding, in scan mode) keeps the last one."""
        if self.fast is None:
            return
        extra = {}
        if self.scan_pose:
            if (why_not := self._scan_blocked()) is not None:
                self.runlog.event("perceive_skipped", after=why, why=why_not)
                return
            t0 = time.monotonic()
            if not self.m.move_to(self.scan_pose):
                self.runlog.event("perceive_skipped", after=why, why="没能到扫描位")
                return
            extra["scan_s"] = round(time.monotonic() - t0, 3)
        if snapshot and self._snapping:
            self._snapshot(why, keep_heights)
            if multi and self.scan_pose and self.scan_views_deg and hasattr(self.fast, "refresh_views"):
                self._scan_views(why)
        if (self.fast.step() if fresh else self.fast.maybe_step()) is not None:
            if (reg := getattr(getattr(self.fast, "camera", None), "registration", None)) is not None:
                extra["overhead_reg"] = reg.quality  # live 335 pose from the base-plate tapes (tapes.py)
            self.runlog.event("perceive", after=why, seconds=round(self.fast.seconds, 3), version=self.world.version, **extra)
            frame, T = getattr(self.fast, "latest", None) or (self.world.frame, self.world.frame_T)  # catalog: this step's frame
            if getattr(frame, "depth_m", None) is not None:  # the mid-level tools' height map too, the arm as it is now
                if wait:
                    self._heights(frame, T)
                else:
                    self._heights_later(frame, T)

    def _scan_views(self, why: str) -> None:
        """Multi-view snapshot (主人 12-07「look 的固定视角不够大……也做多视角」): frames at the scan pose and with joint 1
        turned ``scan_views_deg`` each way (tidy_desk.build_explore_views: left = joint 1 +), each sent to the catalog as soon
        as it is taken while the arm moves on, then back at the scan pose; the catalog layer lifts each view with its own
        T_base_cam and merges them into the snapshot (catalog.merge_views). The side moves are ``arm.move_j`` (its limits,
        speed scale and stop checks); one that fails or is blocked is skipped, never the look."""
        t0 = time.monotonic()
        q0 = np.asarray(self.skills.poses[self.scan_pose], float)
        views, moves = [self.fast.start_view("center")], {}
        for name, d in (("left", self.scan_views_deg), ("right", -self.scan_views_deg)):
            t1 = time.monotonic()
            try:
                why_not = self._scan_blocked() or (None if self.skills.arm.move_j(q0 + np.radians([d, 0, 0, 0, 0, 0])) else "没能转过去")
            except Exception as e:  # noqa: BLE001 - e.g. ArmError: this view is lost, not the look
                why_not = f"{type(e).__name__}: {e}"
            moves[name] = round(time.monotonic() - t1, 3)
            if why_not:
                self.runlog.event("scan_view_skipped", after=why, view=name, why=why_not)
                continue
            views.append(self.fast.start_view(name))
        t1 = time.monotonic()
        try:
            back = bool(self.m.move_to(self.scan_pose))
        except Exception:  # noqa: BLE001 - as a failed side move: report it, keep the views taken
            log.exception("multi-view: back to the scan pose")
            back = False
        moves["back"] = round(time.monotonic() - t1, 3)
        self.fast.refresh_views(views, done=lambda info: self.runlog.event("scan_views_merged", after=why, **info))
        self.runlog.event("scan_views", after=why, views=[v["name"] for v in views], move_s=moves, back=back,
                          seconds=round(time.monotonic() - t0, 3))

    def _snapshot(self, why: str, keep_heights: bool = False) -> None:
        """Snapshot mode: forget every object but the held one (``WorldModel.reset``), what the fast layer kept of earlier
        frames, the per-object caches, and the height map (cells under the arm kept their last reading) unless
        ``keep_heights`` (a move that touched nothing: the hand still hides what it hid). The next step builds anew."""
        self._join("_note_job")
        if not keep_heights:
            self._join("_heights_job")
            self._hmap, self._free = HeightMap(), None
        self.world.reset()
        if (forget := getattr(self.fast, "forget", None)) is not None:
            forget()
        self._close.clear()
        self._missed.clear()
        self._pts_cache.clear()
        self._snap_waited = not hasattr(self.fast, "settle")
        self.runlog.event("snapshot", after=why, kept=self.world.held, heights="kept" if keep_heights else "new")

    def _heights_later(self, frame, T) -> None:
        """``_heights(frame, T)`` in the background while the LLM thinks (~0.3 s on the laptop, seconds on the board);
        ``_heights()`` and the end of the utterance wait for it."""
        try:  # the arm as it is with this frame: a tool may move it before the thread is done
            arm = arm_line(self.skills.arm), self.skills.tcp_pose()
        except Exception:  # noqa: BLE001 - as in _heights: no map update, the mid-level tools refuse
            log.exception("height map: no arm state")
            return
        self._join("_heights_job")
        self._heights_job = threading.Thread(target=self._heights, args=(frame, T, arm), name="heights", daemon=True)
        self._heights_job.start()

    def _scan_blocked(self) -> str | None:
        """Why the arm must not go to the scan pose to look now, or None: stopped (e-stop, a stop word, a tool said
        stop), an arm fault, or something in the hand (the scan pose tilts the wrist ~35 deg and turns joint 6 round)."""
        if self.skills.arm.halted or self._stopped or any(w in self._utterance for w in STOP_WORDS):
            return "停"
        if (why := self._fault()) is not None:
            return why
        return "手里拿着东西" if self.m.state()["holding"] else None

    def _view(self):
        """The overhead view for the run log (only when logging). World mode reuses the fast layer's last
        frame, no render; otherwise the camera is read and the time counted as log_frames in the summary."""
        if not self.runlog.enabled:
            return None
        if self.fast is not None:
            return self.world.frame.rgb if self.world.frame is not None else None
        t0 = time.monotonic()
        try:
            return self.skills.overhead.read().rgb
        except Exception:  # noqa: BLE001 - a log picture is never worth failing a tool
            return None
        finally:
            self.runlog.event("log_frame", seconds=round(time.monotonic() - t0, 3))

    def _attach_view(self, messages: list[dict]) -> None:
        """Show the model the world's newest view, outlined and labelled with the world model's ids, as the user sees the table."""
        if (parts := self._view_parts()) is not None:
            self._insert(messages, parts)

    def _view_parts(self) -> list[dict] | None:
        """The world's newest view as message parts (_image_parts), None before the first frame."""
        w = self.world
        with w.changed:
            frame = w.frame
            objs = [t for t in w.objects() if t.mask is not None and t.frame_seq == w.frame_seq]
        if frame is None:
            return
        rgb, dets = self._upright(frame.rgb, [Detection(t.id, t.bbox, 1.0, t.mask) for t in objs])
        return self._image_parts(numbered(rgb, dets, [t.id for t in objs]), "（这是最新的俯拍画面）", frame_seq=w.frame_seq, ids=[t.id for t in objs])

    def _show(self, messages: list[dict], rgb: np.ndarray, caption: str, **event) -> None:
        """The one place an image enters ``messages`` (_image_parts, then _insert)."""
        if (parts := self._image_parts(rgb, caption, **event)) is not None:
            self._insert(messages, parts)

    def _image_parts(self, rgb: np.ndarray, caption: str, **event) -> list[dict] | None:
        """``rgb`` as a JPEG message part with ``caption`` (logged once here); None if it does not encode."""
        ok, jpg = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not ok:
            return None
        self.runlog.event("agent_image", bytes=len(jpg), caption=caption, **event)
        return [{"type": "text", "text": caption}, {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(jpg).decode()}}]

    @staticmethod
    def _insert(messages: list[dict], parts: list[dict]) -> None:
        """Every earlier image in ``messages`` becomes a line of text (only the newest is paid for in tokens), then
        ``parts`` go in, inside the utterance when it is the last message. Items without a role or content (the SDK
        engine's tool calls and results) are passed over."""
        for m in messages:
            if isinstance(m.get("content"), list):
                m["content"] = [p if p.get("type") != "image_url" else {"type": "text", "text": "（之前的画面已省略）"} for p in m["content"]]
        if messages[-1].get("role") == "user" and isinstance(messages[-1].get("content"), str):  # the utterance itself: the view the user spoke over
            messages[-1]["content"] = [{"type": "text", "text": messages[-1]["content"]}, *parts]
        else:
            messages.append({"role": "user", "content": parts})

    def _upright(self, rgb: np.ndarray, dets: list[Detection]) -> tuple[np.ndarray, list[Detection]]:
        """A view turned round (the wrist scan pose has the camera in front of the gripper) turned back to how the user
        sees the table, or 「左边那个」 would be mirrored."""
        w = self.world
        if w.frame_T is None or w.frame_T[:2, 1] @ self._user_axes()[1] >= 0:
            return rgb, dets
        H, W = rgb.shape[:2]
        return np.ascontiguousarray(rgb[::-1, ::-1]), [
            Detection(d.label, (W - d.bbox[2], H - d.bbox[3], W - d.bbox[0], H - d.bbox[1]), d.score,
                      None if d.mask is None else d.mask[::-1, ::-1]) for d in dets]

    def _world_note(self) -> str:
        objs = self.world.objects()
        if not objs and self.fast is None:
            return ""
        lines = []
        for t in objs:
            x, y, _ = t.position
            name = "命名中" if t.pending else f"{t.name} 名字置信{t.name_confidence:.2f}"
            # snapshot mode: no planning here (the world is rebuilt on every utterance; look plans what it lists)
            pick = self._can_pick(t, plan=not self._snapping)
            where = "在手里" if t.id == self.world.held else f"位置({x:.2f},{y:.2f})" + (f" {pick}" if pick else "")
            lines.append(f"{t.id} {name} {where} 大小{'x'.join(f'{v:g}' for v in t.size_cm())}cm")
        held = self.world.held or "无"
        if not self._snapping:
            return (f"\n- 世界模型（版本 {self.world.version}，只描述现在）：{'；'.join(lines) or '桌上没看到物体'}。"
                    f"手里拿着：{held}。最近操作的物体：{self._last or '无'}。")
        seen = "；".join(lines) or ("正在重新看桌面，先 look" if self.world.snapped else "桌上没看到物体")
        diff = self._changes_text()
        return (f"\n- 现在看得见的（只是这一刻的画面，编号随时会变）：{seen}。手里拿着：{held}。最近操作的物体：{self._last or '无'}。"
                + (f"和上一次看相比：{diff}。" if diff else ""))

    def _changes_text(self) -> str:
        """多了 / 少了 since the previous snapshot, in words; "" when nothing changed or there is no previous one."""
        c = self.world.changes()
        if not c:
            return ""
        fmt = lambda d: "、".join(f"{k}×{v}" if v > 1 else k for k, v in d.items())
        return "，".join(f"{k} {fmt(d)}" for k, d in c.items() if d)

    # -- tools -----------------------------------------------------------------------------------
    def run_tool(self, name: str, args: dict) -> dict:
        if self.readonly and name not in READONLY_TOOL_NAMES:
            return {"ok": False, "error": "只读模式：机械臂不能动"}
        if name in ("estop", "resume") and not self._xsl:
            return {"ok": False, "error": f"unknown tool {name}"}
        if self.skills.arm.halted and name not in ("recall", "view", "history", "estop", "resume"):
            return {"ok": False, "error": "机械臂已急停，需要先恢复"}
        if self._xsl and _no_containers() and name in CONTAINER_FLOWS:
            return {"ok": False, "error": "今晚抽屉和盒子先不碰（主人定的），这个先不做"}
        if self._xsl and name not in XSL_TOOL_NAMES | TEAMMATE_TOOLS | TEAMMATE_DRAWER | {"estop", "resume"}:
            return {"ok": False, "error": "队友模式下没有这个工具"}
        if name in TEAMMATE_TOOLS and not self._lendable:
            return {"ok": False, "error": "这个工具只在真机上可用"}
        if self.drawers and name not in TEAMMATE_TOOLS and not (self._lendable and name in TEAMMATE_DRAWER):
            if name not in DRAWER_TOOL_NAMES and all(name != tool[0] for tool in DRAWER_TOOLS):
                return {"ok": False, "error": "抽屉模式只允许示教过的抽屉动作"}
            if self.drawers.faulted and name not in ("recall", "drawer_lookup"):
                return {"ok": False, "error": "上一次抽屉动作中断，需人工复位后重启"}
        fn = getattr(self, f"_t_{name}", None)
        if fn is None:
            return {"ok": False, "error": f"unknown tool {name}"}
        if not self._snap_waited and not self._xsl and name not in NO_WORLD_TOOLS and self.world.snapped:
            self._snap_waited = True  # once per snapshot: a model that is down must not cost every tool the wait
            self._await_catalog("重新看")  # the objects of this snapshot are in the catalog call in flight
        args, inner = dict(args), None
        if name == "dry_run" and isinstance(args.get("args"), dict):
            inner = args["args"] = dict(args["args"])
        over = any([str(a.pop("override", "")).lower() == "true" for a in (args, inner) if a is not None])  # pop both
        reason = " ".join(str(a.pop("reason", "") or "") for a in (args, inner) if a is not None).strip()
        ws = self.skills.ws
        if over:  # the reach advice off for this call (planner and L1 alike); the rule sites log what they let through
            self._join("_note_job")  # the verdicts for the world note are the advice's, not this call's
            self._over = {"tool": str(args.get("tool")) if inner is not None else name, "reason": reason, "dry": inner is not None, "ws": ws}
            self.skills.ws = self.skills.feas.ws = ws.widened()
        try:
            return fn(**args)
        except TypeError as e:
            return {"ok": False, "error": f"参数不对：{e}"}
        except Exception as e:  # noqa: BLE001 - a hardware/perception failure becomes a tool error the LLM can explain
            return {"ok": False, "error": f"{type(e).__name__}: {e}"}
        finally:
            if over:
                self._over, self.skills.ws, self.skills.feas.ws = None, ws, ws

    @property
    def _ws0(self):
        """The workspace as configured (the reach advice), also while an override has widened ``skills.ws``."""
        return self._over["ws"] if self._over else self.skills.ws

    def _overridable(self, rule: str, risk: str, **extra) -> dict | None:
        """A planner rule of thumb broken: None when this call overrides it (logged), else the answer for the model."""
        if self._over is None:
            return {"ok": False, "reason": rule, "rule": rule, "error": risk, "risk": risk, "can_override": True, **extra,
                    "suggestion": "照实说明风险；你判断可以接受就带 override=true 和 reason 再调用"}
        if not self._over["dry"]:
            o = self._over
            self.runlog.event("override", tool=o["tool"], rule=rule, risk=risk, reason=o["reason"])
            self._record(f"override:{o['tool']}", f"{rule}：{risk}；理由：{o['reason'] or '未说明'}", True)
        return None

    def _far(self, p) -> dict | None:
        """The reach advice (``Workspace.r_max``) at TCP point ``p``: None inside it or overridden, else the risk."""
        r, r_max = float(np.hypot(p[0], p[1])), self._ws0.r_max
        return None if r <= r_max + 1e-6 else self._overridable("reach", f"离底座 {r:.2f} 米，超出常用范围 {r_max:.2f} 米，可能够不准")

    def _record(self, action: str, query: str, ok: bool, position=None) -> None:
        pos = None if position is None else [round(float(v), 3) for v in position]
        self.log.append(Event(time.time(), action, query, ok, pos))

    def _observe(self, found: list[FindResult], full: bool) -> list[str]:
        """On-demand mode: put the detector's (named) results into the world model; ``full`` = a look at
        everything, so what it no longer shows is gone (the held object excepted)."""
        segs = []
        for r in found:
            region = r.detection.mask if r.detection.mask is not None else box_mask(r.frame.rgb.shape[:2], r.detection.bbox)
            segs.append(Segment(r.located, r.detection.bbox, r.detection.mask, appearance(r.frame.rgb, region), None,
                                r.detection.label, float(r.detection.score), metric_area(r.frame, region)))
        if full:
            self._full_look = True
        frame = found[0].frame if found else None
        return self.world.observe(segs, source=f"detector@{frame.timestamp:.2f}" if frame else "detector", full=full, frame=frame, miss_limit=1)

    def _find(self, target: str) -> tuple[str, Track] | list[str] | None:
        """(id, object) for an id or a description; a list of ids when a description fits several."""
        k = target.strip().upper()
        if (t := self.world.get(k)) is not None:
            return k, t
        if ID.fullmatch(k):  # a stale id: searching the text "C" would grab whatever the detector likes
            return None
        if self.fast is not None:
            ids = self._resolve(target)
            return ids if len(ids) > 1 else (ids[0], self.world.get(ids[0])) if ids else None
        res = self.skills.find(target, park=not self.readonly)
        if res is None:
            return None
        (k,) = self._observe([res], full=False)
        return k, self.world.get(k)

    def _resolve(self, query: str) -> list[str]:
        """World mode: ids of the objects matching a description, best first: names that contain it (or
        are contained in it), else the vision LLM picks from the numbered current view (written back)."""
        q = query.strip()
        hits = self._named(q)
        if not hits and hasattr(self.fast, "settle"):  # catalog: the item may be in the catalog call in flight (or a new one)
            self._await_catalog(q)
            hits = self._named(q)
        objs = [t for t in self.world.objects() if t.id != self.world.held]
        if hits or self.resolver is None:  # several hits ("方块": red and yellow) go back as such, never just the first
            return hits
        w = self.world
        with w.changed:
            frame = w.frame
            cands = [t for t in objs if t.present and t.mask is not None and t.frame_seq == w.frame_seq]
        if frame is None or not cands:
            return []
        rgb, dets = self._upright(frame.rgb, [Detection(t.name, t.bbox, t.name_confidence, t.mask) for t in cands])
        closeups = mosaic([t.crop for t in cands]) if all(t.crop is not None for t in cands) else None  # the namer's own tiles
        picks = self.resolver.pick(rgb, dets, q, closeups)
        for i, name in picks:
            t = cands[i]
            if name and (t.pending or not t.name or t.name_confidence < RESOLVED_CONFIDENCE):  # before (or instead of) the namer
                w.set_name(t.id, t.rev, name, confidence=RESOLVED_CONFIDENCE, by="resolve")
        self.runlog.event("resolve", query=q, ids=[cands[i].id for i, _ in picks])
        return [cands[i].id for i, _ in picks]

    def _named(self, q: str) -> list[str]:
        """Ids of the objects whose name (or a catalog alias) contains ``q`` or is contained in it; 色 does not count
        (红色胶带 is 红胶带)."""
        q = q.replace("色", "")
        return [t.id for t in self.world.objects() if t.id != self.world.held and t.name and not t.pending
                and any(n in q or q in n for n in (x.replace("色", "") for x in (t.name, *t.attributes.get("aliases", ()))) if n)]

    def _await_catalog(self, why: str) -> None:
        """Catalog fast layer: wait for its call in flight (or a new one): the world is empty or the item asked for missing."""
        t0 = time.monotonic()
        done = self.fast.settle()
        self.runlog.event("wait_catalog", why=why, seconds=round(time.monotonic() - t0, 3), done=done)

    def _target(self, tool: str, target: str) -> tuple[str, Track] | dict:
        """The object a tool acts on, or the tool's error answer (unknown, or several fit the description)."""
        hit = self._find(target)
        if isinstance(hit, tuple):
            return hit
        self._record(tool, target, False)
        if hit:
            return {"ok": False, "need_confirm": True, "candidates": [self._describe(t) for k in hit if (t := self.world.get(k))],
                    "reason": "描述对得上好几个物体：问用户要哪一个，再用编号调用"}
        return {"ok": False, "error": self._missing(target)}

    @staticmethod
    def _missing(target: str) -> str:
        return f"不认识编号 {target}，先 look" if ID.fullmatch(target.strip().upper()) else "没有在桌面上找到"

    def _describe(self, t: Track) -> dict:
        out = {"id": t.id, "name": t.name or "命名中", "name_confidence": round(float(t.name_confidence), 2),
               "position_m": [round(float(v), 3) for v in t.position], "size_cm": t.size_cm(),
               **({"can_pick": v} if not self._xsl and (v := self._can_pick(t, plan=self.fast is not None)) is not None else {})}
        if text := t.attributes.get("text"):
            out["text"] = text  # printed on the object: the strongest identity evidence
        if also := t.attributes.get("also_maybe"):
            out["also_maybe"] = list(also)  # xsl: other catalog items seen at its spot (catalog.same_spot)
        if t.pending:
            out["naming"] = True
        return out

    def _t_look(self, query: str = "", full: bool = False) -> dict:
        query, waited = query.strip(), False
        if self._xsl and self.fast is not None and self._seen not in (("full",) if full else ("one", "full")):
            self._perceive("look", snapshot=True, multi=bool(full))  # xsl: the snapshot is taken here, not per sentence or flow
            self._seen = "full" if full else "one"
            if hasattr(self.fast, "settle") and self.world.snapped:
                self._await_catalog("look")
                waited = self._snap_waited = True
        if self.fast is not None:  # world mode: read the world model, no vision call unless a description needs one
            if not query and self.world.pending():
                t0 = time.monotonic()
                done = self.world.wait_named(LOOK_WAIT_S)
                self.runlog.event("wait_naming", seconds=round(time.monotonic() - t0, 3), done=done)
            if not query and not waited and not self.world.objects() and hasattr(self.fast, "settle"):
                self._await_catalog("空")
            ids = self._resolve(query) if query else [t.id for t in self.world.objects()]
        else:
            stages = {}
            found = self.skills.scan(park=not self.readonly, query=query or SCAN_QUERY, timing=stages)  # read-only: never try to move
            t0 = time.monotonic()
            ids = self._observe(found, full=not query)
            t1 = time.monotonic()
            if not self.readonly:  # read-only: no joint reads on a look (height_at reads its own frame)
                if found and getattr(found[0].frame, "depth_m", None) is not None:  # this look's frame, arm parked
                    self._heights_later(found[0].frame, self.skills._T_overhead())
                else:  # nothing seen: no frame of this look to reuse
                    self._heights()
            stages.update(observe_s=round(t1 - t0, 3), heights_s=round(time.monotonic() - t1, 3))
        t0 = time.monotonic()
        self._record("look", query or f"{len(ids)} 个物体", True)
        objects = [self._describe(t) for k in ids if (t := self.world.get(k)) is not None]
        if self.fast is None:
            self.runlog.event("look_stages", **stages, describe_s=round(time.monotonic() - t0, 3), objects=len(objects))
        if not objects:
            return {"ok": False, "error": "没有找到" + (query or "物体")}
        out = {"ok": True, "objects": objects, **({"holding": self.world.held} if self.world.held else {})}
        if any(o.get("naming") for o in objects):
            out["note"] = "标 naming 的物体还在认，名字稍后才有；可以如实告诉用户还在认"
        if getattr(self.fast, "refreshing", False):
            out["note"] = "画面有变化，正在重新认，这份清单可能不是最新的"
        if any(o.get("also_maybe") for o in objects):
            out["also_maybe_note"] = "also_maybe：同一处还认出过这些东西，只算一件；告诉用户时说「X（也可能是 Y）」，要拿它时先跟用户确认是哪样"
        if unreg := getattr(self.fast, "unregistered", None):
            out["unregistered"] = unreg  # 桌上多出来的清单外东西：不认识、不能抓
        if self._snapping and not self._xsl and (diff := self._changes_text()):
            out["changes"] = diff + "（和上一次看相比）"
        return out

    def _t_point(self, target: str) -> dict:
        hit = self._target("point", target)
        if isinstance(hit, dict):
            return hit
        loc = hit[1].located
        ok = self.m.move_to(np.array([*loc.position[:2], loc.top_z + self.skills.ws.hover_clearance]))
        self._record("point", target, ok, loc.position)
        return {"ok": True, "id": hit[0]} if ok else self._failed("找到了但没能移过去")

    def _t_inspect(self, target: str) -> dict:
        hit = self._target("inspect", target)
        if isinstance(hit, dict):
            return hit
        k, seen = hit
        if self.skills.wrist is None:
            return {"ok": False, "error": "没有腕部相机"}
        loc = seen.located
        if not any(self.m.move_to(np.array([*loc.position[:2], loc.top_z + c])) for c in CLOSE_UP_M):
            self._record("inspect", target, False, loc.position)
            return self._failed("没法凑近看")
        rgb = self.skills.wrist.read().rgb
        h, w = rgb.shape[:2]
        # Only a detection near the image centre is the object under the camera, not a neighbour.
        dets = [d for d in self.skills.detector.detect(rgb, seen.name or "物体") if abs(d.center[0] - w / 2) < w / 4 and abs(d.center[1] - h / 2) < h / 4]
        best = dets[0] if dets else None
        seen.confirmed = best is not None and best.score >= CONFIDENT
        self._record("inspect", target, seen.confirmed, loc.position)
        return {"ok": True, "id": k, "name": best.label if best else None, "score": round(float(best.score), 2) if best else 0.0, "confirmed": seen.confirmed}

    def _t_pick(self, target: str, confirmed=False) -> dict:
        if self.m.state()["holding"]:
            return {"ok": False, "error": "手里已经拿着东西了，先放下" + ("" if self.world.held else "：移到空地上方用 place 或 set_gripper 张开")}
        d = self.drawers
        if d:
            if d.open_id is None:
                return {"ok": False, "error": "先查清单并打开对应抽屉"}
            ok = d.pick(target)
            self._record(f"pick:{d.open_id}", target, ok)
            if ok:
                self._drawer_item = target
                return {"ok": True}
            return {"ok": False, "error": "没能从抽屉里夹起来"}
        if self.fast is None and not self._full_look:  # place() must know everything on the table to keep clear of it
            self._observe(self.skills.scan(), full=True)
        hit = self._target("pick", target)
        if isinstance(hit, dict):
            return hit
        k, seen = hit
        if (why := _not_graspable(seen)) is not None:
            self._record("pick", target, False, seen.located.position)
            return {"ok": False, "error": why}
        loc = seen.located
        # The model fills confirmed=true itself: it counts only if we asked in an earlier turn, i.e. the user has answered.
        user_said = str(confirmed).lower() == "true" and seen.asked_turn is not None and seen.asked_turn < self._turn
        if seen.name_confidence < CONFIDENT and not seen.confirmed and not user_said:
            self._record("pick", target, False, loc.position)
            if seen.asked_turn is None:
                seen.asked_turn = self._turn
            return {"ok": False, "need_confirm": True, "id": k, "name": seen.name, "name_confidence": round(seen.name_confidence, 2),
                    "reason": f"名字置信度 {seen.name_confidence:.2f} 低于 {CONFIDENT}：先 inspect 凑近确认；还不确定就问用户，"
                              "等用户下一句确认后再带 confirmed=true 调 pick（同一轮里带 confirmed=true 无效）"}
        tried: list[planning.GraspCandidate] = []
        for attempt in range(1, 4):  # the planner's candidates, best first; a miss looks again and moves on
            self._close_up(seen)
            relooks = 0
            while self._stale(seen):  # never grasp blind where it may no longer be (real 12-06 run 20261206-201921)
                if relooks == 2:  # the call in flight may predate the change: the one after it, then give up
                    self._record("pick", target, False, seen.position)
                    return {"ok": False, "reason": "moved", "error": f"{k} 好像被挪了，重新看了还没在新位置认出它",
                            "suggestion": "look 看它现在在哪，再抓"}
                relooks += 1
                self.runlog.event("stale_target", id=k, position_m=[round(float(v), 3) for v in seen.position], relook=relooks)
                if self.on_preface and relooks == 1:
                    self.on_preface("它好像被挪了，我重新看一下")
                self._perceive("stale")
                if hasattr(self.fast, "settle"):
                    self._await_catalog("挪了")
                hit = self._target("pick", target)
                if isinstance(hit, dict):
                    return hit
                k, seen = hit
                loc = seen.located
                self._close_up(seen)
            # First geometry's best feasible grip; the grasp network only after a miss, or when geometry has none
            # (it lists its grips first then): docs/grasp-net.md.
            plan = self._grasp_plan(seen, n=3 + len(tried), net=bool(tried))
            if not tried and isinstance(plan, planning.Failure) and isinstance(p := self._grasp_plan(seen, net=True), list):
                plan = p
            cand = plan if isinstance(plan, planning.Failure) else next(
                (c for c in plan if not any(planning.same_grip(c, q) for q in tried)), None)  # a miss: another grip
            if not isinstance(cand, planning.GraspCandidate):
                self._record("pick", target, False, loc.position)
                return {**self._why(cand), **({"attempts": attempt - 1} if attempt > 1 else {})} if cand else {
                    "ok": False, "reason": "grasp_missed", "attempts": attempt - 1,
                    "error": f"试了 {attempt - 1} 个抓取点都没抓住", "suggestion": "请用户看一下它是不是卡住了或形状特殊"}
            if (far := self._far(cand.point)) is not None:
                return far
            tried.append(cand)
            pts, before = self._points(seen), copy.copy(seen)
            ok = self.m.grasp(cand.point, cand.width, cand.yaw, open_w=cand.open_w)  # default force: the SDK's 1 N
            if ok:
                self.world.hold(k)  # before looking again: what now lies where it was must not take its id
                if self._still_there(before) is None:
                    self._record("pick", target, True, cand.point)
                    self._last = k
                    self._held_shape = (planning.held_shape(pts, cand.point), self.m.state()["tcp_pose"][5], cand.width, float(cand.point[2]))
                    return {"ok": True, "id": k, **({"attempts": attempt} if attempt > 1 else {})}
                # Post-condition failed: it is still on the table, so the fingers took something else: put that back.
                self.world.release(k, before.position)
                self.m.release_at(cand.point)
            elif self.m.state()["holding"]:  # closed on it but the lift failed: still in the hand, place() must work
                self._record("pick", target, False, cand.point)
                self.world.hold(k)
                self._held_shape = (planning.held_shape(pts, cand.point), self.m.state()["tcp_pose"][5], cand.width, float(cand.point[2]))
                return self._failed("夹住了但没能抬起来")
            elif self.m.state()["arm_status"] not in ("NORMAL", "NO_SOLUTION"):
                self._record("pick", target, False, loc.position)
                return self._failed("没抓住")  # e-stop, collision...: never try again on our own
            self._missed[k] = time.time()  # where it was is stale now: look again (close up, or a fresh catalog call)
            self._close.pop(k, None)
            self._perceive("pick")
            if (seen := self.world.get(k)) is None:
                break
        self._record("pick", target, False, loc.position)
        return {"ok": False, "reason": "grasp_missed", "attempts": len(tried), "error": f"试了 {len(tried)} 个抓取点都没抓住",
                "suggestion": "请用户看一下它是不是卡住了或形状特殊"}

    def _close_up(self, t: Track) -> None:
        """抓前近景复检 (the teammate's grasp flow, step ③): the wrist camera ~19 cm over the object, one frame through
        YOLOE only (no LLM), the same object found by where the global view's points of it project, and its close-up points and geometry replace the global view's for planning this grasp. Fixes
        the grip point jumping a few cm between global looks. Not found: the global view's, logged."""
        if (not self.close_up or self.fast is None or self.skills.wrist is None or self.skills.T_base_wrist is None
                or not hasattr(self.fast, "masks")):
            return
        if self._close.get(t.id, (None,))[0] == self.world.frame_seq:
            return  # this global look's object was already seen close up
        t0, far, loc = time.monotonic(), self._points(t), t.located

        def done(ok: bool, **kw) -> None:
            self.runlog.event("close_up", id=t.id, ok=ok, seconds=round(time.monotonic() - t0, 3), **kw)

        if not any(self.m.move_to(np.array([*loc.position[:2], loc.top_z + c])) for c in CLOSE_UP_M):
            return done(False, why="没法凑近看，用远景结果")
        frame, T = self.skills.wrist.read(), self.skills.T_base_wrist()
        # Not the fast layer's keep(): it drops whatever lies right under a low gripper, i.e. the object itself here.
        # The fingers in view are 4 cm or more above its top (CLOSE_UP_M).
        segs = [x for m in self.fast.masks(frame.rgb, CLOSE_SHARE) if m.sum() >= self.fast.min_area
                and (x := segment_of(frame, T, m, with_crop=False)) is not None and x.located.top_z < loc.top_z + 0.03]
        # Only where its own points project: the nearest segment could be a look-alike neighbour (a second tape),
        # and the grasp would move onto it.
        best = _projected_match(segs, far, frame, T)
        if best is None and hasattr(self.fast, "reidentify"):  # catalog: YOLOE lost it close up, the vision LLM looks for it
            best = self.fast.reidentify(frame, T, t)
        if best is not None and not CLOSE_AREA[0] <= best.area / max(t.area, 1e-6) <= CLOSE_AREA[1]:
            return done(False, why="近景只认出一部分（或连着别的），用远景结果", area_ratio=round(best.area / max(t.area, 1e-6), 2))
        pts = None if best is None else planning.mask_points(best.mask, frame, T)
        if pts is None:
            return done(False, why="近景没找回，用远景结果", segments=len(segs))
        shift = float(np.linalg.norm(best.located.position[:2] - loc.position[:2]))
        self.world.refine(t.id, best.located, source=f"close@{frame.timestamp:.2f}")
        self._close[t.id] = (self.world.frame_seq, pts)
        done(True, shift_m=round(shift, 4))

    def _stale(self, t: Track) -> bool:
        """The close-up did not confirm ``t`` and it was last seen before the bench last changed (the fast layer's
        ``changed_at``) or before a grasp at it missed: where we think it is may be where it was."""
        if self._close.get(t.id, (None,))[0] == self.world.frame_seq:
            return False
        # A miss only counts with a catalog call to wait for: no other fast layer re-sees an unchanged bench.
        missed = self._missed.get(t.id, -np.inf) if hasattr(self.fast, "settle") else -np.inf
        return t.last_seen < max(getattr(self.fast, "changed_at", -np.inf), missed)

    def _points(self, t: Track) -> np.ndarray:
        if (c := self._close.get(t.id)) is not None and c[0] == self.world.frame_seq:
            return c[1]  # seen close up since the last global look
        key = (t.id, self.world.frame_seq, t.frame_seq, tuple(np.round(t.position, 4)))
        if self._pts_cache.get(t.id, (None,))[0] != key:
            self._pts_cache[t.id] = (key, planning.track_points(t, self.world.frame, self._frame_T(), self.world.frame_seq))
        return self._pts_cache[t.id][1]

    def _frame_T(self) -> np.ndarray:
        """T_base_cam of the world model's frame (the camera on the arm has moved on since), else the overhead's."""
        return self.world.frame_T if self.world.frame_T is not None else self.skills._T_overhead()

    def _others(self, skip: str | None) -> dict[str, np.ndarray]:
        """Points of every object on the table except ``skip`` and the held one, each as far as it is still seen."""
        return {t.id: self._confirmed(t, self._points(t)) for t in self.world.objects() if t.id not in (skip, self.world.held)}

    def _confirmed(self, t: Track, P: np.ndarray) -> np.ndarray:
        """``t``'s points ``P`` as an obstacle. Seen in the latest look or close up since (or put down by the arm and not
        missed since): all. Else only where the latest look's depth stands clear of the table along that point's ray, and
        no higher than that surface: a stale track never blocks a fresh one (real 2026-12-06 run 20261206-203556: a
        白色卡片 from an old catalog call "压着" the free 斜口钳 next to it). Out of that view or no depth: kept (no evidence)."""
        frame = self.world.frame
        if (self.world.frame_seq in (t.frame_seq, self._close.get(t.id, (None,))[0]) or (t.source == "place" and not t.missed)
                or frame is None or not len(P)):
            return P
        T = self._frame_T()
        p = transform_points(invert(T), P)
        H, W = frame.depth_m.shape
        front = p[:, 2] > 0
        uv = np.full((len(P), 2), -1)
        uv[front] = np.round(frame.intrinsics.project(p[front])).astype(int).reshape(-1, 2)
        ok = (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
        ok[ok] = frame.depth_m[uv[ok, 1], uv[ok, 0]] > 0
        u, v = uv[ok, 0], uv[ok, 1]
        surf = np.full(len(P), np.inf)
        surf[ok] = transform_points(T, frame.intrinsics.deproject(u, v, frame.depth_m[v, u]))[:, 2]
        pl = self._table_plane()
        keep = ~ok | (surf - (P[:, 0] * pl[0] + P[:, 1] * pl[1] + pl[2]) > 2 * ELEVATED_M)  # over the depth noise
        P = P[keep].copy()
        P[:, 2] = np.minimum(P[:, 2], surf[keep])
        return P

    def _grasp_plan(self, t: Track, n: int = 3, net: bool = False):
        return planning.plan_grasp(self._points(t), self._others(t.id), self.skills.feas, n,
                                   source=planning.candidate_source if net else None)

    def _can_pick(self, t: Track, plan: bool = True) -> str | None:
        """The planner's verdict for the world note and look(): 能抓, or 不能抓 and why. Cached per world version.
        ``plan=False`` (an on-demand look): only a verdict already cached, else None; the world note after the reply plans."""
        if (why := _not_graspable(t)) is not None:
            return "不能抓：" + why
        if self.readonly:  # no motion, no planner: only whether it lies in the reach ring
            return "够得着" if self.skills.ws.contains_xy(t.position) else "够不着"
        self._join("_note_job")  # one writer of the verdict cache at a time
        # A new frame of an unchanged world keeps the verdict; r_max: one taken under an override's widening is not reused.
        key = (t.id, self.world.version, self.world.held, self.skills.ws.r_max)
        if key not in self._pick_notes:
            if not plan:
                return None
            if any(k[1:] != key[1:] for k in self._pick_notes):  # the world changed: the old verdicts are stale
                self._pick_notes.clear()
            plan = self._grasp_plan(t, n=1)
            why = self._why(plan) if isinstance(plan, planning.Failure) else None
            self._pick_notes[key] = "能抓" if why is None else ("有风险，可越过：" if why.get("can_override") else "不能抓：") + why["error"]
        return self._pick_notes[key]

    def _why(self, f: planning.Failure) -> dict:
        """A planner failure for the LLM, with object ids spelled out with their names."""
        if (by := self.world.get(str(f.detail.get("by", "")))) is not None and by.name:
            f = planning.Failure(f.reason, {**f.detail, "by": f"{by.id}（{by.name}）"})
        d = f.to_dict()
        r = f.detail.get("r_m", 0.0)
        if f.reason == "out_of_reach" and self._over is None and self._ws0.r_max < r <= REACH_LIMIT_M:  # the advice, not IK
            d.update(self._far((r, 0.0)), reason="out_of_reach")
        if d.get("can_override"):
            d.setdefault("risk", d["error"])
        return d

    def _still_there(self, before: Track) -> str | None:
        """Post-condition of a grasp (world mode, the object already marked held): the id of an object a
        fresh look sees where it lay, covering at least half its old mask, looking alike and as tall; None
        if nothing like it is left. A box it lay on, now uncovered, does not count.
        shortcut: masks compared pixel for pixel, i.e. a fixed overhead camera; warp them for one on the arm."""
        if self.fast is None or before.mask is None:
            return None
        if self.scan_pose:
            # shortcut: with the camera on the arm the check would mean carrying the object to the scan pose (wrist
            # tilted, joint 6 turned round, 1 N grip); the gripper width alone (L1's grasp) says it is held. Compare with
            # a look from the close-up pose if wrong grabs show up.
            return None
        self._perceive("pick")
        for t in self.world.objects():
            if (t.id != self.world.held and t.frame_seq == self.world.frame_seq and t.mask is not None and t.mask.shape == before.mask.shape
                    and (t.mask & before.mask).sum() >= 0.5 * before.mask.sum() and _alike(before, t)
                    and abs(t.located.top_z - before.located.top_z) < 0.01):
                return t.id
        return None

    def _t_place(self, where: str) -> dict:
        where = where.strip()
        if self.drawers:
            if where.lower() not in USER_WORDS:
                return {"ok": False, "error": "抽屉模式只能 place(where=\"user\") 把东西递出去"}
            query = self._drawer_item or "物体"
            try:
                if not self.m.state()["holding"]:
                    poses.require_handover(self.skills.poses)
                    return {"ok": False, "error": "手里没有东西"}
                ok = self.drawers.hand_over()
            except poses.MissingHandover as e:
                self._record("place:user", query, False)
                return {"ok": False, "error": str(e), "stop": True}
            self._record("place:user", query, ok)
            if ok:
                self._drawer_item = None
            return {"ok": ok}
        if self.m.state()["holding"] and self.world.held is None:  # set_gripper closed on something: no object to place, just let go
            return {**self._t_set_gripper(robot.GRIPPER_MAX_WIDTH), "note": UNKNOWN_GRIP}
        res = self._place(where)
        if not res.get("ok") and self.m.state()["holding"] and (k := self.world.held) is not None:
            # 12-06: the reply said both 「我先拿在手上」 and (settle's) 「已经放到你面前的桌上了」. Say how it ends.
            t = self.world.get(k)
            name = t.name if t is not None and t.name else k
            nxt = self._leftover_order()
            res["holding"] = k
            res["final_state"] = (f"{name}还在手里。这句话说完前没放好的话，我会自动把它放到{LEFTOVER_SPOT.get(nxt[0], nxt[0])}"
                                  "，不会一直拿在手里：回复里别说「先拿在手上」，可以换个地方再 place，或说会放到那里"
                                  if nxt else f"{name}还在手里，能放的地方都试过了，请用户接一下")
        return res

    def _place(self, where: str) -> dict:
        """``place`` outside drawer mode."""
        if not self.m.state()["holding"] or self.world.held is None:
            return {"ok": False, "error": "手里没有东西，先 pick"}
        k, origin = self.world.held, self.world.held_from
        self._asked_where, self._beyond, self._side = where, None, None
        into = where.replace("：", ":").lower().startswith("into:")
        target = self._into(where, k, origin) if into else self._where(where, k, origin)
        if isinstance(target, dict) and self._side:
            target = self._sided(target, k, origin)
        if isinstance(target, dict):  # e.g. that side of it out of reach: the robot log says so too
            self._failed_where.add(where)
            self._record(f"place:{where}", k, False)
            return target
        note = None
        if isinstance(target, str):
            ok = self.m.release_at(target)
        elif into:
            target, yaw = target
            ok = self.m.release_at(target, yaw=yaw)
        else:
            spots, zone = target
            for _ in range(4):  # the planner's spot; one L1 still refuses (it is not ours) drops out, next one
                res = self._spot(spots, k, origin)
                if isinstance(res, dict):
                    res = self._beyond if self._beyond and res.get("reason") != "out_of_reach" else res
                    if self._side and isinstance(res := self._sided(res, k, origin), tuple):
                        spots = res[0]  # overridden: the nearest spots around it
                        continue
                    self._failed_where.add(where)
                    self._record(f"place:{where}", k, False)
                    return res
                target, spot, yaw = res
                if (far := self._far(target)) is not None:
                    return far
                if (ok := self.m.release_at(target, yaw=yaw)) or self.m.state()["arm_status"] != "NO_SOLUTION":
                    break
                spots = spots[np.linalg.norm(spots - spot, axis=1) >= 0.025]
            if zone is not None and not any(np.allclose(spot, q) for q in zone):  # say so: it is not where the user asked
                cell = min(GRID, key=lambda c: np.linalg.norm(self._grid(GRID[c]) - spot))
                note = f"用户区已满，改放在桌面{ {'中': '中间', '左': '左边', '右': '右边', '上': '上边', '下': '下边'}.get(cell, cell)}一带"
        t = self.world.get(k)
        name = f"{k}（{t.name}）" if t is not None and t.name else k
        self._record(f"place:{where}", name, ok, None if isinstance(target, str) else target)
        if not ok:
            self._failed_where.add(where)  # the leftover put-down will not try the same place again
            return self._failed("没放下")
        self._last = k
        shape, self._held_shape = self._held_shape, None
        if isinstance(target, str):  # into the tool box: no longer on the table
            self.world.release(k, None)
            return {"ok": True, "id": k}
        turn = yaw - shape[1]  # its outline turned with the gripper, around the grip point
        R = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]])
        self.world.release(k, target, outline=shape[0] @ R.T + target[:2])
        out = {"ok": True, "id": k, "position_m": [round(float(v), 3) for v in self.world.tracks[k].position]}
        if note:
            out["note"] = note
        return out

    def _spot(self, spots: np.ndarray, held: str, origin: np.ndarray) -> tuple[np.ndarray, np.ndarray, float] | dict:
        """(where L1 lets go, the spot of ``spots`` the object's middle lands on, the gripper's yaw there): the
        planner's first spot
        where the held object fits and can be picked up again."""
        # Let go with the fingers as high over the table as they gripped it (what hangs below them is unchanged; the
        # planner's spot is clear of everything, so the table carries it). Not the object's top-centre: on anything
        # whose top is not flat the grip sits lower or higher than that.
        # shortcut: takes the support where it was picked as the table too; picked off a pile, it drops by the pile's
        # height (sim: the descent stops on touch-down; real: no touch sensing). Measure the support under it then.
        shape, shape_yaw, width, grip_z, st = self._held(held, origin)
        res = planning.plan_place(spots, grip_z, st["tcp_pose"][5], shape, shape_yaw, width,
                                  self._others(held), self.skills.feas, j6=st["joints"][5])
        if isinstance(res, planning.Failure):
            if res.reason != "tight" or self._overridable("clearance", self._why(res)["error"]) is not None:
                return self._why(res)
            res = res.detail["_options"][0]  # overridden: the least risky of the close calls
        return np.array([res[0][0], res[0][1], grip_z]), res[2], res[1].yaw

    def _held(self, held: str, origin: np.ndarray) -> tuple:
        """(outline relative to the grip, gripper yaw it was taken at, fingers' width on it, grip z, arm state now)."""
        t = self.world.get(held)
        if self._held_shape is None:  # not picked by pick() (e.g. a lift that failed): its footprint at the grip
            pts = self._points(t) if t is not None else origin[None]
            self._held_shape = (planning.held_shape(pts, origin), self.m.state()["tcp_pose"][5], t.located.width if t else 0.05, float(origin[2]))
        shape, shape_yaw, width, grip_z = self._held_shape
        st = self.m.state()
        width = st.get("gripper_width") or width  # L1 lets go at the fingers' width on it + 1 cm: the planner checks that
        return shape, shape_yaw, width, grip_z, st

    def _into(self, where: str, held: str, origin: np.ndarray) -> tuple[np.ndarray, float] | dict:
        """``into:编号``: (where L1 lets go, the gripper's yaw) over the open container's opening (``planning.plan_into``),
        or why not (盒口太小 / 盒子满了 / 够不着 / not open)."""
        # The opening and what lies in it as they are now, from a fresh look (the one before the pick may be stale; a
        # query look since leaves only a footprint rectangle of it). Never from the park pose: it would carry the held
        # object there, tool axis level. With the camera on the arm (scan_pose) _perceive skips while holding: the
        # last look stands.
        if self.fast is not None:
            self._perceive("into")
        else:
            self._observe(self.skills.scan(park=False), full=True)
        box = self.world.get(where.replace("：", ":").split(":", 1)[1].strip().upper())
        if box is None:
            return {"ok": False, "error": f"不认识 {where}，先 look 拿编号"}
        shape, shape_yaw, width, grip_z, st = self._held(held, origin)
        frame = self.world.frame
        table = None  # its image box's table-level points: where a floor that reads as table shows (plan_into)
        if frame is not None and box.frame_seq == self.world.frame_seq and getattr(frame, "depth_m", None) is not None:
            table = planning.mask_points(box_mask(frame.depth_m.shape, box.bbox), frame, self._frame_T(), table=True)
        res = planning.plan_into(self._points(box), grip_z, st["tcp_pose"][5], shape, shape_yaw, width,
                                 self._others(box.id), self.skills.feas, j6=st["joints"][5], table=table,
                                 container=bool(box.attributes.get("container")))
        geom = res.detail.get("_geom") if isinstance(res, planning.Failure) else None
        self.runlog.event("into_plan", box=box.id, ok=not isinstance(res, planning.Failure), reason=getattr(res, "reason", None),
                          box_points="this frame" if table is not None else "older look", **(geom or {}))
        return self._why(res) if isinstance(res, planning.Failure) else (np.array([res[0][0], res[0][1], res[2]]), res[1].yaw)

    def _where(self, where: str, held: str, origin: np.ndarray) -> tuple[np.ndarray, np.ndarray | None] | str | dict:
        """``place`` target: candidate spots for the planner (N x 2, preferred first, plus the user-zone part
        of them for an area, else None), a taught slot name, or an error."""
        w = where.replace("：", ":").lower()
        if w in USER_WORDS:
            xy = self._grid((0, 0), user=True)
        elif w == "back":
            xy = origin[:2]
        elif w.startswith("slot"):
            return where if where in self.skills.poses else {"ok": False, "error": f"没有示教过 {where}", "slots": self._slots()}
        elif w.startswith("next_to:"):
            _, ref_id, *side = w.split(":", 2)
            ref = self.world.get(ref_id.strip().upper())
            if ref is None:
                return {"ok": False, "error": f"不认识 {where}，先 look 拿编号"}
            if side and side[0].strip():
                return self._beside(ref, side[0].strip(), origin)
            xy = ref.located.position[:2]
        elif (m := re.fullmatch(r"(我(?:的|这[边里]的?|面前的?)?)?([左右]?[上下]?|中)[角边方侧面间央]*", where)) and m.group(2):
            xy = self._grid(GRID[m.group(2)], user=bool(m.group(1)))
        else:
            try:
                xy = np.array([float(v) for v in re.split(r"[,，\s]+", where.strip("() "))])
                assert xy.shape == (2,)
            except (ValueError, AssertionError):
                return {"ok": False, "error": f"看不懂位置 {where!r}：用 user、我的右上 这类靠近用户的方位、九宫格方位（如 右上）、back、slot_N、next_to:编号 或 x,y"}
            return xy[None], None  # an exact spot: that one or an honest failure, never moved silently
        xy = np.asarray(xy, float)
        g = self._table()
        if not _is_area(where):
            return np.vstack([xy, g[np.argsort(np.linalg.norm(g - xy, axis=1))]]), None
        # Near the user means in the user zone: its spots nearest first, then the rest of the table nearest the table
        # edge people sit at (the overhead image's bottom) first, row by row, each row from straight ahead of xy out.
        # Not nearest the zone's centre: that ring reaches as far towards the arm as towards the user (real-owner:
        # the RDK box that did not fit went to the arm's side).
        right, down = self._user_axes()
        table = np.vstack([xy, g[np.lexsort((np.abs((g - xy) @ right), -np.round((g - xy) @ down / PLACE_STEP_M)))]])
        a, b = np.meshgrid(np.arange(-1.5, 1.51, 0.1) * GRID_STEP_M, np.arange(-1.5, 1.51, 0.25) * USER_ROW_M)
        zone = self._grid((0, 0), user=True) + a.reshape(-1, 1) * right + b.reshape(-1, 1) * down
        zone = np.vstack([xy, zone[np.argsort(np.linalg.norm(zone - xy, axis=1))]])
        return np.vstack([zone, table]), zone

    def _table(self, margin: float = 0.0) -> np.ndarray:
        """Candidate spots every ``PLACE_STEP_M`` over the front of the table, out to reach + ``margin``."""
        r = self.skills.ws.r_max + margin
        return np.mgrid[0:r:PLACE_STEP_M, -r:r:PLACE_STEP_M].reshape(2, -1).T

    def _beside(self, ref: Track, side: str, origin: np.ndarray) -> tuple[np.ndarray, None] | dict:
        """Spots on one ``side`` of ``ref`` (``SIDES``), nearest it first: the middle past its far edge that way, at
        most 45 deg (or its own half-width) off straight across. Only there: that side out of reach or full is a
        failure (主人 12-06「放到剪刀另一边」went next to it, same side); another side only with override (``_sided``)."""
        if side not in SIDES and side[:-1] in SIDES and side[-1] in "边侧":  # 左边, 右侧
            side = side[:-1]
        if side not in SIDES:
            return {"ok": False, "error": f"看不懂方位 {side!r}：用 {'、'.join(SIDES)}"}
        self._side = (ref, side)
        loc = ref.located
        c = loc.position[:2]
        if SIDES[side] is None:  # across it from where the held object was picked
            d = c - origin[:2]
            if loc.length > ELONGATED * loc.width:
                # Long (scissors 19 cm): across means over its short axis, toward the side the object was not on. c -
                # origin is a reflection through its centre: from near one end it pointed past the other end.
                a = np.array([np.cos(loc.grasp_yaw), np.sin(loc.grasp_yaw)])
                d = a * np.sign(d @ a) if abs(d @ a) >= 0.01 else np.zeros(2)  # straight off one end: no side to cross to
            if np.linalg.norm(d) < 0.01 or not np.isfinite(d).all():
                return {"ok": False, "error": f"手里的东西原来就在 {ref.id} 上或正对着它的一端，说不清哪边是另一边：换成 左/右/上/下"}
        else:
            right, down = self._user_axes()
            d = SIDES[side][0] * right + SIDES[side][1] * down
        d = d / np.linalg.norm(d)
        n = np.array([-d[1], d[0]])
        P = self._points(ref)[:, :2] - c
        far, half = float((P @ d).max()), float(np.abs(P @ n).max())
        g = self._table(0.1)
        along, off = (g - c) @ d, np.abs((g - c) @ n)
        g = g[(along >= far) & (off <= np.maximum(along, half))]
        g = g[np.argsort(np.linalg.norm(g - c, axis=1))]
        reach = np.array([self.skills.ws.contains_xy(q) for q in g], bool)
        beyond = None if reach.all() else self._why(planning.Failure("out_of_reach", {
            "r_m": round(float(np.hypot(*g[~reach][0])), 3), "suggestion": f"告诉用户{ref.name or ref.id}的{side}机械臂够不着，问放到哪里"}))
        # Part of that side out of reach and nothing fits in the rest: that is "out of reach", not "full" (place()).
        self._beyond = beyond
        return (g[reach], None) if reach.any() else beyond

    def _sided(self, fail: dict, held: str, origin: np.ndarray) -> dict | tuple[np.ndarray, None]:
        """``next_to:X:side`` that failed: another side of X is the model's call (owner 12-06). Overridden: the spots
        around X nearest first (logged); else ``fail`` with the risk and the side the nearest spot is on, if any."""
        ref, side = self._side
        self._side = None  # once per place
        c, name = ref.located.position[:2], ref.name or ref.id
        g = self._table()
        g = g[np.argsort(np.linalg.norm(g - c, axis=1))]
        if self._over is not None:
            self._overridable("side", f"{name}的{side}放不下（{fail.get('error', '')}），改放到它旁边最近的可放点")
            self._beyond = None
            return g, None
        alt = self._spot(g, held, origin)
        if isinstance(alt, dict):
            return fail  # nowhere near it either
        right, down = self._user_axes()
        d = alt[1] - c
        at = ("右" if d @ right > 0 else "左") if abs(d @ right) >= abs(d @ down) else ("下" if d @ down > 0 else "上")
        risk = self._overridable("side", f"{name}的{side}放不下（{fail.get('error', '')}）；最近的可放点在{name}的{at}边，不是用户说的那一侧")
        return {**fail, **risk, "reason": fail.get("reason", "side"), "alternative_m": [round(float(v), 3) for v in alt[1]]}

    def _grid(self, cell: tuple[int, int], user: bool = False) -> np.ndarray:
        """Centre of a 3x3 grid cell over the whole table, or over the user zone (``user``), laid out
        along the overhead image's right/down directions."""
        right, down = self._user_axes()
        centre = np.array([GRID_CENTRE_X_M, 0.0]) + ((self.skills.ws.user_zone_x - GRID_CENTRE_X_M) / down[0] * down if user else 0)
        return centre + GRID_STEP_M * cell[0] * right + (USER_ROW_M if user else GRID_STEP_M) * cell[1] * down

    def _user_axes(self) -> tuple[np.ndarray, np.ndarray]:
        """(right, down) on the table as the user sees it: the overhead image's (people sit at its bottom edge); with the
        wrist camera as the global view (its scan image is turned round), the overhead's in the sim: base +y, +x."""
        if self.scan_pose:
            return np.array([0.0, 1.0]), np.array([1.0, 0.0])
        R = self.skills._T_overhead()[:3, :3]
        return tuple(v[:2] / np.linalg.norm(v[:2]) for v in (R[:, 0], R[:, 1]))

    def _slots(self) -> list[str]:
        return sorted(k for k in self.skills.poses if k.startswith("slot"))

    def _t_go_home(self) -> dict:
        return {"ok": True} if self.m.move_to("ready") else self._failed("没回到待命姿态")

    def _failed(self, fallback: str) -> dict:
        """Tool error for a failed L1 action: the reason from arm_status, else ``fallback``."""
        status = self.m.state()["arm_status"]
        out = {"ok": False, "error": fallback if status == "NORMAL" else ARM_STATUS_ZH.get(status, f"机械臂报 {status}"), "arm_status": status}
        if status == "NO_SOLUTION" and (why := getattr(self.m, "infeasible", None)) is not None:
            out.update(why.to_dict())  # L1's own feasibility check: out_of_reach / no_ik, with r and z
        arm = self.skills.arm
        if status != "NORMAL" and (detail := getattr(arm, "detail", "")) and arm.status()["arm_status"] == status:  # the arm's own refusal
            out["detail"] = detail  # which waypoint / point, for the log (12-06: an OUTSIDE_SAFETY_BOX pick said nothing more)
        return out

    def _t_drawer_lookup(self, query: str = "") -> dict:
        if self._lendable:
            return teammate.lookup(query)
        if self.drawers is None:
            return {"ok": False, "error": "未启用抽屉模式"}
        inv = self.drawers.inventory
        if not query.strip():
            return {"ok": True, "drawers": inv.items, "can_open": self.drawers.available(), "can_pick_from": self.drawers.pickable()}
        hits = inv.where(query)
        if not hits:
            return {"ok": False, "error": "清单里没有这样东西", "drawers": inv.items}
        return {"ok": True, "found": [{"drawer": d, "item": it} for d, it in hits], "can_open": self.drawers.available(), "can_pick_from": self.drawers.pickable()}

    def _t_open_drawer(self, drawer: str) -> dict:
        if self._lendable:
            return self._lend("open_drawer", teammate.pull_cmd(drawer), teammate.pull_result, drawer, drawer)
        if self.drawers is None:
            return {"ok": False, "error": "未启用抽屉模式"}
        ok, why = self.drawers.open(drawer)
        self._record(f"open_drawer:{drawer}", drawer, ok)
        return {"ok": True, "note": why or "开合轨迹完成；未读取抽屉位置"} if ok else {"ok": False, "error": why}

    def _t_close_drawer(self, drawer: str = "") -> dict:
        if self._lendable:
            cmd = teammate.push_cmd(drawer)
            return self._lend("close_drawer", cmd, lambda code, since: teammate.push_result(code, since, cmd[-1]), cmd[-1], cmd[-1])
        if self.drawers is None:
            return {"ok": False, "error": "未启用抽屉模式"}
        target = drawer or self.drawers.open_id
        ok, why = self.drawers.close(drawer or None)
        self._record(f"close_drawer:{target}", drawer, ok)
        return {"ok": True, "note": why or "关合轨迹完成；未读取抽屉位置"} if ok else {"ok": False, "error": why}

    def _t_pick_into_box(self, object: str, box: str) -> dict:
        if getattr(self, "_xsl", False) and "工作区" in box and self._in_work_zone(object):
            return {"ok": True, "summary": f"{object}已经在工作区了，没有再搬"}
        if getattr(self, "_xsl", False) and _no_containers() and self._in_clear_box(object):
            return {"ok": False, "error": f"{object}可能在透明零件盒里，今晚不从盒里拿（主人定的）"}
        if getattr(self, "_xsl", False) and (far := self._too_far(object)):  # 12-07 06:40: r 0.53 m, box cut at the top, torque spike
            return {"ok": False, "error": f"{object}离机械臂太远了（约 {far * 100:.0f} 厘米），够不稳，挪近一点再叫我拿"}
        if getattr(self, "_xsl", False) and _no_containers() and "工作区" not in box:  # 12-07 05:5x: only the work zone in front of the user
            return {"ok": False, "error": f"今晚只放到工作区（你面前），「{box}」先不放（主人定的）"}
        if "抽屉" in box or any(d in box for d in teammate.drawer_names()):  # 12-07 04:13: 「右中抽屉」 was grounded onto pliers
            return {"ok": False, "error": f"「{box}」是抽屉，pick_into_box 只放桌上的敞口盒子或工作区；放抽屉用 put_into_drawer"}
        return self._lend("pick_into_box", teammate.pick_cmd(object, box), teammate.pick_result, object, box)

    def _t_put_into_drawer(self, object: str, drawer: str) -> dict:
        if self._xsl and (full := teammate.drawer_full(drawer)):  # 主人 12-07「右上角的柜子里面已经塞满了东西」
            return {"ok": False, "error": f"{drawer}抽屉已经放满了（里面有{full}），放哪个抽屉？"}
        return self._lend("put_into_drawer", teammate.put_cmd(object, drawer), teammate.put_result, object, drawer)

    def _t_tidy_desk(self, layout: str = "line", max_items=4) -> dict:
        t = teammate.tidy_timeout(max_items)
        return self._lend("tidy_desk", teammate.tidy_cmd(layout, max_items), lambda code, since: teammate.tidy_result(code, since, timeout=t),
                          "桌面", layout or "line", timeout=t)

    def _aim(self, obj: str) -> np.ndarray | None:
        """The scan pose with joint 1 at the azimuth of ``obj`` (atan2(y, x) of its base-frame position, within
        ±AIM_MAX_DEG), when the last look (this sentence's, or under AIM_FRESH_S old) has exactly one object of that name
        (or alias); else None: the fixed scan pose, as before."""
        q0 = self.skills.poses.get(self.scan_pose or "scan")
        if q0 is None or self.fast is None:
            return None
        now, hits = time.time(), self._fresh(obj)
        if len(hits) != 1:
            return None
        t = hits[0]
        az = float(np.clip(np.degrees(np.arctan2(t.position[1], t.position[0])), -AIM_MAX_DEG, AIM_MAX_DEG))
        self.runlog.event("aim", object=obj, id=t.id, azimuth_deg=round(az, 1), source=t.source, this_sentence=bool(self._seen),
                          age_s=round(now - t.last_seen, 1), position_m=[round(float(v), 3) for v in t.position])
        q = np.array(q0, float)
        q[0] = np.radians(az)
        return q

    def _fresh(self, obj: str) -> list:
        """The world's objects named ``obj`` from the last look: this sentence's, or under AIM_FRESH_S old."""
        now = time.time()
        return [t for k in self._named(obj) if (t := self.world.get(k)) is not None and (self._seen or now - t.last_seen <= AIM_FRESH_S)]

    def _in_work_zone(self, obj: str) -> bool:
        """The last look (``_fresh``) has ``obj`` and every one of that name inside his work zone (+ ZONE_MARGIN_M)."""
        hits, zone = self._fresh(obj), teammate.work_zone()
        if not hits:
            return False
        ux = self.skills.ws.user_zone_x  # 12-07 06:40: x >= the user zone is already in front of the user
        front = all(float(t.position[0]) >= ux for t in hits)
        if zone is None:
            return front
        x, y, r = zone
        d = [round(float(np.hypot(t.position[0] - x, t.position[1] - y)), 3) for t in hits]
        self.runlog.event("work_zone_check", object=obj, ids=[t.id for t in hits], dist_m=d, zone=list(zone), front=front)
        return max(d) <= r + ZONE_MARGIN_M or front

    def _in_clear_box(self, obj: str) -> bool:
        """12-07 06:5x: 「剥线钳」 inside the clear parts box (look z 0.044) — his grasp hit the box. Every ``obj`` of the last
        look lies within IN_BOX_M of a seen 透明零件盒 and is raised (z > IN_BOX_Z_M); no box seen: not judged."""
        hits, boxes = self._fresh(obj), self._fresh("透明零件盒")
        if not boxes:
            return False
        if not hits:  # 06:5x: the look merged it into the box, 「透明零件盒（也可能是剥线钳）」
            maybe = [n for b in boxes for n in (getattr(b, "attributes", None) or {}).get("also_maybe") or ()]
            return any(obj in n or n in obj for n in maybe)
        inside = [any(np.hypot(*(np.asarray(t.position[:2]) - np.asarray(b.position[:2]))) <= IN_BOX_M for b in boxes)
                  and float(t.position[2]) > IN_BOX_Z_M for t in hits]
        self.runlog.event("in_box_check", object=obj, inside=inside)
        return all(inside)

    def _too_far(self, obj: str) -> float | None:
        """The nearest of ``obj`` in the last look, when farther than REACH_MAX_M from the base: his grasp from the scan pose
        sees it cut at the image top and reaches low and long (06:40 joint2 torque spike, knocked a neighbour over)."""
        hits = self._fresh(obj)
        r = min((float(np.hypot(t.position[0], t.position[1])) for t in hits), default=None)
        return r if r is not None and r > REACH_MAX_M else None

    def _to_scan_first(self, name: str) -> dict | None:
        """12-07 05:36 / 04:00: his move from the drawer front pose (left by close_drawer) to the table scan pose tripped his
        joint2 22 Nm watchdog. Table flows start from our scan pose (his first move is then a no-op); we move at our
        speed scale. Then, with ``_aimed``, joint 1 alone turns there (``arm.move_j``: its limits, speed scale, stop checks,
        as the multi-view look's side moves); a turn that cannot happen drops the aim. None when there (within SCAN_AT_DEG) or
        moved; an error dict when the move to the scan pose failed."""
        q0 = self.skills.poses.get(self.scan_pose or "scan")
        if q0 is None:
            self._aimed = None
            return None
        near = lambda q, j=0: np.max(np.abs(np.asarray(self.skills.arm.joint_angles())[j:] - q[j:])) <= np.radians(SCAN_AT_DEG)
        try:
            if near(q0 if self._aimed is None else self._aimed):
                return None
            here = near(q0, 0 if self._aimed is None else 1)  # aimed: the scan pose turned elsewhere needs only the turn
        except Exception:  # noqa: BLE001 - no joint reading: let his flow do its own move, as before
            self._aimed = None
            return None
        if not here:
            self.runlog.event("scan_first", name=name)
            if not self.m.move_to(self.scan_pose or "scan"):
                self._aimed = None
                return {"ok": False, "error": "先回扫描位没成功，没有开始队友的流程"}
        if self._aimed is not None:
            try:
                why = self._scan_blocked() or (None if self.skills.arm.move_j(self._aimed) else "没能转过去")
            except Exception as e:  # noqa: BLE001 - e.g. ArmError: the fixed scan pose, as before
                why = f"{type(e).__name__}: {e}"
            if why:
                self.runlog.event("aim_skipped", name=name, why=why)
                self._aimed = None
        return None

    def _lend(self, name: str, cmd: list[str], judge, obj: str, where: str, timeout: float = teammate.TIMEOUT_S) -> dict:
        """Run one of the teammate's flows with the arm lent to it (``RosArm.lend``), judge its result, then look again."""
        if self.m.state()["holding"]:
            return {"ok": False, "error": "手里还拿着东西，先用 place 放下再用这个工具"}
        if (why := teammate.finger_mismatch()) is not None:
            return {"ok": False, "error": why}
        self._aimed = self._aim(cmd[2]) if self._xsl and name in ("pick_into_box", "put_into_drawer") else None
        if self._xsl and name in TABLE_FLOWS and (err := self._to_scan_first(name)):
            return err
        if self._aimed is not None:  # his flow detects, closes up and returns at the same pose
            cmd = [*cmd, teammate.scan_flag(name, self._aimed)]
        arm, since, t0 = self.skills.arm, time.time() - 1.0, time.monotonic()  # 1 s: file mtime vs clock granularity
        tail: list[str] = []
        said: list[str] = []  # every line: where the object was (放完复核)
        unmoved = []  # his flow said the planning scene was unavailable: it died before moving
        # put prints no box: our own frame to verify against; pick and put: his detector's catalog call made meanwhile
        verifying = self._xsl and name in ("pick_into_box", "put_into_drawer")
        before = self._scan_frame() if verifying else None
        if before is not None:
            self._prefetch(cmd[2], before[0].rgb)  # cmd[2]: the object exactly as his task.sh gets it
        early: dict = {}  # 放完复核 started on his "[DONE]" line (back at the scan pose): overlaps his exit, our settle and take-over

        def line(text: str) -> None:
            log.info("%s| %s", name, text)  # run.log
            said.append(text)
            tail[:] = (tail + [text])[-15:]
            if teammate.scene_unavailable(text):
                unmoved.append(text)
            if verifying and not early and text.lstrip().startswith("[DONE]"):
                early["job"] = threading.Thread(target=lambda s=list(said): early.update(r=self._verify_check(name, s, since, before, obj)),
                                                name="verify", daemon=True)
                early["job"].start()

        for retry in (False, True):
            unmoved.clear()
            with self._quiet():
                code = arm.lend(cmd, timeout, on_line=line)
            dt = round(time.monotonic() - t0, 1)
            self.runlog.event("lend", name=name, cmd=cmd, code=code, seconds=dt, tail=tail)
            if retry or arm.halted or code == 0 or not unmoved or name not in teammate.RETRY_ONCE:
                break
            log.warning("%s: planning scene unavailable, the arm did not move: running it once more", name)
        if arm.halted:
            self._record(f"{name}:{where}", obj, False)
            return {"ok": False, "error": "已急停，队友的流程已中止，需要先恢复", "stop": True}
        result = judge(code, since)
        if not result["ok"]:
            result["log_tail"] = tail[-5:]
            if trip := next((t for t in said if "OVERLOAD TRIPPED" in t), None):  # his torque watchdog: stopped, backed off
                result["error"] = f"碰到东西了（关节力矩超限），机械臂已经安全退回（{trip.split(']', 1)[-1].strip()[:60]}）"
        elif verifying:
            if (job := early.get("job")) is not None:
                job.join(VERIFY_JOIN_S)
            checked = early.get("r", (None, "复核超时", {}) if early else None)  # started but not done: never a second call
            result = self._verify_moved(name, result, said, since, before, obj, checked, early=bool(early))
        if (st := arm.status()["arm_status"]) == "NOT_TAKEN_OVER":
            result["retake"] = f"流程结束后没能重新接管机械臂（{arm.detail}），需要按恢复"
        self._record(f"{name}:{where}", obj, result["ok"])
        if self._xsl:  # things moved: the snapshot is stale; the next look takes a new one (no look here, 12-07 ~10 s)
            self._seen = None
            if name in ("pick_into_box", "put_into_drawer"):
                self._lent.append(f"{name} {obj}→{where}：" + ("成功" if result["ok"] else f"失败，{result.get('error')}")
                                  + ("（复核：像还在桌上）" if result.get("verify_note", "").startswith("复核看着") else ""))
            return result
        if st != "NOT_TAKEN_OVER":  # things moved: look again; catalog mode: its background call on the new view
            self._perceive(name, wait=False)
        if hasattr(self.fast, "refresh") and not self.fast.refreshing and self.world.frame is not None:
            self.fast.refresh(self.world.frame, self.world.frame_T)
        return result

    def _prefetch(self, query: str, rgb) -> None:
        """The board's catalog call for his detector, started now (teammate.prefetch); a failure only loses the head start."""
        if (old := self._prefetch_child) is not None and old.poll() is None:
            old.kill()  # it would overwrite this answer with the last query's
        try:
            self._prefetch_child = teammate.prefetch(query, rgb)
            self.runlog.event("catalog_prefetch", query=query, started=self._prefetch_child is not None)
        except Exception:  # noqa: BLE001 - his detector calls as before
            self._prefetch_child = None
            log.exception("catalog prefetch failed to start")

    def _scan_frame(self):
        """(wrist RGBDFrame, T_base_cam) when the arm stands at the scan pose, or this flow's aimed one (``_aimed``; his
        flows end there), else None; settled and fresh (SCAN_GRAB_DEG ...)."""
        q0 = self.skills.poses.get(self.scan_pose or "scan") if self._aimed is None else self._aimed
        if q0 is None or self.skills.wrist is None or self.skills.T_base_wrist is None:
            return None
        try:
            t0, arm, want = time.monotonic(), self.skills.arm, np.degrees(np.asarray(q0, float))
            q = np.degrees(np.asarray(arm.joint_angles(), float))
            while np.max(np.abs(q - want)) > SCAN_GRAB_DEG and time.monotonic() - t0 < SCAN_WAIT_S:
                time.sleep(0.1)
                prev, q = q, np.degrees(np.asarray(arm.joint_angles(), float))
                if np.max(np.abs(q - prev)) <= SCAN_STILL_DEG:
                    break
            if (err := float(np.max(np.abs(q - want)))) > SCAN_NEAR_DEG:
                return None
            time.sleep(SCAN_SETTLE_S)
            self.skills.wrist.read()  # the newest buffered frame may be from before the settle; the next one is not
            frame = self.skills.wrist.read()
            log.info("scan frame at %s deg (err %.2f deg, %.2f s after asked)", np.round(q, 2).tolist(), err, time.monotonic() - t0)
            return frame, self.skills.T_base_wrist()
        except Exception:  # noqa: BLE001 - no frame: the result is not verified, never failed
            log.exception("放完复核: no wrist frame")
            return None

    def _verify_moved(self, name: str, result: dict, said: list[str], since: float, before, obj: str = "", checked=None,
                      early: bool = False) -> dict:
        """放完复核 (主人 12-07「准确优先」): his flow said ok; ``_verify_check``'s answer (``checked``, started on his
        "[DONE]" line; None: not started or not finished, checked now). Still there: ok false, his words kept as
        ``teammate_said``. Not sure: ok kept, ``verified`` false and why."""
        if checked is None:
            checked = self._verify_check(name, said, since, before, obj)
        v, why, info = checked
        self.runlog.event("verify_moved", name=name, verdict=v, why=why, early=early, **info)
        if v == "still" and os.environ.get("DDC_VERIFY_AFTER", "note") == "note":  # until checked on the real arm: log only
            return {**result, "verified": False, "verify_note": "复核看着东西像还在桌上（复核还在试运行，以他的结果为准）"}
        if v == "still":
            return {"ok": False, "error": "东西还在桌上，没夹起来", "teammate_said": result.get("summary"), "verified": True,
                    **({"seconds": result["seconds"]} if "seconds" in result else {})}
        if v == "moved":
            return {**result, "verified": True}
        return {**result, "verified": False, "verify_note": f"放完没能复核：{why}"}

    def _verify_check(self, name: str, said: list[str], since: float, before, obj: str) -> tuple[str | None, str, dict]:
        """(verdict, why not judged, numbers and phase times): one wrist frame at the scan pose compared with the scan frame
        from before at the spot it was taken from (``verify.verdict``); not "still" there: ``_look_near``. Runs on the
        "[DONE]" thread too: no runlog here (its utterance id is the caller's)."""
        t0, why, info = time.monotonic(), "", {}
        wrist = self.skills.wrist
        if hasattr(wrist, "resume"):  # early: _quiet still has it paused; resume is idempotent
            wrist.resume()
        after = self._scan_frame()
        t1 = time.monotonic()
        if after is None:
            why = "流程结束后机械臂不在扫描位或拍不到画面"
        elif name == "pick_into_box":
            box, then = verify.box_from(said), verify.load_rgb(teammate.PICK_JSON.parent / "scan_color.jpg", since)
            why = "没拿到他扫描时的画面或物体框" if box is None or then is None else ""
        else:
            p = verify.point_from(said)
            box = None if p is None else verify.project(p, after[1], after[0].intrinsics)
            then = None if before is None else before[0].rgb
            why = "放之前机械臂不在扫描位" if before is None else "没拿到物体原来的位置" if box is None else ""
        v = None
        if not why:
            v, info = verify.verdict(then, after[0].rgb, box)
            why = info.pop("why", "")
        t2 = time.monotonic()
        if v != "still" and after is not None:  # dragged and dropped: the old spot changed; or nothing to see there
            lv, li = self._look_near(name, said, obj, after)
            info.update(li)
            if lv is not None:
                v, why = lv, ""
        info.update(grab_s=round(t1 - t0, 3), pixel_s=round(t2 - t1, 3), seconds=round(time.monotonic() - t0, 3))
        return v, why, info

    def _look_near(self, name: str, said: list[str], obj: str, after) -> tuple[str | None, dict]:
        """``verify.look_near`` on the after frame with our catalog's vision model, no thinking (~2-2.6 s on 12-07 real
        frames vs 6-7.5 s for a whole catalog look). pick needs his release point (the work zone sits on the table next to things)."""
        from . import catalog

        origin, release = verify.point_from(said), verify.release_from(said)
        vlm = getattr(self.fast, "vlm", None)
        if vlm is None or not obj or origin is None or (name == "pick_into_box" and release is None):
            return None, {}
        e = next((x for x in getattr(self.fast, "entries", ()) if x.id in catalog.named(obj, self.fast.entries)), None)
        quick = copy.copy(vlm)
        quick.timeout = LOOK_TIMEOUT_S  # shortcut: a 429 still retries within vlm's 60 s budget; VERIFY_JOIN_S bounds the wait when early
        return verify.look_near(lambda im, p: quick._ask(im, p, body_extra={"enable_thinking": False}), after[0].rgb, after[1],
                                after[0].intrinsics, e.name if e else obj, e.look if e else obj, origin, release)

    @contextmanager
    def _quiet(self):
        """Our perception paused while the arm is lent: the teammate's flow failed on the board 12-06 (max joint error
        13.5 deg) when its CPU was saturated, /feedback lagged > 0.3 s and the trajectory plugin stopped forwarding.
        The background jobs finish first; the cameras' subscriptions (30 fps colour + depth each) are dropped, the fast
        layer starts no call and drops one in flight (``pause``). The console's loop (frame grabs, MJPEG encoding, idle
        fast steps) runs on the thread that is in this tool, so it does nothing meanwhile. All back in ``finally``; the
        caller looks again after."""
        self._join("_heights_job")
        self._join("_note_job")
        quiet = [x for x in {id(x): x for x in (self.skills.overhead, self.skills.wrist, self.fast)}.values() if hasattr(x, "pause")]
        try:
            for x in quiet:
                x.pause()
            yield
        finally:
            for x in quiet:
                try:
                    x.resume()
                except Exception:  # one camera failing to resubscribe must not keep the rest paused
                    log.exception("resume after lend failed: %r", x)

    def _t_estop(self) -> dict:
        """The console's /api/estop: the arm holds where it is (a lent flow is killed); this utterance ends here."""
        self.m.stop()
        self._record("estop", self._utterance, True)
        return {"ok": True, "stop": True, "error": "已急停，机械臂停在原地。要继续时说「恢复」。"}

    def _t_resume(self) -> dict:
        """The console's /api/resume (take_over: holds the position, moves nothing). Gated in code: the user's latest
        sentence must ask for it (RESUME_WORDS) and, with those taken out, say no stop word (「解除急停」 has 停)."""
        said = self._utterance.split("\n")[-1]
        rest = said
        for w in RESUME_WORDS:
            rest = rest.replace(w, "")
        if rest == said or any(w in rest for w in STOP_WORDS):
            return {"ok": False, "error": "用户这句话没有明确要求恢复，不能恢复；等用户说「恢复」"}
        ok = self.m.resume()
        self._record("resume", said, ok)
        if ok:
            return {"ok": True, "note": "已恢复，机械臂保持在原位，没有动"}
        return {"ok": False, "error": getattr(self.m, "resume_reason", "") or "恢复失败，机械臂仍在急停"}

    def _t_recall(self, question: str, keywords: list[str] | None = None) -> dict:
        out: dict = {"ok": True, "robot_log": [e.describe() for e in self.log[-20:]], "slots": self._slots()}
        if self.memory is not None:
            try:
                out["conversation"] = self.memory(question, keywords)
            except Exception as e:  # noqa: BLE001 - memory is best-effort
                out["conversation_error"] = f"{type(e).__name__}: {e}"
        return out

    def _t_view(self, camera: str = "overhead", region: str = "") -> dict:
        """The camera's picture with the world model's objects of the current frame outlined and labelled with their ids
        (as in the per-round view), optionally cropped to one object or a base-frame box and enlarged (at most
        VIEW_ZOOM times). Never moves the arm. The picture goes to the model through _show (the tool loop)."""
        w, region = self.world, region.strip()
        if camera not in ("overhead", "wrist"):
            return {"ok": False, "error": "camera 只能是 overhead 或 wrist"}
        if camera == "overhead" and not region and os.environ.get("DDC_AGENT_IMAGE", "on") != "off":
            return {"ok": True, "note": "每轮已经附了最新的整桌俯拍图，不用再看；要放大一块填 region，要看腕部相机填 camera=wrist"}
        if camera == "wrist" and (self.skills.wrist is None or self.skills.T_base_wrist is None):
            return {"ok": False, "error": "腕部相机没接上（或没有外参，只有 world 感知模式接了），用 overhead 看"}
        if camera == "overhead" and self.fast is not None and not self.scan_pose:  # a fresh look; with scan_pose it would move the arm
            self._perceive("view")
        with w.changed:
            objs = [t for t in w.objects() if t.mask is not None and t.frame_seq == w.frame_seq and t.id != w.held]
            seen_at = w.frame_at
        if camera == "wrist":
            frame, T = self.skills.wrist.read(), self.skills.T_base_wrist()
            masks = [_hull(self._points(t), frame, T) for t in objs]
            seen_at = time.time()
        elif w.frame is None:
            return {"ok": False, "error": "还没看过桌面，先 look"}
        else:
            frame, T = w.frame, self._frame_T()
            masks = [t.mask.astype(np.uint8) for t in objs]
        dets = [Detection(t.id, (0, 0, 0, 0), 1.0, m) for t, m in zip(objs, masks)]
        if region:
            try:
                box = [float(v) for v in region.replace("，", ",").split(",")]
            except ValueError:
                box = None
            if box is not None and len(box) == 4:
                x0, y0, x1, y1 = box
                focus = _hull(np.array([[x0, y0, 0], [x1, y0, 0], [x1, y1, 0], [x0, y1, 0]], float), frame, T)
            elif (k := region.upper()) in [d.label for d in dets]:
                focus = next(d.mask for d in dets if d.label == k)
            else:
                return {"ok": False, "error": f"画面里没有 {region}（填物体编号或 x0,y0,x1,y1）"}
            if not focus.any():
                return {"ok": False, "error": "这块不在画面里"}
            dets.append(Detection("", (0, 0, 0, 0), 0.0, focus))
        rgb = frame.rgb
        if camera == "overhead":  # the per-round view's orientation; a wrist close-up stays as the camera sees it
            rgb, dets = self._upright(rgb, dets)
        if region:
            *dets, f = dets
            H, W = rgb.shape[:2]
            x0, y0, x1, y1 = bbox_of(f.mask)
            pad = max(16, (x1 - x0 + y1 - y0) // 4)
            x0, y0, x1, y1 = max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(H, y1 + pad)
            s = min(VIEW_ZOOM, VIEW_PX / max(x1 - x0, y1 - y0))
            size = (round((x1 - x0) * s), round((y1 - y0) * s))
            rgb = cv2.resize(np.ascontiguousarray(rgb[y0:y1, x0:x1]), size, interpolation=cv2.INTER_CUBIC)
            dets = [Detection(d.label, d.bbox, d.score, cv2.resize(np.ascontiguousarray(d.mask[y0:y1, x0:x1]), size, interpolation=cv2.INTER_NEAREST))
                    for d in dets]
        dets = [d for d in dets if d.mask.any()]
        img = numbered(np.ascontiguousarray(rgb), dets, [d.label for d in dets], VIEW_PX)
        return {"ok": True, "camera": camera, "ids_in_view": [d.label for d in dets], "age_s": round(time.time() - seen_at, 1) if seen_at else None,
                "note": "画面附在下一条用户消息里", "_image": img}

    def _t_history(self, id: str = "", since_s: float = 0) -> dict:  # noqa: A002 - the model's parameter name
        """The world model's change timeline (in-memory ring buffer) for one object (id or name), or the latest
        HISTORY_N changes, plus the arm's own action log over the same span. Snapshot mode: no timeline (objects are not
        followed across looks), the names now against the previous snapshot's instead."""
        now, q = time.time(), id.strip()
        if self._snapping:
            arm_log = [e.describe() for e in self.log if not since_s or now - e.t <= since_s][-20:]
            out = {"ok": True, "now": dict(self.world.names()), "robot_log": arm_log}
            if (c := self.world.changes()) is not None:
                out.update(before=dict(self.world.names_before), **c)
            else:
                out["note"] = "还没有上一次的画面可比"
            return out
        with self.world.changed:  # the Namer thread appends concurrently
            evs = list(self.world.events)
        if q:  # by id, or every id whose events ever carried that name (so its events from before naming come too)
            ids = {q.upper()} | {e["id"] for e in evs if e.get("name") and q in e["name"]}
            evs = [e for e in evs if e.get("id") in ids]
        evs = [e for e in evs if not since_s or now - e["t"] <= since_s]
        if q:
            if not evs:
                return {"ok": False, "error": f"没有 {q} 的变化记录"}
        else:
            evs = evs[-HISTORY_N:]
        keep = ("id", "name", "position_m", "source", "by")
        out = [{"time": time.strftime("%H:%M:%S", time.localtime(e["t"])), "ago_s": round(now - e["t"]), "kind": e["kind"],
                **{k: e[k] for k in keep if e.get(k) not in (None, "")}} for e in evs]
        arm_log = [e.describe() for e in self.log if not since_s or now - e.t <= since_s][-20:]
        return {"ok": True, "events": out, "robot_log": arm_log}


    # -- mid-level tools -------------------------------------------------------------------------
    def _t_get_state(self) -> dict:
        st, arm = self.m.state(), self.skills.arm
        T = self.skills.tcp_pose()
        tip = (arm.flange_pose() @ [0.0, 0.0, robot.FINGERTIP_Z, 1.0])[:3]
        q = arm.joint_angles()
        w, f = st.get("gripper_width"), st.get("gripper_force")
        return {"ok": True, "tcp_m": [round(float(v), 3) for v in T[:3, 3]], "fingertip_m": [round(float(v), 3) for v in tip],
                **dict(zip(("yaw_deg", "tilt_deg", "roll_deg"), (round(float(v), 1) for v in np.degrees(tool_angles(T[:3, :3]))))),
                "pointing_down": self._pointing_down(T),
                "gripper_width_cm": None if w is None else round(w * 100, 1), "gripper_force_n": None if f is None else round(float(f), 2),
                "holding": bool(st["holding"]), "held": self.world.held, "arm_status": st["arm_status"],
                "taken_over": getattr(arm, "_taken", None),  # RosArm only: sim / read-only have no take-over
                "pose": next((k for k, v in self.skills.poses.items() if np.max(np.abs(q - v)) < 0.05), None)}

    def _t_height_at(self, x, y) -> dict:
        if (hm := self._heights()) is None:
            return {"ok": False, "error": "没有相机画面，不知道那里有什么"}
        xy = np.array([float(x), float(y)])
        top, what = self._top_in(hm, hm.disc(xy, PROBE_R_M), xy)
        return {"ok": True, "top_m": None if top is None else round(top, 3), "what": what or "桌面"}

    def _t_grasp_options(self, target: str) -> dict:
        hit = self._target("grasp_options", target)
        if isinstance(hit, dict):
            return hit
        k, t = hit
        plan = self._grasp_plan(t, n=5)
        if isinstance(plan, planning.Failure):
            return {**self._why(plan), "id": k}
        return {"ok": True, "id": k, "options": [
            {"grip_m": [round(float(v), 3) for v in c.point], "width_cm": round(c.width * 100, 1),
             "open_cm": None if c.open_w is None else round(c.open_w * 100, 1),
             "yaw_deg": round(float(np.degrees(c.approach.yaw if c.approach else c.yaw)), 1), "source": c.source} for c in plan]}

    def _t_move_tcp(self, x, y, z, yaw=None, tilt=None, roll=None, dry=False) -> dict:
        return self._move_line(np.array([x, y, z], float), yaw, tilt, roll, dry)

    def _t_nudge(self, dx=0.0, dy=0.0, dz=0.0, dyaw=0.0, tilt=None, roll=None, dry=False) -> dict:
        T = self.skills.tcp_pose()
        return self._move_line(T[:3, 3] + np.array([dx, dy, dz], float), np.degrees(tool_angles(T[:3, :3])[0]) + float(dyaw), tilt, roll, dry)

    def _move_line(self, xyz: np.ndarray, yaw=None, tilt=None, roll=None, dry=False) -> dict:
        """move_tcp / nudge: checked by ``_line`` (limits, obstacle floor), then ``Skills.move_line`` (the arm's own
        checks: workspace, and on RosArm the box / zone, speed, tracking, take-over)."""
        line = self._line(self.skills.tcp_pose(), xyz, yaw, tilt, roll)
        return line if isinstance(line, dict) else (self._reach if dry else self._go)(line)

    def _line(self, T: np.ndarray, xyz, yaw=None, tilt=None, roll=None, skip: str | None = None, table: float = FLOOR_M,
              half: float = HALF_OPEN_M):
        """The straight TCP move from pose ``T`` to ``xyz`` with the tool at (yaw, tilt, roll) degrees (None: as now), as
        (xyz, yaw, tilt, roll) in rad for ``Skills.move_line``, or the tool's error answer: v1 limits (10 cm, 45 deg turn,
        30 deg off vertical) and the obstacle floor (``_floor``; ``skip`` / ``table`` as there)."""
        xyz = np.asarray(xyz, float)
        now = np.degrees(tool_angles(T[:3, :3]))
        want = np.array([now[i] if v is None else float(v) for i, v in enumerate((yaw, tilt, roll))])
        if not np.all(np.isfinite(xyz)) or not np.all(np.isfinite(want)):
            return {"ok": False, "error": "坐标或角度不是有效数字"}
        here = T[:3, 3]
        if (np.linalg.norm(xyz[:2] - here[:2]) <= LIFT_XY_M and xyz[2] > here[2]
                and np.abs((want - now + 180.0) % 360.0 - 180.0).max() <= LIFT_DEG):
            # A lift: exactly straight up as it is (the model's xy / angles are rounded, the arm's pose jitters a little).
            xyz, want = np.array([here[0], here[1], xyz[2]]), now
        if (off := self._off_vertical(T[:3, :3])) > MAX_TILT_DEG + 1.0:
            return {"ok": False, "error": f"夹爪现在偏离竖直 {off:.0f} 度（比如在扫描位或收起位），直线移动会让手腕大幅转动：先 go_pose ready 再移"}
        R = tool_rotation(*np.radians(want))
        if (off := self._off_vertical(R)) > MAX_TILT_DEG + 1e-6:
            return {"ok": False, "error": f"夹爪最多偏离竖直 {MAX_TILT_DEG:.0f} 度，这次要 {off:.0f} 度"}
        step, turn = float(np.linalg.norm(xyz - T[:3, 3])), (want[0] - now[0] + 180.0) % 360.0 - 180.0
        if step > MAX_STEP_M + 1e-6 and (r := self._overridable(
                "step", f"一次平移 {step * 100:.1f} 厘米，超过常规的 {MAX_STEP_M * 100:.0f} 厘米：一步走得远，路上出意外来不及停；稳妥是分几次调用")):
            return r
        if abs(turn) > MAX_TURN_DEG + 1e-6 and (r := self._overridable(
                "turn", f"一次转 {abs(turn):.0f} 度，超过常规的 {MAX_TURN_DEG:.0f} 度：手腕转得多，扫过的范围大；稳妥是分几次调用")):
            return r
        if (r := self._far(xyz)) is not None:
            return r
        tip = lambda M, p: p[2] + min((M @ [h, 0.0, FINGERTIP_BELOW_TCP])[2] for h in (-HALF_OPEN_M, HALF_OPEN_M))
        if self.m.state()["holding"] and tip(R, xyz) < tip(T[:3, :3], T[:3, 3]) - 1e-3:  # it hangs below the fingertips
            return {"ok": False, "error": "手里拿着东西时不能往下移（会把它压到下面的东西上）：放下请用 place"}
        if (why := self._floor(T, xyz, R, skip, table, half=half)) is not None:
            return {"ok": False, "error": why}
        return xyz, *np.radians([now[0] + turn, want[1], want[2]])

    def _t_push(self, target: str, direction_deg, distance_m, height_m=None, dry=False) -> dict:
        return self._shove("push", target, direction_deg, distance_m, height_m, dry)

    def _t_slide(self, target: str, direction_deg, distance_m, height_m=None, dry=False) -> dict:
        return self._shove("slide", target, direction_deg, distance_m, height_m, dry)

    def _t_pull(self, distance_m, direction_deg=None, target: str | None = None, height_m=None, dry=False) -> dict:
        return self._shove("pull", target, direction_deg, distance_m, height_m, dry)

    def _shove(self, kind: str, target: str | None, direction_deg, distance_m, height_m, dry=False) -> dict:
        """push / slide / pull: down (or up) to ``height_m`` in place, then a straight horizontal line, orientation as now;
        both checked before anything moves. The line leaves the object it acts on out of the floor."""
        k = None
        if target:
            if isinstance(hit := self._target(kind, target), dict):
                return hit
            k = hit[0]
        d = float(distance_m)
        if not d > 0.0:  # past MAX_STEP_M: _line's step advice
            return {"ok": False, "error": "distance_m 要大于 0"}
        if kind == "push" and self.m.state()["holding"]:
            return {"ok": False, "error": "手里拿着东西，推之前要合上手指：先 place 放下"}
        T = self.skills.tcp_pose()
        here = T[:3, 3]
        heading = np.arctan2(-here[1], -here[0]) if direction_deg is None else np.radians(float(direction_deg))  # pull: to the base
        tip = float((T[:3, :3] @ [0.0, 0.0, FINGERTIP_BELOW_TCP])[2])  # the fingertips' middle under the TCP
        dz = 0.0 if height_m is None else float(height_m) + robot.table_z(here[:2]) - (here[2] + tip)  # over the measured table
        if height_m is not None and not float(height_m) >= (clear := robot.tip_clear()) - 1e-9:
            return {"ok": False, "error": f"height_m 不能低于 {clear:.4f} 米（指尖会蹭桌面）"}
        low = here + [0.0, 0.0, dz]
        half = 0.0 if kind == "push" else HALF_OPEN_M  # push closes the fingers first and keeps them closed
        first = self._line(T, low, table=robot.tip_clear(), half=half)  # straight down onto nothing, the object included
        if isinstance(first, dict):
            return first
        T_low = T.copy()
        T_low[:3, 3] = low
        end = low + d * np.array([np.cos(heading), np.sin(heading), 0.0])
        second = self._line(T_low, end, skip=k, table=robot.tip_clear(), half=half)
        if isinstance(second, dict):
            return second
        if k is not None and (why := self._misses(k, low, end, tip, 0.0 if kind == "push" else None)) is not None:
            return {"ok": False, "error": why}
        if dry:
            return self._reach(first, second)
        if kind == "push" and not self.skills.arm.set_gripper(0.0):
            return self._failed("没能合上手指")
        res = self._go(first, second)
        if res["ok"] and self.fast is not None and not self.scan_pose:  # it moved: look again (names, ids; heights are read per move)
            self._perceive(kind)
        return {**res, **({"id": k} if k else {})}

    def _misses(self, k: str, a: np.ndarray, b: np.ndarray, tip_dz: float, width: float | None) -> str | None:
        """Why the fingertips going from TCP ``a`` to ``b`` (fingertips ``tip_dz`` under the TCP, the gripper ``width``
        open; None: as now) never meet object ``k``: none of its points within their span of the path and above them."""
        t = self.world.get(k)
        P = self._points(t)
        if width is None:
            width = self.skills.arm.status().get("gripper_width") or 0.0
        ab = (b - a)[:2]
        s = np.clip((P[:, :2] - a[:2]) @ ab / max(float(ab @ ab), 1e-12), 0.0, 1.0)
        near = np.linalg.norm(P[:, :2] - (a[:2] + s[:, None] * ab), axis=1) <= width / 2 + planning.FINGER_T
        tip_z = a[2] + tip_dz
        if (near & (P[:, 2] > tip_z + 0.003)).any():
            return None
        top = float(P[:, 2].max())
        return (f"这样走碰不到 {k}（{t.name or '命名中'}）：指尖离桌 {tip_z * 100:.1f} 厘米，它顶面 {top * 100:.1f} 厘米，"
                "路径还要经过它。先移到它旁边的空地上方（离它 2 厘米以上），再用 height_m 降到比它顶面低")

    def _go(self, *lines) -> dict:
        """Drive the checked ``_line`` moves one after the other; the first refusal is the answer."""
        for xyz, yaw, tilt, roll in lines:
            if not self.skills.move_line(xyz, yaw, tilt, roll):
                out = self._failed("没能移过去")
                if detail := getattr(self.skills.arm, "detail", ""):
                    out["detail"] = detail  # RosArm: which check refused (box, zone, tracking...)
                return out
        return {"ok": True, "tcp_m": [round(float(v), 3) for v in self.skills.tcp_pose()[:3, 3]]}

    @staticmethod
    def _off_vertical(R: np.ndarray) -> float:
        """Degrees between the tool axis and straight down."""
        return float(np.degrees(np.arccos(np.clip(-R[2, 2], -1.0, 1.0))))

    def _floor(self, T: np.ndarray, to: np.ndarray, R: np.ndarray, skip: str | None = None, table: float = FLOOR_M,
               strict: bool = False, half: float = HALF_OPEN_M) -> str | None:
        """Why the straight TCP line from pose ``T`` to ``to`` (tool turning to ``R``) takes the lower fingertip of the
        fully open gripper under ``FLOOR_M`` over what stands in its footprint (``_top_in``, a fresh height map), or
        under ``table`` over the bare table, or over cells it cannot see; else None. ``skip``: the object the move acts
        on (push), left out. Starting under that floor (or blind there), only straight up as it is; ``strict``: not even that.
        ``half``: the fingers' half opening checked, fully open unless they are closed for the whole move (push: an
        opening later is checked by set_gripper).
        shortcut: the tool turn is interpolated linearly in the fingertip offsets (not slerp); fine within 45 deg."""
        if (hm := self._heights()) is None:
            return "没有相机画面，不知道下面有什么：不能移"
        tips = lambda M: M @ np.array([[half, 0.0, FINGERTIP_BELOW_TCP], [-half, 0.0, FINGERTIP_BELOW_TCP],
                                       [0.0, 0.0, FINGERTIP_BELOW_TCP]]).T
        a, b, here = tips(T[:3, :3]), tips(R), T[:3, 3]

        def clear(s):
            p = here + s * (to - here) + ((1 - s) * a + s * b).T  # the two fingertips and their middle
            axis = ((1 - s) * T[:3, 0] + s * R[:, 0])[:2]  # the fingers' closing direction, seen from above
            top, what = self._top_in(hm, self._footprint(hm, p[2, :2], axis, half), p[2, :2], skip)
            over = min(p[0, 2], p[1, 2]) - robot.table_z(p[2, :2])  # the lower fingertip over the measured table
            return (None if top is None else over - top - (FLOOR_M if what else table)), top, what

        c0, top, what = clear(0.0)
        if c0 is None or c0 < 0:
            why = (f"{what}" if c0 is None else f"现在离{what or '桌面'}只有 {(c0 + (FLOOR_M if what else table)) * 100:.1f} 厘米")
            if strict:
                return why + "：先往上抬"
            off = [f"水平移 {d * 100:.1f} 厘米" for d in [float(np.linalg.norm((to - here)[:2]))] if d > 1e-3]
            off += ["往下"] if to[2] < here[2] - 1e-4 else []
            off += [f"{n} 从 {u:.1f} 改成 {v:.1f} 度" for n, u, v in zip(("yaw", "tilt", "roll"), np.degrees(tool_angles(T[:3, :3])),
                                                                     np.degrees(tool_angles(R))) if abs((v - u + 180.0) % 360.0 - 180.0) > 0.5]
            if off:  # "竖直" read as "gripper vertical": the model sent tilt=0 roll=0 with the lift (真机 12-06)
                dz = 0.05 if c0 is None else max(0.03, round(-c0 + 0.01, 2))
                return (why + f"：这时只能保持夹爪现在的朝向、原地竖直往上抬（这次还要{'、'.join(off)}）。"
                        f"只改高度：nudge dz={dz:.2f}，yaw / tilt / roll 都不填；抬上去以后再平移或调朝向")
            return None
        for s in np.linspace(0.0, 1.0, max(2, int(np.ceil(np.linalg.norm(to - here) / 0.01)) + 1))[1:]:
            c, top, what = clear(s)
            if c is None:
                return f"路径下面有一片看不清（深度缺失或被挡住）：{what}，不能移"
            if c < 0:
                floor = FLOOR_M if what else table
                return (f"太低了：路径上张开的指尖会到{what or '桌面'}（顶面离桌 {top * 100:.1f} 厘米）上方 {(c + floor) * 100:.1f} 厘米，"
                        f"至少要 {floor * 100:.1f} 厘米；先查 height_at，抬高一点再移")
        return None

    def _join(self, job: str) -> None:
        """Wait for a background job (``_heights_job``, ``_note_job``) unless called from it."""
        if (t := getattr(self, job)) is not None and t is not threading.current_thread():
            t.join()
            setattr(self, job, None)

    def _heights(self, frame=None, T=None, arm=None):
        """The agent's height map (``occupancy.HeightMap``) updated from ``frame`` (taken with the arm as it is now) or
        the global camera now, the arm cut out by its joints, so every move is checked against a fresh look; None without
        a frame. Cells hidden now (under the hand) keep their last reading, never-seen cells stay unknown (``_top_in``
        refuses them); every look (``_t_look``, ``_perceive``) feeds it too, with the arm out of the way. ``arm``: (arm_line,
        tcp_pose) read with the frame, when this runs later (``_perceive(wait=False)``).
        shortcut: a cell hidden now may keep a reading from before someone put something there; a second camera would see it."""
        self._join("_heights_job")  # the background update first: the map sees the frames in order
        try:
            if frame is None:
                frame, T = self.skills.overhead.read(), self.skills._T_overhead()
            line, tcp = arm or (arm_line(self.skills.arm), self.skills.tcp_pose())
        except Exception:  # noqa: BLE001 - no frame: nothing to check against, the caller refuses
            log.exception("height map: no frame")
            return None
        T = T if T is not None else self.skills._T_overhead()
        xyz = base_xyz(frame, T, MAP_STRIDE)
        pts = xyz.reshape(-1, 3)
        if robot.TABLE_PLANE is None:  # the fast layer had none: measure it here (the floor every fingertip check reads)
            robot.TABLE_PLANE = fit_plane(pts)
        h = height(xyz, self._table_plane(), line).ravel()
        # Above the fingertips right by the hand it is (most likely) the hand: arm_points misses the tilted housing / camera
        # mount. Those cells keep their last reading instead of taking the hand as an obstacle.
        tip = tcp[2, 3] + min((tcp[:3, :3] @ [d, 0.0, FINGERTIP_BELOW_TCP])[2] for d in (-HALF_OPEN_M, HALF_OPEN_M))
        with np.errstate(invalid="ignore"):
            h[(np.hypot(pts[:, 0] - tcp[0, 3], pts[:, 1] - tcp[1, 3]) < HAND_REACH_M) & (pts[:, 2] > tip - 0.005)] = np.nan
        ok = ~np.isnan(h)
        self._hmap.update(pts[ok, :2], h[ok], frame.depth_m[::MAP_STRIDE, ::MAP_STRIDE].ravel()[ok])
        if self._free is None:
            self._free = np.full(self._hmap.height.size, np.nan)
        if len(unseen := np.flatnonzero(np.isnan(self._hmap.height.ravel()))):  # shadows: bound them by what this view sees through
            self._free[unseen] = np.fmin(self._free[unseen], self._see_through(_cell_xy(self._hmap, unseen), frame, T))
        return self._hmap

    @staticmethod
    def _table_plane() -> np.ndarray:
        """The measured table plane (``robot.TABLE_PLANE``), z = 0 when there is none."""
        return np.zeros(3) if robot.TABLE_PLANE is None else robot.TABLE_PLANE

    @staticmethod
    def _footprint(hm, c: np.ndarray, axis: np.ndarray, half: float = HALF_OPEN_M) -> np.ndarray:
        """Cells of the gripper's footprint centred at ``c``: the fingers ``half`` open each side along ``axis`` (closing
        direction) plus their thickness and a margin, the housing across it (``FOOT_*``)."""
        n = float(np.linalg.norm(axis))
        u = axis / n if n > 1e-6 else np.array([1.0, 0.0])
        along = half + planning.FINGER_T + FOOT_MARGIN_M
        cells = hm.disc(c, float(np.hypot(along, FOOT_ACROSS_M)))
        d = _cell_xy(hm, cells) - c
        return cells[(np.abs(d @ u) <= along) & (np.abs(d @ [-u[1], u[0]]) <= FOOT_ACROSS_M)]

    def _top_in(self, hm, cells: np.ndarray, near: np.ndarray, skip: str | None = None) -> tuple[float | None, str | None]:
        """(highest top above the table among ``cells`` standing clear of it, what it is: an object's id and name, 桌上的东西,
        or None for the bare table); top None (what says why) when over ``UNKNOWN_MAX`` of them were never seen.
        ``skip``: an object whose cells (within ``SKIP_M`` of its points) do not count."""
        if not len(cells):
            return None, f"({near[0]:.2f}, {near[1]:.2f}) 在桌面范围外"
        if skip is not None and (t := self.world.get(skip)) is not None:
            cells = cells[cKDTree(self._points(t)[:, :2]).query(_cell_xy(hm, cells))[0] > SKIP_M]
        h = hm.height.ravel()[cells]
        up = hm.standing(cells)
        if (unk := np.isnan(h)).any() and self._free is not None:  # never seen (a shadow): as high as no view saw through
            h, up = h.copy(), up.copy()
            h[unk] = self._free[cells[unk]]
            up[unk] = h[unk] > ELEVATED_M
        if np.isnan(h).mean() > UNKNOWN_MAX:
            return None, f"({near[0]:.2f}, {near[1]:.2f}) 附近看不清"
        if not up.any():
            return 0.0, None
        i = int(np.nanargmax(np.where(up, h, np.nan)))
        if unk[i]:
            return float(h[i]), "被挡住看不见的地方"
        at = _cell_xy(hm, cells[[i]])[0]
        what = next((f"{o.id}（{o.name or '命名中'}）" for o in self.world.objects() if o.id not in (self.world.held, skip)
                     and np.min(np.linalg.norm(self._points(o)[:, :2] - at, axis=1)) < 0.01), "桌上的东西")
        return float(h[i]), what

    def _see_through(self, xy: np.ndarray, frame, T: np.ndarray) -> np.ndarray:
        """For cells never seen (behind something from the camera): the lowest height (m over the table) at which this
        view sees through the space over each, i.e. an upper bound on what can stand there if things stand on the table;
        NaN where it does not see through up to 20 cm."""
        hs = np.arange(0.005, 0.2001, 0.005)
        P = np.c_[np.repeat(xy, len(hs), axis=0), np.tile(hs, len(xy))]
        plane = self._table_plane()
        P[:, 2] += P[:, 0] * plane[0] + P[:, 1] * plane[1] + plane[2]
        Pc = transform_points(invert(T), P)
        uv = np.round(frame.intrinsics.project(Pc)).astype(int)
        H, W = frame.depth_m.shape
        ok = (Pc[:, 2] > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
        d = np.zeros(len(P))
        d[ok] = frame.depth_m[uv[ok, 1], uv[ok, 0]]
        free = (ok & (d > Pc[:, 2] + 0.005)).reshape(len(xy), len(hs))  # the ray reaches past the point: nothing there
        return np.where(free.any(axis=1), hs[np.argmax(free, axis=1)], np.nan)

    def _t_set_gripper(self, width_m, force_n=None) -> dict:
        w, f = float(width_m), 1.0 if force_n is None else float(force_n)
        if not 0.0 <= w <= robot.GRIPPER_MAX_WIDTH:
            return {"ok": False, "error": f"开口要在 0 到 {robot.GRIPPER_MAX_WIDTH * 100:.1f} 厘米之间"}
        if not 0.0 < f < np.inf:
            return {"ok": False, "error": "夹紧力要是正数"}
        st = self.m.state()
        was = st.get("gripper_width") or 0.0
        # Only a picked object (world.held) forbids opening: a grip set_gripper inferred has no exit but opening.
        if st["holding"] and self.world.held is not None and w > was + 0.002:
            return {"ok": False, "error": "手里拿着东西，张开会把它掉下去：要放下请用 place"}
        if w > was + 0.002:  # opening: the open fingers must not land in something
            T = self.skills.tcp_pose()
            if (why := self._floor(T, T[:3, 3], T[:3, :3], strict=True)) is not None:
                return {"ok": False, "error": "张开会碰到东西：" + why}
        ok = self.skills.arm.set_gripper(w, f)  # RosArm clamps the force to its grip_force range
        now, force = self.skills.settled_grip()
        out = {"width_cm": None if now is None else round(now * 100, 1)}
        if ok and now is not None and self.world.held is None:
            # Held = closing stopped short of the target (settled: RosArm returns within 4 mm of it while still closing,
            # 真机 12-06 read 2.4 cm for 2 cm with nothing in the hand) and pressing; reached it, or opened: nothing there.
            pressing = force is None or abs(force) >= GRIP_FORCE_MIN_N
            self.skills.holding = w < was and now > w + GRIP_SHORT_M and pressing
            self.skills._held_w = now if self.skills.holding else 0.0
            if self.skills.holding:
                out["holding"] = True
        if not ok:
            return {**self._failed("夹爪没到位"), **out, **({"detail": d} if (d := getattr(self.skills.arm, "detail", "")) else {})}
        return {"ok": True, **out}

    def _t_go_pose(self, name: str, dry=False) -> dict:
        name = str(name).strip()
        if name not in self.skills.poses:
            return {"ok": False, "error": f"没有叫 {name} 的位姿，现有：{'、'.join(sorted(self.skills.poses))}"}
        if name == (self.scan_pose or "scan") and self.m.state()["holding"]:  # as _scan_blocked: the wrist tilts, joint 6 turns round
            return {"ok": False, "error": "手里拿着东西不能去扫描位：先放下"}
        if dry:  # shortcut: the joint move only, not go_pose's rise to transit height first (straight up from where it is)
            return self._joints_ok(self.skills.arm.joint_angles(), self.skills.poses[name]) or {"ok": True, "dry_run": True}
        if not self.m.move_to(name):
            return self._failed(f"没能到 {name}")
        return {"ok": True, "pose": name}

    def _t_save_pose(self, name: str) -> dict:
        if not isinstance(name, str) or not 0 < len(name := name.strip()) <= 32:
            return {"ok": False, "error": "位姿名要是 1 到 32 个字"}
        if name in FIXED_POSES:
            return {"ok": False, "error": f"不能覆盖 {'、'.join(sorted(FIXED_POSES))}（系统自己要用）"}
        if (z := float(self.skills.tcp_pose()[2, 3])) < self.skills.ws.transit_z:  # go_pose drives there with a joint move
            return {"ok": False, "error": f"太低了不能存：TCP 离桌 {z * 100:.0f} 厘米，要在过渡高度 {self.skills.ws.transit_z * 100:.0f} 厘米以上"}
        q = self.skills.arm.joint_angles()
        if self.poses_file is not None:
            poses.save(name, q, self.poses_file)  # refuses joints outside the limits (ValueError -> tool error)
        existed = name in self.skills.poses
        self.skills.poses[name] = np.asarray(q, float)
        return {"ok": True, "pose": name, "file": None if self.poses_file is None else str(self.poses_file), "overwrote": existed}

    def _t_dry_run(self, tool: str, args: dict | None = None) -> dict:
        args = dict(args or {})
        if tool == "pick":
            return self._dry_pick(**args)
        if tool == "place":
            return self._dry_place(**args)
        if tool not in DRY_TOOLS:
            return {"ok": False, "error": f"dry_run 只能检查 {'、'.join(DRY_TOOLS)}"}
        args.pop("dry", None)
        return getattr(self, f"_t_{tool}")(**args, dry=True)

    def _reach(self, *lines) -> dict:
        """dry_run of checked ``_line`` moves: the workspace, joints for each end from the one before (as RosArm.move_l:
        no more than 0.5 rad off), and the arm's safety region along the way (RosArm's box / radius / zone)."""
        arm, q = self.skills.arm, self.skills.arm.joint_angles()
        here = self.skills.tcp_pose()[:3, 3]
        for xyz, yaw, tilt, roll in lines:
            if not self.skills.ws.contains_xy(xyz) or xyz[2] < self.skills.ws.min_z:
                ws = self.skills.ws
                return {"ok": False, "error": f"超出工作范围：要离底座 {ws.r_min}–{ws.r_max} 米、x 不小于 {ws.min_x} 米、TCP 不低于 {ws.min_z} 米"}
            q1 = kinematics.dls(arm.fk, make_transform(tool_rotation(yaw, tilt, roll), xyz) @ invert(robot.T_FLANGE_TCP), q)
            if q1 is None:
                return {"ok": False, "error": "这个位置和朝向解不出关节角（够不着或姿态做不到）"}
            if np.linalg.norm(q1 - q) > 0.5 * max(1, np.ceil(np.linalg.norm(xyz - here) / MAX_STEP_M - 1e-6)):  # per 10 cm (override: longer)
                return {"ok": False, "error": "解出的关节角离现在太远，走不成直线：分小步或换个朝向"}
            if (why := self._joints_ok(q, q1)) is not None:
                return why
            q, here = q1, np.asarray(xyz, float)
        return {"ok": True, "dry_run": True, "tcp_m": [round(float(v), 3) for v in lines[-1][0]]}

    def _joints_ok(self, q0, q1) -> dict | None:
        """Why the joint line ``q0`` -> ``q1`` breaks the joint limits or the arm's safety region, else None."""
        q1, lim = np.asarray(q1, float), robot.JOINT_LIMITS
        if np.any(q1 < lim[:, 0] - 1e-6) or np.any(q1 > lim[:, 1] + 1e-6):
            return {"ok": False, "error": "超出关节限位"}
        if (outside := getattr(self.skills.arm, "_why_outside", None)) is not None:  # RosArm only; private, no public check
            w = self.skills.arm.status().get("gripper_width")
            for s in np.linspace(0.0, 1.0, 21)[1:]:
                if why := outside(q0 + s * (q1 - q0), robot.GRIPPER_MAX_WIDTH if w is None else w):
                    return {"ok": False, "error": "会出安全区", "detail": why}
        return None

    def _dry_pick(self, target: str, confirmed=False) -> dict:
        if self.m.state()["holding"]:
            return {"ok": False, "error": "手里已经拿着东西了，先放下" + ("" if self.world.held else "：移到空地上方用 place 或 set_gripper 张开")}
        if isinstance(hit := self._target("pick", target), dict):
            return hit
        plan = self._grasp_plan(hit[1], n=1)
        if isinstance(plan, planning.Failure):
            return {**self._why(plan), "id": hit[0]}
        out = {"ok": True, "dry_run": True, "id": hit[0], "grip_m": [round(float(v), 3) for v in plan[0].point]}
        if hit[1].name_confidence < CONFIDENT and not hit[1].confirmed:
            out["note"] = "名字置信度低：真 pick 会先要求 inspect 或用户确认"
        return out

    def _dry_place(self, where: str) -> dict:
        if self.m.state()["holding"] and self.world.held is None:
            return {"ok": True, "dry_run": True, "note": UNKNOWN_GRIP}
        if not self.m.state()["holding"] or self.world.held is None:
            return {"ok": False, "error": "手里没有东西，先 pick"}
        k, origin = self.world.held, self.world.held_from
        target = self._where(where.strip(), k, origin)
        if isinstance(target, dict):
            return target
        if isinstance(target, str):
            return {"ok": True, "dry_run": True, "pose": target}
        res = self._spot(target[0], k, origin)
        return res if isinstance(res, dict) else {"ok": True, "dry_run": True, "position_m": [round(float(v), 3) for v in res[0]]}

    @staticmethod
    def _pointing_down(T: np.ndarray) -> bool:
        """The tool points straight down within ``DOWN_TOL_DEG`` (move_tcp / nudge only move top-down)."""
        return bool(T[2, 2] < -np.cos(np.radians(DOWN_TOL_DEG)))



def _hull(pts: np.ndarray, frame, T_base_cam: np.ndarray) -> np.ndarray:
    """uint8 mask of the convex outline base-frame points ``pts`` project to in ``frame`` (clipped to the image)."""
    m = np.zeros(frame.rgb.shape[:2], np.uint8)
    p = transform_points(invert(T_base_cam), pts)
    p = p[p[:, 2] > 0]
    if len(p) >= 3:
        cv2.fillConvexPoly(m, cv2.convexHull(np.round(frame.intrinsics.project(p)).astype(np.int32)), 1)
    return m


def _cell_xy(hm, cells: np.ndarray) -> np.ndarray:
    """Base xy of height-map cell centres."""
    i, j = np.divmod(cells, hm.shape[1])
    return np.c_[X_RANGE[0] + (i + 0.5) * CELL_M, Y_RANGE[0] + (j + 0.5) * CELL_M]


def _projected_match(segs: list[Segment], pts: np.ndarray, frame, T_base_cam: np.ndarray) -> Segment | None:
    """The segment of a close-up frame most of an object's 3D points (from another view) project into, if at least
    ``CLOSE_MATCH`` of them do."""
    p = transform_points(invert(T_base_cam), pts)
    p = p[p[:, 2] > 0]
    if not len(p) or not segs:
        return None
    uv = np.round(frame.intrinsics.project(p)).astype(int)
    H, W = frame.depth_m.shape
    uv = uv[(uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)]
    share = [float(s.mask[uv[:, 1], uv[:, 0]].sum()) / len(p) if s.mask is not None else 0.0 for s in segs]
    i = int(np.argmax(share))
    return segs[i] if share[i] >= CLOSE_MATCH else None


def _is_area(where: str) -> bool:
    """``user`` and 「我的…」 name a stretch of table near the user, not an exact point."""
    w = where.strip()
    return w.lower() in USER_WORDS or w.startswith("我")
