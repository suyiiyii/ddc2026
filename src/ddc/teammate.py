"""xushenglin's flows on the board as agent tools, real arm only: put something into a box (grasp_anything) or into
a drawer of the cabinet (drawer_pull). 主人 12-06「1 用xushenglin 的脚本当做工具」「不要要求他那边改吧，我们自己做兼容吧」:
we depend only on his ``task.sh`` command line and result JSON, and touch none of his files.

``RosArm.lend`` runs the command (our arm sends nothing meanwhile, takes over again after it); this module builds
the commands and judges the result. Design: ddc-ops records/2026-12-06-1805-agent-tool-wrap-xushenglin-drawer-flow.md.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

from . import robot

# Which copy of his two directories runs (A/B on the real arm, 12-06): /root/agx_arm_ws = his own; /root/ddc-wt/xsl-fork
# = the smoother-motion fork. DDC_XSL_RUN: the directory holding ddc-grasp-anything/ and ddc-put-in-drawer/ results
# (his: /run; set it when the fork writes elsewhere, e.g. /run/ddc-xsl-fork).
ROOT = Path(os.environ.get("DDC_XSL_ROOT", "/root/agx_arm_ws"))
RUN = Path(os.environ.get("DDC_XSL_RUN", "/run"))
TIMEOUT_S = 150.0  # pick-place ~30 s, put + close ~75 s (12-06)
MIN_GRIP_M = 0.003  # gripper still this open after closing: it holds something (he does not check)
FINGER_TOL_M = 0.002
# The fork (it has a FORK.md) writes its results under /run/ddc-xsl-fork/{grasp-anything,put-in-drawer}/, his own copy
# under /run/ddc-{grasp-anything,put-in-drawer}/ (12-06 fork 62999ec)
_FORK = (ROOT / "FORK.md").exists() and "DDC_XSL_RUN" not in os.environ
PICK_JSON = Path("/run/ddc-xsl-fork/grasp-anything/plan.json") if _FORK else RUN / "ddc-grasp-anything/plan.json"
PUT_JSON = Path("/run/ddc-xsl-fork/put-in-drawer/result.json") if _FORK else RUN / "ddc-put-in-drawer/result.json"
DRAWERS = ("左上", "右上")  # the ones he has run, when his drawers_state.json cannot be read

PROMPT = ("\n- 真机上用户要把东西「放进盒子」时用 pick_into_box，「放进抽屉」时用 put_into_drawer：这是队友的整套流程，"
          "自己找物体、抓取、避障放进去，要 30 到 80 秒，期间不要再调别的工具。参数写中文描述，不是 look 清单的编号。"
          "「拿给我」「放到桌上某处」「放到某物旁边」仍用 pick / place。")


def drawer_names() -> list[str]:
    try:
        names = list(json.loads((ROOT / "drawer_pull/drawers_state.json").read_text()))
    except (OSError, ValueError):
        names = []
    return names or list(DRAWERS)


def tools() -> list[tuple]:
    drawers = "、".join(drawer_names())
    return [
        ("pick_into_box", "把桌上的一个物体抓起来放进桌上的一个敞口盒子里（队友的流程，约 30 秒）。返回是否成功、用时；没夹住东西算失败。",
         {"object": "要抓的物体，中文描述，如 黄色大笔、ddc积木（不是编号）", "box": "放进的盒子，中文描述，如 白色小盒子（不是编号）"}),
        ("put_into_drawer", f"把桌上的一个物体放进柜子的某个抽屉并关上（队友的流程：拉开、放入、关上，约 75 秒）。现有抽屉：{drawers}。返回是否成功、用时和放之前抽屉里有什么。",
         {"object": "要放的物体，中文描述，如 积木玩具（不是编号）", "drawer": f"抽屉名：{drawers} 之一"}),
    ]


def finger_mismatch() -> str | None:
    """Why his scripts must not run with our finger sleeve setting, or None: his FINGER_EXT_M (cloud_scene.py) and
    our DDC_FINGER_EXT_M differ by more than FINGER_TOL_M (one of them grasps 5 cm into the table)."""
    try:
        m = re.search(r"^FINGER_EXT_M\s*=\s*([0-9.]+)", (ROOT / "grasp_anything/cloud_scene.py").read_text(), re.M)
    except OSError as e:
        return f"读不到队友的指尖套设置：{e}"
    if m is None:
        return "队友的 cloud_scene.py 里找不到 FINGER_EXT_M"
    if abs(float(m.group(1)) - robot.FINGER_EXT_M) > FINGER_TOL_M:
        return (f"指尖套设置对不上：队友脚本按 {float(m.group(1)) * 100:g} 厘米，我们按 {robot.FINGER_EXT_M * 100:g} 厘米"
                "（DDC_FINGER_EXT_M），没有运行。请确认夹爪上现在有没有套子，改对一边再试。")
    return None


def _arg(v) -> str:
    v = str(v or "").strip()
    if not v or v.startswith("-"):  # his task.sh would take "-..." as a flag
        raise ValueError(f"参数不能为空或以 - 开头：{v!r}")
    return v


def pick_cmd(obj: str, box: str) -> list[str]:
    return [str(ROOT / "grasp_anything/task.sh"), "pick-place", _arg(obj), _arg(box)]


def put_cmd(obj: str, drawer: str) -> list[str]:
    return [str(ROOT / "drawer_pull/task.sh"), "put", _arg(obj), _arg(drawer), "--close"]


def _fresh(path: Path, since: float) -> dict | None:
    """The JSON at ``path`` if written after ``since`` (time.time()): he writes it only at the end of a success."""
    try:
        if path.stat().st_mtime < since:
            return None
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def pick_result(code: int | None, since: float, path: Path | None = None) -> dict:
    d = _fresh(path or PICK_JSON, since)
    ex = (d or {}).get("execution") or {}
    if code != 0 or d is None or d.get("action") != "pick-place" or "total_time_s" not in ex:
        return {"ok": False, "error": "队友的抓放流程没有完成" + _why(code, d)}
    w = (ex.get("gripper_close") or {}).get("actual_m")
    if not isinstance(w, (int, float)) or w < MIN_GRIP_M:
        return {"ok": False, "error": f"夹爪合上后开口 {w} 米，没夹住东西，东西应该还在原处", "seconds": ex["total_time_s"]}
    box = (d.get("destination_box") or {}).get("label") or "盒子"
    return {"ok": True, "summary": f"已把{d.get('query')}放进{box}，用时 {ex['total_time_s']:.0f} 秒", "seconds": ex["total_time_s"],
            "grip_width_m": w}


def put_result(code: int | None, since: float, path: Path | None = None) -> dict:
    d = _fresh(path or PUT_JSON, since)
    if code != 0 or d is None or (d.get("drawer_closed") or {}).get("ok") is not True:
        return {"ok": False, "error": "队友的放进抽屉流程没有完成" + _why(code, d)}
    t = d.get("total_time_s") or 0
    out = {"ok": True, "summary": f"已把{d.get('query')}放进{d.get('drawer')}抽屉并关上，用时 {t:.0f} 秒", "seconds": t,
           "note": "放入后没有复看确认（流程只记关抽屉的误差）"}
    if s := (d.get("inspection") or {}).get("summary"):
        out["drawer_before"] = f"放之前抽屉里：{s}"
    return out


def _why(code: int | None, d: dict | None) -> str:
    if code is None:
        return f"（超过 {TIMEOUT_S:g} 秒，已中止）"
    if code != 0:
        return f"（退出码 {code}）"
    return "（没有写出这次的结果文件）" if d is None else "（结果里缺字段）"
