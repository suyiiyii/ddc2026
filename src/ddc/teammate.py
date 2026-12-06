"""xushenglin's flows on the board as agent tools, real arm only: put something into a box (grasp_anything) or into
a drawer of the cabinet, open (and look inside) or close a drawer (drawer_pull), and read his drawer memory. 主人 12-06「1 用xushenglin 的脚本当做工具」「不要要求他那边改吧，我们自己做兼容吧」:
we depend only on his ``task.sh`` command line and result JSON, and touch none of his files.

``RosArm.lend`` runs the command (our arm sends nothing meanwhile, takes over again after it); this module builds
the commands and judges the result. Design: ddc-ops records/2026-12-06-1805-agent-tool-wrap-xushenglin-drawer-flow.md.
"""

from __future__ import annotations

import json
import math
import os
import re
import time
from collections import Counter
from pathlib import Path

from . import robot

# Which copy of his two directories runs (A/B on the real arm, 12-06): /root/agx_arm_ws = his own; /root/ddc-wt/xsl-fork
# = the smoother-motion fork. DDC_XSL_RUN: the directory holding ddc-grasp-anything/ and ddc-put-in-drawer/ results
# (his: /run; set it when the fork writes elsewhere, e.g. /run/ddc-xsl-fork).
ROOT = Path(os.environ.get("DDC_XSL_ROOT", "/root/agx_arm_ws"))
RUN = Path(os.environ.get("DDC_XSL_RUN", "/run"))
TIMEOUT_S = 150.0  # pick-place ~30 s, put + close ~75 s (12-06)
# His drawer flows die before moving when MoveIt's /apply_planning_scene is not up within his 3 s wait (board 12-07 02:45):
# those are run once more.
RETRY_ONCE = ("open_drawer", "close_drawer", "put_into_drawer")


def scene_unavailable(line: str) -> bool:
    return "apply_planning_scene" in line and "unavailable" in line
# gripper still this open after closing: it holds something (he does not check). 2 mm, not 3: his 手机 closed at 3.8 mm
# (12-07); his tidy run had 3.7-4.5 mm with contacted=false (likely empty), so a thin object and a miss overlap here
MIN_GRIP_M = 0.002
FINGER_TOL_M = 0.002
# The fork (it has a FORK.md) writes its results under /run/ddc-xsl-fork/{grasp-anything,put-in-drawer}/, his own copy
# under /run/ddc-{grasp-anything,put-in-drawer}/ (12-06 fork 62999ec)
_FORK = (ROOT / "FORK.md").exists() and "DDC_XSL_RUN" not in os.environ
PICK_JSON = Path("/run/ddc-xsl-fork/grasp-anything/plan.json") if _FORK else RUN / "ddc-grasp-anything/plan.json"
PUT_JSON = Path("/run/ddc-xsl-fork/put-in-drawer/result.json") if _FORK else RUN / "ddc-put-in-drawer/result.json"
# pull (open) writes it twice: once after planning, before any motion, then with ``execution`` at the end of a success;
# push (close) writes it only after planning, so a close is judged from drawers_state.json instead (drawer_pull.py 12-07)
PULL_JSON = Path("/run/ddc-xsl-fork/drawer-pull/plan.json") if _FORK else RUN / "ddc-drawer-pull/plan.json"
# tidy_desk.py hard-codes /run/ddc-tidy-desk (the fork has no tidy_desk.py, 12-07); written at the end even when moves failed
TIDY_JSON = Path("/run/ddc-tidy-desk/tidy_result.json")
TIDY_LAYOUTS = ("line", "grid", "work_zone")
TIDY_MAX = 8  # his default --max-items
DRAWERS = ("左上", "右上")  # the ones he has run, when his drawers_state.json cannot be read
# Catalog prefetch (12-07 「D 继续压延迟」): his process spends ~3.5 s starting before his detector calls the board's
# catalog_ground.ground (~5 s VLM); we make that same call on our scan-pose frame meanwhile. Board side: the patched
# catalog_ground.py in scripts/xsl/ reads PREFETCH_JSON. PREFETCH_SRC is the package his task.sh puts first on PYTHONPATH.
PREFETCH_SRC = Path("/root/ddc-wt/console/src")
PREFETCH_ENV = Path("/root/ddc-wt/console/ddc.env")  # what his task.sh sources (set -a)
PREFETCH_JSON = Path("/run/ddc-catalog-prefetch.json")  # fixed in the board's catalog_ground.py
PREFETCH_PNG = Path("/run/ddc-catalog-prefetch.png")  # lossless: his detector gets the raw frame too
PREFETCH_SCRIPT = Path(__file__).resolve().parents[2] / "scripts/xsl/catalog_prefetch.py"

PROMPT = ("\n- 真机上用户要把东西「放进盒子」时用 pick_into_box，「放进抽屉」时用 put_into_drawer：这是队友的整套流程，"
          "自己找物体、抓取、避障放进去，要 30 到 80 秒，期间不要再调别的工具。参数写中文描述，不是 look 清单的编号。"
          "box 写「工作区」就放到桌上记录好的工作区。「拿给我」「放到桌上某处」「放到某物旁边」仍用 pick / place。"
          "\n- 真机上「整理桌面」「把桌上东西摆整齐」用 tidy_desk：很慢（每件十几到三十秒），调用前先说一句短话，期间不要再调别的工具。"
          "\n- 真机上「开抽屉」「看看抽屉里有什么」用 open_drawer（拉开并俯视看里面，之后抽屉一直开着，用户不要了就 close_drawer 关上），"
          "「关抽屉」用 close_drawer；「X 放在哪个抽屉」「某抽屉里有什么」先用 drawer_lookup 查记忆（不动臂），记忆可能过时，用户要确认再 open_drawer。")


def _state() -> dict:
    """His drawer memory (drawer_memory.py): {抽屉名: {is_open, placed_items, last_placed, inspection, updated_at, ...}}."""
    try:
        d = json.loads((ROOT / "drawer_pull/drawers_state.json").read_text())
    except (OSError, ValueError):
        return {}
    return d if isinstance(d, dict) else {}


def drawer_names() -> list[str]:
    return list(_state()) or list(DRAWERS)


DRAWER_FULL_N = 5  # this many things (his last look inside plus puts since) and a drawer takes no more
_FULL = re.compile(r"(?<![未没不])满|放不下|no room", re.I)


def drawer_full(drawer: str) -> str | None:
    """What fills ``drawer`` ("黑色胶带卷、黄色小物件×2、…") when his memory says it is full, else None: the items his last
    look inside counted plus the puts recorded since then, at least ``DRAWER_FULL_N``, or the look itself said full."""
    rec = _state().get(drawer) or {}
    insp = rec.get("inspection") or {}
    items = [i for i in insp.get("items") or [] if isinstance(i, dict) and i.get("name")]
    # shortcut: his inspection carries no time; its image's mtime is the last look inside any drawer (so puts since an
    # older look of this drawer are undercounted). Upgrade when drawer_memory saves an inspection time.
    try:
        seen_at = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(Path(insp["image"]).stat().st_mtime))
    except (KeyError, OSError, TypeError):
        seen_at = None
    since = [p["item"] for p in rec.get("placed_items") or [] if isinstance(p, dict) and p.get("item") and seen_at and str(p.get("at", "")) > seen_at]
    n = sum(int(i.get("count") or 1) for i in items) + len(since)
    said = f"{insp.get('summary') or ''} {insp.get('open_reason') or ''}"
    if n < DRAWER_FULL_N and not _FULL.search(said):
        return None
    names = [f"{i['name']}×{i['count']}" if int(i.get("count") or 1) > 1 else i["name"] for i in items] + since
    return "、".join(names) or insp.get("summary") or "东西"


def tools() -> list[tuple]:
    drawers = "、".join(drawer_names())
    return [
        ("pick_into_box", "把桌上的一个物体抓起来放进桌上的一个敞口盒子里，或放到工作区（队友的流程，约 30 秒）。不能用来放抽屉（放抽屉用 put_into_drawer）。返回是否成功、用时；没夹住东西算失败。",
         {"object": "要抓的物体，中文描述，如 黄色大笔、ddc积木（不是编号）", "box": "放进的盒子，中文描述，如 白色小盒子（不是编号）；写「工作区」放到桌上记录好的工作区"}),
        ("tidy_desk", "整理桌面：俯视找出桌上的东西，逐件抓起、摆正、按版式排整齐（队友的流程，每件十几到三十秒）。返回挪成功几件、失败的是哪件和原因、找到了哪些东西。",
         {"layout": {"type": "string", "enum": list(TIDY_LAYOUTS), "description": "可选：line 排成一行（默认）、grid 排成网格、work_zone 摆到工作区"},
          "max_items": {"type": "integer", "description": f"可选：最多整理几件，默认 4，最多 {TIDY_MAX}"}}),
        ("put_into_drawer", f"把桌上的一个物体放进柜子的某个抽屉并关上（队友的流程：拉开、放入、关上，约 75 秒）。现有抽屉：{drawers}。返回是否成功、用时和放之前抽屉里有什么。",
         {"object": "要放的物体，中文描述，如 积木玩具（不是编号）", "drawer": f"抽屉名：{drawers} 之一"}),
        ("open_drawer", f"拉开柜子的某个抽屉并俯视看里面有什么（队友的流程，要几十秒，期间不要再调别的工具）。抽屉之后一直开着，要关用 close_drawer。现有抽屉：{drawers}。"
         "返回是否拉开、里面看到的东西（名字和个数）。", {"drawer": f"抽屉名：{drawers} 之一"}),
        ("close_drawer", f"把柜子的某个抽屉推回关上（队友的流程）。现有抽屉：{drawers}。", {"drawer": f"抽屉名：{drawers} 之一"}),
        ("drawer_lookup", "查抽屉记忆，不动臂：每个抽屉开没开、放进去过什么、最近一次拉开时看到什么，以及记忆的时间。query 填物品时找它放在哪个抽屉，"
         "为空时列出全部抽屉。记忆不是现在看到的，东西可能已被拿走。", {"query": "物品描述，可为空"}),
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


def _drawer(v) -> str:
    v, names = _arg(v), drawer_names()
    if v not in names:
        raise ValueError(f"没有叫「{v}」的抽屉，现有：{'、'.join(names)}")
    return v


# His rrt_grasp.py --grip-force: default 0.8 N, clipped to 0.5..1.2 (MIN/MAX_GRIP_FORCE). Real arm 12-07 06:24 尖嘴钳 with
# splayed handles: 0.8 N closed at 30.8 mm on contact and slipped, then 7 mm empty. His maximum for every pick.
GRIP_FORCE_N = 1.2


def pick_cmd(obj: str, box: str) -> list[str]:
    return [str(ROOT / "grasp_anything/task.sh"), "pick-place", _arg(obj), _arg(box), f"--grip-force={GRIP_FORCE_N}"]


def work_zone() -> tuple[float, float, float] | None:
    """His recorded work zone (grasp_anything/work_zone.json, rrt_grasp.py record-work-zone): (x, y, r) m, or None."""
    try:
        d = json.loads((ROOT / "grasp_anything/work_zone.json").read_text())
        (x, y), r = d["center_xy_m"], d["radius_m"]
        return float(x), float(y), float(r)
    except (OSError, ValueError, KeyError, TypeError):
        return None


def put_cmd(obj: str, drawer: str) -> list[str]:
    """--no-inspect: no VLM look into the drawer (12-07 speed). --use-memory reuses his recorded handle pose, skipping his
    front scan and 2 VLM calls; the close-up handle relocalisation still runs. Only from a record that says CLOSED: from
    an "open" one he skips the pull too, unchecked, and a stale one drops the object on a closed drawer (put_in_drawer.py)."""
    obj, drawer = _arg(obj), _drawer(drawer)
    rec = _state().get(drawer) or {}
    mem = rec.get("is_open") is False and bool(rec.get("p_handle_closed_m")) and bool(rec.get("pull_axis_xy"))
    return [str(ROOT / "drawer_pull/task.sh"), "put", obj, drawer, "--close", "--no-inspect"] + ["--use-memory"] * mem


def scan_flag(name: str, q) -> str:
    """His table scan pose as joint angles ``q`` (rad): rrt_grasp.py --scan-deg, put_in_drawer.py --table-scan-deg; his flow
    looks, closes up and returns there. The '=' form: argparse takes a separate "-12.3,40,..." for a flag."""
    deg = ",".join(f"{math.degrees(float(v)):.2f}" for v in q)
    return f"--{'table-' if name == 'put_into_drawer' else ''}scan-deg={deg}"


def pull_cmd(drawer: str) -> list[str]:
    """Pull it open; his drawer_pull.py looks inside from above by default (--no-inspect turns it off), 8 cm."""
    return [str(ROOT / "drawer_pull/task.sh"), "pull", _drawer(drawer)]


def push_cmd(drawer: str) -> list[str]:
    return [str(ROOT / "drawer_pull/task.sh"), "push", _drawer(drawer)]


def tidy_cmd(layout: str = "line", max_items=4) -> list[str]:
    layout = layout or "line"
    if layout not in TIDY_LAYOUTS:
        raise ValueError(f"layout 只能是 {'、'.join(TIDY_LAYOUTS)}：{layout!r}")
    return [str(ROOT / "grasp_anything/task.sh"), "tidy", "--layout", layout, "--max-items", str(tidy_items(max_items))]


def prefetch(query: str, rgb):
    """Start the board's catalog call for ``query`` on ``rgb`` (our wrist frame at the scan pose) in the background; the
    Popen, or None when off (DDC_CATALOG_PREFETCH=0) or not on the board. The frame and a done:false stub first, so his
    detector knows to wait for the answer."""
    import subprocess

    import cv2

    if os.environ.get("DDC_CATALOG_PREFETCH") == "0" or not PREFETCH_SRC.is_dir():
        return None
    ts = time.time()
    if not cv2.imwrite(str(PREFETCH_PNG), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
        return None
    tmp = PREFETCH_JSON.with_name(PREFETCH_JSON.name + ".tmp")
    tmp.write_text(json.dumps({"query": query, "ts": ts, "frame": str(PREFETCH_PNG), "done": False}, ensure_ascii=False))
    os.replace(tmp, PREFETCH_JSON)
    env = {**os.environ, "PYTHONPATH": f"{PREFETCH_SRC}:{os.environ.get('PYTHONPATH', '')}", "DDC_CATALOG_PREFETCH": "0"}
    with open(PREFETCH_JSON.with_suffix(".log"), "w") as out:
        return subprocess.Popen(["bash", "-c", 'set -a; [ -f "$1" ] && . "$1"; set +a; shift; exec python3 -B "$@"', "prefetch",
                                 str(PREFETCH_ENV), str(PREFETCH_SCRIPT), query, str(PREFETCH_PNG), str(PREFETCH_JSON), repr(ts)],
                                env=env, cwd="/", stdout=out, stderr=subprocess.STDOUT, start_new_session=True)


def tidy_items(max_items) -> int:
    return min(max(int(float(max_items or 4)), 1), TIDY_MAX)


def tidy_timeout(max_items) -> float:
    """Scan + return 60 s, 45 s an item (his 12-07 run: 8 moves in 106 s, but a failed plan or overload retract is slower)."""
    return 60.0 + 45.0 * tidy_items(max_items)


def _items(insp: dict) -> list[dict]:
    return [{"name": i.get("name"), "count": i.get("count", 1)} for i in insp.get("items") or [] if isinstance(i, dict)]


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
    insp = d.get("inspection") or {}
    if s := insp.get("summary"):
        out["drawer_before"] = f"放之前抽屉里：{s}"
    if items := _items(insp):
        out["drawer_before_items"] = items
    return out


def pull_result(code: int | None, since: float, path: Path | None = None) -> dict:
    d = _fresh(path or PULL_JSON, since)
    ex = (d or {}).get("execution") or {}
    if code != 0 or d is None or d.get("action") != "pull" or "total_time_s" not in ex:
        return {"ok": False, "error": "队友的开抽屉流程没有完成" + _why(code, d)}
    name, t, insp = d.get("drawer"), ex["total_time_s"], d.get("inspection") or {}
    if insp.get("is_open") is False:  # he retried once with a deeper bite before giving up
        return {"ok": False, "error": f"拉了两次，俯视看{name}抽屉还是没开：{insp.get('open_reason') or '没说原因'}", "seconds": t}
    out = {"ok": True, "summary": f"已拉开{name}抽屉，现在开着，用时 {t:.0f} 秒", "seconds": t, "is_open": True}
    if insp:
        out.update(inside=insp.get("summary"), items=_items(insp), is_empty=insp.get("is_empty"), open_cm_est=insp.get("open_cm_est"))
    else:
        out["inside"] = "这次没有看抽屉里面"
    return out


def push_result(code: int | None, since: float, drawer: str) -> dict:
    """push writes no result at its end; his memory says is_open=false from this run (drawer_memory.save_drawer)."""
    rec = _state().get(drawer) or {}
    if code != 0 or rec.get("is_open") is not False or rec.get("last_source") != "drawer_pull.push" or rec.get("updated_ts", 0) < since:
        return {"ok": False, "error": "队友的关抽屉流程没有完成" + (_why(code, None) if code != 0 else "（抽屉记忆里没有这次关上的记录）")}
    return {"ok": True, "summary": f"已把{drawer}抽屉推回关上", "note": "关上后没有复看确认"}


def lookup(query: str = "") -> dict:
    """His drawer memory, read only (no motion): what went into which drawer (put history, deduped) and the last look inside."""
    state = _state()
    if not state:
        return {"ok": False, "error": "读不到队友的抽屉记忆（drawers_state.json）"}
    drawers, hits, q = {}, [], query.strip()
    for name, rec in state.items():
        placed = [p for p in rec.get("placed_items") or [] if isinstance(p, dict) and p.get("item")]
        last_at = {p["item"]: p.get("at") for p in placed}  # the later one wins
        insp = rec.get("inspection") or {}
        drawers[name] = {"is_open": rec.get("is_open"), "memory_as_of": rec.get("updated_at"), "last_placed": rec.get("last_placed"),
                         "placed_history": [f"{k}×{n}" if n > 1 else k for k, n in Counter(p["item"] for p in placed).items()],
                         "last_seen_inside": insp.get("summary"), "last_seen_items": _items(insp)}
        if q:
            hits += [{"drawer": name, "item": k, "how": "放进去过", "at": at} for k, at in last_at.items() if q in k or k in q]
            hits += [{"drawer": name, "item": i["name"], "how": "上次拉开时看到", "at": rec.get("updated_at")}
                     for i in _items(insp) if i["name"] and (q in i["name"] or i["name"] in q)]
    note = ("这是队友流程的记忆，不是现在看到的：placed_history 是放进去的记录（×n 是放过几次，不是现在的件数，中间可能被人拿走过），"
            "last_seen_inside 是最近一次拉开抽屉时看到的；时间见 memory_as_of。要确认就 open_drawer 看一眼。")
    if not q:
        return {"ok": True, "drawers": drawers, "note": note}
    if not hits:
        return {"ok": False, "error": f"抽屉记忆里没有「{q}」", "drawers": drawers, "note": note}
    return {"ok": True, "found": hits, "drawers": {h["drawer"]: drawers[h["drawer"]] for h in hits}, "note": note}


def tidy_result(code: int | None, since: float, path: Path | None = None, timeout: float = TIMEOUT_S) -> dict:
    d = _fresh(path or TIDY_JSON, since)
    if code != 0 or d is None or d.get("action") != "tidy":
        hint = "；桌上一件都没找到时他也不写结果" if code == 0 and d is None else ""
        return {"ok": False, "error": "队友的整理桌面流程没有完成" + _why(code, d, timeout) + hint}
    found = [o.get("label") for o in d.get("objects_detected") or []]
    moves, results = d.get("planned_moves") or [], d.get("results") or []
    if not moves:
        return {"ok": True, "summary": "桌上的东西不用挪", "items": found}
    good = [r for r in results if r.get("ok")]
    t = d.get("total_time_s") or 0
    out = {"ok": bool(good), "summary": f"整理桌面：挪成功 {len(good)} / {len(moves)} 件，用时 {t:.0f} 秒（{d.get('layout')} 版式）",
           "seconds": t, "items": found, "moved": [r.get("label") for r in good]}
    if failed := [{"label": r.get("label"), "error": r.get("error")} for r in results if not r.get("ok")]:
        out["failed"] = failed
    # his ok = the motions ran; contacted=false means the gripper closed without a stall (may have picked nothing)
    if unsure := [r.get("label") for r in good if (r.get("grip_close") or {}).get("contacted") is False]:
        out["grip_unconfirmed"] = unsure
        out["note"] = "grip_unconfirmed 里的几件夹爪合上时没测到接触，可能没夹起来、还在原处，看一眼再说"
    if not good:
        out["error"] = "一件都没挪成功"
    return out


def _why(code: int | None, d: dict | None, timeout: float = TIMEOUT_S) -> str:
    if code is None:
        return f"（超过 {timeout:g} 秒，已中止）"
    if code != 0:
        return f"（退出码 {code}）"
    return "（没有写出这次的结果文件）" if d is None else "（结果里缺字段）"
