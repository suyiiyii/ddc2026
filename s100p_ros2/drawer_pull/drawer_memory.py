"""Persistent drawer state & geometry memory shared between drawer_pull.py and put_in_drawer.py.

Records each drawer's 3D handle position (closed & open), horizontal pull axis, pitch,
open/closed state, and inspected contents whenever a drawer is pulled, inspected, or closed.
"""
from __future__ import annotations

import json
import time
import sys
from pathlib import Path
sys.path.insert(0, '/root/agx_arm_ws/grasp_anything')
from cloud_scene import FINGER_EXT_M

STATE_PATH = Path("/root/agx_arm_ws/drawer_pull/drawers_state.json")

CANONICAL_NAMES = {
    "上左": "左上",
    "上右": "右上",
    "下左": "左下",
    "下右": "右下",
    "中左": "左中",
    "中右": "右中",
}


def canonical_drawer_name(name: str) -> str:
    s = name.strip()
    return CANONICAL_NAMES.get(s, s)


def load_all_drawers() -> dict:
    if not STATE_PATH.exists():
        return {}
    try:
        data = json.loads(STATE_PATH.read_text())
        return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, OSError):
        return {}


def load_drawer(name: str) -> dict | None:
    key = canonical_drawer_name(name)
    rec = load_all_drawers().get(key)
    if rec is not None and abs(float(rec.get("finger_ext_m", 0.0)) - float(FINGER_EXT_M)) > 1e-3:
        return None
    return rec


def save_drawer(name: str, patch: dict, source: str = "") -> dict:
    key = canonical_drawer_name(name)
    all_data = load_all_drawers()
    rec = dict(all_data.get(key, {}))
    rec["drawer"] = key
    rec["finger_ext_m"] = round(float(FINGER_EXT_M), 4)
    for k, v in patch.items():
        if v is not None:
            rec[k] = v
    rec["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    rec["updated_ts"] = round(time.time(), 2)
    if source:
        rec["last_source"] = source
    all_data[key] = rec
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATE_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(all_data, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(STATE_PATH)
    return rec


def clear_all_drawers() -> None:
    if STATE_PATH.exists():
        STATE_PATH.unlink()
