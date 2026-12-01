"""Competition drawer cabinet geometry, taught moves, inventory, and drawer skills.

Drawer ids are ``r<row>c<col>``: row 1 is the bottom row, column 1 is the left one as seen from the
arm (+y side). The box stands on the table with its drawer fronts facing the arm (-x).

The 2026-11-27 competition cabinet is modelled with a clear pull plate sloping down from the upper
front edge. Moves are keyframes ``[j1..j6, gripper_width]``: joints first, then the gripper. On the
real arm they are taught (``add-key``); in sim they come from ``ddc.sim.drawer_plan``.

    python -m ddc.drawers list
    python -m ddc.drawers add-key r1c2 open --grip 0.03 --backend real
    python -m ddc.drawers run r1c2 open --backend sim
    python -m ddc.drawers put r1c2 红色方块 | where 红色 | take r1c2 红色方块
"""

from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import poses, robot
from .sim.dimensions import CABINET, cabinet_m

ROUTINES_PATH = Path("calib/drawers.json")
TAUGHT_ROUTINES_PATH = Path("calib/drawers-taught.json")
READY_TOLERANCE = 0.015  # rad; tighter than a change of taught posture
INVENTORY_PATH = Path("calib/inventory.json")
OVER_DRAWER_CLEARANCE = 0.02  # fingertips stay this far above an open drawer's walls when passing over it
SIM_OPEN_MIN_RATIO = 0.90
SIM_OPEN_OVERRUN_MAX = 0.002
SIM_CLOSED_MAX = 0.002


@dataclass(frozen=True)
class DrawerBox:
    """Competition cabinet placement and dimensions in metres.

    Dimension values and their video sources/confidence live only in ``ddc.sim.dimensions``.
    """

    x_front: float = 0.38  # chosen within reach; drawer-front plane along +x
    y_center: float = 0.0
    height: float = cabinet_m("outer_height")
    width: float = cabinet_m("outer_width")
    depth: float = cabinet_m("outer_depth")
    drawer_w: float = cabinet_m("drawer_outer_width")  # along y
    drawer_d: float = cabinet_m("drawer_outer_depth")  # along x
    drawer_h: float = cabinet_m("drawer_outer_height")
    wall: float = cabinet_m("panel_thickness")
    rows: int = int(CABINET["rows"].value)
    cols: int = int(CABINET["columns"].value)
    max_pull: float = cabinet_m("drawer_max_pull")
    handle_w: float = cabinet_m("handle_width")
    handle_length: float = cabinet_m("handle_length")
    handle_thickness: float = cabinet_m("handle_thickness")
    handle_angle: float = math.radians(CABINET["handle_angle_from_vertical"].value)
    handle_root_below_top: float = cabinet_m("handle_root_below_top")
    label_w: float = cabinet_m("label_width")
    label_length: float = cabinet_m("label_length")

    @property
    def shelf(self) -> float:
        return (self.height - self.rows * self.drawer_h) / (self.rows + 1)

    @property
    def divider(self) -> float:
        return (self.width - self.cols * self.drawer_w) / (self.cols + 1)

    def ids(self) -> list[str]:
        return [f"r{r}c{c}" for r in range(1, self.rows + 1) for c in range(1, self.cols + 1)]

    def parse(self, drawer_id: str) -> tuple[int, int]:
        m = re.fullmatch(r"r(\d)c(\d)", drawer_id.strip().lower())
        if not m or not (1 <= int(m[1]) <= self.rows and 1 <= int(m[2]) <= self.cols):
            raise ValueError(f"unknown drawer {drawer_id!r}; ids are r1c1..r{self.rows}c{self.cols}")
        return int(m[1]), int(m[2])

    def bottom_z(self, row: int) -> float:
        return self.shelf * row + self.drawer_h * (row - 1)

    def center_y(self, col: int) -> float:
        return self.y_center + self.width / 2 - self.divider * col - self.drawer_w * (col - 0.5)

    @property
    def handle_direction(self) -> tuple[float, float, float]:
        """Unit vector from the upper rim to the free edge, with the cabinet facing -x."""
        return -math.sin(self.handle_angle), 0.0, -math.cos(self.handle_angle)

    def handle_center(self, drawer_id: str, pull: float = 0.0) -> np.ndarray:
        """Centre of the sloped pull plate, translated outward with the drawer."""
        row, col = self.parse(drawer_id)
        root = (self.x_front - pull, self.center_y(col), self.top_z(row) - self.handle_root_below_top)
        return root + np.asarray(self.handle_direction) * (self.handle_length / 2)

    def floor_z(self, row: int) -> float:
        return self.bottom_z(row) + self.wall

    def top_z(self, row: int) -> float:
        """Top edge of a drawer's walls: anything travelling over an open drawer stays above this."""
        return self.bottom_z(row) + self.drawer_h

    def inside_point(self, drawer_id: str, pull: float) -> np.ndarray:
        """Floor centre of the part of an open drawer that sticks out of the box (reachable from above)."""
        r, c = self.parse(drawer_id)
        return np.array([self.x_front - pull / 2 + self.wall / 2, self.center_y(c), self.floor_z(r)])


# -- taught keyframes ------------------------------------------------------------------------------
def load_routines(path: Path = ROUTINES_PATH) -> dict[str, dict[str, np.ndarray]]:
    """{drawer_id: {"open"|"close"|"pick": keyframes (N, 7)}}. "pick" takes the item out of the open drawer."""
    if not Path(path).exists():
        return {}
    data = json.loads(Path(path).read_text())
    return {d: {a: _checked_keys(d, a, v) for a, v in acts.items()} for d, acts in data.items()}


def _checked_keys(drawer_id: str, action: str, keys, minimum: int = 2) -> np.ndarray:
    DrawerBox().parse(drawer_id)
    k = np.asarray(keys, float)
    if action not in ("open", "close", "pick") or k.ndim != 2 or k.shape[1] != 7 or len(k) < minimum:
        raise ValueError(f"{drawer_id} {action}: need >= {minimum} keyframes of 6 joints + gripper width")
    if not np.all(np.isfinite(k)):
        raise ValueError(f"{drawer_id} {action}: keyframes must be finite")
    poses._check(k[:, :6], f"{drawer_id} {action}")
    if np.any(k[:, 6] < 0) or np.any(k[:, 6] > robot.GRIPPER_MAX_WIDTH):
        raise ValueError(f"{drawer_id} {action}: gripper width outside 0..{robot.GRIPPER_MAX_WIDTH}")
    return k


def save_routine(drawer_id: str, action: str, keys, path: Path = ROUTINES_PATH) -> None:
    k = _checked_keys(drawer_id, action, keys)
    path = Path(path)
    data = json.loads(path.read_text()) if path.exists() else {}
    data.setdefault(drawer_id, {})[action] = k.round(5).tolist()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def play_keys(arm, keys) -> bool:
    """Joint move to each keyframe, then set its gripper width when it changed. Stops at the first failure.

    The first keyframe's width is set before moving: the approach is planned (and taught) with it, and
    fingers left wide open by the previous action catch the drawer on the way in (sim-checked).
    """
    keys = np.asarray(keys, float)
    width = float(keys[0, 6])
    if not arm.set_gripper(width):
        return False
    for k in keys:
        if not arm.move_j(k[:6]):
            return False
        if abs(k[6] - width) > 1e-4:
            width = float(k[6])
            if not arm.set_gripper(width):
                return False
    return True


def _near_ready(joints, ready: np.ndarray) -> bool:
    return bool(np.max(np.abs(joints - ready)) <= READY_TOLERANCE)


def _can_replay(arm, keys: np.ndarray, ready: np.ndarray) -> bool:
    return (not arm.halted and _near_ready(arm.joint_angles(), ready)
            and _near_ready(keys[[0, -1], :6], ready))


# -- inventory -------------------------------------------------------------------------------------
class Inventory:
    """Which items sit in which drawer. A JSON {drawer_id: [item, ...]}, saved on every change."""

    def __init__(self, path: Path = INVENTORY_PATH):
        self.path = Path(path)
        self.items: dict[str, list[str]] = json.loads(self.path.read_text()) if self.path.exists() else {}

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.items, ensure_ascii=False, indent=2))

    def where(self, query: str) -> list[tuple[str, str]]:
        """(drawer_id, item) whose name contains the query or is contained in it, e.g. "红色" or "那个红色方块"."""
        q = query.strip()
        return [(d, it) for d, items in sorted(self.items.items()) for it in items if q and (q in it or it in q)]

    def put(self, drawer_id: str, item: str) -> None:
        self.items.setdefault(drawer_id, []).append(item)
        self._save()

    def take(self, drawer_id: str, item: str) -> bool:
        lst = self.items.get(drawer_id, [])
        hit = next((it for it in lst if item in it or it in item), None)
        if hit is None:
            return False
        lst.remove(hit)
        self._save()
        return True


# -- skills ----------------------------------------------------------------------------------------
class DrawerSkills:
    """Replay drawer-only actions between validated ready poses; no automatic approach from park.

    Keyframes start and end at "ready". The arm never goes to "park" with the box on the bench: the
    joint move park -> ready swings the forearm through the box's upper rows (sim-checked), so a
    pick in an open drawer replays taught keyframes and trusts the inventory instead of the overhead camera.
    """

    def __init__(self, skills, box: DrawerBox, routines: dict[str, dict[str, np.ndarray]], inventory: Inventory):
        self.skills, self.box, self.routines, self.inventory = skills, box, routines, inventory
        self.open_id: str | None = None
        self.faulted = False

    def available(self) -> list[str]:
        return sorted(d for d, acts in self.routines.items() if {"open", "close"} <= set(acts))

    def pickable(self) -> list[str]:
        return sorted(d for d in self.available() if "pick" in self.routines[d])


    def _replay(self, keys: np.ndarray) -> bool:
        ready = self.skills.poses["ready"]
        if self.faulted or not _can_replay(self.skills.arm, keys, ready):
            return False
        # A stopped or partially replayed trajectory leaves the drawer position unknown. Keep the
        # latch set on failure/exception; neither "resume" nor another model tool may move the arm.
        self.faulted = True
        if not play_keys(self.skills.arm, keys) or not _near_ready(self.skills.arm.joint_angles(), ready):
            return False
        self.faulted = False
        return True

    def hand_over(self) -> bool:
        """Use the taught handover from ready, release, then reverse the same joint path."""
        q = poses.require_handover(self.skills.poses)
        arm = self.skills.arm
        ready = self.skills.poses["ready"]
        if self.faulted or not self.skills.holding or not _near_ready(arm.joint_angles(), ready):
            return False
        self.faulted = True
        if not arm.move_j(q) or not arm.set_gripper(robot.GRIPPER_MAX_WIDTH / 2):
            return False
        self.skills.holding = False
        if not arm.move_j(ready) or not _near_ready(arm.joint_angles(), ready):
            return False
        self.faulted = False
        return True

    def open(self, drawer_id: str) -> tuple[bool, str]:
        row, col = self.box.parse(drawer_id)
        drawer_id = f"r{row}c{col}"
        if self.faulted:
            return False, "上一次抽屉动作中断，需人工复位后重启"
        if self.open_id == drawer_id:
            return True, "会话已记录这格为打开；未读取抽屉位置"
        if self.open_id is not None:
            return False, f"{self.open_id} 还开着，先关上"
        if self.skills.holding:
            return False, "手里拿着东西，开不了抽屉"
        keys = self.routines.get(drawer_id, {}).get("open")
        if keys is None or "close" not in self.routines[drawer_id]:
            return False, f"{drawer_id} 需要成对示教开、关动作"
        if not self._replay(keys):
            return False, "开抽屉轨迹未完成：检查待命姿态、轨迹首尾及急停状态"
        self.open_id = drawer_id
        return True, ""

    def pick(self, item: str) -> bool:
        """Take ``item`` out of the open drawer with its taught "pick" keyframes (ready -> above ->
        down -> close -> up -> ready). The item has to lie at the taught spot.

        shortcut: fixed spot, no camera; upgrade with a wrist-camera look from above once real
        drawers and items have been photographed.
        """
        if self.open_id is None or self.skills.holding or self.faulted:
            return False
        matches = [name for drawer, name in self.inventory.where(item) if drawer == self.open_id]
        if len(matches) != 1 or len(self.inventory.items.get(self.open_id, ())) != 1:
            return False
        keys = self.routines.get(self.open_id, {}).get("pick")
        if keys is None or not self._replay(keys):
            return False
        self.skills.holding = self.skills.arm.gripper_width() > 0.003  # fingers stopped on the item
        if self.skills.holding:
            self.inventory.take(self.open_id, matches[0])
        return self.skills.holding

    def close(self, drawer_id: str | None = None) -> tuple[bool, str]:
        if self.faulted:
            return False, "上一次抽屉动作中断，需人工复位后重启"
        if drawer_id is not None:
            row, col = self.box.parse(drawer_id)
            if f"r{row}c{col}" != self.open_id:
                return False, f"当前打开的是 {self.open_id or '无'}，不能执行指定抽屉的关合轨迹"
        drawer_id = self.open_id
        if drawer_id is None:
            return True, "没有开着的抽屉"
        keys = self.routines.get(drawer_id, {}).get("close")
        if keys is None:
            return False, f"没有示教过 {drawer_id} 的关抽屉动作"
        if self.skills.holding:
            return False, "手里拿着东西，关不了抽屉"
        ok = self._replay(keys)
        if ok:
            self.open_id = None
        return ok, "" if ok else "关抽屉的动作没做完（可能卡住或急停）"


def _read_teach_joints():
    """Receive existing CAN feedback without enabling the real arm or opening cameras."""
    import os

    from pyAgxArm import AgxArmFactory, ArmModel, create_agx_arm_config

    from .real.arm import PiperArm, can_config, detect_firmware

    channel = os.getenv("DDC_CAN_CHANNEL", "can0")
    interface = os.getenv("DDC_CAN_INTERFACE", "socketcan")
    firmware = os.getenv("DDC_FIRMWARE", "auto")
    profile = detect_firmware(channel, interface) if firmware == "auto" else firmware
    driver = AgxArmFactory.create_arm(
        create_agx_arm_config(robot=ArmModel.PIPER_X, firmeware_version=profile, **can_config(channel, interface))
    )
    driver.connect()
    try:
        PiperArm._wait(driver.get_joint_angles, 2.0, "no joint feedback on CAN in teach mode")
        return list(map(float, driver.get_joint_angles().msg))
    finally:
        driver.disconnect()


def main(argv=None) -> int:
    from .backend import open_rig

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["list", "add-key", "clear", "run", "put", "take", "where"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--grip", type=float, default=robot.GRIPPER_MAX_WIDTH / 2, help="gripper width for add-key (m)")
    ap.add_argument("--backend", choices=["sim", "real"], default="sim")
    ap.add_argument("--confirm-start", action="store_true", help="real run: operator verified the arm is at ready and the drawer is at the expected end of travel")
    a = ap.parse_args(argv)
    box, inv = DrawerBox(), Inventory()
    path = TAUGHT_ROUTINES_PATH if a.backend == "real" else ROUTINES_PATH
    stage = path.with_suffix(".staging.json")
    if a.action == "list":
        routines = load_routines(path)
        for d in box.ids():
            acts = routines.get(d, {})
            taught = " ".join(f"{k}:{len(v)}" for k, v in acts.items()) or "-"
            print(f"{d}  keys {taught:16s} items {inv.items.get(d, [])}")
        return 0
    if a.action == "where":
        print(inv.where(" ".join(a.args)) or "not in inventory")
        return 0
    if a.action in ("put", "take"):
        d, item = a.args[0], " ".join(a.args[1:]).strip()
        row, col = box.parse(d)
        d = f"r{row}c{col}"
        if not item:
            ap.error("put/take requires a non-empty item name")
        if a.action == "put":
            inv.put(d, item)
            return 0
        return 0 if inv.take(d, item) else 1
    if len(a.args) != 2:
        ap.error("add-key/clear/run requires DRAWER and ACTION")
    d, act = a.args
    row, col = box.parse(d)
    d = f"r{row}c{col}"
    if act not in ("open", "close", "pick", "cycle") or (act == "cycle" and (a.action != "run" or a.backend != "sim")):
        ap.error("use open, close, pick, or (sim run only) cycle")
    if a.action == "clear":
        for target in (path, stage):
            if target.exists():
                data = json.loads(target.read_text())
                data.get(d, {}).pop(act, None)
                target.write_text(json.dumps(data))
        return 0

    ready = poses.load()["ready"]
    if a.action == "add-key":
        if a.backend != "real":
            ap.error("use drawer_plan write for simulation; add-key is for real teach-mode feedback")
        data = json.loads(stage.read_text()) if stage.exists() else {}
        keys = data.setdefault(d, {}).setdefault(act, [])
        q = _read_teach_joints()
        at_ready = _near_ready(q, ready)
        if not keys and not at_ready:
            ap.error("the first keyframe must be at the taught ready pose")
        keys.append([*q, a.grip])
        _checked_keys(d, act, keys, minimum=1)
        if at_ready and len(keys) >= 2:
            save_routine(d, act, keys, path)
            del data[d][act]
            print(f"{d} {act}: saved {len(keys)} keyframes (ready → ready)")
        else:
            print(f"{d} {act}: staged {len(keys)} keyframes; finish at ready to save")
        stage.parent.mkdir(parents=True, exist_ok=True)
        stage.write_text(json.dumps(data))
        return 0

    routines = load_routines(path).get(d, {})
    if a.backend == "real" and not a.confirm_start:
        ap.error("real playback requires --confirm-start after verifying the arm and drawer by hand")
    actions = (["open", "close"] if act == "cycle" else
               ["open", act] if a.backend == "sim" and act in ("close", "pick") else [act])
    if any(name not in routines for name in actions):
        ap.error(f"{d}: missing keyframes for {', '.join(name for name in actions if name not in routines)} in {path}")
    rig = open_rig(a.backend, drawers=True)
    try:
        if rig.world is not None:
            rig.world.settle(0.3)
        for name in actions:
            keys = routines[name]
            if (not _can_replay(rig.arm, keys, ready)
                    or not play_keys(rig.arm, keys)
                    or not _near_ready(rig.arm.joint_angles(), ready)):
                print(f"{d} {name}: incomplete; verify the arm and drawer before restarting")
                return 1
            if rig.world is None:
                print(f"{d} {name}: trajectory finished; verify drawer position by hand")
                continue
            jq = rig.world.model.joint(f"drawer_{d}").qposadr[0]
            pull = float(rig.world.data.qpos[jq])
            print(f"{d} {name}: drawer {pull * 1000:.1f} mm out; arm at ready")
            if (name == "open" and not box.max_pull * SIM_OPEN_MIN_RATIO <= pull <= box.max_pull + SIM_OPEN_OVERRUN_MAX
                    or name == "close" and abs(pull) > SIM_CLOSED_MAX
                    or name == "pick" and rig.arm.gripper_width() <= 0.003):
                print(f"{d} {name}: simulation did not achieve the physical result")
                return 1
        return 0
    finally:
        rig.close()


if __name__ == "__main__":
    raise SystemExit(main())
