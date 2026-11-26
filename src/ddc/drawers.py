"""Drawer parts box (GREENER 18-drawer, 3 columns x 6 rows): geometry, taught open/close moves,
the drawer -> items inventory, and the drawer skills the agent calls.

Drawer ids are ``r<row>c<col>``: row 1 is the bottom row, column 1 is the left one as seen from the
arm (+y side). The box stands on the table with its drawer fronts facing the arm (-x).

A drawer is pulled by pinching a printed tab (``cad/drawer_tab``) clipped onto its handle lip. The
moves are keyframes ``[j1..j6, gripper_width]``: joints first, then the gripper. On the real arm they
are taught (``add-key``); in sim they come from ``ddc.sim.drawer_plan``.

    python -m ddc.drawers list
    python -m ddc.drawers add-key r1c2 open --grip 0.03 --backend real   # current joints + width
    python -m ddc.drawers run r1c2 open --backend sim
    python -m ddc.drawers put r1c2 红色方块 | where 红色 | take r1c2 红色方块
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import poses, robot

ROUTINES_PATH = Path("calib/drawers.json")
INVENTORY_PATH = Path("calib/inventory.json")
OVER_DRAWER_CLEARANCE = 0.02  # fingertips stay this far above an open drawer's walls when passing over it


@dataclass(frozen=True)
class DrawerBox:
    """Box placement and dimensions in metres. Catalogue values; every one marked 待实测 in docs."""

    x_front: float = 0.40  # drawer fronts plane, distance from the arm base along +x (sim-recommended, docs/drawers.md)
    y_center: float = 0.0
    height: float = 0.47
    width: float = 0.38
    depth: float = 0.16
    drawer_w: float = 0.112  # along y
    drawer_d: float = 0.152  # along x
    drawer_h: float = 0.060
    wall: float = 0.003  # drawer wall/floor thickness (real ~2 mm, thicker in sim for stable contacts)
    rows: int = 6
    cols: int = 3
    max_pull: float = 0.12  # what the printed stop allows; pulled drawers keep >= 3 cm engaged
    lip_z: float = 0.006  # handle lip height above the drawer bottom
    lip_out: float = 0.010  # how far the lip sticks out of the drawer front
    tab_len: float = 0.035  # printed tab: fin length out of the drawer front (x)
    tab_h: float = 0.030  # fin height above the lip (z); fingers pinch its top part, clear of the lip
    tab_t: float = 0.006  # fin thickness (y): what the fingers close on
    # Rows that get a tab (they stick out 3.5 cm and get in the way of other moves, so only where used).
    tab_rows: tuple[int, ...] = (1, 2)

    @property
    def shelf(self) -> float:  # horizontal frame thickness, 7 of them
        return (self.height - self.rows * self.drawer_h) / (self.rows + 1)

    @property
    def divider(self) -> float:  # vertical frame thickness, 4 of them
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

    def tab_center(self, drawer_id: str, pull: float = 0.0) -> np.ndarray:
        r, c = self.parse(drawer_id)
        return np.array([self.x_front - pull - self.tab_len / 2, self.center_y(c), self.bottom_z(r) + self.lip_z + self.tab_h / 2])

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
    return {d: {k: np.array(v, float) for k, v in acts.items()} for d, acts in json.loads(Path(path).read_text()).items()}


def save_routine(drawer_id: str, action: str, keys, path: Path = ROUTINES_PATH) -> None:
    k = np.asarray(keys, float)
    if action not in ("open", "close", "pick") or k.ndim != 2 or k.shape[1] != 7 or len(k) < 2:
        raise ValueError(f"{drawer_id} {action}: need >= 2 keyframes of 6 joints + gripper width")
    poses._check(k[:, :6], f"{drawer_id} {action}")
    if np.any(k[:, 6] < 0) or np.any(k[:, 6] > robot.GRIPPER_MAX_WIDTH):
        raise ValueError(f"{drawer_id} {action}: gripper width outside 0..{robot.GRIPPER_MAX_WIDTH}")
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
    arm.set_gripper(float(keys[0, 6]))
    width = keys[0, 6]
    for k in keys:
        if not arm.move_j(k[:6]):
            return False
        if width is None or abs(k[6] - width) > 1e-4:
            arm.set_gripper(float(k[6]))  # returns True when blocked by the tab too; that is the pinch
            width = k[6]
    return True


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
    """Open/close drawers with taught keyframes and keep the arm's travel height above an open drawer.

    Keyframes start and end at "ready". The arm never goes to "park" with the box on the bench: the
    joint move park -> ready swings the forearm through the box's upper rows (sim-checked), so a
    pick in an open drawer replays taught keyframes and trusts the inventory instead of the overhead camera.
    """

    def __init__(self, skills, box: DrawerBox, routines: dict[str, dict[str, np.ndarray]], inventory: Inventory):
        self.skills, self.box, self.routines, self.inventory = skills, box, routines, inventory
        self.open_id: str | None = None
        self._ws = skills.ws

    def available(self) -> list[str]:
        return sorted(d for d, acts in self.routines.items() if {"open", "close"} <= set(acts))

    def pickable(self) -> list[str]:
        return sorted(d for d in self.available() if "pick" in self.routines[d])

    def _clear_height(self) -> None:
        """While a drawer sticks out, travel (and top-down picks) must pass over its walls."""
        if self.open_id is None:
            self.skills.ws = self._ws
            return
        r, _ = self.box.parse(self.open_id)
        from .skills import FINGERTIP_BELOW_TCP

        need = self.box.top_z(r) + OVER_DRAWER_CLEARANCE + FINGERTIP_BELOW_TCP
        self.skills.ws = dataclasses.replace(self._ws, transit_z=max(self._ws.transit_z, need))

    def open(self, drawer_id: str) -> tuple[bool, str]:
        self.box.parse(drawer_id)
        if self.open_id == drawer_id:
            return True, "已经开着"
        if self.open_id is not None:
            return False, f"{self.open_id} 还开着，先关上"
        if self.skills.holding:
            return False, "手里拿着东西，开不了抽屉"
        keys = self.routines.get(drawer_id, {}).get("open")
        if keys is None:
            return False, f"没有示教过 {drawer_id} 的开抽屉动作"
        if not self.skills.go_pose("ready") or not play_keys(self.skills.arm, keys):
            return False, "开抽屉的动作没做完（可能卡住或急停）"
        self.open_id = drawer_id
        self._clear_height()
        return True, ""

    def pick(self, item: str) -> bool:
        """Take ``item`` out of the open drawer with its taught "pick" keyframes (ready -> above ->
        down -> close -> up -> ready). The item has to lie at the taught spot.

        shortcut: fixed spot, no camera; upgrade with a wrist-camera look from above once real
        drawers and items have been photographed.
        """
        if self.open_id is None or self.skills.holding:
            return False
        keys = self.routines.get(self.open_id, {}).get("pick")
        if keys is None or not (self.skills.go_pose("ready") and play_keys(self.skills.arm, keys)):
            return False
        self.skills.holding = self.skills.arm.gripper_width() > 0.003  # fingers stopped on the item
        if self.skills.holding:
            self.inventory.take(self.open_id, item)
        return self.skills.holding

    def close(self, drawer_id: str | None = None) -> tuple[bool, str]:
        drawer_id = drawer_id or self.open_id
        if drawer_id is None:
            return True, "没有开着的抽屉"
        keys = self.routines.get(drawer_id, {}).get("close")
        if keys is None:
            return False, f"没有示教过 {drawer_id} 的关抽屉动作"
        if self.skills.holding:
            return False, "手里拿着东西，关不了抽屉"
        ok = self.skills.go_pose("ready") and play_keys(self.skills.arm, keys)
        if ok:
            self.open_id = None
            self._clear_height()
        return ok, "" if ok else "关抽屉的动作没做完（可能卡住或急停）"


def main(argv=None) -> int:
    from .backend import open_rig

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["list", "add-key", "clear", "run", "put", "take", "where"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--grip", type=float, default=robot.GRIPPER_MAX_WIDTH / 2, help="gripper width for add-key (m)")
    ap.add_argument("--backend", choices=["sim", "real"], default="sim")
    a = ap.parse_args(argv)
    box, inv = DrawerBox(), Inventory()
    if a.action == "list":
        routines = load_routines()
        for d in box.ids():
            acts = routines.get(d, {})
            taught = " ".join(f"{k}:{len(v)}" for k, v in acts.items()) or "-"
            print(f"{d}  keys {taught:16s} items {inv.items.get(d, [])}")
        return 0
    if a.action == "where":
        print(inv.where(" ".join(a.args)) or "not in inventory")
        return 0
    if a.action in ("put", "take"):
        d, item = a.args[0], " ".join(a.args[1:])
        box.parse(d)
        if a.action == "put":
            inv.put(d, item)
            return 0
        return 0 if inv.take(d, item) else 1
    if a.action == "clear":
        d, act = a.args
        data = json.loads(ROUTINES_PATH.read_text()) if ROUTINES_PATH.exists() else {}
        data.get(d, {}).pop(act, None)
        ROUTINES_PATH.write_text(json.dumps(data))
        return 0
    d, act = a.args
    box.parse(d)
    rig = open_rig(a.backend, drawers=True)
    try:
        if a.action == "add-key":
            # Keyframes are appended one at a time; a routine needs 2 before it is saved, so stage in a side file.
            stage = ROUTINES_PATH.with_suffix(".staging.json")
            data = json.loads(stage.read_text()) if stage.exists() else {}
            keys = data.setdefault(d, {}).setdefault(act, [])
            keys.append([*map(float, rig.arm.joint_angles()), a.grip])
            stage.parent.mkdir(parents=True, exist_ok=True)
            stage.write_text(json.dumps(data))
            if len(keys) >= 2:
                save_routine(d, act, keys)
            print(f"{d} {act}: {len(keys)} keyframes")
            return 0
        keys = load_routines().get(d, {}).get(act)
        if keys is None:
            print(f"no keyframes for {d} {act}")
            return 1
        return 0 if play_keys(rig.arm, keys) else 1
    finally:
        rig.close()


if __name__ == "__main__":
    raise SystemExit(main())
