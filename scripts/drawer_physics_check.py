"""Physics check (sim) of open -> pick -> hand over -> close for rows 1-2 at the default DrawerBox placement: uv run python scripts/drawer_physics_check.py"""
# physics check of open -> pick -> close for each bottom drawer at the default placement
import tempfile

import numpy as np
from pathlib import Path
from ddc import poses
from ddc.drawers import DrawerBox, DrawerSkills, Inventory
from ddc.perception import ColorDetector
from ddc.sim.drawer_plan import Planner
from ddc.sim.scene import SceneConfig, SimObject
from ddc.sim.world import SimWorld
from ddc.skills import Skills
box = DrawerBox(); pl = Planner(box)
for D in ("r1c1", "r1c2", "r1c3", "r2c1", "r2c2", "r2c3"):
    res = pl.best(D); pick, why = pl.plan_pick(D)
    objs = []
    if pick is not None:
        p = pl.pick_spot[D].copy(); p[0] += box.max_pull
        objs = [SimObject("red_block", "box", (0.015,)*3, (0.85,0.15,0.15,1), (p[0], p[1]), z=p[2])]
    w = SimWorld(SceneConfig(objects=objs, drawer_box=box, wrist_camera_geom=True)); w.settle(0.3)
    jq = w.model.joint(f"drawer_{D}").qposadr[0]
    sk = Skills(w.arm, w.cameras["overhead"], np.eye(4), ColorDetector(), poses=poses.load(Path("/nonexistent.json")))
    r = {D: {"open": res.open_keys, "close": res.close_keys}}
    if pick is not None: r[D]["pick"] = pick
    inv = Inventory(Path(tempfile.gettempdir()) / f"ddc-inv-{D}.json"); inv.items = {}; inv.put(D, "红色方块")
    ds = DrawerSkills(sk, box, r, inv)
    o = ds.open(D); pulled = w.data.qpos[jq]
    pk = ds.pick("红色方块") if pick is not None else None
    if pk: sk.go_pose("hand_over"); w.arm.set_gripper(0.05); sk.holding = False
    c = ds.close(D); closed = w.data.qpos[jq]
    print(f"{D}: pinch pitch {res.pitch} yaw {res.yaw}; open {o[0]} pulled {pulled*100:.1f} cm; pick {pk}; close {c[0]} left {closed*1000:.1f} mm" + ("" if pick is not None else f"; no pick plan: {why}"), flush=True)
