"""Drawer box: inventory, keyframe storage, and open -> pick -> hand over -> close in MuJoCo."""

import json

import numpy as np
import pytest

from ddc import drawers, poses, robot
from ddc.agent import LLM, Agent
from ddc.drawers import DrawerBox, DrawerSkills, Inventory
from ddc.perception import ColorDetector
from ddc.sim.drawer_plan import Planner
from ddc.sim.scene import SceneConfig, SimObject
from ddc.sim.world import SimWorld
from ddc.skills import Skills

DID = "r1c1"  # bottom row: the only row where the in-drawer pick is collision-free in sim


def test_inventory_roundtrip(tmp_path):
    inv = Inventory(tmp_path / "inv.json")
    inv.put(DID, "红色方块")
    inv.put("r2c1", "M3 螺丝")
    assert inv.where("红色") == [(DID, "红色方块")]
    assert inv.where("把那个红色方块拿来") == [(DID, "红色方块")]
    assert Inventory(tmp_path / "inv.json").where("螺丝") == [("r2c1", "M3 螺丝")]  # persisted
    assert inv.take(DID, "红色") and not inv.where("红色")
    assert not inv.take(DID, "红色")


def test_save_routine_validates(tmp_path):
    good = [[*robot.READY_JOINTS, 0.03], [*robot.READY_JOINTS, 0.0]]
    drawers.save_routine(DID, "open", good, tmp_path / "d.json")
    assert drawers.load_routines(tmp_path / "d.json")[DID]["open"].shape == (2, 7)
    with pytest.raises(ValueError):
        drawers.save_routine(DID, "open", [[*robot.READY_JOINTS, 0.5]] * 2, tmp_path / "d.json")  # gripper too wide
    with pytest.raises(ValueError):
        drawers.save_routine(DID, "wiggle", good, tmp_path / "d.json")


def test_box_geometry_matches_catalogue():
    b = DrawerBox()
    assert b.ids()[0] == "r1c1" and len(b.ids()) == 18
    assert abs(b.top_z(6) + b.shelf - b.height) < 1e-9  # 6 rows + 7 shelves fill the height
    assert b.center_y(1) > 0 > b.center_y(3)  # column 1 is on the arm's left (+y)
    with pytest.raises(ValueError):
        b.parse("r7c1")


def test_open_pick_hand_over_close_in_sim(tmp_path):
    box = DrawerBox()
    planner = Planner(box)
    res = planner.best(DID)
    pick, why = planner.plan_pick(DID)
    assert res.ok and pick is not None, (res, why)
    routines = {DID: {"open": res.open_keys, "close": res.close_keys, "pick": pick}}

    p = planner.pick_spot[DID].copy()  # where the block must be once the drawer is out ...
    p[0] += box.max_pull  # ... so it starts this much deeper, in the closed drawer
    block = SimObject("red_block", "box", (0.015, 0.015, 0.015), (0.85, 0.15, 0.15, 1), (p[0], p[1]), z=p[2])
    world = SimWorld(SceneConfig(objects=[block], drawer_box=box, wrist_camera_geom=True))
    world.settle(0.5)
    jq = world.model.joint(f"drawer_{DID}").qposadr[0]
    cam = world.cameras["overhead"]
    skills = Skills(world.arm, cam, cam.true_pose(), ColorDetector(), poses=poses.load(tmp_path / "none.json"))
    inv = Inventory(tmp_path / "inv.json")
    inv.put(DID, "红色方块")
    ds = DrawerSkills(skills, box, routines, inv)

    script = iter(
        [
            {"tool_calls": [{"id": "1", "type": "function", "function": {"name": "drawer_lookup", "arguments": json.dumps({"query": "红色方块"})}}]},
            {"tool_calls": [{"id": "2", "type": "function", "function": {"name": "open_drawer", "arguments": json.dumps({"drawer": DID})}}]},
            {"tool_calls": [{"id": "3", "type": "function", "function": {"name": "pick", "arguments": json.dumps({"query": "红色方块"})}}]},
            {"tool_calls": [{"id": "4", "type": "function", "function": {"name": "hand_over", "arguments": "{}"}}]},
            {"tool_calls": [{"id": "5", "type": "function", "function": {"name": "close_drawer", "arguments": json.dumps({"drawer": DID})}}]},
            {"content": "给你。"},
        ]
    )
    results = []
    agent = Agent(skills, LLM("http://llm.invalid/v1", "k", "m", transport=lambda *a: {"choices": [{"message": next(script)}]}), drawers=ds, max_steps=8)
    agent.on_tool = lambda name, args, result: results.append((name, result, float(world.data.qpos[jq])))
    assert agent.handle("把红色方块拿给我") == "给你。"

    by = {name: (r, q) for name, r, q in results}
    assert by["drawer_lookup"][0]["found"][0]["drawer"] == DID
    assert by["open_drawer"][0]["ok"] and by["open_drawer"][1] > box.max_pull - 0.015, results
    assert by["pick"][0]["ok"], results
    assert by["hand_over"][0]["ok"]
    assert by["close_drawer"][0]["ok"] and by["close_drawer"][1] < 0.01, results
    assert not inv.where("红色")  # taken out of the inventory
    bz = world.data.body("red_block").xpos
    assert np.hypot(bz[0] - p[0], bz[1] - p[1]) > 0.1  # it left the drawer
