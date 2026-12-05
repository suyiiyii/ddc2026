"""Drawer box: inventory, keyframe storage, and open -> pick -> hand over -> close in MuJoCo."""

import json

import mujoco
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


def test_box_geometry_matches_video_estimate():
    b = DrawerBox()
    assert b.ids()[0] == "r1c1" and len(b.ids()) == 18
    assert abs(b.top_z(6) + b.shelf - b.height) < 1e-9
    assert b.center_y(1) > 0 > b.center_y(3)
    closed = b.handle_center("r1c2")
    assert closed[0] < b.x_front and b.bottom_z(1) + b.drawer_h / 2 < closed[2] < b.top_z(1)
    np.testing.assert_allclose(b.handle_center("r1c2", b.max_pull), closed - [b.max_pull, 0, 0])
    with pytest.raises(ValueError):
        b.parse("r7c1")


class ShortBareHandleTravel(AssertionError):
    """The unmodified handle slipped before reaching the required travel."""


@pytest.mark.xfail(
    strict=True, raises=ShortBareHandleTravel,
    reason="SU-112: the bare r1c1 handle slipped; best final travel was 50.24 mm (required 90–102 mm).",
)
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
            {"tool_calls": [{"id": "bad-close", "type": "function", "function": {"name": "close_drawer", "arguments": '{"drawer":"r1c2"}'}}]},
            {"tool_calls": [{"id": "bad-pick", "type": "function", "function": {"name": "pick", "arguments": '{"target":"螺丝刀"}'}}]},
            {"tool_calls": [{"id": "3", "type": "function", "function": {"name": "pick", "arguments": json.dumps({"target": "红色方块"})}}]},
            {"tool_calls": [{"id": "4", "type": "function", "function": {"name": "place", "arguments": json.dumps({"where": "user"})}}]},
            {"tool_calls": [{"id": "5", "type": "function", "function": {"name": "close_drawer", "arguments": json.dumps({"drawer": DID})}}]},
            {"content": "给你。"},
        ]
    )
    results = []
    wrong_drawer_results = []

    def observe(name, args, result):
        entry = (name, result, float(world.data.qpos[jq]))
        if (name, args) in (("close_drawer", {"drawer": "r1c2"}), ("pick", {"target": "螺丝刀"})):
            wrong_drawer_results.append(entry)
        else:
            results.append(entry)
    agent = Agent(skills, LLM("http://llm.invalid/v1", "k", "m", transport=lambda *a: {"choices": [{"message": next(script)}]}), drawers=ds, max_steps=8)
    agent.on_tool = observe
    assert agent.handle("把红色方块拿给我") == "给你。"

    by = {name: (r, q) for name, r, q in results}
    assert by["drawer_lookup"][0]["found"][0]["drawer"] == DID
    assert [name for name, _, _ in wrong_drawer_results] == ["close_drawer", "pick"]
    assert all(not r["ok"] for _, r, _ in wrong_drawer_results)
    assert by["open_drawer"][0]["ok"], results
    if 0 < by["open_drawer"][1] <= box.max_pull - 0.015:
        raise ShortBareHandleTravel(by["open_drawer"][1])
    assert all(travel > box.max_pull - 0.015 for _, _, travel in wrong_drawer_results)
    assert not agent.run_tool("look", {"query": "红色方块"})["ok"]  # never parks through the drawer box
    assert by["open_drawer"][0]["ok"] and by["open_drawer"][1] > box.max_pull - 0.015, results
    assert by["pick"][0]["ok"], results
    assert by["place"][0]["ok"]
    assert by["close_drawer"][0]["ok"] and by["close_drawer"][1] <= 0.003, results
    assert np.max(np.abs(world.arm.joint_angles() - robot.READY_JOINTS)) <= drawers.READY_TOLERANCE
    assert not inv.where("红色")  # taken out of the inventory
    bz = world.data.body("red_block").xpos
    assert np.hypot(bz[0] - p[0], bz[1] - p[1]) > 0.1  # it left the drawer


@pytest.mark.parametrize("start_pull", [0.10, 0.05])
def test_r1c1_push_closes_without_grasping_the_handle(start_pull):
    box = DrawerBox()
    planner = Planner(box)
    try:
        close = planner.plan_push(DID, start_pull)
    finally:
        planner.world.close()
    assert close.ok, close.reason
    world = SimWorld(SceneConfig(objects=[], drawer_box=box, wrist_camera_geom=True))
    try:
        model, data = world.model, world.data
        slide = model.joint(f"drawer_{DID}").qposadr[0]
        data.qpos[slide] = start_pull
        mujoco.mj_forward(model, data)
        world.settle(0.3)
        assert data.qpos[slide] == pytest.approx(start_pull, abs=0.001)
        fingers = {model.body(f"gripper_link{i}").id for i in (1, 2)}
        panel, handle = (model.geom(f"{DID}_{name}").id for name in ("front", "handle"))
        touched = set()

        def observe():
            for contact in data.contact[:data.ncon]:
                a, b = contact.geom
                if contact.dist <= 0:
                    if model.geom_bodyid[a] in fingers:
                        touched.add(b)
                    if model.geom_bodyid[b] in fingers:
                        touched.add(a)

        world.add_step_hook(observe)
        assert drawers.play_keys(world.arm, close.close_keys.round(5))
        assert abs(data.qpos[slide]) <= drawers.SIM_CLOSED_MAX
        assert panel in touched and handle not in touched
    finally:
        world.close()


def test_failed_gripper_latches_drawer_replay_instead_of_continuing(tmp_path):
    ready = robot.READY_JOINTS

    class Arm:
        halted = False
        joints_sent = []
        gripper_sent = []

        def joint_angles(self):
            return ready

        def move_j(self, joints):
            self.joints_sent.append(joints)
            return True

        def set_gripper(self, width):
            self.gripper_sent.append(width)
            return width != 0

    arm = Arm()
    skill = Skills(arm, None, np.eye(4), ColorDetector(), poses=poses.load(tmp_path / "none.json"))
    keys = np.array([[*ready, .03], [*ready, 0.], [*ready, .03]])
    ds = DrawerSkills(skill, DrawerBox(), {DID: {"open": keys, "close": keys}}, Inventory(tmp_path / "inv.json"))
    assert not ds.open(DID)[0]
    assert ds.faulted and ds.open_id is None
    assert arm.gripper_sent == [.03, 0.] and len(arm.joints_sent) == 2
    assert not ds.open(DID)[0] and not ds.close(DID)[0]
    assert arm.gripper_sent == [.03, 0.] and len(arm.joints_sent) == 2
