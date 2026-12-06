"""The mid-level tools (get_state, move_tcp / nudge, set_gripper, go_pose / save_pose, height_at / grasp_options) on the sim."""

import json
import time

import numpy as np
import pytest

from ddc import robot
from tests.test_agent import Script, call, make_agent, old_reach, tool_results  # noqa: F401 - make_agent is a fixture
from tests.test_ros_arm import fake_ros_modules  # noqa: F401 - a fixture

from ddc.interfaces import CameraIntrinsics, RGBDFrame


class FlatTable:
    """A camera 0.8 m straight over (0.3, 0) seeing a bare table (fake-ROS tests: the floor needs a depth view)."""

    name = "overhead"
    T = np.array([[1.0, 0, 0, 0.3], [0, -1.0, 0, 0], [0, 0, -1.0, 0.8], [0, 0, 0, 1]])
    k = CameraIntrinsics(320, 240, 250.0, 250.0, 160.0, 120.0)

    def intrinsics(self):
        return self.k

    def read(self):
        return RGBDFrame(np.zeros((240, 320, 3), np.uint8), np.full((240, 320), 0.8, np.float32), self.k, 0.0)


def test_get_state_reports_the_pose_and_gripper(world, make_agent):
    agent = make_agent(Script())
    st = agent.run_tool("get_state", {})
    assert st["ok"] and st["holding"] is False and st["arm_status"] == "NORMAL" and st["taken_over"] is None
    tcp = agent.skills.tcp_pose()[:3, 3]
    np.testing.assert_allclose(st["tcp_m"], tcp, atol=1e-3)
    assert abs(st["tcp_m"][2] - st["fingertip_m"][2] - (robot.FINGERTIP_Z - robot.T_FLANGE_TCP[2, 3])) < 2e-3 or not st["pointing_down"]
    assert st["gripper_width_cm"] is not None
    agent.skills.go_pose("ready")
    assert agent.run_tool("get_state", {})["pose"] == "ready"


def test_height_at_reads_the_camera_now_and_names_what_a_look_found(world, make_agent):
    agent = make_agent(Script())
    block = world.object_pose("red_block")[:3, 3]
    before = agent.run_tool("height_at", {"x": block[0], "y": block[1]})  # no look yet: the depth alone
    assert before["ok"] and before["top_m"] > 0.03 and before["what"] == "桌上的东西"
    agent.run_tool("look", {})
    on = agent.run_tool("height_at", {"x": block[0], "y": block[1]})
    assert on["ok"] and on["top_m"] > 0.02 and "red" in on["what"]
    off = agent.run_tool("height_at", {"x": 0.2, "y": -0.3})
    assert off == {"ok": True, "top_m": 0.0, "what": "桌面"}


def test_grasp_options_lists_the_planners_grips(make_agent):
    agent = make_agent(Script())
    agent.run_tool("look", {})
    res = agent.run_tool("grasp_options", {"target": "A"})
    assert res["ok"] and res["id"] == "A" and 1 <= len(res["options"]) <= 5
    o = res["options"][0]
    assert 0 < o["width_cm"] <= o["open_cm"] <= robot.GRIPPER_MAX_WIDTH * 100 and len(o["grip_m"]) == 3
    assert agent.run_tool("grasp_options", {"target": "Z"})["error"].startswith("不认识编号")


def ready_and_looked(agent):
    agent.run_tool("look", {})
    assert agent.skills.go_pose("ready")
    return agent.skills.tcp_pose()[:3, 3]


def test_nudge_moves_and_the_utterance_does_not_park(world, make_agent):
    s = Script({"tool_calls": [call("nudge", dy=0.03)]}, {"content": "好了。"})
    agent = make_agent(s)
    here = ready_and_looked(agent)
    assert agent.handle("把夹爪往左挪 3 厘米") == "好了。"
    (res,) = tool_results(s)
    assert res["ok"], res
    np.testing.assert_allclose(agent.skills.tcp_pose()[:3, 3], here + [0, 0.03, 0], atol=0.005)


def test_move_limits_and_the_obstacle_floor(world, make_agent):
    agent = make_agent(Script())
    here = ready_and_looked(agent)
    assert "10 厘米" in agent.run_tool("nudge", {"dx": 0.08, "dy": 0.08})["error"]
    assert "45 度" in agent.run_tool("nudge", {"dyaw": 50})["error"]
    block = world.object_pose("red_block")[:3, 3]
    assert agent.skills.move_tcp((block[0], block[1], 0.12), agent.skills._yaw())
    res = agent.run_tool("nudge", {"dz": -0.08})  # fingertips 2 cm over the table, into the 4 cm block
    assert not res["ok"] and "太低" in res["error"]  # the block, or its shadow (bounded by what the camera saw over it)
    assert agent.skills.go_pose("ready")
    assert agent.run_tool("nudge", {"dz": -0.09})["ok"]  # fingertips 4 cm over the bare table
    far = agent.run_tool("move_tcp", {"x": here[0], "y": here[1], "z": 0.035})  # then 1.5 cm
    assert not far["ok"] and "桌面" in far["error"]
    np.testing.assert_allclose(agent.skills.tcp_pose()[:3, 3], here - [0, 0, 0.09], atol=0.003)  # the refused one did not move
    agent.skills.go_pose("park")
    assert "偏离竖直" in agent.run_tool("nudge", {"dx": 0.01})["error"]


def test_move_outside_the_workspace_says_why(make_agent):
    agent = make_agent(Script())
    here = ready_and_looked(agent)
    assert agent.run_tool("nudge", {"dx": -0.06})["ok"]
    res = agent.run_tool("move_tcp", {"x": 0.12, "y": here[1], "z": here[2]})  # r 0.12 < 0.15
    assert not res["ok"] and res["arm_status"] == "NO_SOLUTION" and res["error"]


def test_set_gripper_reports_the_measured_opening(make_agent):
    agent = make_agent(Script())
    res = agent.run_tool("set_gripper", {"width_m": 0.05})
    assert res["ok"] and abs(res["width_cm"] - 5.0) < 0.5
    assert "0 到 9.8" in agent.run_tool("set_gripper", {"width_m": 0.2})["error"]
    assert "正数" in agent.run_tool("set_gripper", {"width_m": 0.02, "force_n": -1})["error"]
    agent.skills.holding, agent.world.held = True, "A"  # as after a pick: opening would drop it
    assert "place" in agent.run_tool("set_gripper", {"width_m": 0.09})["error"]


def test_on_the_fake_ros_arm_refusals_carry_the_arms_reason():
    from ddc.agent import LLM, Agent
    from ddc.skills import Skills
    from tests.test_ros_arm import make

    arm, state, ros = make(take_over=False)
    skills = Skills(arm, FlatTable(), FlatTable.T, None, poses={"ready": robot.READY_JOINTS, "park": np.zeros(6)})
    agent = Agent(skills, LLM("http://llm.invalid/v1", "k", "m", transport=Script()))
    assert agent.run_tool("get_state", {})["taken_over"] is False
    res = agent.run_tool("nudge", {"dz": 0.02})
    assert not res["ok"] and res["arm_status"] == "NOT_TAKEN_OVER" and "take_over" in res["detail"]
    arm.take_over()
    z = skills.tcp_pose()[2, 3]
    assert agent.run_tool("nudge", {"dz": 0.02})["ok"] and abs(skills.tcp_pose()[2, 3] - z - 0.02) < 0.003
    state.object_w = 0.03
    res = agent.run_tool("set_gripper", {"width_m": 0.0, "force_n": 5})
    assert res == {"ok": True, "width_cm": 3.0, "holding": True} and state.force == 1.5  # stopped on the object; force clamped
    assert agent.run_tool("get_state", {})["holding"] and "set_gripper 张开" in agent.run_tool("pick", {"target": "A"})["error"]
    res = agent.run_tool("set_gripper", {"width_m": 0.08})  # not a picked object: opening is its way out, and clears it
    assert res["ok"] and not agent.run_tool("get_state", {})["holding"]
    assert agent.run_tool("get_state", {})["taken_over"] is True


def test_go_pose_lists_the_poses_and_save_pose_writes_the_file(world, make_agent, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    go = {"id": "c1", "type": "function", "function": {"name": "go_pose", "arguments": json.dumps({"name": "ready"})}}
    s = Script({"tool_calls": [go]}, {"content": "到了。"})
    agent = make_agent(s)
    agent.handle("回到 ready")
    (desc,) = [t["function"]["description"] for t in s.requests[0]["tools"] if t["function"]["name"] == "go_pose"]
    assert "现有位姿：" in desc and "ready" in desc and "park" in desc
    assert tool_results(s) == [{"ok": True, "pose": "ready"}]
    assert agent.run_tool("get_state", {})["pose"] == "ready"  # not parked after the utterance
    assert "没有叫 nowhere" in agent.run_tool("go_pose", {"name": "nowhere"})["error"]
    for name in ("park", "hand_over"):
        assert "不能覆盖" in agent.run_tool("save_pose", {"name": name})["error"]
    assert "1 到 32" in agent.run_tool("save_pose", {"name": "x" * 33})["error"]
    agent.run_tool("look", {})  # parks the arm out of the overhead camera's view
    assert agent.run_tool("go_pose", {"name": "ready"})["ok"] and agent.run_tool("nudge", {"dy": 0.04})["ok"]
    res = agent.run_tool("save_pose", {"name": "看板子"})
    assert res == {"ok": True, "pose": "看板子", "file": "calib/poses.json", "overwrote": False}
    saved = json.loads((tmp_path / "calib/poses.json").read_text())["看板子"]
    np.testing.assert_allclose(saved, world.arm.joint_angles(), atol=1e-4)
    assert agent.run_tool("go_pose", {"name": "park"})["ok"] and agent.run_tool("go_pose", {"name": "看板子"})["ok"]
    assert agent.run_tool("get_state", {})["pose"] == "看板子"


def test_tool_sets_by_mode(make_agent):
    from ddc.agent import TOOLS, READONLY_TOOL_NAMES, DRAWER_TOOL_NAMES

    names = [t[0] for t in TOOLS]
    assert names[9:] == ["get_state", "height_at", "grasp_options", "move_tcp", "nudge", "push", "slide", "pull", "set_gripper", "go_pose", "save_pose", "dry_run"]
    assert READONLY_TOOL_NAMES == {"look", "recall", "view", "history", "get_state", "height_at", "grasp_options"}
    assert not DRAWER_TOOL_NAMES & set(names[9:])  # drawer mode stays on its taught moves
    agent = make_agent(Script(), readonly=True)
    for name, args in [("move_tcp", {"x": 0.3, "y": 0, "z": 0.1}), ("nudge", {"dz": 0.01}), ("set_gripper", {"width_m": 0.05}),
                       ("go_pose", {"name": "ready"}), ("save_pose", {"name": "x"}), ("pull", {"distance_m": 0.01})]:
        assert agent.run_tool(name, args) == {"ok": False, "error": "只读模式：机械臂不能动"}


def test_queries_and_the_gripper_leave_the_arm_where_it_is(world, make_agent):
    s = Script({"tool_calls": [call("get_state"), call("set_gripper", "c2", width_m=0.05)]}, {"content": "好了。"})
    agent = make_agent(s)
    here = ready_and_looked(agent)
    agent.handle("张开夹爪到 5 厘米")
    np.testing.assert_allclose(agent.skills.tcp_pose()[:3, 3], here, atol=0.003)  # not parked


def test_tool_angles_round_trip():
    from ddc.geometry import top_down_rotation
    from ddc.skills import tool_angles, tool_rotation

    for a in [(0.3, 0.0, 0.0), (1.2, 0.4, -0.3), (-2.5, -0.5, 0.2)]:
        np.testing.assert_allclose(tool_angles(tool_rotation(*a)), a, atol=1e-9)
    np.testing.assert_allclose(tool_rotation(0.7), top_down_rotation(0.7))


def test_tilt_and_roll_within_30_degrees(world, make_agent):
    agent = make_agent(Script())
    here = ready_and_looked(agent)
    assert "30 度" in agent.run_tool("nudge", {"tilt": 25, "roll": 25})["error"]  # 35 deg off vertical together
    res = agent.run_tool("nudge", {"dz": 0.01, "tilt": 20})
    assert res["ok"], res
    st = agent.run_tool("get_state", {})
    assert abs(st["tilt_deg"] - 20) < 1.5 and abs(st["roll_deg"]) < 1.5 and not st["pointing_down"]
    np.testing.assert_allclose(st["tcp_m"], here + [0, 0, 0.01], atol=0.005)
    assert agent.run_tool("nudge", {"roll": -15})["ok"]  # tilt kept, roll added: 25 deg off vertical
    assert agent.run_tool("move_tcp", {"x": here[0], "y": here[1], "z": here[2], "tilt": 0, "roll": 0})["ok"]
    assert agent.run_tool("get_state", {})["pointing_down"]


def test_the_floor_counts_the_lower_tilted_fingertip(world, make_agent):
    agent = make_agent(Script())
    ready_and_looked(agent)
    assert agent.run_tool("set_gripper", {"width_m": robot.GRIPPER_MAX_WIDTH})["ok"]
    assert agent.run_tool("nudge", {"dz": -0.05})["ok"]
    tip = agent.run_tool("get_state", {})["fingertip_m"][2]
    down = agent.run_tool("nudge", {"dz": 0.022 - tip})  # fingertips 2.2 cm over the bare table: fine upright
    assert down["ok"], down
    res = agent.run_tool("nudge", {"tilt": 25})  # a finger 4.9 cm out drops ~2 cm: under the floor
    assert not res["ok"] and "桌面" in res["error"]


def beside_the_block(agent):
    """Fingers closed, TCP 10 cm up at (0.355, 0.10): past the red block (x 0.28-0.32) on the camera's side (its shadow
    lies on the base side)."""
    ready_and_looked(agent)
    assert agent.run_tool("set_gripper", {"width_m": 0.0})["ok"]
    for args in ({"dy": 0.10}, {"dx": 0.05}):
        assert agent.run_tool("nudge", args)["ok"], args
    res = agent.run_tool("move_tcp", {"x": 0.355, "y": 0.10, "z": 0.10})
    assert res["ok"], res


def test_push_moves_the_object(world, make_agent):
    agent = make_agent(Script())
    beside_the_block(agent)
    long = agent.run_tool("push", {"target": "B", "direction_deg": 180, "distance_m": 0.15})  # past 10 cm: advice (T14)
    assert long["can_override"] and long["rule"] == "step" and "10 厘米" in long["risk"]
    block = world.object_pose("red_block")[:3, 3].copy()
    far = agent.run_tool("push", {"target": "B", "direction_deg": 180, "distance_m": 0.06, "height_m": 0.01})
    assert "看不见" in far["error"]  # past the block: its shadow from the camera, never seen, bounded at ~1.5 cm
    res = agent.run_tool("push", {"target": "B", "direction_deg": 180, "distance_m": 0.045, "height_m": 0.01})
    assert res["ok"] and res["id"] == "B", res
    moved = world.object_pose("red_block")[:3, 3] - block
    assert -0.045 < moved[0] < -0.01 and abs(moved[1]) < 0.015, moved


def test_push_refuses_to_run_into_another_object(world, make_agent):
    agent = make_agent(Script())
    beside_the_block(agent)
    # Pushing the yellow block (0.20, 0.20) is not what is in the way: the red one is.
    res = agent.run_tool("push", {"target": "D", "direction_deg": 180, "distance_m": 0.06, "height_m": 0.01})
    assert not res["ok"] and "太低" in res["error"] and "red" in res["error"], res
    assert robot.TABLE_PLANE is not None  # the look measured the table: the fingertip floor is 0.5 mm over it
    assert "不能低于" in agent.run_tool("pull", {"distance_m": 0.03, "height_m": 0.0002})["error"]
    assert agent.run_tool("pull", {"distance_m": 0.03})["ok"]  # toward the base at the same height (10 cm)


def test_dry_run_checks_like_the_real_call_without_moving(world, make_agent):
    agent = make_agent(Script())
    here = ready_and_looked(agent)
    q = world.arm.joint_angles()
    dry = lambda tool, **args: agent.run_tool("dry_run", {"tool": tool, "args": args})
    assert dry("nudge", dy=0.03) == {"ok": True, "dry_run": True, "tcp_m": [round(float(v), 3) for v in here + [0, 0.03, 0]]}
    assert dry("nudge", dx=0.08, dy=0.08) == agent.run_tool("nudge", {"dx": 0.08, "dy": 0.08})  # same refusal
    assert dry("nudge", dz=-0.07)["ok"] and dry("nudge", tilt=40)["error"] == agent.run_tool("nudge", {"tilt": 40})["error"]
    assert dry("go_pose", name="park")["ok"] and "没有叫" in dry("go_pose", name="x")["error"]
    assert "碰不到 B" in dry("push", target="B", direction_deg=0, distance_m=0.03)["error"]  # from ready: over it
    assert dry("pick", target="B")["ok"] and "手里没有东西" in dry("place", where="user")["error"]
    assert "只能检查" in dry("set_gripper", width_m=0.0)["error"]
    np.testing.assert_allclose(world.arm.joint_angles(), q, atol=1e-3)  # nothing moved
    assert agent.run_tool("nudge", {"dx": -0.06})["ok"]
    assert "工作范围" in dry("move_tcp", x=0.13, y=0.0, z=here[2])["error"]  # r 0.13 < 0.15
    assert agent.skills.go_pose("ready")
    assert agent.run_tool("pick", {"target": "B"})["ok"]
    assert dry("place", where="user")["ok"] and dry("pick", target="A")["error"].startswith("手里已经")


def test_dry_run_on_the_fake_ros_arm_checks_its_safety_box():
    from ddc.agent import LLM, Agent
    from ddc.skills import Skills
    from tests.test_ros_arm import make

    arm, state, ros = make()
    skills = Skills(arm, FlatTable(), FlatTable.T, None, poses={"ready": robot.READY_JOINTS, "park": np.zeros(6)})
    agent = Agent(skills, LLM("http://llm.invalid/v1", "k", "m", transport=Script()))
    assert agent.run_tool("dry_run", {"tool": "nudge", "args": {"dz": 0.03}})["ok"]
    lo, hi = arm.box
    arm.box = (lo, np.array([hi[0], hi[1], arm.flange_pose()[2, 3] + 0.02]))  # a ceiling 2 cm over the flange
    res = agent.run_tool("dry_run", {"tool": "nudge", "args": {"dz": 0.03}})
    assert res["error"] == "会出安全区" and "outside the box" in res["detail"]
    assert ros.sent == []  # nothing was commanded


def test_the_height_map_floor_skip_and_unseen_cells(world, make_agent):
    agent = make_agent(Script())
    agent.run_tool("look", {})
    hm, block = agent._heights(), agent.world.get("B").position
    near = lambda xy, **kw: agent._top_in(hm, hm.disc(xy, 0.01), xy, **kw)
    assert near(block[:2])[0] == pytest.approx(0.04, abs=0.004) and near(block[:2])[1].startswith("B")
    assert near(block[:2], skip="B") == (0.0, None)  # pushing it: its own cells do not count
    hm.height.ravel()[hm.disc(block[:2] + [0.0, 0.08], 0.012)] = np.nan  # never seen there...
    assert near(block[:2] + [0.0, 0.08])[0] is None
    agent._free[:] = np.nan  # ...and no view saw through: unknown, refused
    assert near(block[:2] + [0.0, 0.08])[0] is None


def test_shadows_are_bounded_by_what_the_camera_saw_through(world, make_agent):
    agent = make_agent(Script())
    agent.run_tool("look", {})
    hm = agent._hmap
    flat = np.flatnonzero(hm.height.ravel() == hm.height.ravel())  # seen cells
    xy = np.array([[0.25, -0.30]])  # bare table in plain view: seen through from 5 mm up
    frame, T = agent.skills.overhead.read(), agent.skills._T_overhead()
    assert agent._see_through(xy, frame, T)[0] == pytest.approx(0.005) and len(flat)


def test_low_or_holding_only_straight_up(world, make_agent):
    agent = make_agent(Script())
    here = ready_and_looked(agent)
    assert agent.skills.move_tcp((here[0], here[1], 0.035), agent.skills._yaw(), line=True)  # fingertips 1.5 cm over the table
    assert "竖直往上" in agent.run_tool("nudge", {"dx": 0.02})["error"]
    assert "竖直往上" in agent.run_tool("nudge", {"dz": -0.005})["error"]
    assert agent.run_tool("set_gripper", {"width_m": 0.0})["ok"]  # closing is fine; opening low is not
    assert "先往上抬" in agent.run_tool("set_gripper", {"width_m": 0.09})["error"]
    assert agent.run_tool("nudge", {"dz": 0.03})["ok"] and agent.run_tool("nudge", {"dx": 0.02})["ok"]
    agent.skills.holding = True  # as after a pick
    assert "拿着东西" in agent.run_tool("nudge", {"dz": -0.01})["error"]
    assert "拿着东西" in agent.run_tool("nudge", {"tilt": 20})["error"]  # a tilt lowers one fingertip
    assert agent.run_tool("nudge", {"dz": 0.01})["ok"]
    assert "扫描位" in agent.run_tool("go_pose", {"name": "scan"})["error"]


def test_bad_arguments_and_arm_reasons_are_chinese(make_agent):
    from ddc.agent import ARM_STATUS_ZH

    agent = make_agent(Script())
    assert agent.run_tool("nudge", {"bogus": 1})["error"].startswith("参数不对")
    assert all(k in ARM_STATUS_ZH for k in ("SEED_TOO_FAR", "OUTSIDE_SAFETY_BOX", "NOT_TAKEN_OVER", "TRACKING_ERROR"))


def test_save_pose_refuses_low_poses_and_keeps_sim_poses_in_memory(world, make_agent, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    agent = old_reach(make_agent(Script(), poses_file=None))  # transit 0.14: ready less 3 cm is under it
    here = ready_and_looked(agent)
    assert "过渡高度" in (agent.run_tool("nudge", {"dz": -0.03}) and agent.run_tool("save_pose", {"name": "low"}))["error"]
    assert agent.run_tool("nudge", {"dz": 0.05})["ok"]
    assert agent.run_tool("save_pose", {"name": "high"}) == {"ok": True, "pose": "high", "file": None, "overwrote": False}
    assert "high" in agent.skills.poses and not (tmp_path / "calib").exists()


def test_push_that_would_miss_the_object_is_refused(world, make_agent):
    agent = make_agent(Script())
    beside_the_block(agent)
    over = agent.run_tool("push", {"target": "B", "direction_deg": 180, "distance_m": 0.06, "height_m": 0.05})  # over its 4 cm top
    assert not over["ok"] and "碰不到 B" in over["error"], over
    aside = agent.run_tool("push", {"target": "B", "direction_deg": 90, "distance_m": 0.06, "height_m": 0.01})  # beside it, not at it
    assert not aside["ok"] and "碰不到 B" in aside["error"], aside


def low_over_the_table(agent):
    here = ready_and_looked(agent)
    assert agent.skills.move_tcp((here[0], here[1], 0.035), agent.skills._yaw(), line=True)  # fingertips 1.5 cm over the table
    return agent.skills.tcp_pose()[:3, 3]


def test_a_lift_from_under_the_floor_is_any_straight_up_move(world, make_agent):
    """真机 12-06: low by an occluded cell, move_tcp z=0.14 / nudge dz=0.06 sent tilt=0 roll=0 (the gripper was at tilt -5.9,
    roll 4.6) and were refused with 「只能先竖直往上抬」 ~20 times: the text must say what was not straight up and how to lift."""
    agent = make_agent(Script())
    here = low_over_the_table(agent)
    st = agent.run_tool("get_state", {})
    # Rounded xy (mm) and angles (0.1 deg) as get_state gives them: a lift, done exactly straight up.
    res = agent.run_tool("move_tcp", {"x": st["tcp_m"][0] + 0.0015, "y": st["tcp_m"][1] - 0.001, "z": here[2] + 0.05,
                                      "yaw": st["yaw_deg"], "tilt": st["tilt_deg"], "roll": st["roll_deg"]})
    assert res["ok"], res
    np.testing.assert_allclose(agent.skills.tcp_pose()[:3, 3], here + [0, 0, 0.05], atol=0.003)
    here = low_over_the_table(agent)
    err = agent.run_tool("nudge", {"dz": 0.06, "tilt": 10, "roll": 0})["error"]
    assert "竖直往上" in err and "tilt 从" in err and "改成 10.0 度" in err and "nudge dz=" in err and "都不填" in err
    assert "水平移 2.0 厘米" in agent.run_tool("move_tcp", {"x": here[0] + 0.02, "y": here[1], "z": here[2] + 0.05})["error"]
    assert agent.run_tool("nudge", {"dz": 0.06})["ok"]  # what the refusal says to do works


def test_the_same_refusal_twice_in_a_row_says_so_and_what_to_do(world, make_agent):
    s = Script({"tool_calls": [call("dry_run", "c1", tool="nudge", args={"dz": 0.06, "tilt": 10})]},
               {"tool_calls": [call("get_state", "c2")]},  # a query in between does not reset it
               {"tool_calls": [call("nudge", "c3", dz=0.06, tilt=10)]},
               {"tool_calls": [call("nudge", "c4", dz=0.06)]},
               {"tool_calls": [call("nudge", "c5", dz=0.06, tilt=10)]}, {"content": "好了。"})
    agent = make_agent(s)
    low_over_the_table(agent)
    agent.handle("抬起来")
    first, _, second, lifted, after = tool_results(s)
    assert "repeated" not in first and second["repeated"].startswith("同样的原因已经连续 2 次被拒")
    assert "nudge dz=" in second["repeated"] and lifted["ok"] and "repeated" not in after  # the move reset it


def test_closing_on_nothing_is_not_holding_and_no_state_traps_the_gripper():
    """真机 12-06 run 20261206-193820: set_gripper 2 cm with nothing in the hand read 2.4 cm (RosArm returns within 4 mm of
    the target while still closing) -> holding; then opening, place and pick all refused for 348 s."""
    from ddc.agent import LLM, Agent
    from ddc.skills import Skills
    from tests.test_ros_arm import FakeRos, FakeState, make

    class Settling(FakeState):  # closing on nothing: 4 mm short at the command, then settles onto the target
        t0 = target = None

        def status(self):
            if self.target is not None:
                self.width = self.target + 0.004 * np.exp(-(time.monotonic() - self.t0) / 0.3)
            return super().status()

    state = Settling()
    ros = FakeRos(state)
    publish = ros._publish

    def gripper(msg):
        was = state.width
        publish(msg)
        if msg.name == ["gripper"]:
            closing = msg.position[0] < was
            state.t0, state.target = (time.monotonic(), msg.position[0]) if closing else (None, None)

    ros._publish = gripper
    arm, _, _ = make(state, ros)
    skills = Skills(arm, FlatTable(), FlatTable.T, None, poses={"ready": robot.READY_JOINTS, "park": np.zeros(6)})
    agent = Agent(skills, LLM("http://llm.invalid/v1", "k", "m", transport=Script()))
    res = agent.run_tool("set_gripper", {"width_m": 0.02})
    assert res["ok"] and "holding" not in res and not agent.run_tool("get_state", {})["holding"], res
    stuck = lambda: setattr(skills, "holding", True) or setattr(skills, "_held_w", 0.024)  # the state that trapped it
    stuck()
    assert "set_gripper 张开" in agent.run_tool("pick", {"target": "A"})["error"]
    res = agent.run_tool("place", {"where": "桌上"})  # nothing the world holds: place just opens
    assert res["ok"] and "原地张开" in res["note"] and not agent.run_tool("get_state", {})["holding"]
    stuck()
    assert agent.run_tool("set_gripper", {"width_m": 0.08})["ok"] and not skills.holding  # an open that completes clears it
    stuck()
    assert agent.run_tool("set_gripper", {"width_m": 0.0})["ok"] and not skills.holding  # so does a close that gets there
