"""The mid-level tools (get_state, move_tcp / nudge, set_gripper, go_pose / save_pose, height_at / grasp_options) on the sim."""

import json

import numpy as np
import pytest

from ddc import robot
from tests.test_agent import Script, call, make_agent, tool_results  # noqa: F401 - make_agent is a fixture
from tests.test_ros_arm import fake_ros_modules  # noqa: F401 - a fixture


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


def test_height_at_needs_a_look_then_reads_the_tops(world, make_agent):
    agent = make_agent(Script())
    assert "先 look" in agent.run_tool("height_at", {"x": 0.3, "y": 0.0})["error"]
    agent.run_tool("look", {})
    block = world.object_pose("red_block")[:3, 3]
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
    assert "先 look" in agent.run_tool("nudge", {"dz": -0.01})["error"]
    here = ready_and_looked(agent)
    assert "10 厘米" in agent.run_tool("nudge", {"dx": 0.08, "dy": 0.08})["error"]
    assert "45 度" in agent.run_tool("nudge", {"dyaw": 50})["error"]
    block = world.object_pose("red_block")[:3, 3]
    assert agent.skills.move_tcp((block[0], block[1], 0.12), agent.skills._yaw())
    res = agent.run_tool("nudge", {"dz": -0.08})  # fingertips 2 cm over the table, into the 4 cm block
    assert not res["ok"] and "太低" in res["error"] and "red" in res["error"]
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
    agent.skills.holding = True  # as after a pick: opening would drop it
    assert "place" in agent.run_tool("set_gripper", {"width_m": 0.09})["error"]


def test_on_the_fake_ros_arm_refusals_carry_the_arms_reason():
    from ddc.agent import LLM, Agent
    from ddc.skills import Skills
    from tests.test_ros_arm import make

    arm, state, ros = make(take_over=False)
    skills = Skills(arm, None, np.eye(4), None, poses={"ready": robot.READY_JOINTS, "park": np.zeros(6)})
    agent = Agent(skills, LLM("http://llm.invalid/v1", "k", "m", transport=Script()))
    agent._full_look = True  # an empty table was looked at
    assert agent.run_tool("get_state", {})["taken_over"] is False
    res = agent.run_tool("nudge", {"dz": 0.02})
    assert not res["ok"] and res["arm_status"] == "NOT_TAKEN_OVER" and "take_over" in res["detail"]
    arm.take_over()
    z = skills.tcp_pose()[2, 3]
    assert agent.run_tool("nudge", {"dz": 0.02})["ok"] and abs(skills.tcp_pose()[2, 3] - z - 0.02) < 0.003
    state.object_w = 0.03
    res = agent.run_tool("set_gripper", {"width_m": 0.0, "force_n": 5})
    assert res == {"ok": True, "width_cm": 3.0} and state.force == 1.5  # stopped on the object; force clamped by RosArm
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
    assert "不能是" in agent.run_tool("save_pose", {"name": "park"})["error"]
    assert agent.run_tool("nudge", {"dy": 0.04})["error"]  # no look yet: refused, still at ready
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
    assert names[7:] == ["get_state", "height_at", "grasp_options", "move_tcp", "nudge", "push", "slide", "pull", "set_gripper", "go_pose", "save_pose", "dry_run"]
    assert READONLY_TOOL_NAMES == {"look", "recall", "get_state", "height_at", "grasp_options"}
    assert not DRAWER_TOOL_NAMES & set(names[7:])  # drawer mode stays on its taught moves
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


def test_push_moves_the_object_and_keeps_off_the_others(world, make_agent):
    agent = make_agent(Script())
    ready_and_looked(agent)
    assert agent.run_tool("set_gripper", {"width_m": 0.0})["ok"]
    assert "要在 0 到" in agent.run_tool("push", {"target": "B", "direction_deg": 0, "distance_m": 0.15})["error"]
    assert agent.run_tool("nudge", {"dy": 0.10})["ok"] and agent.run_tool("move_tcp", {"x": 0.245, "y": 0.10, "z": 0.10})["ok"]  # beside the block (x 0.28-0.32), on the base side
    block = world.object_pose("red_block")[:3, 3].copy()
    # Straight down onto the block is refused even when it is the target: only the line along the table leaves it out.
    assert "太低" in agent.run_tool("nudge", {"dx": 0.055, "dz": -0.07})["error"]
    res = agent.run_tool("push", {"target": "B", "direction_deg": 0, "distance_m": 0.06, "height_m": 0.01})
    assert res["ok"] and res["id"] == "B", res
    moved = world.object_pose("red_block")[:3, 3] - block
    assert 0.015 < moved[0] < 0.05 and abs(moved[1]) < 0.015, moved
    assert "先 look" in agent.run_tool("nudge", {"dz": 0.01})["error"]  # it moved: the old look is stale


def test_push_refuses_to_run_into_another_object(world, make_agent):
    agent = make_agent(Script())
    ready_and_looked(agent)
    assert agent.run_tool("nudge", {"dy": 0.10})["ok"] and agent.run_tool("move_tcp", {"x": 0.245, "y": 0.10, "z": 0.10})["ok"]
    # Pushing the yellow block (0.20, 0.20) is not what is in the way: the red one is, 2 cm under the floor at 1 cm high.
    res = agent.run_tool("push", {"target": "D", "direction_deg": 0, "distance_m": 0.06, "height_m": 0.01})
    assert not res["ok"] and "太低" in res["error"] and "red" in res["error"], res
    res = agent.run_tool("pull", {"distance_m": 0.03, "height_m": 0.002})
    assert "不能低于" in res["error"]
    assert agent.run_tool("pull", {"distance_m": 0.03})["ok"]  # toward the base at the same height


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
    skills = Skills(arm, None, np.eye(4), None, poses={"ready": robot.READY_JOINTS, "park": np.zeros(6)})
    agent = Agent(skills, LLM("http://llm.invalid/v1", "k", "m", transport=Script()))
    agent._full_look = True
    assert agent.run_tool("dry_run", {"tool": "nudge", "args": {"dz": 0.03}})["ok"]
    lo, hi = arm.box
    arm.box = (lo, np.array([hi[0], hi[1], arm.flange_pose()[2, 3] + 0.02]))  # a ceiling 2 cm over the flange
    res = agent.run_tool("dry_run", {"tool": "nudge", "args": {"dz": 0.03}})
    assert res["error"] == "会出安全区" and "outside the box" in res["detail"]
    assert ros.sent == []  # nothing was commanded


def test_the_height_map_counts_and_a_pushed_object_is_left_out_of_it(world, make_agent):
    from ddc.occupancy import HeightMap

    agent = make_agent(Script())
    agent.run_tool("look", {})
    hm = agent.world.occupancy = HeightMap()
    block = agent.world.get("B").position
    hm.height.ravel()[hm.disc(block[:2], 0.015)] = 0.05  # the block, a bit taller in depth than its points
    hm.height.ravel()[hm.disc(block[:2] + [0.0, 0.08], 0.01)] = 0.03  # something only depth saw
    assert agent._top_at(block[:2], 0.01) == (pytest.approx(0.05), "桌上的东西（高度图）")
    assert agent._top_at(block[:2], 0.01, skip="B") == (0.0, None)
    assert agent._top_at(block[:2] + [0.0, 0.08], 0.01, skip="B") == (pytest.approx(0.03), "桌上的东西（高度图）")


def test_push_that_would_miss_the_object_is_refused(world, make_agent):
    agent = make_agent(Script())
    ready_and_looked(agent)
    assert agent.run_tool("nudge", {"dy": 0.10})["ok"] and agent.run_tool("move_tcp", {"x": 0.245, "y": 0.10, "z": 0.10})["ok"]
    assert agent.run_tool("set_gripper", {"width_m": 0.0})["ok"]  # else the open fingers' descent is already too close to it
    over = agent.run_tool("push", {"target": "B", "direction_deg": 0, "distance_m": 0.06, "height_m": 0.05})  # over its 4 cm top
    assert not over["ok"] and "碰不到 B" in over["error"]
    aside = agent.run_tool("push", {"target": "B", "direction_deg": 90, "distance_m": 0.06, "height_m": 0.01})  # beside it, not at it
    assert not aside["ok"] and "碰不到 B" in aside["error"]
