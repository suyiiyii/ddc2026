"""The mid-level tools (get_state, move_tcp / nudge, set_gripper, go_pose / save_pose, height_at / grasp_options) on the sim."""

import numpy as np

from ddc import robot
from tests.test_agent import Script, make_agent  # noqa: F401 - make_agent is a fixture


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
