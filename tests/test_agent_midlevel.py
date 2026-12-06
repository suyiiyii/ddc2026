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
