"""T14 (owner 12-06): the planner's rules of thumb are advice the model may override (no limit on how often); what the
arm cannot do (IK, joint limits) and the hardware safety layer still refuse, override or not."""

from dataclasses import replace

import numpy as np

from ddc import robot
from ddc.skills import Workspace
from tests.test_agent import Script, make_agent  # noqa: F401 - make_agent is a fixture
from tests.test_agent_midlevel import FlatTable, ready_and_looked
from tests.test_ros_arm import fake_ros_modules  # noqa: F401 - a fixture


def overrides(agent):
    return [e for e in agent.log if e.action.startswith("override:")]


def test_step_and_turn_are_advice_the_model_may_override(world, make_agent):
    agent = make_agent(Script())
    here = ready_and_looked(agent)
    res = agent.run_tool("nudge", {"dx": 0.08, "dy": 0.08})
    assert res["ok"] is False and res["can_override"] and res["rule"] == "step" and "11.3 厘米" in res["risk"]
    assert agent.run_tool("nudge", {"dyaw": 50})["rule"] == "turn"
    assert overrides(agent) == []  # nothing was overridden yet
    dry = agent.run_tool("dry_run", {"tool": "nudge", "args": {"dx": 0.11, "override": True, "reason": "试试"}})
    assert dry["ok"] and overrides(agent) == [], dry  # a dry run moves nothing and logs no override
    res = agent.run_tool("nudge", {"dx": 0.11, "override": True, "reason": "用户要一步到位"})
    assert res["ok"], res
    np.testing.assert_allclose(agent.skills.tcp_pose()[:3, 3], here + [0.11, 0, 0], atol=0.005)
    (ev,) = overrides(agent)
    assert ev.action == "override:nudge" and "step" in ev.query and "用户要一步到位" in ev.query
    assert agent.skills.ws.r_max == Workspace().r_max  # the widening ends with the call


def test_reach_is_advice_ik_is_not(world, make_agent):
    agent = make_agent(Script())
    agent.skills.ws = agent.skills.feas.ws = Workspace(r_max=0.42)  # a short reach advice; 0.47 is still in IK
    assert agent.run_tool("pick", {"target": "红色方块"})["ok"]
    res = agent.run_tool("place", {"where": "0.47,0.0"})
    assert res["ok"] is False and res["reason"] == "out_of_reach" and res["can_override"] and "0.42" in res["risk"]
    res = agent.run_tool("place", {"where": "0.47,0.0", "override": True, "reason": "用户就要放那里"})
    assert res["ok"], (res, [e.describe() for e in agent.log])
    assert abs(agent.world.get(res["id"]).position[0] - 0.47) < 0.02
    assert [e.query.split("：")[0] for e in overrides(agent)] == ["reach"]
    # Physically out of reach (r < r_min, or past the arm): override changes nothing.
    again = agent.run_tool("pick", {"target": res["id"]})  # picking it up out there: the same advice
    assert again["ok"] is False and again["can_override"], again
    back = agent.run_tool("pick", {"target": res["id"], "override": True, "reason": "拿回来"})
    assert back["ok"], back
    assert agent.run_tool("place", {"where": "0.12,0.0", "override": True})["ok"] is False
    assert agent.run_tool("place", {"where": "0.70,0.0", "override": True})["ok"] is False


def test_clearance_is_advice(world, make_agent):
    agent = make_agent(Script())
    agent.run_tool("look", {})
    held = agent.run_tool("pick", {"target": "红色方块"})["id"]
    k, t = next((t.id, t) for t in agent.world.objects() if t.id != held)
    c = t.position[:2]
    x = f"{c[0]:.3f},{c[1] + (t.located.width + 0.04) / 2 + 0.005:.3f}"  # 5 mm off its side: object half 2 cm
    res = agent.run_tool("place", {"where": x})
    if res.get("reason") != "tight":  # the planner may turn it to fit: then the sweep is the close call
        assert res["ok"] is False, res
    assert res["can_override"] and res["by"].startswith(k) and res["gap_mm"] < 10 and res["options"], res
    res = agent.run_tool("place", {"where": x, "override": True, "reason": "缝就这么大"})
    assert res["ok"], res
    assert overrides(agent)[-1].query.startswith("clearance")


def test_another_side_only_with_override(make_agent):
    from ddc.perception import Located
    from ddc.world import Segment

    agent = make_agent(Script())
    agent.skills.ws = agent.skills.feas.ws = Workspace(r_max=0.42)
    assert agent.run_tool("pick", {"target": "红色方块"})["ok"]
    held = agent.world.held
    for k in [k for k in agent.world.tracks if k != held]:
        del agent.world.tracks[k]
    scissors = Segment(Located(np.array([0.37, 0.0, 0.015]), 0.015, 100, 0.19, 0.06, 0.0), (0, 0, 1, 1), None, np.zeros(14), area=1e-3)
    agent.world.observe([scissors], "t", full=False)
    sid = next(t.id for t in agent.world.objects() if t.id != held)
    res = agent.run_tool("place", {"where": f"next_to:{sid}:另一边"})
    assert res["ok"] is False and res["can_override"] and "最近的可放点" in res["risk"] and res["alternative_m"], res
    # Overridden, that side itself first: past the reach advice (0.42) but within IK.
    res = agent.run_tool("place", {"where": f"next_to:{sid}:另一边", "override": True, "reason": "用户同意"})
    assert res["ok"] and res["position_m"][0] > 0.40, res
    assert overrides(agent)[-1].query.startswith("reach")


def test_a_side_the_arm_cannot_reach_goes_elsewhere_only_with_override(make_agent):
    from ddc.perception import Located
    from ddc.world import Segment

    agent = make_agent(Script())
    assert agent.run_tool("pick", {"target": "红色方块"})["ok"]
    held = agent.world.held
    for k in [k for k in agent.world.tracks if k != held]:
        del agent.world.tracks[k]
    # Scissors at 0.52: their far side starts at 0.55, past what the arm can reach down to (IK), override or not.
    scissors = Segment(Located(np.array([0.52, 0.0, 0.015]), 0.015, 100, 0.19, 0.06, 0.0), (0, 0, 1, 1), None, np.zeros(14), area=1e-3)
    agent.world.observe([scissors], "t", full=False)
    sid = next(t.id for t in agent.world.objects() if t.id != held)
    res = agent.run_tool("place", {"where": f"next_to:{sid}:另一边"})
    assert res["ok"] is False and res["can_override"] and "最近的可放点" in res["risk"], res
    res = agent.run_tool("place", {"where": f"next_to:{sid}:另一边", "override": True, "reason": "用户同意放旁边"})
    assert res["ok"] and res["position_m"][0] < 0.52, res
    assert any(e.query.startswith("side") for e in overrides(agent))


def test_override_never_passes_the_arms_safety_box(fake_ros_modules):
    from ddc.agent import LLM, Agent
    from ddc.skills import Skills
    from tests.test_ros_arm import make

    arm, state, ros = make()
    skills = Skills(arm, FlatTable(), FlatTable.T, None, poses={"ready": robot.READY_JOINTS, "park": np.zeros(6)})
    agent = Agent(skills, LLM("http://llm.invalid/v1", "k", "m", transport=Script()))
    lo, hi = arm.box
    arm.box = (lo, np.array([hi[0], hi[1], arm.flange_pose()[2, 3] + 0.02]))
    res = agent.run_tool("dry_run", {"tool": "nudge", "args": {"dz": 0.03, "override": True, "reason": "x"}})
    assert res["error"] == "会出安全区"
    res = agent.run_tool("nudge", {"dz": 0.03, "override": True, "reason": "x"})
    assert res["ok"] is False and ros.sent == []


def test_hardware_defaults_are_the_widened_standard():
    from ddc import ros_backend
    from ddc.ros_backend import DEFAULT_BOX, MAX_RADIUS, RosArm

    np.testing.assert_allclose(DEFAULT_BOX[0], (0.05, -0.45, -0.005))
    np.testing.assert_allclose(DEFAULT_BOX[1], (0.58, 0.45, 0.55))
    assert MAX_RADIUS == 0.58 and RosArm.MAX_SPEED_SCALE == 0.3
    assert (Workspace().r_max, Workspace().transit_z) == (0.50, 0.10)
    import inspect

    assert inspect.signature(RosArm.__init__).parameters["speed_scale"].default == 0.25
    assert 'env("DDC_ROS_SPEED_SCALE", "0.25")' in inspect.getsource(__import__("ddc.backend", fromlist=["x"]))
    assert ros_backend.BODY_MARGIN == 0.023  # flange / camera margins kept
