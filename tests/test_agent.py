"""Agent tool loop with a scripted LLM on the sim backend (deterministic; no network)."""

import json

import numpy as np
import pytest

from ddc import poses, robot
from ddc.agent import LLM, Agent, tool_schemas
from ddc.perception import ColorDetector
from ddc.skills import Skills


def call(name, cid="c1", **args):
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}


class Script:
    """Transport returning queued assistant messages; keeps every request for assertions."""

    def __init__(self, *messages):
        self.queue = list(messages)
        self.requests = []

    def __call__(self, url, headers, body, timeout):
        self.requests.append(json.loads(json.dumps(body)))
        return {"choices": [{"message": self.queue.pop(0)}]}


@pytest.fixture
def make_agent(world, tmp_path):
    world.settle(0.3)
    cam = world.cameras["overhead"]
    skills = Skills(world.arm, cam, cam.true_pose(), ColorDetector(), wrist=world.cameras["wrist"], poses=poses.load(tmp_path / "none.json"))

    def make(script, **kw):
        return Agent(skills, LLM("http://llm.invalid/v1", "k", "m", transport=script), photo_dir=tmp_path / "photos", **kw)

    return make


def tool_results(script):
    return [json.loads(m["content"]) for m in script.requests[-1]["messages"] if m["role"] == "tool"]


def test_point_flow(world, make_agent):
    s = Script({"tool_calls": [call("point", query="红色方块")]}, {"content": "在这儿，我正指着它。"})
    agent = make_agent(s)
    assert agent.handle("红色方块在哪？指给我看") == "在这儿，我正指着它。"
    assert tool_results(s) == [{"ok": True}]
    tip = world.arm.flange_pose() @ robot.T_FLANGE_TCP
    np.testing.assert_allclose(tip[:2, 3], world.object_pose("red_block")[:2, 3], atol=0.01)
    req = s.requests[0]
    assert req["messages"][0]["role"] == "system" and req["tools"] == tool_schemas()


def test_pick_hand_over_then_recall(world, make_agent):
    s = Script(
        {"tool_calls": [call("pick", query="黄色方块")]},
        {"tool_calls": [call("hand_over", cid="c2")]},
        {"content": "给你。"},
        {"tool_calls": [call("recall", question="黄色方块去哪了")]},
        {"content": "刚才递给你了。"},
    )
    agent = make_agent(s)
    assert agent.handle("把黄色方块递给我") == "给你。"
    assert [e.action for e in agent.log] == ["pick", "hand_over"] and all(e.ok for e in agent.log)
    agent.handle("黄色方块去哪了？")
    mem = tool_results(s)[0]
    assert any("hand_over 黄色方块 成功" in line for line in mem["robot_log"])
    # The second turn carries the first turn's text, not its tool chatter.
    roles = [m["role"] for m in s.requests[-2]["messages"]]
    assert roles[:4] == ["system", "user", "assistant", "user"]


def test_pick_then_put_back(world, make_agent):
    p0 = world.object_pose("green_block")[:3, 3].copy()
    s = Script({"tool_calls": [call("pick", query="绿色"), call("put_back", cid="c2")]}, {"content": "放回去了。"})
    make_agent(s).handle("拿起绿色的再放回去")
    assert [r["ok"] for r in tool_results(s)] == [True, True]
    world.settle(0.5)
    np.testing.assert_allclose(world.object_pose("green_block")[:2, 3], p0[:2], atol=0.01)


def test_failures_are_reported_not_raised(make_agent):
    s = Script(
        {"tool_calls": [call("point", query="紫色茶壶"), call("hand_over", cid="c2"), call("fly", cid="c3"), call("pick", cid="c4", bogus="x")]},
        {"content": "没找到紫色茶壶。"},
    )
    make_agent(s).handle("指一下紫色茶壶")
    results = tool_results(s)
    assert [r["ok"] for r in results] == [False] * 4
    assert "没有" in results[0]["error"] and "unknown tool" in results[2]["error"] and "bad arguments" in results[3]["error"]


def test_photo_saved(make_agent, tmp_path):
    s = Script({"tool_calls": [call("photo", query="蓝色圆柱")]}, {"content": "拍好了。"})
    make_agent(s).handle("给蓝色圆柱拍张照")
    res = tool_results(s)[0]
    assert res["ok"] and (tmp_path / "photos").exists() and res["saved"].endswith(".jpg")


def test_step_limit(make_agent):
    s = Script(*[{"tool_calls": [call("go_home", cid=f"c{i}")]} for i in range(3)])
    assert "步数" in make_agent(s, max_steps=3).handle("一直回家")


def test_memory_hook_errors_are_contained(make_agent):
    def broken(q):
        raise ConnectionError("alldayrec down")

    s = Script({"tool_calls": [call("recall", question="进度")]}, {"content": "记录暂时查不到。"})
    make_agent(s, memory=broken).handle("进度到哪了")
    assert "alldayrec down" in tool_results(s)[0]["conversation_error"]


def test_put_in_slot(world, make_agent):
    from ddc import kinematics

    # Teach slot_1 as a pose 10 cm above the table at (0.20, -0.25).
    from ddc.geometry import invert, make_transform, top_down_rotation

    T = make_transform(top_down_rotation(0.0), (0.20, -0.25, 0.10)) @ invert(robot.T_FLANGE_TCP)
    q = kinematics.solve_ik(world.arm.fk, T, robot.READY_JOINTS)
    s = Script(
        {"tool_calls": [call("pick", query="红色方块"), call("put_in_slot", cid="c2", slot="slot_9"), call("put_in_slot", cid="c3", slot="slot_1")]},
        {"content": "放好了。"},
    )
    agent = make_agent(s)
    agent.skills.poses["slot_1"] = q
    agent.handle("把红色方块放进一号格")
    r = tool_results(s)
    assert r[0]["ok"] and not r[1]["ok"] and r[1]["slots"] == ["slot_1"] and r[2]["ok"]
    world.settle(1.0)
    np.testing.assert_allclose(world.object_pose("red_block")[:2, 3], (0.20, -0.25), atol=0.02)


def test_overhear_ignores_chatter_and_keeps_it_out_of_history(make_agent):
    s = Script({"content": "<忽略>"}, {"content": "好的。"})
    agent = make_agent(s, overhear=True)
    assert agent.handle("晚上吃什么") == ""
    assert "持续收音" in s.requests[0]["messages"][0]["content"]
    agent.handle("小臂你好")
    assert [m["content"] for m in s.requests[1]["messages"][1:]] == ["小臂你好"]


def test_estop_mid_pick_fails_the_tool_and_refuses_the_next(world, make_agent):
    steps = [0]

    def hook():
        steps[0] += 1
        if steps[0] == 200:
            world.arm.stop()

    world.add_step_hook(hook)
    s = Script({"tool_calls": [call("pick", query="黄色方块"), call("hand_over", cid="c2")]}, {"content": "停下了。"})
    agent = make_agent(s)
    agent.handle("把黄色方块递给我")
    res = tool_results(s)
    assert res[0]["ok"] is False and res[1] == {"ok": False, "error": "机械臂已急停，需要先恢复"}
    assert [k for k, _ in agent.timings] == ["llm", "pick", "hand_over", "llm"]


def test_find_result_is_json(make_agent):
    s = Script({"tool_calls": [call("find", query="红色方块")]}, {"content": "在桌上。"})
    make_agent(s).handle("红色方块在哪")
    (res,) = tool_results(s)  # the tool message was JSON-encoded, so numpy types did not leak
    assert res["ok"] is True and res["reachable"] is True


def test_look_lists_objects_then_pick_by_id(world, make_agent):
    s = Script({"tool_calls": [call("look")]}, {"tool_calls": [call("pick", cid="c2", query="B")]}, {"content": "拿起来了。"})
    agent = make_agent(s)
    agent.handle("桌上有什么？把第二个拿起来")
    listed, picked = tool_results(s)
    assert listed["ok"] and [o["id"] for o in listed["objects"]][:2] == ["A", "B"]
    truth = {b: world.object_pose(b)[:2, 3] for b in ("red_block", "yellow_block", "green_block", "blue_cylinder")}
    for o in listed["objects"]:  # every listed object sits on a real block, within 1 cm
        assert min(np.linalg.norm(np.array(o["position_m"][:2]) - p) for p in truth.values()) < 0.01
    assert picked == {"ok": True} and agent.skills.holding
