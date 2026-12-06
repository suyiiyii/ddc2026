"""Agent tool loop with a scripted LLM on the sim backend (deterministic; no network)."""

import json
from dataclasses import replace

import numpy as np
import pytest

from ddc import poses, robot
from ddc.agent import LLM, Agent, split_reply, spoken, tool_schemas
from ddc.perception import ColorDetector
from ddc.skills import Skills, Workspace

OLD_WS = dict(r_max=0.42, transit_z=0.14)  # the envelope before T14 made the board's 0.50 / 0.10 the default: cases measured in it


def old_reach(agent):
    agent.skills.ws = agent.skills.feas.ws = Workspace(**OLD_WS)
    return agent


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
        return Agent(skills, LLM("http://llm.invalid/v1", "k", "m", transport=script), **kw)

    return make


def tool_results(script):
    return [json.loads(m["content"]) for m in script.requests[-1]["messages"] if m["role"] == "tool"]


def test_point_flow(world, make_agent):
    s = Script({"tool_calls": [call("point", target="红色方块")]}, {"content": "在这儿，我正指着它。"})
    agent = make_agent(s)
    assert agent.handle("红色方块在哪？指给我看") == "在这儿，我正指着它。"
    assert tool_results(s) == [{"ok": True, "id": "A"}]
    tip = world.arm.flange_pose() @ robot.T_FLANGE_TCP
    np.testing.assert_allclose(tip[:2, 3], world.object_pose("red_block")[:2, 3], atol=0.01)
    req = s.requests[0]
    assert req["messages"][0]["role"] == "system" and [t["function"]["name"] for t in req["tools"]] == [t["function"]["name"] for t in tool_schemas()]


def test_tool_set_and_optional_params():
    by = {t["function"]["name"]: t["function"]["parameters"] for t in tool_schemas()}
    assert list(by)[:9] == ["look", "pick", "place", "point", "inspect", "go_home", "recall", "view", "history"]
    assert by["look"]["required"] == [] and by["pick"]["required"] == ["target"]
    assert by["pick"]["properties"]["confirmed"]["type"] == "boolean"


def test_hand_over_lands_on_the_table_near_the_user_then_recall(world, make_agent):
    s = Script(
        {"tool_calls": [call("pick", target="黄色方块")]},
        {"tool_calls": [call("place", cid="c2", where="user")]},
        {"content": "放你那边了。"},
        {"tool_calls": [call("recall", question="黄色方块去哪了")]},
        {"content": "刚才放到你那边了。"},
    )
    agent = make_agent(s)
    assert agent.handle("把黄色方块递给我") == "放你那边了。"
    assert [e.action for e in agent.log] == ["pick", "place:user"] and all(e.ok for e in agent.log)
    world.settle(0.5)
    p = world.object_pose("yellow_block")[:3, 3]
    assert p[0] > 0.33 and abs(p[2] - 0.025) < 3e-3  # on the table, on the user's side (image bottom = +x)
    for o in world.cfg.objects:  # footprints kept apart (the planner checks outlines, not centres), nothing knocked
        if o.name != "yellow_block":
            assert np.linalg.norm(world.object_pose(o.name)[:2, 3] - p[:2]) > 0.04, o.name
            np.testing.assert_allclose(world.object_pose(o.name)[:2, 3], o.xy, atol=0.005, err_msg=o.name)
    agent.handle("黄色方块去哪了？")
    mem = tool_results(s)[0]
    assert any("place:user" in line and "yellow" in line and "成功" in line for line in mem["robot_log"])
    # The second turn carries the first turn's text, not its tool chatter, plus the scene memory.
    roles = [m["role"] for m in s.requests[-2]["messages"]]
    assert roles[:4] == ["system", "user", "assistant", "user"]
    assert "最近操作的物体：" + agent._last in s.requests[-2]["messages"][0]["content"]


def test_place_after_a_queried_look_still_avoids_the_others(world, make_agent):
    agent = make_agent(Script())
    a = agent.run_tool("look", {"query": "红色方块"})["objects"][0]["id"]
    assert agent.run_tool("pick", {"target": a})["ok"] and agent.run_tool("place", {"where": "user"})["ok"]
    world.settle(0.5)
    red = world.object_pose("red_block")[:2, 3]
    for other in ("yellow_block", "green_block", "blue_cylinder"):
        assert np.linalg.norm(world.object_pose(other)[:2, 3] - red) > 0.055, other


def test_pick_then_place_back(world, make_agent):
    p0 = world.object_pose("green_block")[:3, 3].copy()
    s = Script({"tool_calls": [call("pick", target="绿色"), call("place", cid="c2", where="back")]}, {"content": "放回去了。"})
    make_agent(s).handle("拿起绿色的再放回去")
    assert [r["ok"] for r in tool_results(s)] == [True, True]
    world.settle(0.5)
    np.testing.assert_allclose(world.object_pose("green_block")[:2, 3], p0[:2], atol=0.01)


def test_failures_are_reported_not_raised(make_agent):
    s = Script(
        {"tool_calls": [call("point", target="紫色茶壶"), call("place", cid="c2", where="user"), call("fly", cid="c3"), call("pick", cid="c4", bogus="x")]},
        {"content": "没找到紫色茶壶。"},
    )
    make_agent(s).handle("指一下紫色茶壶")
    results = tool_results(s)
    assert [r["ok"] for r in results] == [False] * 4
    assert "没有" in results[0]["error"] and "手里没有" in results[1]["error"]
    assert "unknown tool" in results[2]["error"] and "参数不对" in results[3]["error"]


def test_inspect_confirms_close_up(make_agent):
    s = Script({"tool_calls": [call("inspect", target="蓝色圆柱")]}, {"content": "看清了。"})
    agent = make_agent(s)
    agent.handle("凑近看看蓝色圆柱")
    res = tool_results(s)[0]
    assert res["ok"] and res["confirmed"] and res["name"] == "blue" and agent.world.get(res["id"]).confirmed


def test_step_limit(make_agent):
    s = Script(*[{"tool_calls": [call("go_home", cid=f"c{i}")]} for i in range(3)])
    assert "步数" in make_agent(s, max_steps=3).handle("一直回家")


def test_memory_hook_errors_are_contained(make_agent):
    def broken(q, keywords):
        raise ConnectionError("alldayrec down")

    s = Script({"tool_calls": [call("recall", question="进度")]}, {"content": "记录暂时查不到。"})
    make_agent(s, memory=broken).handle("进度到哪了")
    assert "alldayrec down" in tool_results(s)[0]["conversation_error"]


def test_place_in_slot(world, make_agent):
    from ddc import kinematics

    # Teach slot_1 as a pose 10 cm above the table at (0.20, -0.25).
    from ddc.geometry import invert, make_transform, top_down_rotation

    T = make_transform(top_down_rotation(0.0), (0.20, -0.25, 0.10)) @ invert(robot.T_FLANGE_TCP)
    q = kinematics.solve_ik(world.arm.fk, T, robot.READY_JOINTS)
    s = Script(
        {"tool_calls": [call("pick", target="红色方块"), call("place", cid="c2", where="slot_9"), call("place", cid="c3", where="slot_1")]},
        {"content": "放好了。"},
    )
    agent = make_agent(s)
    agent.skills.poses["slot_1"] = q
    agent.handle("把红色方块放进一号格")
    r = tool_results(s)
    assert r[0]["ok"] and not r[1]["ok"] and r[1]["slots"] == ["slot_1"] and r[2]["ok"]
    assert agent.world.get(r[0]["id"]) is None  # in the box, off the table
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
    s = Script({"tool_calls": [call("pick", target="黄色方块"), call("place", cid="c2", where="user")]}, {"content": "停下了。"})
    agent = make_agent(s)
    agent.handle("把黄色方块递给我")
    res = tool_results(s)
    assert res[0] == {"ok": False, "error": "急停中", "arm_status": "EMERGENCY_STOP"}
    assert res[1] == {"ok": False, "error": "机械臂已急停，需要先恢复"}
    assert [k for k, _ in agent.timings] == ["llm", "pick", "place", "llm"]


def test_look_query_filters_and_result_is_json(make_agent):
    s = Script({"tool_calls": [call("look", query="红色方块")]}, {"content": "在桌上。"})
    agent = make_agent(s)
    agent.handle("红色方块在哪")
    (res,) = tool_results(s)  # the tool message was JSON-encoded, so numpy types did not leak
    # An on-demand look does not plan (seconds per object on the board): the verdict comes with the next world note.
    assert res["ok"] and [o["name"] for o in res["objects"]] == ["red"] and "can_pick" not in res["objects"][0]
    assert "能抓" in agent._world_note()


def test_ids_stay_stable_across_looks_and_moves(world, make_agent):
    truth = {b: world.object_pose(b)[:2, 3].copy() for b in ("red_block", "yellow_block", "green_block", "blue_cylinder")}
    s = Script(
        {"tool_calls": [call("look")]},
        {"tool_calls": [call("pick", cid="c2", target="B")]},
        {"content": "拿起来了。"},
        {"tool_calls": [call("pick", cid="c3", target="B"), call("place", cid="c4", where="我的右上角"), call("look", cid="c5")]},
        {"content": "放好了。"},
    )
    agent = make_agent(s)
    reply = agent.handle("桌上有什么？把第二个拿起来")
    listed, picked = tool_results(s)
    ids = {o["name"]: o["id"] for o in listed["objects"]}
    assert sorted(ids.values()) == ["A", "B", "C", "D"]
    for o in listed["objects"]:  # every listed object sits on a real block, within 1 cm
        assert min(np.linalg.norm(np.array(o["position_m"][:2]) - p) for p in truth.values()) < 0.01
    assert picked == {"ok": True, "id": "B"}
    assert not agent.skills.holding and "放到你面前的桌上" in reply  # never left holding it: put down near the user
    agent.handle("把它放到我的右上角")
    assert "最近操作的物体：B" in s.requests[-2]["messages"][0]["content"]  # "它" resolves from the world model
    _, placed, again = tool_results(s)
    assert placed["ok"] and again["ok"]
    assert {o["name"]: o["id"] for o in again["objects"]} == ids  # same ids, B at its new spot
    b = next(o for o in again["objects"] if o["id"] == "B")
    np.testing.assert_allclose(b["position_m"][:2], placed["position_m"][:2], atol=0.015)


class Scored:
    """ColorDetector with every score replaced: stands in for an unsure open-vocabulary detector."""

    def __init__(self, score):
        self.score = score

    def detect(self, rgb, query):
        return [replace(d, score=self.score) for d in ColorDetector().detect(rgb, query)]


def test_confidence_gate(world, make_agent):
    s = Script()
    agent = make_agent(s)
    agent.skills.detector = Scored(0.3)
    a = agent.run_tool("look", {})["objects"][0]["id"]
    q0 = world.arm.joint_angles().copy()
    res = agent.run_tool("pick", {"target": a})
    assert res["need_confirm"] and not res["ok"] and not agent.skills.holding
    np.testing.assert_allclose(world.arm.joint_angles(), q0)  # did not move
    assert agent.run_tool("inspect", {"target": a})["confirmed"] is False  # still unsure close up
    assert agent.run_tool("pick", {"target": a})["need_confirm"]
    agent.skills.detector.score = 0.9  # sharper close up
    assert agent.run_tool("inspect", {"target": a})["confirmed"] is True
    assert agent.run_tool("pick", {"target": a}) == {"ok": True, "id": a}
    assert agent.run_tool("place", {"where": "back"})["ok"]


def test_look_shows_the_alternative_at_the_same_spot(make_agent):
    """xsl's catalog keeps one object per spot and names the other entry as ``also_maybe`` (catalog.same_spot)."""
    agent = make_agent(Script())
    a = agent.run_tool("look", {})["objects"][0]["id"]
    t = agent.world.get(a)
    assert "also_maybe" not in agent._describe(t)
    t.attributes = {**t.attributes, "also_maybe": ["焊锡膏"]}
    assert agent._describe(t)["also_maybe"] == ["焊锡膏"]


def test_confirmed_true_counts_only_after_the_user_answered(world, make_agent):
    s = Script()
    agent = make_agent(s)
    agent.skills.detector = Scored(0.3)
    a = agent.run_tool("look", {})["objects"][0]["id"]
    q0 = world.arm.joint_angles().copy()
    s.queue += [
        # The model tries to wave its own gate through in the same turn.
        {"tool_calls": [call("pick", target=a), call("pick", cid="c2", target=a, confirmed=True)]},
        {"content": f"是 {a} 这个吗？"},
        {"tool_calls": [call("pick", cid="c3", target=a, confirmed=True)]},
        {"content": "拿起来了。"},
    ]
    agent.handle(f"把 {a} 拿起来")
    first, same_turn = tool_results(s)
    assert first["need_confirm"] and same_turn["need_confirm"] and not same_turn["ok"]
    np.testing.assert_allclose(world.arm.joint_angles(), q0)  # did not move
    agent.handle("对，就是它")
    assert tool_results(s) == [{"ok": True, "id": a}]
    assert not agent.skills.holding and agent.log[-1].action == "place:user"  # the turn ended: put down near the user


def test_stale_id_is_not_searched_as_text(make_agent):
    agent = make_agent(Script())
    agent.run_tool("look", {})
    agent.skills.find = lambda *a, **kw: pytest.fail("searched the detector for an id")
    for name in ("pick", "point", "inspect"):
        assert agent.run_tool(name, {"target": "Q"}) == {"ok": False, "error": "不认识编号 Q，先 look"}


def test_where_resolution(make_agent):
    agent = make_agent(Script())
    agent.run_tool("look", {})
    scene = {t.id: t.position[:2].copy() for t in agent.world.objects()}
    others = np.concatenate([q[:, :2] for q in agent._others(None).values()])
    held, origin = "Z", np.array([0.3, 0.0, 0.04])

    def where(w):  # the region's candidate spots, then the planner's pick among them
        target = agent._where(w, held, origin)
        if isinstance(target, (str, dict)):
            return target
        res = agent._spot(target[0], held, origin)
        return res if isinstance(res, dict) else res[0]  # the grip point L1 lets go at

    ws = agent.skills.ws
    for w in ["user", "我这里", "右上", "我的右上角", "我的左上", "我这边的左下", "左下", "中间", "下", "0.3,0.0", "next_to:A", "back"]:
        p = where(w)
        r = np.hypot(p[0], p[1])
        assert ws.r_min - 1e-9 <= r <= ws.r_max + 1e-9 and p[2] == 0.04, w
        assert np.linalg.norm(others - p[:2], axis=1).min() >= 0.01, w  # off every other object's outline
    # Image right = base +y and image down = base +x (away from the arm, where people sit).
    assert where("右上")[1] > 0.05 and where("右上")[0] < 0.25
    assert where("左下")[1] < -0.05 and where("左下")[0] > 0.3
    # "我的X" stays in the user zone (image bottom strip, x > 0.3); plain X spans the whole table.
    for w in ["user", "我的", "我面前", "我的右上角", "我的右上", "我的左上", "我的左下", "我这边的右下", "我右下角", "我这边的右上", "我面前的左边"]:
        assert where(w)[0] > 0.3, w
    assert where("我的右上")[1] > where("我的左上")[1] + 0.1  # image-right of it
    for same in ("我的右上角", "我右上角", "我这边的右上", "我面前的右上"):
        np.testing.assert_allclose(where(same)[:2], where("我的右上")[:2])
    np.testing.assert_allclose(where("我面前的左边")[:2], where("我的左")[:2])
    assert where("右上")[0] < 0.25  # the whole-table upper right, far from the user
    assert np.linalg.norm(where("next_to:A")[:2] - scene["A"]) < 0.09
    np.testing.assert_allclose(where("0.3,0.0")[:2], (0.3, 0.0))  # free exact spot: exactly there
    far = where("0.9, 0")  # exact spot out of reach: an honest failure, never moved
    assert far["ok"] is False and far["reason"] == "out_of_reach"
    a = scene["A"]
    taken = where(f"{a[0]},{a[1]}")  # exact spot on another object
    assert taken["ok"] is False and taken["reason"] == "no_spot"
    assert where("slot_9")["ok"] is False and where("天花板")["ok"] is False and where("next_to:Q")["ok"] is False
    agent.world.tracks.clear()
    np.testing.assert_allclose(where("back")[:2], origin[:2], atol=0.003)


def test_failed_place_says_why_from_arm_status(make_agent):
    s = Script({"tool_calls": [call("pick", target="红色方块"), call("place", cid="c2", where="0.9, 0")]}, {"content": "够不着。"})
    agent = make_agent(s)
    seen = []
    agent.on_tool = lambda name, args, result: seen.append((args, result))
    reply = agent.handle("把红色方块放到 x=0.9,y=0")
    pick, place = tool_results(s)
    assert pick["ok"] is True
    assert place["ok"] is False and place["reason"] == "out_of_reach" and place["r_m"] == 0.9
    assert "够不着" in place["error"] and place["suggestion"]
    # The turn ended with it in the hand: the agent put it down itself (asked spot again, then near the user).
    assert not agent.m.state()["holding"] and "放到你面前的桌上" in reply
    assert [(e.action, e.ok) for e in agent.log][-2:] == [("place:0.9, 0", False), ("place:user", True)]
    # 12-06: the model said 「我先拿在手上」 while settle put it down: the failed place says how it will end.
    assert place["holding"] == pick["id"] and "你面前的桌上" in place["final_state"] and "别说「先拿在手上」" in place["final_state"]
    auto = [r for a, r in seen if a.get("auto")]
    assert auto and auto[-1]["final_state"].startswith("已放下，手里空了") and "你面前的桌上" in auto[-1]["final_state"]


def test_leftover_goes_user_then_back_and_the_arm_parks(world, make_agent):
    s = Script({"tool_calls": [call("pick", target="红色方块"), call("place", cid="c2", where="我的右上")]}, {"content": "好了。"})
    agent = make_agent(s)
    p0 = world.object_pose("red_block")[:2, 3].copy()
    real, tries = agent.skills.release_at, []

    def release_at(target, yaw=None):  # the asked spot and the whole user zone fail, the pick-up spot works
        tries.append(np.asarray(target)[:2].copy())
        if np.linalg.norm(tries[-1] - p0) > 0.008:  # the zone's near edge is 1.6 cm from it
            agent.skills._refused = "NO_SOLUTION"
            return False
        return real(target, yaw)

    agent.skills.release_at = release_at
    reply = agent.handle("把红色方块放到我的右上角")
    assert "放到原来拿起它的位置" in reply and not agent.skills.holding
    assert len(tries) > 3  # the zone was searched before giving up on it
    np.testing.assert_allclose(world.arm.joint_angles(), agent.skills.poses["park"], atol=0.01)  # out of the camera's way
    world.settle(0.5)
    np.testing.assert_allclose(world.object_pose("red_block")[:2, 3], p0, atol=0.015)


def test_nothing_works_says_it_still_holds_it(make_agent):
    s = Script({"tool_calls": [call("pick", target="红色方块")]}, {"content": "拿起来了。"})
    agent = make_agent(s)

    def nowhere(target, yaw=None):
        agent.skills._refused = "NO_SOLUTION"
        return False

    agent.skills.release_at = nowhere
    reply = agent.handle("把红色方块拿起来")
    assert agent.skills.holding and "还拿着" in reply and "接一下" in reply


def test_user_zone_is_an_area_but_exact_spots_are_not(make_agent):
    agent = make_agent(Script())
    assert agent.run_tool("pick", {"target": "红色方块"})["ok"]
    real, tries = agent.skills.release_at, []

    def release_at(target, yaw=None):  # the zone centre has no IK, as in the real scene (2026-12-05)
        tries.append(np.asarray(target)[:2].copy())
        if len(tries) == 1:
            agent.skills._refused = "NO_SOLUTION"
            return False
        return real(target, yaw)

    agent.skills.release_at = release_at
    res = agent.run_tool("place", {"where": "user"})
    # Spots 2.5 cm or more apart; the grip point sits ~1 cm off the block's middle and turns with the gripper.
    assert res["ok"] and len(tries) == 2 and 0.015 < np.linalg.norm(tries[1] - tries[0]) < 0.06
    assert tries[1][0] > 0.3  # still in the user zone
    assert agent.run_tool("pick", {"target": res["id"]})["ok"]
    tries.clear()
    assert not agent.run_tool("place", {"where": "0.30,0.05"})["ok"] and len(tries) == 1  # an exact spot: no search


def test_place_keeps_off_long_objects(make_agent):
    """Scissors 19 cm long: centre distance alone put a tape on the blade (sim, 2026-12-05)."""
    from ddc.perception import Located
    from ddc.world import Segment

    agent = old_reach(make_agent(Script()))
    agent.world.tracks.clear()
    scissors = Segment(Located(np.array([0.37, 0.0, 0.015]), 0.015, 100, 0.19, 0.06, 0.0), (0, 0, 1, 1), None, np.zeros(14), area=1e-3)
    agent.world.observe([scissors], "t", full=False)  # short axis along x: x 0.34-0.40, y -0.095-0.095
    target = agent._where("next_to:A", "Z", np.array([0.36, -0.06, 0.02]))
    spot = agent._spot(target[0], "Z", np.array([0.36, -0.06, 0.02]))[0]
    assert spot[0] <= 0.33 or abs(spot[1]) >= 0.105, spot


def test_place_on_a_side_of_the_reference(make_agent):
    """主人 12-06「放到剪刀另一边」: next_to put all three on the arm's side of the scissors and said done. A side
    keeps every spot past the reference's far edge that way; nothing there in reach is an honest failure."""
    from ddc.perception import Located
    from ddc.world import Segment

    agent = old_reach(make_agent(Script()))
    agent.world.tracks.clear()
    scissors = Segment(Located(np.array([0.30, 0.0, 0.015]), 0.015, 100, 0.19, 0.06, 0.0), (0, 0, 1, 1), None, np.zeros(14), area=1e-3)
    agent.world.observe([scissors], "t", full=False)  # short axis along x: x 0.27-0.33, y -0.095-0.095
    origin = np.array([0.22, 0.02, 0.02])  # the held object came from the arm's side

    def spots(w, o=origin):
        return agent._where(w, "Z", o)

    across = spots("next_to:A:另一边")[0]
    assert len(across) and (across[:, 0] >= 0.33 - 1e-9).all()
    assert agent._spot(across, "Z", origin)[1][0] > 0.33  # the planner's spot: across, not beside
    assert (spots("next_to:A:右")[0][:, 1] >= 0.095 - 1e-9).all()  # image right = base +y
    assert (spots("next_to:A:我这边")[0][:, 0] >= 0.33 - 1e-9).all()  # image down = towards the user
    assert spots("next_to:A:里面")["ok"] is False
    agent.world.tracks.clear()
    agent.world.observe([replace(scissors, located=replace(scissors.located, position=np.array([0.40, 0.0, 0.015])))], "t", full=False)
    far = spots(f"next_to:{agent.world.objects()[0].id}:另一边", np.array([0.25, 0.0, 0.02]))  # past x 0.43: beyond reach
    assert far["ok"] is False and far["reason"] == "out_of_reach"


def test_across_a_long_reference_is_over_its_short_axis(make_agent):
    """Review 12-06: across = a reflection through the centre sent a tape picked near one end of the 19 cm scissors
    past their other end. A long reference is crossed over its short axis, toward the side the object was not on."""
    from ddc.perception import Located
    from ddc.world import Segment

    agent = make_agent(Script())
    agent.world.tracks.clear()
    scissors = Segment(Located(np.array([0.30, 0.0, 0.015]), 0.015, 100, 0.19, 0.06, 0.0), (0, 0, 1, 1), None, np.zeros(14), area=1e-3)
    agent.world.observe([scissors], "t", full=False)  # long along y: x 0.27-0.33, y -0.095-0.095
    sid = agent.world.objects()[0].id
    for origin in ([0.24, 0.08], [0.27, 0.14], [0.36, -0.13]):  # off the centre line near an end; past an end; far side
        spots = agent._where(f"next_to：{sid}：另一边", "Z", np.array([*origin, 0.02]))[0]
        far_side = 1 if origin[0] < 0.30 else -1
        assert len(spots) and (far_side * (spots[:, 0] - 0.30) >= 0.03 - 1e-9).all(), origin
    assert agent._where(f"next_to:{sid}:另一边", "Z", np.array([0.30, 0.14, 0.02]))["ok"] is False  # straight off its end
    assert (agent._where(f"next_to:{sid}:右边", "Z", np.array([0.2, 0, 0.02]))[0][:, 1] >= 0.095 - 1e-9).all()  # 左边 / 右侧


def test_a_side_partly_out_of_reach_says_out_of_reach_and_goes_back(make_agent):
    """The far side of the scissors at x 0.37: a 2 cm strip in reach, the block does not fit in it. That is out of
    reach, not "full"; the put-down then takes it back where it was, not somewhere new."""
    from ddc.perception import Located
    from ddc.world import Segment

    agent = old_reach(make_agent(Script()))
    assert agent.run_tool("pick", {"target": "红色方块"})["ok"]
    held, origin = agent.world.held, agent.world.held_from.copy()
    for k in [k for k in agent.world.tracks if k != held]:  # the scissors where the green block is: the model only
        del agent.world.tracks[k]
    scissors = Segment(Located(np.array([0.37, 0.0, 0.015]), 0.015, 100, 0.19, 0.06, 0.0), (0, 0, 1, 1), None, np.zeros(14), area=1e-3)
    agent.world.observe([scissors], "t", full=False)
    sid = next(t.id for t in agent.world.objects() if t.id != held)
    res = agent.run_tool("place", {"where": f"next_to:{sid}:另一边"})
    assert res["ok"] is False and res["reason"] == "out_of_reach", res
    agent._settle("", "放到剪刀另一边")
    assert agent.log[-1].action == "place:back" and agent.log[-1].ok
    assert np.linalg.norm(agent.world.get(held).position[:2] - origin[:2]) < 0.03


@pytest.mark.parametrize("inner", [(0.09, 0.09), (0.045, 0.045)])
def test_place_into_an_open_box(tmp_path, inner):
    """into:编号 (主人 12-06): over the opening's centre, let go just over the rim; an opening the block (4 cm) does not
    fit in with 1 cm to spare is refused as 盒口太小, nothing moved."""
    from ddc.sim.scene import SceneConfig, SimObject, open_box
    from ddc.sim.world import SimWorld

    red = SimObject("red_block", "box", (0.02, 0.02, 0.02), (0.85, 0.15, 0.15, 1), (0.25, 0.12))
    world = SimWorld(SceneConfig(objects=[red, open_box("blue_box", (0.15, 0.30, 0.85, 1), (0.33, -0.08), inner, 0.04)]))
    try:
        world.settle(0.3)
        cam = world.cameras["overhead"]
        skills = Skills(world.arm, cam, cam.true_pose(), ColorDetector(), wrist=world.cameras["wrist"], poses=poses.load(tmp_path / "none.json"),
                        workspace=Workspace(**OLD_WS))  # at transit 0.10 a 4 cm box is box_too_high (the held block clears its rim only above it)
        agent = Agent(skills, LLM("http://llm.invalid/v1", "k", "m", transport=Script()))
        agent.run_tool("look", {})
        box = next(t.id for t in agent.world.objects() if t.name == "blue")
        assert agent.run_tool("pick", {"target": "红色方块"})["ok"]
        scan, parked = skills.scan, []

        def no_park_holding(park=True, **kw):  # review 12-06: the re-look parked, tool axis level, block in hand
            parked.append(park and skills.holding)
            return scan(park=park, **kw)

        skills.scan = no_park_holding
        res = agent.run_tool("place", {"where": f"into：{box}"})
        assert parked and not any(parked)
        world.settle(0.5)
        p = world.object_pose("red_block")[:3, 3]
        if inner[0] > 0.08:
            assert res["ok"], res
            assert np.abs(p[:2] - (0.33, -0.08)).max() < inner[0] / 2 - 0.015 and p[2] < 0.04, p  # in it, on its floor
            assert not skills.holding
        else:
            assert res["ok"] is False and res["reason"] == "opening_small" and "盒口太小" in res["error"], res
            assert skills.holding
    finally:
        world.close()


def test_place_lets_go_at_the_grip_height(make_agent):
    """Let go as high as the fingers gripped it, not at the object's top-centre (the grip may sit lower)."""
    agent = make_agent(Script())
    agent.run_tool("look", {})
    agent._held_shape = (np.zeros((1, 2)), 0.0, 0.03, 0.012)
    target = agent._spot(agent._where("中", "Z", np.array([0.3, 0.0, 0.10]))[0], "Z", np.array([0.3, 0.0, 0.10]))[0]
    assert target[2] == 0.012


def test_failed_tool_result_carries_the_arm_s_own_detail(world, make_agent):
    agent = make_agent(Script())
    arm, status = agent.skills.arm, agent.skills.arm.status
    arm.detail = "segment 2/4: fingertip +x [0.3, 0.0, 0.005] outside the box"
    arm.status = lambda: {**status(), "arm_status": "OUTSIDE_SAFETY_BOX"}
    out = agent._failed("没抓住")
    assert out["error"] == "超出安全区" and out["detail"] == arm.detail
    arm.status = status  # the arm moves fine now: an old detail is not passed on
    assert "detail" not in agent._failed("没抓住")


def test_settle_stops_on_an_arm_fault_and_never_raises(world, make_agent):
    s = Script({"tool_calls": [call("pick", target="红色方块")]}, {"content": "拿起来了。"})
    agent = make_agent(s)
    status = agent.skills.arm.status

    def collided():
        st = status()
        if agent.skills.holding:
            st["arm_status"] = "COLLISION_OCCURRED"
        return st

    agent.skills.arm.status = collided
    agent.skills.release_at = lambda target, yaw=None: pytest.fail("moved after a collision")
    reply = agent.handle("把红色方块拿起来")
    assert "碰撞防护触发" in reply and "还拿着" in reply and agent.skills.holding
    agent.skills.arm.status = status

    def broken(target, yaw=None):
        raise RuntimeError("CAN bus down")

    agent.skills.release_at = broken
    s.queue.append({"content": "好的。"})
    reply = agent.handle("好了吗")  # a hardware exception in the put-down: reported, not raised
    assert "还拿着" in reply and "CAN bus down" in reply


def test_llm_failure_after_a_pick_still_puts_it_down(world, make_agent):
    class Dies(Script):
        def __call__(self, url, headers, body, timeout):
            if not self.queue:
                raise TimeoutError("LLM timed out")
            return super().__call__(url, headers, body, timeout)

    agent = make_agent(Dies({"tool_calls": [call("pick", target="红色方块")]}))
    with pytest.raises(TimeoutError):
        agent.handle("把红色方块递给我")
    assert not agent.skills.holding and agent.log[-1].action == "place:user"
    np.testing.assert_allclose(world.arm.joint_angles(), agent.skills.poses["park"], atol=0.01)


@pytest.mark.parametrize("utterance, reply, overhear", [("先别动", "好的，不动。", False), ("晚上吃什么", "<忽略>", True)])
def test_no_settle_for_stop_words_or_chatter(world, make_agent, utterance, reply, overhear):
    agent = make_agent(Script({"content": reply}), overhear=overhear)
    q = world.arm.joint_angles().copy()  # ready, not park: a settle would move it
    agent.handle(utterance)
    np.testing.assert_allclose(world.arm.joint_angles(), q)


def test_point_while_holding_still_puts_it_down(world, make_agent):
    s = Script({"tool_calls": [call("pick", target="红色方块"), call("point", cid="c2", target="黄色方块")]}, {"content": "在这儿。"})
    agent = make_agent(s)
    reply = agent.handle("拿着红色方块指一下黄色方块")
    assert [r["ok"] for r in tool_results(s)] == [True, True]
    assert not agent.skills.holding and "放到你面前的桌上" in reply


def test_user_zone_does_not_move_with_a_longer_reach(make_agent, monkeypatch):
    """DDC_REACH_M widens the reach, not the table: "near me" and the 3x3 grid stay where r_max 0.42 put them."""
    from ddc.skills import Workspace

    agent = make_agent(Script())
    before = agent._grid((0, 0), user=True), agent._grid((1, -1))
    monkeypatch.setenv("DDC_REACH_M", "0.50")
    agent.skills.ws = Workspace()
    assert agent.skills.ws.r_max == 0.50
    for a, b in zip(before, (agent._grid((0, 0), user=True), agent._grid((1, -1)))):
        np.testing.assert_allclose(a, b)
    np.testing.assert_allclose(agent._grid((0, 0)), [(0.15 + 0.42) / 2, 0.0])


def test_full_user_zone_says_where_it_went_instead(make_agent):
    from ddc.perception import Located
    from ddc.world import Segment

    agent = make_agent(Script())
    assert agent.run_tool("pick", {"target": "红色方块"})["ok"]
    zone = agent._grid((0, 0), user=True)
    board = Segment(Located(np.array([*zone, 0.01]), 0.01, 100, 0.40, 0.14, 0.0), (0, 0, 1, 1), None, np.zeros(14), area=1e-3)
    with agent.world.changed:  # a board across the whole user zone (observe would take it for the green block it covers)
        agent.world._add(board, "t", 0.0)
    res = agent.run_tool("place", {"where": "user"})
    assert res["ok"] and res["note"].startswith("用户区已满，改放在桌面")
    # Past the zone: nearest the user's seat first, not the zone's centre (that ring reached as far to the arm's side
    # as to the user's: real-owner's RDK box that did not fit went to the arm's side).
    spots, part = agent._where("user", "Z", np.array([0.3, 0.0, 0.02]))
    rest = spots[len(part):]
    # Two spots as far from the zone's centre, one towards the user (image down = +x), one towards the arm.
    first = {k: int(np.argmin(np.linalg.norm(rest - (zone + (0.035 * k, 0.10)), axis=1))) for k in (1, -1)}
    assert first[1] < first[-1]


def test_grasp_post_condition_ignores_what_the_object_uncovered(make_agent):
    """Review of 2026-12-05 (seed 7): a screwdriver lifted off the RDK box; on the next look the uncovered box
    took the screwdriver's id by distance, so "still there", put back, reported a miss. Now the object is held
    before the look, and only a look-alike as tall on most of its old mask counts as still there."""
    import copy

    from ddc.perception import Located
    from ddc.world import Segment

    agent = make_agent(Script())
    w = agent.world
    w.tracks.clear()

    def seg(cols, colour, top, length):
        m = np.zeros((40, 60), bool)
        m[10:20, cols[0] : cols[1]] = True
        app = np.zeros(14)
        app[colour] = 1.0
        return Segment(Located(np.array([0.30, 0.0, top]), top, 100, length, 0.02, 0.0), (cols[0], 10, cols[1], 20), m, app, area=1e-3)

    class Fast:  # the fast layer, fed by hand
        seconds = 0.0

        def __init__(self):
            self.next = []

        def step(self):
            return w.observe(self.next, "t", frame=object())

    agent.fast = Fast()
    box, screwdriver = seg((5, 55), 13, 0.05, 0.16), seg((15, 45), 0, 0.08, 0.15)
    agent.fast.next = [box, screwdriver]
    _, k = agent.fast.step()
    before = copy.copy(w.get(k))
    w.hold(k)
    agent.fast.next = [seg((5, 55), 13, 0.05, 0.16)]  # lifted: only the box shows, also where the screwdriver lay
    assert agent._still_there(before) is None and w.held == k
    agent.fast.next = [box, seg((15, 45), 0, 0.08, 0.15)]  # the fingers took something else: it is still there
    assert agent._still_there(before) is not None


def test_wrist_overview_looks_from_the_scan_pose_and_ends_parked(world, make_agent):
    """--overview wrist: the utterance's look is taken from the scan pose (fresh every time), the utterance still
    ends parked, and no look is taken from the park pose (the camera on the arm would see something else)."""
    agent = make_agent(Script({"content": "好的。"}, {"content": "好的。"}))
    agent.scan_pose = "scan"
    looks = []

    class Fast:
        seconds = 0.0

        def step(self):
            looks.append(world.arm.joint_angles())
            return []

        def maybe_step(self):
            raise AssertionError("a scan look is always fresh")

    agent.fast = Fast()
    for _ in range(2):
        agent.handle("你好")
    assert len(looks) == 2
    for q in looks:
        np.testing.assert_allclose(q, agent.skills.poses["scan"], atol=0.01)
    np.testing.assert_allclose(world.arm.joint_angles(), agent.skills.poses["park"], atol=0.01)


def test_close_up_match_by_projection():
    """抓前近景复检 finds the object again by where its points from the global view project in the close-up frame."""
    from ddc.agent import _projected_match
    from ddc.interfaces import CameraIntrinsics, RGBDFrame
    from ddc.perception import Located
    from ddc.world import Segment

    K = CameraIntrinsics(100, 80, 100.0, 100.0, 49.5, 39.5)
    frame = RGBDFrame(np.zeros((80, 100, 3), np.uint8), np.full((80, 100), 0.2, np.float32), K, 0.0)
    T = np.eye(4)  # camera = base frame: points 0.2 m in front
    def seg(cols):
        m = np.zeros((80, 100), bool)
        m[30:50, cols[0]:cols[1]] = True
        return Segment(Located(np.zeros(3), 0.02, 100), (cols[0], 30, cols[1], 50), m, np.zeros(14), area=1e-3)
    left, right = seg((10, 30)), seg((60, 80))
    u, v = np.meshgrid(np.arange(62, 78), np.arange(32, 48))
    pts = K.deproject(u.ravel(), v.ravel(), np.full(u.size, 0.2))  # the object's points from the far view land on `right`
    assert _projected_match([left, right], pts, frame, T) is right
    assert _projected_match([left], pts, frame, T) is None  # not seen close up: the caller keeps the far view
    assert _projected_match([], pts, frame, T) is None


@pytest.mark.skipif(not (__import__("ddc.yoloe", fromlist=["ONNX_PATH"]).ONNX_PATH.exists()), reason="YOLOE ONNX not fetched")
def test_close_up_replaces_the_global_geometry_before_the_grasp():
    from ddc.backend import open_rig
    from ddc.world import YoloeFastPerception
    from ddc.yoloe import YoloeDetector

    rig = open_rig("sim", scene="real")
    try:
        rig.world.settle(0.3)
        det, view, T = YoloeDetector(), rig.cameras["wrist"], rig.T_base_wrist()
        skills = Skills(rig.arm, view, T, det, wrist=view, poses=poses.load(), T_base_wrist=T)
        agent = Agent(skills, LLM("http://llm.invalid/v1", "k", "m"))
        agent.fast, agent.scan_pose = YoloeFastPerception(agent.world, view, det, T, rig.arm, skills.ws), "scan"
        events = []
        agent.world.listeners.append(events.append)
        agent._perceive("test")
        truth = rig.world.object_pose("phillips_screwdriver")[:2, 3]
        t = min(agent.world.objects(), key=lambda t: np.linalg.norm(t.position[:2] - truth))
        far = agent._points(t)
        agent._close_up(t)
        assert t.id in agent._close and agent._points(t) is agent._close[t.id][1] is not far
        assert any(e["kind"] == "refined" and e["id"] == t.id for e in events)
        np.testing.assert_allclose(np.median(agent._points(t)[:, :2], axis=0), np.median(far[:, :2], axis=0), atol=0.02)
        agent._perceive("test")  # a new global look: its own points again
        assert agent._points(t) is not agent._close[t.id][1]
    finally:
        rig.close()


class CountingFast:
    """Fast layer stand-in: records the joints of every look."""

    seconds = 0.0

    def __init__(self, arm):
        self.arm, self.looks = arm, []

    def step(self):
        self.looks.append(self.arm.joint_angles())
        return []

    maybe_step = step


def test_scan_mode_never_moves_the_arm_to_look_when_it_must_not(world, make_agent):
    """Review R1: in wrist-scan mode the look (a move to the scan pose) is skipped for a stop word, overheard
    chatter, an e-stop, an arm fault and anything in the hand; overheard speech looks once a tool shows it was for us."""
    from ddc.agent import IGNORE

    agent = make_agent(Script({"content": "好的，停了。"}, {"content": IGNORE},
                              {"tool_calls": [call("look")]}, {"content": "桌上没东西。"}))
    agent.scan_pose, agent.fast = "scan", CountingFast(world.arm)
    q0 = world.arm.joint_angles()
    agent.handle("停一下")
    assert agent.fast.looks == [] and np.allclose(world.arm.joint_angles(), q0, atol=1e-3)
    agent.overhear = True
    agent.handle("他们在聊午饭")  # not for us
    assert agent.fast.looks == [] and np.allclose(world.arm.joint_angles(), q0, atol=1e-3)
    agent.handle("小臂，桌上有什么")  # the model calls look: meant for us, look first
    assert len(agent.fast.looks) == 1
    np.testing.assert_allclose(agent.fast.looks[0], agent.skills.poses["scan"], atol=0.01)
    agent.overhear = False
    for block, undo in ((lambda: world.arm.stop(), world.arm.resume),
                        (lambda: setattr(world.arm, "arm_status", "COLLISION_OCCURRED"), lambda: setattr(world.arm, "arm_status", "NORMAL")),
                        (lambda: setattr(agent.skills, "holding", True), lambda: setattr(agent.skills, "holding", False))):
        block()
        agent._perceive("test")
        undo()
    assert len(agent.fast.looks) == 1  # none of the three looked


def test_scan_mode_post_grasp_check_does_not_carry_the_object_to_the_scan_pose(world, make_agent):
    import copy

    from ddc.perception import Located
    from ddc.world import Segment

    agent = make_agent(Script())
    agent.scan_pose, agent.fast = "scan", CountingFast(world.arm)
    m = np.zeros((10, 10), bool)
    m[2:5, 2:5] = True
    (k,) = agent.world.observe([Segment(Located(np.array([0.3, 0.1, 0.04]), 0.04, 100, 0.04, 0.04), (2, 2, 5, 5), m, np.ones(14) / 14, area=1e-3)], "t", full=False)
    before = copy.copy(agent.world.get(k))
    agent.world.hold(k)
    assert agent._still_there(before) is None and agent.fast.looks == []  # gripper width (L1's grasp) only


def test_close_up_never_takes_a_look_alike_neighbour(world, make_agent):
    """Review R1: the close-up finds the object only where its own points project; a neighbour's mask (a second
    tape) is not taken, the global view's geometry stays."""
    from ddc.perception import Located
    from ddc.world import Segment

    agent = make_agent(Script())
    wrist = agent.skills.wrist
    agent.skills.T_base_wrist = wrist.true_pose  # the sim's own camera pose: this test is about matching, not calibration
    offered = []

    class NeighbourOnly(CountingFast):
        min_area = 50

        def masks(self, rgb, max_share=None):
            frame, masks, names = wrist.read_segmented(names=True)
            out = [mm for mm, n in zip(masks, names) if n != "red_block" and mm.sum() >= 50]
            offered.extend(out)
            return out

    agent.fast = NeighbourOnly(world.arm)
    p = world.object_pose("red_block")[:3, 3]
    (k,) = agent.world.observe([Segment(Located(np.array([p[0], p[1], 0.04]), 0.04, 100, 0.04, 0.04), (0, 0, 1, 1), None,
                                        np.ones(14) / 14, area=1.6e-3)], "t", full=False)
    t = agent.world.get(k)
    before = t.position.copy()
    agent._close_up(t)
    assert offered  # neighbours were in the close-up frame
    assert k not in agent._close and np.allclose(t.position, before)


def test_wrist_mode_user_axes_are_the_overhead_calibration_axes_and_a_turned_view_is_shown_upright(world, make_agent):
    from ddc.backend import open_rig

    rig = open_rig("sim")
    try:
        R = rig.T_base_overhead()[:3, :3]
    finally:
        rig.close()
    agent = make_agent(Script())
    agent.scan_pose = "scan"
    for got, v in zip(agent._user_axes(), (R[:, 0], R[:, 1])):
        np.testing.assert_allclose(got, v[:2] / np.linalg.norm(v[:2]), atol=0.05)
    # The resolver sees the scan view turned round so left / right are the user's.
    from ddc.perception import Located
    from ddc.world import Segment

    seen = {}

    class Resolver:
        def pick(self, rgb, dets, q, closeups=None):
            seen.update(rgb=rgb, bbox=dets[0].bbox)
            return [(0, "左边那个")]

    rgb = np.zeros((40, 60, 3), np.uint8)
    rgb[0, 0] = 255
    m = np.zeros((40, 60), bool)
    m[2:6, 3:9] = True
    T = np.eye(4)
    T[:3, :3] = [[0, -1, 0], [-1, 0, 0], [0, 0, -1]]  # image right = base -y, image down = base -x: turned round
    from ddc.interfaces import CameraIntrinsics, RGBDFrame

    frame = RGBDFrame(rgb, np.ones((40, 60), np.float32), CameraIntrinsics(60, 40, 50.0, 50.0, 29.5, 19.5), 0.0)
    agent.world.observe([Segment(Located(np.array([0.3, 0.0, 0.02]), 0.02, 100, 0.04, 0.04), (3, 2, 9, 6), m, np.ones(14) / 14, area=1e-3)],
                        "t", frame=frame, T_base_cam=T)
    agent.resolver = Resolver()
    assert agent._resolve("左边那个")
    assert seen["rgb"][39, 59, 0] == 255 and seen["bbox"] == (51, 34, 57, 38)


def test_pick_retries_with_the_grasp_networks_grip_after_a_miss(make_agent, monkeypatch):
    """The first try is geometry's best grip and the network is not asked; after a miss the next try is an untried
    grip of the grasp network (source "net"). Without the network (its source gives nothing) every try is
    geometry's, as before."""
    import ddc.agent as agent_mod

    calls = []

    def network(pts, others):
        calls.append(1)

        class Hint:  # one grip on the middle at 50 degrees: geometry's own yaws are multiples of 15
            seeds = [(pts[:, :2].mean(0), np.radians(50))]

            def order(self, cands):
                return [c for c in cands if c.source == "net"] + [c for c in cands if c.source != "net"]

        return Hint()

    for source in (network, lambda *_: None):
        monkeypatch.setattr(agent_mod.planning, "candidate_source", source)
        calls.clear()
        s = Script({"tool_calls": [call("pick", target="绿色")]}, {"content": "没抓住。"})
        agent = make_agent(s)
        tries = []
        monkeypatch.setattr(agent.skills, "grasp", lambda p, w, yaw, *a, **k: tries.append((np.array(p), yaw, len(calls))) or False)
        agent.handle("拿起绿色的")
        assert tool_results(s)[0]["reason"] == "grasp_missed" and len(tries) == 3
        yaws_15 = [abs(np.sin(12 * y)) < 1e-6 for _, y, _ in tries]  # on geometry's 15-degree yaw grid
        assert yaws_15[0] and tries[0][2] == 0  # the first try: geometry, the network not even run
        if source is network:
            assert not yaws_15[1] and abs(np.sin(tries[1][1] - np.radians(50))) < 1e-6 and calls  # then the network's
        else:
            assert all(yaws_15)


def test_auto_park_off_still_puts_down_but_does_not_park(world, make_agent):
    s = Script({"tool_calls": [call("pick", target="红色方块")]}, {"content": "拿起来了。"})
    agent = make_agent(s, auto_park=False)
    real, why = agent._perceive, []
    agent._perceive = lambda w, *a, **k: (why.append(w), real(w, *a, **k))[1]
    reply = agent.handle("把红色方块拿起来")
    assert "没能留在手里" in reply and not agent.skills.holding  # put-down still runs
    assert np.max(np.abs(world.arm.joint_angles() - agent.skills.poses["park"])) > 0.05 and "settle" not in why


def test_env_switches_default_and_validation(monkeypatch):
    from ddc import agent as A
    monkeypatch.delenv("DDC_PICK_CONFIDENT", raising=False)
    monkeypatch.delenv("DDC_AUTO_PARK", raising=False)
    assert A._env_confident() == 0.5 and A.CONFIDENT == 0.5 and A._env_auto_park() is True
    monkeypatch.setenv("DDC_PICK_CONFIDENT", "0.2")
    monkeypatch.setenv("DDC_AUTO_PARK", "off")
    assert A._env_confident() == 0.2 and A._env_auto_park() is False
    for k, v in (("DDC_PICK_CONFIDENT", "1.5"), ("DDC_AUTO_PARK", "maybe")):
        monkeypatch.setenv(k, v)
        with pytest.raises(ValueError):
            (A._env_confident if k == "DDC_PICK_CONFIDENT" else A._env_auto_park)()


def test_view_sends_the_outlined_picture_as_a_user_message_and_crops_a_region(world, make_agent):
    s = Script({"tool_calls": [call("look")]}, {"tool_calls": [call("view", cid="c2", region="A")]}, {"content": "看到了。"})
    agent = make_agent(s)
    agent.handle("看看 A")
    view = tool_results(s)[-1]
    assert view["ok"] and "_image" not in view and "A" in view["ids_in_view"] and view["age_s"] is not None
    last = s.requests[-1]["messages"]
    # The zoom follows the tool results (a tool message carries text only) and is the one image in context: the
    # whole-table view the utterance came with became text, and no new one is laid over the zoom.
    assert last[-1]["role"] == "user" and last[-1]["content"][0]["text"] == "（view 看到的画面）"
    assert sum(p.get("type") == "image_url" for m in last if isinstance(m["content"], list) for p in m["content"]) == 1
    look = tool_results(s)[0]
    assert agent.run_tool("view", {})["note"].startswith("每轮已经附了")  # the per-round view covers the whole table
    red = next(o["id"] for o in look["objects"] if o["name"] == "red")
    res = agent.run_tool("view", {"region": red})
    img = res["_image"]
    assert max(img.shape[:2]) <= 800 and red in res["ids_in_view"]
    h, w = img.shape[:2]
    c = img[h // 3 : 2 * h // 3, w // 3 : 2 * w // 3].reshape(-1, 3).astype(int)
    assert np.mean((c[:, 0] > 120) & (c[:, 1] < 80) & (c[:, 2] < 80)) > 0.3  # the red block fills the middle of the crop
    x, y, _ = world.object_pose("red_block")[:3, 3]
    box = agent.run_tool("view", {"region": f"{x - 0.03:.3f},{y - 0.03:.3f},{x + 0.03:.3f},{y + 0.03:.3f}"})
    assert box["ok"] and red in box["ids_in_view"] and len(box["ids_in_view"]) < len(look["objects"])
    assert not agent.run_tool("view", {"region": "Z"})["ok"] and not agent.run_tool("view", {"camera": "side"})["ok"]
    assert not agent.run_tool("view", {"camera": "wrist"})["ok"]  # no wrist extrinsics outside world mode
    agent.skills.T_base_wrist = lambda: world.cameras["wrist"].true_pose()
    wrist = agent.run_tool("view", {"camera": "wrist"})
    assert wrist["ok"] and wrist["_image"].shape[2] == 3


def test_history_is_a_bounded_timeline_per_object(make_agent):
    from ddc.world import EVENTS_KEPT

    agent = make_agent(Script())
    agent.run_tool("look", {})
    w = agent.world
    k = w.objects()[0].id
    w.hold(k)
    w.release(k, w.get(k).position + [0.05, 0, 0])
    res = agent.run_tool("history", {"id": k})
    assert [e["kind"] for e in res["events"]] == ["new", "held", "placed"] and all(e["id"] == k for e in res["events"])
    assert res["events"][-1]["position_m"][0] > res["events"][0]["position_m"][0]
    assert agent.run_tool("history", {"id": w.get(k).name})["events"] == res["events"]  # by name too
    t, name = w.get(k), w.get(k).name
    t.name = ""
    with w.changed:  # an event from before it had a name (the fast layer's "new" while the namer is still at it)
        w._emit("changed", t)
    t.name = name
    assert agent.run_tool("history", {"id": name})["events"][-1]["kind"] == "changed"
    assert not agent.run_tool("history", {"id": "Z"})["ok"]
    with w.changed:
        for _ in range(EVENTS_KEPT + 5):
            w._emit("changed", w.get(k))
    assert len(w.events) == EVENTS_KEPT and w.events[-1]["version"] == w.version
    latest = agent.run_tool("history", {})["events"]
    assert len(latest) == 30 and all(e["kind"] == "changed" for e in latest)


@pytest.fixture
def wide_reach_env(monkeypatch):  # before make_agent, whose Skills reads the environment when built
    monkeypatch.setenv("DDC_REACH_M", "0.50")
    monkeypatch.setenv("DDC_USER_ZONE_X", "0.43")


def test_user_zone_x_env_moves_the_zone(wide_reach_env, world, make_agent):
    agent = make_agent(Script())
    np.testing.assert_allclose(agent._grid((0, 0), user=True)[0], 0.43)
    assert agent.run_tool("pick", {"target": "红色方块"})["ok"]
    assert agent.run_tool("place", {"where": "user"})["ok"]
    world.settle(0.3)
    assert world.object_pose("red_block")[0, 3] >= 0.40  # default zone x 0.365: it lands at 0.36


def test_user_zone_x_default_and_range(make_agent, monkeypatch):
    from ddc.skills import Workspace

    np.testing.assert_allclose(make_agent(Script())._grid((0, 0), user=True)[0], 0.365)
    for bad in ("0.28", "0.51"):  # below the grid centre; past the default reach 0.50
        monkeypatch.setenv("DDC_USER_ZONE_X", bad)
        with pytest.raises(ValueError):
            Workspace()


def test_one_spoken_preface_before_the_first_tool(make_agent):
    order = []
    s = Script({"content": "我先看一下桌上有什么。", "tool_calls": [call("look")]}, {"content": "还要再看", "tool_calls": [call("look", cid="c2")]}, {"content": "桌上有三块方块。"})
    agent = make_agent(s, on_preface=lambda t: order.append(("preface", t)), on_think=lambda t: order.append(("think", t)),
                       on_tool_start=lambda n, a: order.append(("tool", n)))
    assert agent.handle("桌上有什么") == "桌上有三块方块。"
    assert order == [("preface", "我先看一下桌上有什么。"), ("tool", "look"), ("think", "还要再看"), ("tool", "look")]
    # no content with the first call: the fixed phrase for that tool; no tools: no preface
    order.clear()
    agent.llm = LLM("http://llm.invalid/v1", "k", "m", transport=Script({"tool_calls": [call("recall", question="进度")]}, {"content": "没有记录。"}, {"content": "你好。"}))
    agent.handle("进度到哪了")
    agent.handle("你好")
    assert order[:2] == [("preface", "我想想。"), ("tool", "recall")] and sum(k == "preface" for k, _ in order) == 1


# 12-06 on the board (read-only, SDK engine), to 「桌上有什么」: right on screen, wrong out loud
BOARD_REPLY = ("听得见哈。我这边现在只能看不能动，桌上摆的是这些：米色板材，位置 (0.59, -0.04, 0.22) 米；白色木板，位置 (0.59, 0.06, 0.22) 米；"
               "透明塑料盒 C，位置 (0.54, -0.09, 0.15) 米；黑色喇叭，位置 (0.56, 0.18, 0.04) 米；……还有一小片 H，我不太确定它是不是白色纸片，位置 (0.60, 0.03, 0.22) 米。")


def test_the_spoken_part_comes_before_the_detail_mark():
    assert split_reply("桌上有三样东西，要我细说吗？\n详情：A 剪刀 (0.31, 0.12) 米") == ("桌上有三样东西，要我细说吗？", "A 剪刀 (0.31, 0.12) 米")
    assert split_reply("剪刀在你右手边。") == ("剪刀在你右手边。", "")
    assert spoken("桌上有三样东西。详情：A 剪刀") == "桌上有三样东西。"


def test_speech_drops_coordinates_confidences_and_ids():
    out = spoken(BOARD_REPLY)
    assert out == "听得见哈。我这边现在只能看不能动，桌上摆的是这些：米色板材；白色木板；透明塑料盒；黑色喇叭；……还有一小片，我不太确定它是不是白色纸片。"
    assert not any(c.isdigit() for c in out)
    assert spoken("剪刀（置信 0.6）在你右手边，PCB 板在它左边，一共三样。") == "剪刀在你右手边，PCB 板在它左边，一共三样。"
    assert spoken("就在这儿，位置：(0.31, 0.12)。") == "就在这儿。"
    assert spoken("（0.31，0.12）米") == ""  # nothing left to say


def test_native_reply_keeps_the_detail_for_the_screen(world, make_agent):
    s = Script({"content": "红色方块在桌子中间。\n详情：A 红色方块 (0.31, 0.02) 米"})
    reply = make_agent(s).handle("红色方块在哪")
    speech, detail = split_reply(reply)
    assert speech.startswith("红色方块在桌子中间。") and detail == "A 红色方块 (0.31, 0.02) 米"


class CatalogStub:
    """Catalog fast layer stand-in: ``changed_at`` as the height map sets it; ``settle`` is one catalog call, which
    sees the tracked object wherever ``at`` says (None: not seen)."""

    seconds = 0.0

    def __init__(self, world, k, at):
        self.world, self.k, self.at, self.calls = world, k, at, 0
        self.changed_at = -np.inf

    def step(self):
        return []

    maybe_step = step

    def settle(self, timeout=0.0):
        import time

        from ddc.perception import Located
        from ddc.world import Segment

        self.calls += 1
        if self.at is not None:
            m = np.zeros((10, 10), bool)
            m[2:5, 2:5] = True
            seg = Segment(Located(np.array(self.at, float), 0.04, 100, 0.045, 0.04), (2, 2, 5, 5), m, np.ones(14) / 14, area=1e-3)
            self.world.observe([seg], "catalog", full=False, assign=[self.k])
            self.world.tracks[self.k].last_seen = time.time()
        return True


def _moved_charger(agent, monkeypatch, seen_at):
    """G 充电头 last seen at (0.35, -0.185), then the bench changed (the owner moved it); close-up confirms nothing."""
    import time

    from ddc.perception import Located
    from ddc.planning import GraspCandidate
    from ddc.world import Segment

    m = np.zeros((10, 10), bool)
    m[2:5, 2:5] = True
    (k,) = agent.world.observe([Segment(Located(np.array([0.35, -0.185, 0.03]), 0.04, 100, 0.045, 0.04), (2, 2, 5, 5), m,
                                        np.ones(14) / 14, area=1e-3)], "catalog", full=False)
    t = agent.world.get(k)
    t.name, t.name_confidence, t.pending, t.last_seen = "充电头", 0.95, False, time.time() - 1.0
    agent.fast = CatalogStub(agent.world, k, seen_at)
    agent.fast.changed_at = time.time()
    monkeypatch.setattr(agent, "_close_up", lambda t: None)  # 近景只认出一部分: not confirmed
    monkeypatch.setattr(agent, "_grasp_plan", lambda t, n=3, net=False: [GraspCandidate(t.position.copy(), 0.04, (n - 3) * 0.8, 0.0)])  # another yaw per try
    tries, said = [], []
    monkeypatch.setattr(agent.skills, "grasp", lambda p, w, yaw, *a, **kw: tries.append(np.array(p)) or False)
    agent.on_preface = said.append
    return k, tries, said


def test_pick_relooks_at_a_target_moved_since_it_was_seen(make_agent, monkeypatch):
    """Real 12-06 run 20261206-201921 u003: the owner moved the charger after we put it down; close-up could not
    confirm it and the grasp went to where it had been, closing on the box wall. Now an unconfirmed target last
    seen before the bench changed is looked at again (a blocking catalog call) and resolved anew before any grasp,
    and a miss makes where it was stale, so every next try looks again too."""
    agent = make_agent(Script())
    k, tries, said = _moved_charger(agent, monkeypatch, seen_at=(0.37, 0.06, 0.03))
    out = agent._t_pick(k)
    assert out["reason"] == "grasp_missed" and len(tries) == 3
    assert all(np.linalg.norm(p[:2] - (0.37, 0.06)) < 0.01 for p in tries)  # never at the old place
    assert agent.fast.calls == 3  # one fresh look before each try: the change, then each miss
    assert said == ["它好像被挪了，我重新看一下"] * 3


def test_pick_never_grasps_blind_when_the_moved_target_is_not_seen_again(make_agent, monkeypatch):
    agent = make_agent(Script())
    k, tries, said = _moved_charger(agent, monkeypatch, seen_at=None)
    out = agent._t_pick(k)
    assert out["ok"] is False and out["reason"] == "moved" and tries == [] and agent.fast.calls == 2


class ViewsFast(CountingFast):
    """Catalog stand-in for the multi-view snapshot: records the joints of every view taken and the views merged."""

    def __init__(self, arm):
        super().__init__(arm)
        self.views, self.merged = [], None

    def start_view(self, name):
        self.views.append((name, self.arm.joint_angles()))
        return {"name": name}

    def refresh_views(self, views, done=None):
        self.merged = [v["name"] for v in views]


def test_multi_view_snapshot_takes_three_views_and_ends_at_the_scan_pose(world, make_agent):
    """主人 12-07「也做多视角」: the scan pose, joint 1 +24 and -24 deg (tidy_desk's left / right), back at the scan pose."""
    agent = make_agent(Script(), scan_views_deg=24.0)
    agent.scan_pose, agent.fast = "scan", ViewsFast(world.arm)
    agent._perceive("test", snapshot=True)
    q0 = agent.skills.poses["scan"]
    assert [n for n, _ in agent.fast.views] == agent.fast.merged == ["center", "left", "right"]
    for (_, q), d in zip(agent.fast.views, (0.0, 24.0, -24.0)):
        np.testing.assert_allclose(q, q0 + np.radians([d, 0, 0, 0, 0, 0]), atol=0.01)
    np.testing.assert_allclose(agent.fast.looks[-1], q0, atol=0.01)  # the step after: at the scan pose again
    np.testing.assert_allclose(world.arm.joint_angles(), q0, atol=0.01)


def test_multi_view_snapshot_skips_a_side_move_that_fails(world, make_agent):
    agent = make_agent(Script(), scan_views_deg=24.0)
    agent.scan_pose, agent.fast = "scan", ViewsFast(world.arm)
    move_j, calls = world.arm.move_j, []

    def flaky(q, *a, **kw):
        calls.append(q)
        if len(calls) == 2:  # after the move to the scan pose: the first side move (left)
            raise RuntimeError("joint 1 limit")
        return move_j(q, *a, **kw)

    world.arm.move_j = flaky
    agent._perceive("test", snapshot=True)
    assert agent.fast.merged == ["center", "right"]  # the look goes on with the views it has
    np.testing.assert_allclose(world.arm.joint_angles(), agent.skills.poses["scan"], atol=0.01)


def test_one_view_unless_asked(world, make_agent):
    agent = make_agent(Script())
    assert agent.scan_views_deg == 0.0  # default profile: the single scan-pose look as before
    agent.scan_pose, agent.fast = "scan", ViewsFast(world.arm)
    agent._perceive("test", snapshot=True)
    assert agent.fast.views == [] and agent.fast.merged is None and len(agent.fast.looks) == 1
