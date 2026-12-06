"""World model: tracking, the fast layer on MuJoCo segmentation, the slow-layer namer, the Agent reading
the world model, and the run log. No network: models are scripted."""

import json
import threading
import time

import numpy as np
import pytest

from ddc import poses, trace
from ddc.agent import LLM, Agent
from ddc.perception import Located
from ddc.runlog import RunLog
from ddc.skills import Skills
from ddc.world import MISS_LIMIT, FastPerception, Namer, Segment, WorldModel

BODIES = ("red_block", "blue_cylinder", "green_block", "yellow_block")
NAMES = {"red_block": "红色方块", "blue_cylinder": "蓝色圆柱", "green_block": "绿色长方块", "yellow_block": "黄色方块"}


def seg(x, y, colour=0, area=400):
    app = np.zeros(14)
    app[colour] = 1.0
    mask, square = np.zeros((240, 240), bool), np.zeros((20, 20), bool)
    square.flat[:area] = True
    r, c = int((y + 0.3) * 400), int(x * 400)  # 400 px/m, like a camera looking straight down
    mask[r : r + 20, c : c + 20] = square
    return Segment(Located(np.array([x, y, 0.04]), 0.04, area, 0.04, 0.04, 0.0), (c, r, c + 20, r + 20), mask, app, np.zeros((8, 8, 3), np.uint8), area=area * 1e-6)


def test_tracking_keeps_ids_moves_adds_and_drops():
    w = WorldModel()
    events = []
    w.listeners.append(events.append)
    assert w.observe([seg(0.30, 0.10, 0), seg(0.25, -0.12, 5)], "f1") == ["A", "B"]
    assert all(t.pending for t in w.objects())
    v = w.version
    assert w.observe([seg(0.301, 0.10, 0), seg(0.25, -0.12, 5)], "f2") == ["A", "B"]  # still: same ids, nothing to log
    assert w.version == v
    assert w.observe([seg(0.32, 0.10, 0), seg(0.25, -0.12, 5)], "f3") == ["A", "B"]  # nudged 2 cm
    assert w.version == v  # one look could be jitter...
    w.observe([seg(0.32, 0.10, 0), seg(0.25, -0.12, 5)], "f3b")
    assert events[-1]["kind"] == "moved" and events[-1]["id"] == "A"  # ...the next one agrees
    np.testing.assert_allclose(w.get("A").position[:2], (0.32, 0.10))
    assert w.observe([seg(0.32, 0.10, 0), seg(0.25, -0.12, 5), seg(0.40, 0.0, 9)], "f4")[2] == "C"  # new object, new id
    for i in range(MISS_LIMIT):  # B taken away
        w.observe([seg(0.32, 0.10, 0), seg(0.40, 0.0, 9)], f"g{i}")
    assert w.get("B") is None and events[-1]["kind"] == "gone"
    assert w.observe([seg(0.25, -0.12, 5)], "h", full=False) == ["B"]  # put back: same id, its name kept
    assert events[-1]["kind"] == "back"
    w.set_name("C", w.tracks["C"].rev, "黄色方块", confidence=0.9, by="t")
    assert w.observe([seg(0.20, 0.20, 9)], "i", full=False) == ["C"]  # carried far by hand: found by appearance
    assert w.get("C").pending and events[-1]["kind"] == "moved"  # and its name is checked again
    assert w.set_name("C", 0, "旧名字") is False  # a name for the object as it was is dropped


def test_object_swapped_in_place_is_named_again():
    w = WorldModel()
    events = []
    w.listeners.append(events.append)
    w.observe([seg(0.30, 0.10, 0)], "f1")
    w.set_name("A", 0, "红色胶带", confidence=0.95)
    assert w.observe([seg(0.30, 0.10, 7)], "f2") == ["A"]  # red tape out, black tape in, same spot
    t = w.get("A")
    assert t.pending and t.rev == 1 and events[-1]["kind"] == "changed"
    assert w.set_name("A", 0, "红色胶带") is False  # the old name cannot come back
    w.set_name("A", 1, "黑色胶带", confidence=0.9)
    assert w.observe([seg(0.30, 0.10, 7, area=100)], "f3") == ["A"] and not w.get("A").pending  # partly hidden: no false alarm


def test_hidden_object_keeps_its_id_from_a_look_alike():
    w = WorldModel()
    w.observe([seg(0.30, 0.10, 0)], "f1")
    w.set_name("A", 0, "黑色螺丝刀", confidence=0.95)
    assert w.observe([seg(0.10, -0.20, 0)], "f2", hidden=lambda t: True) == ["B"]  # A behind the arm, a twin elsewhere
    np.testing.assert_allclose(w.get("A").position[:2], (0.30, 0.10))
    assert w.observe([seg(0.30, 0.10, 0), seg(0.10, -0.20, 0)], "f3") == ["A", "B"]


def test_partly_hidden_object_keeps_its_geometry():
    w = WorldModel()
    w.observe([seg(0.30, 0.10, 0, area=400)], "f1")
    w.observe([seg(0.315, 0.10, 0, area=120)], "f2")  # the arm covers most of it
    np.testing.assert_allclose(w.get("A").position[:2], (0.30, 0.10))
    w.observe([seg(0.31, 0.10, 0, area=320)], "f3", hidden=lambda t: True)  # a fifth, with the arm right above it
    np.testing.assert_allclose(w.get("A").position[:2], (0.30, 0.10))
    for f in ("f4", "f5"):  # nothing in front: the full view counts (1 cm off: smoothed in, no jump)
        w.observe([seg(0.31, 0.10, 0, area=320)], f, hidden=lambda t: False)
    np.testing.assert_allclose(w.get("A").position[:2], (0.31, 0.10), atol=0.003)


def test_visible_end_of_a_mostly_hidden_long_tool_is_that_tool():
    w = WorldModel()
    pliers = seg(0.25, 0.22, 3, area=400)
    pliers.located.length = 0.13
    w.observe([pliers], "f1")
    assert w.observe([seg(0.20, 0.235, 3, area=30)], "f2") == ["A"]  # only the handle end shows past the arm
    np.testing.assert_allclose(w.get("A").position[:2], (0.25, 0.22))


def test_uncovered_end_far_from_the_centre_is_not_a_new_object():
    """8080 console 2026-12-05: the arm hovering over a screwdriver left only its shaft tip in view, 14 cm
    from the handle the object's position sits on, and a phantom "J" appeared next to D."""
    w = WorldModel()
    whole = seg(0.25, -0.06, 0)
    whole.mask[:] = False
    whole.mask[60:66, 40:200] = True  # a long thin tool across the view
    whole.located.length, whole.area = 0.10, 960e-6  # footprint of the handle only (top face)
    w.observe([whole], "f1")
    tip = seg(0.25, 0.08, 0, area=60)
    tip.mask[:] = False
    tip.mask[60:66, 180:190] = True  # only its far end shows
    assert w.observe([tip], "f2", hidden=lambda t: True) == ["A"] and len(w.objects()) == 1
    np.testing.assert_allclose(w.get("A").position[:2], (0.25, -0.06))  # a piece: geometry kept
    assert w.observe([tip], "f3", full=False) == ["B"]  # nothing in front of A: a far piece is something else


def test_hold_and_release_move_without_renaming():
    w = WorldModel()
    w.observe([seg(0.30, 0.10, 0)], "f1")
    w.set_name("A", 0, "红色方块", confidence=0.9)
    w.hold("A")
    for i in range(MISS_LIMIT + 1):
        w.observe([], f"f{i}")  # not on the table while held, and that is fine
    assert w.get("A") is not None and w.held == "A"
    w.release("A", np.array([0.36, 0.0, 0.04]))
    t = w.get("A")
    assert not t.pending and t.name == "红色方块" and w.held is None
    np.testing.assert_allclose(t.position[:2], (0.36, 0.0))
    assert w.observe([seg(0.365, 0.0, 0)], "f9") == ["A"]  # the fast layer confirms the spot


@pytest.fixture
def fast(world):
    world.settle(0.3)
    cam = world.cameras["overhead"]
    w = WorldModel()
    return w, FastPerception(w, cam.read_segmented, cam.true_pose(), arm=world.arm)


def test_segmentation_fast_layer_gives_geometry_but_no_names(world, fast):
    w, fp = fast
    frame, masks = world.cameras["overhead"].read_segmented()
    assert all(isinstance(m, np.ndarray) and m.dtype == bool for m in masks) and len(masks) == 4  # masks only
    assert sorted(fp.step()) == ["A", "B", "C", "D"]
    for t in w.objects():
        assert t.pending and t.name == "" and t.category == "" and t.name_confidence == 0.0
        assert t.source.startswith("seg@")
        truth = min(BODIES, key=lambda b: np.linalg.norm(world.object_pose(b)[:2, 3] - t.position[:2]))
        assert np.linalg.norm(world.object_pose(truth)[:2, 3] - t.position[:2]) < 0.01
    blob = json.dumps([vars(t) for t in w.objects()], default=lambda o: None)
    assert not any(b in blob or b.split("_")[0] in blob for b in BODIES)
    v = w.version
    fp.step()
    assert w.version == v  # nothing moved: no churn


class FakeNamer:
    """Stands in for qwen4-max: names tiles from a queue, records every call."""

    model = "fake-vl"

    def __init__(self, names, delay=0.0):
        self.names, self.calls, self.delay = names, [], delay

    def _ask(self, rgb, prompt):
        time.sleep(self.delay)
        if (gate := getattr(self, "gate", None)) is not None:
            assert gate.wait(10)
        n = int(prompt.split("numbered 1 to ")[1].split(".")[0])
        self.calls.append((rgb.shape, n))
        return json.dumps([{"id": i + 1, "name": self.names.pop(0), "category": "积木", "color": "红", "confidence": 0.9} for i in range(n)])


def test_namer_names_only_pending_objects_in_one_call(fast):
    w, fp = fast
    fp.step()
    w.set_name("A", 0, "已知物体", confidence=0.8)
    vlm = FakeNamer(["一", "二", "三"])
    namer = Namer(w, vlm)
    namer.name_batch([(t.id, t.rev, t.crop) for t in w.pending()])
    assert len(vlm.calls) == 1 and vlm.calls[0][1] == 3  # one image, three tiles
    assert not w.pending() and w.get("A").name == "已知物体"
    t = w.get("B")
    assert sorted(w.get(k).name for k in "BCD") == ["一", "三", "二"]
    assert t.name == "一" and t.category == "积木" and t.attributes == {"color": "红"} and t.named_by == "namer:fake-vl"
    namer.start()  # nothing pending: the thread makes no call
    assert w.wait_named(0.5)
    namer.close()
    assert len(vlm.calls) == 1


def test_unparsable_namer_reply_keeps_objects_pending(fast):
    from ddc.vlm import VLMError

    w, fp = fast
    fp.step()

    class Hiccup(FakeNamer):
        def _ask(self, rgb, prompt):
            return "sorry, network hiccup"

    with pytest.raises(VLMError):
        Namer(w, Hiccup([])).name_batch([(t.id, t.rev, t.crop) for t in w.pending()])
    assert len(w.pending()) == 4 and all(t.name == "" for t in w.objects())  # Namer._loop retries them


def name_from_truth(world, w):
    for t in w.pending():
        truth = min(BODIES, key=lambda b: np.linalg.norm(world.object_pose(b)[:2, 3] - t.position[:2]))
        w.set_name(t.id, t.rev, NAMES[truth], confidence=0.9, by="truth")


class Resolver:
    def __init__(self, pick=None):
        self.queries, self._pick = [], pick

    def pick(self, rgb, dets, query, closeups=None):
        self.queries.append(query)
        return self._pick(dets) if self._pick else []


class Script:
    def __init__(self, *messages):
        self.queue, self.requests = list(messages), []

    def __call__(self, url, headers, body, timeout):
        self.requests.append(json.loads(json.dumps(body)))
        return {"choices": [{"message": self.queue.pop(0)}], "usage": {"prompt_tokens": 10, "completion_tokens": 2}}


def call(name, cid="c1", **args):
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}


@pytest.fixture
def world_agent(world, fast, tmp_path):
    w, fp = fast
    cam = world.cameras["overhead"]

    class NoDetector:
        def detect(self, rgb, query):
            pytest.fail("world mode asked the on-demand detector")

    skills = Skills(world.arm, cam, cam.true_pose(), NoDetector(), wrist=world.cameras["wrist"], poses=poses.load(tmp_path / "none.json"))

    def make(script, resolver=None, runlog=None):
        rl = runlog or RunLog()
        agent = Agent(skills, LLM("http://llm.invalid/v1", "secret-key", "m", transport=rl.transport("agent", script)),
                      world=w, fast=fp, resolver=resolver or Resolver(lambda d: pytest.fail("resolve called")), runlog=rl)
        w.listeners.append(rl.world)
        return agent

    fp.step()
    name_from_truth(world, w)
    return make


def test_look_reads_the_world_model_and_the_prompt_lists_it(world, world_agent):
    s = Script({"tool_calls": [call("look")]}, {"content": "桌上有四样东西。"})
    agent = world_agent(s)
    agent.handle("桌上有什么")
    res = json.loads(s.requests[-1]["messages"][-1]["content"])
    assert sorted(o["name"] for o in res["objects"]) == sorted(NAMES.values())
    assert all(o["name_confidence"] == 0.9 and len(o["size_cm"]) == 3 for o in res["objects"])
    system = s.requests[0]["messages"][0]["content"]
    if agent.snapshots:  # snapshot mode: an honest list of what is in view now, no planning in the note (look plans)
        assert "现在看得见的" in system and "红色方块" in system and "编号会变" in system and "编号跨轮不变" not in system
        assert all("can_pick" in o for o in res["objects"])
    else:
        assert "世界模型（版本" in system and "红色方块" in system and "能抓" in system


def test_unmatched_description_is_resolved_once_and_written_back(world, world_agent):
    def blue(dets):
        return [(next(i for i, d in enumerate(dets) if d.label == "蓝色圆柱"), "蓝色圆柱")]

    r = Resolver(blue)
    agent = world_agent(Script(), resolver=r)
    cyl = next(t for t in agent.world.objects() if t.name == "蓝色圆柱")
    cyl.pending, cyl.rev = True, cyl.rev + 1  # the namer has not got to it yet
    res = agent.run_tool("look", {"query": "圆的那个"})
    assert r.queries == ["圆的那个"] and [o["name"] for o in res["objects"]] == ["蓝色圆柱"]
    assert agent.run_tool("look", {"query": "红色方块"})["objects"][0]["name"] == "红色方块"  # a name match needs no call
    assert r.queries == ["圆的那个"]
    assert agent.run_tool("point", {"target": "圆的那个"})["ok"] and len(r.queries) == 2
    blue_id = res["objects"][0]["id"]
    assert agent.world.get(blue_id).name_confidence < 0.5  # the pick prompt gives no confidence: stay under the gate
    assert agent.run_tool("pick", {"target": "圆的那个"})["need_confirm"]


def test_description_fitting_several_objects_asks_which(world, world_agent):
    agent = world_agent(Script())  # resolve must not be called: the names already say there are two
    q0 = world.arm.joint_angles().copy()
    res = agent.run_tool("pick", {"target": "方块"})
    assert res["need_confirm"] and not res["ok"]
    assert sorted(c["name"] for c in res["candidates"]) == ["红色方块", "绿色长方块", "黄色方块"]
    np.testing.assert_allclose(world.arm.joint_angles(), q0)  # did not move
    assert len(agent.run_tool("look", {"query": "方块"})["objects"]) == 3


def test_resolve_overwrites_a_name_nobody_was_sure_of(world, world_agent):
    agent = world_agent(Script(), resolver=Resolver(lambda dets: [(0, "电烙铁")]))
    t = agent.world.objects()[0]
    agent.world.set_name(t.id, t.rev, "没认出的物体", confidence=0.0)
    assert agent.run_tool("look", {"query": "烙铁"})["objects"][0]["id"] == t.id
    assert agent.world.get(t.id).name == "电烙铁"


def test_hand_over_then_place_keeps_the_world_model_true(world, world_agent):
    s = Script(
        {"tool_calls": [call("pick", target="红色方块")]},
        {"tool_calls": [call("place", cid="c2", where="user")]},
        {"content": "给你了。"},
    )
    agent = world_agent(s)
    red = next(t.id for t in agent.world.objects() if t.name == "红色方块")
    agent.handle("把红色方块递给我")
    assert [r["ok"] for r in (json.loads(m["content"]) for m in s.requests[-1]["messages"] if m["role"] == "tool")] == [True, True]
    world.settle(0.5)
    t = agent.world.get(red)
    assert sorted(o.id for o in agent.world.objects()) == ["A", "B", "C", "D"]  # nothing phantom while it was in the hand
    assert t.name == "红色方块" and not t.pending and agent.world.held is None
    np.testing.assert_allclose(t.position[:2], world.object_pose("red_block")[:2, 3], atol=0.015)


def test_held_object_is_not_new_and_hidden_ones_are_not_gone(world, world_agent):
    agent = world_agent(Script())
    red = next(t.id for t in agent.world.objects() if t.name == "红色方块")
    assert agent.run_tool("pick", {"target": red})["ok"]
    for _ in range(MISS_LIMIT + 1):
        agent.fast.step()
    # The raised arm hides one block from the overhead camera: still on the bench, not gone.
    assert sorted(o.id for o in agent.world.objects()) == ["A", "B", "C", "D"] and agent.world.held == red


def test_run_log_files_and_trace(world, world_agent, tmp_path, capsys):
    rl = RunLog(tmp_path / "run")
    s = Script({"content": "看看", "tool_calls": [call("look")]}, {"content": "有四样。"})
    agent = world_agent(s, runlog=rl)
    agent.fast.period = 0  # the fixture just ran the fast layer; this utterance must run it again
    agent.world.tracks["A"].pending, agent.world.tracks["A"].rev = True, 1  # one still being named
    fake = FakeNamer(["新名字"])
    fake.gate = threading.Event()  # the namer answers only once look is waiting for it
    wait_named = agent.world.wait_named
    agent.world.wait_named = lambda t: (fake.gate.set(), wait_named(t))[1]
    namer = Namer(agent.world, fake).start()
    agent.handle("桌上有什么")
    namer.close()
    run = tmp_path / "run"
    events = [json.loads(line) for line in (run / "events.jsonl").read_text().splitlines()]
    if agent.snapshots:  # the world rebuilt from the utterance's look and from settle's, each right before it
        steps = [e["step"] for e in events]
        assert [steps[i + 1] for i, x in enumerate(steps) if x == "snapshot"] == ["perceive", "perceive"]
        events = [e for e in events if e["step"] != "snapshot"]
    assert [e["step"] for e in events] == ["user", "perceive", "agent_image", "preface", "tool_start", "wait_naming", "tool", "tool", "perceive", "reply", "summary"]
    assert all(e["utterance_id"] == "u001" for e in events)
    assert events[-1]["llm"]["agent"]["n"] == 2 and "对话模型 2 次" in events[-1]["text"] and agent.summary == {k: v for k, v in events[-1].items() if k not in ("ts", "utterance_id", "step")}
    assert (run / events[4]["frame"]).exists() and (run / events[6]["frame"]).exists()
    llm = [json.loads(line) for line in (run / "llm.jsonl").read_text().splitlines()]
    agent_calls = [c for c in llm if c["purpose"] == "agent"]
    assert len(agent_calls) == 2 and agent_calls[0]["usage"] == {"prompt_tokens": 10, "completion_tokens": 2}
    sent = [c["request"][1]["content"][2]["file"] for c in agent_calls]
    assert (run / sent[0]).suffix == ".jpg" and sent[0] == sent[1]  # the agent's view, saved as sent, once for both calls
    assert "secret-key" not in (run / "llm.jsonl").read_text()
    world_log = [json.loads(line) for line in (run / "world.jsonl").read_text().splitlines()]
    assert any(e["kind"] == "named" and e["name"] == "新名字" for e in world_log)
    trace.main([str(run), "u001"])
    out = capsys.readouterr().out
    assert "user: 桌上有什么" in out and "LLM[agent]" in out and "-> look" in out and "summary: 耗时" in out and "named A 新名字" in out
    trace.main([str(run)])
    assert "u001  桌上有什么" in capsys.readouterr().out


def test_each_round_carries_only_the_newest_labelled_view(world, world_agent, monkeypatch):
    import base64

    import cv2

    def images(req):
        return [p["image_url"]["url"] for m in req["messages"] if isinstance(m["content"], list) for p in m["content"] if p["type"] == "image_url"]

    s = Script({"tool_calls": [call("look")]}, {"content": "有四样。"}, {"content": "好的。"})
    agent = world_agent(s)
    agent.fast.period = 0
    agent.handle("桌上乱不乱")
    first = s.requests[0]["messages"][-1]
    assert first["role"] == "user" and first["content"][0]["text"] == "桌上乱不乱" and len(images(s.requests[0])) == 1
    jpg = cv2.imdecode(np.frombuffer(base64.b64decode(images(s.requests[0])[0].split(",", 1)[1]), np.uint8), cv2.IMREAD_COLOR)
    assert jpg.shape[1] <= 640
    agent.world.frame_seq += 1  # a new look mid-utterance (as after a failed motion): the next round gets that view only
    agent._attach_view(msgs := json.loads(json.dumps(s.requests[0]["messages"])))
    assert len(images({"messages": msgs})) == 1 and msgs[-2]["content"][2] == {"type": "text", "text": "（之前的画面已省略）"}
    assert msgs[-1]["role"] == "user" and "最新" in msgs[-1]["content"][0]["text"]
    agent.world.frame_seq -= 1
    labels = []
    monkeypatch.setattr("ddc.agent.numbered", lambda rgb, dets, ls: (labels.extend(ls), rgb)[1])
    agent._attach_view([{"role": "user", "content": "x"}])
    assert sorted(labels) == sorted(t.id for t in agent.world.objects())  # the world model's ids, as in the list
    monkeypatch.setenv("DDC_AGENT_IMAGE", "off")
    agent.handle("好的")
    assert images(s.requests[-1]) == [] and s.requests[-1]["messages"][-1]["content"] == "好的"
    assert "俯拍图" in s.requests[0]["messages"][0]["content"] and "俯拍图" not in s.requests[-1]["messages"][0]["content"]


def test_a_failed_tool_that_moved_nothing_does_not_look_again(world, world_agent):
    s = Script({"tool_calls": [call("pick", target="不存在的东西")]}, {"content": "没找到。"})
    agent = world_agent(s, resolver=Resolver())  # the vision model finds nothing
    whys = []
    perceive = agent._perceive
    agent._perceive = lambda why, *a, **kw: (whys.append(why), perceive(why, *a, **kw))[1]
    agent.handle("把不存在的东西拿给我")
    assert not json.loads(s.requests[-1]["messages"][-1]["content"])["ok"] and "pick" not in whys


def test_printed_text_is_parsed_strictly_listed_and_survives_a_rename(world, world_agent):
    from ddc.vlm import parse_names

    def text_of(v):
        return parse_names(json.dumps([{"id": 1, "name": "x", "text": v}]), 1)[0]["attributes"].get("text")

    assert text_of(" RDK X5 ") == "RDK X5"
    assert [text_of(v) for v in (" ", "5", "无", "N/A", "none", "未知", ["RDK", "X5"], None)] == [None] * 8
    agent = world_agent(Script())
    t = agent.world.objects()[0]
    agent.world.set_name(t.id, t.rev, "黑色包装盒", category="容器", attributes={"text": "RDK X5"}, confidence=0.8)
    assert [o["text"] for o in agent.run_tool("look", {"query": "黑色包装盒"})["objects"]] == ["RDK X5"]
    agent.world.set_name(t.id, t.rev, "开发板盒", confidence=0.4, by="resolve")  # resolve renames only
    assert agent.world.get(t.id).attributes == {"text": "RDK X5"} and agent.world.get(t.id).category == "容器"


def test_resolve_sends_the_namers_closeups_as_a_second_image(world, world_agent):
    seen = []

    class R:
        def pick(self, rgb, dets, query, closeups=None):
            seen.append((rgb.shape, closeups))
            return []

    agent = world_agent(Script(), resolver=R())
    agent.run_tool("look", {"query": "不存在的东西"})
    assert seen and seen[0][1] is not None and seen[0][1].shape[0] >= 192  # tiles of 192 px, not the 640x360 view


def test_jitter_is_not_a_move_a_push_is_one():
    """Console 2026-12-06: 952 of 983 world events were "moved", median shift 2.2 cm, nothing touched. A mask that takes
    in a part and drops it again flips the position back and forth: no move, and the position stays put. A real
    3 cm push is one move, confirmed by the second look."""
    w = WorldModel()
    events = []
    w.listeners.append(lambda e: events.append(e["kind"]))
    w.observe([seg(0.30, 0.10)], "f0")
    rng = np.random.default_rng(0)
    for i in range(40):
        dx, dy = (0.02 if i % 2 else -0.02, 0.0) + rng.normal(0, 0.002, 2)  # +-2 cm flips plus mm jitter
        w.observe([seg(0.30 + dx, 0.10 + dy)], f"f{i}")
    assert "moved" not in events
    np.testing.assert_allclose(w.get("A").position[:2], (0.30, 0.10), atol=0.01)
    for i in range(3):
        w.observe([seg(0.33, 0.10 + 0.001 * i)], f"p{i}")  # pushed 3 cm
    assert events.count("moved") == 1
    np.testing.assert_allclose(w.get("A").position[:2], (0.33, 0.10), atol=0.003)


def _teleport(world, body, xyz):
    adr = world.model.joint(f"{body}_free").qposadr[0]
    world.data.qpos[adr : adr + 3] = xyz
    world.data.qvel[:] = 0
    world.settle(0.5)


def _results(s):
    return [json.loads(m["content"]) for m in s.requests[-1]["messages"] if m["role"] == "tool"]


@pytest.fixture
def snapshot_agent(world, world_agent, monkeypatch):
    """world_agent in snapshot mode, with the namer standing in: whatever a look leaves unnamed is named from the truth."""
    monkeypatch.delenv("DDC_WORLD_MEMORY", raising=False)

    def make(script, **kw):
        agent = world_agent(script, **kw)
        assert agent.snapshots
        step = agent.fast.step
        agent.fast.step = lambda: (ids := step(), name_from_truth(world, agent.world))[0]
        return agent

    return make


def test_snapshot_a_ghost_does_not_survive_an_utterance(world, world_agent, snapshot_agent):
    """Real 12-06: a 白色卡片 seen once stayed in the world and blocked a free 斜口钳. Now each utterance starts from the
    current frame: an object nothing in it shows is gone."""
    s = Script({"tool_calls": [call("look")]}, {"content": "有四样。"})
    agent = snapshot_agent(s)
    w = agent.world
    with w.changed:
        k = w._add(Segment(Located(np.array([0.33, -0.15, 0.02]), 0.02, 400, 0.085, 0.055, 0.0), (0, 0, 1, 1), None, np.zeros(14)), "ghost", 0.0)
        w._set_name(w.tracks[k], "白色卡片", confidence=0.9)
    agent.handle("桌上有什么")
    (look,) = _results(s)
    assert sorted(o["name"] for o in look["objects"]) == sorted(NAMES.values()) and w.get(k) is None
    assert sorted(t.id for t in w.objects()) == ["A", "B", "C", "D"]  # the unmoved ones kept their ids


def test_snapshot_a_moved_object_is_picked_where_it_is_now(world, snapshot_agent):
    s = Script({"tool_calls": [call("pick", target="红色方块")]}, {"tool_calls": [call("place", cid="c2", where="user")]}, {"content": "给你了。"})
    agent = snapshot_agent(s)
    old = next(t for t in agent.world.objects() if t.name == "红色方块")
    _teleport(world, "red_block", [*(old.position[:2] + [0.0, -0.08]), 0.03])  # moved by hand between utterances
    now = world.object_pose("red_block")[:2, 3].copy()
    grasps = []
    grasp = agent.skills.grasp
    agent.skills.grasp = lambda point, *a, **kw: (grasps.append(np.array(point)), grasp(point, *a, **kw))[1]
    agent.handle("把红色方块递给我")
    assert [r["ok"] for r in _results(s)] == [True, True]
    assert np.linalg.norm(grasps[0][:2] - now) < 0.02  # where it is now, not where the world had it
    assert agent.world.get(old.id) is None or np.linalg.norm(agent.world.get(old.id).position[:2] - old.position[:2]) > 0.05


def test_snapshot_keeps_the_held_object(world, snapshot_agent):
    agent = snapshot_agent(Script())
    red = next(t.id for t in agent.world.objects() if t.name == "红色方块")
    assert agent.run_tool("pick", {"target": red})["ok"]
    agent._perceive("test", snapshot=True)
    assert agent.world.held == red and agent.world.get(red) is not None and agent.world.get(red).name == "红色方块"
    assert sorted(t.id for t in agent.world.objects()) == ["A", "B", "C", "D"]  # held + the three still on the bench


def test_snapshot_history_is_the_name_list_diff(world, snapshot_agent):
    s = Script({"tool_calls": [call("history")]}, {"tool_calls": [call("look", cid="c2")]}, {"content": "少了黄色方块。"})
    agent = snapshot_agent(s)
    agent._perceive("before", snapshot=True)  # the previous snapshot: all four
    _teleport(world, "yellow_block", [1.5, 1.5, 0.05])  # someone took it away
    agent.handle("桌上少了什么")
    hist, look = _results(s)
    assert hist["少了"] == {"黄色方块": 1} and hist["多了"] == {} and hist["before"]["黄色方块"] == 1
    assert "events" not in hist and "黄色方块" not in hist["now"]
    assert look["changes"].startswith("少了 黄色方块")
    assert "少了 黄色方块" in s.requests[0]["messages"][0]["content"]  # the prompt's note says it too


def test_snapshot_height_map_kept_only_over_moves_that_touch_nothing(world, snapshot_agent):
    """The mid-level tools' height map keeps cells the hand hides (their last reading) within a run of moves that touch
    nothing (move_tcp / nudge / point / go_pose); any other action starts it afresh from the current frame."""
    agent = snapshot_agent(Script())
    red = next(t for t in agent.world.objects() if t.name == "红色方块")
    x, y = red.position[:2]
    before = agent.run_tool("height_at", {"x": x, "y": y})["top_m"]
    assert before > 0.02
    hm = agent._hmap
    res, _, _ = agent._tool_step("move_tcp", {"x": x, "y": y, "z": 0.16, "override": "true", "reason": "test"}, 1, None)  # over it: the hand hides it from above
    assert res["ok"] and agent._hmap is hm, res  # a snapshot, the height map kept
    assert agent.run_tool("height_at", {"x": x, "y": y})["top_m"] == pytest.approx(before, abs=0.005)  # still known under the hand
    agent._perceive("push", snapshot=True)  # an action that may have moved things: afresh
    assert agent._hmap is not hm


def test_snapshot_waits_while_holding(world, snapshot_agent):
    """After a pick the arm (and what it holds) hangs over the bench and hides part of it: no snapshot then; placing plans
    on the look from before the pick. The place (hand empty again) rebuilds the world."""
    s = Script({"tool_calls": [call("pick", target="红色方块")]}, {"tool_calls": [call("place", cid="c2", where="user")]}, {"content": "给你了。"})
    agent = snapshot_agent(s)
    whys = []
    snapshot = agent._snapshot
    agent._snapshot = lambda why, *a, **kw: (whys.append(why), snapshot(why, *a, **kw))[1]
    agent.handle("把红色方块递给我")
    assert [r["ok"] for r in _results(s)] == [True, True]
    assert whys == ["utterance", "place", "settle"]
