"""DDC_AGENT_ENGINE=sdk: the OpenAI Agents SDK engine against a scripted model, streamed as SSE (no network)."""

import json

import httpx2 as httpx  # openai 3 is on httpx2
import numpy as np

from ddc.sdk_engine import STOPPED, TOO_LONG, SdkEngine, chunks
from tests.test_agent import Script, call, make_agent  # noqa: F401 - make_agent is a fixture
from tests.test_world import fast, world_agent  # noqa: F401 - fixtures


def sse(msg: dict) -> bytes:
    """An assistant message as a chat-completions stream: its text in small pieces first, then its tool calls."""
    base = {"id": "x", "object": "chat.completion.chunk", "created": 0, "model": "m"}
    deltas = [{"role": "assistant", "content": msg["content"][i:i + 4]} for i in range(0, len(msg.get("content") or ""), 4)]
    deltas += [{"tool_calls": [{"index": i, **c}]} for i, c in enumerate(msg.get("tool_calls") or [])]
    out = [{**base, "choices": [{"index": 0, "delta": d, "finish_reason": None}]} for d in deltas]
    out.append({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls" if msg.get("tool_calls") else "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}})
    return "".join(f"data: {json.dumps(c, ensure_ascii=False)}\n\n" for c in out).encode() + b"data: [DONE]\n\n"


def sdk(agent, script, on_request=None):
    """Put the SDK engine on ``agent``, its model calls answered by ``script``; ``on_request(n)`` runs before the n-th answer."""

    def handle(request):
        n = len(script.requests)
        if on_request:
            on_request(n)
        msg = script(str(request.url), {}, json.loads(request.content), 60)["choices"][0]["message"]
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse(msg))

    agent.sdk = SdkEngine(agent, httpx.MockTransport(handle))
    return agent


def images(req):
    return [p for m in req["messages"] if isinstance(m.get("content"), list) for p in m["content"] if p.get("type") == "image_url"]


def test_chunks_cut_at_punctuation_or_twenty_characters():
    assert chunks("好的，我看一下") == (["好的，"], "我看一下")
    assert chunks("一二三四五六七八九十一二三四五六七八九十一二") == (["一二三四五六七八九十一二三四五六七八九十"], "一二")
    assert chunks("在这儿。") == (["在这儿。"], "")


def test_tools_run_in_order_and_the_preface_comes_first(world, make_agent):
    s = Script({"content": "我先指一下。", "tool_calls": [call("point", target="红色方块")]},
               {"content": "还要看一眼。", "tool_calls": [call("look", "c2")]}, {"content": "在这儿，我正指着它。"})
    order = []
    agent = sdk(make_agent(s, on_preface=lambda t: order.append(("preface", t)), on_think=lambda t: order.append(("think", t)),
                           on_tool=lambda n, a, r: order.append(("tool", n))), s)
    assert agent.handle("红色方块在哪？指给我看") == "在这儿，我正指着它。"
    assert order == [("preface", "我先指一下。"), ("tool", "point"), ("think", "还要看一眼。"), ("tool", "look")]
    tools = [json.loads(m["content"]) for m in s.requests[-1]["messages"] if m["role"] == "tool"]
    assert tools[0] == {"ok": True, "id": "A"} and [m["role"] for m in s.requests[0]["messages"]][0] == "system"
    assert s.requests[0]["stream"] and s.requests[0].get("parallel_tool_calls") is False
    assert agent._history[-2:] == [{"role": "user", "content": "红色方块在哪？指给我看"}, {"role": "assistant", "content": "在这儿，我正指着它。"}]
    assert agent.summary["llm"]["agent"]["n"] == 3  # the hooks count model calls like RunLog.transport


def test_speech_streams_the_first_words_before_the_tool_then_the_reply(world, make_agent):
    s = Script({"content": "好的，我先看一下桌上有什么东西再告诉你吧。", "tool_calls": [call("look")]}, {"content": "看到了。"})
    order = []
    agent = make_agent(s, on_preface=lambda t: order.append(("preface", t)), on_tool=lambda n, a, r: order.append(("tool", n)))
    agent.on_speech_chunk = lambda t: order.append(("say", t))
    sdk(agent, s).handle("桌上有什么")
    assert order == [("say", "好的，"), ("say", "我先看一下桌上有什么东西再告诉你吧。"), ("preface", "好的，我先看一下桌上有什么东西再告诉你吧。"),
                     ("tool", "look"), ("say", "看到了。")]
    order.clear()  # no tools: the streamed words are the reply, not spoken twice
    s.queue.append({"content": "你好呀。"})
    assert agent.handle("你好") == "你好呀。" and order == [("say", "你好呀。")]


def test_each_model_call_carries_one_image_and_a_failed_motion_that_moved_looks_again(world, world_agent, monkeypatch):
    s = Script({"tool_calls": [call("pick", target="A")]}, {"tool_calls": [call("pick", "c2", target="不存在的东西")]}, {"content": "没拿到。"})
    agent = sdk(world_agent(s), s)
    agent.fast.period = 0
    views, whys = [], []
    view_parts, perceive = agent._view_parts, agent._perceive
    monkeypatch.setattr(agent, "_view_parts", lambda: (views.append(agent.world.frame_seq), view_parts())[1])
    monkeypatch.setattr(agent, "_perceive", lambda why, **kw: (whys.append(why), perceive(why, **kw))[1])
    real = agent.skills.arm.joint_angles
    angles = [real(), real() + 0.5]  # the first pick moves the arm and fails; the second moves nothing
    monkeypatch.setattr(agent.skills.arm, "joint_angles", lambda: angles.pop(0) if angles else real())
    monkeypatch.setattr(agent, "run_tool", lambda name, args: {"ok": False, "error": "没夹住"})
    agent.handle("把 A 拿给我")
    assert [len(images(r)) for r in s.requests] == [1, 1, 1]
    assert s.requests[0]["messages"][-1]["content"][0]["text"] == "把 A 拿给我"  # the first view rides on the utterance
    assert "最新" in s.requests[1]["messages"][-1]["content"][0]["text"]  # later ones at the end
    assert whys.count("pick") == 1 and len(views) == 2  # one look after the motion that moved, none after the one that did not


def test_a_sentence_mid_run_joins_after_the_current_tool(world, make_agent):
    s = Script({"content": "好，我去指。", "tool_calls": [call("point", target="红色方块")]},
               {"content": "好，换蓝色。", "tool_calls": [call("point", "c2", target="蓝色方块")]}, {"content": "指好了。"})
    tools = []
    agent = make_agent(s, on_tool=lambda n, a, r: tools.append(a["target"]))
    sdk(agent, s, on_request=lambda n: n == 0 and agent.sdk.interject("换成蓝色的"))
    assert agent.handle("指一下红色方块") == "指好了。"
    assert tools == ["红色方块", "蓝色方块"]  # the tool in hand finished; the model then heard the new sentence
    second = s.requests[1]["messages"]
    assert second[-1]["role"] == "user" and second[-1]["content"][0] == {"type": "text", "text": "换成蓝色的"}  # with the newest view
    assert any(m["role"] == "tool" for m in second)
    assert [m["content"] for m in agent._history if m["role"] == "user"][-2:] == ["指一下红色方块", "换成蓝色的"]
    assert not agent.sdk.interject("太晚了")  # no run going


def test_estop_ends_the_run_at_once(world, make_agent):
    s = Script({"content": "我去拿。", "tool_calls": [call("pick", target="红色方块")]}, {"content": "不该再问。"})
    tools = []
    agent = make_agent(s, on_tool=lambda n, a, r: tools.append(n))
    sdk(agent, s, on_request=lambda n: (agent.m.stop(), agent.sdk.halt()))
    assert agent.handle("把红色方块拿给我") == STOPPED
    assert tools == [] and len(s.requests) == 1


def test_too_many_rounds_is_the_native_reply(world, make_agent):
    s = Script(*({"tool_calls": [call("look", f"c{i}")]} for i in range(3)))
    agent = sdk(make_agent(s, max_steps=2), s)
    assert agent.handle("一直看").startswith(TOO_LONG)
    assert np.isfinite(agent.summary["total_s"])


def test_only_the_spoken_part_is_said_without_numbers(world, make_agent):
    from tests.test_agent import BOARD_REPLY

    s = Script({"content": BOARD_REPLY + "\n详情：A 米色板材 (0.59, -0.04, 0.22) 米"})
    said = []
    agent = make_agent(s)
    agent.on_speech_chunk = said.append
    reply = sdk(agent, s).handle("桌上有什么")  # streamed: the first response is the reply
    assert "详情：A 米色板材" in reply
    text = "".join(said)
    assert "米色板材" in text and "白色纸片" in text and not any(c.isdigit() for c in text) and "详情" not in text
    said.clear()  # after a tool: the reply is chunked at the end
    s.queue += [{"content": "我看一下。", "tool_calls": [call("look")]}, {"content": "剪刀 B 在你右手边，位置 (0.31, 0.12) 米。\n详情：B 剪刀"}]
    agent.handle("剪刀在哪")
    assert "".join(said).rstrip("，。") == "我看一下。剪刀在你右手边"  # chunked: the clause with the coordinates says nothing
