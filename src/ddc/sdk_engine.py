"""The conversation engine on the OpenAI Agents SDK (``DDC_AGENT_ENGINE=sdk``; ``native`` is ``Agent._handle``).

Same tools, world model, prompt and run log as the native loop (``Agent._begin`` / ``_prompt`` / ``_tool_step`` /
``_finish`` / ``_view_parts`` / ``_insert``); what the SDK adds is the streamed reply and stopping a run between turns:

- Speech: the words of a round's first model response stream out in chunks (``chunks``) through
  ``agent.on_speech_chunk(text)`` when it is set (the console's speech queue, T16); then every spoken word of the
  utterance goes through it, the final reply included, and the caller must not speak the returned reply again;
  ``on_preface`` then only shows the line.
  Without it, ``on_preface`` gets the whole line once the first tool call starts, as in the native loop.
  Later responses' words alongside tool calls go to ``on_think`` (shown, not spoken).
- ``interject(text)`` (another thread): the run stops after the current turn (the tool in hand finishes) and a new
  round goes on from the whole conversation plus ``text``. ``halt()``: the e-stop, after the arm's own stop.

Tools run on the thread that called ``handle``, inside the engine's own event loop (no ``to_thread``): the sim's
renderers and the console's previews belong to that thread. ``openai-agents`` is imported only by this module.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time

from agents import Agent as SdkAgent
from agents import FunctionTool, ModelSettings, OpenAIChatCompletionsModel, RunConfig, RunHooks, Runner, set_tracing_disabled
from agents.agent import ToolsToFinalOutputResult
from agents.exceptions import MaxTurnsExceeded
from agents.run_config import ModelInputData
from openai import AsyncOpenAI

from .agent import ack, split_reply, spoken, tool_schemas

set_tracing_disabled(True)

SPLIT = "。！？，!?,"  # a spoken chunk ends after one of these ...
CHUNK_MAX = 20  # ... or after this many characters
TOO_LONG = "抱歉，这件事我没能在限定步数内完成。"  # the native loop's reply after max_steps rounds
STOPPED = "好的，已经停下了。"


def chunks(buf: str) -> tuple[list[str], str]:
    """The complete spoken chunks at the front of ``buf``, and what is left to wait for."""
    out = []
    while True:
        if (cut := _cut(buf)) is None:
            return out, buf
        if c := buf[:cut].strip():
            out.append(c)
        buf = buf[cut:]


def _cut(buf: str) -> int | None:
    """Where the first chunk of ``buf`` ends; never inside brackets: a coordinate tuple stays whole for ``spoken``."""
    depth, bracket = 0, False
    for k, c in enumerate(buf):
        if c in "(（":
            depth, bracket = depth + 1, True
        elif c in ")）":
            depth -= 1
        elif depth <= 0 and c in SPLIT:
            return k + 1
        if k + 1 >= (3 * CHUNK_MAX if bracket else CHUNK_MAX):
            return k + 1
    return None


class SdkEngine:
    def __init__(self, agent, transport=None):
        """``transport``: an httpx2 async transport (openai 3 is on httpx2) for the model calls (tests); None: the network."""
        self.agent = agent
        self._loop = asyncio.new_event_loop()  # kept across utterances: the HTTP client's connection stays open
        llm = agent.llm
        http = None
        if transport is not None:
            import httpx2

            http = httpx2.AsyncClient(transport=transport)
        client = AsyncOpenAI(base_url=llm.base_url, api_key=llm.api_key, timeout=llm.timeout, http_client=http)
        self.model = OpenAIChatCompletionsModel(model=llm.model, openai_client=client)
        self._lock = threading.Lock()  # guards the four below against interject / halt from other threads
        self._said: list[str] | None = None  # what the user said this utterance, in order; None: no run going
        self._pending: list[str] = []
        self._halted = False
        self._result = None  # the streaming run

    # -- called from other threads -----------------------------------------------------------------
    def interject(self, text: str) -> bool:
        """A new sentence while a run is going: finish the current turn, then go on with it. False: no run going."""
        with self._lock:
            if self._said is None or self._halted:
                return False
            self._pending.append(text)
            if self._result is not None:
                self._loop.call_soon_threadsafe(self._result.cancel, "after_turn")
        return True

    def halt(self) -> None:
        """The e-stop: end the run at once (the motion itself is stopped out of band, ``Manipulator.stop``)."""
        with self._lock:
            if self._said is None:
                return
            self._halted = True
            if self._result is not None:
                self._loop.call_soon_threadsafe(self._result.cancel, "immediate")

    # -- the caller's thread -----------------------------------------------------------------------
    def run(self, utterance: str) -> str:
        with self._lock:
            self._said, self._pending, self._halted = [utterance], [], False
        try:
            return self._loop.run_until_complete(self._run(utterance))
        finally:
            with self._lock:
                self._said, self._result = None, None

    async def _run(self, utterance: str) -> str:
        a = self.agent
        a._begin(utterance)
        system, tools, self._image = a._prompt()
        self._n, self._view, self._seen, self._parts, self._stop = 0, None, None, None, None
        sdk_agent = SdkAgent(name="小臂", instructions=system, model=self.model, tools=[self._tool(t) for t in tool_schemas(tools)],
                             model_settings=ModelSettings(parallel_tool_calls=False), tool_use_behavior=self._stop_check)
        config = RunConfig(call_model_input_filter=self._with_view, tracing_disabled=True)
        hooks = _Hooks(a, system)
        items: list = [*a._history, {"role": "user", "content": utterance}]
        while True:
            result = Runner.run_streamed(sdk_agent, items, max_turns=a.max_steps, hooks=hooks, run_config=config)
            with self._lock:
                self._result = result
                if self._halted:
                    result.cancel("immediate")
                elif self._pending:  # said before this round started: stop after its first turn too
                    result.cancel("after_turn")
            voiced = ""
            try:
                voiced = await self._stream(result)
                reply = (str(result.final_output or "")).strip() or "好的。"
            except MaxTurnsExceeded:
                reply = TOO_LONG
            with self._lock:
                self._result = None
                more, self._pending = self._pending, []
                halted = self._halted
                if more and not halted:
                    self._said += more
            if halted:
                reply = STOPPED
                break
            if not more:
                break
            a._utterance = "\n".join(self._said)  # a stop word in any of it: the arm never moves to look
            a.runlog.event("interject", text="\n".join(more))
            items = result.to_input_list() + [{"role": "user", "content": t} for t in more]
        reply = a._finish(self._stop or reply, list(self._said))
        say = self._say()
        speech = split_reply(reply)[0]  # the detail after 详情： is shown only
        if say and speech:  # the rest of the reply: what the first response already spoke is not said twice
            out, tail = chunks(speech[len(voiced):] if voiced and speech.startswith(voiced) else speech)
            for c in [*out, tail.strip()]:
                if c:
                    self._speak(say, c)
        return reply

    def _say(self):
        a = self.agent
        return None if a.overhear else getattr(a, "on_speech_chunk", None)  # overheard: it may be the ignore mark

    def _speak(self, say, text: str) -> None:
        if text := spoken(text):
            self.agent.runlog.event("speech", text=text)
            say(text)

    async def _stream(self, result) -> str:
        """Consume the run's events: speech, preface, think. Returns the words already spoken of a final reply."""
        a, say = self.agent, self._say()
        first, text, fed, called, voiced = True, "", 0, False, ""  # first: this round's first model response; fed: its spoken part chunked
        async for ev in result.stream_events():
            if ev.type != "raw_response_event":
                continue
            d = ev.data
            if d.type == "response.output_text.delta":
                text += d.delta
                if first and say:
                    speech = split_reply(text)[0]
                    out, rest = chunks(speech[fed:])
                    fed = len(speech) - len(rest)
                    for c in out:
                        self._speak(say, c)
            elif d.type == "response.output_item.added" and getattr(d.item, "type", "") == "function_call" and not called:
                called = True
                if first:
                    line = text.strip() or ack(d.item.name)
                    a.runlog.event("preface", text=line)
                    if say:
                        if rest := (split_reply(text)[0][fed:].strip() if text.strip() else line):
                            self._speak(say, rest)
                    if a.on_preface:  # with on_speech_chunk: to show it only, its words are spoken already
                        a.on_preface(line)
                elif say and a._xsl and (line := split_reply(text)[0].strip()):  # teammate mode: a line before every flow
                    self._speak(say, line)
            elif d.type == "response.completed":
                if called and not first and text.strip():
                    a.runlog.event("think", text=text)
                    if a.on_think:
                        a.on_think(text)
                if first and say and not called:  # the first response is the final reply: spoken already
                    if rest := split_reply(text)[0][fed:].strip():
                        self._speak(say, rest)
                    voiced = split_reply(text.strip())[0]
                first, text, fed, called = False, "", 0, False
        return voiced

    def _tool(self, spec: dict) -> FunctionTool:
        f = spec["function"]

        async def invoke(ctx, raw: str) -> str:
            try:
                args = json.loads(raw or "{}")
            except json.JSONDecodeError:
                args = {}
            return self._call(f["name"], args)

        return FunctionTool(name=f["name"], description=f["description"], params_json_schema=f["parameters"],
                            on_invoke_tool=invoke, strict_json_schema=False)

    def _call(self, name: str, args: dict) -> str:
        a = self.agent
        if self._stop is not None:  # a tool asked to stop: no other call of that response runs
            return json.dumps({"ok": False, "error": self._stop}, ensure_ascii=False)
        with self._lock:
            heard = bool(self._pending)
        if heard and a._xsl:  # teammate mode: a sentence while the model chose this call; a flow takes up to 80 s
            a.runlog.event("skipped", name=name, args=args)
            return json.dumps({"ok": False, "error": "没有执行：用户刚说了新的话，先按他说的重新决定"}, ensure_ascii=False)
        self._n += 1
        result, self._view, img = a._tool_step(name, args, self._n, self._view)
        if img is not None:  # view()'s zoom is the image in context until the world changes
            self._parts, self._seen = a._image_parts(img, "（view 看到的画面）"), a.world.frame_seq
        if result.get("stop"):
            a._stopped, self._stop = True, result["error"]
        return json.dumps(result, ensure_ascii=False)

    def _stop_check(self, ctx, results) -> ToolsToFinalOutputResult:
        return ToolsToFinalOutputResult(is_final_output=self._stop is not None, final_output=self._stop)

    def _with_view(self, data) -> ModelInputData:
        """Before each model call: the newest overhead view (or view()'s zoom) as the one image, at the end."""
        md = data.model_data
        a = self.agent
        if not self._image:
            return md
        if a.world.frame_seq != self._seen:
            self._seen = a.world.frame_seq
            self._parts = a._view_parts() or self._parts
        if self._parts is None:
            return md
        items = [dict(i) for i in md.input]  # _insert replaces contents: the run's own items stay without the image
        a._insert(items, self._parts)
        return ModelInputData(input=items, instructions=md.instructions)


class _Hooks(RunHooks):
    """Model calls into the run log and ``Agent.timings``, as ``RunLog.transport`` does for the native loop."""

    def __init__(self, agent, system: str):
        self.agent, self.system, self._t0, self._input = agent, system, 0.0, []

    async def on_llm_start(self, context, agent, system_prompt, input_items) -> None:
        self._t0, self._input = time.monotonic(), input_items

    async def on_llm_end(self, context, agent, response) -> None:
        dt = time.monotonic() - self._t0
        self.agent.timings.append(("llm", dt))
        u = response.usage
        self.agent.runlog.llm_call("agent", dt, model=self.agent.llm.model, messages=[{"role": "system", "content": self.system}, *self._input],
                                   response=[o.model_dump() for o in response.output],
                                   usage={"prompt_tokens": u.input_tokens, "completion_tokens": u.output_tokens})
