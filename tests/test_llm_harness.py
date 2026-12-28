"""The LLM harness: LLMClient request settings, usage, streaming, structured outputs and
mid-stream fallback, and the ArchitectAgent tool loop (is_error, the turn limit).

No API calls: the SDK client is replaced with fakes.
"""

from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("anthropic")

from embodied_ai_architect.llm import client as client_mod  # noqa: E402
from embodied_ai_architect.llm.agent import TOOL_LIMIT_NOTE, ArchitectAgent  # noqa: E402
from embodied_ai_architect.llm.client import (  # noqa: E402
    REFUSAL_TEXT,
    LLMClient,
    LLMOutputError,
    LLMResponse,
    ToolCall,
)

# ---------------------------------------------------------------------------
# Fakes for the SDK
# ---------------------------------------------------------------------------


class _Block:
    def __init__(self, **fields: Any) -> None:
        self.__dict__.update(fields)

    def model_dump(self, exclude_none: bool = False) -> dict[str, Any]:
        return {k: v for k, v in self.__dict__.items() if not (exclude_none and v is None)}


def _usage(inp=10, out=5, read=0, write=0):
    return SimpleNamespace(
        input_tokens=inp,
        output_tokens=out,
        cache_read_input_tokens=read,
        cache_creation_input_tokens=write,
    )


def _message(blocks, stop_reason="end_turn", usage=None):
    return SimpleNamespace(content=blocks, stop_reason=stop_reason, usage=usage or _usage())


class _Stream:
    def __init__(self, message, deltas):
        self._message = message
        self.text_stream = iter(deltas)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get_final_message(self):
        return self._message


class _FakeMessages:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self._responses.pop(0)

    def stream(self, **kwargs):
        self.calls.append({**kwargs, "_stream": True})
        message, deltas = self._responses.pop(0)
        return _Stream(message, deltas)


def _client(responses, label="test") -> tuple[LLMClient, _FakeMessages]:
    c = LLMClient(api_key="test-key", label=label)
    fake = _FakeMessages(responses)
    c.client = SimpleNamespace(beta=SimpleNamespace(messages=fake))
    return c, fake


@pytest.fixture(autouse=True)
def _clean_usage():
    client_mod.reset_usage_totals()
    yield
    client_mod.reset_usage_totals()


# ---------------------------------------------------------------------------
# LLMClient
# ---------------------------------------------------------------------------


def test_cache_is_opt_in():
    c, fake = _client([_message([_Block(type="text", text="a")])] * 2)
    c.chat([{"role": "user", "content": "x"}])
    c.chat([{"role": "user", "content": "x"}], cache=True)
    assert "cache_control" not in fake.calls[0]
    assert fake.calls[1]["cache_control"] == {"type": "ephemeral"}


def test_tool_choice_is_passed_through():
    c, fake = _client([_message([_Block(type="text", text="a")])])
    c.chat([{"role": "user", "content": "x"}], tool_choice={"type": "none"})
    assert fake.calls[0]["tool_choice"] == {"type": "none"}


def test_usage_recorded_per_response_and_label():
    msg = _message([_Block(type="text", text="a")], usage=_usage(100, 20, read=900, write=50))
    c, _ = _client([msg, msg], label="critic")
    r = c.chat([{"role": "user", "content": "x"}])
    c.chat([{"role": "user", "content": "x"}])
    assert r.usage == {"input": 100, "output": 20, "cache_read": 900, "cache_write": 50}
    assert c.usage["requests"] == 2 and c.usage["cache_read"] == 1800
    assert client_mod.usage_totals()["critic"]["input"] == 200


def test_refusal_returns_notice_and_no_content():
    c, _ = _client([_message([_Block(type="text", text="partial")], stop_reason="refusal")])
    r = c.chat([{"role": "user", "content": "x"}])
    assert r.text == REFUSAL_TEXT and r.content == [] and r.tool_calls == []


def test_streaming_passes_deltas_and_returns_tool_calls():
    blocks = [
        _Block(type="text", text="Checking."),
        _Block(type="tool_use", id="tu1", name="check_power", input={"w": 5}),
    ]
    c, fake = _client([(_message(blocks, stop_reason="tool_use"), ["Check", "ing."])])
    seen: list[str] = []
    r = c.chat([{"role": "user", "content": "x"}], on_text=seen.append)
    assert fake.calls[0]["_stream"] is True
    assert seen == ["Check", "ing."]
    assert [t.name for t in r.tool_calls] == ["check_power"]


def test_mid_stream_fallback_drops_blocks_before_last_fallback():
    blocks = [
        _Block(type="thinking", thinking="", signature="s"),
        _Block(type="text", text="Start "),
        _Block(type="tool_use", id="old", name="dropped_tool", input={}),
        _Block(type="fallback", **{"from": {"model": "a"}, "to": {"model": "b"}}),
        _Block(type="thinking", thinking="", signature="s2"),
        _Block(type="text", text="end"),
        _Block(type="tool_use", id="new", name="kept_tool", input={}),
    ]
    c, _ = _client([(_message(blocks, stop_reason="tool_use"), [])])
    r = c.chat([{"role": "user", "content": "x"}], on_text=lambda _: None)
    types = [b["type"] for b in r.content]
    assert types == ["text", "fallback", "thinking", "text", "tool_use"]
    assert [t.id for t in r.tool_calls] == ["new"]  # the pre-fallback call is never run
    assert r.text == "Start \nend"


def test_chat_json_resends_after_schema_enforcement_failed():
    c, fake = _client(
        [
            _message([], stop_reason="schema_enforcement_failed"),
            _message([_Block(type="text", text='{"ok": true}')]),
        ]
    )
    schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}}
    assert c.chat_json([{"role": "user", "content": "x"}], schema) == {"ok": True}
    assert len(fake.calls) == 2
    fmt = fake.calls[0]["output_config"]["format"]
    assert fmt == {"type": "json_schema", "schema": schema}
    assert "cache_control" not in fake.calls[0]


@pytest.mark.parametrize("stop_reason", ["max_tokens", "refusal"])
def test_chat_json_raises_on_unusable_stop(stop_reason):
    c, fake = _client([_message([_Block(type="text", text="{")], stop_reason=stop_reason)])
    with pytest.raises(LLMOutputError) as exc:
        c.chat_json([{"role": "user", "content": "x"}], {"type": "object"})
    assert exc.value.stop_reason == stop_reason
    assert len(fake.calls) == 1  # not resent


def test_chat_json_gives_up_after_attempts():
    c, fake = _client([_message([], stop_reason="schema_enforcement_failed")] * 2)
    with pytest.raises(LLMOutputError):
        c.chat_json([{"role": "user", "content": "x"}], {"type": "object"})
    assert len(fake.calls) == 2


# ---------------------------------------------------------------------------
# ArchitectAgent loop
# ---------------------------------------------------------------------------


class _ScriptedLLM:
    """Returns scripted LLMResponses and records each chat() call's kwargs."""

    def __init__(self, responses):
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def chat(self, messages, tools=None, system=None, **kwargs):
        self.calls.append({"messages": list(messages), "system": system, **kwargs})
        return self._responses.pop(0)


def _tool_reply(name, call_id="c1"):
    return LLMResponse(
        tool_calls=[ToolCall(id=call_id, name=name, args={})],
        stop_reason="tool_use",
        content=[{"type": "tool_use", "id": call_id, "name": name, "input": {}}],
    )


def _final(text="done"):
    return LLMResponse(text=text, stop_reason="end_turn", content=[{"type": "text", "text": text}])


def _agent(llm, tools, max_iterations=10):
    return ArchitectAgent(llm=llm, tools=tools, max_iterations=max_iterations)


def _boom():
    raise RuntimeError("bad input")


def test_failed_tool_result_is_flagged():
    llm = _ScriptedLLM([_tool_reply("broken"), _final()])
    agent = _agent(llm, {"broken": _boom})
    agent.run("go")
    result = agent.messages[2]["content"][0]
    assert result["is_error"] is True and "bad input" in result["content"]


def test_unknown_tool_is_flagged_and_success_is_not():
    llm = _ScriptedLLM([_tool_reply("missing", "c1"), _tool_reply("ok", "c2"), _final()])
    agent = _agent(llm, {"ok": lambda: "fine"})
    agent.run("go")
    assert agent.messages[2]["content"][0]["is_error"] is True
    assert "is_error" not in agent.messages[4]["content"][0]


def test_every_request_caches_and_streams_when_asked():
    llm = _ScriptedLLM([_tool_reply("ok"), _final()])
    agent = _agent(llm, {"ok": lambda: "fine"})
    agent.run("go", on_text=lambda _: None)
    assert all(c["cache"] is True and "on_text" in c for c in llm.calls)
    assert len({c["system"] for c in llm.calls}) == 1  # system prompt fixed in the turn


def test_turn_limit_gets_a_closing_reply_without_tools():
    llm = _ScriptedLLM([_tool_reply("ok", "c1"), _tool_reply("ok", "c2"), _final("summary")])
    agent = _agent(llm, {"ok": lambda: "fine"}, max_iterations=2)

    out = agent.run("go")

    assert out == "summary"
    assert len(llm.calls) == 3
    assert "tool_choice" not in llm.calls[0] and "tool_choice" not in llm.calls[1]
    assert llm.calls[2]["tool_choice"] == {"type": "none"}
    # the last tool results carry the note, and history ends on the closing reply
    last_results = agent.messages[-2]["content"]
    assert last_results[-1] == {"type": "text", "text": TOOL_LIMIT_NOTE}
    assert agent.messages[-1]["role"] == "assistant"


def test_usage_sums_every_fallback_attempt():
    usage = SimpleNamespace(
        input_tokens=200,
        output_tokens=40,
        cache_read_input_tokens=0,
        cache_creation_input_tokens=0,
        iterations=[
            {"type": "message", "input_tokens": 100, "output_tokens": 0},
            {
                "type": "fallback_message",
                "input_tokens": 200,
                "output_tokens": 40,
                "cache_read_input_tokens": 7,
                "cache_creation_input_tokens": 0,
            },
        ],
    )
    c, _ = _client([_message([_Block(type="text", text="a")], usage=usage)])
    r = c.chat([{"role": "user", "content": "x"}])
    assert r.usage == {"input": 300, "output": 40, "cache_read": 7, "cache_write": 0}
    assert c.usage["requests"] == 1


def test_returned_tool_failure_is_flagged():
    from embodied_ai_architect.llm.tool_errors import tool_error

    llm = _ScriptedLLM([_tool_reply("analyze"), _final()])
    agent = _agent(llm, {"analyze": lambda: tool_error("Error analyzing model: not found")})
    agent.run("go")
    block = agent.messages[2]["content"][0]
    assert block["is_error"] is True
    assert block["content"] == "Error analyzing model: not found"
    assert type(block["content"]) is str  # sent as plain text


def test_executor_error_returns_are_tool_failures(tmp_path):
    from embodied_ai_architect.llm.tool_errors import ToolFailure
    from embodied_ai_architect.llm.tools import create_tool_executors

    tools = create_tool_executors()
    result = tools["read_file"](file_path=str(tmp_path / "missing.txt"))
    assert isinstance(result, ToolFailure)


def test_deploy_missing_dependency_is_a_tool_failure(monkeypatch):
    import sys

    from embodied_ai_architect.llm.tool_errors import ToolFailure
    from embodied_ai_architect.llm.tools import create_tool_executors

    # A None entry in sys.modules makes `import` raise ImportError.
    monkeypatch.setitem(sys.modules, "embodied_ai_architect.agents.deployment", None)
    result = create_tool_executors()["deploy_model"](
        model_path="m.pt", input_shape=[1, 3, 224, 224]
    )
    assert isinstance(result, ToolFailure)
    assert "not installed" in result
