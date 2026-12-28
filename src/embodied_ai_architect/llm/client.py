"""LLM client wrapper for Claude API with tool use support."""

import json
import logging
import os
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

try:
    import anthropic

    HAS_ANTHROPIC = True
except ImportError:
    HAS_ANTHROPIC = False

logger = logging.getLogger(__name__)


@dataclass
class ToolCall:
    """Represents a tool call from the LLM."""

    id: str
    name: str
    args: dict[str, Any]


@dataclass
class LLMResponse:
    """Response from the LLM."""

    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    stop_reason: str = ""
    # The response's content blocks as sent by the API (thinking, text, tool_use, fallback...).
    # Send these back unchanged as the assistant turn, so the model keeps its reasoning.
    content: list[dict[str, Any]] = field(default_factory=list)
    # Token usage of this request: input, output, cache_read and cache_write tokens.
    usage: dict[str, int] = field(default_factory=dict)

    @property
    def has_tool_calls(self) -> bool:
        return len(self.tool_calls) > 0


class LLMOutputError(RuntimeError):
    """A structured-output request returned nothing usable (refusal, cut off, no match)."""

    def __init__(self, stop_reason: str, detail: str = ""):
        self.stop_reason = stop_reason
        super().__init__(
            f"no usable output (stop_reason={stop_reason}){': ' + detail if detail else ''}"
        )


DEFAULT_MODEL = "claude-sonnet-5-6"

# Server-side refusal fallback: if a safety classifier declines a request, the API retries it
# on a permitted fallback model chosen by refusal category.
FALLBACK_BETA = "server-side-fallback-2026-07-01"

REFUSAL_TEXT = (
    "The model declined this request (an automated safety check stopped the response). "
    "Try rephrasing it."
)

# Blocks that come before the last `fallback` block of a response that fell back partway
# through a stream, and that must not be sent back on the next turn. A tool_use there also
# gets no tool_result, so it is never run.
_DROP_BEFORE_FALLBACK = {"tool_use", "thinking", "redacted_thinking", "connector_text"}

USAGE_KEYS = ("requests", "input", "output", "cache_read", "cache_write")

# Usage summed per label across every LLMClient in the process, so the cost of tools that
# build their own client (design_soc, the codebase tools) is visible too.
_usage_lock = threading.Lock()
_usage_by_label: dict[str, dict[str, int]] = {}


def supports_structured_outputs(client: Any) -> bool:
    """Whether `client` has LLMClient.chat_json (structured outputs).

    Checked on the class, not the instance, so a bare MagicMock (which answers every
    attribute) or a stub with only chat() keeps the text-parsing path.
    """
    return callable(getattr(type(client), "chat_json", None))


def usage_totals() -> dict[str, dict[str, int]]:
    """Token usage so far, per client label: requests, input, output, cache_read, cache_write."""
    with _usage_lock:
        return {label: dict(u) for label, u in _usage_by_label.items()}


def reset_usage_totals() -> None:
    """Clear the process-wide usage totals."""
    with _usage_lock:
        _usage_by_label.clear()


def _token_counts(u: Any) -> dict[str, int]:
    def get(name: str) -> int:
        v = u.get(name) if isinstance(u, dict) else getattr(u, name, 0)
        return int(v or 0)

    return {
        "input": get("input_tokens"),
        "output": get("output_tokens"),
        "cache_read": get("cache_read_input_tokens"),
        "cache_write": get("cache_creation_input_tokens"),
    }


def _usage_of(message: Any) -> dict[str, int]:
    """Token usage of a response, every attempt included.

    After a server-side fallback, the top-level counts describe only the attempt that
    answered; `usage.iterations` lists each attempt, declined ones included, and those
    can be billed. So sum the iterations when present, else take the top-level counts.
    """
    u = getattr(message, "usage", None)
    if u is None:
        return {}
    iterations = u.get("iterations") if isinstance(u, dict) else getattr(u, "iterations", None)
    if iterations:
        total = {k: 0 for k in ("input", "output", "cache_read", "cache_write")}
        for it in iterations:
            for k, v in _token_counts(it).items():
                total[k] += v
        return total
    return _token_counts(u)


def _sanitize_after_fallback(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop the blocks the API forbids sending back after a mid-stream fallback.

    After a refusal partway through a stream, the fallback model continues on the same
    stream. Thinking, tool_use and connector_text blocks from before the last `fallback`
    block must be left out of the next turn (and a tool_use there is not run). In a
    non-streaming response the `fallback` blocks come first, so nothing is dropped.
    """
    last = max((i for i, b in enumerate(blocks) if b.get("type") == "fallback"), default=-1)
    if last < 0:
        return blocks
    return [
        b for i, b in enumerate(blocks) if i > last or b.get("type") not in _DROP_BEFORE_FALLBACK
    ]


class LLMClient:
    """Wrapper for Claude API with tool use support."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = DEFAULT_MODEL,
        max_tokens: int = 16000,
        effort: str = "medium",
        label: str = "default",
    ):
        """Initialize the LLM client.

        Args:
            api_key: Anthropic API key (defaults to ANTHROPIC_API_KEY env var)
            model: Model to use
            max_tokens: Maximum tokens in response. Thinking counts toward this limit, and
                current models always think, so leave room beyond the reply itself.
            effort: Effort level (low, medium, high, xhigh, max)
            label: Name of the call site, used to log and total token usage
        """
        if not HAS_ANTHROPIC:
            raise ImportError(
                "anthropic package not installed. " "Install with: pip install anthropic"
            )

        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise ValueError(
                "No API key provided. Set ANTHROPIC_API_KEY environment variable "
                "or pass api_key parameter."
            )

        self.client = anthropic.Anthropic(api_key=self.api_key)
        self.model = model
        self.max_tokens = max_tokens
        self.effort = effort
        self.label = label
        self.usage: dict[str, int] = {k: 0 for k in USAGE_KEYS}

    def _request_kwargs(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        system: str | None,
        *,
        cache: bool = False,
        tool_choice: dict[str, Any] | None = None,
        output_format: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        output_config: dict[str, Any] = {"effort": self.effort}
        if output_format:
            output_config["format"] = output_format
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": messages,
            "output_config": output_config,
            "betas": [FALLBACK_BETA],
            "fallbacks": "default",
        }
        if cache:
            # Automatic caching: the breakpoint follows the last block, so a tool loop or a
            # multi-turn chat reads its stable prefix (tools, system, earlier turns) from cache.
            kwargs["cache_control"] = {"type": "ephemeral"}
        if tools:
            kwargs["tools"] = tools
        if tool_choice:
            kwargs["tool_choice"] = tool_choice
        if system:
            kwargs["system"] = system
        return kwargs

    def _record_usage(self, usage: dict[str, int]) -> None:
        if not usage:
            return
        for k, v in usage.items():
            self.usage[k] += v
        self.usage["requests"] += 1
        with _usage_lock:
            total = _usage_by_label.setdefault(self.label, {k: 0 for k in USAGE_KEYS})
            for k, v in usage.items():
                total[k] += v
            total["requests"] += 1
        logger.info(
            "llm usage [%s] input=%d output=%d cache_read=%d cache_write=%d",
            self.label,
            usage.get("input", 0),
            usage.get("output", 0),
            usage.get("cache_read", 0),
            usage.get("cache_write", 0),
        )

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        system: str | None = None,
        *,
        cache: bool = False,
        tool_choice: dict[str, Any] | None = None,
        on_text: Callable[[str], None] | None = None,
    ) -> LLMResponse:
        """Send messages and get response, possibly with tool calls.

        Args:
            messages: Conversation history
            tools: Available tools in Anthropic format
            system: System prompt
            cache: Turn on automatic prompt caching. Worth it when the same prefix is sent
                again within minutes (a tool loop, a chat); a one-off call pays the cache
                write for nothing.
            tool_choice: Optional tool_choice, e.g. {"type": "none"}. Forced choices
                ("any", "tool") are rejected by current models.
            on_text: If given, the response is streamed and each text delta is passed to it

        Returns:
            LLMResponse with text and/or tool calls
        """
        kwargs = self._request_kwargs(messages, tools, system, cache=cache, tool_choice=tool_choice)
        if on_text is None:
            message = self.client.beta.messages.create(**kwargs)
        else:
            with self.client.beta.messages.stream(**kwargs) as stream:
                for text in stream.text_stream:
                    on_text(text)
                message = stream.get_final_message()
        return self._to_response(message)

    def _to_response(self, message: Any) -> LLMResponse:
        usage = _usage_of(message)
        self._record_usage(usage)

        if message.stop_reason == "refusal":
            # Nothing in a declined response is safe to act on or replay.
            return LLMResponse(text=REFUSAL_TEXT, stop_reason="refusal", usage=usage)

        blocks = _sanitize_after_fallback(
            [block.model_dump(exclude_none=True) for block in message.content]
        )
        text_parts = [b.get("text", "") for b in blocks if b.get("type") == "text"]
        tool_calls = [
            ToolCall(id=b["id"], name=b["name"], args=b.get("input") or {})
            for b in blocks
            if b.get("type") == "tool_use"
        ]
        return LLMResponse(
            text="\n".join(text_parts),
            tool_calls=tool_calls,
            stop_reason=message.stop_reason,
            content=blocks,
            usage=usage,
        )

    def chat_json(
        self,
        messages: list[dict[str, Any]],
        schema: dict[str, Any],
        system: str | None = None,
        *,
        attempts: int = 2,
    ) -> Any:
        """Ask for JSON that follows `schema` (structured outputs) and return it parsed.

        Each object in the schema needs "additionalProperties": false. A response that
        stops with "schema_enforcement_failed" is discarded and the request is sent again,
        up to `attempts` times.

        Raises:
            LLMOutputError: on a refusal, a response cut off at max_tokens, or no match
                after every attempt.
        """
        kwargs = self._request_kwargs(
            messages,
            None,
            system,
            output_format={"type": "json_schema", "schema": schema},
        )
        stop_reason = ""
        for _ in range(max(1, attempts)):
            message = self.client.beta.messages.create(**kwargs)
            self._record_usage(_usage_of(message))
            stop_reason = message.stop_reason
            if stop_reason == "schema_enforcement_failed":
                continue  # discard it; the request is valid and can succeed when resent
            if stop_reason != "end_turn":
                raise LLMOutputError(stop_reason)
            texts = [b.text for b in message.content if getattr(b, "type", "") == "text"]
            if not texts:
                raise LLMOutputError(stop_reason, "no text block")
            return json.loads(texts[-1])
        raise LLMOutputError(stop_reason, f"after {attempts} attempts")
