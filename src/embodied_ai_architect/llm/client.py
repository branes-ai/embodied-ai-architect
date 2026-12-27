"""LLM client wrapper for Claude API with tool use support."""

import os
from dataclasses import dataclass, field
from typing import Any

try:
    import anthropic

    HAS_ANTHROPIC = True
except ImportError:
    HAS_ANTHROPIC = False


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

    @property
    def has_tool_calls(self) -> bool:
        return len(self.tool_calls) > 0


DEFAULT_MODEL = "claude-sonnet-5-6"

# Server-side refusal fallback: if a safety classifier declines a request, the API retries it
# on a permitted fallback model chosen by refusal category.
FALLBACK_BETA = "server-side-fallback-2026-07-01"

REFUSAL_TEXT = (
    "The model declined this request (an automated safety check stopped the response). "
    "Try rephrasing it."
)


class LLMClient:
    """Wrapper for Claude API with tool use support."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = DEFAULT_MODEL,
        max_tokens: int = 16000,
        effort: str = "medium",
    ):
        """Initialize the LLM client.

        Args:
            api_key: Anthropic API key (defaults to ANTHROPIC_API_KEY env var)
            model: Model to use
            max_tokens: Maximum tokens in response. Thinking counts toward this limit, and
                current models always think, so leave room beyond the reply itself.
            effort: Effort level (low, medium, high, xhigh, max)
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

    def _request_kwargs(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        system: str | None,
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": messages,
            "output_config": {"effort": self.effort},
            "betas": [FALLBACK_BETA],
            "fallbacks": "default",
        }
        if tools:
            kwargs["tools"] = tools
        if system:
            kwargs["system"] = system
        return kwargs

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        system: str | None = None,
    ) -> LLMResponse:
        """Send messages and get response, possibly with tool calls.

        Args:
            messages: Conversation history
            tools: Available tools in Anthropic format
            system: System prompt

        Returns:
            LLMResponse with text and/or tool calls
        """
        response = self.client.beta.messages.create(**self._request_kwargs(messages, tools, system))

        # Parse response
        text_parts = []
        tool_calls = []

        for block in response.content:
            if block.type == "text":
                text_parts.append(block.text)
            elif block.type == "tool_use":
                tool_calls.append(
                    ToolCall(
                        id=block.id,
                        name=block.name,
                        args=block.input,
                    )
                )

        if response.stop_reason == "refusal":
            # Nothing in a declined response is safe to act on or replay.
            return LLMResponse(text=REFUSAL_TEXT, stop_reason="refusal")

        return LLMResponse(
            text="\n".join(text_parts),
            tool_calls=tool_calls,
            stop_reason=response.stop_reason,
            content=[block.model_dump(exclude_none=True) for block in response.content],
        )

    def stream_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        system: str | None = None,
    ):
        """Stream a chat response.

        Yields text chunks as they arrive. Tool calls are collected and
        returned at the end.

        Args:
            messages: Conversation history
            tools: Available tools
            system: System prompt

        Yields:
            str: Text chunks as they stream
        """
        with self.client.beta.messages.stream(
            **self._request_kwargs(messages, tools, system)
        ) as stream:
            for text in stream.text_stream:
                yield text
            if stream.get_final_message().stop_reason == "refusal":
                yield "\n" + REFUSAL_TEXT
