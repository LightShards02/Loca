"""Anthropic Claude LLM client.

Wraps the ``anthropic`` Python SDK.  No schema conversion is needed because
LOCA's internal message format is already Anthropic-native.

Streaming uses the SDK's context-manager streaming interface which handles
SSE parsing and reconnection automatically.
"""

from __future__ import annotations

import json
from typing import Any, Iterator

import anthropic

from loca.llm.anthropic_model_capabilities import select_sampling_params
from loca.llm.base import (
    LLMClient,
    LLMResponse,
    StreamEnd,
    StreamEvent,
    TextBlock,
    TextDelta,
    ToolUseBlock,
    ToolUseDelta,
)


class AnthropicClient(LLMClient):
    """LLM client backed by the Anthropic Messages API.

    Args:
        api_key: Anthropic API key (``sk-ant-...``).
        model:   Model identifier, e.g. ``claude-sonnet-4-6``.
        base_url: Optional Messages API base URL (proxy, VPC endpoint, etc.).
            ``None`` uses the SDK default (Anthropic cloud).
    """

    def __init__(
        self,
        api_key: str,
        model: str,
        temperature: float | None = None,
        top_p: float | None = None,
        thinking_budget_tokens: int | None = None,
        base_url: str | None = None,
    ) -> None:
        client_kw: dict[str, Any] = {"api_key": api_key}
        if base_url:
            client_kw["base_url"] = base_url
        self._client = anthropic.Anthropic(**client_kw)
        self._model = model
        self._temperature = temperature
        self._top_p = top_p
        self._thinking_budget_tokens = thinking_budget_tokens

    # ------------------------------------------------------------------
    # Non-streaming
    # ------------------------------------------------------------------

    def chat(
        self,
        messages: list[dict],
        tools: list[dict],
        system: str = "",
        max_tokens: int = 8096,
        json_schema: dict | None = None,  # prompt-injected by context.py; no API param
    ) -> LLMResponse:
        """Send a full conversation turn and return the complete response.

        Args:
            messages:   Conversation history in Anthropic-native format.
            tools:      Tool definitions with ``input_schema`` keys.
            system:     Optional system prompt.
            max_tokens: Maximum tokens to generate.

        Returns:
            Normalized :class:`LLMResponse`.
        """
        kwargs = dict(
            model=self._model,
            messages=messages,
            tools=tools or [],
            max_tokens=max_tokens,
        )
        if system:
            kwargs["system"] = system
        if self._thinking_budget_tokens:
            kwargs["thinking"] = {"type": "enabled", "budget_tokens": self._thinking_budget_tokens}
            # Anthropic rejects temperature/top_p alongside thinking
        else:
            temperature, top_p = select_sampling_params(
                self._model,
                self._temperature,
                self._top_p,
            )
            if temperature is not None:
                kwargs["temperature"] = temperature
            if top_p is not None:
                kwargs["top_p"] = top_p

        msg = self._client.messages.create(**kwargs)
        return _parse_message(msg)

    # ------------------------------------------------------------------
    # Streaming
    # ------------------------------------------------------------------

    def stream_chat(
        self,
        messages: list[dict],
        tools: list[dict],
        system: str = "",
        max_tokens: int = 8096,
    ) -> Iterator[StreamEvent]:
        """Stream a conversation turn, yielding events as tokens arrive.

        Yields :class:`TextDelta` / :class:`ToolUseDelta` events during
        generation and a terminal :class:`StreamEnd` when complete.

        Args:
            messages:   Conversation history in Anthropic-native format.
            tools:      Tool definitions with ``input_schema`` keys.
            system:     Optional system prompt.
            max_tokens: Maximum tokens to generate.

        Yields:
            :class:`StreamEvent` instances.
        """
        kwargs = dict(
            model=self._model,
            messages=messages,
            tools=tools or [],
            max_tokens=max_tokens,
        )
        if system:
            kwargs["system"] = system
        if self._thinking_budget_tokens:
            kwargs["thinking"] = {"type": "enabled", "budget_tokens": self._thinking_budget_tokens}
        else:
            temperature, top_p = select_sampling_params(
                self._model,
                self._temperature,
                self._top_p,
            )
            if temperature is not None:
                kwargs["temperature"] = temperature
            if top_p is not None:
                kwargs["top_p"] = top_p

        with self._client.messages.stream(**kwargs) as stream:
            current_tool_index = -1
            current_tool_id = ""
            current_tool_name = ""

            for event in stream:
                event_type = type(event).__name__

                if event_type == "RawContentBlockStartEvent":
                    block = event.content_block
                    if block.type == "tool_use":
                        current_tool_index += 1
                        current_tool_id = block.id
                        current_tool_name = block.name
                        yield ToolUseDelta(
                            index=current_tool_index,
                            id=current_tool_id,
                            name=current_tool_name,
                            input_json_delta="",
                        )

                elif event_type == "RawContentBlockDeltaEvent":
                    delta = event.delta
                    if delta.type == "text_delta":
                        yield TextDelta(text=delta.text)
                    elif delta.type == "input_json_delta":
                        yield ToolUseDelta(
                            index=current_tool_index,
                            id=current_tool_id,
                            name=current_tool_name,
                            input_json_delta=delta.partial_json,
                        )

            final_msg = stream.get_final_message()
            yield StreamEnd(response=_parse_message(final_msg))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _parse_message(msg: anthropic.types.Message) -> LLMResponse:
    """Convert an Anthropic SDK ``Message`` to a normalized :class:`LLMResponse`.

    Args:
        msg: Raw Anthropic ``Message`` object.

    Returns:
        Normalized :class:`LLMResponse`.
    """
    content: list[TextBlock | ToolUseBlock] = []
    for block in msg.content:
        if block.type == "text":
            content.append(TextBlock(text=block.text))
        elif block.type == "tool_use":
            content.append(
                ToolUseBlock(
                    id=block.id,
                    name=block.name,
                    input=dict(block.input) if block.input else {},
                )
            )

    stop_reason = getattr(msg, "stop_reason", "end_turn") or "end_turn"
    usage = getattr(msg, "usage", None)

    return LLMResponse(
        content=content,
        stop_reason=stop_reason,
        input_tokens=getattr(usage, "input_tokens", 0) if usage else 0,
        output_tokens=getattr(usage, "output_tokens", 0) if usage else 0,
    )
