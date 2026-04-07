"""OpenAI chat-completions LLM client.

Wraps the ``openai`` Python SDK (chat completions API).  Converts between
LOCA's Anthropic-native internal schema and OpenAI's message / tool formats.

Conversion reference:
  Anthropic tool ``input_schema``  →  OpenAI ``function.parameters``
  Anthropic ToolUseBlock           →  OpenAI ``tool_calls[].function``
  OpenAI ``tool`` role message     →  Anthropic ToolResultBlock (user turn)
"""

from __future__ import annotations

import json
from typing import Iterator

import openai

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
from loca.llm.openai_model_capabilities import (
    emit_sampling_suppression_warning,
    effective_reasoning_effort,
    should_send_sampling_params,
)


class OpenAIClient(LLMClient):
    """LLM client backed by the OpenAI Chat Completions API.

    Args:
        api_key: OpenAI API key (``sk-...``).
        model:   Model identifier, e.g. ``gpt-4o``.
        base_url: Optional OpenAI-compatible API root. ``None`` uses the SDK default.
    """

    def __init__(
        self,
        api_key: str,
        model: str,
        temperature: float | None = None,
        top_p: float | None = None,
        reasoning_effort: str | None = None,
        seed: int | None = None,
        base_url: str | None = None,
    ) -> None:
        client_kw: dict = {"api_key": api_key}
        if base_url:
            client_kw["base_url"] = base_url
        self._client = openai.OpenAI(**client_kw)
        self._model = model
        self._temperature = temperature
        self._top_p = top_p
        self._reasoning_effort = reasoning_effort
        self._seed = seed

    # ------------------------------------------------------------------
    # Non-streaming
    # ------------------------------------------------------------------

    def chat(
        self,
        messages: list[dict],
        tools: list[dict],
        system: str = "",
        max_tokens: int = 8096,
        json_schema: dict | None = None,
    ) -> LLMResponse:
        """Send a full conversation turn and return the complete response.

        Converts Anthropic-native messages and tools to OpenAI format before
        the API call, then normalizes the response back.

        Args:
            messages:   Conversation history in Anthropic-native format.
            tools:      Tool definitions with ``input_schema`` keys.
            system:     Optional system prompt (prepended as a system message).
            max_tokens: Maximum tokens to generate.

        Returns:
            Normalized :class:`LLMResponse`.
        """
        oai_messages = _to_openai_messages(messages, system)
        oai_tools = [_to_openai_tool(t) for t in tools] if tools else []

        kwargs: dict = dict(
            model=self._model,
            messages=oai_messages,
            max_tokens=max_tokens,
        )
        reasoning_effort = effective_reasoning_effort(self._model, self._reasoning_effort)
        allow_sampling = should_send_sampling_params(self._model, reasoning_effort)
        emit_sampling_suppression_warning(
            self._model,
            reasoning_effort,
            self._temperature,
            self._top_p,
        )
        if oai_tools:
            kwargs["tools"] = oai_tools
        if json_schema:
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "output",
                    "schema": json_schema,
                    "strict": False,
                },
            }
        if self._seed is not None:
            kwargs["seed"] = self._seed
        if reasoning_effort is not None:
            kwargs["reasoning_effort"] = reasoning_effort
        if allow_sampling:
            if self._temperature is not None:
                kwargs["temperature"] = self._temperature
            if self._top_p is not None:
                kwargs["top_p"] = self._top_p

        resp = self._client.chat.completions.create(**kwargs)
        return _parse_completion(resp)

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
        """Stream a conversation turn, yielding normalized events.

        Args:
            messages:   Conversation history in Anthropic-native format.
            tools:      Tool definitions with ``input_schema`` keys.
            system:     Optional system prompt.
            max_tokens: Maximum tokens to generate.

        Yields:
            :class:`StreamEvent` instances.
        """
        oai_messages = _to_openai_messages(messages, system)
        oai_tools = [_to_openai_tool(t) for t in tools] if tools else []

        kwargs: dict = dict(
            model=self._model,
            messages=oai_messages,
            max_tokens=max_tokens,
            stream=True,
            stream_options={"include_usage": True},
        )
        reasoning_effort = effective_reasoning_effort(self._model, self._reasoning_effort)
        allow_sampling = should_send_sampling_params(self._model, reasoning_effort)
        emit_sampling_suppression_warning(
            self._model,
            reasoning_effort,
            self._temperature,
            self._top_p,
        )
        if oai_tools:
            kwargs["tools"] = oai_tools
        if self._seed is not None:
            kwargs["seed"] = self._seed
        if reasoning_effort is not None:
            kwargs["reasoning_effort"] = reasoning_effort
        if allow_sampling:
            if self._temperature is not None:
                kwargs["temperature"] = self._temperature
            if self._top_p is not None:
                kwargs["top_p"] = self._top_p

        # Accumulate tool call fragments across chunks
        tool_call_accum: dict[int, dict] = {}
        finish_reason: str = "stop"
        input_tokens = 0
        output_tokens = 0

        stream = self._client.chat.completions.create(**kwargs)
        for chunk in stream:
            if chunk.usage:
                input_tokens = chunk.usage.prompt_tokens or 0
                output_tokens = chunk.usage.completion_tokens or 0

            choice = chunk.choices[0] if chunk.choices else None
            if not choice:
                continue

            if choice.finish_reason:
                finish_reason = choice.finish_reason

            delta = choice.delta
            if delta.content:
                yield TextDelta(text=delta.content)

            if delta.tool_calls:
                for tc in delta.tool_calls:
                    idx = tc.index
                    if idx not in tool_call_accum:
                        tool_call_accum[idx] = {
                            "id": tc.id or "",
                            "name": tc.function.name or "" if tc.function else "",
                            "json": "",
                        }
                        yield ToolUseDelta(
                            index=idx,
                            id=tc.id or "",
                            name=tc.function.name or "" if tc.function else "",
                            input_json_delta="",
                        )
                    if tc.function and tc.function.arguments:
                        tool_call_accum[idx]["json"] += tc.function.arguments
                        yield ToolUseDelta(
                            index=idx,
                            id=tool_call_accum[idx]["id"],
                            name=tool_call_accum[idx]["name"],
                            input_json_delta=tc.function.arguments,
                        )

        # Assemble final response from accumulated data
        content: list[TextBlock | ToolUseBlock] = []
        for idx in sorted(tool_call_accum):
            acc = tool_call_accum[idx]
            try:
                parsed_input = json.loads(acc["json"]) if acc["json"] else {}
            except json.JSONDecodeError:
                parsed_input = {}
            content.append(ToolUseBlock(id=acc["id"], name=acc["name"], input=parsed_input))

        stop_reason = _map_finish_reason(finish_reason)
        yield StreamEnd(
            response=LLMResponse(
                content=content,
                stop_reason=stop_reason,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
            )
        )


# ---------------------------------------------------------------------------
# Format conversion — Anthropic-native → OpenAI
# ---------------------------------------------------------------------------

def _to_openai_messages(messages: list[dict], system: str = "") -> list[dict]:
    """Convert Anthropic-native message list to OpenAI chat messages format.

    Handles:
    - Plain string content → ``{"role": ..., "content": "..."}``
    - ToolUseBlock → ``tool_calls`` in assistant message
    - ToolResultBlock → ``{"role": "tool", "tool_call_id": ..., "content": ...}``

    Args:
        messages: Anthropic-native message list.
        system:   Optional system prompt prepended as a system message.

    Returns:
        OpenAI-formatted message list.
    """
    result: list[dict] = []
    if system:
        result.append({"role": "system", "content": system})

    for msg in messages:
        role = msg["role"]
        content = msg["content"]

        # Plain string shorthand
        if isinstance(content, str):
            result.append({"role": role, "content": content})
            continue

        # List of content blocks
        if role == "assistant":
            text_parts: list[str] = []
            tool_calls: list[dict] = []

            for block in content:
                if isinstance(block, dict):
                    btype = block.get("type")
                    if btype == "text":
                        text_parts.append(block.get("text", ""))
                    elif btype == "tool_use":
                        tool_calls.append({
                            "id": block.get("id", ""),
                            "type": "function",
                            "function": {
                                "name": block.get("name", ""),
                                "arguments": json.dumps(block.get("input", {})),
                            },
                        })

            oai_msg: dict = {"role": "assistant", "content": " ".join(text_parts) or None}
            if tool_calls:
                oai_msg["tool_calls"] = tool_calls
            result.append(oai_msg)

        elif role == "user":
            # May contain ToolResultBlocks mixed with text
            tool_results = [
                b for b in content
                if isinstance(b, dict) and b.get("type") == "tool_result"
            ]
            text_blocks = [
                b for b in content
                if isinstance(b, dict) and b.get("type") == "text"
            ]

            for tr in tool_results:
                result.append({
                    "role": "tool",
                    "tool_call_id": tr.get("tool_use_id", ""),
                    "content": tr.get("content", ""),
                })

            if text_blocks:
                combined = " ".join(b.get("text", "") for b in text_blocks)
                result.append({"role": "user", "content": combined})

        else:
            # Fallback: join text blocks
            combined = " ".join(
                b.get("text", "") for b in content
                if isinstance(b, dict) and b.get("type") == "text"
            )
            result.append({"role": role, "content": combined})

    return result


def _to_openai_tool(tool: dict) -> dict:
    """Convert an Anthropic-native tool definition to OpenAI function format.

    Anthropic uses ``input_schema``; OpenAI uses ``function.parameters``.

    Args:
        tool: Anthropic-style tool dict with ``name``, ``description``,
              ``input_schema``.

    Returns:
        OpenAI-style ``{"type": "function", "function": {...}}`` dict.
    """
    return {
        "type": "function",
        "function": {
            "name": tool["name"],
            "description": tool.get("description", ""),
            "parameters": tool.get("input_schema", {"type": "object", "properties": {}}),
        },
    }


# ---------------------------------------------------------------------------
# Response normalization — OpenAI → Anthropic-native
# ---------------------------------------------------------------------------

def _parse_completion(resp: openai.types.chat.ChatCompletion) -> LLMResponse:
    """Convert an OpenAI ``ChatCompletion`` to a normalized :class:`LLMResponse`.

    Args:
        resp: Raw OpenAI ``ChatCompletion`` object.

    Returns:
        Normalized :class:`LLMResponse`.
    """
    choice = resp.choices[0]
    msg = choice.message
    content: list[TextBlock | ToolUseBlock] = []

    if msg.content:
        content.append(TextBlock(text=msg.content))

    for tc in msg.tool_calls or []:
        try:
            parsed = json.loads(tc.function.arguments) if tc.function.arguments else {}
        except json.JSONDecodeError:
            parsed = {}
        content.append(ToolUseBlock(id=tc.id, name=tc.function.name, input=parsed))

    usage = resp.usage
    return LLMResponse(
        content=content,
        stop_reason=_map_finish_reason(choice.finish_reason or "stop"),
        input_tokens=usage.prompt_tokens if usage else 0,
        output_tokens=usage.completion_tokens if usage else 0,
    )


def _map_finish_reason(reason: str) -> str:
    """Map OpenAI finish_reason to LOCA's stop_reason vocabulary.

    Args:
        reason: OpenAI finish_reason string.

    Returns:
        Normalized stop_reason string.
    """
    return {
        "stop": "end_turn",
        "tool_calls": "tool_use",
        "length": "max_tokens",
    }.get(reason, "end_turn")
