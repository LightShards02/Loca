"""OpenAI Codex LLM client (ChatGPT subscription).

Uses the OpenAI Responses API at ``https://chatgpt.com/backend-api/codex/responses``
with OAuth bearer tokens obtained via ``loca.auth``.

Requires ``openai >= 1.66``.

Conversion reference:
  Anthropic ToolUseBlock  →  Responses API ``function_call`` input item
  Anthropic ToolResult    →  Responses API ``function_call_output`` input item
  Responses ``function_call`` output item  →  Anthropic ToolUseBlock
"""

from __future__ import annotations

import json
import sys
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

_CODEX_BASE_URL = "https://chatgpt.com/backend-api/codex"


class CodexClient(LLMClient):
    """LLM client backed by the OpenAI Codex Responses API (ChatGPT subscription).

    Authenticates with an OAuth bearer token and the ``ChatGPT-Account-Id``
    header rather than a regular API key.

    Args:
        access_token: OAuth access token from ``loca.auth.get_valid_token()``.
        account_id:   OpenAI account ID extracted from the JWT
                      (``chatgpt_account_id`` claim).
        model:        Codex model identifier, e.g. ``gpt-5.2-codex``.
    """

    def __init__(
        self,
        access_token: str,
        account_id: str,
        model: str,
        temperature: float | None = None,
        top_p: float | None = None,
        reasoning_effort: str | None = None,
        seed: int | None = None,
    ) -> None:
        self._client = openai.OpenAI(
            api_key=access_token,
            base_url=_CODEX_BASE_URL,
            default_headers={"ChatGPT-Account-Id": account_id},
        )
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

        Converts Anthropic-native messages to the Responses API ``input`` format
        and normalizes the response back to :class:`LLMResponse`.

        Args:
            messages:   Conversation history in Anthropic-native format.
            tools:      Tool definitions with ``input_schema`` keys.
            system:     Optional system prompt (sent as ``instructions``).
            max_tokens: Maximum tokens to generate.

        Returns:
            Normalized :class:`LLMResponse`.
        """
        resp_input = _to_responses_input(messages)
        oai_tools = [_to_responses_tool(t) for t in tools] if tools else []

        kwargs: dict = dict(
            model=self._model,
            input=resp_input,
            store=False,
        )
        reasoning_effort = effective_reasoning_effort(self._model, self._reasoning_effort)
        allow_sampling = should_send_sampling_params(self._model, reasoning_effort)
        emit_sampling_suppression_warning(
            self._model,
            reasoning_effort,
            self._temperature,
            self._top_p,
        )
        if system:
            kwargs["instructions"] = system
        if oai_tools:
            kwargs["tools"] = oai_tools
        if json_schema:
            kwargs["text"] = {
                "format": {
                    "type": "json_schema",
                    "name": "output",
                    "schema": json_schema,
                    "strict": False,
                }
            }
        if self._seed is not None:
            kwargs["seed"] = self._seed
        if reasoning_effort is not None:
            kwargs["reasoning"] = {"effort": reasoning_effort}
        if allow_sampling:
            if self._temperature is not None:
                kwargs["temperature"] = self._temperature
            if self._top_p is not None:
                kwargs["top_p"] = self._top_p

        # The Codex Responses API only supports streaming; drive the stream
        # internally and return the assembled final response.
        #
        # With ``text.format`` json_schema (structured output), Codex still emits
        # ``response.output_text.delta`` / ``.done`` events, but the
        # ``response.completed`` payload may list an empty ``output`` array.
        # ``get_final_response()`` is built from that payload, so we must retain
        # streamed text and merge it when the parsed response has no TextBlocks.
        streamed_text_parts: list[str] = []
        with self._client.responses.stream(**kwargs) as stream:
            for event in stream:
                if getattr(event, "type", None) == "response.output_text.delta":
                    delta = getattr(event, "delta", "") or ""
                    if delta:
                        streamed_text_parts.append(delta)
            final_resp = stream.get_final_response()

        parsed = _parse_response(final_resp)
        combined = "".join(streamed_text_parts).strip()
        existing_text = " ".join(
            b.text for b in parsed.content if isinstance(b, TextBlock)
        ).strip()
        if combined and not existing_text:
            non_text = [b for b in parsed.content if not isinstance(b, TextBlock)]
            return LLMResponse(
                content=[TextBlock(text=combined)] + non_text,
                stop_reason=parsed.stop_reason,
                input_tokens=parsed.input_tokens,
                output_tokens=parsed.output_tokens,
            )
        return parsed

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
            system:     Optional system prompt (sent as ``instructions``).
            max_tokens: Maximum tokens to generate.

        Yields:
            :class:`StreamEvent` instances.
        """
        resp_input = _to_responses_input(messages)
        oai_tools = [_to_responses_tool(t) for t in tools] if tools else []

        kwargs: dict = dict(
            model=self._model,
            input=resp_input,
            store=False,
        )
        reasoning_effort = effective_reasoning_effort(self._model, self._reasoning_effort)
        allow_sampling = should_send_sampling_params(self._model, reasoning_effort)
        emit_sampling_suppression_warning(
            self._model,
            reasoning_effort,
            self._temperature,
            self._top_p,
        )
        if system:
            kwargs["instructions"] = system
        if oai_tools:
            kwargs["tools"] = oai_tools
        if self._seed is not None:
            kwargs["seed"] = self._seed
        if reasoning_effort is not None:
            kwargs["reasoning"] = {"effort": reasoning_effort}
        if allow_sampling:
            if self._temperature is not None:
                kwargs["temperature"] = self._temperature
            if self._top_p is not None:
                kwargs["top_p"] = self._top_p

        # Map output_index → accumulated tool call state.
        tool_by_idx: dict[int, dict] = {}
        tool_count = -1

        with self._client.responses.stream(**kwargs) as stream:
            for event in stream:
                etype = event.type

                if etype == "response.output_item.added":
                    item = event.item
                    output_index = getattr(event, "output_index", -1)
                    if getattr(item, "type", None) == "function_call":
                        tool_count += 1
                        call_id = (
                            getattr(item, "call_id", "")
                            or getattr(item, "id", "")
                        )
                        name = getattr(item, "name", "")
                        tool_by_idx[output_index] = {
                            "index": tool_count,
                            "call_id": call_id,
                            "name": name,
                            "json": "",
                        }
                        yield ToolUseDelta(
                            index=tool_count,
                            id=call_id,
                            name=name,
                            input_json_delta="",
                        )

                elif etype == "response.output_text.delta":
                    delta = getattr(event, "delta", "")
                    if delta:
                        yield TextDelta(text=delta)

                elif etype == "response.function_call_arguments.delta":
                    output_index = getattr(event, "output_index", -1)
                    delta = getattr(event, "delta", "")
                    if output_index in tool_by_idx and delta:
                        tc = tool_by_idx[output_index]
                        tc["json"] += delta
                        yield ToolUseDelta(
                            index=tc["index"],
                            id=tc["call_id"],
                            name=tc["name"],
                            input_json_delta=delta,
                        )

            final_resp = stream.get_final_response()
            yield StreamEnd(response=_parse_response(final_resp))


# ---------------------------------------------------------------------------
# Format conversion — Anthropic-native → Responses API
# ---------------------------------------------------------------------------

def _to_responses_input(messages: list[dict]) -> list[dict]:
    """Convert Anthropic-native message list to OpenAI Responses API input format.

    The Responses API uses a flat list of items rather than a messages array.
    Tool calls become top-level ``function_call`` items; tool results become
    ``function_call_output`` items.

    Args:
        messages: Anthropic-native message list.

    Returns:
        Flat list of Responses API input items.
    """
    result: list[dict] = []

    for msg in messages:
        role = msg["role"]
        content = msg["content"]

        # Plain string shorthand
        if isinstance(content, str):
            result.append({"role": role, "content": content})
            continue

        if role == "assistant":
            text_parts: list[str] = []
            for block in content:
                if not isinstance(block, dict):
                    continue
                btype = block.get("type")
                if btype == "text":
                    text_parts.append(block.get("text", ""))
                elif btype == "tool_use":
                    # Flush accumulated text before tool call item
                    if text_parts:
                        result.append({
                            "role": "assistant",
                            "content": " ".join(text_parts),
                        })
                        text_parts = []
                    result.append({
                        "type": "function_call",
                        "name": block.get("name", ""),
                        "call_id": block.get("id", ""),
                        "arguments": json.dumps(block.get("input", {})),
                    })
            if text_parts:
                result.append({
                    "role": "assistant",
                    "content": " ".join(text_parts),
                })

        elif role == "user":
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
                    "type": "function_call_output",
                    "call_id": tr.get("tool_use_id", ""),
                    "output": tr.get("content", ""),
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


def _to_responses_tool(tool: dict) -> dict:
    """Convert an Anthropic-native tool definition to Responses API format.

    Unlike the Chat Completions API, the Responses API places ``name``
    at the top level rather than nested under ``function``.

    Args:
        tool: Anthropic-style tool dict with ``name``, ``description``,
              ``input_schema``.

    Returns:
        Responses API tool dict ``{"type": "function", "name": ..., ...}``.
    """
    return {
        "type": "function",
        "name": tool["name"],
        "description": tool.get("description", ""),
        "parameters": tool.get("input_schema", {"type": "object", "properties": {}}),
    }


# ---------------------------------------------------------------------------
# Response normalization — Responses API → Anthropic-native
# ---------------------------------------------------------------------------

def _parse_response(resp: object) -> LLMResponse:
    """Convert an OpenAI Responses API response to a normalized :class:`LLMResponse`.

    Infers ``stop_reason`` from output content: if any ``function_call``
    items are present the stop reason is ``"tool_use"``; otherwise ``"end_turn"``.

    Args:
        resp: Raw Responses API response object.

    Returns:
        Normalized :class:`LLMResponse`.

    Raises:
        RuntimeError: If the API response status is ``failed`` or ``incomplete``.
    """
    # Check response status — the Responses API may return a successful HTTP
    # response with a non-completed generation (e.g. content filter, timeout).
    resp_status = getattr(resp, "status", None)
    if resp_status == "failed":
        error = getattr(resp, "error", None)
        error_msg = ""
        if error is not None:
            code = getattr(error, "code", "") or ""
            message = getattr(error, "message", "") or ""
            error_msg = f" ({code}: {message})" if code else f" ({message})"
        raise RuntimeError(
            f"Codex API response status is 'failed'{error_msg}"
        )
    if resp_status == "incomplete":
        reason = getattr(resp, "incomplete_details", None)
        reason_str = ""
        if reason is not None:
            reason_str = f" (reason: {getattr(reason, 'reason', str(reason))})"
        raise RuntimeError(
            f"Codex API response status is 'incomplete'{reason_str}"
        )

    content: list[TextBlock | ToolUseBlock] = []
    has_tool_calls = False

    for item in getattr(resp, "output", None) or []:
        item_type = getattr(item, "type", "")

        if item_type == "message":
            for block in getattr(item, "content", []):
                block_type = getattr(block, "type", "")
                if block_type == "output_text":
                    content.append(TextBlock(text=getattr(block, "text", "")))
                elif block_type == "refusal":
                    # Surface model refusals as text so callers can see them.
                    refusal_text = getattr(block, "refusal", "")
                    if refusal_text:
                        content.append(TextBlock(text=refusal_text))

        elif item_type == "function_call":
            has_tool_calls = True
            raw_args = getattr(item, "arguments", "")
            try:
                parsed = json.loads(raw_args) if raw_args else {}
            except json.JSONDecodeError:
                parsed = {}
            call_id = getattr(item, "call_id", "") or getattr(item, "id", "")
            content.append(ToolUseBlock(
                id=call_id,
                name=getattr(item, "name", ""),
                input=parsed,
            ))

    # Diagnostic: log when no text content was found despite having output items.
    if not content and not has_tool_calls:
        output_items = getattr(resp, "output", [])
        if output_items:
            item_types = [getattr(i, "type", "unknown") for i in output_items]
            print(
                f"[LOCA] Warning: Codex response has {len(output_items)} output "
                f"item(s) with types {item_types} but no extractable text or "
                f"tool calls. Response status: {resp_status}",
                file=sys.stderr,
                flush=True,
            )

    stop_reason = "tool_use" if has_tool_calls else "end_turn"
    usage = getattr(resp, "usage", None)
    return LLMResponse(
        content=content,
        stop_reason=stop_reason,
        input_tokens=getattr(usage, "input_tokens", 0) if usage else 0,
        output_tokens=getattr(usage, "output_tokens", 0) if usage else 0,
    )
