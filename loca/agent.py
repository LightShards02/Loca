"""Agent loop — drives LLM ↔ tool calls until the task is complete.

The loop runs until one of the following stop conditions is met:
- The LLM returns a text-only response (``stop_reason != "tool_use"``).
- The turn count reaches ``max_turns``.
- An unrecoverable LLM API error occurs.

Output is surfaced through optional callbacks so the caller (CLI, tests) can
render streaming tokens and tool events however it likes.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Callable

from loca.llm.base import (
    LLMClient,
    LLMResponse,
    StreamEnd,
    TextBlock,
    TextDelta,
    ToolUseBlock,
)
from loca.schema_validator import extract_json, validate
from loca.tools import ToolRegistry


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------

@dataclass
class AgentResult:
    """Outcome of a completed agent run.

    Attributes:
        messages:    Full conversation history (Anthropic-native format) after
                     the run, including the final assistant response.
        stop_reason: Why the loop terminated: ``"end_turn"`` (text-only
                     response), ``"max_turns"`` (limit reached), or
                     ``"error"`` (LLM API failure).
        turns:       Number of LLM calls made.
        error:       Exception message when ``stop_reason == "error"``,
                     ``None`` otherwise.
    """

    messages: list[dict] = field(default_factory=list)
    stop_reason: str = "end_turn"
    turns: int = 0
    error: str | None = None
    json_output: dict | None = None
    """Populated when ``json_schema`` mode succeeds; contains the validated dict."""


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------

class Agent:
    """Drives the LLM ↔ tool loop until the model produces a terminal response.

    Args:
        llm:            LLM client (any :class:`~loca.llm.base.LLMClient`).
        tools:          Tool registry for dispatching tool calls.
        system:         System prompt string.
        max_turns:      Hard cap on agent turns (default 30).
        stream:         If ``True``, use :meth:`~loca.llm.base.LLMClient.stream_chat`
                        and emit text via ``on_text_delta``.
        on_text_delta:  Called with each streaming text token.
        on_tool_call:   Called before executing a tool: ``(name, input_dict)``.
        on_tool_result: Called after tool execution: ``(name, result_str)``.
    """

    def __init__(
        self,
        llm: LLMClient,
        tools: ToolRegistry,
        system: str = "",
        max_turns: int = 30,
        stream: bool = True,
        on_text_delta: Callable[[str], None] | None = None,
        on_tool_call: Callable[[str, dict], None] | None = None,
        on_tool_result: Callable[[str, str], None] | None = None,
        json_schema: dict | None = None,
        max_schema_retries: int = 3,
    ) -> None:
        self._llm = llm
        self._tools = tools
        self._system = system
        self._max_turns = max_turns
        self._stream = stream if json_schema is None else False  # no streaming in JSON mode
        self._on_text_delta = on_text_delta
        self._on_tool_call = on_tool_call
        self._on_tool_result = on_tool_result
        self._json_schema = json_schema
        self._max_schema_retries = max_schema_retries

    def run(
        self,
        prompt: str,
        history: list[dict] | None = None,
    ) -> AgentResult:
        """Run the agent loop starting from ``prompt``.

        Args:
            prompt:  User's task description (the initial message content).
            history: Prior conversation history for ``--resume`` mode.
                     New turns are appended to a copy of this list.

        Returns:
            :class:`AgentResult` with the full message history, stop reason,
            and turn count.
        """
        messages: list[dict] = list(history) if history else []
        messages.append({"role": "user", "content": prompt})

        tool_schemas = self._tools.schemas()
        turns = 0
        schema_attempts = 0

        while turns < self._max_turns:
            turns += 1

            # --- LLM call ---
            try:
                if self._stream:
                    response = self._call_streaming(messages, tool_schemas)
                else:
                    response = self._llm.chat(
                        messages, tool_schemas, self._system,
                        json_schema=self._json_schema,
                    )
            except Exception as exc:  # noqa: BLE001
                return AgentResult(
                    messages=messages,
                    stop_reason="error",
                    turns=turns,
                    error=str(exc),
                )

            # --- Append assistant turn ---
            assistant_content = [_block_to_dict(b) for b in response.content]
            messages.append({"role": "assistant", "content": assistant_content})

            # --- Terminal: text-only response or explicit stop ---
            if response.stop_reason != "tool_use":
                if self._json_schema is None:
                    return AgentResult(
                        messages=messages,
                        stop_reason=response.stop_reason,
                        turns=turns,
                    )

                # --- JSON schema validation ---
                text = " ".join(
                    b.text for b in response.content if isinstance(b, TextBlock)
                )
                data = extract_json(text)
                errors = validate(data, self._json_schema)

                if not errors:
                    return AgentResult(
                        messages=messages,
                        stop_reason=response.stop_reason,
                        turns=turns,
                        json_output=data,
                    )

                schema_attempts += 1
                if schema_attempts >= self._max_schema_retries:
                    error_str = "; ".join(errors)
                    return AgentResult(
                        messages=messages,
                        stop_reason="schema_error",
                        turns=turns,
                        error=(
                            f"Schema validation failed after {schema_attempts} "
                            f"attempt(s): {error_str}"
                        ),
                    )

                errors_text = "\n".join(f"- {e}" for e in errors)
                messages.append({
                    "role": "user",
                    "content": (
                        "Your response was not valid JSON matching the required schema. "
                        f"Validation errors:\n{errors_text}\n\n"
                        "Please output ONLY the corrected JSON object, "
                        "with no explanation or code fences."
                    ),
                })
                continue  # retry without executing tool calls

            # --- Execute tool calls ---
            tool_results: list[dict] = []
            for block in response.content:
                if not isinstance(block, ToolUseBlock):
                    continue

                if self._on_tool_call:
                    self._on_tool_call(block.name, block.input)

                result_text = self._tools.run(block.name, block.input)

                if self._on_tool_result:
                    self._on_tool_result(block.name, result_text)

                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": result_text,
                })

            messages.append({"role": "user", "content": tool_results})

        # --- Max turns exceeded ---
        return AgentResult(
            messages=messages,
            stop_reason="max_turns",
            turns=turns,
        )

    def _call_streaming(
        self,
        messages: list[dict],
        tool_schemas: list[dict],
    ) -> LLMResponse:
        """Call the LLM in streaming mode, emitting text via ``on_text_delta``.

        Args:
            messages:     Conversation history.
            tool_schemas: Tool definitions.

        Returns:
            The final assembled :class:`~loca.llm.base.LLMResponse`.

        Raises:
            RuntimeError: If the stream ends without a :class:`~loca.llm.base.StreamEnd` event.
        """
        response: LLMResponse | None = None
        for event in self._llm.stream_chat(messages, tool_schemas, self._system):
            if isinstance(event, TextDelta):
                if self._on_text_delta:
                    self._on_text_delta(event.text)
            elif isinstance(event, StreamEnd):
                response = event.response
        if response is None:
            raise RuntimeError("LLM stream ended without a StreamEnd event.")
        return response


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _block_to_dict(block: TextBlock | ToolUseBlock) -> dict:
    """Convert a content block dataclass to a plain dict for message history.

    Args:
        block: A :class:`~loca.llm.base.TextBlock` or
               :class:`~loca.llm.base.ToolUseBlock`.

    Returns:
        Plain dict suitable for the Anthropic-native message format.
    """
    return dataclasses.asdict(block)
