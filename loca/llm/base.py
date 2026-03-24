"""Normalized LLM types and abstract client interface.

All providers (Anthropic, OpenAI, Codex) normalize their responses to these
types, which follow the Anthropic Messages API schema.  The agent loop
(agent.py, M5) only depends on these types — never on provider SDK types.

Message schema (Anthropic-native, used as LOCA's internal wire format):
    User message:
        {"role": "user", "content": str | list[ContentBlock]}

    Assistant message:
        {"role": "assistant", "content": list[TextBlock | ToolUseBlock]}

    Tool result (appended as user turn):
        {"role": "user", "content": [ToolResultBlock, ...]}

Tool definition schema (Anthropic-native, sent to every provider after
conversion by the individual client):
    {
        "name": str,
        "description": str,
        "input_schema": {
            "type": "object",
            "properties": {...},
            "required": [...]
        }
    }
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Iterator, Literal


# ---------------------------------------------------------------------------
# Content block types
# ---------------------------------------------------------------------------

@dataclass
class TextBlock:
    """A plain-text content block in an assistant message."""

    type: Literal["text"] = "text"
    text: str = ""


@dataclass
class ToolUseBlock:
    """A tool-call request issued by the LLM."""

    type: Literal["tool_use"] = "tool_use"
    id: str = ""
    """Unique tool call ID (echoed back in ToolResultBlock)."""
    name: str = ""
    """Tool name matching a registered BaseTool."""
    input: dict = field(default_factory=dict)
    """Parsed JSON arguments for the tool."""


@dataclass
class ToolResultBlock:
    """Tool execution result sent back to the LLM as a user-turn content block."""

    type: Literal["tool_result"] = "tool_result"
    tool_use_id: str = ""
    content: str = ""
    is_error: bool = False


ContentBlock = TextBlock | ToolUseBlock | ToolResultBlock


# ---------------------------------------------------------------------------
# Final response
# ---------------------------------------------------------------------------

@dataclass
class LLMResponse:
    """Normalized, fully-assembled response from any provider.

    Always produced at the end of a streaming or non-streaming call.
    """

    content: list[TextBlock | ToolUseBlock]
    """Ordered list of text and tool-call blocks."""

    stop_reason: Literal["end_turn", "tool_use", "max_tokens", "stop"]
    """Why the model stopped generating."""

    input_tokens: int = 0
    output_tokens: int = 0


# ---------------------------------------------------------------------------
# Streaming events
# ---------------------------------------------------------------------------

@dataclass
class TextDelta:
    """Incremental text token emitted during streaming."""

    type: Literal["text_delta"] = "text_delta"
    text: str = ""


@dataclass
class ToolUseDelta:
    """Incremental tool-call chunk emitted during streaming.

    Multiple ``ToolUseDelta`` events with the same ``index`` belong to the
    same tool call.  ``input_json_delta`` is a partial JSON string that must
    be concatenated before parsing.
    """

    type: Literal["tool_use_delta"] = "tool_use_delta"
    index: int = 0
    id: str = ""
    name: str = ""
    input_json_delta: str = ""


@dataclass
class StreamEnd:
    """Terminal streaming event carrying the final assembled response."""

    type: Literal["stream_end"] = "stream_end"
    response: LLMResponse = field(default_factory=lambda: LLMResponse([], "end_turn"))


StreamEvent = TextDelta | ToolUseDelta | StreamEnd


# ---------------------------------------------------------------------------
# Abstract client
# ---------------------------------------------------------------------------

class LLMClient(ABC):
    """Abstract LLM client.  All providers implement this interface.

    Implementations must normalize their provider-specific response formats
    into the types defined in this module before returning / yielding.
    """

    @abstractmethod
    def chat(
        self,
        messages: list[dict],
        tools: list[dict],
        system: str = "",
        max_tokens: int = 8096,
        json_schema: dict | None = None,
    ) -> LLMResponse:
        """Send a full conversation and return the complete response.

        Args:
            messages:    Conversation history in Anthropic-native format.
            tools:       Tool definitions in Anthropic-native schema.
            system:      Optional system prompt string.
            max_tokens:  Maximum tokens to generate.
            json_schema: Optional JSON Schema dict. When provided, providers
                         that support native structured output (OpenAI, Codex)
                         will enforce the schema at the API level. Anthropic
                         relies on prompt injection only.

        Returns:
            Normalized :class:`LLMResponse`.
        """

    @abstractmethod
    def stream_chat(
        self,
        messages: list[dict],
        tools: list[dict],
        system: str = "",
        max_tokens: int = 8096,
    ) -> Iterator[StreamEvent]:
        """Stream a conversation, yielding events as tokens arrive.

        Yields :class:`TextDelta` and :class:`ToolUseDelta` events during
        generation, followed by a single terminal :class:`StreamEnd` event.
        JSON schema mode is incompatible with streaming and is handled
        exclusively via :meth:`chat`.

        Args:
            messages:   Conversation history in Anthropic-native format.
            tools:      Tool definitions in Anthropic-native schema.
            system:     Optional system prompt string.
            max_tokens: Maximum tokens to generate.

        Yields:
            :class:`StreamEvent` instances.
        """
