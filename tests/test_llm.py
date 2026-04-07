"""Tests for loca.llm — LLM clients and format conversion.

All SDK API calls are mocked; no real network traffic in these tests.
Covers format conversion helpers for OpenAI Chat Completions, OpenAI Responses
(Codex), and Anthropic Messages APIs.
"""

from __future__ import annotations

import io
import json
from contextlib import redirect_stderr
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from loca.llm.anthropic_client import _parse_message
from loca.llm.base import (
    LLMResponse,
    TextBlock,
    ToolUseBlock,
)
from loca.llm.codex_client import _parse_response, _to_responses_input, _to_responses_tool
from loca.llm.openai_client import (
    _map_finish_reason,
    _parse_completion,
    _to_openai_messages,
    _to_openai_tool,
)


# ---------------------------------------------------------------------------
# Helpers — build lightweight mock SDK objects via SimpleNamespace
# ---------------------------------------------------------------------------

def _ns(**kwargs):
    """Create a SimpleNamespace with given attributes."""
    return SimpleNamespace(**kwargs)


def _oai_completion(
    content: str | None = None,
    tool_calls: list | None = None,
    finish_reason: str = "stop",
    prompt_tokens: int = 10,
    completion_tokens: int = 5,
):
    """Build a mock OpenAI ChatCompletion object."""
    msg = _ns(content=content, tool_calls=tool_calls or [])
    choice = _ns(message=msg, finish_reason=finish_reason)
    usage = _ns(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens)
    return _ns(choices=[choice], usage=usage)


def _oai_tool_call(id: str, name: str, arguments: str):
    """Build a mock OpenAI tool call object."""
    func = _ns(name=name, arguments=arguments)
    return _ns(id=id, function=func)


def _responses_output_message(text: str):
    """Build a mock Responses API output message item."""
    block = _ns(type="output_text", text=text)
    return _ns(type="message", content=[block])


def _responses_function_call(call_id: str, name: str, arguments: str):
    """Build a mock Responses API function_call output item."""
    return _ns(
        type="function_call",
        call_id=call_id,
        id=call_id,
        name=name,
        arguments=arguments,
    )


def _responses_response(
    output: list | None = None,
    input_tokens: int = 10,
    output_tokens: int = 5,
):
    """Build a mock Responses API Response object."""
    usage = _ns(input_tokens=input_tokens, output_tokens=output_tokens)
    return _ns(output=output or [], usage=usage)


class _ResponsesStreamManager:
    """Minimal context manager that mimics openai.responses.stream()."""

    def __init__(self, final_response, captured: dict, kwargs: dict):
        self._final_response = final_response
        self._captured = captured
        self._kwargs = kwargs

    def __enter__(self):
        self._captured.update(self._kwargs)
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def __iter__(self):
        return iter(())

    def get_final_response(self):
        return self._final_response


def _anthropic_message(
    content_blocks: list | None = None,
    stop_reason: str = "end_turn",
    input_tokens: int = 10,
    output_tokens: int = 5,
):
    """Build a mock Anthropic Message object."""
    usage = _ns(input_tokens=input_tokens, output_tokens=output_tokens)
    return _ns(
        content=content_blocks or [],
        stop_reason=stop_reason,
        usage=usage,
    )


def _anthropic_text_block(text: str):
    """Build a mock Anthropic text content block."""
    return _ns(type="text", text=text)


def _anthropic_tool_use_block(id: str, name: str, input: dict):
    """Build a mock Anthropic tool_use content block."""
    return _ns(type="tool_use", id=id, name=name, input=input)


# ===========================================================================
# OpenAI Chat Completions: _to_openai_messages
# ===========================================================================

class TestToOpenAIMessages:
    def test_plain_string_user_message(self):
        msgs = [{"role": "user", "content": "hello"}]
        result = _to_openai_messages(msgs)
        assert result == [{"role": "user", "content": "hello"}]

    def test_system_prompt_prepended(self):
        msgs = [{"role": "user", "content": "hi"}]
        result = _to_openai_messages(msgs, system="You are a helper.")
        assert result[0] == {"role": "system", "content": "You are a helper."}
        assert result[1] == {"role": "user", "content": "hi"}

    def test_no_system_no_prefix(self):
        msgs = [{"role": "user", "content": "hi"}]
        result = _to_openai_messages(msgs, system="")
        assert all(r["role"] != "system" for r in result)

    def test_assistant_text_blocks_joined(self):
        msgs = [{
            "role": "assistant",
            "content": [
                {"type": "text", "text": "Hello"},
                {"type": "text", "text": "World"},
            ],
        }]
        result = _to_openai_messages(msgs)
        assert len(result) == 1
        assert result[0]["role"] == "assistant"
        assert result[0]["content"] == "Hello World"

    def test_assistant_tool_use_becomes_tool_calls(self):
        msgs = [{
            "role": "assistant",
            "content": [{
                "type": "tool_use",
                "id": "tool_1",
                "name": "read_file",
                "input": {"path": "/tmp/f.txt"},
            }],
        }]
        result = _to_openai_messages(msgs)
        assert len(result) == 1
        assert "tool_calls" in result[0]
        tc = result[0]["tool_calls"][0]
        assert tc["id"] == "tool_1"
        assert tc["type"] == "function"
        assert tc["function"]["name"] == "read_file"
        assert json.loads(tc["function"]["arguments"]) == {"path": "/tmp/f.txt"}

    def test_user_tool_result_becomes_tool_role(self):
        msgs = [{
            "role": "user",
            "content": [{
                "type": "tool_result",
                "tool_use_id": "tool_1",
                "content": "file contents",
            }],
        }]
        result = _to_openai_messages(msgs)
        assert len(result) == 1
        assert result[0]["role"] == "tool"
        assert result[0]["tool_call_id"] == "tool_1"
        assert result[0]["content"] == "file contents"

    def test_user_mixed_text_and_tool_result(self):
        msgs = [{
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "t1", "content": "ok"},
                {"type": "text", "text": "done"},
            ],
        }]
        result = _to_openai_messages(msgs)
        # Tool result message first, plain user text second
        assert result[0]["role"] == "tool"
        assert result[1]["role"] == "user"
        assert result[1]["content"] == "done"

    def test_multiple_tool_results(self):
        msgs = [{
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "t1", "content": "r1"},
                {"type": "tool_result", "tool_use_id": "t2", "content": "r2"},
            ],
        }]
        result = _to_openai_messages(msgs)
        assert len(result) == 2
        assert result[0]["tool_call_id"] == "t1"
        assert result[1]["tool_call_id"] == "t2"


# ===========================================================================
# OpenAI Chat Completions: _to_openai_tool
# ===========================================================================

class TestToOpenAITool:
    def test_full_tool_conversion(self):
        tool = {
            "name": "read_file",
            "description": "Read a file",
            "input_schema": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        }
        result = _to_openai_tool(tool)
        assert result["type"] == "function"
        assert result["function"]["name"] == "read_file"
        assert result["function"]["description"] == "Read a file"
        assert result["function"]["parameters"] == tool["input_schema"]

    def test_missing_description_defaults_empty(self):
        tool = {"name": "noop", "input_schema": {"type": "object", "properties": {}}}
        result = _to_openai_tool(tool)
        assert result["function"]["description"] == ""

    def test_missing_input_schema_defaults(self):
        tool = {"name": "noop", "description": "Do nothing"}
        result = _to_openai_tool(tool)
        assert result["function"]["parameters"] == {"type": "object", "properties": {}}


# ===========================================================================
# OpenAI Chat Completions: _parse_completion
# ===========================================================================

class TestParseCompletion:
    def test_text_only_response(self):
        comp = _oai_completion(content="Hello!", finish_reason="stop")
        resp = _parse_completion(comp)
        assert isinstance(resp, LLMResponse)
        assert len(resp.content) == 1
        assert isinstance(resp.content[0], TextBlock)
        assert resp.content[0].text == "Hello!"
        assert resp.stop_reason == "end_turn"
        assert resp.input_tokens == 10
        assert resp.output_tokens == 5

    def test_tool_call_response(self):
        tc = _oai_tool_call("id1", "read_file", '{"path": "/foo"}')
        comp = _oai_completion(tool_calls=[tc], finish_reason="tool_calls")
        resp = _parse_completion(comp)
        assert len(resp.content) == 1
        assert isinstance(resp.content[0], ToolUseBlock)
        block = resp.content[0]
        assert block.id == "id1"
        assert block.name == "read_file"
        assert block.input == {"path": "/foo"}
        assert resp.stop_reason == "tool_use"

    def test_mixed_text_and_tool(self):
        tc = _oai_tool_call("id2", "write_file", '{"path": "/bar", "content": "x"}')
        comp = _oai_completion(content="Writing...", tool_calls=[tc], finish_reason="tool_calls")
        resp = _parse_completion(comp)
        assert len(resp.content) == 2
        assert isinstance(resp.content[0], TextBlock)
        assert isinstance(resp.content[1], ToolUseBlock)

    def test_invalid_json_in_arguments_returns_empty_dict(self):
        tc = _oai_tool_call("id3", "bad_tool", "invalid json{{")
        comp = _oai_completion(tool_calls=[tc], finish_reason="tool_calls")
        resp = _parse_completion(comp)
        assert resp.content[0].input == {}

    def test_no_usage_defaults_to_zero(self):
        comp = _oai_completion(content="hi")
        comp.usage = None
        resp = _parse_completion(comp)
        assert resp.input_tokens == 0
        assert resp.output_tokens == 0

    def test_empty_tool_calls_list(self):
        comp = _oai_completion(content="hi", tool_calls=[])
        resp = _parse_completion(comp)
        assert len(resp.content) == 1
        assert isinstance(resp.content[0], TextBlock)


# ===========================================================================
# OpenAI Chat Completions: _map_finish_reason
# ===========================================================================

class TestMapFinishReason:
    @pytest.mark.parametrize("reason,expected", [
        ("stop", "end_turn"),
        ("tool_calls", "tool_use"),
        ("length", "max_tokens"),
        ("unknown_reason", "end_turn"),
        ("content_filter", "end_turn"),
    ])
    def test_mapping(self, reason, expected):
        assert _map_finish_reason(reason) == expected


# ===========================================================================
# Codex Responses API: _to_responses_input
# ===========================================================================

class TestToResponsesInput:
    def test_plain_string_user(self):
        msgs = [{"role": "user", "content": "hello"}]
        result = _to_responses_input(msgs)
        assert result == [{"role": "user", "content": "hello"}]

    def test_assistant_text_block(self):
        msgs = [{"role": "assistant", "content": [{"type": "text", "text": "hi"}]}]
        result = _to_responses_input(msgs)
        assert len(result) == 1
        assert result[0] == {"role": "assistant", "content": "hi"}

    def test_assistant_multiple_text_blocks_joined(self):
        msgs = [{
            "role": "assistant",
            "content": [
                {"type": "text", "text": "Hello"},
                {"type": "text", "text": "World"},
            ],
        }]
        result = _to_responses_input(msgs)
        assert result[0]["content"] == "Hello World"

    def test_assistant_tool_use_becomes_function_call(self):
        msgs = [{
            "role": "assistant",
            "content": [{
                "type": "tool_use",
                "id": "tool_1",
                "name": "read_file",
                "input": {"path": "/tmp/f"},
            }],
        }]
        result = _to_responses_input(msgs)
        assert len(result) == 1
        item = result[0]
        assert item["type"] == "function_call"
        assert item["name"] == "read_file"
        assert item["call_id"] == "tool_1"
        assert json.loads(item["arguments"]) == {"path": "/tmp/f"}

    def test_assistant_text_flushed_before_tool_call(self):
        msgs = [{
            "role": "assistant",
            "content": [
                {"type": "text", "text": "Let me read it."},
                {"type": "tool_use", "id": "t1", "name": "read_file", "input": {}},
            ],
        }]
        result = _to_responses_input(msgs)
        # Text message first, then function_call item
        assert result[0]["role"] == "assistant"
        assert result[0]["content"] == "Let me read it."
        assert result[1]["type"] == "function_call"

    def test_user_tool_result_becomes_function_call_output(self):
        msgs = [{
            "role": "user",
            "content": [{
                "type": "tool_result",
                "tool_use_id": "tool_1",
                "content": "file data",
            }],
        }]
        result = _to_responses_input(msgs)
        assert len(result) == 1
        item = result[0]
        assert item["type"] == "function_call_output"
        assert item["call_id"] == "tool_1"
        assert item["output"] == "file data"

    def test_user_tool_result_and_text(self):
        msgs = [{
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "t1", "content": "ok"},
                {"type": "text", "text": "continue"},
            ],
        }]
        result = _to_responses_input(msgs)
        assert result[0]["type"] == "function_call_output"
        assert result[1]["role"] == "user"
        assert result[1]["content"] == "continue"

    def test_multiple_tool_results_in_user_turn(self):
        msgs = [{
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "t1", "content": "r1"},
                {"type": "tool_result", "tool_use_id": "t2", "content": "r2"},
            ],
        }]
        result = _to_responses_input(msgs)
        assert len(result) == 2
        assert result[0]["call_id"] == "t1"
        assert result[1]["call_id"] == "t2"


# ===========================================================================
# Codex Responses API: _to_responses_tool
# ===========================================================================

class TestToResponsesTool:
    def test_full_tool_conversion(self):
        tool = {
            "name": "shell_exec",
            "description": "Run a shell command",
            "input_schema": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        }
        result = _to_responses_tool(tool)
        assert result["type"] == "function"
        assert result["name"] == "shell_exec"
        assert result["description"] == "Run a shell command"
        assert result["parameters"] == tool["input_schema"]

    def test_missing_description_defaults_empty(self):
        tool = {"name": "noop", "input_schema": {"type": "object", "properties": {}}}
        result = _to_responses_tool(tool)
        assert result["description"] == ""

    def test_missing_input_schema_defaults(self):
        tool = {"name": "noop", "description": "nothing"}
        result = _to_responses_tool(tool)
        assert result["parameters"] == {"type": "object", "properties": {}}

    def test_name_at_top_level_not_nested(self):
        """Responses API puts name at top level; Chat Completions nests under function."""
        tool = {"name": "my_tool", "description": "desc", "input_schema": {}}
        result = _to_responses_tool(tool)
        assert "name" in result
        assert "function" not in result


# ===========================================================================
# Codex Responses API: _parse_response
# ===========================================================================

class TestParseResponse:
    def test_text_only_response(self):
        resp = _responses_response(output=[_responses_output_message("Hello!")])
        result = _parse_response(resp)
        assert isinstance(result, LLMResponse)
        assert len(result.content) == 1
        assert isinstance(result.content[0], TextBlock)
        assert result.content[0].text == "Hello!"
        assert result.stop_reason == "end_turn"
        assert result.input_tokens == 10
        assert result.output_tokens == 5

    def test_function_call_response(self):
        resp = _responses_response(
            output=[_responses_function_call("c1", "read_file", '{"path": "/foo"}')],
        )
        result = _parse_response(resp)
        assert len(result.content) == 1
        assert isinstance(result.content[0], ToolUseBlock)
        block = result.content[0]
        assert block.id == "c1"
        assert block.name == "read_file"
        assert block.input == {"path": "/foo"}
        assert result.stop_reason == "tool_use"

    def test_mixed_text_and_function_call(self):
        resp = _responses_response(output=[
            _responses_output_message("Running..."),
            _responses_function_call("c2", "shell_exec", '{"command": "ls"}'),
        ])
        result = _parse_response(resp)
        assert len(result.content) == 2
        assert isinstance(result.content[0], TextBlock)
        assert isinstance(result.content[1], ToolUseBlock)
        assert result.stop_reason == "tool_use"

    def test_empty_output_is_end_turn(self):
        resp = _responses_response(output=[])
        result = _parse_response(resp)
        assert result.content == []
        assert result.stop_reason == "end_turn"

    def test_invalid_json_arguments_returns_empty_dict(self):
        resp = _responses_response(
            output=[_responses_function_call("c3", "bad", "not json{{")],
        )
        result = _parse_response(resp)
        assert result.content[0].input == {}

    def test_no_usage_defaults_to_zero(self):
        resp = _responses_response()
        resp.usage = None
        result = _parse_response(resp)
        assert result.input_tokens == 0
        assert result.output_tokens == 0

    def test_call_id_fallback_to_id(self):
        """When call_id is absent, falls back to id attribute."""
        item = _ns(type="function_call", id="fallback_id", name="tool", arguments="{}")
        # No call_id attribute — getattr should fallback to id
        resp = _responses_response(output=[item])
        result = _parse_response(resp)
        assert result.content[0].id == "fallback_id"

    def test_failed_status_raises_runtime_error(self):
        """Response with status='failed' should raise RuntimeError."""
        error = _ns(code="content_filter", message="Content was filtered")
        resp = _ns(
            status="failed",
            error=error,
            output=[],
            usage=_ns(input_tokens=10, output_tokens=0),
        )
        with pytest.raises(RuntimeError, match="failed.*content_filter"):
            _parse_response(resp)

    def test_incomplete_status_raises_runtime_error(self):
        """Response with status='incomplete' should raise RuntimeError."""
        resp = _ns(
            status="incomplete",
            incomplete_details=_ns(reason="max_output_tokens"),
            output=[],
            usage=_ns(input_tokens=10, output_tokens=100),
        )
        with pytest.raises(RuntimeError, match="incomplete.*max_output_tokens"):
            _parse_response(resp)

    def test_refusal_content_surfaced_as_text(self):
        """Refusal blocks should be surfaced as TextBlock content."""
        refusal_block = _ns(type="refusal", refusal="I cannot help with that.")
        message_item = _ns(type="message", content=[refusal_block])
        resp = _ns(
            status="completed",
            output=[message_item],
            usage=_ns(input_tokens=10, output_tokens=5),
        )
        result = _parse_response(resp)
        assert len(result.content) == 1
        assert isinstance(result.content[0], TextBlock)
        assert result.content[0].text == "I cannot help with that."

    def test_none_output_treated_as_empty(self):
        """Response with output=None should not raise."""
        resp = _ns(
            status="completed",
            output=None,
            usage=_ns(input_tokens=10, output_tokens=0),
        )
        result = _parse_response(resp)
        assert result.content == []
        assert result.stop_reason == "end_turn"


# ===========================================================================
# Anthropic: _parse_message
# ===========================================================================

class TestParseAnthropicMessage:
    def test_text_only(self):
        msg = _anthropic_message(
            content_blocks=[_anthropic_text_block("Hello!")],
            stop_reason="end_turn",
        )
        result = _parse_message(msg)
        assert len(result.content) == 1
        assert isinstance(result.content[0], TextBlock)
        assert result.content[0].text == "Hello!"
        assert result.stop_reason == "end_turn"

    def test_tool_use_block(self):
        msg = _anthropic_message(
            content_blocks=[_anthropic_tool_use_block("id1", "read_file", {"path": "/x"})],
            stop_reason="tool_use",
        )
        result = _parse_message(msg)
        assert len(result.content) == 1
        assert isinstance(result.content[0], ToolUseBlock)
        block = result.content[0]
        assert block.id == "id1"
        assert block.name == "read_file"
        assert block.input == {"path": "/x"}
        assert result.stop_reason == "tool_use"

    def test_usage_tokens(self):
        msg = _anthropic_message(
            content_blocks=[_anthropic_text_block("hi")],
            input_tokens=20,
            output_tokens=8,
        )
        result = _parse_message(msg)
        assert result.input_tokens == 20
        assert result.output_tokens == 8

    def test_empty_content(self):
        msg = _anthropic_message(content_blocks=[], stop_reason="end_turn")
        result = _parse_message(msg)
        assert result.content == []

    def test_mixed_text_and_tool(self):
        msg = _anthropic_message(
            content_blocks=[
                _anthropic_text_block("Thinking..."),
                _anthropic_tool_use_block("id2", "shell_exec", {"command": "ls"}),
            ],
            stop_reason="tool_use",
        )
        result = _parse_message(msg)
        assert len(result.content) == 2
        assert isinstance(result.content[0], TextBlock)
        assert isinstance(result.content[1], ToolUseBlock)


# ===========================================================================
# Factory: get_llm_client
# ===========================================================================

class TestGetLLMClient:
    def test_anthropic_provider(self):
        from loca.config import LocaConfig, ModelConfig
        from loca.llm import get_llm_client
        from loca.llm.anthropic_client import AnthropicClient

        config = LocaConfig(model=ModelConfig(provider="anthropic", api_key="sk-ant-test"))
        client = get_llm_client(config)
        assert isinstance(client, AnthropicClient)

    def test_openai_provider(self):
        from loca.config import LocaConfig, ModelConfig
        from loca.llm import get_llm_client
        from loca.llm.openai_client import OpenAIClient

        config = LocaConfig(model=ModelConfig(provider="openai", api_key="sk-test"))
        client = get_llm_client(config)
        assert isinstance(client, OpenAIClient)

    def test_openai_provider_passes_base_url(self):
        from loca.config import LocaConfig, ModelConfig
        from loca.llm import get_llm_client
        from loca.llm.openai_client import OpenAIClient

        config = LocaConfig(
            model=ModelConfig(
                provider="openai",
                api_key="sk-test",
                base_url="https://custom.example/v1",
            )
        )
        client = get_llm_client(config)
        assert isinstance(client, OpenAIClient)
        assert "custom.example" in str(client._client.base_url)

    def test_anthropic_provider_passes_base_url_to_sdk(self):
        captured: dict = {}

        def fake_anthropic(**kw):
            captured.update(kw)
            m = MagicMock()
            m.messages = MagicMock()
            return m

        with patch("loca.llm.anthropic_client.anthropic.Anthropic", side_effect=fake_anthropic):
            from loca.llm.anthropic_client import AnthropicClient

            AnthropicClient(
                api_key="sk-ant",
                model="claude-sonnet-4-6",
                base_url="https://proxy.example/v1",
            )
        assert captured.get("api_key") == "sk-ant"
        assert captured.get("base_url") == "https://proxy.example/v1"

    def test_get_llm_client_anthropic_passes_base_url(self):
        captured: dict = {}

        def fake_anthropic(**kw):
            captured.update(kw)
            m = MagicMock()
            m.messages = MagicMock()
            return m

        with patch("loca.llm.anthropic_client.anthropic.Anthropic", side_effect=fake_anthropic):
            from loca.config import LocaConfig, ModelConfig
            from loca.llm import get_llm_client

            config = LocaConfig(
                model=ModelConfig(
                    provider="anthropic",
                    api_key="sk-ant",
                    base_url="https://custom.ant/v1",
                )
            )
            get_llm_client(config)
        assert captured.get("base_url") == "https://custom.ant/v1"

    def test_openai_codex_without_token_raises(self):
        from loca.config import LocaConfig, ModelConfig
        from loca.llm import get_llm_client

        config = LocaConfig(model=ModelConfig(provider="openai-codex"))
        with patch("loca.auth.get_valid_token", return_value=None):
            with pytest.raises(RuntimeError, match="No valid Codex OAuth token"):
                get_llm_client(config)

    def test_openai_codex_with_token_returns_codex_client(self):
        from loca.config import LocaConfig, ModelConfig
        from loca.llm import get_llm_client
        from loca.llm.codex_client import CodexClient

        config = LocaConfig(model=ModelConfig(provider="openai-codex"))
        mock_tokens = {"access": "fake_token", "accountId": "acct_123"}
        with patch("loca.auth.get_valid_token", return_value=mock_tokens):
            client = get_llm_client(config)
        assert isinstance(client, CodexClient)


# ===========================================================================
# Sampling params — AnthropicClient
# ===========================================================================

class TestAnthropicClientSamplingParams:
    """Verify temperature/top_p/thinking are forwarded to messages.create."""

    def _client(self, model: str = "claude-3-7-sonnet-20250219", **kwargs):
        from loca.llm.anthropic_client import AnthropicClient
        return AnthropicClient(api_key="sk-test", model=model, **kwargs)

    def _mock_response(self):
        return _anthropic_message(
            content_blocks=[_anthropic_text_block("ok")], stop_reason="end_turn"
        )

    def _call_kwargs(self, client):
        """Call client.chat() with a mocked SDK and return the kwargs sent to create()."""
        captured = {}
        def fake_create(**kw):
            captured.update(kw)
            return self._mock_response()
        client._client.messages.create = fake_create
        client.chat([], [])
        return captured

    def test_temperature_passed_when_set(self):
        kw = self._call_kwargs(self._client(temperature=0.3))
        assert kw["temperature"] == 0.3

    def test_top_p_passed_when_set(self):
        kw = self._call_kwargs(self._client(top_p=0.9))
        assert kw["top_p"] == 0.9

    def test_temperature_absent_when_none(self):
        kw = self._call_kwargs(self._client())
        assert "temperature" not in kw

    def test_top_p_absent_when_none(self):
        kw = self._call_kwargs(self._client())
        assert "top_p" not in kw

    def test_thinking_block_added(self):
        kw = self._call_kwargs(self._client(thinking_budget_tokens=2048))
        assert kw["thinking"] == {"type": "enabled", "budget_tokens": 2048}

    def test_temperature_skipped_when_thinking_enabled(self):
        kw = self._call_kwargs(self._client(temperature=0.7, thinking_budget_tokens=2048))
        assert "temperature" not in kw

    def test_top_p_skipped_when_thinking_enabled(self):
        kw = self._call_kwargs(self._client(top_p=0.8, thinking_budget_tokens=2048))
        assert "top_p" not in kw

    def test_both_temperature_and_top_p(self):
        kw = self._call_kwargs(self._client(temperature=0.5, top_p=0.95))
        assert kw["temperature"] == 0.5
        assert kw["top_p"] == 0.95

    def test_claude_4_suppresses_top_p_when_temperature_also_set(self):
        client = self._client(model="claude-sonnet-4-6", temperature=0.5, top_p=0.95)
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            kw = self._call_kwargs(client)
        assert kw["temperature"] == 0.5
        assert "top_p" not in kw
        logged = stderr.getvalue()
        assert "Claude 4+ models accept only one of temperature or top_p" in logged


# ===========================================================================
# Sampling params — OpenAIClient
# ===========================================================================

class TestOpenAIClientSamplingParams:
    """Verify temperature/top_p/reasoning_effort are forwarded to completions.create."""

    def _client(self, model: str = "gpt-4o", **kwargs):
        from loca.llm.openai_client import OpenAIClient
        return OpenAIClient(api_key="sk-test", model=model, **kwargs)

    def _mock_response(self):
        return _oai_completion(content="ok", finish_reason="stop")

    def _call_kwargs(self, client):
        captured = {}
        def fake_create(**kw):
            captured.update(kw)
            return self._mock_response()
        client._client.chat.completions.create = fake_create
        client.chat([], [])
        return captured

    def test_temperature_passed_when_set(self):
        kw = self._call_kwargs(self._client(temperature=0.4))
        assert kw["temperature"] == 0.4

    def test_top_p_passed_when_set(self):
        kw = self._call_kwargs(self._client(top_p=0.85))
        assert kw["top_p"] == 0.85

    def test_temperature_absent_when_none(self):
        kw = self._call_kwargs(self._client())
        assert "temperature" not in kw

    def test_reasoning_effort_passed_when_set(self):
        kw = self._call_kwargs(self._client(reasoning_effort="high"))
        assert kw["reasoning_effort"] == "high"

    def test_reasoning_effort_none_passed_for_gpt_5_4(self):
        kw = self._call_kwargs(self._client(model="gpt-5.4", reasoning_effort="none"))
        assert kw["reasoning_effort"] == "none"

    def test_temperature_passed_for_gpt_5_4_when_reasoning_none(self):
        kw = self._call_kwargs(
            self._client(model="gpt-5.4", temperature=0.5, reasoning_effort="none")
        )
        assert kw["reasoning_effort"] == "none"
        assert kw["temperature"] == 0.5

    def test_temperature_skipped_when_reasoning_effort_set(self):
        kw = self._call_kwargs(self._client(temperature=0.5, reasoning_effort="medium"))
        assert "temperature" not in kw

    def test_top_p_skipped_when_reasoning_effort_set(self):
        kw = self._call_kwargs(self._client(top_p=0.9, reasoning_effort="low"))
        assert "top_p" not in kw

    def test_reasoning_effort_absent_when_none(self):
        kw = self._call_kwargs(self._client())
        assert "reasoning_effort" not in kw

    def test_reasoning_effort_none_omitted_for_gpt_5_pro(self):
        kw = self._call_kwargs(self._client(model="gpt-5-pro", reasoning_effort="none"))
        assert "reasoning_effort" not in kw

    def test_reasoning_effort_omitted_for_gpt_5_3_chat_latest(self):
        kw = self._call_kwargs(
            self._client(model="gpt-5.3-chat-latest", reasoning_effort="low")
        )
        assert "reasoning_effort" not in kw

    def test_temperature_skipped_for_gpt_5_even_without_reasoning_effort(self):
        kw = self._call_kwargs(self._client(model="gpt-5", temperature=0.5))
        assert "temperature" not in kw

    def test_sampling_suppression_logs_warning(self):
        client = self._client(model="gpt-5", temperature=0.5, top_p=0.9)
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            kw = self._call_kwargs(client)
        assert "temperature" not in kw
        assert "top_p" not in kw
        logged = stderr.getvalue()
        assert "suppressing unsupported sampling params" in logged
        assert "temperature, top_p" in logged

    def test_seed_passed_when_set(self):
        kw = self._call_kwargs(self._client(seed=42))
        assert kw["seed"] == 42

    def test_seed_absent_when_none(self):
        kw = self._call_kwargs(self._client())
        assert "seed" not in kw


# ===========================================================================
# Sampling params — CodexClient
# ===========================================================================

class TestCodexClientSamplingParams:
    """Verify temperature/top_p/reasoning are forwarded to responses.stream."""

    def _client(self, model: str = "gpt-5.2-codex", **kwargs):
        from loca.llm.codex_client import CodexClient
        return CodexClient(
            access_token="tok", account_id="acct", model=model, **kwargs
        )

    def _mock_response(self):
        return _responses_response(output=[_responses_output_message("ok")])

    def _call_kwargs(self, client):
        captured = {}
        def fake_stream(**kw):
            return _ResponsesStreamManager(self._mock_response(), captured, kw)
        client._client.responses.stream = fake_stream
        client.chat([], [])
        return captured

    def test_temperature_skipped_for_codex_models(self):
        kw = self._call_kwargs(self._client(temperature=0.6))
        assert "temperature" not in kw

    def test_top_p_skipped_for_codex_models(self):
        kw = self._call_kwargs(self._client(top_p=0.7))
        assert "top_p" not in kw

    def test_temperature_absent_when_none(self):
        kw = self._call_kwargs(self._client())
        assert "temperature" not in kw

    def test_reasoning_effort_sent_as_reasoning_dict(self):
        kw = self._call_kwargs(self._client(reasoning_effort="medium"))
        assert kw["reasoning"] == {"effort": "medium"}

    def test_reasoning_effort_none_omitted_for_gpt_5_2_codex(self):
        kw = self._call_kwargs(self._client(reasoning_effort="none"))
        assert "reasoning" not in kw

    def test_reasoning_effort_none_passed_for_gpt_5_1_codex_max(self):
        kw = self._call_kwargs(
            self._client(model="gpt-5.1-codex-max", reasoning_effort="none")
        )
        assert kw["reasoning"] == {"effort": "none"}

    def test_temperature_still_skipped_for_gpt_5_1_codex_max(self):
        kw = self._call_kwargs(
            self._client(
                model="gpt-5.1-codex-max",
                temperature=0.4,
                reasoning_effort="none",
            )
        )
        assert kw["reasoning"] == {"effort": "none"}
        assert "temperature" not in kw

    def test_temperature_skipped_when_reasoning_set(self):
        kw = self._call_kwargs(self._client(temperature=0.5, reasoning_effort="high"))
        assert "temperature" not in kw

    def test_top_p_skipped_when_reasoning_set(self):
        kw = self._call_kwargs(self._client(top_p=0.9, reasoning_effort="low"))
        assert "top_p" not in kw

    def test_reasoning_absent_when_none(self):
        kw = self._call_kwargs(self._client())
        assert "reasoning" not in kw

    def test_xhigh_reasoning_effort_round_trips(self):
        kw = self._call_kwargs(self._client(model="gpt-5.3-codex", reasoning_effort="xhigh"))
        assert kw["reasoning"] == {"effort": "xhigh"}

    def test_sampling_suppression_logs_warning(self):
        client = self._client(model="gpt-5.2-codex", temperature=0.6, top_p=0.7)
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            kw = self._call_kwargs(client)
        assert "temperature" not in kw
        assert "top_p" not in kw
        logged = stderr.getvalue()
        assert "suppressing unsupported sampling params" in logged
        assert "temperature, top_p" in logged

    def test_seed_passed_when_set(self):
        kw = self._call_kwargs(self._client(seed=99))
        assert kw["seed"] == 99

    def test_seed_absent_when_none(self):
        kw = self._call_kwargs(self._client())
        assert "seed" not in kw


# ===========================================================================
# Config — new ModelConfig fields
# ===========================================================================

class TestModelConfigSamplingFields:
    def test_defaults_are_none(self):
        from loca.config import ModelConfig
        m = ModelConfig(provider="anthropic", api_key="k")
        assert m.temperature is None
        assert m.top_p is None
        assert m.reasoning_effort is None
        assert m.thinking_budget_tokens is None
        assert m.seed is None

    def test_temperature_round_trips(self):
        from loca.config import ModelConfig
        m = ModelConfig(provider="anthropic", api_key="k", temperature=0.5)
        assert m.temperature == 0.5

    def test_reasoning_effort_validated(self):
        from loca.config import ModelConfig
        import pytest
        with pytest.raises(Exception):
            ModelConfig(provider="openai", api_key="k", reasoning_effort="extreme")

    def test_reasoning_effort_none_validates(self):
        from loca.config import ModelConfig
        m = ModelConfig(provider="openai", api_key="k", reasoning_effort="none")
        assert m.reasoning_effort == "none"

    def test_reasoning_effort_minimal_validates(self):
        from loca.config import ModelConfig
        m = ModelConfig(provider="openai", api_key="k", reasoning_effort="minimal")
        assert m.reasoning_effort == "minimal"

    def test_reasoning_effort_xhigh_validates(self):
        from loca.config import ModelConfig
        m = ModelConfig(provider="openai", api_key="k", reasoning_effort="xhigh")
        assert m.reasoning_effort == "xhigh"

    def test_get_llm_client_passes_temperature(self):
        from loca.config import LocaConfig, ModelConfig
        from loca.llm import get_llm_client
        from loca.llm.anthropic_client import AnthropicClient
        config = LocaConfig(model=ModelConfig(provider="anthropic", api_key="k", temperature=0.2))
        client = get_llm_client(config)
        assert isinstance(client, AnthropicClient)
        assert client._temperature == 0.2

    def test_get_llm_client_passes_reasoning_effort(self):
        from loca.config import LocaConfig, ModelConfig
        from loca.llm import get_llm_client
        from loca.llm.openai_client import OpenAIClient
        config = LocaConfig(model=ModelConfig(provider="openai", api_key="k", reasoning_effort="low"))
        client = get_llm_client(config)
        assert isinstance(client, OpenAIClient)
        assert client._reasoning_effort == "low"

    def test_get_llm_client_passes_seed_openai(self):
        from loca.config import LocaConfig, ModelConfig
        from loca.llm import get_llm_client
        from loca.llm.openai_client import OpenAIClient
        config = LocaConfig(model=ModelConfig(provider="openai", api_key="k", seed=7))
        client = get_llm_client(config)
        assert isinstance(client, OpenAIClient)
        assert client._seed == 7
