"""Tests for loca.schema_validator and Agent JSON-schema mode.

Imports MockLLMClient and helpers from test_agent to avoid duplication.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from loca.agent import Agent, AgentResult
from loca.schema_validator import extract_json, load_schema, validate
from tests.test_agent import (
    EchoTool,
    MockLLMClient,
    _registry,
    _text_response,
    _tool_response,
)


# ---------------------------------------------------------------------------
# load_schema
# ---------------------------------------------------------------------------

class TestLoadSchema:
    def test_inline_json_object(self):
        schema = load_schema('{"type": "object"}')
        assert schema == {"type": "object"}

    def test_inline_with_properties(self):
        raw = '{"type": "object", "properties": {"name": {"type": "string"}}}'
        schema = load_schema(raw)
        assert schema["properties"]["name"] == {"type": "string"}

    def test_file_path(self, tmp_path: Path):
        f = tmp_path / "schema.json"
        f.write_text('{"type": "object", "properties": {"x": {"type": "integer"}}}')
        schema = load_schema(str(f))
        assert schema["properties"]["x"] == {"type": "integer"}

    def test_file_path_preferred_over_inline_parse(self, tmp_path: Path):
        """If the string is a valid path, the file is read (not parsed as JSON)."""
        f = tmp_path / "s.json"
        f.write_text('{"type": "object"}')
        schema = load_schema(str(f))
        assert schema == {"type": "object"}

    def test_invalid_inline_raises(self):
        with pytest.raises(ValueError, match="valid file path nor valid JSON"):
            load_schema("not json at all {{")

    def test_file_with_invalid_json_raises(self, tmp_path: Path):
        f = tmp_path / "bad.json"
        f.write_text("{invalid json}")
        with pytest.raises(ValueError, match="Invalid JSON in schema file"):
            load_schema(str(f))

    def test_non_object_raises(self):
        with pytest.raises(ValueError, match="JSON object"):
            load_schema("[1, 2, 3]")


# ---------------------------------------------------------------------------
# extract_json
# ---------------------------------------------------------------------------

class TestExtractJson:
    def test_raw_json_object(self):
        assert extract_json('{"key": "value"}') == {"key": "value"}

    def test_json_in_json_fences(self):
        text = '```json\n{"key": "value"}\n```'
        assert extract_json(text) == {"key": "value"}

    def test_json_in_plain_fences(self):
        text = '```\n{"key": "value"}\n```'
        assert extract_json(text) == {"key": "value"}

    def test_json_with_surrounding_prose(self):
        text = 'Here is the result:\n{"key": "value"}\nDone.'
        assert extract_json(text) == {"key": "value"}

    def test_nested_object(self):
        text = '{"a": {"b": 1}}'
        assert extract_json(text) == {"a": {"b": 1}}

    def test_returns_none_for_plain_text(self):
        assert extract_json("No JSON here.") is None

    def test_returns_none_for_array(self):
        assert extract_json("[1, 2, 3]") is None

    def test_returns_none_for_empty_string(self):
        assert extract_json("") is None

    def test_whitespace_around_json(self):
        assert extract_json('  \n  {"x": 1}  \n  ') == {"x": 1}

    def test_fenced_json_with_extra_text_after_fence(self):
        text = '```json\n{"result": "ok"}\n```\nSome trailing note.'
        assert extract_json(text) == {"result": "ok"}


# ---------------------------------------------------------------------------
# validate
# ---------------------------------------------------------------------------

_SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "age": {"type": "integer"},
    },
    "required": ["name"],
}


class TestValidate:
    def test_valid_data_returns_empty_list(self):
        assert validate({"name": "Alice", "age": 30}, _SCHEMA) == []

    def test_valid_data_extra_field_allowed(self):
        assert validate({"name": "Bob", "extra": True}, _SCHEMA) == []

    def test_missing_required_field(self):
        errors = validate({"age": 30}, _SCHEMA)
        assert len(errors) >= 1
        assert any("name" in e for e in errors)

    def test_wrong_type_for_field(self):
        errors = validate({"name": 123}, _SCHEMA)
        assert len(errors) >= 1

    def test_none_data_returns_error(self):
        errors = validate(None, _SCHEMA)
        assert len(errors) == 1
        assert "valid JSON object" in errors[0]

    def test_empty_dict_with_required_fails(self):
        errors = validate({}, _SCHEMA)
        assert len(errors) >= 1

    def test_empty_dict_no_required_passes(self):
        schema = {"type": "object", "properties": {"x": {"type": "string"}}}
        assert validate({}, schema) == []


# ---------------------------------------------------------------------------
# Agent — JSON schema mode
# ---------------------------------------------------------------------------

_OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string"}},
    "required": ["answer"],
}


def _json_agent(responses, **kwargs) -> tuple[Agent, MockLLMClient]:
    llm = MockLLMClient(responses)
    ag = Agent(
        llm=llm,
        tools=_registry(),
        stream=False,
        json_schema=_OUTPUT_SCHEMA,
        **kwargs,
    )
    return ag, llm


class TestAgentJsonMode:
    def test_valid_json_response_populates_json_output(self):
        ag, _ = _json_agent([_text_response('{"answer": "hello"}')])
        result = ag.run("test")
        assert result.stop_reason == "end_turn"
        assert result.json_output == {"answer": "hello"}

    def test_json_in_fences_is_extracted(self):
        ag, _ = _json_agent([_text_response('```json\n{"answer": "fenced"}\n```')])
        result = ag.run("test")
        assert result.json_output == {"answer": "fenced"}

    def test_invalid_then_valid_retries_once(self):
        responses = [
            _text_response("not json at all"),
            _text_response('{"answer": "fixed"}'),
        ]
        ag, llm = _json_agent(responses, max_schema_retries=3)
        result = ag.run("test")
        assert result.json_output == {"answer": "fixed"}
        assert len(llm.calls) == 2

    def test_correction_message_appended_to_history(self):
        responses = [
            _text_response("bad"),
            _text_response('{"answer": "ok"}'),
        ]
        ag, _ = _json_agent(responses, max_schema_retries=3)
        result = ag.run("q")
        # messages: user, assistant(bad), user(correction), assistant(ok)
        assert len(result.messages) == 4
        correction = result.messages[2]
        assert correction["role"] == "user"
        assert "schema" in correction["content"].lower() or "validation" in correction["content"].lower()

    def test_exceeds_max_retries_returns_schema_error(self):
        responses = [_text_response("bad") for _ in range(5)]
        ag, _ = _json_agent(responses, max_schema_retries=2)
        result = ag.run("test")
        assert result.stop_reason == "schema_error"
        assert result.json_output is None
        assert result.error is not None
        assert "2" in result.error  # attempt count mentioned

    def test_streaming_disabled_when_json_schema_set(self):
        """Agent must not call stream_chat when json_schema is active."""
        stream_called = []

        class TrackingLLM(MockLLMClient):
            def stream_chat(self, *a, **kw):
                stream_called.append(True)
                return super().stream_chat(*a, **kw)

        llm = TrackingLLM([_text_response('{"answer": "ok"}')])
        ag = Agent(llm=llm, tools=_registry(), stream=True, json_schema=_OUTPUT_SCHEMA)
        ag.run("test")
        assert not stream_called

    def test_tool_calls_still_work_in_json_mode(self):
        """Tool calls in the middle of the loop are executed normally."""
        responses = [
            _tool_response("t1", "echo", {"text": "ping"}),
            _text_response('{"answer": "pong"}'),
        ]
        ag, llm = _json_agent(responses, max_schema_retries=3)
        result = ag.run("test")
        assert result.json_output == {"answer": "pong"}
        assert result.turns == 2

    def test_max_turns_still_respected(self):
        responses = [_text_response("bad") for _ in range(20)]
        ag, _ = _json_agent(responses, max_turns=3, max_schema_retries=10)
        result = ag.run("test")
        assert result.stop_reason == "max_turns"

    def test_json_output_none_without_schema(self):
        """Normal mode: json_output is always None."""
        llm = MockLLMClient([_text_response("plain answer")])
        ag = Agent(llm=llm, tools=_registry(), stream=False)
        result = ag.run("test")
        assert result.json_output is None

    def test_schema_missing_required_field_triggers_retry(self):
        responses = [
            _text_response('{"wrong_field": "value"}'),
            _text_response('{"answer": "correct"}'),
        ]
        ag, llm = _json_agent(responses, max_schema_retries=3)
        result = ag.run("test")
        assert result.json_output == {"answer": "correct"}
        assert len(llm.calls) == 2


# ---------------------------------------------------------------------------
# build_system_prompt — schema injection
# ---------------------------------------------------------------------------

class TestBuildSystemPromptWithSchema:
    def test_schema_injected_into_prompt(self, tmp_path: Path):
        from loca.context import build_system_prompt
        schema = {"type": "object", "properties": {"x": {"type": "string"}}}
        prompt = build_system_prompt(tmp_path, json_schema=schema)
        assert "Structured Output" in prompt
        assert '"type": "object"' in prompt

    def test_no_schema_no_injection(self, tmp_path: Path):
        from loca.context import build_system_prompt
        prompt = build_system_prompt(tmp_path, json_schema=None)
        assert "Structured Output" not in prompt

    def test_schema_appended_after_loca_md(self, tmp_path: Path):
        from loca.context import build_system_prompt
        (tmp_path / "LOCA.md").write_text("Custom rule.")
        schema = {"type": "object"}
        prompt = build_system_prompt(tmp_path, json_schema=schema)
        loca_pos = prompt.index("Custom rule.")
        schema_pos = prompt.index("Structured Output")
        assert loca_pos < schema_pos
