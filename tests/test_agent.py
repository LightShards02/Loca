"""Tests for loca.agent and loca.context.

Agent tests use a MockLLMClient that returns pre-configured LLMResponse
objects — no real API calls.  Context tests use tmp_path for isolation.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator
from unittest.mock import patch

import pytest

from loca.agent import Agent, AgentResult, _block_to_dict
from loca.context import (
    build_system_prompt,
    find_loca_md,
    list_sessions,
    load_session,
    save_session,
)
from loca.llm.base import (
    LLMClient,
    LLMResponse,
    StreamEnd,
    TextBlock,
    TextDelta,
    ToolUseBlock,
    ToolUseDelta,
)
from loca.tools import ToolRegistry
from loca.tools.base import BaseTool


# ===========================================================================
# Helpers — mock LLM and tools
# ===========================================================================

class MockLLMClient(LLMClient):
    """LLM client that returns pre-configured responses in sequence."""

    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = iter(responses)
        self.calls: list[tuple[list, list, str]] = []  # (messages, tools, system)

    def chat(
        self,
        messages: list[dict],
        tools: list[dict],
        system: str = "",
        max_tokens: int = 8096,
        json_schema: dict | None = None,
    ) -> LLMResponse:
        self.calls.append((messages, tools, system))
        return next(self._responses)

    def stream_chat(
        self,
        messages: list[dict],
        tools: list[dict],
        system: str = "",
        max_tokens: int = 8096,
    ) -> Iterator:
        self.calls.append((messages, tools, system))
        response = next(self._responses)
        for block in response.content:
            if isinstance(block, TextBlock):
                yield TextDelta(text=block.text)
        yield StreamEnd(response=response)


def _text_response(text: str) -> LLMResponse:
    """Build an end-turn LLMResponse with a single text block."""
    return LLMResponse(
        content=[TextBlock(text=text)],
        stop_reason="end_turn",
        input_tokens=10,
        output_tokens=5,
    )


def _tool_response(tool_id: str, tool_name: str, tool_input: dict) -> LLMResponse:
    """Build a tool-use LLMResponse."""
    return LLMResponse(
        content=[ToolUseBlock(id=tool_id, name=tool_name, input=tool_input)],
        stop_reason="tool_use",
        input_tokens=10,
        output_tokens=5,
    )


class EchoTool(BaseTool):
    """Test tool that echoes its 'text' input parameter."""

    @property
    def name(self) -> str:
        return "echo"

    def schema(self) -> dict:
        return {
            "name": "echo",
            "description": "Echo back the text input.",
            "input_schema": {
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            },
        }

    def run(self, input: dict) -> str:
        return input.get("text", "")


def _registry(*extra_tools: BaseTool) -> ToolRegistry:
    return ToolRegistry([EchoTool(), *extra_tools])


# ===========================================================================
# _block_to_dict helper
# ===========================================================================

class TestBlockToDict:
    def test_text_block(self):
        block = TextBlock(text="hello")
        d = _block_to_dict(block)
        assert d == {"type": "text", "text": "hello"}

    def test_tool_use_block(self):
        block = ToolUseBlock(id="t1", name="read_file", input={"path": "/foo"})
        d = _block_to_dict(block)
        assert d == {"type": "tool_use", "id": "t1", "name": "read_file", "input": {"path": "/foo"}}


# ===========================================================================
# Agent — non-streaming (stream=False)
# ===========================================================================

class TestAgentNonStreaming:
    def agent(self, responses: list[LLMResponse], **kwargs) -> tuple[Agent, MockLLMClient]:
        llm = MockLLMClient(responses)
        ag = Agent(llm=llm, tools=_registry(), stream=False, **kwargs)
        return ag, llm

    def test_text_only_response_terminates_in_one_turn(self):
        ag, llm = self.agent([_text_response("Done!")])
        result = ag.run("Hello")
        assert result.stop_reason == "end_turn"
        assert result.turns == 1
        assert result.error is None
        assert len(llm.calls) == 1

    def test_final_message_is_assistant_with_text(self):
        ag, _ = self.agent([_text_response("All done.")])
        result = ag.run("Do something")
        last = result.messages[-1]
        assert last["role"] == "assistant"
        assert last["content"][0]["type"] == "text"
        assert last["content"][0]["text"] == "All done."

    def test_tool_call_then_text_is_two_turns(self):
        responses = [
            _tool_response("t1", "echo", {"text": "hi"}),
            _text_response("Finished."),
        ]
        ag, llm = self.agent(responses)
        result = ag.run("Echo hi then reply")
        assert result.stop_reason == "end_turn"
        assert result.turns == 2
        assert len(llm.calls) == 2

    def test_tool_result_appended_to_history(self):
        responses = [
            _tool_response("t1", "echo", {"text": "hello"}),
            _text_response("Done."),
        ]
        ag, _ = self.agent(responses)
        result = ag.run("test")
        # Messages: user, assistant(tool_use), user(tool_result), assistant(text)
        assert len(result.messages) == 4
        tool_result_msg = result.messages[2]
        assert tool_result_msg["role"] == "user"
        assert tool_result_msg["content"][0]["type"] == "tool_result"
        assert tool_result_msg["content"][0]["content"] == "hello"

    def test_multiple_tool_calls_in_one_turn(self):
        multi_tool_resp = LLMResponse(
            content=[
                ToolUseBlock(id="t1", name="echo", input={"text": "a"}),
                ToolUseBlock(id="t2", name="echo", input={"text": "b"}),
            ],
            stop_reason="tool_use",
        )
        responses = [multi_tool_resp, _text_response("Done.")]
        ag, _ = self.agent(responses)
        result = ag.run("test")
        # Tool result message should have 2 results
        tool_result_msg = result.messages[2]
        assert len(tool_result_msg["content"]) == 2

    def test_max_turns_stops_loop(self):
        # Every response asks for a tool call — should hit max_turns
        responses = [_tool_response(f"t{i}", "echo", {"text": "x"}) for i in range(10)]
        ag, _ = self.agent(responses, max_turns=3)
        result = ag.run("loop")
        assert result.stop_reason == "max_turns"
        assert result.turns == 3

    def test_api_error_returns_error_result(self):
        class BrokenLLM(LLMClient):
            def chat(self, messages, tools, system="", max_tokens=8096, json_schema=None):
                raise RuntimeError("API down")
            def stream_chat(self, messages, tools, system="", max_tokens=8096, json_schema=None):
                raise RuntimeError("API down")

        ag = Agent(llm=BrokenLLM(), tools=_registry(), stream=False)
        result = ag.run("test")
        assert result.stop_reason == "error"
        assert "API down" in result.error

    def test_unknown_tool_call_returns_error_in_result(self):
        responses = [
            _tool_response("t1", "nonexistent_tool", {}),
            _text_response("Handled."),
        ]
        ag, _ = self.agent(responses)
        result = ag.run("test")
        tool_result_msg = result.messages[2]
        assert "Error" in tool_result_msg["content"][0]["content"]

    def test_system_prompt_passed_to_llm(self):
        ag, llm = self.agent([_text_response("ok")], system="Be concise.")
        ag.run("hello")
        assert llm.calls[0][2] == "Be concise."

    def test_tool_schemas_passed_to_llm(self):
        ag, llm = self.agent([_text_response("ok")])
        ag.run("hello")
        schemas = llm.calls[0][1]
        assert any(s["name"] == "echo" for s in schemas)

    def test_resume_with_history(self):
        prior = [
            {"role": "user", "content": "First question"},
            {"role": "assistant", "content": [{"type": "text", "text": "First answer"}]},
        ]
        ag, llm = self.agent([_text_response("Second answer.")])
        result = ag.run("Second question", history=prior)
        # First two messages are prior history, then new user + assistant
        assert result.messages[0] == prior[0]
        assert result.messages[1] == prior[1]
        assert result.messages[2]["role"] == "user"
        assert result.messages[2]["content"] == "Second question"

    def test_on_tool_call_callback_fired(self):
        calls: list[tuple] = []
        responses = [_tool_response("t1", "echo", {"text": "hi"}), _text_response("done")]
        ag, _ = self.agent(responses, on_tool_call=lambda n, i: calls.append((n, i)))
        ag.run("test")
        assert calls == [("echo", {"text": "hi"})]

    def test_on_tool_result_callback_fired(self):
        results: list[tuple] = []
        responses = [_tool_response("t1", "echo", {"text": "hi"}), _text_response("done")]
        ag, _ = self.agent(responses, on_tool_result=lambda n, r: results.append((n, r)))
        ag.run("test")
        assert results == [("echo", "hi")]

    def test_max_tokens_stop_reason_treated_as_terminal(self):
        resp = LLMResponse(
            content=[TextBlock(text="Partial answer")],
            stop_reason="max_tokens",
        )
        ag, _ = self.agent([resp])
        result = ag.run("test")
        assert result.stop_reason == "max_tokens"
        assert result.turns == 1  # did NOT loop again


# ===========================================================================
# Agent — streaming (stream=True)
# ===========================================================================

class TestAgentStreaming:
    def agent(self, responses: list[LLMResponse], **kwargs) -> tuple[Agent, MockLLMClient]:
        llm = MockLLMClient(responses)
        ag = Agent(llm=llm, tools=_registry(), stream=True, **kwargs)
        return ag, llm

    def test_streaming_text_delta_callback(self):
        deltas: list[str] = []
        ag, _ = self.agent(
            [_text_response("Hello world")],
            on_text_delta=deltas.append,
        )
        ag.run("hi")
        assert "".join(deltas) == "Hello world"

    def test_streaming_tool_call_then_text(self):
        responses = [
            _tool_response("t1", "echo", {"text": "ping"}),
            _text_response("pong"),
        ]
        ag, _ = self.agent(responses)
        result = ag.run("test")
        assert result.stop_reason == "end_turn"
        assert result.turns == 2

    def test_streaming_api_error_captured(self):
        class FailStream(LLMClient):
            def chat(self, messages, tools, system="", max_tokens=8096, json_schema=None):
                raise RuntimeError("fail")
            def stream_chat(self, messages, tools, system="", max_tokens=8096):
                raise RuntimeError("stream fail")
                yield  # make it a generator

        ag = Agent(llm=FailStream(), tools=_registry(), stream=True)
        result = ag.run("test")
        assert result.stop_reason == "error"
        assert "stream fail" in result.error


# ===========================================================================
# context — find_loca_md
# ===========================================================================

class TestFindLocaMd:
    def test_finds_in_start_dir(self, tmp_path: Path):
        (tmp_path / "LOCA.md").write_text("# Project")
        found = find_loca_md(tmp_path)
        assert found == tmp_path / "LOCA.md"

    def test_finds_in_parent(self, tmp_path: Path):
        (tmp_path / "LOCA.md").write_text("# Project")
        subdir = tmp_path / "src" / "utils"
        subdir.mkdir(parents=True)
        found = find_loca_md(subdir)
        assert found == tmp_path / "LOCA.md"

    def test_returns_innermost_when_nested(self, tmp_path: Path):
        (tmp_path / "LOCA.md").write_text("# Root")
        subdir = tmp_path / "sub"
        subdir.mkdir()
        (subdir / "LOCA.md").write_text("# Sub")
        found = find_loca_md(subdir)
        assert found == subdir / "LOCA.md"

    def test_returns_none_when_not_found(self, tmp_path: Path):
        assert find_loca_md(tmp_path) is None


# ===========================================================================
# context — build_system_prompt
# ===========================================================================

class TestBuildSystemPrompt:
    def test_returns_builtin_prompt_when_no_loca_md(self, tmp_path: Path):
        prompt = build_system_prompt(tmp_path)
        assert len(prompt) > 0
        assert "LOCA" in prompt or "loca" in prompt.lower()

    def test_appends_loca_md_content(self, tmp_path: Path):
        (tmp_path / "LOCA.md").write_text("Always use snake_case.")
        prompt = build_system_prompt(tmp_path)
        assert "Always use snake_case." in prompt

    def test_loca_md_separated_by_divider(self, tmp_path: Path):
        (tmp_path / "LOCA.md").write_text("Rule: do X.")
        prompt = build_system_prompt(tmp_path)
        assert "---" in prompt

    def test_empty_loca_md_not_appended(self, tmp_path: Path):
        (tmp_path / "LOCA.md").write_text("   \n  ")
        prompt_without = build_system_prompt(tmp_path.parent)
        prompt_with = build_system_prompt(tmp_path)
        assert prompt_with == prompt_without


# ===========================================================================
# context — save_session / load_session
# ===========================================================================

class TestSessionHistory:
    def _patch_history_dir(self, tmp_path: Path):
        """Redirect session storage to tmp_path for isolation."""
        import loca.context as ctx
        return patch.object(ctx, "_HISTORY_DIR", tmp_path / "history")

    def test_save_returns_session_id(self, tmp_path: Path):
        with self._patch_history_dir(tmp_path):
            import loca.context as ctx
            ctx._HISTORY_DIR.mkdir(parents=True, exist_ok=True)
            sid = save_session([{"role": "user", "content": "hi"}])
        assert isinstance(sid, str)
        assert len(sid) > 0

    def test_save_load_roundtrip(self, tmp_path: Path):
        messages = [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": [{"type": "text", "text": "hi"}]},
        ]
        with self._patch_history_dir(tmp_path):
            import loca.context as ctx
            ctx._HISTORY_DIR.mkdir(parents=True, exist_ok=True)
            sid = save_session(messages)
            loaded = load_session(sid)
        assert loaded == messages

    def test_explicit_session_id(self, tmp_path: Path):
        with self._patch_history_dir(tmp_path):
            import loca.context as ctx
            ctx._HISTORY_DIR.mkdir(parents=True, exist_ok=True)
            sid = save_session([{"role": "user", "content": "x"}], session_id="my-session")
            assert sid == "my-session"
            loaded = load_session("my-session")
        assert loaded[0]["content"] == "x"

    def test_load_missing_session_raises(self, tmp_path: Path):
        with self._patch_history_dir(tmp_path):
            import loca.context as ctx
            ctx._HISTORY_DIR.mkdir(parents=True, exist_ok=True)
            with pytest.raises(FileNotFoundError):
                load_session("nonexistent-session")

    def test_list_sessions_newest_first(self, tmp_path: Path):
        with self._patch_history_dir(tmp_path):
            import loca.context as ctx
            ctx._HISTORY_DIR.mkdir(parents=True, exist_ok=True)
            save_session([], session_id="20240101T000000Z")
            save_session([], session_id="20240315T120000Z")
            save_session([], session_id="20240201T060000Z")
            sessions = list_sessions()
        assert sessions == [
            "20240315T120000Z",
            "20240201T060000Z",
            "20240101T000000Z",
        ]

    def test_list_sessions_empty_when_no_history(self, tmp_path: Path):
        with self._patch_history_dir(tmp_path):
            import loca.context as ctx
            # Don't create the directory
            sessions = list_sessions()
        assert sessions == []
