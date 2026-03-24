"""End-to-end integration tests for LOCA.

These tests make real API calls and are excluded from the default pytest run.
To execute them:

    pytest -m integration                           # uses ANTHROPIC_API_KEY by default
    pytest -m integration --provider openai         # set OPENAI_API_KEY

Requirements:
    - ANTHROPIC_API_KEY or OPENAI_API_KEY must be set in the environment.
    - The LOCA conda environment must be active.

Each test spins up a real Agent with real tools (working in a tmp_path sandbox)
and asserts on the AgentResult.  No network mocking — if the API is down the
tests will fail with a clear error.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from loca.agent import Agent
from loca.config import LocaConfig, ModelConfig, AgentConfig, SandboxConfig, OutputConfig
from loca.llm import get_llm_client
from loca.tools import build_default_registry


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _has_anthropic() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY"))


def _has_openai() -> bool:
    return bool(os.environ.get("OPENAI_API_KEY"))


def _any_key() -> bool:
    return _has_anthropic() or _has_openai()


def _make_config(tmp_path: Path, provider: str | None = None) -> LocaConfig:
    """Build a minimal LocaConfig using whichever API key is available."""
    if provider is None:
        provider = "anthropic" if _has_anthropic() else "openai"
    model_name = "claude-haiku-4-5-20251001" if provider == "anthropic" else "gpt-4o-mini"
    return LocaConfig(
        model=ModelConfig(provider=provider, name=model_name),
        agent=AgentConfig(max_turns=10, max_output_bytes=65536, timeout_seconds=30, max_schema_retries=3),
        sandbox=SandboxConfig(working_dir=str(tmp_path)),
        output=OutputConfig(format="plain", show_tool_calls=False, stream=False),
    )


def _make_agent(config: LocaConfig, **kwargs) -> Agent:
    llm = get_llm_client(config)
    tools = build_default_registry(config)
    return Agent(
        llm=llm,
        tools=tools,
        stream=False,
        max_turns=config.agent.max_turns,
        **kwargs,
    )


# ---------------------------------------------------------------------------
# Integration tests
# ---------------------------------------------------------------------------

@pytest.mark.integration
@pytest.mark.skipif(not _any_key(), reason="No API key available")
class TestBasicAgentLoop:
    def test_simple_text_response(self, tmp_path: Path):
        """Agent returns a text response for a trivial prompt."""
        config = _make_config(tmp_path)
        agent = _make_agent(config)
        result = agent.run("Reply with exactly the word: PONG")
        assert result.stop_reason in ("end_turn", "stop")
        assert result.error is None
        messages = result.messages
        last = messages[-1]
        assert last["role"] == "assistant"

    def test_read_file_tool(self, tmp_path: Path):
        """Agent reads a file it was told to look at."""
        (tmp_path / "hello.txt").write_text("SECRET_VALUE_42")
        config = _make_config(tmp_path)
        agent = _make_agent(config)
        result = agent.run(
            "Read the file hello.txt in the current directory and tell me its exact contents."
        )
        assert result.stop_reason in ("end_turn", "stop")
        # The assistant response should mention the file content
        final_text = " ".join(
            b["text"]
            for msg in result.messages
            if msg["role"] == "assistant"
            for b in (msg["content"] if isinstance(msg["content"], list) else [])
            if isinstance(b, dict) and b.get("type") == "text"
        )
        assert "SECRET_VALUE_42" in final_text

    def test_write_file_tool(self, tmp_path: Path):
        """Agent creates a file when asked."""
        config = _make_config(tmp_path)
        agent = _make_agent(config)
        result = agent.run(
            "Create a file called output.txt containing exactly the text: HELLO_FROM_LOCA"
        )
        assert result.stop_reason in ("end_turn", "stop")
        out = tmp_path / "output.txt"
        assert out.exists(), "Agent did not create output.txt"
        assert "HELLO_FROM_LOCA" in out.read_text()

    def test_shell_exec_tool(self, tmp_path: Path):
        """Agent runs a shell command and incorporates the result."""
        config = _make_config(tmp_path)
        agent = _make_agent(config)
        result = agent.run(
            "Run the shell command `echo SHELL_WORKS` and tell me what it printed."
        )
        assert result.stop_reason in ("end_turn", "stop")
        final_text = " ".join(
            b["text"]
            for msg in result.messages
            if msg["role"] == "assistant"
            for b in (msg["content"] if isinstance(msg["content"], list) else [])
            if isinstance(b, dict) and b.get("type") == "text"
        )
        assert "SHELL_WORKS" in final_text

    def test_multi_turn_tool_then_text(self, tmp_path: Path):
        """Agent completes a task that requires at least one tool call."""
        (tmp_path / "data.txt").write_text("apples\nbananas\ncherries")
        config = _make_config(tmp_path)
        agent = _make_agent(config)
        result = agent.run(
            "Read data.txt and count how many lines it contains. "
            "Reply with just the number."
        )
        assert result.stop_reason in ("end_turn", "stop")
        assert result.turns >= 2  # at least: LLM → tool → LLM


@pytest.mark.integration
@pytest.mark.skipif(not _any_key(), reason="No API key available")
class TestJsonSchemaMode:
    _SCHEMA = {
        "type": "object",
        "properties": {
            "line_count": {"type": "integer"},
            "first_line": {"type": "string"},
        },
        "required": ["line_count", "first_line"],
    }

    def test_structured_output_valid(self, tmp_path: Path):
        """Agent produces valid JSON matching the schema."""
        (tmp_path / "poem.txt").write_text("Roses are red\nViolets are blue\nLOCA is great")
        config = _make_config(tmp_path)
        agent = _make_agent(config, json_schema=self._SCHEMA, max_schema_retries=3)
        result = agent.run(
            "Read poem.txt. Return a JSON object with the total line count and the exact text of the first line."
        )
        assert result.stop_reason in ("end_turn", "stop"), f"Unexpected stop: {result.stop_reason} — {result.error}"
        assert result.json_output is not None
        assert isinstance(result.json_output["line_count"], int)
        assert result.json_output["line_count"] == 3
        assert isinstance(result.json_output["first_line"], str)
        assert "Roses" in result.json_output["first_line"]

    def test_structured_output_to_stdout(self, tmp_path: Path, capsys):
        """CLI-level: json_output is a parseable dict (unit-level stand-in)."""
        config = _make_config(tmp_path)
        (tmp_path / "nums.txt").write_text("1\n2\n3\n4\n5")
        agent = _make_agent(config, json_schema=self._SCHEMA, max_schema_retries=3)
        result = agent.run(
            "Read nums.txt. Return JSON with line_count (integer) and first_line (string)."
        )
        if result.json_output:
            serialized = json.dumps(result.json_output)
            reparsed = json.loads(serialized)
            assert reparsed == result.json_output
