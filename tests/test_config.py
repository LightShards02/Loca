"""Tests for loca.config — schema defaults, env var fallbacks, YAML loading."""

from __future__ import annotations

import os
import textwrap
from pathlib import Path

import pytest

from loca.config import (
    AgentConfig,
    LocaConfig,
    ModelConfig,
    OutputConfig,
    SandboxConfig,
    load_config,
    write_default_config,
)


# ---------------------------------------------------------------------------
# ModelConfig
# ---------------------------------------------------------------------------

class TestModelConfig:
    def test_defaults(self):
        m = ModelConfig()
        assert m.provider == "anthropic"
        assert m.name == "claude-sonnet-4-6"
        assert m.api_key == ""  # no env var set in clean test

    def test_api_key_from_env_anthropic(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
        m = ModelConfig()
        assert m.api_key == "sk-ant-test"

    def test_api_key_from_env_openai(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-oai-test")
        m = ModelConfig(provider="openai")
        assert m.api_key == "sk-oai-test"

    def test_explicit_key_overrides_env(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-env")
        m = ModelConfig(api_key="sk-ant-explicit")
        assert m.api_key == "sk-ant-explicit"

    def test_invalid_provider(self):
        with pytest.raises(Exception):
            ModelConfig(provider="ollama")


# ---------------------------------------------------------------------------
# AgentConfig
# ---------------------------------------------------------------------------

class TestAgentConfig:
    def test_defaults(self):
        a = AgentConfig()
        assert a.max_turns == 30
        assert a.max_output_bytes == 131_072
        assert a.timeout_seconds == 30

    def test_max_turns_bounds(self):
        with pytest.raises(Exception):
            AgentConfig(max_turns=0)
        with pytest.raises(Exception):
            AgentConfig(max_turns=201)

    def test_custom_values(self):
        a = AgentConfig(max_turns=10, timeout_seconds=60)
        assert a.max_turns == 10
        assert a.timeout_seconds == 60


# ---------------------------------------------------------------------------
# SandboxConfig
# ---------------------------------------------------------------------------

class TestSandboxConfig:
    def test_defaults(self):
        s = SandboxConfig()
        assert s.mode == "full_auto"

    def test_invalid_mode(self):
        with pytest.raises(Exception):
            SandboxConfig(mode="ask_per_op")


# ---------------------------------------------------------------------------
# OutputConfig
# ---------------------------------------------------------------------------

class TestOutputConfig:
    def test_defaults(self):
        o = OutputConfig()
        assert o.format == "rich"
        assert o.show_tool_calls is True
        assert o.stream is True

    def test_plain_format(self):
        o = OutputConfig(format="plain")
        assert o.format == "plain"


# ---------------------------------------------------------------------------
# LocaConfig — root model
# ---------------------------------------------------------------------------

class TestLocaConfig:
    def test_defaults(self):
        c = LocaConfig()
        assert isinstance(c.model, ModelConfig)
        assert isinstance(c.agent, AgentConfig)
        assert isinstance(c.sandbox, SandboxConfig)
        assert isinstance(c.output, OutputConfig)

    def test_working_dir_resolved_to_abs(self):
        c = LocaConfig()
        assert Path(c.sandbox.working_dir).is_absolute()

    def test_working_dir_abs_passthrough(self):
        abs_path = str(Path.home())
        c = LocaConfig(sandbox=SandboxConfig(working_dir=abs_path))
        assert c.sandbox.working_dir == abs_path


# ---------------------------------------------------------------------------
# load_config
# ---------------------------------------------------------------------------

class TestLoadConfig:
    def test_load_from_yaml(self, tmp_path, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
        cfg_file = tmp_path / "config.yaml"
        cfg_file.write_text(
            textwrap.dedent("""\
                model:
                  provider: openai
                  name: gpt-4o
                agent:
                  max_turns: 5
                output:
                  format: plain
            """),
            encoding="utf-8",
        )
        c = load_config(cfg_file)
        assert c.model.provider == "openai"
        assert c.model.name == "gpt-4o"
        assert c.agent.max_turns == 5
        assert c.output.format == "plain"

    def test_load_missing_file_returns_defaults(self, tmp_path):
        c = load_config(tmp_path / "nonexistent.yaml")
        assert c.model.provider == "anthropic"
        assert c.agent.max_turns == 30

    def test_partial_yaml_fills_defaults(self, tmp_path):
        cfg_file = tmp_path / "config.yaml"
        cfg_file.write_text("agent:\n  max_turns: 7\n", encoding="utf-8")
        c = load_config(cfg_file)
        assert c.agent.max_turns == 7
        assert c.model.provider == "anthropic"  # defaulted


# ---------------------------------------------------------------------------
# write_default_config
# ---------------------------------------------------------------------------

class TestWriteDefaultConfig:
    def test_creates_file(self, tmp_path):
        dest = tmp_path / ".loca" / "config.yaml"
        written = write_default_config(dest)
        assert written == dest
        assert dest.exists()
        content = dest.read_text()
        assert "provider" in content
        assert "max_turns" in content

    def test_creates_parent_dirs(self, tmp_path):
        dest = tmp_path / "deep" / "nested" / "config.yaml"
        write_default_config(dest)
        assert dest.exists()
