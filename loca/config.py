"""Configuration loading and schema for LOCA.

Config is read from ``~/.loca/config.yaml`` (created with defaults if absent).
CLI flags can override any field after loading.

Reference: codex-rs multi-layer config stack (system → user → CLI overrides).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator


# ---------------------------------------------------------------------------
# Sub-schemas
# ---------------------------------------------------------------------------

class ModelConfig(BaseModel):
    """LLM provider and model selection.

    API keys fall back to environment variables when not set explicitly.
    Mirrors codex-rs ``[model]`` TOML section.
    """

    provider: Literal["anthropic", "openai", "openai-codex"] = "anthropic"
    """Which LLM provider to use.

    - ``anthropic``:    Anthropic Claude via API key.
    - ``openai``:       OpenAI GPT models via API key.
    - ``openai-codex``: OpenAI Codex subscription via OAuth token
                        (stored in ``~/.loca/auth.json`` after ``loca --login``).
    """

    name: str = "claude-sonnet-4-6"
    """Model identifier passed to the provider API."""

    api_key: str = ""
    """Explicit API key. Falls back to ANTHROPIC_API_KEY / OPENAI_API_KEY.
    Not used when provider is ``openai-codex`` (OAuth token used instead).
    """

    temperature: float | None = None
    """Sampling temperature. ``None`` uses the provider default.
    Anthropic: 0.0–1.0. OpenAI/Codex: 0.0–2.0.
    Ignored automatically when ``thinking_budget_tokens`` or ``reasoning_effort`` is set.
    """

    top_p: float | None = None
    """Nucleus sampling probability. ``None`` uses the provider default.
    Ignored automatically when ``thinking_budget_tokens`` or ``reasoning_effort`` is set.
    """

    reasoning_effort: Literal["low", "medium", "high"] | None = None
    """OpenAI / Codex reasoning effort. Only effective on o-series reasoning models
    (o1, o3, o4-mini). When set, ``temperature`` and ``top_p`` are not sent.
    """

    thinking_budget_tokens: int | None = None
    """Anthropic extended thinking token budget. ``None`` disables thinking.
    Must be >= 1024 and < ``max_tokens``. When set, ``temperature`` and ``top_p``
    are not sent (Anthropic rejects them alongside the thinking parameter).
    """

    seed: int | None = None
    """Integer seed for deterministic sampling (OpenAI and Codex only).
    Same seed + same prompt → same output on a best-effort basis.
    Has no effect when provider is ``anthropic``.
    """

    @model_validator(mode="after")
    def _resolve_api_key(self) -> "ModelConfig":
        """Populate api_key from env var when not set in config.

        For ``openai-codex`` the token is loaded at runtime via
        ``loca.auth.get_valid_token()`` — no env var needed.
        """
        if self.provider == "openai-codex":
            return self  # OAuth flow; no api_key needed
        if not self.api_key:
            env_var = (
                "ANTHROPIC_API_KEY"
                if self.provider == "anthropic"
                else "OPENAI_API_KEY"
            )
            self.api_key = os.environ.get(env_var, "")
        return self


class AgentConfig(BaseModel):
    """Agent loop execution limits.

    Mirrors codex-rs ``[agent]`` section and output-capping defaults.
    """

    max_turns: int = Field(default=30, ge=1, le=200)
    """Maximum number of LLM ↔ tool round-trips before giving up."""

    max_output_bytes: int = Field(default=131_072, ge=1024)
    """Per-tool output cap in bytes (default 128 KB). Matches codex-rs default."""

    timeout_seconds: int = Field(default=30, ge=1, le=600)
    """Per-tool-call subprocess timeout in seconds."""

    max_schema_retries: int = Field(default=3, ge=0, le=10)
    """Maximum correction attempts when ``--schema`` validation fails."""


class SandboxConfig(BaseModel):
    """Execution sandbox settings.

    Only ``full_auto`` mode is implemented in v0.1 (user accepted full-auto).
    """

    mode: Literal["full_auto"] = "full_auto"
    """Execution approval mode. Currently only full_auto is supported."""

    working_dir: str = "."
    """Root directory for relative path resolution. Resolved to abs at load time."""


class OutputConfig(BaseModel):
    """Terminal output formatting preferences."""

    format: Literal["rich", "plain"] = "rich"
    """rich = colours/panels via Rich library; plain = raw text for pipes."""

    show_tool_calls: bool = True
    """Print tool name and arguments before executing each tool."""

    stream: bool = True
    """Stream LLM text tokens to terminal as they arrive."""


# ---------------------------------------------------------------------------
# Root config
# ---------------------------------------------------------------------------

class LocaConfig(BaseModel):
    """Root configuration object for LOCA.

    Loaded from ``~/.loca/config.yaml``, falls back to defaults for every field.
    """

    model: ModelConfig = Field(default_factory=ModelConfig)
    agent: AgentConfig = Field(default_factory=AgentConfig)
    sandbox: SandboxConfig = Field(default_factory=SandboxConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)

    @model_validator(mode="after")
    def _resolve_working_dir(self) -> "LocaConfig":
        """Convert working_dir to an absolute path anchored at CWD."""
        wd = Path(self.sandbox.working_dir)
        if not wd.is_absolute():
            self.sandbox.working_dir = str(Path.cwd() / wd)
        return self


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------

DEFAULT_CONFIG_PATH = Path.home() / ".loca" / "config.yaml"


def load_config(config_path: str | Path | None = None) -> LocaConfig:
    """Load ``LocaConfig`` from a YAML file, creating defaults if absent.

    Lookup order (mirrors codex-rs multi-layer stack):
    1. Explicit ``config_path`` argument (e.g. from ``--config`` CLI flag).
    2. ``~/.loca/config.yaml``.
    3. Pure defaults (no file required).

    Args:
        config_path: Optional path to a config YAML file. If ``None``,
            falls back to ``~/.loca/config.yaml``.

    Returns:
        A validated :class:`LocaConfig` instance.
    """
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH

    if path.exists():
        with path.open("r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
        return LocaConfig.model_validate(raw)

    # No config file — use pure defaults (env vars still apply via validator).
    return LocaConfig()


def write_default_config(config_path: Path | None = None) -> Path:
    """Write a commented default config file to disk.

    Creates ``~/.loca/`` directory if it does not exist.

    Args:
        config_path: Destination path. Defaults to ``~/.loca/config.yaml``.

    Returns:
        The path the file was written to.
    """
    path = config_path or DEFAULT_CONFIG_PATH
    path.parent.mkdir(parents=True, exist_ok=True)

    default_yaml = """\
# LOCA configuration — ~/.loca/config.yaml
# All fields are optional; shown values are defaults.

model:
  provider: anthropic          # anthropic | openai | openai-codex
  name: claude-sonnet-4-6      # model identifier
  api_key: ""                  # leave blank to use ANTHROPIC_API_KEY / OPENAI_API_KEY
                               # (not used for openai-codex — run `loca --login` instead)
  # temperature: 1.0           # sampling temperature (anthropic: 0-1, openai: 0-2); omit for default
  # top_p: 1.0                 # nucleus sampling; omit for default
  # reasoning_effort: medium   # openai/codex o-series only: low | medium | high
  # thinking_budget_tokens: 10000  # anthropic extended thinking token budget (min 1024)
  # seed: 42                    # integer seed for deterministic outputs (openai/codex only)

agent:
  max_turns: 30                # max LLM <-> tool iterations
  max_output_bytes: 131072     # 128 KB cap on tool output
  timeout_seconds: 30          # per-tool subprocess timeout
  max_schema_retries: 3        # correction attempts for --schema validation

sandbox:
  mode: full_auto              # full_auto (no approval prompts)
  working_dir: "."             # resolved relative to CWD at invocation

output:
  format: rich                 # rich | plain
  show_tool_calls: true        # print tool name+args before execution
  stream: true                 # stream LLM tokens as they arrive
"""
    path.write_text(default_yaml, encoding="utf-8")
    return path
