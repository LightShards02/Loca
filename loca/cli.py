"""CLI entry point for LOCA.

Parses arguments, loads config, applies CLI overrides, then hands off to the
agent loop (agent.py — implemented in M5).

Usage::

    loca "Summarize the README in this directory"
    loca --provider openai --model gpt-4o "List all Python files"
    loca --plain "Count lines of code"
    loca --resume abc123

Reference: codex-rs MultitoolCli + clap argument structure, adapted to Python
argparse with a simpler flag set appropriate for one-shot CLI mode.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from loca import __version__
from loca.config import LocaConfig, ModelConfig, load_config, write_default_config


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    """Build and return the top-level argument parser.

    Returns:
        Configured :class:`argparse.ArgumentParser`.
    """
    parser = argparse.ArgumentParser(
        prog="loca",
        description=(
            "LOCA — Local Operation Engine\n"
            "An LLM agent that browses local files and runs shell commands."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            '  loca "Summarize the README"\n'
            '  loca --provider openai "List Python files and count lines"\n'
            '  loca --provider openai-codex "List Python files"  (uses Codex subscription)\n'
            '  loca --plain "Create hello.py that prints Hello World"\n'
            "  loca --resume abc123\n"
            "  loca --login      # authenticate with OpenAI Codex subscription\n"
            "  loca --logout     # remove stored OAuth tokens\n"
            "  loca --init-config\n"
        ),
    )

    parser.add_argument(
        "prompt",
        nargs="?",
        metavar="PROMPT",
        help="Natural-language task for the agent to execute.",
    )

    parser.add_argument(
        "--init-config",
        action="store_true",
        dest="init_config",
        help="Write a default config file to ~/.loca/config.yaml and exit.",
    )

    # Auth management
    parser.add_argument(
        "--login",
        action="store_true",
        help="Authenticate with OpenAI Codex subscription via OAuth and save tokens.",
    )
    parser.add_argument(
        "--logout",
        action="store_true",
        help="Remove stored OAuth tokens from ~/.loca/auth.json.",
    )

    # Provider / model overrides — mirror codex-rs --model / --provider flags
    parser.add_argument(
        "--provider",
        choices=["anthropic", "openai", "openai-codex"],
        metavar="PROVIDER",
        help="Override LLM provider (anthropic | openai | openai-codex).",
    )
    parser.add_argument(
        "--model",
        metavar="MODEL",
        help="Override model name (e.g. gpt-4o, claude-opus-4-6).",
    )
    parser.add_argument(
        "--openai-base-url",
        metavar="URL",
        dest="openai_base_url",
        default=None,
        help=(
            "Override OpenAI API base URL for provider=openai (OpenAI-compatible servers). "
            "Default: official OpenAI endpoint from config."
        ),
    )

    # Output flags
    parser.add_argument(
        "--plain",
        action="store_true",
        help="Plain text output — disables Rich formatting, pipe-friendly.",
    )

    # Session management — mirrors codex-rs `resume` subcommand
    parser.add_argument(
        "--resume",
        metavar="SESSION_ID",
        help="Resume a previous session by its ID (stored in ~/.loca/history/).",
    )

    parser.add_argument(
        "--schema",
        metavar="SCHEMA",
        help=(
            "Enforce structured JSON output. Accepts a file path to a JSON Schema "
            "file or an inline JSON Schema string. The agent's final response is "
            "validated against the schema; invalid responses trigger auto-correction "
            "up to --schema-retries times. Raw JSON is written to stdout."
        ),
    )
    parser.add_argument(
        "--schema-retries",
        metavar="N",
        type=int,
        dest="schema_retries",
        help="Max auto-correction attempts when --schema validation fails (default: from config).",
    )

    # Config path — mirrors codex-rs --config-path override
    parser.add_argument(
        "--config",
        metavar="PATH",
        help="Path to config YAML (default: ~/.loca/config.yaml).",
    )

    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )

    return parser


# ---------------------------------------------------------------------------
# Config overlay
# ---------------------------------------------------------------------------

def _apply_cli_overrides(config: LocaConfig, args: argparse.Namespace) -> LocaConfig:
    """Apply CLI flag overrides on top of the loaded config.

    Mirrors codex-rs ``CliConfigOverrides`` dot-notation override pattern,
    simplified to named flags.

    Args:
        config: Loaded base config.
        args:   Parsed CLI namespace.

    Returns:
        Modified config (mutated in place, returned for convenience).
    """
    if args.provider:
        config.model.provider = args.provider
        if args.provider != "openai-codex":
            # Re-resolve API key env var for the new provider
            config.model.__class__._resolve_api_key(config.model)

    if args.model:
        config.model.name = args.model

    if args.openai_base_url is not None:
        stripped = args.openai_base_url.strip()
        merged = config.model.model_dump()
        merged["base_url"] = stripped if stripped else None
        config.model = ModelConfig.model_validate(merged)

    if getattr(args, "plain", False):
        config.output.format = "plain"

    return config


# ---------------------------------------------------------------------------
# Credential validation helpers
# ---------------------------------------------------------------------------

def _has_credentials(config: LocaConfig) -> bool:
    """Return True if valid credentials are available for the configured provider.

    For ``openai-codex``: checks ``~/.loca/auth.json`` for a valid OAuth token.
    For other providers: checks ``config.model.api_key``.

    Args:
        config: Fully loaded and overridden config.

    Returns:
        True if credentials are present and (for OAuth) not expired.
    """
    if config.model.provider == "openai-codex":
        from loca.auth import get_valid_token
        return get_valid_token() is not None
    return bool(config.model.api_key)


def _print_credential_error(config: LocaConfig) -> None:
    """Print a friendly error message explaining how to provide credentials.

    Args:
        config: Loaded config (used to determine which provider is active).
    """
    if config.model.provider == "openai-codex":
        print(
            "Error: no valid Codex OAuth token found.\n"
            "Run `loca --login` to authenticate with your OpenAI Codex subscription.",
            file=sys.stderr,
        )
    else:
        env_var = (
            "ANTHROPIC_API_KEY"
            if config.model.provider == "anthropic"
            else "OPENAI_API_KEY"
        )
        print(
            f"Error: no API key found. Set the {env_var} environment variable "
            f"or add api_key to ~/.loca/config.yaml.",
            file=sys.stderr,
        )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """Main CLI entry point invoked by the ``loca`` script.

    Loads config, applies overrides, then dispatches to the agent loop.
    In M1 the agent is stubbed — full implementation arrives in M5.
    """
    parser = _build_parser()
    args = parser.parse_args()

    # --- init-config flag ---
    if args.init_config:
        path = write_default_config()
        print(f"Config written to {path}")
        sys.exit(0)

    # --- OAuth login ---
    if args.login:
        from loca.auth import run_login_flow
        try:
            tokens = run_login_flow()
            print(f"Account ID: {tokens['accountId']}")
        except Exception as exc:
            print(f"Login failed: {exc}", file=sys.stderr)
            sys.exit(1)
        sys.exit(0)

    # --- OAuth logout ---
    if args.logout:
        from loca.auth import delete_tokens, AUTH_STORE_PATH
        removed = delete_tokens()
        if removed:
            print(f"Tokens removed from {AUTH_STORE_PATH}")
        else:
            print("No stored tokens found.")
        sys.exit(0)

    # --- Require prompt or --resume ---
    if not args.prompt and not args.resume:
        parser.print_help()
        sys.exit(1)

    # --- Load and overlay config ---
    config = load_config(args.config)
    config = _apply_cli_overrides(config, args)

    # --- Validate credentials present before starting ---
    if not _has_credentials(config):
        _print_credential_error(config)
        sys.exit(1)

    # --- Run agent ---
    _run_agent(config, args)


def _run_agent(config: LocaConfig, args: argparse.Namespace) -> None:
    """Build context, LLM client, tool registry, and run the agent loop.

    Streams text to stdout and shows tool calls inline.  Session history is
    saved to ``~/.loca/history/`` on completion.

    Args:
        config: Fully loaded and overridden config.
        args:   Parsed CLI namespace.
    """
    import json as _json
    from pathlib import Path

    from loca.agent import Agent
    from loca.context import build_system_prompt, load_session, save_session
    from loca.llm import get_llm_client
    from loca.tools import build_default_registry

    working_dir = Path(config.sandbox.working_dir)

    # Load JSON schema if --schema was given
    json_schema: dict | None = None
    if getattr(args, "schema", None):
        from loca.schema_validator import load_schema
        try:
            json_schema = load_schema(args.schema)
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            sys.exit(1)

    # Build system prompt (built-in + optional LOCA.md + optional schema injection)
    system = build_system_prompt(working_dir, json_schema=json_schema)

    # Load prior history for --resume
    history: list[dict] | None = None
    if args.resume:
        try:
            history = load_session(args.resume)
            print(f"[Resuming session {args.resume} — {len(history)} messages loaded]", file=sys.stderr)
        except FileNotFoundError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            sys.exit(1)

    # Require prompt when not resuming (or even when resuming, it's the next turn)
    prompt = args.prompt or ""
    if not prompt:
        # --resume without a new prompt: just print the last assistant message
        if history:
            for msg in reversed(history):
                if msg.get("role") == "assistant":
                    content = msg.get("content", "")
                    if isinstance(content, list):
                        for block in content:
                            if isinstance(block, dict) and block.get("type") == "text":
                                print(block["text"])
                    else:
                        print(content)
                    break
        return

    # Output callbacks — agent text to stdout, diagnostics to stderr
    def on_text(text: str) -> None:
        if json_schema is None:  # suppress raw text in JSON mode; json_output printed below
            print(text, end="", flush=True)

    def on_tool_call(name: str, input_dict: dict) -> None:
        print(f"[Tool: {name}] {_json.dumps(input_dict, ensure_ascii=False)}", file=sys.stderr, flush=True)

    def on_tool_result(name: str, result: str) -> None:
        if config.output.show_tool_calls:
            preview = result[:120].replace("\n", " ")
            if len(result) > 120:
                preview += "…"
            print(f"[Result: {preview}]", file=sys.stderr, flush=True)

    # Resolve schema retry limit
    max_schema_retries = (
        args.schema_retries
        if getattr(args, "schema_retries", None) is not None
        else config.agent.max_schema_retries
    )

    # Build LLM client and tool registry
    llm = get_llm_client(config)
    tools = build_default_registry(config)

    agent = Agent(
        llm=llm,
        tools=tools,
        system=system,
        max_turns=config.agent.max_turns,
        stream=config.output.stream,
        on_text_delta=on_text,
        on_tool_call=on_tool_call,
        on_tool_result=on_tool_result,
        json_schema=json_schema,
        max_schema_retries=max_schema_retries,
    )

    result = agent.run(prompt=prompt, history=history)

    # Output result
    if json_schema is not None:
        if result.json_output is not None:
            print(_json.dumps(result.json_output))
        # errors handled below
    else:
        print()  # newline after streaming text

    # Report stop conditions
    if result.stop_reason == "max_turns":
        print(
            f"[LOCA] Reached max turns ({config.agent.max_turns}). "
            "Task may be incomplete.",
            file=sys.stderr,
        )
    elif result.stop_reason == "schema_error":
        print(f"[LOCA] Schema validation failed: {result.error}", file=sys.stderr)
        sys.exit(1)
    elif result.stop_reason == "error":
        print(f"[LOCA] Error: {result.error}", file=sys.stderr)
        sys.exit(1)

    # Save session
    session_id = save_session(result.messages)
    print(f"[Session: {session_id}]", file=sys.stderr)
