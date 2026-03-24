# LOCA — File Index

This document describes every tracked source file in the project.
**Keep this file up to date whenever a new file is added or an existing file's role changes.**

---

## Project Root

### `README.md`
Project documentation covering: installation, quick start, config schema, providers (Anthropic/OpenAI/Codex), full CLI reference, output model (stdout/stderr split), `--schema` structured output, `LOCA.md` project instructions, session resume, tool table, test commands, and usage examples.

### `pyproject.toml`
Standard Python build configuration.
- Declares the `loca` package, version (`0.1.0`), and `requires-python = ">=3.12"`.
- Lists runtime dependencies: `anthropic`, `openai`, `pydantic`, `rich`, `pyyaml`, `chardet`.
- Registers the `loca` CLI entry point: `loca.cli:main`.
- Configures `pytest` test path to `tests/`.

---

## `loca/` — Main Package

### `loca/__init__.py`
Package marker and version declaration.
- Exports `__version__ = "0.1.0"`.
- No runtime logic; imported by other modules for version string.

### `loca/__main__.py`
Entry point for `python -m loca`.
- Imports and calls `loca.cli:main`.
- Allows the package to be run directly without the `loca` console script.

### `loca/auth.py`
Codex OAuth PKCE flow, token storage, and refresh logic.
- Constants: `CLIENT_ID`, `AUTHORIZE_URL`, `TOKEN_URL`, `REDIRECT_URI`, `SCOPE` — extracted from `@mariozechner/pi-ai@0.60.0`.
- `generate_pkce()` — generates a (verifier, challenge) pair using SHA-256 / base64url.
- `build_authorization_url(verifier, state)` — builds the full OpenAI OAuth URL with PKCE + Codex-specific params (`codex_cli_simplified_flow`, `originator=loca`).
- `_wait_for_callback(state, timeout)` — starts a local HTTP server on port 1455 in a daemon thread; waits for `GET /auth/callback?code=...&state=...`.
- `exchange_code(code, verifier)` — POSTs to `TOKEN_URL` to exchange an authorization code for access + refresh tokens.
- `refresh_tokens(refresh_token)` — POSTs the refresh grant to obtain a new access token.
- `_get_account_id(access_token)` — decodes the JWT and extracts `chatgpt_account_id` from the `https://api.openai.com/auth` claim.
- `save_tokens(tokens, path)` / `load_tokens(path)` / `delete_tokens(path)` — JSON persistence at `~/.loca/auth.json`.
- `get_valid_token(path)` — loads tokens and auto-refreshes if within 60 s of expiry.
- `run_login_flow(timeout)` — orchestrates the full login: PKCE → browser → callback server → code exchange → save. Falls back to manual URL paste if the callback server is unavailable.

### `loca/cli.py`
Top-level CLI interface built with `argparse`.
- `_build_parser()` — constructs the argument parser with:
  - `PROMPT` positional argument (the user's task)
  - `--provider` / `--model` — override LLM provider and model name (`anthropic` | `openai` | `openai-codex`)
  - `--login` — run Codex OAuth flow and save tokens
  - `--logout` — delete stored OAuth tokens
  - `--plain` — disable Rich formatting (pipe-friendly)
  - `--resume SESSION_ID` — resume a past session from `~/.loca/history/`
  - `--config PATH` — point to a non-default config file
  - `--init-config` — write a default `~/.loca/config.yaml` and exit
  - `--version` — print version and exit
- `_apply_cli_overrides(config, args)` — layers CLI flags on top of the loaded config.
- `_has_credentials(config)` — checks for a valid API key (api/openai) or OAuth token (openai-codex).
- `_print_credential_error(config)` — prints provider-specific auth error with guidance.
- `main()` — entry point: handles login/logout, loads config, validates credentials, dispatches to `_run_agent`.
- `_run_agent(config, args)` — loads optional `--schema` (file or inline JSON), builds system prompt with schema injection, loads resume history, constructs LLM client + tool registry, runs the agent loop. Agent text → stdout; tool calls/results/session ID/errors → stderr. In JSON mode, prints `result.json_output` as raw JSON to stdout.

### `loca/config.py`
Pydantic v2 configuration schema and YAML loader.
- **`ModelConfig`** — LLM provider (`anthropic` | `openai` | `openai-codex`), model name, API key. Resolves API key from `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` env vars. Skips env-var resolution for `openai-codex` (OAuth token used instead).
- **`AgentConfig`** — Agent loop limits: `max_turns` (default 30), `max_output_bytes` (128 KB), `timeout_seconds` (30 s).
- **`SandboxConfig`** — Execution mode (`full_auto`) and `working_dir` (resolved to absolute path at load time).
- **`OutputConfig`** — Terminal format (`rich` | `plain`), `show_tool_calls`, `stream`.
- **`LocaConfig`** — Root model composing all sub-configs.
- `load_config(path)` — loads from YAML if file exists; returns pure defaults otherwise.
- `write_default_config(path)` — writes a commented default YAML to `~/.loca/config.yaml`.

---

## `loca/llm/` — LLM Client Package

### `loca/llm/__init__.py`
LLM provider factory and public re-exports.
- `get_llm_client(config)` — instantiates the correct client for the configured provider (`anthropic` → `AnthropicClient`, `openai` → `OpenAIClient`, `openai-codex` → `CodexClient`).
- For `openai-codex`, calls `loca.auth.get_valid_token()` and raises `RuntimeError` if no valid token exists.
- Re-exports all normalized types from `loca.llm.base`.

### `loca/llm/base.py`
Normalized LLM types and abstract client interface.
All providers normalize to these Anthropic-native types; the agent loop depends only on this module.
- **`TextBlock`** — plain text content block (`type="text"`, `text`).
- **`ToolUseBlock`** — tool call request (`type="tool_use"`, `id`, `name`, `input`).
- **`ToolResultBlock`** — tool execution result (`type="tool_result"`, `tool_use_id`, `content`, `is_error`).
- **`LLMResponse`** — fully assembled response: `content`, `stop_reason`, `input_tokens`, `output_tokens`.
- **`TextDelta`** — streaming text token.
- **`ToolUseDelta`** — streaming tool-call fragment (same `index` → same call; concatenate `input_json_delta`).
- **`StreamEnd`** — terminal streaming event carrying the final `LLMResponse`.
- **`LLMClient`** (ABC) — `chat(messages, tools, system, max_tokens) → LLMResponse` and `stream_chat(...) → Iterator[StreamEvent]`.

### `loca/llm/anthropic_client.py`
Anthropic Claude LLM client.
- Wraps the `anthropic` Python SDK; no schema conversion needed (internal format is already Anthropic-native).
- `AnthropicClient.chat()` — calls `client.messages.create()`, parses with `_parse_message()`.
- `AnthropicClient.stream_chat()` — uses `client.messages.stream()` context manager; handles `RawContentBlockStartEvent` / `RawContentBlockDeltaEvent`; yields `ToolUseDelta` / `TextDelta` / `StreamEnd`.
- `_parse_message(msg)` — converts `anthropic.types.Message` to `LLMResponse`.

### `loca/llm/openai_client.py`
OpenAI Chat Completions LLM client.
- Converts between LOCA's Anthropic-native format and OpenAI's message/tool formats.
- `OpenAIClient.chat()` — calls `client.chat.completions.create()`, parses with `_parse_completion()`.
- `OpenAIClient.stream_chat()` — accumulates tool call fragments across chunks; yields `TextDelta` / `ToolUseDelta` / `StreamEnd`.
- `_to_openai_messages(messages, system)` — Anthropic-native → OpenAI messages list (handles `tool_use` → `tool_calls`, `tool_result` → `role:tool`).
- `_to_openai_tool(tool)` — `input_schema` → `function.parameters`.
- `_parse_completion(resp)` — `ChatCompletion` → `LLMResponse`.
- `_map_finish_reason(reason)` — `stop`→`end_turn`, `tool_calls`→`tool_use`, `length`→`max_tokens`.

### `loca/llm/codex_client.py`
OpenAI Codex LLM client (ChatGPT subscription via OAuth).
- Uses the OpenAI Responses API at `https://chatgpt.com/backend-api/codex/responses` with an OAuth bearer token and `ChatGPT-Account-Id` header. Requires `openai >= 1.66`.
- `CodexClient.chat()` — calls `client.responses.create()`, parses with `_parse_response()`.
- `CodexClient.stream_chat()` — handles `response.output_item.added` / `response.output_text.delta` / `response.function_call_arguments.delta` events; yields `ToolUseDelta` / `TextDelta` / `StreamEnd`.
- `_to_responses_input(messages)` — Anthropic-native → Responses API flat input list (`tool_use` → `function_call` items, `tool_result` → `function_call_output` items).
- `_to_responses_tool(tool)` — `input_schema` → Responses API tool format (name at top level, not nested).
- `_parse_response(resp)` — Responses API `Response` → `LLMResponse`; infers `stop_reason` from presence of `function_call` output items.

---

## `loca/tools/` — Tool Package

### `loca/tools/base.py`
Abstract base class and shared path utilities used by all tools.
- **`BaseTool`** (ABC) — `name` property, `schema() -> dict`, `run(input: dict) -> str`.
- `resolve_path(path, working_dir)` — returns an absolute `Path`, anchoring relative paths to `working_dir`.
- `is_binary(path)` — null-byte heuristic on first 8 KB; returns `True` for binary files.
- `read_text_file(path)` — reads bytes, detects encoding via `chardet`, decodes with UTF-8 fallback.

### `loca/tools/__init__.py`
Tool registry and factory.
- **`ToolRegistry`** — holds `BaseTool` instances keyed by name.
  - `schemas()` → list of Anthropic-native tool defs for the LLM.
  - `run(name, input)` → dispatches to the named tool; returns an error string for unknown names.
  - `get(name)` → tool lookup by name.
  - `names()` → list of registered tool names.
- `build_default_registry(config)` — instantiates all seven default tools from `config.sandbox.working_dir`, `config.agent.max_output_bytes`, and `config.agent.timeout_seconds`.

### `loca/tools/file_read.py`
`ReadFileTool` (`read_file`) — reads a text file with optional `start_line` / `end_line` slicing. Returns binary-file error, missing-file error, or text capped at `max_output_bytes` with `[TRUNCATED]`.

### `loca/tools/file_write.py`
`WriteFileTool` (`write_file`) — writes text content to a file, creating parent directories automatically. Returns a success message with byte count.

### `loca/tools/file_delete.py`
`DeleteFileTool` (`delete_file`) — deletes a single file. Returns an error if the path does not exist or is a directory.

### `loca/tools/file_list.py`
`ListDirectoryTool` (`list_directory`) — lists immediate children of a directory with directories first (trailing `/`). Output capped at `max_output_bytes`.

### `loca/tools/file_glob.py`
`GlobFilesTool` (`glob_files`) — finds files matching a glob pattern (e.g. `**/*.py`) from a base directory. Returns absolute paths, capped at `max_output_bytes`.

### `loca/tools/shell_exec.py`
`ShellExecTool` (`shell_exec`) — executes a shell command via `$SHELL` (fallback: `/bin/bash` on Unix, `cmd.exe /c` on Windows). Captures combined stdout+stderr, enforces a hard timeout (kills subprocess on expiry), caps output at `max_output_bytes`, and appends `[Exit code: N]` for non-zero returns. `_shell_prefix()` selects the shell executable.

### `loca/tools/file_grep.py`
`GrepFilesTool` (`grep_files`) — searches file contents with a regex, returning matches in `file:line_number:content` format. Accepts an optional `glob` filter for directory searches. Binary files are skipped. Output capped at `max_output_bytes`.

---

## `loca/prompts/` — Prompt Templates

### `loca/prompts/system.md`
Built-in system prompt injected at the start of every agent session.
- Introduces LOCA and lists all available tools (`read_file`, `write_file`, `delete_file`, `list_directory`, `glob_files`, `grep_files`, `shell_exec`).
- "How to work" section: read before editing, targeted changes, verify work, report clearly, be concise.
- Guidelines: prefer editing over creating, fix root causes on failure, handle ambiguity with stated assumptions, understand `[TRUNCATED]` output.

---

## `loca/schema_validator.py`
JSON schema loading, extraction, and validation for structured output mode.
- `load_schema(source)` — accepts a file path or inline JSON string; raises `ValueError` on bad input or non-object schema.
- `extract_json(text)` — extracts the first JSON object from LLM text; strips ` ```json ``` ` fences, tries full parse, then regex first-brace fallback. Returns `None` if no valid object found.
- `validate(data, schema)` — runs `jsonschema.Draft7Validator`; returns `[]` for valid data or a list of human-readable error strings. `None` data returns a "no valid JSON object" error.

---

## `loca/context.py`
LOCA.md discovery, system prompt assembly, and session history persistence.
- `find_loca_md(start)` — walks up from `start` (default: CWD) looking for `LOCA.md`; returns the innermost (closest) match or `None`.
- `build_system_prompt(working_dir, json_schema)` — loads the built-in system prompt; appends `LOCA.md` if found; appends structured-output instructions (including schema) when `json_schema` is provided.
- `save_session(messages, session_id)` — persists conversation history as JSON to `~/.loca/history/<session_id>.json`; auto-generates a UTC timestamp ID if not provided.
- `load_session(session_id)` — reads and validates session JSON; raises `FileNotFoundError` if absent.
- `list_sessions()` — returns all session IDs sorted newest-first (by filename lexicographic order).

---

## `loca/agent.py`
Agent loop — drives LLM ↔ tool calls until the task completes.
- **`AgentResult`** (dataclass) — `messages`, `stop_reason` (`"end_turn"` | `"max_turns"` | `"error"` | `"max_tokens"`), `turns`, `error`.
- **`Agent`** — takes `llm`, `tools`, `system`, `max_turns`, `stream`, optional callbacks, `json_schema`, `max_schema_retries`.
  - `run(prompt, history)` — appends user message, calls LLM (streaming or not), dispatches tool calls, feeds results back; loops until terminal stop condition. In JSON mode: validates terminal responses with `schema_validator`; appends correction messages and retries up to `max_schema_retries` times; returns `stop_reason="schema_error"` if all retries exhausted.
  - `_call_streaming(messages, tool_schemas)` — iterates over `stream_chat` events; fires `on_text_delta` for `TextDelta`; returns assembled `LLMResponse` from `StreamEnd`. Streaming is automatically disabled when `json_schema` is set.
- `_block_to_dict(block)` — converts `TextBlock` / `ToolUseBlock` to plain dict via `dataclasses.asdict()`.
- **`AgentResult`** gains `json_output: dict | None` — populated on successful JSON schema validation.

---

## `tests/fixtures/` — Test Fixtures

### `tests/fixtures/sample_project/`
Minimal read-only project tree used as a reference fixture in tool tests.
- `README.md`, `main.py` — top-level files.
- `src/utils.py` — nested Python source.

---

## `tests/` — Test Suite

### `tests/__init__.py`
Empty package marker; makes `tests/` a Python package for pytest discovery.

### `tests/test_auth.py`
Unit tests for `loca/auth.py`. Covers:
- PKCE generation — uniqueness, correct SHA-256 challenge derivation.
- Authorization URL — correct base URL, all required query params present.
- JWT decode and `chatgpt_account_id` extraction.
- Token save / load / delete round-trips and error cases.
- `get_valid_token()` — fresh tokens returned as-is; expired tokens trigger mocked refresh; failed refresh returns `None`.
- `_parse_code_from_input()` — full URL, `code#state` shorthand, bare code, state mismatch.

### `tests/test_config.py`
Unit tests for `loca/config.py`. 20 tests covering:
- Default values for all config sub-schemas.
- API key resolution from environment variables.
- Validation errors for invalid provider / mode / bounds.
- `load_config()` — YAML loading, missing-file fallback, partial YAML with defaults filled in.
- `write_default_config()` — file creation, parent directory creation.

### `tests/test_tools.py`
Unit + integration tests for `loca/tools/` (73 tests). Uses `tmp_path` for isolated, writable trees.
- Base utilities: `resolve_path`, `is_binary`, `read_text_file`.
- `ReadFileTool`: reads files, line-range slicing, binary/missing/dir errors, truncation.
- `WriteFileTool`: creates files, creates parent dirs, overwrites, byte count in result.
- `DeleteFileTool`: deletes files, missing/dir errors.
- `ListDirectoryTool`: lists with dirs-first ordering, missing/empty/truncation cases.
- `GlobFilesTool`: pattern matching, no-matches placeholder, truncation.
- `GrepFilesTool`: regex search, format check (Windows-safe), binary skip, glob filter, truncation.
- `ToolRegistry`: dispatch, unknown-tool error, schema list, `get`, `names`.
- `build_default_registry`: all seven tools present, working dir respected.

### `tests/test_integration.py`
End-to-end integration tests that make real LLM API calls (7 tests).
Excluded from the default `pytest` run — execute with `pytest -m integration`.
Automatically skipped if neither `ANTHROPIC_API_KEY` nor `OPENAI_API_KEY` is set.
- `TestBasicAgentLoop` (5 tests) — simple text response, read_file, write_file, shell_exec, multi-turn tool loop.
- `TestJsonSchemaMode` (2 tests) — structured JSON output with real file content, round-trip JSON serialization.
- Uses the smallest available model (`claude-haiku-4-5` / `gpt-4o-mini`) to minimize cost.

### `tests/test_schema.py`
Unit tests for `loca/schema_validator.py` and Agent JSON-schema mode (37 tests).
- `TestLoadSchema` (7 tests) — inline JSON, file path, invalid JSON, non-object schema.
- `TestExtractJson` (10 tests) — raw JSON, fenced JSON (` ```json ``` ` and ` ``` ``` `), prose with embedded JSON, nested objects, no-JSON cases.
- `TestValidate` (7 tests) — valid data, extra fields, missing required, wrong type, `None` data, empty dict variants.
- `TestAgentJsonMode` (10 tests) — valid response, fenced extraction, retry-on-invalid, correction history, max-retries exceeded, streaming disabled, tool calls mid-loop, max-turns respected, normal mode (no `json_output`), schema field mismatch triggering retry.
- `TestBuildSystemPromptWithSchema` (3 tests) — schema injection, no injection when schema is None, ordering after LOCA.md.

### `tests/test_agent.py`
Unit tests for `loca/agent.py` and `loca/context.py` (33 tests). All LLM calls mocked; no network.
- `MockLLMClient` — returns pre-configured `LLMResponse` objects; records all calls; `stream_chat` yields `TextDelta` + `StreamEnd`.
- `EchoTool` — echoes its `text` input; used to exercise tool dispatch paths.
- `TestBlockToDict` — `TextBlock` and `ToolUseBlock` serialization.
- `TestAgentNonStreaming` (13 tests) — text-only termination, tool-call turns, multiple tools per turn, `max_turns`, API errors, unknown tool, system prompt pass-through, tool schema pass-through, resume history, `on_tool_call`/`on_tool_result` callbacks, `max_tokens` stop.
- `TestAgentStreaming` (3 tests) — `on_text_delta` receives streamed text, tool-then-text two-turn flow, stream error captured.
- `TestFindLocaMd` (4 tests) — finds in start dir, finds in parent, innermost wins, returns `None` when absent.
- `TestBuildSystemPrompt` (4 tests) — built-in prompt present, LOCA.md content appended, `---` divider, empty LOCA.md not appended.
- `TestSessionHistory` (6 tests) — save returns ID, save/load roundtrip, explicit ID, missing session raises, list newest-first, empty list when no history.

### `tests/test_llm.py`
Unit tests for `loca/llm/` (50 tests). All SDK calls mocked; no network traffic.
- `_to_openai_messages` — plain strings, system prefix, assistant text/tool blocks, user tool results, mixed content.
- `_to_openai_tool` — full conversion, missing-field defaults.
- `_parse_completion` — text, tool calls, mixed, invalid JSON, missing usage.
- `_map_finish_reason` — all mapped and unknown values.
- `_to_responses_input` — plain strings, assistant text/tool blocks, text-before-tool flushing, user tool results, mixed content.
- `_to_responses_tool` — full conversion, missing-field defaults, name placement.
- `_parse_response` — text, function calls, mixed, empty output, invalid JSON, missing usage, call_id fallback.
- `_parse_message` — text, tool use, mixed, empty content, token counts.
- `get_llm_client` — anthropic / openai / openai-codex (with and without token).

---

## `tasks/` — Development Tracking

### `tasks/todo.md`
Milestone-by-milestone checklist for LOCA development (M1–M7).
Updated as tasks are completed.

### `tasks/lessons.md`
Running log of lessons learned during development.
Appended to whenever the user corrects an approach, so future sessions avoid the same mistakes.

---

## `docs/` — Documentation

### `docs/file_index.md`
This file. Describes every tracked source file in the project.
Must be updated whenever a new file is created or a file's purpose changes.

---

## Generated / Ignored

The following are auto-generated and should not be edited manually:

| Path | Generated by |
|------|-------------|
| `loca.egg-info/` | `pip install -e .` |
| `loca/__pycache__/` | Python bytecode compiler |
| `tests/__pycache__/` | Python bytecode compiler |
| `.pytest_cache/` | pytest |
