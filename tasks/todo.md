# LOCA — Task Tracker

## Status: ALL MILESTONES COMPLETE ✓

---

## M1 — Scaffold & Config [DONE]
- [x] `pyproject.toml` with deps: anthropic, openai, pydantic, rich, pyyaml, chardet
- [x] `config.py`: Pydantic schema, `~/.loca/config.yaml` loader, env var fallbacks
- [x] `__main__.py` + `cli.py`: argparse entry, prints config on run
- [x] 20/20 tests passing (`tests/test_config.py`)

## M2 — LLM Clients [DONE]
- [x] `llm/base.py`: `LLMClient` ABC, normalized message types
- [x] `llm/anthropic_client.py`: streaming + non-streaming Anthropic wrapper
- [x] `llm/openai_client.py`: OpenAI Chat Completions wrapper, Anthropic-native conversion
- [x] `llm/codex_client.py`: Codex OAuth client using OpenAI Responses API
- [x] `llm/__init__.py`: `get_llm_client(config)` factory
- [x] `tests/test_llm.py`: 50/50 tests passing (all mocked, no network)

## M3 — Tool Registry & File Tools [DONE]
- [x] `tools/base.py`: `BaseTool` ABC, `resolve_path`, `is_binary`, `read_text_file`
- [x] `tools/__init__.py`: `ToolRegistry`, `build_default_registry(config)`
- [x] `tools/file_read.py`: read with line range + binary detection + truncation
- [x] `tools/file_write.py`: write/create files with auto mkdir
- [x] `tools/file_delete.py`: delete files with error handling
- [x] `tools/file_list.py`: list directory contents, dirs-first ordering
- [x] `tools/file_glob.py`: glob pattern search with truncation
- [x] `tools/file_grep.py`: regex content search, binary skip, glob filter
- [x] `tests/fixtures/sample_project/` — reference fixture tree
- [x] `tests/test_tools.py`: 59/59 tests passing

## M4 — Shell Tool [DONE]
- [x] `tools/shell_exec.py`: subprocess with $SHELL detection, timeout, stdout+stderr capture, output cap
- [x] `tools/__init__.py` updated: `shell_exec` added to default registry (now 7 tools)
- [x] Integration tests: echo, stdout, stderr, exit code, timeout, truncation, cwd, missing dir

## M5 — Agent Loop & Context [DONE]
- [x] `loca/prompts/system.md`: built-in LOCA system prompt
- [x] `context.py`: LOCA.md upward discovery, system prompt assembly
- [x] `context.py`: session history persistence to `~/.loca/history/<ts>.json`
- [x] `agent.py`: full agent loop with stop conditions + streaming callbacks
- [x] `cli.py`: `_run_agent()` replaces stubs — wires agent, context, history, callbacks
- [x] `tests/test_agent.py`: 33/33 tests passing (MockLLMClient, EchoTool, all scenarios)
- [x] Full suite: 209/209 passing

## M6 — Output Layer & Structured JSON [DONE]
- [x] stdout/stderr separation: agent text → stdout, tool calls/results/session/errors → stderr
- [x] `--schema SCHEMA`: structured JSON output mode (file path or inline JSON)
- [x] `--schema-retries N`: override max correction attempts
- [x] `loca/schema_validator.py`: `load_schema`, `extract_json`, `validate`
- [x] `loca/agent.py`: json validation retry loop, `json_output` on `AgentResult`, streaming disabled in JSON mode
- [x] `loca/context.py`: `build_system_prompt(json_schema=...)` injects schema instructions
- [x] `loca/llm/`: `json_schema` param on all clients; OpenAI/Codex pass native `response_format`/`text` format
- [x] `loca/config.py`: `max_schema_retries: int = 3` on `AgentConfig`
- [x] `tests/test_schema.py`: 37/37 tests passing
- [x] Full suite: 246/246 passing

## M7 — Polish & Docs [DONE]
- [x] `README.md`: install, config, providers, CLI reference, output model, --schema, LOCA.md, examples
- [x] `tests/test_integration.py`: 7 end-to-end tests (skipped by default; run with `pytest -m integration`)
- [x] `pyproject.toml`: `integration` marker registered; excluded from default `pytest` run
- [x] `loca` CLI entry point already registered in `pyproject.toml` (done in M1)

---

## Review

### M1–M7 Final State
- **246 unit tests** passing across config, LLM clients, tools, agent, schema validator
- **7 integration tests** ready for real API keys (`pytest -m integration`)
- **CLI**: `loca "task"` — one-shot agent with streaming, session history, --resume, --schema
- **Providers**: Anthropic, OpenAI, OpenAI Codex (OAuth)
- **Tools**: read_file, write_file, delete_file, list_directory, glob_files, grep_files, shell_exec
- **Structured output**: --schema with native API enforcement (OpenAI/Codex) + prompt injection + jsonschema validation + auto-correct loop

---

## Review
_To be filled after implementation_
