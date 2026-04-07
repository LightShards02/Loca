# LOCA — Local Operation Engine

LOCA is a pipeline-friendly CLI that gives an LLM the ability to read and write local files and run shell commands. You describe a task in plain English; LOCA drives an agent loop that calls tools until the task is complete, then exits.

```
loca "Summarize the README in this directory"
loca "Find all TODO comments in *.py files and write a summary to TODO.md"
loca --schema schema.json "Extract the package name and version from pyproject.toml"
```

---

## Installation

```bash
# 1. Clone and enter the repo
git clone <repo-url> && cd loca

# 2. Create and activate the conda environment
conda create -n LOCA python=3.12 -y
conda activate LOCA

# 3. Install in editable mode
pip install -e .
```

The `loca` command is now available in the `LOCA` environment.

---

## Quick Start

```bash
# Set your API key
export ANTHROPIC_API_KEY=sk-ant-...   # or OPENAI_API_KEY=sk-...

# Run a task
loca "List all Python files and count the total lines of code"

# Pipe the output
loca --plain "What is the purpose of this project?" > summary.txt

# Structured JSON output
loca --schema '{"type":"object","properties":{"files":{"type":"array","items":{"type":"string"}}},"required":["files"]}' \
     "List all Python source files"
# stdout: {"files": ["loca/cli.py", "loca/agent.py", ...]}
```

---

## Configuration

LOCA reads `~/.loca/config.yaml`. Create a default file with:

```bash
loca --init-config
```

Full schema with defaults:

```yaml
model:
  provider: anthropic          # anthropic | openai | openai-codex
  name: claude-sonnet-4-6      # model identifier
  api_key: ""                  # leave blank to use ANTHROPIC_API_KEY / OPENAI_API_KEY
  # reasoning_effort: none     # OpenAI/Codex GPT-5 family: none | minimal | low | medium | high | xhigh
  # temperature: 0.2           # sent only when the selected model/reasoning mode supports sampling
  # top_p: 0.95                # sent only when the selected model/reasoning mode supports sampling

agent:
  max_turns: 30                # max LLM <-> tool iterations
  max_output_bytes: 131072     # 128 KB cap on tool/shell output
  timeout_seconds: 30          # per-tool subprocess timeout
  max_schema_retries: 3        # correction attempts for --schema validation

sandbox:
  mode: full_auto              # no approval prompts
  working_dir: "."             # resolved relative to CWD at invocation

output:
  format: rich                 # rich | plain
  show_tool_calls: true        # print tool name+args to stderr before execution
  stream: true                 # stream LLM tokens as they arrive
```

CLI flags override config values for a single run.

---

## Providers

### Anthropic (default)

```bash
export ANTHROPIC_API_KEY=sk-ant-...
loca "Your task"
loca --provider anthropic --model claude-opus-4-6 "Your task"
```

### OpenAI

```bash
export OPENAI_API_KEY=sk-...
loca --provider openai --model gpt-4o "Your task"
```

### OpenAI Codex (ChatGPT subscription)

Authenticate once with your OpenAI account:

```bash
loca --login          # opens browser for OAuth
loca --logout         # remove stored tokens
```

Then use:

```bash
loca --provider openai-codex "Your task"
```

---

## GPT-5 Capability Summary

LOCA uses model-aware request shaping for the GPT-5 family. If you configure
`temperature` or `top_p` for a model/reasoning mode that does not support
sampling, LOCA suppresses those params and logs a warning to `stderr`.

| Model family | Example aliases | `reasoning_effort` values modeled by LOCA | When LOCA sends `temperature` / `top_p` |
|------|------|------|------|
| GPT-5 legacy | `gpt-5`, `gpt-5-mini`, `gpt-5-nano` | `minimal`, `low`, `medium`, `high` | Never |
| GPT-5.3 Chat / Instant | `gpt-5.3-chat-latest` | No configurable API reasoning settings documented | Never |
| GPT-5.1 | `gpt-5.1` | `none`, `low`, `medium`, `high` | Only when `reasoning_effort: none` |
| GPT-5.2 | `gpt-5.2` | `none`, `low`, `medium`, `high`, `xhigh` | Only when `reasoning_effort: none` |
| GPT-5.2 Pro | `gpt-5.2-pro` | `medium`, `high`, `xhigh` | Never |
| GPT-5.4 | `gpt-5.4`, `gpt-5.4-mini`, `gpt-5.4-nano` | `none`, `low`, `medium`, `high`, `xhigh` | Only when `reasoning_effort: none` |
| GPT-5.4 Pro | `gpt-5.4-pro` | `medium`, `high`, `xhigh` | Never |
| Codex base | `gpt-5-codex`, `gpt-5.1-codex`, `gpt-5.2-codex`, `gpt-5.3-codex` | Model-specific; LOCA supports the documented values for each alias | Never |
| Codex max | `gpt-5.1-codex-max` | `none`, `medium`, `high`, `xhigh` | Never |
| Codex mini | `gpt-5.1-codex-mini`, `codex-mini-latest` | `medium`, `high` | Never |


---

## Claude Capability Summary

LOCA supports Anthropic Claude models through the Messages API. For Claude 4.x,
LOCA now enforces Anthropic's current sampling rule: it will not send both
`temperature` and `top_p` together. If both are configured, LOCA keeps
`temperature`, suppresses `top_p`, and logs a warning to `stderr`.

| Model family | Example aliases | Thinking support relevant to LOCA | Sampling behavior in LOCA |
|------|------|------|------|
| Claude 3.7 Sonnet | `claude-3-7-sonnet-20250219` | Manual `thinking_budget_tokens` | `temperature` and `top_p` may both be sent |
| Claude Sonnet 4 | `claude-sonnet-4-20250514` | Manual `thinking_budget_tokens` | Use `temperature` or `top_p`; if both are set, LOCA suppresses `top_p` |
| Claude Sonnet 4.5 | `claude-sonnet-4-5-20250929` | Manual `thinking_budget_tokens` | Use `temperature` or `top_p`; if both are set, LOCA suppresses `top_p` |
| Claude Sonnet 4.6 | `claude-sonnet-4-6` | Anthropic recommends adaptive thinking + effort; LOCA currently exposes manual `thinking_budget_tokens` only | Use `temperature` or `top_p`; if both are set, LOCA suppresses `top_p` |
| Claude Opus 4.1 | `claude-opus-4-1-20250805` | Manual `thinking_budget_tokens` | Use `temperature` or `top_p`; if both are set, LOCA suppresses `top_p` |
| Claude Opus 4.6 | `claude-opus-4-6` | Anthropic recommends adaptive thinking + effort; LOCA currently exposes manual `thinking_budget_tokens` only | Use `temperature` or `top_p`; if both are set, LOCA suppresses `top_p` |
| Claude Haiku 4.5 | `claude-haiku-4-5-20251001` | Manual `thinking_budget_tokens` | Use `temperature` or `top_p`; if both are set, LOCA suppresses `top_p` |

---

## CLI Reference

```
usage: loca [options] [PROMPT]

positional arguments:
  PROMPT                Natural-language task for the agent to execute.

options:
  --provider PROVIDER   Override LLM provider: anthropic | openai | openai-codex
  --model MODEL         Override model name (e.g. gpt-4o, claude-opus-4-6)
  --plain               Plain text output — disables Rich formatting, pipe-friendly
  --resume SESSION_ID   Resume a previous session by its ID
  --schema SCHEMA       Structured JSON output: file path or inline JSON Schema string
  --schema-retries N    Max auto-correction attempts for --schema validation
  --config PATH         Path to config YAML (default: ~/.loca/config.yaml)
  --init-config         Write default config to ~/.loca/config.yaml and exit
  --login               Authenticate with OpenAI Codex subscription via OAuth
  --logout              Remove stored OAuth tokens from ~/.loca/auth.json
  --version             Show version and exit
  -h, --help            Show this help message and exit
```

---

## Output Model

LOCA follows Unix conventions:

| Stream | Content |
|--------|---------|
| **stdout** | Agent text response (streamable); or raw JSON when `--schema` is used |
| **stderr** | Tool call announcements, tool results preview, model-parameter warnings, session ID, errors |

This makes it safe to pipe stdout:

```bash
loca "Write a haiku about Python" | cat
loca --schema schema.json "Extract metadata" | jq '.author'
```

---

## Structured JSON Output (`--schema`)

`--schema` accepts a JSON Schema as a file path or inline string. LOCA:
1. Injects the schema into the system prompt (all providers).
2. Passes it to the provider's native structured-output API (OpenAI / Codex).
3. Validates the response with `jsonschema`.
4. On failure, sends a correction message and retries (up to `--schema-retries` times).
5. Prints raw JSON to stdout on success; exits 1 on exhausted retries.

```bash
# From a file
loca --schema ./schemas/git_summary.json "Summarize the last 5 commits"

# Inline
loca --schema '{"type":"object","properties":{"summary":{"type":"string"},"files_changed":{"type":"integer"}},"required":["summary","files_changed"]}' \
     "Summarize what changed in the last commit"

# Override retry limit
loca --schema schema.json --schema-retries 5 "Complex extraction task"
```

---

## Project Instructions (`LOCA.md`)

Place a `LOCA.md` file in your project root (or any parent directory). Its contents are appended to the system prompt automatically — similar to `CLAUDE.md` in Claude Code.

```markdown
# My Project Instructions

- Always use snake_case for Python identifiers.
- Never modify files in the `data/raw/` directory.
- Run `pytest` after any code change and fix failures before finishing.
```

LOCA searches upward from CWD; the innermost file wins.

---

## Session History & Resume

Every run saves a session to `~/.loca/history/<timestamp>.json`. Resume a past session with:

```bash
# Continue with a new prompt
loca --resume 20240315T120000Z "Now also add type annotations"

# Review the last response without adding a new turn
loca --resume 20240315T120000Z
```

---

## Available Tools

| Tool | Description |
|------|-------------|
| `read_file` | Read file contents (with optional line range) |
| `write_file` | Create or overwrite a file |
| `delete_file` | Delete a file |
| `list_directory` | List directory contents |
| `glob_files` | Find files matching a pattern (e.g. `**/*.py`) |
| `grep_files` | Search file contents with a regex |
| `shell_exec` | Run a shell command and capture output |

All tools respect `sandbox.working_dir`. Output is capped at `agent.max_output_bytes` with a `[TRUNCATED]` notice.

---

## Running Tests

```bash
# Unit tests (no API key required)
pytest

# Integration tests (requires ANTHROPIC_API_KEY or OPENAI_API_KEY)
pytest -m integration
```

---

## Examples

```bash
# Summarize a file
loca "Summarize loca/agent.py in two sentences"

# Create a file
loca "Create a script called greet.py that prints 'Hello, World!'"

# Run tests and fix failures
loca "Run pytest and fix any failing tests"

# Multi-step refactor
loca "Find all functions longer than 50 lines and add a docstring to each"

# Extract structured data
loca --schema '{"type":"object","properties":{"dependencies":{"type":"array","items":{"type":"string"}}},"required":["dependencies"]}' \
     "List all runtime dependencies from pyproject.toml"

# Different provider
loca --provider openai --model gpt-4o "List all Python files and count lines of code"

# Resume a session
loca --resume 20240315T120000Z "Also add error handling"
```
