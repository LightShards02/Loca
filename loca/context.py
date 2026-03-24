"""Context loading for LOCA — system prompt assembly and session history.

Responsibilities:
- Discover a ``LOCA.md`` project-instructions file by searching upward from CWD.
- Assemble the final system prompt (built-in template + optional ``LOCA.md``).
- Save and load conversation history to/from ``~/.loca/history/<session_id>.json``.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

_SCHEMA_INJECTION = """\
## Structured Output

Your response MUST be a valid JSON object that conforms to the schema below.
Output ONLY the raw JSON — no markdown, no explanation, no code fences.

Schema:
```json
{schema}
```"""

_PROMPTS_DIR = Path(__file__).parent / "prompts"
_SYSTEM_PROMPT_FILE = _PROMPTS_DIR / "system.md"
_HISTORY_DIR = Path.home() / ".loca" / "history"

_FALLBACK_SYSTEM_PROMPT = (
    "You are LOCA, a local operation engine. "
    "Help the user complete coding and system tasks using the available tools."
)


# ---------------------------------------------------------------------------
# LOCA.md discovery
# ---------------------------------------------------------------------------

def find_loca_md(start: Path | None = None) -> Path | None:
    """Search upward from ``start`` for a ``LOCA.md`` file.

    Mirrors the ``.gitignore``-style upward lookup used by Claude Code for
    ``CLAUDE.md``.  Only the innermost (closest to ``start``) file is used.

    Args:
        start: Directory to begin searching from. Defaults to ``Path.cwd()``.

    Returns:
        Absolute path to the first ``LOCA.md`` found, or ``None``.
    """
    directory = (start or Path.cwd()).resolve()
    while True:
        candidate = directory / "LOCA.md"
        if candidate.is_file():
            return candidate
        parent = directory.parent
        if parent == directory:  # filesystem root
            return None
        directory = parent


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

def build_system_prompt(
    working_dir: Path | None = None,
    json_schema: dict | None = None,
) -> str:
    """Assemble the system prompt: built-in template + optional ``LOCA.md`` + optional schema.

    Args:
        working_dir: Directory to search for ``LOCA.md``. Defaults to CWD.
        json_schema: When provided, appends structured-output instructions
                     (including the schema) to the prompt. Used as the
                     prompt-only enforcement path for all providers; OpenAI
                     and Codex additionally receive the schema via the API.

    Returns:
        Complete system prompt string to pass to the LLM.
    """
    prompt = _load_builtin_prompt()
    loca_md = find_loca_md(working_dir)
    if loca_md:
        extra = loca_md.read_text(encoding="utf-8", errors="replace").strip()
        if extra:
            prompt = f"{prompt}\n\n---\n\n{extra}"
    if json_schema:
        schema_str = json.dumps(json_schema, indent=2)
        prompt = f"{prompt}\n\n---\n\n{_SCHEMA_INJECTION.format(schema=schema_str)}"
    return prompt


def _load_builtin_prompt() -> str:
    """Load the built-in system prompt from ``loca/prompts/system.md``.

    Returns:
        Prompt text, or a one-line fallback if the file is missing.
    """
    if _SYSTEM_PROMPT_FILE.exists():
        return _SYSTEM_PROMPT_FILE.read_text(encoding="utf-8").strip()
    return _FALLBACK_SYSTEM_PROMPT


# ---------------------------------------------------------------------------
# Session history
# ---------------------------------------------------------------------------

def save_session(messages: list[dict], session_id: str | None = None) -> str:
    """Persist message history to ``~/.loca/history/<session_id>.json``.

    Args:
        messages:   Conversation history in Anthropic-native format.
        session_id: Optional explicit ID. Generated from UTC timestamp if omitted.

    Returns:
        The session ID used (useful when it was auto-generated).
    """
    if session_id is None:
        session_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    _HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    path = _HISTORY_DIR / f"{session_id}.json"
    path.write_text(json.dumps(messages, indent=2), encoding="utf-8")
    return session_id


def load_session(session_id: str) -> list[dict]:
    """Load message history from ``~/.loca/history/<session_id>.json``.

    Args:
        session_id: Session ID returned by a prior :func:`save_session` call.

    Returns:
        Conversation history as a list of message dicts.

    Raises:
        FileNotFoundError: If no session file exists for the given ID.
        ValueError: If the file content is not a JSON list.
    """
    path = _HISTORY_DIR / f"{session_id}.json"
    if not path.exists():
        raise FileNotFoundError(
            f"Session not found: {session_id!r}. "
            f"Expected file at {path}"
        )
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Invalid session file (expected a JSON list): {path}")
    return data


def list_sessions() -> list[str]:
    """Return all saved session IDs, sorted newest first.

    Returns:
        List of session ID strings (filenames without ``.json``).
    """
    if not _HISTORY_DIR.exists():
        return []
    return sorted(
        (p.stem for p in _HISTORY_DIR.glob("*.json")),
        reverse=True,
    )
