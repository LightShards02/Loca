"""Base types for LOCA tools — abstract interface and shared path utilities.

All tool implementations inherit from :class:`BaseTool` and use the helpers
defined here for consistent path resolution and binary-file detection.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------

class BaseTool(ABC):
    """Abstract base class for all LOCA tools.

    Concrete subclasses must implement :attr:`name`, :meth:`schema`, and
    :meth:`run`.  The agent loop calls :meth:`schema` to build the tool list
    sent to the LLM, and :meth:`run` when the LLM issues a tool call.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique tool name used to dispatch calls from the LLM."""

    @abstractmethod
    def schema(self) -> dict:
        """Return the Anthropic-native tool definition dict.

        Returns:
            Dict with ``name``, ``description``, and ``input_schema`` keys,
            matching the Anthropic tool definition schema.
        """

    @abstractmethod
    def run(self, input: dict) -> str:
        """Execute the tool with the given input arguments.

        Args:
            input: Parsed JSON arguments matching the tool's ``input_schema``.

        Returns:
            Tool output as a plain string.  Errors are also returned as
            strings — the agent loop sends them back to the LLM verbatim.
        """


# ---------------------------------------------------------------------------
# Shared utilities
# ---------------------------------------------------------------------------

def resolve_path(path: str, working_dir: str) -> Path:
    """Return an absolute Path, resolving relative paths against working_dir.

    Args:
        path:        User-supplied path string (absolute or relative).
        working_dir: Absolute base directory to anchor relative paths.

    Returns:
        An absolute :class:`~pathlib.Path`.
    """
    p = Path(path)
    return p if p.is_absolute() else Path(working_dir) / p


def is_binary(path: Path) -> bool:
    """Return True if a file appears to be non-text (binary).

    Uses a null-byte heuristic on the first 8 KB of the file.

    Args:
        path: Path to the file to inspect.

    Returns:
        ``True`` if the file is likely binary, ``False`` otherwise.
    """
    try:
        return b"\x00" in path.read_bytes()[:8192]
    except OSError:
        return False


def read_text_file(path: Path) -> str:
    """Read a text file, detecting encoding with chardet when possible.

    Falls back to UTF-8 with ``errors="replace"`` if chardet is unavailable
    or returns no result.

    Args:
        path: Path to the text file.

    Returns:
        Decoded text content.

    Raises:
        OSError: If the file cannot be opened or read.
    """
    raw = path.read_bytes()
    encoding = "utf-8"
    try:
        import chardet  # optional; already in LOCA's dependencies

        detected = chardet.detect(raw[:8192])
        encoding = detected.get("encoding") or "utf-8"
    except Exception:
        pass
    return raw.decode(encoding, errors="replace")
