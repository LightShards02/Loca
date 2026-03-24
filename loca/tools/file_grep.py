"""Tool: grep_files — search file contents with a regex pattern."""

from __future__ import annotations

import re
from pathlib import Path

from loca.tools.base import BaseTool, is_binary, read_text_file, resolve_path


class GrepFilesTool(BaseTool):
    """Search file contents for lines matching a regular expression.

    Results are returned in ``file:line_number:content`` format.  Binary files
    are silently skipped.

    Args:
        working_dir:      Absolute base directory for relative path resolution.
        max_output_bytes: Maximum bytes of output before truncating.
    """

    def __init__(self, working_dir: str, max_output_bytes: int = 131_072) -> None:
        self._working_dir = working_dir
        self._max_bytes = max_output_bytes

    @property
    def name(self) -> str:
        return "grep_files"

    def schema(self) -> dict:
        return {
            "name": "grep_files",
            "description": (
                "Search file contents for lines matching a regular expression. "
                "Returns matching lines in 'file:line_number:content' format. "
                "Binary files are skipped automatically."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "pattern": {
                        "type": "string",
                        "description": "Regular expression to search for.",
                    },
                    "path": {
                        "type": "string",
                        "description": (
                            "File or directory to search. "
                            "Defaults to the working directory."
                        ),
                    },
                    "glob": {
                        "type": "string",
                        "description": (
                            "Glob pattern to filter files when path is a directory "
                            "(e.g. '**/*.py'). Defaults to '**/*'."
                        ),
                    },
                },
                "required": ["pattern"],
            },
        }

    def run(self, input: dict) -> str:
        """Search files for lines matching a regex.

        Args:
            input: ``{"pattern": str, "path"?: str, "glob"?: str}``.

        Returns:
            Matching lines in ``file:line_number:content`` format, or
            ``(no matches)`` when nothing is found.
        """
        pattern: str = input["pattern"]
        path = resolve_path(input.get("path", "."), self._working_dir)
        glob_pattern: str = input.get("glob", "**/*")

        try:
            regex = re.compile(pattern)
        except re.error as exc:
            return f"Error: Invalid regex pattern: {exc}"

        # Build the file list
        if path.is_file():
            files: list[Path] = [path]
        elif path.is_dir():
            try:
                files = sorted(p for p in path.glob(glob_pattern) if p.is_file())
            except Exception as exc:
                return f"Error: Invalid glob pattern: {exc}"
        else:
            return f"Error: Path not found: {path}"

        results: list[str] = []
        total_bytes = 0

        for file in files:
            if is_binary(file):
                continue
            try:
                text = read_text_file(file)
            except OSError:
                continue
            for lineno, line in enumerate(text.splitlines(), 1):
                if regex.search(line):
                    entry = f"{file}:{lineno}:{line}"
                    entry_bytes = len(entry.encode()) + 1
                    if total_bytes + entry_bytes > self._max_bytes:
                        results.append("[TRUNCATED]")
                        return "\n".join(results)
                    results.append(entry)
                    total_bytes += entry_bytes

        return "\n".join(results) if results else "(no matches)"
