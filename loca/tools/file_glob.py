"""Tool: glob_files — find files matching a glob pattern."""

from __future__ import annotations

from loca.tools.base import BaseTool, resolve_path


class GlobFilesTool(BaseTool):
    """Search for files matching a glob pattern.

    Args:
        working_dir:      Absolute base directory for relative path resolution.
        max_output_bytes: Maximum bytes to return before truncating.
    """

    def __init__(self, working_dir: str, max_output_bytes: int = 131_072) -> None:
        self._working_dir = working_dir
        self._max_bytes = max_output_bytes

    @property
    def name(self) -> str:
        return "glob_files"

    def schema(self) -> dict:
        return {
            "name": "glob_files",
            "description": (
                "Find files matching a glob pattern (e.g. '**/*.py'). "
                "Returns a newline-separated list of absolute matching paths."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "pattern": {
                        "type": "string",
                        "description": "Glob pattern to match (e.g. '**/*.py', 'src/*.ts').",
                    },
                    "path": {
                        "type": "string",
                        "description": (
                            "Base directory to search from. "
                            "Defaults to the working directory."
                        ),
                    },
                },
                "required": ["pattern"],
            },
        }

    def run(self, input: dict) -> str:
        """Find files matching a glob pattern.

        Args:
            input: ``{"pattern": str, "path"?: str}``.

        Returns:
            Newline-separated list of absolute matching paths, or
            ``(no matches)`` when nothing is found.
        """
        pattern: str = input["pattern"]
        base = resolve_path(input.get("path", "."), self._working_dir)

        if not base.exists():
            return f"Error: Directory not found: {base}"
        if not base.is_dir():
            return f"Error: Not a directory: {base}"

        try:
            matches = sorted(base.glob(pattern))
        except Exception as exc:
            return f"Error: Invalid glob pattern: {exc}"

        if not matches:
            return "(no matches)"

        # Build output, truncating at max_output_bytes
        out: list[str] = []
        size = 0
        for m in matches:
            line = str(m)
            entry_size = len(line.encode()) + 1  # +1 for newline
            if size + entry_size > self._max_bytes:
                out.append("[TRUNCATED]")
                break
            out.append(line)
            size += entry_size

        return "\n".join(out)
