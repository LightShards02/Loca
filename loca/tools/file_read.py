"""Tool: read_file — read text file contents with optional line range."""

from __future__ import annotations

from loca.tools.base import BaseTool, is_binary, read_text_file, resolve_path


class ReadFileTool(BaseTool):
    """Read the text contents of a file.

    Supports optional line-range slicing and caps output at
    ``max_output_bytes``, appending ``[TRUNCATED]`` when the limit is hit.

    Args:
        working_dir:      Absolute base directory for relative path resolution.
        max_output_bytes: Maximum bytes to return before truncating.
    """

    def __init__(self, working_dir: str, max_output_bytes: int = 131_072) -> None:
        self._working_dir = working_dir
        self._max_bytes = max_output_bytes

    @property
    def name(self) -> str:
        return "read_file"

    def schema(self) -> dict:
        return {
            "name": "read_file",
            "description": (
                "Read the contents of a text file. "
                "Returns file content as plain text. "
                "Use start_line and end_line to read a specific line range."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Absolute or relative path to the file.",
                    },
                    "start_line": {
                        "type": "integer",
                        "description": (
                            "First line to return (1-indexed, inclusive). "
                            "Omit to read from the beginning."
                        ),
                    },
                    "end_line": {
                        "type": "integer",
                        "description": (
                            "Last line to return (1-indexed, inclusive). "
                            "Omit to read to the end."
                        ),
                    },
                },
                "required": ["path"],
            },
        }

    def run(self, input: dict) -> str:
        """Read a file and return its contents.

        Args:
            input: ``{"path": str, "start_line"?: int, "end_line"?: int}``.

        Returns:
            File text, optionally line-sliced and byte-capped with a
            ``[TRUNCATED]`` suffix when the output limit is exceeded.
        """
        path = resolve_path(input["path"], self._working_dir)
        start_line: int | None = input.get("start_line")
        end_line: int | None = input.get("end_line")

        if not path.exists():
            return f"Error: File not found: {path}"
        if not path.is_file():
            return f"Error: Not a file: {path}"
        if is_binary(path):
            return f"Error: Binary file, cannot display: {path}"

        try:
            text = read_text_file(path)
        except OSError as exc:
            return f"Error reading file: {exc}"

        if start_line is not None or end_line is not None:
            lines = text.splitlines(keepends=True)
            start = (start_line - 1) if start_line is not None else 0
            end = end_line if end_line is not None else len(lines)
            text = "".join(lines[max(0, start):end])

        encoded = text.encode("utf-8", errors="replace")
        if len(encoded) > self._max_bytes:
            text = (
                encoded[: self._max_bytes].decode("utf-8", errors="replace")
                + "\n[TRUNCATED]"
            )

        return text
