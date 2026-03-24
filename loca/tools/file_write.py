"""Tool: write_file — create or overwrite a text file."""

from __future__ import annotations

from loca.tools.base import BaseTool, resolve_path


class WriteFileTool(BaseTool):
    """Create or overwrite a text file.

    Parent directories are created automatically.

    Args:
        working_dir: Absolute base directory for relative path resolution.
    """

    def __init__(self, working_dir: str) -> None:
        self._working_dir = working_dir

    @property
    def name(self) -> str:
        return "write_file"

    def schema(self) -> dict:
        return {
            "name": "write_file",
            "description": (
                "Write text content to a file, creating it if it does not exist "
                "or overwriting it if it does. "
                "Parent directories are created automatically."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Absolute or relative path to the file to write.",
                    },
                    "content": {
                        "type": "string",
                        "description": "Text content to write to the file.",
                    },
                },
                "required": ["path", "content"],
            },
        }

    def run(self, input: dict) -> str:
        """Write content to a file, creating parent directories as needed.

        Args:
            input: ``{"path": str, "content": str}``.

        Returns:
            Success message with byte count, or an error string.
        """
        path = resolve_path(input["path"], self._working_dir)
        content: str = input.get("content", "")

        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
        except OSError as exc:
            return f"Error writing file: {exc}"

        return f"Written {len(content.encode('utf-8'))} bytes to {path}"
