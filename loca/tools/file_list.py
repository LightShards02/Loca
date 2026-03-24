"""Tool: list_directory — list files and subdirectories."""

from __future__ import annotations

from loca.tools.base import BaseTool, resolve_path


class ListDirectoryTool(BaseTool):
    """List the immediate children of a directory.

    Directories are shown with a trailing ``/``.  Results are sorted with
    directories first, then files, each group sorted case-insensitively.

    Args:
        working_dir:      Absolute base directory for relative path resolution.
        max_output_bytes: Maximum bytes to return before truncating.
    """

    def __init__(self, working_dir: str, max_output_bytes: int = 131_072) -> None:
        self._working_dir = working_dir
        self._max_bytes = max_output_bytes

    @property
    def name(self) -> str:
        return "list_directory"

    def schema(self) -> dict:
        return {
            "name": "list_directory",
            "description": (
                "List the files and subdirectories inside a directory. "
                "Directories are shown with a trailing '/'. "
                "Defaults to the working directory when path is omitted."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": (
                            "Absolute or relative path to the directory. "
                            "Defaults to the working directory."
                        ),
                    },
                },
                "required": [],
            },
        }

    def run(self, input: dict) -> str:
        """List directory contents.

        Args:
            input: ``{"path"?: str}``.

        Returns:
            Newline-separated list of entry names (directories suffixed with
            ``/``), or an error string.
        """
        path = resolve_path(input.get("path", "."), self._working_dir)

        if not path.exists():
            return f"Error: Directory not found: {path}"
        if not path.is_dir():
            return f"Error: Not a directory: {path}"

        try:
            # Dirs first (is_file() = False sorts before True), then by name
            entries = sorted(
                path.iterdir(),
                key=lambda e: (e.is_file(), e.name.lower()),
            )
        except OSError as exc:
            return f"Error listing directory: {exc}"

        if not entries:
            return "(empty directory)"

        lines = [f"{e.name}/" if e.is_dir() else e.name for e in entries]
        result = "\n".join(lines)

        encoded = result.encode("utf-8", errors="replace")
        if len(encoded) > self._max_bytes:
            result = (
                encoded[: self._max_bytes].decode("utf-8", errors="replace")
                + "\n[TRUNCATED]"
            )

        return result
