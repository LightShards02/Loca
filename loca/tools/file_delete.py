"""Tool: delete_file — delete a single file."""

from __future__ import annotations

from loca.tools.base import BaseTool, resolve_path


class DeleteFileTool(BaseTool):
    """Delete a single file from the filesystem.

    Args:
        working_dir: Absolute base directory for relative path resolution.
    """

    def __init__(self, working_dir: str) -> None:
        self._working_dir = working_dir

    @property
    def name(self) -> str:
        return "delete_file"

    def schema(self) -> dict:
        return {
            "name": "delete_file",
            "description": "Delete a single file from the filesystem.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Absolute or relative path to the file to delete.",
                    },
                },
                "required": ["path"],
            },
        }

    def run(self, input: dict) -> str:
        """Delete a file.

        Args:
            input: ``{"path": str}``.

        Returns:
            Success message, or an error string if the file is missing or the
            path points to a directory.
        """
        path = resolve_path(input["path"], self._working_dir)

        if not path.exists():
            return f"Error: File not found: {path}"
        if not path.is_file():
            return f"Error: Not a file (use shell_exec to remove directories): {path}"

        try:
            path.unlink()
        except OSError as exc:
            return f"Error deleting file: {exc}"

        return f"Deleted: {path}"
