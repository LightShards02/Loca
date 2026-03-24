"""Tool registry — discovers and dispatches tool calls from the LLM.

Public API:
- :class:`ToolRegistry` — holds registered tools, exports schemas, runs calls.
- :func:`build_default_registry` — constructs the standard set of file tools.
"""

from __future__ import annotations

from loca.tools.base import BaseTool
from loca.tools.file_delete import DeleteFileTool
from loca.tools.file_glob import GlobFilesTool
from loca.tools.file_grep import GrepFilesTool
from loca.tools.file_list import ListDirectoryTool
from loca.tools.file_read import ReadFileTool
from loca.tools.file_write import WriteFileTool
from loca.tools.shell_exec import ShellExecTool


class ToolRegistry:
    """Registry of available tools.

    Provides schema export (for the LLM) and call dispatch (for the agent loop).

    Args:
        tools: List of :class:`~loca.tools.base.BaseTool` instances to register.
               Duplicate names are overwritten by the last entry.
    """

    def __init__(self, tools: list[BaseTool]) -> None:
        self._tools: dict[str, BaseTool] = {t.name: t for t in tools}

    def schemas(self) -> list[dict]:
        """Return Anthropic-native tool definitions for all registered tools.

        Returns:
            List of tool definition dicts ready to pass to an LLM client's
            ``tools`` parameter.
        """
        return [t.schema() for t in self._tools.values()]

    def run(self, name: str, input: dict) -> str:
        """Execute a tool by name.

        Args:
            name:  Tool name from the LLM's tool call.
            input: Parsed JSON arguments for the tool.

        Returns:
            Tool output string.  Returns an error message string if the tool
            name is not registered rather than raising an exception, so the
            agent loop can send the error back to the LLM.
        """
        tool = self._tools.get(name)
        if tool is None:
            return f"Error: Unknown tool '{name}'"
        return tool.run(input)

    def get(self, name: str) -> BaseTool | None:
        """Return the tool with the given name, or None.

        Args:
            name: Tool name to look up.

        Returns:
            The :class:`~loca.tools.base.BaseTool`, or ``None`` if not found.
        """
        return self._tools.get(name)

    def names(self) -> list[str]:
        """Return a list of all registered tool names.

        Returns:
            List of tool name strings in registration order.
        """
        return list(self._tools.keys())


def build_default_registry(config: "LocaConfig") -> ToolRegistry:  # noqa: F821
    """Build the standard tool registry from a loaded config.

    Instantiates all built-in file tools using the working directory and
    output limits from ``config.sandbox`` and ``config.agent``.

    Args:
        config: Fully loaded :class:`~loca.config.LocaConfig`.

    Returns:
        A :class:`ToolRegistry` with all default tools registered.
    """
    wd = config.sandbox.working_dir
    max_bytes = config.agent.max_output_bytes

    tools: list[BaseTool] = [
        ReadFileTool(wd, max_bytes),
        WriteFileTool(wd),
        DeleteFileTool(wd),
        ListDirectoryTool(wd, max_bytes),
        GlobFilesTool(wd, max_bytes),
        GrepFilesTool(wd, max_bytes),
        ShellExecTool(wd, config.agent.timeout_seconds, max_bytes),
    ]
    return ToolRegistry(tools)


__all__ = [
    "ToolRegistry",
    "build_default_registry",
    "BaseTool",
    "ReadFileTool",
    "WriteFileTool",
    "DeleteFileTool",
    "ListDirectoryTool",
    "GlobFilesTool",
    "GrepFilesTool",
    "ShellExecTool",
]
