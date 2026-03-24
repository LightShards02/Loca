"""Tool: shell_exec — execute a shell command and return its output.

Uses the ``$SHELL`` environment variable (``/bin/bash`` fallback on Unix,
``cmd.exe`` fallback on Windows) so that the LLM always gets a familiar
shell environment.

Safety note: LOCA runs in ``full_auto`` mode — no approval prompts.
The caller accepts responsibility for commands that modify the filesystem
or run outside the working directory.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from loca.tools.base import BaseTool, resolve_path


def _shell_prefix() -> list[str]:
    """Return the shell invocation prefix for the current platform.

    Lookup order:
    1. ``$SHELL`` environment variable (set by most Unix/WSL/Git-Bash shells).
    2. ``cmd.exe /c`` on Windows when ``$SHELL`` is absent.
    3. ``/bin/bash -c`` as a final fallback.

    Returns:
        A two-element list ``[shell_executable, flag]`` ready to be prepended
        to the command string in a ``subprocess`` call.
    """
    shell = os.environ.get("SHELL")
    if shell:
        return [shell, "-c"]
    if sys.platform == "win32":
        return ["cmd.exe", "/c"]
    return ["/bin/bash", "-c"]


class ShellExecTool(BaseTool):
    """Execute a shell command and return its output.

    When only one stream (stdout or stderr) has content it is returned as-is.
    When both streams have content they are labeled::

        [stdout]
        <stdout content>

        [stderr]
        <stderr content>

    Commands are run inside the configured working directory via the user's
    shell (``$SHELL``).  A hard timeout kills the process and returns an error
    string.  Output is capped at ``max_output_bytes`` with a ``[TRUNCATED]``
    suffix.  Non-zero exit codes are appended as ``[Exit code: N]``.

    Args:
        working_dir:      Absolute directory the command runs in.
        timeout_seconds:  Seconds before the subprocess is forcibly killed.
        max_output_bytes: Maximum bytes of combined output to return.
    """

    def __init__(
        self,
        working_dir: str,
        timeout_seconds: int = 30,
        max_output_bytes: int = 131_072,
    ) -> None:
        self._working_dir = working_dir
        self._timeout = timeout_seconds
        self._max_bytes = max_output_bytes

    @property
    def name(self) -> str:
        return "shell_exec"

    def schema(self) -> dict:
        return {
            "name": "shell_exec",
            "description": (
                "Execute a shell command and return its output. "
                "If both stdout and stderr are non-empty they are labeled with "
                "[stdout] and [stderr] headers. "
                "Non-zero exit codes are reported as '[Exit code: N]'. "
                "Commands run in the project working directory by default."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "Shell command to execute.",
                    },
                },
                "required": ["command"],
            },
        }

    def run(self, input: dict) -> str:
        """Execute a shell command and return its output.

        Args:
            input: ``{"command": str}``.

        Returns:
            stdout/stderr output (labeled separately when both are non-empty),
            capped at ``max_output_bytes``.
            Errors (timeout, missing shell) are returned as error strings.
            Non-zero exit codes are appended as ``[Exit code: N]``.
        """
        command: str = input["command"]
        cwd = Path(self._working_dir)

        if not cwd.exists():
            return f"Error: Working directory not found: {cwd}"

        prefix = _shell_prefix()

        try:
            proc = subprocess.run(
                prefix + [command],
                capture_output=True,
                cwd=str(cwd),
                timeout=self._timeout,
                encoding="utf-8",
                errors="replace",
            )
        except subprocess.TimeoutExpired:
            return (
                f"Error: Command timed out after {self._timeout}s. "
                f"Command: {command}"
            )
        except FileNotFoundError as exc:
            return f"Error: Shell executable not found: {exc}"
        except OSError as exc:
            return f"Error executing command: {exc}"

        # Label stdout/stderr when both are present; omit labels when only one stream has content
        stdout = proc.stdout or ""
        stderr = proc.stderr or ""
        if stdout and stderr:
            output = f"[stdout]\n{stdout}\n[stderr]\n{stderr}"
        else:
            output = stdout or stderr

        # Cap output
        encoded = output.encode("utf-8", errors="replace")
        if len(encoded) > self._max_bytes:
            output = (
                encoded[: self._max_bytes].decode("utf-8", errors="replace")
                + "\n[TRUNCATED]"
            )

        # Append non-zero exit code
        if proc.returncode != 0:
            suffix = f"[Exit code: {proc.returncode}]"
            output = (output.rstrip("\n") + "\n" + suffix) if output else suffix

        return output if output else "(no output)"
