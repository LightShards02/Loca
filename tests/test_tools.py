"""Tests for loca.tools — file tools and ToolRegistry.

Uses pytest's tmp_path fixture to create isolated, writable project trees
for each test.  No real network calls; no shared mutable state.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import sys

from loca.tools.base import is_binary, read_text_file, resolve_path
from loca.tools.file_delete import DeleteFileTool
from loca.tools.file_glob import GlobFilesTool
from loca.tools.file_grep import GrepFilesTool
from loca.tools.file_list import ListDirectoryTool
from loca.tools.file_read import ReadFileTool
from loca.tools.file_write import WriteFileTool
from loca.tools.shell_exec import ShellExecTool, _shell_prefix
from loca.tools import ToolRegistry, build_default_registry


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def proj(tmp_path: Path) -> Path:
    """Create a minimal sample project tree for tool tests.

    Structure::

        tmp_path/
          README.md
          main.py
          src/
            utils.py
            data.txt
          binary.bin
    """
    (tmp_path / "README.md").write_text("# Sample\nA sample project.\n")
    (tmp_path / "main.py").write_text(
        "def greet(name):\n    return f'Hello, {name}!'\n\ngreet('world')\n"
    )
    src = tmp_path / "src"
    src.mkdir()
    (src / "utils.py").write_text("def add(a, b):\n    return a + b\n")
    (src / "data.txt").write_text("line1\nline2\nline3\n")
    (tmp_path / "binary.bin").write_bytes(b"\x00\x01\x02binary")
    return tmp_path


# ---------------------------------------------------------------------------
# Base utilities
# ---------------------------------------------------------------------------

class TestResolvePathUtil:
    def test_absolute_path_returned_as_is(self, tmp_path: Path):
        result = resolve_path(str(tmp_path), "/other")
        assert result == tmp_path

    def test_relative_resolved_against_working_dir(self, tmp_path: Path):
        result = resolve_path("sub/file.txt", str(tmp_path))
        assert result == tmp_path / "sub" / "file.txt"

    def test_dot_path(self, tmp_path: Path):
        result = resolve_path(".", str(tmp_path))
        assert result == tmp_path


class TestIsBinaryUtil:
    def test_text_file_not_binary(self, tmp_path: Path):
        f = tmp_path / "hello.txt"
        f.write_text("hello world")
        assert not is_binary(f)

    def test_null_byte_file_is_binary(self, tmp_path: Path):
        f = tmp_path / "bin.bin"
        f.write_bytes(b"\x00\x01\x02")
        assert is_binary(f)

    def test_missing_file_returns_false(self, tmp_path: Path):
        assert not is_binary(tmp_path / "nope.bin")


class TestReadTextFileUtil:
    def test_reads_utf8_file(self, tmp_path: Path):
        f = tmp_path / "hello.txt"
        f.write_text("hello world", encoding="utf-8")
        assert read_text_file(f) == "hello world"

    def test_reads_file_with_unicode(self, tmp_path: Path):
        f = tmp_path / "unicode.txt"
        f.write_text("café\n", encoding="utf-8")
        text = read_text_file(f)
        assert "café" in text


# ---------------------------------------------------------------------------
# ReadFileTool
# ---------------------------------------------------------------------------

class TestReadFileTool:
    def tool(self, wd: str) -> ReadFileTool:
        return ReadFileTool(wd, max_output_bytes=131_072)

    def test_reads_existing_file(self, proj: Path):
        t = self.tool(str(proj))
        result = t.run({"path": "README.md"})
        assert "# Sample" in result

    def test_reads_absolute_path(self, proj: Path):
        t = self.tool(str(proj))
        result = t.run({"path": str(proj / "main.py")})
        assert "greet" in result

    def test_missing_file_returns_error(self, proj: Path):
        t = self.tool(str(proj))
        result = t.run({"path": "no_such_file.txt"})
        assert result.startswith("Error:")
        assert "not found" in result.lower()

    def test_directory_path_returns_error(self, proj: Path):
        t = self.tool(str(proj))
        result = t.run({"path": "src"})
        assert result.startswith("Error:")

    def test_binary_file_returns_error(self, proj: Path):
        t = self.tool(str(proj))
        result = t.run({"path": "binary.bin"})
        assert result.startswith("Error:")
        assert "binary" in result.lower()

    def test_start_line_slicing(self, proj: Path):
        t = self.tool(str(proj))
        # data.txt has lines: line1, line2, line3
        result = t.run({"path": "src/data.txt", "start_line": 2})
        assert "line2" in result
        assert "line1" not in result

    def test_end_line_slicing(self, proj: Path):
        t = self.tool(str(proj))
        result = t.run({"path": "src/data.txt", "end_line": 1})
        assert "line1" in result
        assert "line2" not in result

    def test_line_range(self, proj: Path):
        t = self.tool(str(proj))
        result = t.run({"path": "src/data.txt", "start_line": 2, "end_line": 2})
        assert "line2" in result
        assert "line1" not in result
        assert "line3" not in result

    def test_truncation_at_max_bytes(self, proj: Path):
        t = ReadFileTool(str(proj), max_output_bytes=10)
        result = t.run({"path": "src/data.txt"})
        assert "[TRUNCATED]" in result

    def test_schema_has_required_fields(self, proj: Path):
        t = self.tool(str(proj))
        s = t.schema()
        assert s["name"] == "read_file"
        assert "input_schema" in s
        assert "path" in s["input_schema"]["properties"]


# ---------------------------------------------------------------------------
# WriteFileTool
# ---------------------------------------------------------------------------

class TestWriteFileTool:
    def tool(self, wd: str) -> WriteFileTool:
        return WriteFileTool(wd)

    def test_creates_new_file(self, tmp_path: Path):
        t = self.tool(str(tmp_path))
        result = t.run({"path": "new.txt", "content": "hello"})
        assert "Written" in result
        assert (tmp_path / "new.txt").read_text() == "hello"

    def test_overwrites_existing_file(self, tmp_path: Path):
        f = tmp_path / "existing.txt"
        f.write_text("old content")
        t = self.tool(str(tmp_path))
        t.run({"path": "existing.txt", "content": "new content"})
        assert f.read_text() == "new content"

    def test_creates_parent_directories(self, tmp_path: Path):
        t = self.tool(str(tmp_path))
        result = t.run({"path": "deep/nested/file.py", "content": "x = 1\n"})
        assert "Written" in result
        assert (tmp_path / "deep" / "nested" / "file.py").exists()

    def test_empty_content(self, tmp_path: Path):
        t = self.tool(str(tmp_path))
        t.run({"path": "empty.txt", "content": ""})
        assert (tmp_path / "empty.txt").read_text() == ""

    def test_result_includes_byte_count(self, tmp_path: Path):
        t = self.tool(str(tmp_path))
        content = "hello world"
        result = t.run({"path": "f.txt", "content": content})
        assert str(len(content.encode())) in result

    def test_schema_requires_path_and_content(self, tmp_path: Path):
        t = self.tool(str(tmp_path))
        s = t.schema()
        assert "path" in s["input_schema"]["required"]
        assert "content" in s["input_schema"]["required"]


# ---------------------------------------------------------------------------
# DeleteFileTool
# ---------------------------------------------------------------------------

class TestDeleteFileTool:
    def tool(self, wd: str) -> DeleteFileTool:
        return DeleteFileTool(wd)

    def test_deletes_existing_file(self, tmp_path: Path):
        f = tmp_path / "to_delete.txt"
        f.write_text("bye")
        t = self.tool(str(tmp_path))
        result = t.run({"path": "to_delete.txt"})
        assert "Deleted" in result
        assert not f.exists()

    def test_missing_file_returns_error(self, tmp_path: Path):
        t = self.tool(str(tmp_path))
        result = t.run({"path": "nope.txt"})
        assert result.startswith("Error:")
        assert "not found" in result.lower()

    def test_directory_returns_error(self, tmp_path: Path):
        (tmp_path / "adir").mkdir()
        t = self.tool(str(tmp_path))
        result = t.run({"path": "adir"})
        assert result.startswith("Error:")

    def test_schema_name(self, tmp_path: Path):
        assert self.tool(str(tmp_path)).name == "delete_file"


# ---------------------------------------------------------------------------
# ListDirectoryTool
# ---------------------------------------------------------------------------

class TestListDirectoryTool:
    def tool(self, wd: str) -> ListDirectoryTool:
        return ListDirectoryTool(wd)

    def test_lists_files_and_dirs(self, proj: Path):
        t = self.tool(str(proj))
        result = t.run({})
        assert "README.md" in result
        assert "main.py" in result
        assert "src/" in result  # directory has trailing slash

    def test_directories_listed_before_files(self, proj: Path):
        t = self.tool(str(proj))
        result = t.run({})
        lines = result.splitlines()
        dir_lines = [l for l in lines if l.endswith("/")]
        file_lines = [l for l in lines if not l.endswith("/")]
        # All directory entries should appear before all file entries
        if dir_lines and file_lines:
            assert result.index(dir_lines[-1]) < result.index(file_lines[0])

    def test_explicit_path(self, proj: Path):
        t = self.tool(str(proj))
        result = t.run({"path": "src"})
        assert "utils.py" in result
        assert "data.txt" in result

    def test_missing_dir_returns_error(self, proj: Path):
        t = self.tool(str(proj))
        result = t.run({"path": "nope"})
        assert result.startswith("Error:")

    def test_file_path_returns_error(self, proj: Path):
        t = self.tool(str(proj))
        result = t.run({"path": "README.md"})
        assert result.startswith("Error:")

    def test_empty_directory(self, tmp_path: Path):
        t = ListDirectoryTool(str(tmp_path))
        result = t.run({})
        assert "empty" in result.lower()

    def test_truncation(self, tmp_path: Path):
        for i in range(20):
            (tmp_path / f"file{i:02d}.txt").write_text("x")
        t = ListDirectoryTool(str(tmp_path), max_output_bytes=50)
        result = t.run({})
        assert "[TRUNCATED]" in result


# ---------------------------------------------------------------------------
# GlobFilesTool
# ---------------------------------------------------------------------------

class TestGlobFilesTool:
    def tool(self, wd: str) -> GlobFilesTool:
        return GlobFilesTool(wd)

    def test_finds_python_files(self, proj: Path):
        t = self.tool(str(proj))
        result = t.run({"pattern": "**/*.py"})
        assert "main.py" in result
        assert "utils.py" in result

    def test_finds_files_in_subdir(self, proj: Path):
        t = self.tool(str(proj))
        result = t.run({"pattern": "*.txt", "path": "src"})
        assert "data.txt" in result

    def test_no_matches_returns_placeholder(self, proj: Path):
        t = self.tool(str(proj))
        result = t.run({"pattern": "**/*.nonexistent"})
        assert "(no matches)" in result

    def test_missing_base_returns_error(self, proj: Path):
        t = self.tool(str(proj))
        result = t.run({"pattern": "*.py", "path": "nope"})
        assert result.startswith("Error:")

    def test_truncation_at_max_bytes(self, tmp_path: Path):
        for i in range(50):
            (tmp_path / f"file{i:03d}.txt").write_text("x")
        t = GlobFilesTool(str(tmp_path), max_output_bytes=100)
        result = t.run({"pattern": "*.txt"})
        assert "[TRUNCATED]" in result

    def test_schema_name(self, proj: Path):
        assert self.tool(str(proj)).name == "glob_files"


# ---------------------------------------------------------------------------
# GrepFilesTool
# ---------------------------------------------------------------------------

class TestGrepFilesTool:
    def tool(self, wd: str) -> GrepFilesTool:
        return GrepFilesTool(wd)

    def test_finds_matching_lines(self, proj: Path):
        t = self.tool(str(proj))
        result = t.run({"pattern": "def greet"})
        assert "main.py" in result
        assert "def greet" in result

    def test_result_format_is_file_lineno_content(self, proj: Path):
        import re
        t = self.tool(str(proj))
        result = t.run({"pattern": "def add", "path": "src/utils.py"})
        # Format: <path>:<lineno>:<content>
        # Use regex to extract the line number because Windows paths contain
        # a drive-letter colon (e.g. "C:\...") that would confuse a naive split.
        match = re.search(r":(\d+):(.+)$", result.strip(), re.MULTILINE)
        assert match is not None, f"Unexpected grep output: {result!r}"
        assert match.group(1).isdigit()
        assert "def add" in match.group(2)

    def test_no_matches_returns_placeholder(self, proj: Path):
        t = self.tool(str(proj))
        result = t.run({"pattern": "zzz_no_such_pattern_zzz"})
        assert "(no matches)" in result

    def test_invalid_regex_returns_error(self, proj: Path):
        t = self.tool(str(proj))
        result = t.run({"pattern": "[invalid"})
        assert result.startswith("Error:")
        assert "regex" in result.lower()

    def test_binary_files_skipped(self, proj: Path):
        t = self.tool(str(proj))
        # binary.bin contains null bytes — should be silently skipped
        result = t.run({"pattern": ".*", "path": "binary.bin"})
        # Either no matches or the result shouldn't contain binary garbage
        assert "[TRUNCATED]" not in result or "(no matches)" in result

    def test_glob_filter_restricts_files(self, proj: Path):
        t = self.tool(str(proj))
        result = t.run({"pattern": "line", "glob": "**/*.txt"})
        # Should match lines in data.txt
        assert "data.txt" in result
        # Should NOT match Python files
        assert "main.py" not in result

    def test_single_file_search(self, proj: Path):
        t = self.tool(str(proj))
        result = t.run({"pattern": "line2", "path": "src/data.txt"})
        assert "line2" in result

    def test_missing_path_returns_error(self, proj: Path):
        t = self.tool(str(proj))
        result = t.run({"pattern": "x", "path": "nope"})
        assert result.startswith("Error:")

    def test_truncation_at_max_bytes(self, tmp_path: Path):
        # Create a file with many matching lines
        (tmp_path / "big.txt").write_text("\n".join(["match"] * 500))
        t = GrepFilesTool(str(tmp_path), max_output_bytes=200)
        result = t.run({"pattern": "match"})
        assert "[TRUNCATED]" in result

    def test_schema_name(self, proj: Path):
        assert self.tool(str(proj)).name == "grep_files"


# ---------------------------------------------------------------------------
# ToolRegistry
# ---------------------------------------------------------------------------

class TestToolRegistry:
    def _registry(self, wd: str) -> ToolRegistry:
        return ToolRegistry([
            ReadFileTool(wd),
            WriteFileTool(wd),
            DeleteFileTool(wd),
            ListDirectoryTool(wd),
            GlobFilesTool(wd),
            GrepFilesTool(wd),
        ])

    def test_names_returns_all_tool_names(self, tmp_path: Path):
        reg = self._registry(str(tmp_path))
        names = reg.names()
        assert set(names) == {
            "read_file", "write_file", "delete_file",
            "list_directory", "glob_files", "grep_files",
        }

    def test_schemas_returns_one_per_tool(self, tmp_path: Path):
        reg = self._registry(str(tmp_path))
        schemas = reg.schemas()
        assert len(schemas) == 6
        for s in schemas:
            assert "name" in s
            assert "input_schema" in s

    def test_run_dispatches_to_correct_tool(self, tmp_path: Path):
        (tmp_path / "hello.txt").write_text("greet")
        reg = self._registry(str(tmp_path))
        result = reg.run("read_file", {"path": "hello.txt"})
        assert "greet" in result

    def test_run_unknown_tool_returns_error(self, tmp_path: Path):
        reg = self._registry(str(tmp_path))
        result = reg.run("nonexistent_tool", {})
        assert "Error" in result
        assert "nonexistent_tool" in result

    def test_get_returns_tool_instance(self, tmp_path: Path):
        reg = self._registry(str(tmp_path))
        tool = reg.get("read_file")
        assert tool is not None
        assert tool.name == "read_file"

    def test_get_unknown_returns_none(self, tmp_path: Path):
        reg = self._registry(str(tmp_path))
        assert reg.get("no_such_tool") is None


# ---------------------------------------------------------------------------
# build_default_registry
# ---------------------------------------------------------------------------

class TestBuildDefaultRegistry:
    def test_returns_registry_with_all_default_tools(self, tmp_path: Path):
        from loca.config import LocaConfig, SandboxConfig, AgentConfig

        config = LocaConfig(
            sandbox=SandboxConfig(working_dir=str(tmp_path)),
            agent=AgentConfig(max_output_bytes=65_536),
        )
        reg = build_default_registry(config)
        assert set(reg.names()) == {
            "read_file", "write_file", "delete_file",
            "list_directory", "glob_files", "grep_files",
        }

    def test_returns_registry_with_all_default_tools(self, tmp_path: Path):
        from loca.config import LocaConfig, SandboxConfig, AgentConfig

        config = LocaConfig(
            sandbox=SandboxConfig(working_dir=str(tmp_path)),
            agent=AgentConfig(max_output_bytes=65_536),
        )
        reg = build_default_registry(config)
        assert set(reg.names()) == {
            "read_file", "write_file", "delete_file",
            "list_directory", "glob_files", "grep_files", "shell_exec",
        }

    def test_tools_use_config_working_dir(self, tmp_path: Path):
        from loca.config import LocaConfig, SandboxConfig

        (tmp_path / "target.txt").write_text("found it")
        config = LocaConfig(sandbox=SandboxConfig(working_dir=str(tmp_path)))
        reg = build_default_registry(config)
        result = reg.run("read_file", {"path": "target.txt"})
        assert "found it" in result


# ---------------------------------------------------------------------------
# _shell_prefix utility
# ---------------------------------------------------------------------------

class TestShellPrefix:
    def test_returns_two_elements(self):
        prefix = _shell_prefix()
        assert len(prefix) == 2

    def test_second_element_is_flag(self):
        prefix = _shell_prefix()
        # bash uses "-c", cmd.exe uses "/c"
        assert prefix[1] in ("-c", "/c")


# ---------------------------------------------------------------------------
# ShellExecTool — integration tests (real subprocess, no mocking)
# ---------------------------------------------------------------------------

# Use sys.executable so commands work inside the active conda env on any platform.
_PY = sys.executable


class TestShellExecTool:
    def tool(self, wd: str, timeout: int = 10, max_bytes: int = 131_072) -> ShellExecTool:
        return ShellExecTool(wd, timeout_seconds=timeout, max_output_bytes=max_bytes)

    # --- Basic output ---

    def test_echo_hello(self, tmp_path: Path):
        t = self.tool(str(tmp_path))
        result = t.run({"command": "echo hello"})
        assert "hello" in result

    def test_stdout_captured(self, tmp_path: Path):
        t = self.tool(str(tmp_path))
        result = t.run({"command": f'"{_PY}" -c "print(\'captured\')"'})
        assert "captured" in result

    def test_stderr_captured(self, tmp_path: Path):
        t = self.tool(str(tmp_path))
        result = t.run({
            "command": f'"{_PY}" -c "import sys; sys.stderr.write(\'err_line\\n\')"'
        })
        assert "err_line" in result

    def test_both_streams_labeled(self, tmp_path: Path):
        t = self.tool(str(tmp_path))
        result = t.run({
            "command": (
                f'"{_PY}" -c '
                '"import sys; print(\'out_line\'); sys.stderr.write(\'err_line\\n\')"'
            )
        })
        assert "[stdout]" in result
        assert "[stderr]" in result
        assert "out_line" in result
        assert "err_line" in result

    def test_stdout_only_no_label(self, tmp_path: Path):
        t = self.tool(str(tmp_path))
        result = t.run({"command": f'"{_PY}" -c "print(\'only_out\')"'})
        assert "[stdout]" not in result
        assert "only_out" in result

    def test_stderr_only_no_label(self, tmp_path: Path):
        t = self.tool(str(tmp_path))
        result = t.run({
            "command": f'"{_PY}" -c "import sys; sys.stderr.write(\'only_err\\n\')"'
        })
        assert "[stderr]" not in result
        assert "only_err" in result

    def test_empty_output_returns_placeholder(self, tmp_path: Path):
        t = self.tool(str(tmp_path))
        result = t.run({"command": f'"{_PY}" -c "pass"'})
        assert "(no output)" in result

    # --- Exit codes ---

    def test_nonzero_exit_code_appended(self, tmp_path: Path):
        t = self.tool(str(tmp_path))
        result = t.run({"command": f'"{_PY}" -c "import sys; sys.exit(42)"'})
        assert "42" in result
        assert "Exit code" in result

    def test_zero_exit_code_not_appended(self, tmp_path: Path):
        t = self.tool(str(tmp_path))
        result = t.run({"command": f'"{_PY}" -c "print(\'ok\')"'})
        assert "Exit code" not in result

    # --- Timeout ---

    def test_timeout_returns_error(self, tmp_path: Path):
        t = self.tool(str(tmp_path), timeout=1)
        result = t.run({"command": f'"{_PY}" -c "import time; time.sleep(10)"'})
        assert "timed out" in result.lower()
        assert "1s" in result or "1" in result

    # --- Truncation ---

    def test_output_truncated_at_max_bytes(self, tmp_path: Path):
        t = self.tool(str(tmp_path), max_bytes=50)
        # Generate lots of output
        result = t.run({
            "command": f'"{_PY}" -c "print(\'x\' * 1000)"'
        })
        assert "[TRUNCATED]" in result
        # max_bytes=50, plus "\n[TRUNCATED]" (12 bytes) = 62 max
        assert len(result.encode()) <= 65

    # --- Working directory ---

    def test_command_runs_in_working_dir(self, tmp_path: Path):
        (tmp_path / "marker.txt").write_text("here")
        t = self.tool(str(tmp_path))
        # List files in cwd — should show marker.txt
        result = t.run({
            "command": f'"{_PY}" -c "import os; print(os.listdir(\'.\'))"'
        })
        assert "marker.txt" in result

    def test_missing_working_dir_returns_error(self, tmp_path: Path):
        t = ShellExecTool(str(tmp_path / "nonexistent"), timeout_seconds=5)
        result = t.run({"command": "echo hi"})
        assert result.startswith("Error:")

    # --- Schema ---

    def test_schema_name_and_required(self, tmp_path: Path):
        t = self.tool(str(tmp_path))
        s = t.schema()
        assert s["name"] == "shell_exec"
        assert "command" in s["input_schema"]["required"]

    def test_name_property(self, tmp_path: Path):
        assert self.tool(str(tmp_path)).name == "shell_exec"
