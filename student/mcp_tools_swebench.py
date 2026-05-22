"""MCP server for SWE-bench mandatory tools via docker exec or local filesystem."""

from __future__ import annotations

import os
import shlex
import subprocess
from pathlib import Path

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("swebench-tools")

CONTAINER_ID = os.getenv("CONTAINER_ID", "")
EVAL_SCRIPT = os.getenv("EVAL_SCRIPT", "")
USE_DOCKER = bool(CONTAINER_ID)


def _get_testbed_path() -> str:
    """Get TESTBED_PATH, resolved to absolute path dynamically."""
    raw = os.getenv("TESTBED_PATH", "/testbed")
    return str(Path(raw).resolve())


def _docker_exec(
    command: str,
    workdir: str = "",
) -> subprocess.CompletedProcess[str]:
    """Execute a shell command inside the SWE-bench Docker container.

    Args:
        command: Command string executed via `sh -lc` inside the container.
        workdir: Working directory used by `docker exec -w`.

    Returns:
        A `subprocess.CompletedProcess` carrying stdout/stderr/exit code.
    """
    if not CONTAINER_ID:
        raise RuntimeError("CONTAINER_ID env var is required for Docker mode")
    if not workdir:
        workdir = _get_testbed_path()
    full = [
        "docker",
        "exec",
        "-w",
        workdir,
        CONTAINER_ID,
        "sh",
        "-lc",
        command,
    ]
    return subprocess.run(full, capture_output=True, text=True, check=False)


def _local_exec(
    command: str,
    workdir: str = "",
) -> subprocess.CompletedProcess[str]:
    """Execute a shell command locally (non-Docker mode).

    Args:
        command: Command string executed via `sh -c`.
        workdir: Working directory.

    Returns:
        A `subprocess.CompletedProcess` carrying stdout/stderr/exit code.
    """
    if not workdir:
        workdir = _get_testbed_path()
    # Resolve workdir in case it references /testbed
    resolved_workdir = _resolve_path(workdir)
    # Ensure the directory exists before trying to use it as cwd
    workdir_path = Path(resolved_workdir)
    if not workdir_path.exists():
        return subprocess.CompletedProcess(
            args=["sh", "-c", command],
            returncode=2,
            stdout="",
            stderr=f"[Errno 2] No such file or directory: '{resolved_workdir}'",
        )
    return subprocess.run(
        ["sh", "-c", command],
        capture_output=True,
        text=True,
        cwd=resolved_workdir,
        check=False,
    )


def _exec(
    command: str,
    workdir: str = "",
) -> subprocess.CompletedProcess[str]:
    """Execute command via Docker or local shell depending on CONTAINER_ID."""
    if not workdir:
        workdir = _get_testbed_path()
    if USE_DOCKER:
        return _docker_exec(command, workdir)
    else:
        return _local_exec(command, workdir)


def _resolve_path(path: str) -> str:
    """Resolve a path, translating /testbed to TESTBED_PATH if needed in local mode."""
    if USE_DOCKER:
        return path
    # In local mode, translate /testbed to TESTBED_PATH if /testbed doesn't exist
    if path.startswith("/testbed") and not Path("/testbed").exists():
        testbed = _get_testbed_path()
        return path.replace("/testbed", testbed, 1)
    return path


def _fmt_result(proc: subprocess.CompletedProcess[str]) -> str:
    """Normalize command results into a stable text envelope for the agent."""
    out = proc.stdout.strip()
    err = proc.stderr.strip()
    return (
        f"exit_code={proc.returncode}\n"
        f"stdout:\n{out}\n\n"
        f"stderr:\n{err}"
    )


@mcp.tool()
def read_file(filepath: str, start_line: int = 1, end_line: int = 0) -> str:
    """Read a bounded file range with line numbers."""
    filepath = _resolve_path(filepath)
    safe_path = shlex.quote(filepath)
    start = max(1, int(start_line or 1))
    requested_end = int(end_line or 0)
    was_limited = False

    if requested_end <= 0:
        end = start + 119
        was_limited = True
    else:
        end = requested_end
        if end < start:
            end = start
        if end - start + 1 > 200:
            end = start + 199
            was_limited = True

    cmd = (
        "awk 'NR>="
        f"{start}"
        "&& NR<="
        f"{end}"
        "{printf \"%4d: %s\\n\", NR, $0}' "
        f"{safe_path}"
    )
    proc = _exec(cmd)
    result = _fmt_result(proc)
    if was_limited:
        note = (
            f"[READ_FILE_LIMITED] Returned lines {start}-{end} only. "
            "Use start_line/end_line to read another range."
        )
        result = result.replace("stdout:\n", f"stdout:\n{note}\n", 1)
    return result


@mcp.tool()
def edit_file(filepath: str, old_str: str, new_str: str) -> str:
    """Replace exact string in file. Returns confirmation or error."""
    filepath = _resolve_path(filepath)
    py = (
        "import pathlib; "
        f"p=pathlib.Path({filepath!r}); "
        "t=p.read_text(encoding='utf-8'); "
        f"old={old_str!r}; new={new_str!r}; "
        "count=t.count(old); "
        "assert count==1, f'expected exactly one match, got {count}'; "
        "p.write_text(t.replace(old,new,1), encoding='utf-8'); "
        "print('OK')"
    )
    cmd = f"python -c {shlex.quote(py)}"
    proc = _exec(cmd)
    return _fmt_result(proc)


@mcp.tool()
def list_files(directory: str, pattern: str = "*") -> str:
    """List files matching pattern. Returns newline-separated paths."""
    directory = _resolve_path(directory)
    cmd = (
        f"find {shlex.quote(directory)} -type f -name {shlex.quote(pattern)} "
        "| sort"
    )
    proc = _exec(cmd)
    return _fmt_result(proc)


@mcp.tool()
def search_code(pattern: str, file_pattern: str = "*.py") -> str:
    """Grep-like search. Format: '/abs/path.py:LINE content'."""
    testbed = _get_testbed_path()
    cmd = (
        "find "
        f"{shlex.quote(testbed)} "
        "-type f -name "
        f"{shlex.quote(file_pattern)} "
        "-print0 | xargs -0 grep -nH "
        f"{shlex.quote(pattern)}"
    )
    proc = _exec(cmd)
    formatted = _fmt_result(proc)
    if proc.returncode != 0:
        # Provide a clearer hint when grep/find fails (exit codes like 123)
        hint = (
            f"\n[SEARCH_ERROR] pattern={pattern!r} file_pattern={file_pattern!r} "
            f"exit_code={proc.returncode}. Check that the file_pattern "
            "matches files under the testbed and try list_files() or "
            "read_file() to inspect paths."
        )
        return formatted + hint
    return formatted


@mcp.tool()
def search_function_or_class_definition_in_code(name: str) -> str:
    """Find def/class definition. Same format as search_code."""
    testbed = _get_testbed_path()
    pattern = f"^(def|class)\\s+{name}\\b"
    cmd = (
        "find "
        f"{shlex.quote(testbed)} "
        "-type f -name '*.py' -print0 | "
        "xargs -0 grep -nH -E "
        f"{shlex.quote(pattern)}"
    )
    proc = _exec(cmd)
    return _fmt_result(proc)


@mcp.tool()
def find_references(name: str, filepath: str = "", line: int = 0) -> str:
    """Find all usages of a symbol. Same format as search_code."""
    testbed = _get_testbed_path()
    _ = (filepath, line)
    cmd = (
        "find "
        f"{shlex.quote(testbed)} "
        "-type f -name '*.py' -print0 | "
        "xargs -0 grep -nH "
        f"{shlex.quote(name)}"
    )
    proc = _exec(cmd)
    return _fmt_result(proc)


@mcp.tool()
def run_tests() -> str:
    """Execute the eval script. Returns stdout+stderr+exit_code."""
    if not EVAL_SCRIPT:
        return (
            "exit_code=1\nstdout:\n\n\nstderr:\n"
            "EVAL_SCRIPT env var is empty"
        )
    script = shlex.quote(EVAL_SCRIPT)
    cmd = (
        f"printf %s {script} > /tmp/agent_eval.sh && bash /tmp/agent_eval.sh"
    )
    proc = _exec(cmd, workdir=_get_testbed_path())
    return _fmt_result(proc)


@mcp.tool()
def get_patch() -> str:
    """Return 'git -c core.fileMode=false diff' output."""
    proc = _exec(
        "git -c core.fileMode=false diff",
        workdir=_get_testbed_path(),
    )
    if proc.returncode == 0:
        return proc.stdout.strip()
    return _fmt_result(proc)


@mcp.tool()
def submit_patch() -> str:
    """Return the final git patch for SWE-bench submission."""
    return get_patch()


@mcp.tool()
def get_changed_files() -> str:
    """Return a newline-separated list of files changed in the working tree.

    Uses `git diff --name-only` to list files that would be included in the
    patch. This is convenient for finalization checks.
    """
    proc = _exec("git diff --name-only", workdir=_get_testbed_path())
    return _fmt_result(proc)


@mcp.tool()
def run_command(command: str, workdir: str = "/testbed") -> str:
    """Run shell command. Returns stdout, stderr, exit_code."""
    workdir = _resolve_path(workdir)
    proc = _exec(command, workdir=workdir)
    return _fmt_result(proc)


if __name__ == "__main__":
    mcp.run()
