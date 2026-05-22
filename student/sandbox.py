"""Secure sandbox execution layer with MCP tool integration."""

from __future__ import annotations

import argparse
import builtins
import ctypes
import io
import json
import os
import resource
import sys
import threading
import traceback
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from student.mcp_client import MCPClientWrapper
from student.code_extractor import NO_VALID_CODE_BLOCK_FOUND
from student.models import SandboxConfig


class _FinalAnswerSignal(Exception):
    """Signal exception used to exit execution when final_answer is called."""

    def __init__(self, answer: str) -> None:
        super().__init__("final answer captured")
        self.answer = answer


class _ExecutionTimeout(Exception):
    """Raised inside worker thread to stop timed-out execution."""


@dataclass
class ExecutionResult:
    """Result payload for one sandbox execution."""

    stdout: str
    stderr: str
    error: str
    timed_out: bool
    final_answer: Optional[str]


class Sandbox:
    """Secure execution sandbox for LLM-generated Python code."""

    def __init__(
        self,
        config: SandboxConfig,
        mcp_client: Optional[MCPClientWrapper] = None,
    ) -> None:
        """Create a sandbox instance.

        Args:
            config: Security and resource limits for code execution.
            mcp_client: Optional MCP client used to expose tool wrappers.
        """
        self.config = config
        self.mcp_client = mcp_client
        self.tool_wrappers: Dict[str, Callable[..., str]] = {}
        self.sandbox_manual: str = ""
        self._answer: Optional[str] = None

    def connect_mcp(self) -> None:
        """Connect MCP client, discover tools, and build wrappers/manual."""
        if self.mcp_client is None:
            self.tool_wrappers = {}
            self.sandbox_manual = "No MCP server; only final_answer()."
            return

        self.mcp_client._run_sync(self.mcp_client.connect())
        self.tool_wrappers = self.mcp_client.create_tool_wrappers()
        self.sandbox_manual = self.mcp_client.generate_sandbox_manual()

    def disconnect_mcp(self) -> None:
        """Disconnect MCP client if connected."""
        if self.mcp_client is not None:
            self.mcp_client._run_sync(self.mcp_client.disconnect())

    def _is_import_allowed(self, module_name: str) -> bool:
        """Check whether a module is authorized by the import allowlist."""
        for allowed in self.config.authorized_imports:
            if allowed.endswith(".*"):
                prefix = allowed[:-2]
                if module_name == prefix or module_name.startswith(
                    prefix + "."
                ):
                    return True
            elif module_name == allowed:
                return True
        return False

    def _safe_import(
        self,
        name: str,
        globals_: Optional[Dict[str, Any]] = None,
        locals_: Optional[Dict[str, Any]] = None,
        fromlist: tuple[Any, ...] = (),
        level: int = 0,
    ) -> Any:
        """Sandbox-aware import replacement enforcing the import allowlist."""
        if not isinstance(name, str) or not name.strip():
            raise ImportError("[IMPORT BLOCKED] invalid module name")

        # Relative imports are harder to reason about safely in this sandbox.
        if level and level > 0:
            raise ImportError(
                "[IMPORT BLOCKED] relative imports are not allowed"
            )

        normalized_name = name.strip()
        root = normalized_name.split(".")[0]
        if not self._is_import_allowed(
            normalized_name
        ) and not self._is_import_allowed(root):
            raise ImportError(
                f"[IMPORT BLOCKED] module '{normalized_name}' is not in the "
                "authorized imports list"
            )
        return builtins.__import__(
            normalized_name,
            globals_,
            locals_,
            fromlist,
            level,
        )

    def _safe_open(
        self,
        file: str,
        mode: str = "r",
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        """Sandbox-aware `open` replacement enforcing path restrictions."""
        if not isinstance(file, (str, os.PathLike)):
            raise PermissionError(
                "[PATH RESTRICTED] only filesystem paths are allowed"
            )

        candidate = Path(file).expanduser()
        resolved = candidate.resolve(strict=False)

        allowed = False
        for base in self.config.allowed_directories:
            base_resolved = Path(base).expanduser().resolve(strict=False)
            try:
                common = os.path.commonpath(
                    [str(resolved), str(base_resolved)]
                )
            except ValueError:
                continue
            if common == str(base_resolved):
                allowed = True
                break

        if not allowed:
            raise PermissionError(
                f"[PATH RESTRICTED] access to '{resolved}' is not allowed"
            )
        return builtins.open(str(resolved), mode, *args, **kwargs)

    def _interrupt_thread(self, thread_id: int) -> None:
        """Raise timeout exception in worker thread using ctypes."""
        ctypes.pythonapi.PyThreadState_SetAsyncExc(
            ctypes.c_long(thread_id), ctypes.py_object(_ExecutionTimeout)
        )

    def _apply_memory_limit(self) -> None:
        """Apply RLIMIT_AS on Linux systems."""
        if os.name != "posix":
            return
        if hasattr(resource, "RLIMIT_AS"):
            max_bytes = self.config.max_memory_mb * 1024 * 1024
            resource.setrlimit(resource.RLIMIT_AS, (max_bytes, max_bytes))

    def _current_rss_bytes(self) -> int:
        """Return the current resident set size in bytes using stdlib only."""
        usage = resource.getrusage(resource.RUSAGE_SELF)
        rss = getattr(usage, "ru_maxrss", 0)
        # Linux reports kilobytes, macOS reports bytes.
        if os.uname().sysname.lower() == "linux":
            return int(rss) * 1024
        return int(rss)

    def build_namespace(
        self,
        tool_wrappers: Dict[str, Callable[..., str]],
    ) -> Dict[str, Any]:
        """Build safe execution namespace for sandboxed code."""
        self._answer = None

        def make_auto_print_wrapper(
            fn: Callable[..., Any],
        ) -> Callable[..., Any]:
            """Auto-print tool return values for sandbox visibility."""

            def wrapper(*args: Any, **kwargs: Any) -> Any:
                result = fn(*args, **kwargs)
                if result is not None:
                    print(result)
                return result

            return wrapper

        def final_answer(answer: str) -> None:
            """Capture completion payload and terminate current execution."""
            raise _FinalAnswerSignal(answer)

        allowed_builtin_names = {
            "abs",
            "all",
            "any",
            "bytearray",
            "bytes",
            "bool",
            "callable",
            "dict",
            "dir",
            "enumerate",
            "filter",
            "float",
            "getattr",
            "hasattr",
            "int",
            "isinstance",
            "issubclass",
            "iter",
            "len",
            "list",
            "map",
            "max",
            "min",
            "next",
            "object",
            "print",
            "range",
            "reversed",
            "setattr",
            "slice",
            "set",
            "sorted",
            "str",
            "sum",
            "super",
            "tuple",
            "type",
            "zip",
            "__build_class__",
        }

        safe_builtins: Dict[str, Any] = {
            name: getattr(builtins, name)
            for name in allowed_builtin_names
            if hasattr(builtins, name)
        }

        # Exception classes are needed for `try/except` in sandboxed code.
        for name, value in vars(builtins).items():
            if isinstance(value, type) and issubclass(value, BaseException):
                safe_builtins[name] = value

        # Replace sensitive builtins with sandbox-aware versions.
        safe_builtins["open"] = self._safe_open
        safe_builtins["__import__"] = self._safe_import

        wrapped_tools = {
            name: make_auto_print_wrapper(fn)
            for name, fn in tool_wrappers.items()
        }

        namespace: Dict[str, Any] = {
            "__builtins__": safe_builtins,
            "final_answer": final_answer,
            "sandbox_manual": self.sandbox_manual,
        }
        namespace.update(wrapped_tools)
        return namespace

    def execute(self, code: str) -> ExecutionResult:
        """Execute code and return structured sandbox output."""
        if not code or not code.strip():
            return ExecutionResult(
                stdout="",
                stderr="",
                error=NO_VALID_CODE_BLOCK_FOUND,
                timed_out=False,
                final_answer=None,
            )

        stdout_buffer = io.StringIO()
        stderr_buffer = io.StringIO()
        error_holder: Dict[str, str] = {"error": ""}
        timed_out = {"value": False}

        namespace = self.build_namespace(self.tool_wrappers)

        def _runner() -> None:
            """Worker thread executing untrusted code with output capture."""
            try:
                if os.uname().sysname.lower() == "linux":
                    self._apply_memory_limit()
                with (
                    redirect_stdout(stdout_buffer),
                    redirect_stderr(stderr_buffer),
                ):
                    exec(code, namespace, namespace)
            except _FinalAnswerSignal as final_signal:
                self._answer = final_signal.answer
            except _ExecutionTimeout:
                timed_out["value"] = True
            except MemoryError:
                error_holder["error"] = "[MEMORY LIMIT] Memory limit exceeded"
            except SyntaxError as exc:
                line = exc.lineno if exc.lineno is not None else -1
                error_holder["error"] = (
                    f"[SYNTAX ERROR at line {line}] {exc.msg}"
                )
            except (KeyboardInterrupt, SystemExit):
                raise
            except PermissionError as exc:
                error_holder["error"] = str(exc)
            except ImportError as exc:
                error_holder["error"] = str(exc)
            except Exception as exc:  # noqa: BLE001
                error_holder["error"] = (
                    f"{exc.__class__.__name__}: {exc}\n"
                    f"{traceback.format_exc()}"
                )

        worker = threading.Thread(target=_runner, daemon=True)
        worker.start()

        memory_stop = threading.Event()

        def _memory_watchdog() -> None:
            """Stop execution when process RSS exceeds configured limit."""
            limit_bytes = self.config.max_memory_mb * 1024 * 1024
            while not memory_stop.is_set() and worker.is_alive():
                if self._current_rss_bytes() > limit_bytes:
                    error_holder["error"] = (
                        "[MEMORY LIMIT] Memory limit exceeded"
                    )
                    thread_id = worker.ident
                    if thread_id is not None:
                        self._interrupt_thread(thread_id)
                    return
                memory_stop.wait(0.05)

        watchdog = threading.Thread(target=_memory_watchdog, daemon=True)
        watchdog.start()

        def _timeout_worker() -> None:
            timed_out["value"] = True
            thread_id = worker.ident
            if thread_id is not None:
                self._interrupt_thread(thread_id)

        timer = threading.Timer(
            self.config.max_execution_time_seconds,
            _timeout_worker,
        )
        timer.start()

        worker.join()
        timer.cancel()
        memory_stop.set()
        watchdog.join(timeout=0.1)

        out = stdout_buffer.getvalue()
        err = stderr_buffer.getvalue()

        if timed_out["value"]:
            partial = (out + ("\n" + err if err else "")).strip()
            return ExecutionResult(
                stdout=partial,
                stderr="",
                error=(
                    "[TIMEOUT after "
                    f"{self.config.max_execution_time_seconds}s] "
                    f"partial output: {partial}"
                ),
                timed_out=True,
                final_answer=self._answer,
            )

        return ExecutionResult(
            stdout=out,
            stderr=err,
            error=error_holder["error"],
            timed_out=False,
            final_answer=self._answer,
        )


def _load_config(config_path: str) -> SandboxConfig:
    """Load sandbox JSON configuration into a validated Pydantic model."""
    with open(config_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    return SandboxConfig(**payload)


def _collect_multiline_input() -> Optional[str]:
    """Read multiline user input until an empty line or EOF is encountered.

    Returns:
        The collected code block, or ``None`` if EOF is reached before any
        input is provided.
    """
    lines = []
    while True:
        try:
            line = input("... ")
        except EOFError:
            break
        if line == "":
            return "\n".join(lines)
        lines.append(line)
    if not lines:
        return None
    return "\n".join(lines)


def main() -> None:
    """Sandbox CLI entry point."""
    parser = argparse.ArgumentParser(description="Agent Smith sandbox")
    parser.add_argument("config", nargs="?", default="sandbox_template.json")
    parser.add_argument("--mcp-stdio", default="")
    parser.add_argument("--mcp-server", default="")
    args = parser.parse_args()

    config = _load_config(args.config)

    mcp_client: Optional[MCPClientWrapper] = None
    if args.mcp_stdio:
        mcp_client = MCPClientWrapper(stdio_command=args.mcp_stdio)
    elif args.mcp_server:
        mcp_client = MCPClientWrapper(server_url=args.mcp_server)

    sandbox = Sandbox(config=config, mcp_client=mcp_client)
    try:
        sandbox.connect_mcp()
    except Exception as exc:  # noqa: BLE001
        print("[MCP CONNECTION ERROR]", file=sys.stderr)
        print(f"{exc.__class__.__name__}: {exc}", file=sys.stderr)
        sys.exit(1)

    try:
        if not sys.stdin.isatty():
            code = sys.stdin.read()
            if code.strip():
                result = sandbox.execute(code)
                if result.stdout:
                    print("[STDOUT]")
                    print(result.stdout)
                if result.stderr:
                    print("[STDERR]")
                    print(result.stderr)
                if result.error:
                    print("[ERROR]")
                    print(result.error)
                if result.final_answer is not None:
                    print("[FINAL ANSWER]")
                    print(result.final_answer)
            return

        print("Sandbox ready. Enter Python code. Empty line executes buffer.")
        while True:
            print("\nEnter code block (end with empty line / Ctrl-D):")
            code = _collect_multiline_input()
            if code is None:
                break
            if not code.strip():
                continue
            result = sandbox.execute(code)
            if result.stdout:
                print("[STDOUT]")
                print(result.stdout)
            if result.stderr:
                print("[STDERR]")
                print(result.stderr)
            if result.error:
                print("[ERROR]")
                print(result.error)
            if result.final_answer is not None:
                print("[FINAL ANSWER]")
                print(result.final_answer)
    except KeyboardInterrupt:
        print("\nSandbox stopped.")
    finally:
        sandbox.disconnect_mcp()


if __name__ == "__main__":
    main()
