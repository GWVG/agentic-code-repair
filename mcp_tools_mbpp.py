"""MCP server for MBPP tools."""

from __future__ import annotations

import ast
import json
import os
import traceback
from typing import Any, Dict, List

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("mbpp-tools")


def _load_task_from_env() -> Dict[str, Any]:
    """Deserialize MBPP task payload injected through `MBPP_TASK_JSON`.

    Returns an empty dict when the environment variable is missing or invalid.
    """
    raw = os.getenv("MBPP_TASK_JSON", "").strip()
    if not raw:
        return {}
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {}


_TASK = _load_task_from_env()


@mcp.tool()
def run_tests(
    code: str = "",
    test_list: List[str] | None = None,
    test_imports: List[str] | None = None,
) -> str:
    """Execute solution code against tests and return JSON result."""
    # Support both 'code' and 'solution_code' parameter names for compatibility
    solution_code = code
    tests = test_list if test_list is not None else _TASK.get("test_list", [])
    imports = (
        test_imports
        if test_imports is not None
        else _TASK.get("test_imports", [])
    )

    local_ns: Dict[str, Any] = {}
    report: List[str] = []
    passed = 0
    failed = 0

    # Execute solution code
    try:
        exec(solution_code, local_ns, local_ns)
    except Exception as exc:  # noqa: BLE001
        output = (
            f"Solution execution error: {exc}\n"
            f"{traceback.format_exc()}"
        )
        return json.dumps({"success": False, "output": output})

    # Execute imports
    for stmt in imports:
        try:
            exec(stmt, local_ns, local_ns)
        except Exception as exc:  # noqa: BLE001
            failed += 1
            report.append(f"[IMPORT FAIL] {stmt} -> {exc}")

    # Execute tests
    for idx, test in enumerate(tests, start=1):
        try:
            exec(test, local_ns, local_ns)
            passed += 1
            report.append(f"[PASS {idx}] {test}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            report.append(f"[FAIL {idx}] {test} -> {exc}")

    success = failed == 0
    summary = f"passed={passed} failed={failed} total={len(tests)}"
    output = summary + "\n" + "\n".join(report) if report else summary
    return json.dumps({"success": success, "output": output})


@mcp.tool()
def check_syntax(code: str) -> str:
    """Check Python syntax without executing code."""
    try:
        ast.parse(code)
        return "PASS: syntax is valid"
    except SyntaxError as exc:
        line = exc.lineno if exc.lineno is not None else -1
        return f"FAIL: syntax error at line {line}: {exc.msg}"


if __name__ == "__main__":
    mcp.run()
