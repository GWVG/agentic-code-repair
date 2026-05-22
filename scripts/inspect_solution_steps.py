#!/usr/bin/env python3
"""Print compact diagnostics for Agent Smith solution step logs."""

from __future__ import annotations

import json
import sys
from pathlib import Path


def _snippet(text: str, limit: int) -> str:
    """Return a printable single-line-bounded snippet."""
    return text[:limit].replace("\n", "\\n")


def inspect_solution(path: Path) -> None:
    """Print step-level diagnostics for one solution JSON file."""
    data = json.loads(path.read_text(encoding="utf-8"))
    print(f"file: {path}")
    print(f"success: {data.get('success')} error: {data.get('error')}")
    print(f"steps: {len(data.get('steps', []))}")
    print()

    for step in data.get("steps", []):
        llm_output = step.get("llm_output") or ""
        sandbox_input = step.get("sandbox_input") or ""
        sandbox_output = step.get("sandbox_output") or ""
        print(f"=== STEP {step.get('step')} ===")
        print(f"llm_output_len: {len(llm_output)}")
        print(f"sandbox_input_len: {len(sandbox_input)}")
        print(f"sandbox_input_empty: {not bool(sandbox_input.strip())}")
        print(f"sandbox_input_head: {_snippet(sandbox_input, 300)}")
        print(f"sandbox_output_len: {len(sandbox_output)}")
        print(f"sandbox_output_head: {_snippet(sandbox_output, 500)}")
        tail = sandbox_output[-1500:].replace("\n", "\\n")
        print(f"sandbox_output_tail: {tail}")
        print()


def main() -> int:
    """CLI entry point."""
    if len(sys.argv) != 2:
        print("usage: scripts/inspect_solution_steps.py path/to/solution.json")
        return 2
    inspect_solution(Path(sys.argv[1]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
