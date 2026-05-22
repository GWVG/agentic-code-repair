#!/usr/bin/env python3
"""Summarize SWE-bench solution artifacts for quick debugging."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable


PATCH_MARKERS = ("diff --git", "--- a/", "+++ b/", "@@")


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except FileNotFoundError:
        return ""


def _load_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}


def _has_patch(text: str) -> bool:
    return any(marker in text for marker in PATCH_MARKERS)


def _edited_files(patch: str) -> list[str]:
    files: list[str] = []
    for line in patch.splitlines():
        if line.startswith("diff --git "):
            parts = line.split()
            if len(parts) >= 3:
                files.append(parts[2].removeprefix("a/"))
    return files


def _solution_paths(target: Path) -> Iterable[Path]:
    if target.is_file():
        yield target
        return
    direct = target / "solution.json"
    if direct.exists():
        yield direct
        return
    yield from sorted(target.glob("*/solution.json"))


def summarize_solution(solution_path: Path) -> None:
    task_dir = solution_path.parent
    task = _load_json(task_dir / "task.json")
    solution = _load_json(solution_path)
    stdout = _read_text(task_dir / "stdout.log")
    stderr = _read_text(task_dir / "stderr.log")
    patch = str(solution.get("solution", ""))
    steps = solution.get("steps", []) or []
    last_step = steps[-1] if steps else {}
    last_observation = str(last_step.get("sandbox_output", ""))
    last_llm = str(last_step.get("llm_output", ""))

    print(f"=== {task_dir.name} ===")
    print(f"task_id: {solution.get('task_id') or task.get('instance_id')}")
    print(f"repo: {task.get('repo', '')}")
    print(
        "claimed: "
        f"success={solution.get('success')} "
        f"iterations={solution.get('iterations')} "
        f"requests={solution.get('total_requests')}"
    )
    print(
        "tokens: "
        f"in={solution.get('total_input_tokens')} "
        f"out={solution.get('total_output_tokens')}"
    )
    print(f"error: {solution.get('error')}")
    print(f"patch_markers: {_has_patch(patch)}")
    files = _edited_files(patch)
    print(f"edited_files: {files if files else 'none'}")

    if "RESULT:" in stdout:
        for line in stdout.splitlines():
            if (
                "Correctness:" in line
                or "Metrics:" in line
                or line.startswith("RESULT:")
                or line.startswith("CLEANUP:")
            ):
                print(f"log: {line}")

    if stderr.strip():
        interesting = [
            line
            for line in stderr.splitlines()
            if "Traceback" in line or "Error" in line or "Exception" in line
        ]
        if interesting:
            print("stderr highlights:")
            for line in interesting[-5:]:
                print(f"  {line}")

    print("last_observation:")
    print(last_observation[-1800:] if last_observation else "(empty)")
    print("last_llm:")
    print(last_llm[-1200:] if last_llm else "(empty)")
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "paths",
        nargs="+",
        help="solution.json files or directories containing SWE-bench artifacts",
    )
    args = parser.parse_args()

    for raw_path in args.paths:
        paths = list(_solution_paths(Path(raw_path)))
        if not paths:
            print(f"No solution.json found under {raw_path}")
            continue
        for solution_path in paths:
            summarize_solution(solution_path)


if __name__ == "__main__":
    main()
