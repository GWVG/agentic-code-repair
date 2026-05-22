#!/usr/bin/env python3
"""
Auto-update SWEBENCH_EVALUATION_OVERVIEW.md with results from new runs.

Usage:
    python scripts/update_swebench_overview.py
    python scripts/update_swebench_overview.py evaluations/swebench/2026-04-30_11-01-21/

Scans evaluations/swebench/ for timestamped run directories.
Skips runs already present in the overview file.
Appends new rows to the results table.
"""

from __future__ import annotations

import json
import re
import sys
from datetime import datetime
from pathlib import Path

OVERVIEW_FILE = Path("SWEBENCH_EVALUATION_OVERVIEW.md")
EVAL_BASE = Path("evaluations/swebench")

# Known task IDs in display order
TASK_COLUMNS = [
    "django__django-11066",
    "scikit-learn__scikit-learn-13439",
    "pydata__xarray-4629",
    "sympy__sympy-13480",
    "sympy__sympy-14711",
    "sympy__sympy-18189",
]

# Short display names for table columns
TASK_SHORT = {
    "django__django-11066": "django",
    "scikit-learn__scikit-learn-13439": "scikit",
    "pydata__xarray-4629": "pydata",
    "sympy__sympy-13480": "sympy13480",
    "sympy__sympy-14711": "sympy14711",
    "sympy__sympy-18189": "sympy18189",
}


def load_existing_runs() -> set[str]:
    """Return set of run timestamps already in the overview file."""
    if not OVERVIEW_FILE.exists():
        return set()
    content = OVERVIEW_FILE.read_text()
    # Match timestamp patterns like 2026-04-30_09-05-03 in table rows
    return set(re.findall(r"\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}", content))


def parse_solution(solution_path: Path) -> dict:
    """Parse a solution.json and extract key metrics."""
    if not solution_path.exists():
        return {
            "status": "MISS",
            "iterations": 0,
            "diagnostics": [],
        }

    try:
        with solution_path.open() as f:
            data = json.load(f)
    except Exception:  # noqa: BLE001
        return {
            "status": "ERR",
            "iterations": 0,
            "diagnostics": ["parse error"],
        }

    success = data.get("success", False)
    iterations = data.get("iterations", 0)
    error = data.get("error") or ""
    steps = data.get("steps", [])
    solution = data.get("solution", "")

    diagnostics = []

    # Detect common failure patterns
    no_code_count = sum(
        1 for s in steps if "[NO CODE FOUND]" in s.get("sandbox_output", "")
    )
    rate_limit_count = sum(
        1
        for s in steps
        if (
            "429" in s.get("sandbox_output", "")
            or "rate" in s.get("sandbox_output", "").lower()
        )
    )
    context_413 = any(
        (
            "413" in s.get("sandbox_output", "")
            or "413" in (s.get("llm_output") or "")
        )
        for s in steps
    )

    if "413" in error or context_413:
        diagnostics.append("LLM 413/context")
    if rate_limit_count > 0 or "rate" in error.lower():
        diagnostics.append("rate limit")
    if no_code_count > 2:
        diagnostics.append("no code block")
    if iterations >= 30:
        diagnostics.append("max iterations")
    if not solution or solution.strip() == "":
        diagnostics.append("no patch")
    if "key" in error.lower() or "unauthorized" in error.lower():
        diagnostics.append("bad key")
    if "unavailable" in error.lower() or "502" in error or "503" in error:
        diagnostics.append("provider unavailable")
    if "timeout" in error.lower():
        diagnostics.append("timeout")

    if success:
        status = f"PASS i{iterations}"
    elif not solution or solution.strip() == "":
        status = "ERR"
    else:
        status = f"FAIL i{iterations}"
        if not any(d in ["no patch"] for d in diagnostics):
            diagnostics.append("correctness failed")

    return {
        "status": status,
        "iterations": iterations,
        "success": success,
        "diagnostics": diagnostics,
    }


def parse_run(run_dir: Path) -> dict | None:
    """Parse a full run directory and return a row dict."""
    if not run_dir.is_dir():
        return None

    timestamp = run_dir.name

    # Try to detect model and provider from any solution.json in this run
    model = "?"
    provider = "?"
    task_results = {}
    total_pass = 0
    total_tasks = 0

    for task_id in TASK_COLUMNS:
        # task dir may use full id or short name
        task_dir = run_dir / task_id
        if not task_dir.exists():
            # try matching partial name
            matches = [
                d
                for d in run_dir.iterdir()
                if task_id.split("__")[1] in d.name
            ]
            task_dir = matches[0] if matches else None

        if task_dir is None:
            task_results[task_id] = {
                "status": "MISS",
                "diagnostics": [],
            }
            continue

        solution_path = task_dir / "solution.json"
        result = parse_solution(solution_path)
        task_results[task_id] = result

        total_tasks += 1
        if result.get("success"):
            total_pass += 1

        # Extract model/provider from solution
        if model == "?" and solution_path.exists():
            try:
                with solution_path.open() as f:
                    data = json.load(f)
                steps = data.get("steps", [])
                if steps:
                    model = steps[0].get("model_name", "?")
                    api_url = steps[0].get("api_url", "?")
                    # Shorten provider URL
                    if "groq" in api_url:
                        provider = "groq"
                    elif "google" in api_url or "googleapis" in api_url:
                        provider = "google"
                    elif "openrouter" in api_url:
                        provider = "openrouter"
                    elif "together" in api_url:
                        provider = "together"
                    else:
                        provider = (
                            api_url.split("/")[2]
                            if "/" in api_url
                            else api_url
                        )
            except Exception:  # noqa: BLE001
                pass

    score = f"{total_pass}/{total_tasks}" if total_tasks > 0 else "0/0"

    # Build per-task status cells
    task_cells = []
    task_diag_parts = []
    for task_id in TASK_COLUMNS:
        r = task_results.get(
            task_id,
            {"status": "MISS", "diagnostics": []},
        )
        task_cells.append(r["status"])
        diags = r.get("diagnostics", [])
        if diags:
            short = TASK_SHORT[task_id]
            task_diag_parts.append(f"{short}: {', '.join(diags)}")

    diagnostics_str = "; ".join(task_diag_parts)

    return {
        "timestamp": timestamp,
        "model": model,
        "provider": provider,
        "score": score,
        "task_cells": task_cells,
        "diagnostics": diagnostics_str,
    }


def row_to_markdown(run: dict) -> str:
    cells = " | ".join(run["task_cells"])
    return (
        f"| {run['timestamp']} "
        f"| {run['model']} "
        f"| {run['provider']} "
        f"| {run['score']} "
        f"| {cells} "
        f"| {run['diagnostics']} |"
    )


def ensure_overview_exists():
    """Create overview file with header if it doesn't exist."""
    if OVERVIEW_FILE.exists():
        return

    short_names = " | ".join(TASK_SHORT.values())
    header = f"""# SWE-bench Evaluation Overview

Last updated: {datetime.now().strftime('%Y-%m-%d %H:%M')}

Legend: `PASS` = moulinette correctness+metrics passed, `FAIL` = validation failed, `ERR` = agent/provider failed before valid patch, `MISS` = task not present in that run

| Run | Model | Provider | Score | {short_names} | Diagnostics |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
"""
    OVERVIEW_FILE.write_text(header)
    print(f"[CREATED] {OVERVIEW_FILE}")


def update_overview(specific_run: str | None = None):
    """Update the overview with new run results."""
    ensure_overview_exists()

    existing_runs = load_existing_runs()
    content = OVERVIEW_FILE.read_text()

    # Find run directories to process
    if specific_run:
        run_dirs = [Path(specific_run)]
    else:
        run_dirs = sorted(
            [
                d
                for d in EVAL_BASE.iterdir()
                if (
                    d.is_dir()
                    and re.match(
                        r"\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}",
                        d.name,
                    )
                    and d.name not in existing_runs
                )
            ],
            key=lambda d: d.name,
        )

    if not run_dirs:
        print("[OK] No new runs to add.")
        return

    new_rows = []
    for run_dir in run_dirs:
        if run_dir.name in existing_runs and not specific_run:
            print(f"[SKIP] {run_dir.name} already in overview")
            continue

        print(f"[PROCESSING] {run_dir.name}...")
        run_data = parse_run(run_dir)
        if run_data:
            new_rows.append(row_to_markdown(run_data))
            print(
                f"  Score: {run_data['score']} | Model: {run_data['model']}"
            )

    if not new_rows:
        print("[OK] Nothing new to add.")
        return

    # Insert new rows after the header row (after the --- separator line)
    lines = content.split("\n")
    insert_after = 0
    for i, line in enumerate(lines):
        if line.startswith("| ---"):
            insert_after = i

    # Insert new rows right after the separator
    for row in reversed(new_rows):  # reversed so newest ends up at top
        lines.insert(insert_after + 1, row)

    # Update timestamp
    new_content = "\n".join(lines)
    new_content = re.sub(
        r"Last updated: .*",
        f"Last updated: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        new_content,
    )

    OVERVIEW_FILE.write_text(new_content)
    print(
        f"\n[UPDATED] {OVERVIEW_FILE} — " f"added {len(new_rows)} new run(s)"
    )


if __name__ == "__main__":
    specific = sys.argv[1] if len(sys.argv) > 1 else None
    update_overview(specific)
