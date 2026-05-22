"""SWE-bench agent CLI entry point."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import signal
from pathlib import Path

from dotenv import load_dotenv

from student.llm_client import LLMClient
from student.mcp_client import MCPClientWrapper
from student.models import SWEBenchTaskInput, SandboxConfig
from student.orchestrator import Orchestrator
from student.sandbox import Sandbox


def _sanitize_name(value: str) -> str:
    """Sanitize arbitrary task identifiers for safe Docker container names."""
    return re.sub(r"[^a-zA-Z0-9_.-]", "_", value)


def _swe_system_prompt(sandbox_manual: str) -> str:
    """Build the strict SWE-bench system prompt."""
    return f"""You are a SWE-bench code agent.
/no_think
You must solve the task only by using the provided Python tools.
Every response must contain exactly one Python code block and end with
<end_code>.
Do not output analysis.
Do not output <think>.
Output only one short Thought line and one Python code block.
Keep responses under 200 tokens unless calling final_answer(get_patch()).
Do not invent observations. After a tool call, stop and wait for Observation.
Never claim tests passed unless run_tests() or a targeted command confirms it.
Never use external issue/PR lookup. Solve only by exploring /testbed.

Preserve Thought -> Code -> Observation:
Thought: one short sentence.
```python
# one or more executable tool calls, or final_answer(get_patch())
```
<end_code>

Workflow:
1. Explore with list_files(), search_code(), read_file(), or run_command().
2. Read the relevant source file before editing.
3. Apply one minimal edit with edit_file() or a small run_command() script.
4. Verify with print(run_tests()) or a targeted test command.
5. Only after verification passes, call final_answer(get_patch()).

Reading rules:
- Never call read_file() without start_line and end_line.
- Never read more than 120 lines at once.
- Use search_code() before read_file().
- For tests, search for the test name or keyword, then read a narrow range.
- Bad: read_file("/testbed/sympy/solvers/tests/test_diophantine.py")
- Good: search_code("permute", "test_diophantine.py")
- Good: read_file("/testbed/sympy/solvers/tests/test_diophantine.py", 890, 912)

Tool examples:
- print(search_code("symbol_or_error", "*.py"))
- print(read_file("/testbed/path/file.py", start_line=1, end_line=80))
- print(edit_file("/testbed/path/file.py", old_str="...", new_str="..."))
- print(run_command(command="pytest path/to/test.py -q", workdir="/testbed"))
- final_answer(get_patch())

TOOLS:
{sandbox_manual}
""".strip()


def _run_shell(command: list[str]) -> None:
    """Run a shell command and raise on non-zero exit status."""
    subprocess.run(command, check=True)


def _cleanup_container(container_id: str, container_name: str) -> None:
    """Stop and remove a Docker container best-effort."""
    try:
        subprocess.run(
            ["docker", "stop", container_id],
            timeout=30,
            capture_output=True,
            check=False,
        )
        subprocess.run(
            ["docker", "rm", container_id],
            timeout=30,
            capture_output=True,
            check=False,
        )
        print(
            f"[CLEANUP] Container {container_name} "
            f"({container_id}) stopped and removed."
        )
    except Exception as cleanup_err:  # noqa: BLE001
        print(
            "[CLEANUP ERROR] Failed to remove "
            f"{container_name} ({container_id}): {cleanup_err}",
            file=sys.stderr,
        )


def _make_cleanup_handler(
    container_id_ref: list[str | None],
    container_name: str,
):
    """Return a signal handler that cleans up the running container."""

    def handler(signum, frame):  # noqa: ARG001
        cid = container_id_ref[0]
        if cid:
            print(
                f"[SIGNAL] Caught signal {signum}, cleaning up "
                f"container {container_name}..."
            )
            _cleanup_container(cid, container_name)
            container_id_ref[0] = None
        sys.exit(1)

    return handler


def main() -> None:
    """Run SWE-bench agent from CLI."""
    load_dotenv()

    parser = argparse.ArgumentParser(description="Run SWE-bench agent")
    parser.add_argument("--task-file", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model-name", default="llama-3.3-70b-versatile")
    parser.add_argument("--provider-url",
                        default="https://api.groq.com/openai/v1")
    args = parser.parse_args()

    task_raw = Path(args.task_file).read_text(encoding="utf-8")
    task = SWEBenchTaskInput.model_validate_json(task_raw)

    repo_root = Path(__file__).resolve().parent.parent
    mcp_script = repo_root / "mcp_tools_swebench.py"

    container_name = f"agent_smith_{_sanitize_name(task.instance_id)}"
    container_id = ""
    sandbox: Sandbox | None = None
    llm_client: LLMClient | None = None
    container_id_ref: list[str | None] = [None]

    signal.signal(
        signal.SIGTERM,
        _make_cleanup_handler(container_id_ref, container_name),
    )
    signal.signal(
        signal.SIGINT,
        _make_cleanup_handler(container_id_ref, container_name),
    )

    try:
        _run_shell(["docker", "pull", task.docker_image])
        run_proc = subprocess.run(
            [
                "docker",
                "run",
                "-d",
                "--name",
                container_name,
                task.docker_image,
                "sh",
                "-lc",
                "while true; do sleep 3600; done",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        container_id = run_proc.stdout.strip()
        container_id_ref[0] = container_id

        env = os.environ.copy()
        env["CONTAINER_ID"] = container_id
        env["TESTBED_PATH"] = "/testbed"
        env["EVAL_SCRIPT"] = task.eval_script

        llm_client = LLMClient(
            provider_url=args.provider_url, exam_mode=True
        )
        mcp_client = MCPClientWrapper(
            stdio_command=f'{sys.executable} "{mcp_script}"',
            env=env,
        )
        sandbox = Sandbox(config=SandboxConfig(), mcp_client=mcp_client)
        sandbox.connect_mcp()

        system_prompt = _swe_system_prompt(sandbox.sandbox_manual)
        swe_config = {
            "max_iterations": 30,
            "max_input_tokens": 300000,
            "max_output_tokens": 10000,
            "max_tokens_per_call": 400,
            "per_step_max_tokens": 2000,
            "max_observation_chars": 12000,
            "max_model_observation_chars": 3500,
            "max_model_test_output_chars": 1000,
            "max_model_read_file_chars": 3500,
            "max_old_observation_chars": 1200,
            "timeout_seconds": 900,
            "exam_mode": True,
        }
        orchestrator = Orchestrator(
            llm_client=llm_client,
            sandbox=sandbox,
            config=swe_config,
            system_prompt=system_prompt,
            model_name=args.model_name,
        )

        task_description = (
            f"Instance: {task.instance_id}\n"
            f"Repository: {task.repo}\n\n"
            f"Problem statement:\n{task.problem_statement}\n\n"
            f"Hints:\n{task.hints_text}\n"
        )

        result = orchestrator.run(
            task_description=task_description,
            task_id=task.instance_id,
            benchmark="swebench",
        )

        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(result.model_dump(), indent=2),
            encoding="utf-8",
        )
        print(
            f"SWE-bench done. success={result.success} "
            f"iterations={result.iterations}"
        )
    finally:
        if llm_client is not None:
            try:
                llm_client.close()
            except Exception:  # noqa: BLE001
                pass

        if container_id_ref[0]:
            _cleanup_container(container_id, container_name)
            container_id_ref[0] = None

        if sandbox is not None:
            try:
                sandbox.disconnect_mcp()
            except Exception:  # noqa: BLE001
                pass


if __name__ == "__main__":
    main()
