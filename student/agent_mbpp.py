"""MBPP agent CLI entry point."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from student.llm_client import LLMClient
from student.mcp_client import MCPClientWrapper
from student.models import MBPPTaskInput, SandboxConfig
from student.orchestrator import Orchestrator
from student.sandbox import Sandbox


def _mbpp_system_prompt(sandbox_manual: str) -> str:  # noqa: E501
    """Build the MBPP system prompt injected into the orchestrator.

    The prompt explicitly teaches the model to:
    - output executable Python only (no <think>, no reasoning),
    - use tools for verification,
    - terminate with `final_answer(...)`.
    """
    prompt = '''
You solve Python MBPP tasks.
/no_think
Reply with ONLY ONE code block. Never output reasoning or <think> blocks.
Do not output analysis. Do not output <think>.
Output one Python code block and nothing else.

```python
candidate_code = """
# imports inside this string
def function_name(args):
    ...
"""

print(run_tests(code=candidate_code, test_list=TASK_TEST_LIST, test_imports=TASK_TEST_IMPORTS))  # noqa: E501
final_answer(candidate_code)
```

RULES:
- Only 1-3 iterations maximum.
- candidate_code is standalone: put ALL imports inside the string.
- Replace TASK_TEST_LIST/TASK_TEST_IMPORTS with actual task values from the problem.  # noqa: E501
- Always print(run_tests(...)) before calling final_answer.
- Call final_answer(candidate_code) as your last line.
- If tests fail, fix the code and retry.
- Never write reasoning, explanation, or <think> blocks.
- Only output the Python code block. No prose before or after.

Tools: print(run_tests(code=str, test_list=list, test_imports=list)); print(check_syntax(code=str)); final_answer(solution_code_string).  # noqa: E501

Example (ENTIRE response):
```python
candidate_code = """
import re

def text_match(text):
    return bool(re.search('ab{2,3}', text))
"""
print(run_tests(code=candidate_code, test_list=['assert text_match("abb")==True'], test_imports=[]))  # noqa: E501
final_answer(candidate_code)
```
'''

    # Remove <end_code> from prompt body so it doesn't trigger stop sequence
    prompt = prompt.replace("<end_code>", "[end_code_marker]")
    return prompt.strip()


def main() -> None:
    """Run MBPP agent from CLI."""
    load_dotenv()

    parser = argparse.ArgumentParser(description="Run MBPP agent")
    parser.add_argument("--task-file", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model-name", default="llama-3.3-70b-versatile")
    parser.add_argument(
        "--provider-url", default="https://api.groq.com/openai/v1"
    )
    args = parser.parse_args()
    print("model name", args.model_name)

    task_path = Path(args.task_file)
    output_path = Path(args.output)

    task_raw = task_path.read_text(encoding="utf-8")
    task = MBPPTaskInput.model_validate_json(task_raw)

    repo_root = Path(__file__).resolve().parent.parent
    mcp_script = repo_root / "mcp_tools_mbpp.py"
    sandbox: Sandbox | None = None
    llm_client: LLMClient | None = None

    env = os.environ.copy()
    env["MBPP_TASK_JSON"] = task.model_dump_json()

    try:
        llm_client = LLMClient(provider_url=args.provider_url)

        mcp_client = MCPClientWrapper(
            stdio_command=f'{sys.executable} "{mcp_script}"',
            env=env,
        )
        sandbox = Sandbox(config=SandboxConfig(), mcp_client=mcp_client)
        sandbox.connect_mcp()

        system_prompt = _mbpp_system_prompt(sandbox.sandbox_manual)
        orchestrator = Orchestrator(
            llm_client=llm_client,
            sandbox=sandbox,
            config={
                "max_iterations": 10,
                "max_input_tokens": 6000,
                "max_output_tokens": 1500,
                "timeout_seconds": 120,
            },
            system_prompt=system_prompt,
            model_name=args.model_name,
        )

        task_description = (
            f"Task ID: {task.task_id}\n\n"
            f"Task: {task.task_definition}\n\n"
            f"Function signature:\n{task.function_definition}\n\n"
            f"Test imports: {task.test_imports}\n"
            f"Test list: {task.test_list}"
        )

        result = orchestrator.run(
            task_description=task_description,
            task_id=str(task.task_id),
            benchmark="mbpp",
        )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(result.model_dump(), indent=2),
            encoding="utf-8",
        )
        print(
            f"MBPP done. success={result.success} "
            f"iterations={result.iterations}"
        )
    finally:
        if llm_client is not None:
            try:
                llm_client.close()
            except Exception:  # noqa: BLE001
                pass
        if sandbox is not None:
            try:
                sandbox.disconnect_mcp()
            except Exception:  # noqa: BLE001
                pass


if __name__ == "__main__":
    main()
