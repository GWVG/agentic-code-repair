*This project has been created as part of the 42 curriculum by svan-den, gvan-gom.*

## Description

`agent-smith` is an autonomous coding-agent framework for the Agent Smith subject.
It implements a **Thought → Code → Observation** loop that can reason about a task,
generate executable Python, run it in a sandbox, observe the result, and iterate until
the task is solved.

The project targets two benchmarks:
- **MBPP** for algorithmic Python problems
- **SWE-bench** for real-world bug fixing in repositories

Core goals:
- support multiple LLM providers and models,
- keep execution safe and reproducible,
- expose benchmark tools through MCP,
- track tokens, retries, latency, and output provenance.

## Instructions

### Requirements
- Python 3.10
- `uv`
- Docker, required for MBPP and SWE-bench evaluation

### Installation

```bash
uv sync
```

Create a `.env` file at the repository root and add your provider keys there.
Do **not** hardcode API keys in source code.

Example:

```bash
OPENROUTER_API_KEYS=key1,key2
TOGETHER_API_KEYS=...
```

### Run the sandbox

```bash
uv run sandbox
uv run sandbox sandbox_template.json
uv run sandbox --mcp-stdio "python mcp_tools_mbpp.py" sandbox_template.json
uv run sandbox --mcp-stdio "python mcp_tools_swebench.py" sandbox_template.json
uv run sandbox --mcp-server http://127.0.0.1:8000/mcp sandbox_template.json
```

### Run the agents

```bash
uv run agent-mbpp --task-file cache/mbpp_task.json --output cache/mbpp_solution.json --model-name "MODEL_NAME" --provider-url "https://openrouter.ai/api/v1"
uv run agent-swebench --task-file cache/swebench_task.json --output cache/swebench_solution.json --model-name "MODEL_NAME" --provider-url "https://openrouter.ai/api/v1"
```

### Run the exam scripts

```bash
./exams/exam_sandbox.sh --student-path ./student --moulinette-path ./moulinette --env-file .env
./exams/exam_mbpp.sh --student-path ./student --moulinette-path ./moulinette --env-file .env
./exams/exam_swebench.sh --student-path ./student --moulinette-path ./moulinette --env-file .env
./exams/exam_anticheat.sh --student-path ./student
```

## System architecture

The codebase is split into a small set of focused modules:

- `student/orchestrator.py` coordinates the full agent loop.
- `student/llm_client.py` handles provider calls, retries, and API-key rotation.
- `student/code_extractor.py` turns model output into executable Python.
- `student/sandbox.py` executes untrusted code with import, filesystem, timeout,
  and memory restrictions.
- `student/mcp_client.py` connects to MCP servers over stdio or streamable HTTP and
  exposes discovered tools as Python callables.
- `student/agent_mbpp.py` and `student/agent_swebench.py` provide benchmark-specific
  entry points.
- `mcp_tools_mbpp.py` and `mcp_tools_swebench.py` implement the benchmark tool servers.
- `student/models.py` defines the Pydantic schemas used by the evaluation contract.

High-level data flow:
1. The agent receives a benchmark task.
2. The orchestrator sends the task and system prompt to the LLM.
3. The code extractor isolates Python code or tool-call equivalents.
4. The sandbox executes the code with MCP tools injected into its namespace.
5. The execution result becomes the next observation.
6. The loop stops when `final_answer()` is called or a limit is reached.

## Agent loop explanation

The implementation follows the subject’s iterative workflow:

1. **Thought** — the LLM reasons about the problem and decides the next action.
2. **Code** — the model emits executable Python or a structured tool-call format.
3. **Observation** — the sandbox runs the code and returns stdout, stderr, or an
   error message.
4. **Refinement** — the next prompt includes the observation, so the agent can
   adapt its strategy.

Important details:
- The loop is implemented in project code, not by an orchestration framework.
- `stop_sequences` are used to keep responses aligned with code boundaries.
- Every step records `llm_output`, `sandbox_input`, `sandbox_output`, token counts,
  retry count, and timing information.
- `final_answer()` is the completion signal captured by the sandbox.

## Sandbox design

The sandbox is the security boundary around model-generated code.

Security controls:
- import allowlist
- filesystem allowlist
- restricted builtins
- no network access from sandboxed code
- execution timeout
- memory limit

Implementation notes:
- sandbox behavior is configured through `SandboxConfig` and JSON files,
- the sandbox injects `final_answer()` into the execution namespace,
- `final_answer()` is **not** an MCP tool,
- MCP tools are discovered dynamically and exposed as Python callables,
- both **stdio** and **streamable HTTP** MCP transports are supported,
- `KeyboardInterrupt` and `SystemExit` are allowed to propagate cleanly.

## Tool implementation details

The project exposes separate tool servers for each benchmark:

- **MBPP tools**: minimal testing-oriented helpers, centered on `run_tests`.
- **SWE-bench tools**: repository exploration and patching helpers such as
  `read_file`, `edit_file`, `list_files`, `search_code`,
  `search_function_or_class_definition_in_code`, `find_references`, `run_tests`,
  `get_patch`, and `run_command`.

Design goals:
- keep tools independent from the agent loop,
- make tool discovery dynamic,
- expose tools as Python functions inside the sandbox,
- preserve the same interface across different MCP servers.

## Benchmark results and analysis

The detailed benchmark worksheet lives in `BENCHMARK_REPORT.md`.
It must compare at least **5 models** on at least **3 SWE-bench tasks** and include:
- pass/fail outcomes,
- iterations used,
- input/output token counts,
- wall-clock time,
- provider reliability,
- intermediary metrics,
- one ablation study,
- conclusions about the final model choice.

Interpretation guidance:
- Use **MBPP** to validate the loop quickly and debug agent behavior.
- Use **SWE-bench** to judge patch quality, repo exploration, and cleanup discipline.
- Prefer models with strong pass rate, low retries, stable provider behavior,
  and efficient exploration.
- A good model is not just accurate; it should also stop at the right time and avoid
  wasting tokens.

## Resources

- `docs/subject.md` — full subject text
- `docs/subject_quickref.md` — condensed requirement checklist
- `docs/svan-den_workings_report.md` — execution-layer implementation notes
- `exams/exam_scripts_instructions.md` — correction and test guidance
- MCP documentation and SDK references
- Pydantic documentation
- Python standard library docs for `threading`, `resource`, `ctypes`, and `subprocess`
- `httpx` documentation for the provider client

### AI usage disclosure

AI was used to help draft and organize this README, summarize the subject requirements,
and review the implementation structure. The core design choices, code changes,
debugging, and validation were reviewed manually and verified against the project
sources.
