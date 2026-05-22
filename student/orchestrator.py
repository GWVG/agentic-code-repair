"""Shared Thought → Code → Observation orchestration loop."""

from __future__ import annotations

import sys
import re
import time
from pathlib import Path
from typing import Dict, List

from student.code_extractor import (
    NO_VALID_CODE_BLOCK_FOUND,
    extract_code,
    strip_thinking_blocks,
)
from student.llm_client import LLMClient, LLMError, PromptTooLargeError
from student.models import SolutionOutput, StepMetrics
from student.sandbox import Sandbox


GROQ_CONTEXT_LIMIT = 6000
GROQ_CONTEXT_MARGIN = 300
GROQ_MAX_COMPLETION_TOKENS = 512
GROQ_PREFLIGHT_LIMIT = 5700
GROQ_MIN_COMPLETION_TOKENS = 256


def truncate_middle(text: str, limit: int = 12000, head: int = 2000) -> str:
    """Keep both start and end of large non-test observations."""
    if len(text) <= limit:
        return text
    head = min(head, limit)
    tail_len = max(0, limit - head)
    return (
        f"[TRUNCATED: {len(text)} chars; showing first {head} "
        f"and last {tail_len}]\n"
        "===== HEAD =====\n"
        f"{text[:head]}\n"
        "===== TAIL =====\n"
        f"{text[-tail_len:] if tail_len else ''}"
    )


def truncate_test_output(text: str, limit: int = 12000) -> str:
    """Keep the tail of large test output where failures usually appear."""
    if len(text) <= limit:
        return text
    return (
        f"[TRUNCATED: {len(text)} chars; showing last {limit}]\n"
        f"{text[-limit:]}"
    )


def _looks_like_test_output(text: str, sandbox_input: str = "") -> bool:
    """Heuristically identify test/eval output for tail truncation."""
    if "run_tests(" in sandbox_input:
        return True
    markers = (
        "VALIDATING SOLUTION",
        "Start Test Output",
        "End Test Output",
        "Correctness:",
        "Evaluation passed:",
        "FAILED",
        "Traceback (most recent call last)",
        "pytest",
        "unittest",
        "tests finished",
        "FAILURES",
        "ERRORS",
    )
    return any(marker in text for marker in markers)


def _detect_test_passed(text: str) -> bool:
    """
    Detect whether test/verification passed from tool output.
    Returns True if output indicates success, False otherwise.
    """
    if not text:
        return False

    text_lower = text.lower()

    # Failure indicators (checked first)
    fail_markers = (
        "failed",
        "error:",
        "traceback",
        "exception",
        "exit_code=1",
        "failed to",
    )
    if any(marker in text_lower for marker in fail_markers):
        return False

    # Success indicators (checked after failure)
    success_markers = (
        "exit_code=0",
        "\nok\n",
        "\nok",
        " passed",
        "passed in ",
        "ran ",
        " ok",
        "tests passed",
        "all tests passed",
    )

    # Check if it looks like a test result
    test_patterns = ("ran ", " test", "passed", "pytest", "unittest")
    if any(pattern in text_lower for pattern in test_patterns):
        # This looks like test output; check for success
        if any(marker in text_lower for marker in success_markers):
            # Additional check: look for "OK" or similar
            has_ok = "\nok" in text_lower or " ok" in text_lower
            has_passed = "passed" in text_lower
            if has_ok or has_passed:
                return True

    # Simple exit_code=0 detection
    if "exit_code=0" in text:
        return True

    return False


def _shorten_text(text: str, limit: int) -> str:
    """Return a compact single-line preview of text."""
    cleaned = " ".join(text.split())
    if len(cleaned) <= limit:
        return cleaned
    if limit <= 1:
        return cleaned[:limit]
    return cleaned[: limit - 1].rstrip() + "…"


def _first_nonempty_line(text: str) -> str:
    """Return the first non-empty line from text."""
    for line in text.splitlines():
        if line.strip():
            return line.strip()
    return ""


def _summarize_tool_name(sandbox_input: str) -> str:
    """Extract the first tool-like callable name from sandbox input."""
    match = re.search(r"\b([A-Za-z_][\w.]*)\s*\(", sandbox_input)
    if not match:
        return "unknown"
    return match.group(1)


def _summarize_target(sandbox_input: str) -> str:
    """Extract a likely target value from sandbox input."""
    if not sandbox_input:
        return ""

    known_targets = (
        "filepath",
        "file_path",
        "path",
        "filename",
        "command",
        "query",
        "pattern",
        "module",
        "symbol",
        "target",
    )
    for name in known_targets:
        match = re.search(
            rf"{name}\s*=\s*([\"'])(?P<value>.*?)(?:\1)",
            sandbox_input,
            flags=re.DOTALL,
        )
        if match:
            return _shorten_text(match.group("value"), 120)

    match = re.search(
        r"([\"'])(?P<value>.*?)(?:\1)", sandbox_input, re.DOTALL
    )
    if match:
        return _shorten_text(match.group("value"), 120)

    first_line = _first_nonempty_line(sandbox_input)
    return _shorten_text(first_line, 120)


def _summarize_observation(observation: str, limit: int) -> str:
    """Summarize sandbox output to a single compact line."""
    if not observation:
        return ""
    return _shorten_text(_first_nonempty_line(observation), limit)


class Orchestrator:
    """Coordinates LLM calls, extraction, sandbox execution, and metrics."""

    def __init__(
        self,
        llm_client: LLMClient,
        sandbox: Sandbox,
        config: Dict[str, int],
        system_prompt: str,
        model_name: str,
    ) -> None:
        """Initialize orchestrator dependencies and runtime limits."""
        self.llm_client = llm_client
        self.sandbox = sandbox
        self.config = config
        self.system_prompt = system_prompt
        self.model_name = model_name
        # Runtime bookkeeping for recovery and compaction
        self.known_paths: set[str] = set()
        # pre-edit file content snapshot for transactional rollback
        self._pre_edit_snapshot: Dict[str, str] = {}
        # recent failed commands mapping: cmd -> {output: count}
        self._failed_command_counts: Dict[str, Dict[str, int]] = {}
        # commands blocked from immediate retry (e.g., same edit)
        self._blocked_commands: set[str] = set()
        # applied edits tracking to prevent duplicate re-application
        self._applied_edits: set[str] = set()
        # no-code recovery counter per task
        self._no_code_count: int = 0

    def _provider_is_groq(self) -> bool:
        """Return True when the active provider is Groq."""
        return "api.groq.com" in self.llm_client.provider_url

    @staticmethod
    def _estimate_prompt_tokens(messages: List[Dict[str, str]]) -> int:
        """Estimate prompt tokens from message text length."""
        total = 16
        for message in messages:
            content = message.get("content", "")
            total += 8 + max(1, len(content) // 4)
        return total

    def _build_messages(
        self,
        task_description: str,
        steps: List[StepMetrics],
        compact_level: int,
    ) -> List[Dict[str, str]]:
        """Rebuild conversation history from recorded steps."""
        messages: List[Dict[str, str]] = [
            {"role": "system", "content": self.system_prompt},
            {
                "role": "user",
                "content": (
                    task_description
                    + "\n\nRespond now with a ```python code block."
                ),
            },
        ]

        groq_mode = self._provider_is_groq()
        total_steps = len(steps)
        for index, step in enumerate(steps, start=1):
            assistant_text = strip_thinking_blocks(step.llm_output)
            # Harvest known absolute paths from tool outputs
            for p in re.findall(
                r"/testbed/[\w/\-._]+\.py", step.sandbox_output or ""
            ):
                self.known_paths.add(p)
            if groq_mode:
                assistant_limit = 150 if compact_level == 0 else 80
                latest_limit = 1000 if compact_level == 0 else 600
                old_limit = 200 if compact_level == 0 else 120
                assistant_preview = _shorten_text(
                    _first_nonempty_line(assistant_text),
                    assistant_limit,
                )
                if not assistant_preview:
                    assistant_preview = "Thought: continue."

                is_latest = index == total_steps
                if is_latest:
                    observation_preview = _shorten_text(
                        step.sandbox_output,
                        latest_limit,
                    )
                    user_text = "Observation:\n" + observation_preview
                else:
                    result_preview = _summarize_observation(
                        step.sandbox_output,
                        old_limit,
                    )
                    tool_name = _summarize_tool_name(step.sandbox_input)
                    target = _summarize_target(step.sandbox_input)
                    user_text = (
                        f"Step {index}: tool={tool_name}, "
                        f"target={target}, result={result_preview}"
                    )
                assistant_text = assistant_preview
            else:
                user_text = f"Observation:\n{step.sandbox_output}"

            messages.append({"role": "assistant", "content": assistant_text})
            messages.append({"role": "user", "content": user_text})

        return messages

    def _select_completion_tokens(
        self,
        prompt_tokens: int,
        remaining_out: int,
    ) -> int:
        """Choose a provider-appropriate completion token budget."""
        if self._provider_is_groq():
            return min(
                GROQ_MAX_COMPLETION_TOKENS,
                GROQ_CONTEXT_LIMIT - GROQ_CONTEXT_MARGIN - prompt_tokens,
                remaining_out,
            )

        provider_cap = self.llm_client.default_max_completion_tokens()
        per_step_cap = int(
            self.config.get("per_step_max_tokens", provider_cap)
        )
        return max(64, min(per_step_cap, provider_cap, remaining_out))

    def _log_llm_call(
        self,
        prompt_tokens: int,
        max_completion_tokens: int,
        compacted: bool,
    ) -> None:
        """Emit a debug line before each LLM request."""
        estimated_requested_tokens = prompt_tokens + max_completion_tokens
        provider = (
            "groq"
            if self._provider_is_groq()
            else self.llm_client.provider_url
        )
        print(
            "[DEBUG LLM CALL] "
            f"provider={provider} "
            f"model={self.model_name} "
            f"prompt_tokens={prompt_tokens} "
            f"max_completion_tokens={max_completion_tokens} "
            f"estimated_requested_tokens={estimated_requested_tokens} "
            f"compacted={str(compacted).lower()}",
            file=sys.stderr,
        )

    @staticmethod
    def _truncate_observation(
        text: str,
        max_len: int = 12000,
        sandbox_input: str = "",
    ) -> str:
        """Trim observations while preserving useful failure context."""
        if _looks_like_test_output(text, sandbox_input):
            return truncate_test_output(text, limit=max_len)
        return truncate_middle(text, limit=max_len)

    @staticmethod
    def _looks_like_patch(text: str) -> bool:
        """Return True when text resembles a git patch."""
        patch_markers = ("diff --git", "--- a/", "+++ b/", "@@")
        return any(marker in text for marker in patch_markers)

    def run(
        self,
        task_description: str,
        task_id: str,
        benchmark: str,
    ) -> SolutionOutput:
        """Run the main agent loop and return structured output."""
        started = time.perf_counter()
        max_iterations = int(self.config["max_iterations"])
        max_in = int(self.config["max_input_tokens"])
        max_out = int(self.config["max_output_tokens"])
        max_observation_chars = int(
            self.config.get("max_observation_chars", 12000)
        )
        exam_mode = bool(self.config.get("exam_mode", False))
        groq_mode = self._provider_is_groq()
        compact_attempts = [0, 1] if groq_mode and not exam_mode else [0]

        total_input_tokens = 0
        total_output_tokens = 0
        total_requests = 0
        steps: List[StepMetrics] = []
        last_candidate_code = ""

        for iteration in range(1, max_iterations + 1):
            remaining_input_tokens = max_in - total_input_tokens
            if remaining_input_tokens < 300:
                return SolutionOutput(
                    task_id=str(task_id),
                    benchmark=benchmark,
                    success=False,
                    solution=last_candidate_code,
                    system_prompt=self.system_prompt,
                    iterations=iteration - 1,
                    total_requests=total_requests,
                    total_input_tokens=total_input_tokens,
                    total_output_tokens=total_output_tokens,
                    total_time_seconds=time.perf_counter() - started,
                    steps=steps,
                    error=(
                        "Input token budget exhausted "
                        f"({total_input_tokens}/{max_in})"
                    ),
                )

            remaining_out = max_out - total_output_tokens
            if remaining_out <= 0:
                break

            response_raw = ""
            tokens_in = 0
            tokens_out = 0
            time_ms = 0.0
            retries = 0
            prompt_error: PromptTooLargeError | None = None
            request_succeeded = False

            for compact_level in compact_attempts:
                messages = self._build_messages(
                    task_description=task_description,
                    steps=steps,
                    compact_level=compact_level,
                )
                prompt_tokens = self._estimate_prompt_tokens(messages)
                max_completion_tokens = self._select_completion_tokens(
                    prompt_tokens=prompt_tokens,
                    remaining_out=remaining_out,
                )
                estimated_requested_tokens = (
                    prompt_tokens + max_completion_tokens
                )
                compacted = compact_level > 0

                if groq_mode:
                    if (
                        max_completion_tokens < GROQ_MIN_COMPLETION_TOKENS
                        or estimated_requested_tokens > GROQ_PREFLIGHT_LIMIT
                    ):
                        prompt_error = PromptTooLargeError(
                            "Prompt too large for Groq: "
                            f"prompt_tokens={prompt_tokens}, "
                            f"max_completion_tokens={max_completion_tokens}, "
                            "estimated_requested_tokens="
                            f"{estimated_requested_tokens}"
                        )
                        if compact_level < compact_attempts[-1]:
                            print(
                                "[DEBUG] Groq preflight too large; "
                                "compacting history and retrying once.",
                                file=sys.stderr,
                            )
                            continue
                        break

                self._log_llm_call(
                    prompt_tokens=prompt_tokens,
                    max_completion_tokens=max_completion_tokens,
                    compacted=compacted,
                )

                try:
                    (
                        response_raw,
                        tokens_in,
                        tokens_out,
                        time_ms,
                        retries,
                    ) = self.llm_client.complete(
                        messages=messages,
                        model=self.model_name,
                        stop_sequences=["<end_code>"],
                        max_tokens=max_completion_tokens,
                    )
                    request_succeeded = True
                    break
                except PromptTooLargeError as exc:
                    prompt_error = exc
                    if groq_mode and not exam_mode and compact_level == 0:
                        print(
                            "[DEBUG] Groq request too large; "
                            "retrying once with compacted history.",
                            file=sys.stderr,
                        )
                        continue
                    return SolutionOutput(
                        task_id=str(task_id),
                        benchmark=benchmark,
                        success=False,
                        solution=last_candidate_code,
                        system_prompt=self.system_prompt,
                        iterations=iteration - 1,
                        total_requests=total_requests,
                        total_input_tokens=total_input_tokens,
                        total_output_tokens=total_output_tokens,
                        total_time_seconds=time.perf_counter() - started,
                        steps=steps,
                        error=f"PromptTooLarge: {exc}",
                    )
                except LLMError as exc:
                    return SolutionOutput(
                        task_id=str(task_id),
                        benchmark=benchmark,
                        success=False,
                        solution=last_candidate_code,
                        system_prompt=self.system_prompt,
                        iterations=iteration - 1,
                        total_requests=total_requests,
                        total_input_tokens=total_input_tokens,
                        total_output_tokens=total_output_tokens,
                        total_time_seconds=time.perf_counter() - started,
                        steps=steps,
                        error=f"LLM error: {exc}",
                    )

            if not request_succeeded:
                error_text = (
                    f"PromptTooLarge: {prompt_error}"
                    if prompt_error is not None
                    else (
                        "PromptTooLarge: unable to fit prompt within Groq "
                        "limits"
                    )
                )
                return SolutionOutput(
                    task_id=str(task_id),
                    benchmark=benchmark,
                    success=False,
                    solution=last_candidate_code,
                    system_prompt=self.system_prompt,
                    iterations=iteration - 1,
                    total_requests=total_requests,
                    total_input_tokens=total_input_tokens,
                    total_output_tokens=total_output_tokens,
                    total_time_seconds=time.perf_counter() - started,
                    steps=steps,
                    error=error_text,
                )

            total_requests += 1
            total_input_tokens += tokens_in
            total_output_tokens += tokens_out

            if total_input_tokens > max_in:
                return SolutionOutput(
                    task_id=str(task_id),
                    benchmark=benchmark,
                    success=False,
                    solution=last_candidate_code,
                    system_prompt=self.system_prompt,
                    iterations=iteration,
                    total_requests=total_requests,
                    total_input_tokens=total_input_tokens,
                    total_output_tokens=total_output_tokens,
                    total_time_seconds=time.perf_counter() - started,
                    steps=steps,
                    error=(
                        "Input token budget exceeded "
                        f"({total_input_tokens}/{max_in})"
                    ),
                )

            if total_output_tokens > max_out:
                return SolutionOutput(
                    task_id=str(task_id),
                    benchmark=benchmark,
                    success=False,
                    solution="",
                    system_prompt=self.system_prompt,
                    iterations=iteration,
                    total_requests=total_requests,
                    total_input_tokens=total_input_tokens,
                    total_output_tokens=total_output_tokens,
                    total_time_seconds=time.perf_counter() - started,
                    steps=steps,
                    error="token limit exceeded",
                )

            response_clean = strip_thinking_blocks(response_raw)
            code, fmt = extract_code(response_clean)
            sandbox_input = code or ""
            if code is not None and code.strip():
                last_candidate_code = code

            if code is None:
                print(
                    f"[DEBUG NO CODE] Output: {repr(response_raw[:500])}",
                    file=sys.stderr,
                )
                observation = NO_VALID_CODE_BLOCK_FOUND
                final_answer = None
            else:
                # If this exact command has been blocked (repeated failures),
                # short-circuit execution and return a guiding observation.
                if sandbox_input in self._blocked_commands:
                    observation = (
                        "[BLOCKED COMMAND] This command was recently tried and "
                        "failed repeatedly. Read the target file with read_file() "
                        "and update your edit before retrying."
                    )
                    result = None
                    final_answer = None
                else:
                    # If an edit_file call is present, snapshot the target file
                    m = re.search(
                        r"edit_file\(\s*['\"](?P<path>[^'\"]+)['\"]",
                        sandbox_input,
                    )
                    if m:
                        target = m.group("path")
                        # Block edits to test files in swebench mode
                        if benchmark == "swebench" and re.search(
                            r"[\\/](tests?|test)[\\/]|(^|/)(test_).*\.py$",
                            target,
                        ):
                            observation = (
                                "[TEST_EDIT_BLOCKED] SWE-bench solutions must modify source files, "
                                "not tests. Modify source files only."
                            )
                            result = None
                            final_answer = None
                            m = None
                        else:
                            try:
                                # Snapshot the target file before editing. Clean any
                                # tool-inserted markers from the captured text so we
                                # never write tool markers back into the repository.
                                snap = self.sandbox.execute(
                                    f"print(read_file({target!r}, start_line=1, end_line=0))"
                                )
                                if snap and snap.stdout:
                                    mo = re.search(
                                        r"stdout:\n(?P<body>.*)\n\nstderr",
                                        snap.stdout,
                                        flags=re.DOTALL,
                                    )
                                    if mo:
                                        body = mo.group("body")
                                        # keep only numbered source lines produced by read_file
                                        kept_lines = []
                                        for ln in body.splitlines():
                                            if re.match(r"^\s*\d+:", ln):
                                                # strip leading line numbers
                                                kept_lines.append(
                                                    re.sub(
                                                        r"^\s*\d+:\s?", "", ln
                                                    )
                                                )
                                        self._pre_edit_snapshot[target] = (
                                            "\n".join(kept_lines)
                                        )
                            except Exception:
                                # ignore snapshot failures; proceed to execute
                                pass

                    # Path correction: if file doesn't exist, try known-path heuristics
                    if m:
                        path_arg = m.group("path")
                        try:
                            exists_res = self.sandbox.execute(
                                f"print(run_command(command='[ -f {path_arg} ] && echo exists || echo missing', workdir='/testbed'))"
                            )
                            exists_out = (
                                exists_res.stdout or exists_res.stderr or ""
                            ).lower()
                            if "missing" in exists_out:
                                # try to suggest a known matching path by basename
                                basename = Path(path_arg).name
                                candidate = None
                                for kp in self.known_paths:
                                    if kp.endswith(basename):
                                        candidate = kp
                                        break
                                # Heuristic: collapse duplicate segments like /sklearn/sklearn/
                                if (
                                    candidate is None
                                    and "/sklearn/sklearn/" in path_arg
                                ):
                                    candidate = path_arg.replace(
                                        "/sklearn/sklearn/", "/sklearn/"
                                    )
                                if candidate:
                                    observation = (
                                        f"[PATH_CORRECTION] Requested {path_arg} does not exist. "
                                        f"Known matching file is {candidate}. Using {candidate}."
                                    )
                                    # rewrite the edit command to use candidate
                                    code = code.replace(path_arg, candidate)
                                    # update the match target for subsequent checks
                                    m = re.search(
                                        r"edit_file\(\s*['\"](?P<path>[^'\"]+)['\"]",
                                        code,
                                    )
                        except Exception:
                            # ignore path-check failures; continue to execute original code
                            pass
                    result = self.sandbox.execute(code)
                    observation = (
                        result.stdout or result.stderr or result.error
                    )
                    final_answer = result.final_answer

                    # If edit_file reported zero matches, guide the agent to read
                    # the current file contents instead of re-sending the same edit.
                    # If edit_file reported zero matches, check whether the
                    # requested replacement is already present (edit already applied).
                    if result and (
                        "expected exactly one match, got 0"
                        in ((result.stdout or "") + (result.stderr or ""))
                    ):
                        # try to extract new_str from the edit call
                        match_vals = re.search(
                            r"edit_file\(\s*['\"](?P<path>[^'\"]+)['\"]\s*,\s*['\"](?P<old>.*?)['\"]\s*,\s*['\"](?P<new>.*?)['\"]",
                            sandbox_input,
                            flags=re.DOTALL,
                        )
                        new_present = False
                        if match_vals:
                            tgt = match_vals.group("path")
                            new_str = match_vals.group("new")
                            # read current file content (cleaned snapshot if available)
                            current = self._pre_edit_snapshot.get(tgt)
                            if not current:
                                try:
                                    cur_res = self.sandbox.execute(
                                        f"print(read_file({tgt!r}, start_line=1, end_line=0))"
                                    )
                                    if cur_res and cur_res.stdout:
                                        mo2 = re.search(
                                            r"stdout:\n(?P<body>.*)\n\nstderr:",
                                            cur_res.stdout,
                                            flags=re.DOTALL,
                                        )
                                        if mo2:
                                            body = mo2.group("body")
                                            # keep only numbered lines
                                            kept = []
                                            for ln in body.splitlines():
                                                if re.match(r"^\s*\d+:", ln):
                                                    kept.append(
                                                        re.sub(
                                                            r"^\s*\d+:\s?",
                                                            "",
                                                            ln,
                                                        )
                                                    )
                                            current = "\n".join(kept)
                                except Exception:
                                    current = None
                                if current and new_str in current:
                                    new_present = True
                        if new_present:
                            observation = (
                                f"[EDIT_ALREADY_APPLIED] The requested replacement is already present. "
                                "Do not retry this edit. Validating and finalizing instead."
                            )
                            # mark edit as applied to avoid duplicates
                            if match_vals:
                                import hashlib

                                key = f"{match_vals.group('path')}:{hashlib.sha1(match_vals.group('new').encode()).hexdigest()}"
                                self._applied_edits.add(key)
                            # attempt validation/finalization below by setting m to its path
                            # block immediate retries of the same original command
                            self._blocked_commands.add(sandbox_input)
                            # fall-through to validation code by leaving observation set
                        else:
                            observation = (
                                f"{observation}\n\n[EDIT_ERROR] The string to replace was not found in the "
                                "target file. Use read_file() to inspect the current "
                                "contents before attempting another edit."
                            )
                            # block immediate retries of the same edit
                            self._blocked_commands.add(sandbox_input)

                    # Post-execution: if an edit_file was run and it succeeded,
                    # validate the edited .py with py_compile and rollback on error.
                    # If an edit_file ran successfully, perform finalization checks
                    if (
                        m
                        and result
                        and "exit_code=0" in (result.stdout or "")
                    ):
                        # register applied edit to prevent duplicates
                        try:
                            import hashlib

                            # attempt to extract new_str for applied edit tracking
                            mv = re.search(
                                r"edit_file\(\s*['\"](?P<path>[^'\"]+)['\"]\s*,\s*['\"](?P<old>.*?)['\"]\s*,\s*['\"](?P<new>.*?)['\"]",
                                code,
                                flags=re.DOTALL,
                            )
                            if mv:
                                key = f"{mv.group('path')}:{hashlib.sha1(mv.group('new').encode()).hexdigest()}"
                                self._applied_edits.add(key)
                        except Exception:
                            pass

                        # perform git diff and validation gates (diff/check, py_compile, contamination)
                        try:
                            # gate: ensure git diff is non-empty
                            diff_proc = self.sandbox.execute(
                                "print(get_patch())"
                            )
                            diff_text = (diff_proc.stdout or "").strip()
                            if not diff_text:
                                # nothing changed according to git; skip finalization
                                pass
                            else:
                                # run git diff --check
                                diff_check = self.sandbox.execute(
                                    "print(run_command(command='git diff --check', workdir='/testbed'))"
                                )
                                diff_ok = True
                                diff_out = (
                                    diff_check.stdout
                                    or diff_check.stderr
                                    or ""
                                )
                                if diff_out and "exit_code=0" not in diff_out:
                                    diff_ok = False

                                # get changed files list
                                changed = self.sandbox.execute(
                                    "print(get_changed_files())"
                                )
                                changed_files = (
                                    (changed.stdout or "")
                                    .strip()
                                    .splitlines()
                                )

                                # py_compile and contamination checks
                                py_fail = False
                                contamination = False
                                dup_method = False
                                for cf in changed_files:
                                    cf = cf.strip()
                                    if not cf:
                                        continue
                                    # read file content
                                    cf_read = self.sandbox.execute(
                                        f"print(read_file({('/testbed/' + cf)!r}, start_line=1, end_line=0))"
                                    )
                                    file_text = ""
                                    if cf_read and cf_read.stdout:
                                        mo3 = re.search(
                                            r"stdout:\n(?P<body>.*)\n\nstderr:",
                                            cf_read.stdout,
                                            flags=re.DOTALL,
                                        )
                                        if mo3:
                                            body = mo3.group("body")
                                            kept = []
                                            for ln in body.splitlines():
                                                if re.match(r"^\s*\d+:", ln):
                                                    kept.append(
                                                        re.sub(
                                                            r"^\s*\d+:\s?",
                                                            "",
                                                            ln,
                                                        )
                                                    )
                                            file_text = "\n".join(kept)

                                    # contamination markers check
                                    markers = (
                                        "[READ_FILE_LIMITED]",
                                        "NO_VALID_CODE_BLOCK_FOUND",
                                        "exit_code=",
                                        "stdout:",
                                        "stderr:",
                                        "[TOOL ERROR]",
                                        "[BLOCKED COMMAND]",
                                    )
                                    for mark in markers:
                                        if mark in file_text:
                                            contamination = True
                                            break

                                    # py_compile for .py files
                                    if cf.endswith('.py'):
                                        cr = self.sandbox.execute(
                                            f"print(run_command(command='python -m py_compile {cf}', workdir='/testbed'))"
                                        )
                                        out = cr.stdout or cr.stderr or ""
                                        if out and "exit_code=0" not in out:
                                            py_fail = True
                                            break

                                    # duplicate method detection: if a def appears more than
                                    # once post-edit and did not before, mark dup_method
                                    if cf.endswith('.py'):
                                        # simple detection for def <name>( occurrences
                                        defs = re.findall(
                                            r"^\s*def\s+(?P<name>[A-Za-z0-9_]+)\s*\(",
                                            file_text,
                                            flags=re.MULTILINE,
                                        )
                                        for dname in set(defs):
                                            if defs.count(dname) > 1:
                                                # compare to pre-edit snapshot
                                                pre = self._pre_edit_snapshot.get(
                                                    '/testbed/' + cf, ""
                                                )
                                                pre_defs = (
                                                    re.findall(
                                                        r"^\s*def\s+%s\s*\("
                                                        % re.escape(dname),
                                                        pre,
                                                        flags=re.MULTILINE,
                                                    )
                                                    if pre
                                                    else []
                                                )
                                                if len(pre_defs) < defs.count(
                                                    dname
                                                ):
                                                    dup_method = True
                                                    break
                                    if dup_method or contamination or py_fail:
                                        break

                                if (
                                    not diff_ok
                                    or contamination
                                    or py_fail
                                    or dup_method
                                ):
                                    # if contamination detected, attempt to restore from git
                                    if contamination:
                                        for cf in changed_files:
                                            cf = cf.strip()
                                            if cf:
                                                try:
                                                    self.sandbox.execute(
                                                        f"print(run_command(command='git checkout -- {cf}', workdir='/testbed'))"
                                                    )
                                                except Exception:
                                                    pass
                                        observation = (
                                            f"{observation}\n\n[PATCH_CONTAMINATION_DETECTED] Tool output was written into a file. "
                                            "Reverted contaminated files. Inspect and retry."
                                        )
                                    elif dup_method:
                                        # revert the change and instruct repair
                                        for cf in changed_files:
                                            cf = cf.strip()
                                            if cf:
                                                try:
                                                    self.sandbox.execute(
                                                        f"print(run_command(command='git checkout -- {cf}', workdir='/testbed'))"
                                                    )
                                                except Exception:
                                                    pass
                                        observation = (
                                            f"{observation}\n\n[DUPLICATE_METHOD_DETECTED] Patch introduced duplicate method definitions. "
                                            "Reverted changes. Inspect and avoid duplicate defs."
                                        )
                                    else:
                                        observation = (
                                            f"{observation}\n\n[FINALIZATION_BLOCKED] Patch failed final checks: "
                                            f"diff_ok={diff_ok} py_fail={py_fail} dup_method={dup_method}"
                                        )
                                else:
                                    # lightweight validation passed: attempt to run tests if available
                                    run_tests_res = self.sandbox.execute(
                                        "print(run_tests())"
                                    )
                                    rt_text = (
                                        run_tests_res.stdout
                                        or run_tests_res.stderr
                                        or ""
                                    )
                                    if _detect_test_passed(rt_text):
                                        try:
                                            final_patch = self.sandbox.execute(
                                                "final_answer(get_patch())"
                                            )
                                            if final_patch.final_answer:
                                                return SolutionOutput(
                                                    task_id=str(task_id),
                                                    benchmark=benchmark,
                                                    success=True,
                                                    solution=final_patch.final_answer,
                                                    system_prompt=self.system_prompt,
                                                    iterations=iteration,
                                                    total_requests=total_requests,
                                                    total_input_tokens=total_input_tokens,
                                                    total_output_tokens=total_output_tokens,
                                                    total_time_seconds=(
                                                        time.perf_counter()
                                                        - started
                                                    ),
                                                    steps=steps,
                                                    error=None,
                                                )
                                        except (
                                            Exception
                                        ) as exc:  # noqa: BLE001
                                            print(
                                                f"[DEBUG] Auto-finalization failed: {exc}",
                                                file=sys.stderr,
                                            )
                        except Exception:
                            pass

                # If this was a run_tests step that passed, attempt auto-finalization
                if (
                    benchmark == "swebench"
                    and final_answer is None
                    and (
                        "run_tests(" in sandbox_input
                        or (
                            "run_command(" in sandbox_input
                            and "test" in sandbox_input.lower()
                        )
                    )
                ):
                    if _detect_test_passed(observation):
                        try:
                            # Before finalizing, run finalization gates
                            patch_result = self.sandbox.execute("get_patch()")
                            patch_text = (patch_result.stdout or "").strip()
                            # gate 1: patch must be non-empty
                            if not patch_text:
                                print(
                                    "[DEBUG] get_patch returned empty; skipping finalization",
                                    file=sys.stderr,
                                )
                            else:
                                # gate 2: git diff --check
                                diff_check = self.sandbox.execute(
                                    "print(run_command(command='git diff --check', workdir='/testbed'))"
                                )
                                diff_ok = True
                                diff_out = (
                                    diff_check.stdout
                                    or diff_check.stderr
                                    or ""
                                )
                                if diff_out and "exit_code=0" not in diff_out:
                                    diff_ok = False

                                # gate 3: ensure no backup files like *.orig or *.bak
                                find_backups = self.sandbox.execute(
                                    "print(run_command(command=\"find /testbed -name '*.orig' -o -name '*.bak' -print -quit\", workdir='/testbed'))"
                                )
                                has_backups = bool(
                                    (
                                        find_backups.stdout
                                        or find_backups.stderr
                                        or ""
                                    ).strip()
                                )

                                # gate 4: py_compile all changed .py files
                                changed = self.sandbox.execute(
                                    "print(run_command(command='git diff --name-only', workdir='/testbed'))"
                                )
                                changed_files = (
                                    (changed.stdout or "")
                                    .strip()
                                    .splitlines()
                                )
                                py_fail = False
                                for cf in changed_files:
                                    cf = cf.strip()
                                    if not cf or not cf.endswith('.py'):
                                        continue
                                    cr = self.sandbox.execute(
                                        f"print(run_command(command='python -m py_compile {cf}', workdir='/testbed'))"
                                    )
                                    out = cr.stdout or cr.stderr or ""
                                    if out and "exit_code=0" not in out:
                                        py_fail = True
                                        break

                                # If any gate fails, skip finalization and surface details
                                if not diff_ok or has_backups or py_fail:
                                    observation = (
                                        f"{observation}\n\n[FINALIZATION_BLOCKED] "
                                        "Patch failed final checks: "
                                        f"diff_ok={diff_ok} has_backups={has_backups} py_fail={py_fail}"
                                    )
                                else:
                                    # clean up backup files before finalizing
                                    if has_backups:
                                        self.sandbox.execute(
                                            "print(run_command(command=\"find /testbed -name '*.orig' -o -name '*.bak' -exec rm -f {} +\", workdir='/testbed'))"
                                        )
                                    # return the patch as the final answer
                                    try:
                                        final_patch = self.sandbox.execute(
                                            "final_answer(get_patch())"
                                        )
                                        if final_patch.final_answer:
                                            return SolutionOutput(
                                                task_id=str(task_id),
                                                benchmark=benchmark,
                                                success=True,
                                                solution=final_patch.final_answer,
                                                system_prompt=self.system_prompt,
                                                iterations=iteration,
                                                total_requests=total_requests,
                                                total_input_tokens=total_input_tokens,
                                                total_output_tokens=total_output_tokens,
                                                total_time_seconds=(
                                                    time.perf_counter()
                                                    - started
                                                ),
                                                steps=steps,
                                                error=None,
                                            )
                                    except Exception as exc:  # noqa: BLE001
                                        print(
                                            f"[DEBUG] Auto-finalization failed: {exc}",
                                            file=sys.stderr,
                                        )
                        except Exception as exc:  # noqa: BLE001
                            print(
                                f"[DEBUG] Auto-finalization failed: {exc}",
                                file=sys.stderr,
                            )

            observation = self._truncate_observation(
                observation,
                max_len=max_observation_chars,
                sandbox_input=sandbox_input,
            )
            if fmt != "python_fenced" and code is not None:
                observation = f"[FORMAT CONVERTED: {fmt}]\n" + observation

            if (
                final_answer is not None
                and benchmark == "swebench"
                and not self._looks_like_patch(final_answer)
            ):
                rejection_note = (
                    "[FINAL ANSWER REJECTED] SWE-bench final_answer must be "
                    "a raw git patch containing diff markers. Continue "
                    "debugging and only submit get_patch() after tests pass."
                )
                observation = (
                    f"{observation}\n\n{rejection_note}"
                    if observation
                    else rejection_note
                )

            steps.append(
                StepMetrics(
                    step=iteration,
                    input_tokens=tokens_in,
                    output_tokens=tokens_out,
                    request_time_ms=time_ms,
                    api_url=self.llm_client.provider_url,
                    model_name=self.model_name,
                    llm_output=response_raw,
                    sandbox_input=sandbox_input,
                    sandbox_output=observation,
                    retries=retries,
                )
            )

            if (
                final_answer is not None
                and benchmark == "swebench"
                and not self._looks_like_patch(final_answer)
            ):
                continue

            if final_answer is not None:
                return SolutionOutput(
                    task_id=str(task_id),
                    benchmark=benchmark,
                    success=True,
                    solution=final_answer,
                    system_prompt=self.system_prompt,
                    iterations=iteration,
                    total_requests=total_requests,
                    total_input_tokens=total_input_tokens,
                    total_output_tokens=total_output_tokens,
                    total_time_seconds=time.perf_counter() - started,
                    steps=steps,
                    error=None,
                )

        return SolutionOutput(
            task_id=str(task_id),
            benchmark=benchmark,
            success=False,
            solution=last_candidate_code,
            system_prompt=self.system_prompt,
            iterations=len(steps),
            total_requests=total_requests,
            total_input_tokens=total_input_tokens,
            total_output_tokens=total_output_tokens,
            total_time_seconds=time.perf_counter() - started,
            steps=steps,
            error="max iterations reached",
        )
