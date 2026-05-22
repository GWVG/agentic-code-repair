"""Extract executable Python code from diverse LLM output formats."""

from __future__ import annotations

import json
import re
from typing import Any, Dict, Optional, Tuple

NO_VALID_CODE_BLOCK_FOUND = """NO_VALID_CODE_BLOCK_FOUND:
Your previous response did not contain an executable Python code block.
Respond with exactly one Python code block ending with <end_code>.
Do not write prose after the code block."""


def strip_thinking_blocks(text: str) -> str:
    """Remove hidden chain-of-thought style <think> blocks."""
    if not text:
        return text
    cleaned = re.sub(
        r"<think>.*?</think>",
        "",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    cleaned = re.sub(
        r"<think>.*",
        "",
        cleaned,
        flags=re.DOTALL | re.IGNORECASE,
    )
    return cleaned.strip()


def _to_python_literal(value: Any) -> str:
    """Return a Python-safe literal representation for generated code."""
    return repr(value)


def _convert_xml_invoke(llm_output: str) -> Optional[str]:
    """Convert Anthropic-style XML tool calls into executable Python.

    Expected input shape:
    - <invoke name="tool_name">...</invoke>
    - Nested <parameter name="x">value</parameter> entries
    """
    invoke_pattern = re.compile(
        r"<invoke\s+name=\"(?P<name>[\w_]+)\">(?P<body>.*?)</invoke>",
        re.DOTALL,
    )
    param_pattern = re.compile(
        r"<parameter\s+name=\"(?P<name>[\w_]+)\">(?P<value>.*?)</parameter>",
        re.DOTALL,
    )
    match = invoke_pattern.search(llm_output)
    if not match:
        return None
    tool_name = match.group("name")
    body = match.group("body")
    params: Dict[str, str] = {}
    for p in param_pattern.finditer(body):
        params[p.group("name")] = p.group("value").strip()
    args_str = ", ".join(
        f"{k}={_to_python_literal(v)}" for k, v in params.items()
    )
    return f"result = {tool_name}({args_str})\nprint(result)"


def _convert_tool_call_json(llm_output: str) -> Optional[str]:
    """Convert Hermes/OpenAI-style `<tool_call>{...}</tool_call>` blocks.

    The extracted payload must include:
    - `name`: tool function name
    - `arguments`: JSON object of keyword arguments
    """
    match = re.search(
        r"<tool_call>(?P<payload>.*?)</tool_call>",
        llm_output,
        re.DOTALL,
    )
    if not match:
        return None
    payload = match.group("payload").strip()
    try:
        data = json.loads(payload)
    except json.JSONDecodeError:
        return None

    name = data.get("name")
    arguments = data.get("arguments", {})
    if not isinstance(name, str) or not isinstance(arguments, dict):
        return None
    return (
        f"args = {repr(arguments)}\n"
        f"result = {name}(**args)\n"
        "print(result)"
    )


def _convert_react(llm_output: str) -> Optional[str]:
    """Convert simple ReAct `Action` / `Action Input` text into Python."""
    action_match = re.search(
        r"^Action:\s*(.+)$",
        llm_output,
        flags=re.MULTILINE,
    )
    input_match = re.search(
        r"^Action Input:\s*(.+)$", llm_output, flags=re.MULTILINE
    )
    if not action_match or not input_match:
        return None

    action = action_match.group(1).strip()
    action_input = input_match.group(1).strip()

    kwargs: Dict[str, Any]
    try:
        parsed = json.loads(action_input)
        kwargs = parsed if isinstance(parsed, dict) else {"value": parsed}
    except json.JSONDecodeError:
        kwargs = {"input": action_input}

    return (
        f"args = {repr(kwargs)}\n"
        f"result = {action}(**args)\n"
        "print(result)"
    )


def extract_code(llm_output: str) -> Tuple[Optional[str], str]:
    """Extract code and return `(code, format_used)`.

    Priority:
    1) ```python ... ``` (optionally followed by <end_code>)
    2) ``` ... ```
    3) Anthropic XML invoke
    4) Hermes JSON <tool_call> ...
    5) ReAct Action / Action Input

    Returns:
        Tuple[Optional[str], str]:
            - Extracted/transformed code, or None when no format matched.
            - A short format tag used by the orchestrator for observability.
    """
    cleaned = strip_thinking_blocks(llm_output)
    before_end = re.split(
        r"<end_code>",
        cleaned,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]

    fenced_blocks = re.findall(
        r"```(?P<lang>[^\n`]*)\n?(?P<code>.*?)(?:```|$)",
        before_end,
        flags=re.DOTALL,
    )
    for lang, code in fenced_blocks:
        if lang.strip().lower() == "python":
            return code.strip(), "python_fenced"

    if fenced_blocks:
        return fenced_blocks[0][1].strip(), "plain_fenced"

    xml_code = _convert_xml_invoke(before_end)
    if xml_code:
        return xml_code, "xml_invoke"

    hermes_code = _convert_tool_call_json(before_end)
    if hermes_code:
        return hermes_code, "tool_call_json"

    react_code = _convert_react(before_end)
    if react_code:
        return react_code, "react"

    return None, "none"
