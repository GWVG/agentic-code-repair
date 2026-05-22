"""Tests for `student.code_extractor`.

These tests verify that the extractor can handle the output formats the agent
expects from different LLM providers.
"""

from student.code_extractor import extract_code


class TestExtractCode:
    def test_python_fenced_code_block(self) -> None:
        code, fmt = extract_code(
            """```python
x = 1
print(x)
```"""
        )

        assert fmt == "python_fenced"
        assert code == "x = 1\nprint(x)"

    def test_plain_fenced_code_block(self) -> None:
        code, fmt = extract_code(
            """```
y = 2
print(y)
```"""
        )

        assert fmt == "plain_fenced"
        assert code == "y = 2\nprint(y)"

    def test_xml_invoke_format(self) -> None:
        code, fmt = extract_code(
            """<invoke name="read_file">
  <parameter name="filepath">/tmp/test.py</parameter>
  <parameter name="start_line">1</parameter>
  <parameter name="end_line">10</parameter>
</invoke>"""
        )

        assert fmt == "xml_invoke"
        assert code == (
            "result = read_file(filepath='/tmp/test.py', start_line='1', "
            "end_line='10')\nprint(result)"
        )

    def test_tool_call_json_format(self) -> None:
        code, fmt = extract_code(
            (
                "<tool_call>{\"name\":\"run_tests\",\"arguments\":"
                "{\"solution_code\":\"print('hi')\",\"test_list\":[]}}"
                "</tool_call>"
            )
        )

        assert fmt == "tool_call_json"
        assert code == (
            "args = {'solution_code': \"print('hi')\", 'test_list': []}\n"
            "result = run_tests(**args)\nprint(result)"
        )

    def test_react_format(self) -> None:
        code, fmt = extract_code(
            """Thought: use a tool
Action: search_code
Action Input: {"pattern": "foo", "file_pattern": "*.py"}"""
        )

        assert fmt == "react"
        assert code == (
            "args = {'pattern': 'foo', 'file_pattern': '*.py'}\n"
            "result = search_code(**args)\nprint(result)"
        )

    def test_no_code_found(self) -> None:
        code, fmt = extract_code(
            "Just an explanation, no executable code here."
        )

        assert fmt == "none"
        assert code is None
