from student.orchestrator import Orchestrator
import re


def test_extract_path_regex():
    text = "/testbed/foo/bar/baz.py:123 def fn():"
    m = re.search(r"(/testbed/[\w/\-._]+\.py):([0-9]+)", text)
    assert m
    assert m.group(1).endswith("baz.py")
    assert m.group(2) == "123"
