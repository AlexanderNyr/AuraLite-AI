"""Edge cases for tool parsing, safe arithmetic and dispatch error handling."""
from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from auralite.agent import tools


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("-2 + +3", 1),
        ("7 - 2 * 3", 1),
        ("8 / 2 + 8 // 3 + 8 % 3", 8.0),
        ("2 ** 8", 256),
        ("sqrt(81) + floor(2.9) + ceil(1.1)", 13),
        ("round(2.5) + int(3.9) + float(1)", 6.0),
        ("max(2, 5) + min(1, 3) + abs(-2)", 8),
        ("sum([1, 2, 3])", 6),
    ],
)
def test_safe_calculator_supported_operations(expression, expected):
    assert tools.safe_calculate(expression) == expected


def test_safe_calculator_math_constants_complex_values_and_nested_lists():
    assert tools.safe_calculate("pi") == math.pi
    assert tools.safe_calculate("e + tau") == math.e + math.tau
    assert tools.safe_calculate("inf") == math.inf
    assert math.isnan(tools.safe_calculate("nan"))
    result = tools.safe_calculate("(1, 2, [3, 4])")
    assert result == [1, 2, [3, 4]]
    assert tools.safe_calculate("j * j") == -1


@pytest.mark.parametrize(
    ("expression", "message"),
    [
        ("", "empty expression"),
        ("x", "unknown name"),
        ("True", "unsupported constant"),
        ("~1", "unsupported unary operator"),
        ("1 << 2", "unsupported binary operator"),
        ("2 ** 10001", "exponent too large"),
        ("factorial(10001)", "argument too large"),
        ("math.sqrt(4)", "only direct calls"),
        ("sqrt(x=4)", "only direct calls"),
        ("not_a_function(1)", "unknown function"),
        ("1 < 2", "unsupported expression element"),
        ("+" * 65 + "1", "nested too deeply"),
        ("1+" * 121 + "1", "expression too complex"),
        ("1" * 501, "expression too long"),
    ],
)
def test_safe_calculator_rejects_unsafe_or_excessive_input(expression, message):
    with pytest.raises(ValueError, match=message):
        tools.safe_calculate(expression)


def test_tool_result_text_and_calculation_error_translation():
    assert tools.ToolResult.ok("value").to_text() == "value"
    assert tools.ToolResult.fail("bad input").to_text() == "[ERROR] bad input"

    syntax = tools.dispatch_tool("calculate", {"expression": "1 +"}, object())
    assert not syntax.success and "invalid syntax" in syntax.error
    zero = tools.dispatch_tool("calculate", {"expression": "1 / 0"}, object())
    assert not zero.success and "ZeroDivisionError" in zero.error
    invalid = tools.dispatch_tool("calculate", {"expression": "unknown"}, object())
    assert not invalid.success and "unknown name" in invalid.error
    good = tools.dispatch_tool("calculate", {"expression": "sqrt(16)"}, object())
    assert good.success and good.output == "4.0"


def test_python_shell_and_install_wrapper_statuses():
    class FakeSandbox:
        def __init__(self, result):
            self.result = result

        def run_python(self, _code):
            return self.result

        def run_shell(self, _command):
            return self.result

        def install_package(self, _package):
            return self.result

    def result(*, stdout="", blocked=False, success=True):
        return SimpleNamespace(
            combined_output=lambda: stdout,
            blocked=blocked,
            success=success,
        )

    blocked = result(stdout="blocked by policy", blocked=True, success=False)
    for name, args in (("python", {"code": "x"}), ("shell", {"command": "x"}),
                       ("install", {"package": "x"})):
        dispatched = tools.dispatch_tool(name, args, FakeSandbox(blocked))
        assert not dispatched.success and "blocked by policy" in dispatched.error

    failed = result(stdout="script failed", success=False)
    assert tools.dispatch_tool("python", {"code": "x"}, FakeSandbox(failed)).success is False
    assert tools.dispatch_tool("shell", {"command": "x"}, FakeSandbox(failed)).success is False
    installed = tools.dispatch_tool("install", {"package": "x"}, FakeSandbox(result())).output
    assert installed == "Installed."
    installed_text = tools.dispatch_tool(
        "install", {"package": "x"}, FakeSandbox(result(stdout="done"))
    )
    assert installed_text.success and installed_text.output == "done"


def test_file_tool_wrapper_errors_and_successes():
    class FakeSandbox:
        def write_file(self, _filename, _content):
            return SimpleNamespace(error="write denied", stdout="")

        def read_file(self, _filename):
            return SimpleNamespace(error="missing", stdout="")

        def list_files(self, _directory):
            return SimpleNamespace(error="not a directory", stdout="")

    sandbox = FakeSandbox()
    assert tools.dispatch_tool("write_file", {"filename": "x", "content": "y"}, sandbox).error == "write denied"
    assert tools.dispatch_tool("read_file", {"filename": "x"}, sandbox).error == "missing"
    assert tools.dispatch_tool("list_files", {"directory": "."}, sandbox).error == "not a directory"

    sandbox.write_file = lambda *_args: SimpleNamespace(error="", stdout="written")
    sandbox.read_file = lambda *_args: SimpleNamespace(error="", stdout="content")
    sandbox.list_files = lambda *_args: SimpleNamespace(error="", stdout="file.py")
    assert tools.dispatch_tool("write_file", {"filename": "x", "content": "y"}, sandbox).output == "written"
    assert tools.dispatch_tool("read_file", {"filename": "x"}, sandbox).output == "content"
    assert tools.dispatch_tool("list_files", {}, sandbox).output == "file.py"


def test_dispatch_reports_argument_and_handler_errors(monkeypatch):
    missing = tools.dispatch_tool("calculate", {}, object())
    assert not missing.success and "Tool argument error" in missing.error

    def crash(_sandbox):
        raise RuntimeError("deliberate handler error")

    monkeypatch.setitem(
        tools.TOOL_REGISTRY,
        "explode",
        tools.ToolDef("explode", "test", {}, crash),
    )
    failed = tools.dispatch_tool("explode", {}, object())
    assert not failed.success and "deliberate handler error" in failed.error


def test_parse_unknown_tool_attributes_and_empty_body():
    calls = tools.parse_tool_calls(
        '<tool name="unknown" extra="yes">payload</tool>'
        '<tool name="python"></tool>'
    )
    assert calls[0] == {
        "name": "unknown",
        "args": {"extra": "yes", "content": "payload"},
        "body": "payload",
    }
    assert calls[1] == {"name": "python", "args": {}, "body": ""}


def test_build_prompt_skips_unknown_tools_and_web_search_fallbacks(monkeypatch):
    prompt = tools.build_system_prompt(["not-registered", "calculate"])
    assert "<tool name=\"calculate\">" in prompt
    assert "not-registered" not in prompt

    monkeypatch.setattr("auralite.web_tools.build_web_context", lambda *_a, **_k: "")
    no_results = tools.dispatch_tool("web_search", {"query": "x"}, object())
    assert no_results.success and no_results.output == "No results found."

    def fail_search(*_args, **_kwargs):
        raise OSError("offline")

    monkeypatch.setattr("auralite.web_tools.build_web_context", fail_search)
    result = tools.dispatch_tool("web_search", {"query": "x"}, object())
    assert not result.success and result.error == "offline"
