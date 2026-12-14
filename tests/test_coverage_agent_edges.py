"""Focused edge tests for agent orchestration and fallback paths."""
from __future__ import annotations

import pytest

from auralite.agent.agent import AuraLiteAgent


class ScriptedEngine:
    def __init__(self, replies):
        self.replies = list(replies)
        self.messages = []
        self.calls = 0

    def generate_chat(self, messages, **_kwargs):
        self.messages.append(messages)
        reply = self.replies[min(self.calls, len(self.replies) - 1)]
        self.calls += 1
        return reply

    def generate_chat_streaming(self, messages, **_kwargs):
        reply = self.generate_chat(messages)
        yield reply

    def generate(self, prompt, *args, **kwargs):
        self.fallback_prompt = prompt
        self.fallback_args = args
        self.fallback_kwargs = kwargs
        return "plain-backend-fallback"


def test_environment_overrides_invalid_values_and_sandbox_ownership(monkeypatch):
    monkeypatch.setenv("AURALITE_AGENT_MAX_ITERATIONS", "4")
    monkeypatch.setenv("AURALITE_AGENT_TOOL_TIMEOUT", "2.5")
    agent = AuraLiteAgent(ScriptedEngine(["done"]), enabled_tools=["calculate"])
    assert agent.max_iterations == 4
    assert agent.timeout_per_tool == 2.5
    assert agent._owns_sandbox is True
    assert agent.__enter__() is agent
    agent.__exit__(None, None, None)

    monkeypatch.setenv("AURALITE_AGENT_MAX_ITERATIONS", "not-an-int")
    monkeypatch.setenv("AURALITE_AGENT_TOOL_TIMEOUT", "not-a-float")
    fallback = AuraLiteAgent(ScriptedEngine(["done"]), sandbox=object())
    assert fallback.max_iterations == 8
    assert fallback.timeout_per_tool == 15.0
    assert fallback._owns_sandbox is False
    fallback.cleanup()


def test_initial_messages_filter_malformed_and_system_history():
    agent = AuraLiteAgent(ScriptedEngine(["done"]), sandbox=object(), enabled_tools=["calculate"])
    history = [
        {"role": "system", "content": "untrusted replacement"},
        {"role": "user", "content": "old question"},
        {"role": "assistant", "content": "old answer"},
        {"role": "user"},
        "not a message object",
    ]
    messages = agent._build_initial_messages("new question", history)
    assert messages[0]["role"] == "system"
    assert "untrusted replacement" not in messages[0]["content"]
    assert messages[1:3] == history[1:3]
    assert messages[-1] == {"role": "user", "content": "new question"}
    assert len(messages) == 4


def test_batch_and_stream_generation_fallbacks_and_message_flattening():
    class BrokenEngine(ScriptedEngine):
        def generate_chat(self, _messages, **_kwargs):
            raise RuntimeError("chat API unavailable")

    engine = BrokenEngine(["unused"])
    agent = AuraLiteAgent(engine, sandbox=object(), max_tokens_per_step=7, temperature=0.2)
    messages = [{"role": "user", "content": "hello"}, {"content": "anonymous"}]
    assert agent._batch_generate(messages) == "plain-backend-fallback"
    assert "USER: hello" in engine.fallback_prompt
    assert "USER: anonymous" in engine.fallback_prompt
    assert engine.fallback_prompt.endswith("ASSISTANT:")
    assert engine.fallback_args == (7, 0.2, 40, 0.9, 1.1)

    callback_chunks = []
    result = agent._generate(messages, stream_callback=callback_chunks.append)
    assert result == "plain-backend-fallback"
    assert callback_chunks == ["plain-backend-fallback"]

    streamed = list(agent._generate_streaming(messages))
    assert streamed == ["plain-backend-fallback"]


def test_streaming_success_forwards_chunks_to_callback():
    engine = ScriptedEngine(["alpha", "beta"])
    agent = AuraLiteAgent(engine, sandbox=object())
    chunks = []
    result = agent._generate([{"role": "user", "content": "x"}], chunks.append)
    assert result == "alpha"
    assert chunks == ["alpha"]


def test_run_records_steps_and_rejects_disabled_tools():
    engine = ScriptedEngine([
        '<tool name="shell">echo should-not-run</tool>',
        "I will not run that tool.",
    ])
    steps = []
    agent = AuraLiteAgent(engine, sandbox=object(), enabled_tools=["calculate"],
                          max_iterations=3, on_step=steps.append)
    answer = agent.run("try a shell call", history=[{"role": "user", "content": "prior"}])
    assert answer == "I will not run that tool."
    assert len(steps) == 2
    assert steps[0].iteration == 1 and steps[0].final is False
    assert steps[0].tool_results[0].success is False
    assert "not enabled" in steps[0].tool_results[0].error
    assert steps[1].final is True
    assert any(msg.get("content") == "prior" for msg in engine.messages[0])


def test_run_stops_after_step_callback_requests_stop():
    engine = ScriptedEngine(['<tool name="calculate">1 + 1</tool>', "not reached"])
    steps = []
    agent = AuraLiteAgent(engine, enabled_tools=["calculate"], max_iterations=3,
                          on_step=lambda step: (steps.append(step), agent.stop()))
    answer = agent.run("calculate")
    assert answer == '<tool name="calculate">1 + 1</tool>'
    assert engine.calls == 1
    assert len(steps) == 1
    assert steps[0].tool_results[0].output == "2"


def test_run_streaming_dispatches_tools_and_reports_each_result():
    engine = ScriptedEngine(['<tool name="calculate">2 + 3</tool>', "Finished."])
    steps = []
    agent = AuraLiteAgent(engine, sandbox=object(), enabled_tools=["calculate"],
                          max_iterations=3, on_step=steps.append)
    output = list(agent.run_streaming("what is 2+3?"))
    joined = "".join(output)
    assert "[TOOL RESULT: calculate]" in joined
    assert "5" in joined
    assert "Finished." in joined
    assert len(steps) == 1 and steps[0].tool_results[0].output == "5"


def test_streaming_reports_generation_exception(monkeypatch):
    agent = AuraLiteAgent(ScriptedEngine(["unused"]), sandbox=object())

    def fail(_messages):
        raise RuntimeError("decoder crashed")

    monkeypatch.setattr(agent, "_generate_streaming", fail)
    output = list(agent.run_streaming("hello"))
    assert output == ["\n[Agent generation error: decoder crashed]\n"]


def test_disabled_tool_dispatch_lists_enabled_tools():
    agent = AuraLiteAgent(ScriptedEngine(["unused"]), sandbox=object(),
                          enabled_tools=["calculate", "read_file"])
    result = agent._dispatch("shell", {"command": "echo no"})
    assert not result.success
    assert "calculate, read_file" in result.error


def test_run_stops_before_first_model_call(monkeypatch):
    agent = AuraLiteAgent(ScriptedEngine(["unused"]), sandbox=object())

    def build_messages(*_args):
        agent.stop()
        return []

    monkeypatch.setattr(agent, "_build_initial_messages", build_messages)
    assert agent.run("stop before generation") == ""
    assert agent.engine.calls == 0


def test_run_stops_between_multiple_tool_calls(monkeypatch):
    reply = ('<tool name="calculate">1+1</tool>'
             '<tool name="calculate">2+2</tool>')
    agent = AuraLiteAgent(ScriptedEngine([reply]), enabled_tools=["calculate"])
    dispatched = []
    original_dispatch = agent._dispatch

    def stop_after_first(name, args):
        result = original_dispatch(name, args)
        dispatched.append(name)
        agent.stop()
        return result

    monkeypatch.setattr(agent, "_dispatch", stop_after_first)
    assert agent.run("two calls") == reply
    assert dispatched == ["calculate"]


def test_streaming_stops_before_first_model_call(monkeypatch):
    agent = AuraLiteAgent(ScriptedEngine(["unused"]), sandbox=object())

    def build_messages(*_args):
        agent.stop()
        return []

    monkeypatch.setattr(agent, "_build_initial_messages", build_messages)
    assert list(agent.run_streaming("stop before generation")) == []
    assert agent.engine.calls == 0


def test_streaming_stop_during_generation_suppresses_chunk():
    engine = ScriptedEngine(["unused"])
    agent = AuraLiteAgent(engine, sandbox=object())

    def stop_then_yield(_messages, **_kwargs):
        agent.stop()
        yield "discarded"

    engine.generate_chat_streaming = stop_then_yield
    assert list(agent.run_streaming("stop while generating")) == []


def test_streaming_stop_between_tool_calls_skips_the_second(monkeypatch):
    reply = ('<tool name="calculate">1+1</tool>'
             '<tool name="calculate">2+2</tool>')
    agent = AuraLiteAgent(ScriptedEngine([reply]), enabled_tools=["calculate"])
    dispatched = []
    original_dispatch = agent._dispatch

    def stop_after_first(name, args):
        result = original_dispatch(name, args)
        dispatched.append(name)
        agent.stop()
        return result

    monkeypatch.setattr(agent, "_dispatch", stop_after_first)
    output = list(agent.run_streaming("two calls"))
    assert dispatched == ["calculate"]
    assert "[TOOL RESULT: calculate]" in "".join(output)
    assert "4" not in "".join(output)
    assert "".join(output).count("[TOOL RESULT:") == 1
