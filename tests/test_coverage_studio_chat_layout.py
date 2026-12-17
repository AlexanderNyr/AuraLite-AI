"""Chat tab splitter sizing and stop delegation helpers."""
from __future__ import annotations

import os
import time
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from tests._integration import require  # noqa: E402

require("PySide6.QtCore")

from auralite.studio.qt.tab_chat import ChatTab  # noqa: E402


def test_fit_extras_uses_half_space_when_section_open_and_minimum_when_closed():
    sizes = []
    def page(opened):
        return SimpleNamespace(
            splitter=SimpleNamespace(sizes=lambda: [100, 100], isVisible=lambda: True,
                                     setSizes=sizes.append),
            agent_section=SimpleNamespace(button=SimpleNamespace(isChecked=lambda: opened)),
            insights_section=SimpleNamespace(button=SimpleNamespace(isChecked=lambda: False)),
            extras=SimpleNamespace(minimumHeight=lambda: 24), _fit_pending=True,
        )

    closed = page(False)
    ChatTab._fit_extras(closed)  # type: ignore[arg-type]
    assert closed._fit_pending is False and sizes[-1] == [176, 24]
    opened = page(True)
    ChatTab._fit_extras(opened)  # type: ignore[arg-type]
    assert opened._fit_pending is False and sizes[-1] == [100, 100]


def test_stop_signals_active_job_and_agent():
    stopped = []
    event = SimpleNamespace(set=lambda: stopped.append("job"))
    agent = SimpleNamespace(stop=lambda: stopped.append("agent"))
    ChatTab.stop(SimpleNamespace(job=SimpleNamespace(stop_event=event), agent=agent))  # type: ignore[arg-type]
    assert stopped == ["job", "agent"]


def test_send_agent_work_stops_on_first_piece_and_always_cleans_up(monkeypatch):
    events = []

    class Signal:
        def connect(self, _callback):
            pass

        def emit(self, _value):
            events.append("piece")

    class InlineJob:
        def __init__(self, _name, work, _parent):
            self.work = work
            self.progress = Signal()
            self.finished = Signal()
            self.failed = Signal()
            self.stop_event = SimpleNamespace(is_set=lambda: True)

        def start(self):
            self.work(self)

    class Agent:
        def run_streaming(self, _text, *, history):
            assert history == []
            yield "partial"

        def cleanup(self):
            events.append("cleanup")

    monkeypatch.setattr("auralite.studio.qt.tab_chat.Job", InlineJob)
    agent = Agent()
    page = SimpleNamespace(
        input=SimpleNamespace(toPlainText=lambda: "hello", clear=lambda: None),
        send_button=SimpleNamespace(isEnabled=lambda: True),
        agent_mode=SimpleNamespace(isChecked=lambda: True),
        _make_agent=lambda: agent,
        studio=SimpleNamespace(begin=lambda *_args, **_kwargs: True,
                               engine=object()),
        messages=[], max_tokens=SimpleNamespace(value=lambda: 10),
        temperature=SimpleNamespace(value=lambda: 0.5),
        template=SimpleNamespace(currentData=lambda: "chatml"),
        system=SimpleNamespace(text=lambda: ""), text_mode=lambda: False,
        log_line=lambda *_args: None, _update_buttons=lambda: None, render=lambda: None,
        _progress=lambda *_args: None, _done=lambda *_args: None,
        _failed=lambda *_args: None, timer=SimpleNamespace(start=lambda: None),
    )
    ChatTab.send(page)  # type: ignore[arg-type]
    assert events == ["cleanup"]


def test_done_drops_agent_sandbox_when_agent_mode_is_off():
    dropped = []
    page = SimpleNamespace(
        timer=SimpleNamespace(stop=lambda: None),
        job=SimpleNamespace(stop_event=SimpleNamespace(is_set=lambda: False)),
        agent=object(), agent_mode=SimpleNamespace(isChecked=lambda: False),
        log_line=lambda *_args: None, _drop_sandbox=lambda: dropped.append(True),
        reply="", messages=[], studio=SimpleNamespace(end=lambda **_kw: None),
        render=lambda: None, _started=time.time(), _pieces=0,
        speed=SimpleNamespace(setText=lambda _text: None), _update_buttons=lambda: None,
    )
    ChatTab._done(page, None)  # type: ignore[arg-type]
    assert dropped == [True]
