"""Optional evaluator import and chat-evaluation early/error paths."""
from __future__ import annotations

import builtins
from types import SimpleNamespace

from auralite.gui.tabs import evaluation
from auralite.gui.tabs.evaluation import EvaluationTabMixin


def test_missing_optional_lm_eval_shows_install_hint(monkeypatch):
    original = builtins.__import__
    shown = []

    def importer(name, *args, **kwargs):
        if name == "auralite.evaluation":
            raise ImportError("optional package missing")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", importer)
    monkeypatch.setattr(evaluation.ttk, "Label", lambda *args, **kwargs: SimpleNamespace(pack=lambda **kw: shown.append(kw)))
    page = SimpleNamespace(tab_eval=object(), _build_chat_eval_frame=lambda _tab: None)
    EvaluationTabMixin._build_evaluation_tab(page)
    assert shown


def test_chat_evaluation_no_model_or_cancelled_picker_returns(monkeypatch):
    warnings = []
    monkeypatch.setattr(evaluation.messagebox, "showwarning", lambda *args: warnings.append(args))
    page = SimpleNamespace(engine=SimpleNamespace(model=None))
    EvaluationTabMixin._run_chat_eval(page)
    assert warnings

    monkeypatch.setattr(evaluation.filedialog, "askopenfilename", lambda **_kw: "")
    page = SimpleNamespace(
        engine=SimpleNamespace(model=object()),
        chat_eval_limit_var=SimpleNamespace(get=lambda: ""),
    )
    EvaluationTabMixin._run_chat_eval(page)


def test_chat_evaluation_worker_reports_error_and_clears_table(monkeypatch):
    errors, deleted, states, statuses = [], [], [], []

    class InlineThread:
        def __init__(self, *, target, daemon):
            self.target = target

        def start(self):
            self.target()

    monkeypatch.setattr(evaluation.threading, "Thread", InlineThread)
    monkeypatch.setattr(evaluation.filedialog, "askopenfilename", lambda **_kw: "dialogs.jsonl")
    table = SimpleNamespace(get_children=lambda: ["old"], delete=deleted.append)
    button = SimpleNamespace(config=lambda **kw: states.append(kw))
    status = SimpleNamespace(config=lambda **kw: statuses.append(kw))
    root = SimpleNamespace(after=lambda _delay, callback: callback())
    page = SimpleNamespace(
        engine=SimpleNamespace(model=object(), evaluate_chat=lambda **_kw: (_ for _ in ()).throw(RuntimeError("bad data"))),
        chat_eval_limit_var=SimpleNamespace(get=lambda: "5"),
        chat_eval_btn=button, chat_eval_table=table, chat_eval_status=status, root=root,
        report_error=lambda *args, **kwargs: errors.append(args),
    )
    EvaluationTabMixin._run_chat_eval(page)
    assert deleted == ["old"] and errors
    assert any(state.get("state") == evaluation.tk.NORMAL for state in states)
    assert statuses[-1]["text"] == "Status: failed"
