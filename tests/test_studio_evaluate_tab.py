"""2.29.1: the Studio's Evaluate tab — a chat model on dialogs, and the benchmarks.

`auralite/studio/qt/tab_evaluate.py` was at 94 % after the Audio and Train suites, and its
missing lines were the two paths a person takes when something is incomplete: dialogs that
are not there, a benchmark suite that is not installed. Both are dialogs and a check, so they
are cheap to drive — with the engine's own two entry points replaced, so nothing downloads.
"""
from __future__ import annotations

import json
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from tests._integration import require  # noqa: E402

QtWidgets = require("PySide6.QtWidgets")

pytestmark = pytest.mark.studio


@pytest.fixture(scope="module")
def qapp():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    yield app


@pytest.fixture(scope="module")
def dialogs():
    from auralite.studio.qt import common
    seen: dict[str, list] = {"error": [], "inform": [], "confirm": []}
    answers = {"confirm": True, "save": "", "open": "", "dir": ""}
    common.DIALOGS.update(
        error=lambda friendly: seen["error"].append(friendly),
        inform=lambda title, text: seen["inform"].append((title, text)),
        confirm=lambda title, text: seen["confirm"].append((title, text)) or answers["confirm"],
        save=lambda title: answers["save"], open=lambda title: answers["open"],
        dir=lambda title: answers["dir"])
    seen["answers"] = answers                       # type: ignore[assignment]
    yield seen
    common.DIALOGS.clear()


@pytest.fixture(autouse=True)
def fresh_log(dialogs):
    for key in ("error", "inform", "confirm"):
        dialogs[key].clear()
    dialogs["answers"].update(confirm=True, save="", open="", dir="")
    yield


@pytest.fixture(scope="module")
def window(qapp, tmp_path_factory, dialogs):
    from auralite.engine import AuraLiteEngine, ModernTransformer
    from auralite.engine.tokenizers import CharTokenizer
    from auralite.studio.qt import common, tab_evaluate
    from auralite.studio.qt.window import MainWindow
    from auralite.studio.settings import StudioSettings

    class InlineJob(common.Job):
        def start(self):
            try:
                self.result = self._fn(self)
            except BaseException as exc:            # as Job._run does
                self.error = exc
                self.failed.emit(exc)
            else:
                self.finished.emit(self.result)
            self.done.set()
            return self

    saved = (common.Job, tab_evaluate.Job, os.environ.get("AURALITE_HOME"))
    common.Job = tab_evaluate.Job = InlineJob
    os.environ["AURALITE_HOME"] = str(tmp_path_factory.mktemp("home"))
    win = MainWindow(engine=AuraLiteEngine(), settings=StudioSettings(first_run_done=True),
                     detect=False, capture_streams=False, save_on_close=False,
                     auto_speed_test=False)
    tokenizer = CharTokenizer()
    tokenizer.train("the quick brown fox jumps over the lazy dog. " * 20)
    win.engine.tokenizer = tokenizer
    win.engine.model = ModernTransformer(vocab_size=int(tokenizer.vocab_size), d_model=32,
                                         n_layers=1, n_heads=2, n_kv_heads=2, d_ff=64,
                                         max_seq_len=64, dropout=0.0)
    win.model_changed.emit()
    yield win
    win.close()
    common.Job, tab_evaluate.Job = saved[0], saved[1]
    if saved[2] is None:
        os.environ.pop("AURALITE_HOME", None)
    else:
        os.environ["AURALITE_HOME"] = saved[2]


@pytest.fixture()
def held_out(tmp_path):
    path = tmp_path / "dialogs.jsonl"
    rows = [{"messages": [{"role": "user", "content": "hello"},
                          {"role": "assistant", "content": "hi there"}]}] * 3
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return path


@pytest.fixture()
def tab(window):
    tab = window.evaluate_tab
    window.busy = ""
    tab.dialogs.setText("")
    tab.limit.setValue(2)
    tab.reply_tokens.setValue(4)
    tab._update_buttons()
    yield tab
    window.busy = ""


# ---------------------------------------------------------------- state

def test_the_model_in_memory_is_named(tab):
    assert "No model" not in tab.model_label.text()
    assert tab.chat_button.isEnabled()


def test_the_benchmarks_need_their_harness_and_say_so(tab):
    note = tab.lm_eval_note()
    tab._update_buttons()
    assert bool(tab.needs.text()) == bool(note)
    assert tab.bench_button.isEnabled() == (not note)
    for button in tab.task_buttons.values():
        assert button.isEnabled() == (not note)


def test_a_task_button_adds_its_task(tab):
    tab.tasks.setText("arc_easy")
    tab.add_task("hellaswag")
    tab.add_task("hellaswag")                     # twice is once
    assert tab.tasks.text() == "arc_easy,hellaswag"


def test_the_dialogs_are_chosen_with_a_dialog(tab, held_out, dialogs):
    dialogs["answers"]["open"] = str(held_out)
    tab._pick_dialogs()
    assert tab.dialogs.text() == str(held_out)
    dialogs["answers"]["open"] = ""
    tab.dialogs.setText("a path")
    tab._pick_dialogs()
    assert tab.dialogs.text() == "a path"


# ---------------------------------------------------------------- a chat model on dialogs

def test_a_chat_model_is_evaluated_on_held_out_dialogs(tab, held_out, dialogs):
    tab.dialogs.setText(str(held_out))
    tab.evaluate_chat()
    assert tab.job is None
    assert tab.chat_result and "dialogs" in tab.chat_result
    assert tab.table.rowCount() > 0 and tab.table.item(0, 0).text()
    assert tab.chat_save.isEnabled()
    assert tab.studio.busy == ""


def test_dialogs_that_are_not_there_are_a_message(tab, tmp_path, dialogs):
    tab.dialogs.setText(str(tmp_path / "missing.jsonl"))
    tab.evaluate_chat()
    assert dialogs["error"] and tab.job is None


def test_no_dialogs_means_asking_for_a_file(tab, dialogs):
    dialogs["answers"]["open"] = ""
    tab.dialogs.setText("")
    tab.evaluate_chat()
    assert not dialogs["error"] and tab.job is None


def test_an_evaluation_without_a_model_says_what_to_do(window, dialogs):
    from auralite.studio.qt.tab_evaluate import EvaluateTab
    model = window.engine.model
    window.engine.model = None
    try:
        tab = EvaluateTab(window)
        tab.evaluate_chat()
        assert dialogs["error"] and "model" in str(dialogs["error"][0]).lower()
        tab.deleteLater()
    finally:
        window.engine.model = model
        window.model_changed.emit()


def test_an_evaluation_that_fails_is_reported(tab, held_out, dialogs, monkeypatch):
    def explode(*args, **kwargs):
        raise RuntimeError("the dialogs could not be read")

    monkeypatch.setattr(tab.studio.engine, "evaluate_chat", explode)
    tab.dialogs.setText(str(held_out))
    tab.evaluate_chat()
    assert tab.job is None
    assert dialogs["error"] and tab.studio.busy == ""
    assert tab.chat_status.text()


def test_stopping_an_evaluation_asks_for_the_end_of_this_dialog(tab, held_out, dialogs,
                                                               monkeypatch):
    def stops(*args, **kwargs):
        tab.job.stop_event.set()
        return {"dialogs": 1, "template": "chatml", "seconds": 1.0}

    monkeypatch.setattr(tab.studio.engine, "evaluate_chat", stops)
    tab.dialogs.setText(str(held_out))
    tab.evaluate_chat()
    assert "stopped" in tab.chat_status.text()


def test_the_results_of_an_evaluation_are_saved(tab, held_out, tmp_path, dialogs):
    tab.dialogs.setText(str(held_out))
    tab.evaluate_chat()
    target = tmp_path / "results.json"
    dialogs["answers"]["save"] = str(target)
    tab.save("chat")
    assert json.loads(target.read_text(encoding="utf-8"))["dialogs"] == tab.chat_result["dialogs"]
    assert "Saved" in tab.chat_status.text()
    dialogs["answers"]["save"] = ""
    tab.save("chat")                              # a cancelled save changes nothing


def test_results_that_cannot_be_written_are_a_message(tab, held_out, dialogs):
    tab.dialogs.setText(str(held_out))
    tab.evaluate_chat()
    dialogs["answers"]["save"] = "/nonexistent/directory/results.json"
    tab.save("chat")
    assert dialogs["error"]


def test_stop_with_nothing_running_does_nothing(tab):
    tab.job = None
    tab.stop()
    assert tab.job is None


# ---------------------------------------------------------------- the benchmarks

def test_the_benchmarks_run_and_their_lines_are_shown(tab, dialogs, monkeypatch):
    monkeypatch.setattr(type(tab), "lm_eval_note", lambda self: "")
    monkeypatch.setattr(tab.studio.engine, "evaluate_model",
                        lambda **kwargs: {"results": {"arc_easy": {"acc": 0.25}}})
    tab._update_buttons()
    tab.tasks.setText("arc_easy")
    tab.run_benchmarks()
    assert tab.job is None
    assert tab.bench_result and tab.output.toPlainText()
    assert tab.bench_save.isEnabled()
    tab.save("bench")                             # nothing to save without a path: no error
    assert not dialogs["error"]


def test_the_benchmarks_without_a_task_name_say_so(tab, dialogs, monkeypatch):
    monkeypatch.setattr(type(tab), "lm_eval_note", lambda self: "")
    tab.tasks.setText(" , ")
    tab.run_benchmarks()
    assert dialogs["error"] and "task" in str(dialogs["error"][0]).lower()


def test_the_benchmarks_without_their_harness_are_a_message(tab, dialogs, monkeypatch):
    monkeypatch.setattr(type(tab), "lm_eval_note", lambda self: "pip install lm_eval")
    tab.run_benchmarks()
    assert dialogs["error"]


def test_the_benchmarks_without_a_model_say_what_to_do(window, dialogs, monkeypatch):
    from auralite.studio.qt.tab_evaluate import EvaluateTab
    monkeypatch.setattr(type(window.evaluate_tab), "lm_eval_note", lambda self: "")
    model = window.engine.model
    window.engine.model = None
    try:
        tab = EvaluateTab(window)
        tab.run_benchmarks()
        assert dialogs["error"] and "model" in str(dialogs["error"][0]).lower()
        tab.deleteLater()
    finally:
        window.engine.model = model
        window.model_changed.emit()


def test_benchmarks_that_fail_are_reported(tab, dialogs, monkeypatch):
    monkeypatch.setattr(type(tab), "lm_eval_note", lambda self: "")
    tab.tasks.setText("arc_easy")

    def explode(**kwargs):
        raise RuntimeError("lm_eval is not installed after all")

    monkeypatch.setattr(tab.studio.engine, "evaluate_model", explode)
    tab.run_benchmarks()
    assert tab.job is None
    assert dialogs["error"] and "Failed" in tab.bench_status.text()


def test_a_save_with_nothing_to_save_does_nothing(tab, dialogs):
    tab.chat_result = None
    tab.bench_result = None
    tab.save("chat")
    tab.save("bench")
    assert not dialogs["error"]


def test_chat_evaluation_returns_when_the_studio_is_already_busy(tab, held_out, monkeypatch):
    tab.dialogs.setText(str(held_out))
    monkeypatch.setattr(tab.studio, "begin", lambda *_args, **_kwargs: False)
    tab.evaluate_chat()
    assert tab.job is None


def test_benchmarks_return_when_the_studio_is_already_busy(tab, monkeypatch):
    tab.tasks.setText("arc_easy")
    monkeypatch.setattr(type(tab), "lm_eval_note", lambda self: "")
    monkeypatch.setattr(tab.studio, "begin", lambda *_args, **_kwargs: False)
    tab.run_benchmarks()
    assert tab.job is None
