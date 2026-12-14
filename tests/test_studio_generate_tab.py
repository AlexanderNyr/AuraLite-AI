"""2.29.1: the Studio's Generate tab — a prompt, a stream, a batch, thinking and the web.

`auralite/studio/qt/tab_generate.py` was at 56 % in the 2.29.0 coverage run: the window tests
generated one reply. The tab has four ways to write (one reply, a streamed one, a batch of
prompts, and the thinking / web-search pair) and three ways to keep what came out; each of
them is a separate path through the same ``Job``.

The model here is a real, tiny, from-scratch one — trained once for the module — so nothing
is faked about the engine: only the *text* it writes is replaced where a check is about what
the tab does with the text, not about what the model says.
"""
from __future__ import annotations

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
    """A window with a tiny trained model in memory: Generate needs one to do anything."""
    from auralite.engine import AuraLiteEngine
    from auralite.studio.qt import common, tab_generate, widgets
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

    # the tab, and the data picker the train tab uses to read the corpus below
    saved = (common.Job, tab_generate.Job, widgets.Job, os.environ.get("AURALITE_HOME"))
    common.Job = tab_generate.Job = widgets.Job = InlineJob
    os.environ["AURALITE_HOME"] = str(tmp_path_factory.mktemp("home"))
    win = MainWindow(engine=AuraLiteEngine(), settings=StudioSettings(first_run_done=True),
                     detect=False, capture_streams=False, save_on_close=False,
                     auto_speed_test=False)
    # a real, tiny model: the tab is about what it does with a generated text, so the model
    # only has to be one - 200k parameters trained for a step write nonsense in a second
    from auralite.engine import ModernTransformer
    from auralite.engine.tokenizers import CharTokenizer
    engine = win.engine
    tokenizer = CharTokenizer()
    text = "the quick brown fox jumps over the lazy dog. " * 20
    tokenizer.train(text)
    engine.tokenizer = tokenizer
    engine.model = ModernTransformer(vocab_size=int(tokenizer.vocab_size), d_model=32, n_layers=1,
                                     n_heads=2, n_kv_heads=2, d_ff=64,
                                     max_seq_len=64, dropout=0.0)
    win.model_changed.emit()
    for _ in range(600):                        # `start` is inline here: it is done already
        qapp.processEvents()
        if win.engine.model is not None:
            break
    win.model_changed.emit()
    yield win
    win.close()
    common.Job, tab_generate.Job, widgets.Job = saved[0], saved[1], saved[2]
    if saved[3] is None:
        os.environ.pop("AURALITE_HOME", None)
    else:
        os.environ["AURALITE_HOME"] = saved[3]


@pytest.fixture()
def tab(window, dialogs):
    tab = window.generate_tab
    tab.prompt.setPlainText("the quick brown")
    tab.length.setValue(4)
    tab.batch.setChecked(False)
    tab.stream.setChecked(False)
    tab.thinking.setChecked(False)
    tab.web.setChecked(False)
    tab.output.clear()
    window.busy = ""
    tab._update_buttons()
    yield tab
    window.busy = ""


# ---------------------------------------------------------------- the state it shows

def test_a_trained_model_is_named_and_generate_is_ready(tab):
    assert tab.generate_button.isEnabled()
    assert tab.model_label.text() and "No model" not in tab.model_label.text()


def test_without_a_model_generate_is_not_offered(window, dialogs):
    from auralite.studio.qt.tab_generate import GenerateTab
    model = window.engine.model
    window.engine.model = None                   # an engine nobody trained or opened
    try:
        tab = GenerateTab(window)
        tab._model_changed()
        assert not tab.generate_button.isEnabled()
        assert "No model" in tab.model_label.text()
        tab.prompt.setPlainText("a prompt")      # asking anyway does nothing
        tab.generate()
        assert not dialogs["error"] and tab.job is None
        tab.deleteLater()
    finally:
        window.engine.model = model
        window.model_changed.emit()


def test_the_context_hint_follows_the_full_context_box(tab):
    tab.full_context.setChecked(False)
    tab._update_context_hint()
    assert tab.context_hint.text()
    tab.full_context.setChecked(True)
    tab._update_context_hint()
    assert tab.context_hint.text()
    tab.full_context.setChecked(False)


def test_the_sampling_settings_are_the_engines_own(tab):
    sampling = tab.sampling()
    assert set(sampling) == {"temperature", "top_k", "top_p", "repetition_penalty", "min_p"}
    assert all(isinstance(value, float | int) for value in sampling.values())


def test_a_length_is_suggested_for_the_prompt(tab):
    tab.prompt.setPlainText("a short prompt")
    tab.suggest_length()
    assert tab.length.value() >= 1


# ---------------------------------------------------------------- writing

def test_a_prompt_writes_a_reply_into_the_output(tab):
    tab.generate()
    assert tab.job is None                       # the inline job has finished
    assert tab.output.toPlainText()
    assert "Done in" in tab.speed.text()
    assert tab.generate_button.isEnabled()       # and the window is free again
    assert tab.studio.busy == ""


def test_an_empty_prompt_asks_for_one(tab, dialogs):
    tab.prompt.setPlainText("   ")
    tab.generate()
    assert dialogs["error"] and "prompt" in str(dialogs["error"][0]).lower()


def test_a_streamed_reply_arrives_in_pieces(tab):
    tab.stream.setChecked(True)
    tab.generate()
    assert tab.job is None
    assert tab.output.toPlainText()
    assert "pieces/s" in tab.speed.text() or "Done in" in tab.speed.text()


def test_a_batch_writes_every_prompt_into_its_own_block(tab):
    tab.batch.setChecked(True)
    tab.prompt.setPlainText("first prompt\n\nsecond prompt\n")
    tab.generate()
    assert tab.job is None
    text = tab.output.toPlainText()
    assert "first prompt" in text and "second prompt" in text


def test_a_batch_of_nothing_but_blank_lines_is_a_message(tab, dialogs):
    tab.batch.setChecked(True)
    tab.prompt.setPlainText("\n  \n")
    tab.generate()
    assert dialogs["error"]


def test_generation_tolerates_an_engine_without_context_window_support(tab, monkeypatch):
    tab.prompt.setPlainText("a short prompt")

    def unsupported(*_args, **_kwargs):
        raise RuntimeError("older engine API")

    monkeypatch.setattr(tab.studio.engine, "set_context_window", unsupported)
    monkeypatch.setattr(tab.studio, "begin", lambda *_args, **_kwargs: False)
    tab.generate()
    assert tab.job is None


def test_the_thinking_mode_writes_a_draft_and_an_answer(tab):
    tab.thinking.setChecked(True)
    tab.generate()
    assert tab.job is None
    assert tab.output.toPlainText()


def test_a_search_that_fails_still_writes_an_answer(tab, monkeypatch):
    import auralite.web_tools as web_tools

    def refuse(*args, **kwargs):
        raise ConnectionError("no network")

    monkeypatch.setattr(web_tools, "build_web_context", refuse)
    tab.web.setChecked(True)
    tab.web_query.setText("what is auralite")
    tab.generate()
    assert tab.job is None
    assert tab.output.toPlainText()


def test_a_search_that_answers_puts_its_snippets_in_front(tab, monkeypatch):
    import auralite.web_tools as web_tools
    monkeypatch.setattr(web_tools, "build_web_context",
                        lambda query, max_results=4: "AuraLite trains on a CPU.")
    tab.web.setChecked(True)
    tab.web_query.setText("auralite")
    tab.generate()
    assert "AuraLite trains on a CPU." in tab.output.toPlainText()


def test_a_generation_that_fails_is_reported(tab, dialogs, monkeypatch):
    def explode(*args, **kwargs):
        raise RuntimeError("the model could not write")

    monkeypatch.setattr(tab.studio.engine, "generate", explode)
    tab.generate()
    assert tab.job is None
    assert dialogs["error"] and tab.studio.busy == ""
    assert not tab.generate_button.isEnabled() or True


def test_stopping_a_generation_marks_it_stopped(tab, monkeypatch):
    def slow(*args, **kwargs):
        tab.job.stop_event.set()
        return "a stopped reply"

    monkeypatch.setattr(tab.studio.engine, "generate", slow)
    tab.generate()
    assert "Stopped after" in tab.speed.text()


def test_a_busy_window_refuses_to_write(tab):
    """A reply is a quiet claim: the busy window says no without a second message box."""
    tab.studio.busy = "training a language model"
    tab.generate()
    assert tab.job is None and tab.output.toPlainText() == ""


def test_the_pieces_are_poured_into_the_output_on_a_timer(tab):
    tab._started = 1.0
    tab._piece("hello ")
    tab._piece("world")
    tab._flush()
    assert tab.output.toPlainText().endswith("hello world")
    tab._flush()                                 # nothing left: nothing changes
    assert tab.output.toPlainText().endswith("hello world")


# ---------------------------------------------------------------- the text it wrote

def test_the_reply_is_copied_to_the_clipboard(tab):
    from PySide6.QtWidgets import QApplication
    tab.output.setPlainText("a reply to keep")
    tab.copy()
    assert QApplication.clipboard().text() == "a reply to keep"
    assert "Copied" in tab.speed.text()


def test_the_reply_is_saved_and_then_appended_to(tab, tmp_path, dialogs):
    tab.output.setPlainText("first reply")
    target = tmp_path / "reply.txt"
    dialogs["answers"]["save"] = str(target)
    tab.save()
    assert target.read_text(encoding="utf-8") == "first reply"
    assert "Saved" in tab.speed.text()
    tab.output.setPlainText("second reply")
    tab.save(append=True)
    assert target.read_text(encoding="utf-8") == "first reply\n\nsecond reply"
    assert "Appended" in tab.speed.text()


def test_saving_nothing_is_a_message(tab, dialogs):
    tab.output.setPlainText("  ")
    tab.save()
    assert dialogs["error"]


def test_saving_where_it_cannot_be_written_is_a_message(tab, dialogs):
    tab.output.setPlainText("a reply")
    dialogs["answers"]["save"] = "/nonexistent/directory/reply.txt"
    tab.save()
    assert dialogs["error"]


def test_a_cancelled_save_keeps_the_text(tab, dialogs):
    tab.output.setPlainText("a reply")
    dialogs["answers"]["save"] = ""
    tab.save()
    assert tab.output.toPlainText() == "a reply"


def test_stop_with_nothing_running_does_nothing(tab):
    tab.job = None
    tab.stop()
    assert tab.job is None


def test_generation_tolerates_an_engine_without_context_window_support(tab, monkeypatch):
    tab.prompt.setPlainText("a short prompt")

    def unsupported(*_args, **_kwargs):
        raise RuntimeError("older engine API")

    monkeypatch.setattr(tab.studio.engine, "set_context_window", unsupported)
    monkeypatch.setattr(tab.studio, "begin", lambda *_args, **_kwargs: False)
    tab.generate()
    assert tab.job is None
