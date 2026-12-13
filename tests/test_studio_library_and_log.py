"""2.29.1: the Studio's Library tab and Log tab — runs, models, datasets, and the lines.

`auralite/studio/qt/tab_library.py` was at 86 % and `tab_log.py` at 73 % in the 2.29.0
coverage run: the window tests listed the runs, nothing else. The library's real work is
what a person does with a run — continuing it, repeating it, deleting it, comparing two,
evaluating one — and the log's is catching what the app prints and logs. The runs here are
made by the library's own recorder, so their records and folders are real.
"""
from __future__ import annotations

import json
import logging
import os
import sys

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
    from auralite.studio.hardware import Hardware
    from auralite.studio.qt import common, tab_chat, tab_evaluate, tab_export, tab_finetune, \
        tab_images, tab_library, tab_model, tab_train, widgets
    from auralite.studio.qt.window import MainWindow
    from auralite.studio.settings import StudioSettings

    GB = 1 << 30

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

    modules = (common, tab_chat, tab_evaluate, tab_export, tab_finetune, tab_images,
               tab_library, tab_model, tab_train, widgets)
    saved = [(module, module.Job) for module in modules]
    for module in modules:
        module.Job = InlineJob
    home = os.environ.get("AURALITE_HOME")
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
    win.hardware = Hardware(system="Linux", cpu="Test CPU", cores=4, threads=8, simd="AVX2",
                            x86_64_v2=True, memory_total=16 * GB, memory_available=12 * GB,
                            train_threads=4, gflops=200.0)
    win.hardware_changed.emit(win.hardware)
    win.model_changed.emit()
    win._test_model = win.engine.model
    yield win
    win.model_dirty = False
    win.close()
    for module, job_class in saved:
        module.Job = job_class
    if home is None:
        os.environ.pop("AURALITE_HOME", None)
    else:
        os.environ["AURALITE_HOME"] = home


@pytest.fixture()
def shelf(tmp_path):
    """Two real runs: a finished fine-tune with its model, a stopped one that can continue."""
    from auralite import runs as runlib
    chats = tmp_path / "chats.jsonl"
    rows = [{"messages": [{"role": "user", "content": "hello"},
                          {"role": "assistant", "content": "hi there"}]}] * 8
    chats.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("the quick brown fox jumps over the lazy dog\n" * 40, encoding="utf-8")

    tune = runlib.RunRecorder(kind="finetune", method="lora", name="Chat tune",
                              data={"paths": [str(chats)], "kind": "dialogs", "records": 8},
                              params={"val_split": 0.25},
                              settings={"method": "lora", "epochs": 1, "lora_rank": 4},
                              base={"spec": "hf:Org/Base", "label": "Base"})
    tune.model_path.write_bytes(b"m" * 100)
    tune.record["result"] = runlib.MODEL_FILE
    tune.finish({"stop_reason": "finished", "best_val_loss": 1.5})

    scratch = runlib.RunRecorder(kind="train", method="new", name="Scratch", source="studio",
                                 data={"paths": [str(corpus)], "kind": "text"},
                                 settings={"d_model": 48, "n_heads": 4, "n_layers": 2,
                                           "d_ff": 96, "epochs": 7})
    scratch.checkpoint_path.write_bytes(b"c" * 100)
    scratch.record["checkpoint"] = scratch.record["result"] = runlib.CHECKPOINT_FILE
    scratch.finish({"stop_reason": "stopped"})
    return {"tune": runlib.find_run(tune.id), "scratch": runlib.find_run(scratch.id),
            "chats": str(chats), "corpus": str(corpus)}


@pytest.fixture()
def lib(window, dialogs, shelf):
    window.busy = ""
    window.model_dirty = False
    if window.engine.model is None:
        window.engine.model = window._test_model
        window.model_changed.emit()
    tab = window.library_tab
    tab.refresh()
    yield tab
    window.busy = ""
    tab.job = None


# ---------------------------------------------------------------- the list of runs

def test_the_runs_are_listed_and_searchable(lib, shelf):
    assert lib.runs_table.rowCount() >= 2
    assert lib.runs_table.isVisibleTo(lib) and not lib.empty_runs.isVisibleTo(lib)
    lib.search.setText("scratch")
    lib.fill_runs()
    assert lib.runs_table.rowCount() == 1
    lib.search.setText("nothing matches this")
    lib.fill_runs()
    assert lib.runs_table.rowCount() == 0
    lib.search.clear()
    lib.fill_runs()
    assert lib.runs_table.rowCount() >= 2


def test_a_run_can_be_selected_by_its_id(lib, shelf):
    assert lib.select_run(shelf["tune"].id)
    assert lib.current_run() is not None and lib.current_run().id == shelf["tune"].id
    assert not lib.select_run("no such run")


def test_a_selected_run_shows_its_facts_and_its_curve(lib, shelf):
    lib.select_run(shelf["tune"].id)
    assert lib.name_edit.text() == "Chat tune"
    assert "lora" in lib.facts.text().lower() or lib.facts.text()
    assert lib.chart.series and lib.chart.series[0][0] == "Chat tune"


def test_two_runs_can_be_compared(lib, shelf, qapp):
    lib.refresh()
    assert lib.runs_table.rowCount() >= 2, [run.id for run in lib.runs]
    table = lib.runs_table
    table.clearSelection()
    last = table.columnCount() - 1               # a row is selected whole, not one cell
    table.setRangeSelected(QtWidgets.QTableWidgetSelectionRange(0, 0, 0, last), True)
    table.setRangeSelected(QtWidgets.QTableWidgetSelectionRange(1, 0, 1, last), True)
    assert len(lib.selected_runs()) == 2 and lib.compare_button.isEnabled()
    lib.compare_selected()
    assert lib.compare_dialog is not None
    lib.compare_dialog.close()
    lib.compare_dialog.deleteLater()
    lib.compare_dialog = None
    table.clearSelection()
    lib._run_selected()
    lib.compare_selected()                          # one run is not a comparison
    assert lib.compare_dialog is None


def test_the_notes_of_a_run_are_saved(lib, shelf):
    from auralite import runs as runlib
    run = runlib.find_run(shelf["tune"].id)
    runlib.update_run(run, name="Chat tune")
    lib.select_run(shelf["tune"].id)
    lib.name_edit.setText("My best run")
    lib.notes.setPlainText("the one to keep")
    lib.save_notes()
    run = runlib.find_run(shelf["tune"].id)
    assert run is not None and run.name == "My best run" and run.notes == "the one to keep"
    lib.select_run(shelf["tune"].id)
    assert lib.name_edit.text() == "My best run"


def test_a_run_continues_in_its_own_tab(lib, shelf, monkeypatch):
    started: list = []
    monkeypatch.setattr(lib.studio.train_tab, "continue_run", lambda run: started.append(run))
    lib.select_run(shelf["scratch"].id)
    lib.continue_selected()
    assert started and started[0].id == shelf["scratch"].id


def test_a_run_that_cannot_continue_says_why(lib, dialogs, monkeypatch):
    class Finished:
        name = "a finished run"
        checkpoint_path = None

        def continue_state(self):
            return (False, "it finished")

    monkeypatch.setattr(lib, "current_run", lambda: Finished())
    lib.continue_selected()
    assert dialogs["inform"] and "cannot continue" in str(dialogs["inform"][-1])


def test_a_run_is_repeated_in_the_form_of_its_tab(lib, shelf, monkeypatch):
    calls: list = []
    monkeypatch.setattr(lib.studio.train_tab, "apply_run", lambda run: calls.append(run))
    lib.select_run(shelf["scratch"].id)
    lib.repeat()
    assert calls and lib.studio.tabs.currentIndex() == [
        key for key, _ in __import__("auralite.studio.qt.window", fromlist=["TAB_TITLES"])
        .TAB_TITLES].index("train")
    lib.studio.goto("library")


def test_the_result_of_a_run_is_trained_more_and_opened(lib, shelf, monkeypatch):
    applied: list = []
    monkeypatch.setattr(lib.studio.finetune_tab, "apply_run",
                        lambda run, base=None: applied.append((run, base)))
    opened: list = []
    monkeypatch.setattr(lib.studio, "open_model",
                        lambda path, origin="", then="": opened.append((path, origin, then)))
    lib.select_run(shelf["tune"].id)
    lib.train_more()
    assert applied and applied[0][1] == str(shelf["tune"].result_path)
    lib.studio.goto("library")
    lib.open_result()
    assert opened and opened[0][2] == "chat"
    lib.studio.goto("library")


def test_the_files_of_a_run_are_shown(lib, shelf, monkeypatch):
    from auralite.studio.qt import tab_library
    shown: list = []
    monkeypatch.setattr(tab_library, "open_path", lambda path: shown.append(path))
    lib.select_run(shelf["tune"].id)
    lib.show_files()
    assert shown and shown[0].endswith(os.path.basename(shelf["tune"].folder))


def test_a_run_is_deleted_after_the_question(lib, shelf, dialogs):
    from auralite import runs as runlib
    lib.refresh()
    assert lib.select_run(shelf["scratch"].id), [run.id for run in lib.runs]
    assert lib.current_run() is not None
    dialogs["answers"]["confirm"] = False
    lib.delete_selected(files_only=True)
    assert dialogs["confirm"] and runlib.find_run(shelf["scratch"].id) is not None
    dialogs["answers"]["confirm"] = True
    lib.delete_selected(files_only=False)          # the whole run, its record too
    assert dialogs["error"] == [], [str(e)[:200] for e in dialogs["error"]]
    with pytest.raises(KeyError):                  # the run is gone from the library
        runlib.find_run(shelf["scratch"].id)


def test_a_run_that_cannot_be_deleted_is_a_message(lib, shelf, dialogs, monkeypatch):
    from auralite import runs as runlib

    def refuse(run, files_only=False):
        raise OSError("the folder is still open")

    monkeypatch.setattr(runlib, "delete_run", refuse)
    lib.select_run(shelf["tune"].id)
    lib.delete_selected(files_only=True)
    assert dialogs["error"]


def test_a_run_is_evaluated_on_its_held_out_dialogs(lib, shelf, dialogs, monkeypatch):
    from auralite import runs as runlib
    monkeypatch.setattr(lib.studio.engine, "load_model", lambda path: None)
    monkeypatch.setattr(lib.studio.engine, "evaluate_chat",
                        lambda dialogs, **kwargs: {"dialogs": len(dialogs), "reply": 0.5,
                                                   "template": "chatml"})
    monkeypatch.setattr(runlib, "held_out_dialogs",
                        lambda run: [{"messages": [{"role": "user", "content": "hi"},
                                                   {"role": "assistant", "content": "yo"}]}] * 3)
    lib.select_run(shelf["tune"].id)
    lib.evaluate_selected()
    assert lib.job is None and not lib.task_stop.isVisibleTo(lib)
    assert lib.task_label.text()
    assert lib.studio.model_origin == "Chat tune"
    assert lib.studio.busy == ""


def test_evaluating_a_text_run_is_turned_down(lib, shelf, dialogs):
    lib.select_run(shelf["scratch"].id)
    lib.evaluate_selected()
    assert dialogs["inform"]


def test_an_evaluation_that_fails_is_reported(lib, shelf, dialogs, monkeypatch):
    from auralite import runs as runlib
    monkeypatch.setattr(lib.studio.engine, "load_model", lambda path: None)
    monkeypatch.setattr(runlib, "held_out_dialogs", lambda run: [])

    def refuse(dialogs, **kwargs):
        raise RuntimeError("the model cannot reply")

    monkeypatch.setattr(lib.studio.engine, "evaluate_chat", refuse)
    lib.select_run(shelf["tune"].id)
    lib.evaluate_selected()
    assert dialogs["error"] and lib.job is None
    assert "failed" in lib.task_label.text()


def test_the_progress_of_an_evaluation_reaches_the_tab(lib):
    lib._eval_progress(("stage", "Loading the model…"))
    assert "Loading" in lib.task_label.text()
    lib._eval_progress(("loaded", "a-model.pt"))
    lib._eval_progress(("eval", 2, 5))
    assert "2 of 5" in lib.task_label.text()


def test_stopping_a_task_asks_for_the_end_of_this_reply(lib):
    class Running:
        stop_event = None

        def __init__(self):
            import threading
            self.stop_event = threading.Event()

    lib.job = Running()                             # type: ignore[assignment]
    lib.stop_task()
    assert lib.job.stop_event.is_set() and "Stopping" in lib.task_label.text()
    lib.job = None


def test_the_library_follows_the_runs(lib, shelf):
    lib.on_runs_changed()
    assert lib.runs_table.rowCount() >= 2
    lib._tick()                                     # nothing is running: nothing is read
    lib._update_disk()
    assert lib.disk_label.text()


# ---------------------------------------------------------------- models and datasets

@pytest.fixture()
def remembered(tmp_path):
    from auralite.studio import library
    from auralite.studio.datacheck import DataReport
    model = tmp_path / "remembered.pt"
    model.write_bytes(b"s" * 100)
    library.remember_model(model, "saved")
    data = tmp_path / "remembered.jsonl"
    data.write_text("", encoding="utf-8")
    library.remember_dataset(data, DataReport(paths=[data], kind="dialogs", records=3))
    return {"model": str(model), "data": str(data)}


def test_a_remembered_model_can_be_chatted_with(lib, remembered, monkeypatch):
    opened: list = []
    monkeypatch.setattr(lib.studio, "open_model",
                        lambda path, origin="", then="": opened.append((path, origin, then)))
    lib.refresh()
    assert lib.select_item(lib.models_table, lib.models, remembered["model"])
    lib.chat_with_model()
    assert opened and opened[0][2] == "chat"
    lib.studio.goto("library")


def test_a_remembered_model_is_fine_tuned_or_exported(lib, remembered, monkeypatch):
    bases: list = []
    monkeypatch.setattr(lib.studio.finetune_tab, "set_base", lambda spec: bases.append(spec))
    opened: list = []
    monkeypatch.setattr(lib.studio, "open_model",
                        lambda path, origin="", then="": opened.append(then))
    lib.refresh()
    assert lib.models, [item.path for item in lib.models]
    assert lib.select_item(lib.models_table, lib.models, remembered["model"]), \
        [item.path for item in lib.models]
    lib.finetune_model()
    assert bases and bases[0] == remembered["model"]
    lib.studio.goto("library")
    assert lib.select_item(lib.models_table, lib.models, remembered["model"])
    lib.export_model()
    assert opened and opened[-1] == "export"
    lib.studio.goto("library")


def test_a_remembered_dataset_is_used_by_both_training_tabs(lib, remembered, dialogs):
    lib.refresh()
    assert lib.select_item(lib.data_table, lib.datasets, remembered["data"])
    assert lib.selected_dataset() is not None
    lib.use_data("finetune")
    assert lib.studio.finetune_tab.data.paths() == [remembered["data"]]
    lib.studio.goto("library")
    assert lib.select_item(lib.data_table, lib.datasets, remembered["data"])
    lib.use_data("train")
    assert lib.studio.train_tab.data.paths() == [remembered["data"]]
    lib.studio.goto("library")


def test_a_dataset_is_deleted_after_the_question(lib, remembered, dialogs):
    from auralite.studio import library
    lib.refresh()
    assert lib.select_item(lib.data_table, lib.datasets, remembered["data"])
    dialogs["answers"]["confirm"] = False
    lib._delete(lib.selected_dataset())
    assert os.path.exists(remembered["data"])
    dialogs["answers"]["confirm"] = True
    lib.refresh()
    assert lib.select_item(lib.data_table, lib.datasets, remembered["data"])
    lib._delete(lib.selected_dataset())
    assert not os.path.exists(remembered["data"])
    assert library is not None


def test_a_model_is_forgotten_from_the_recent_ones(lib, remembered):
    from auralite.studio import library
    lib.studio.settings.recent_models = [remembered["data"], "/another/path"]
    lib.refresh()
    assert lib.select_item(lib.data_table, lib.datasets, remembered["data"])
    lib._forget(lib.selected_dataset())
    assert remembered["data"] not in lib.studio.settings.recent_models
    assert library is not None


# ---------------------------------------------------------------- the log

def test_the_log_tells_the_kinds_of_its_lines_apart():
    from auralite.studio.qt.tab_log import line_level
    assert line_level("Traceback (most recent call last)") == "error"
    assert line_level("WARNING something") == "warn"
    assert line_level("Epoch 3/10") == "epoch"
    assert line_level("saved the model") == "ok"
    assert line_level("just a line") == ""


def test_the_log_shows_what_is_logged_and_printed(qapp):
    from auralite.studio.qt.tab_log import LogTab

    class FakeWindow:
        pass

    tab = LogTab(FakeWindow())                      # type: ignore[arg-type]
    tab.attach(capture_streams=True)
    try:
        logging.getLogger("auralite.test").warning("a warning from a test")
        print("a line printed")
        sys.stderr.write("a line on stderr\n")
        sys.stdout.flush()
        text = tab.view.toPlainText()
        assert "a warning from a test" in text
        assert "a line printed" in text
        assert "a line on stderr" in text
        tab.append("ERROR: a plain error line")
        assert "a plain error line" in tab.view.toPlainText()
    finally:
        tab.detach()
    assert sys.stdout is not None                  # the streams are back
    print("printed after the tab let go")          # and go nowhere near it


def test_the_log_is_saved_and_its_errors_are_told(qapp, dialogs, tmp_path):
    from auralite.studio.qt.common import DIALOGS
    from auralite.studio.qt.tab_log import LogTab

    class FakeWindow:
        pass

    tab = LogTab(FakeWindow())                      # type: ignore[arg-type]
    tab.append("a line of the log")
    DIALOGS.update(save=lambda title: str(tmp_path / "log.txt"))
    try:
        tab.save()
        assert "a line of the log" in (tmp_path / "log.txt").read_text(encoding="utf-8")
        DIALOGS.update(save=lambda title: "")
        tab.save()                                  # a cancelled save writes nothing
        DIALOGS.update(save=lambda title: "/nonexistent/directory/log.txt")
        tab.save()
        assert dialogs["error"]
    finally:
        DIALOGS.clear()


def test_the_log_copies_and_clears(qapp):
    from PySide6.QtGui import QGuiApplication
    from auralite.studio.qt.tab_log import LogTab

    class FakeWindow:
        pass

    tab = LogTab(FakeWindow())                      # type: ignore[arg-type]
    tab.append("a line to copy")
    tab.copy_button.click()
    assert "a line to copy" in QGuiApplication.clipboard().text()
    tab.clear_button.click()
    assert tab.view.toPlainText() == ""
