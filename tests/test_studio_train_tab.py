"""2.29.1: the Studio's Train tab — the form, the tokenizer, a prepared dataset, the worker.

The tab was at 65 % in the 2.29.0 coverage run: the window tests drove its happy path
(`start`, a run recorded in the library) and nothing else. What was left out is the part a
person meets when something is not ideal — a settings file that will not load, a tokenizer
saved from another model, a dataset prepared twice, a worker that cannot reach the main
computer — and every one of those goes through a dialog and a background ``Job``.

Nothing here trains a language model: the tokenizer and the preparation are the real
engine's own (they are fast on a handful of lines), and the one place that would train is
replaced by a stand-in.
"""
from __future__ import annotations

import json
import os
import time

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from tests._integration import require  # noqa: E402

QtWidgets = require("PySide6.QtWidgets")

from auralite import runs as runlib  # noqa: E402
from auralite.studio.errors import FriendlyError  # noqa: E402
from auralite.studio.recipes import SettingsError  # noqa: E402

TEXT = ("AuraLite trains small language models on a CPU. It reads a text, learns from it, "
        "and writes in the same voice. ") * 20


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
    """One window for the module: building it costs more than any of these checks."""
    from auralite.engine import AuraLiteEngine
    from auralite.studio.hardware import Hardware
    from auralite.studio.qt import common, tab_train, widgets
    from auralite.studio.qt.window import MainWindow
    from auralite.studio.settings import StudioSettings

    class InlineJob(common.Job):
        """`Job` without the thread: the work and its signals on the caller's thread."""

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

    # every module that imported `Job` by name: the tab, and the data picker that reads a
    # corpus when one is chosen
    saved = (common.Job, tab_train.Job, widgets.Job, os.environ.get("AURALITE_HOME"))
    common.Job = tab_train.Job = widgets.Job = InlineJob
    os.environ["AURALITE_HOME"] = str(tmp_path_factory.mktemp("home"))
    win = MainWindow(engine=AuraLiteEngine(), settings=StudioSettings(first_run_done=True),
                     detect=False, capture_streams=False, save_on_close=False,
                     auto_speed_test=False)
    win.hardware = Hardware(system="Linux", cpu="Test CPU", cores=4, threads=8, simd="AVX2",
                            x86_64_v2=True, memory_total=16 << 30,
                            memory_available=12 << 30, train_threads=4, gflops=200.0)
    win.hardware_changed.emit(win.hardware)
    yield win
    win.close()
    common.Job, tab_train.Job, widgets.Job = saved[0], saved[1], saved[2]
    if saved[3] is None:
        os.environ.pop("AURALITE_HOME", None)
    else:
        os.environ["AURALITE_HOME"] = saved[3]


@pytest.fixture(scope="module")
def text_file(tmp_path_factory):
    path = tmp_path_factory.mktemp("data") / "corpus.txt"
    path.write_text(TEXT, encoding="utf-8")
    return path


@pytest.fixture()
def tab(window, text_file):
    """The Train tab with the corpus chosen and the window free."""
    tab = window.train_tab
    tab.data.set_path(str(text_file))
    window.busy = ""
    yield tab


# ---------------------------------------------------------------- the form

def test_the_form_describes_itself_as_settings(tab):
    """`settings()` is what a run is written from: every field it has, in its place."""
    settings = tab.settings()
    assert settings.seq_length > 0 and settings.batch_size > 0
    assert settings.preset == str(tab.size.currentData())
    assert settings.tokenizer == str(tab.tokenizer.currentData())
    assert settings.memory_plan in ("auto", "off")


def test_a_learning_rate_typed_as_auto_is_the_engines_choice(tab):
    tab.lr.setText(" AUTO ")
    assert tab.settings().lr is None
    tab.lr.setText("0.001")
    assert tab.settings().lr == pytest.approx(0.001)


def test_the_settings_of_a_run_come_back_into_the_form(tab):
    """Applying a run's settings and reading them again gives the same run."""
    before = tab.settings()
    before.epochs = 3
    before.seq_length = 96
    tab.apply_settings(before)
    after = tab.settings()
    assert (after.epochs, after.seq_length) == (3, 96)
    assert after.preset == before.preset


def test_a_custom_shape_is_its_own_kind_of_settings(tab):
    shape = tab.settings_shape()
    assert shape.preset == "custom"
    assert shape.d_model == int(tab.width.value()) and shape.n_layers == int(tab.layers.value())


def test_choosing_custom_shows_the_shape_and_a_preset_hides_it(tab, window):
    custom = tab.size.findData("custom")
    assert custom >= 0
    tab.size.setCurrentIndex(custom)
    assert tab.shape_box.isVisible() or not tab.isVisible()      # shown when the window is
    tab.size.setCurrentIndex(0)
    assert not tab.shape_box.isVisible()


def test_the_native_bf16_box_follows_stochastic_rounding(tab):
    tab.stochastic_round.setChecked(False)
    tab._sync_native_bf16_state(False)
    assert not tab.native_bf16.isEnabled() and not tab.native_bf16.isChecked()


def test_a_run_of_the_library_fills_the_form_and_its_data(tab, text_file, tmp_path):
    settings = tab.settings()
    settings.epochs = 2
    record = {"id": "run-1", "name": "a run", "kind": "train",
              "settings": settings.to_dict(), "data": {"paths": [str(text_file)]}}
    run = runlib.Run(tmp_path / "run-1", record)
    tab.apply_run(run)
    assert tab.settings().epochs == 2
    assert tab.data.paths() == [str(text_file)]


def test_the_wizards_plan_fills_the_size_and_the_time(tab):
    tab.apply_plan({"preset": "25m", "time_limit_min": 30, "bpe_vocab_size": 4096})
    assert tab.size.currentData() == "25m"
    assert int(tab.time_limit.value()) == 30 and int(tab.vocab.value()) == 4096


def test_a_name_for_a_new_run_names_its_real_size(tab):
    label = tab.run_base_label(str(tab.size.currentData()))
    assert label and "model" in label


# ---------------------------------------------------------------- settings files

def test_the_form_is_saved_and_loaded_again(tab, tmp_path, dialogs):
    tab.epochs.setValue(4)
    dialogs["answers"]["save"] = str(tmp_path / "train.json")
    tab.save_settings()
    assert (tmp_path / "train.json").exists()
    tab.epochs.setValue(1)
    dialogs["answers"]["open"] = str(tmp_path / "train.json")
    tab.load_settings()
    assert int(tab.epochs.value()) == 4
    assert tab.data.paths()


def test_a_settings_file_that_is_not_json_is_a_message_not_a_crash(tab, tmp_path, dialogs):
    bad = tmp_path / "broken.json"
    bad.write_text("{not json", encoding="utf-8")
    dialogs["answers"]["open"] = str(bad)
    tab.load_settings()
    assert dialogs["error"]


def test_a_settings_file_of_the_classic_interface_loads_too(tab, tmp_path, dialogs):
    """2.27: the classic interface's *Save Config* files open in the Studio."""
    from auralite.studio.trainform import FORM_DEFAULTS, config_from_form
    form = dict(FORM_DEFAULTS, epochs="2", seq_length="64", batch_size="2")
    classic = tmp_path / "config.json"
    classic.write_text(json.dumps(config_from_form(form)), encoding="utf-8")
    dialogs["answers"]["open"] = str(classic)
    tab.load_settings()
    assert not dialogs["error"]
    assert int(tab.epochs.value()) == 2


def test_saving_a_form_with_an_unreadable_number_is_a_message(tab, tmp_path, dialogs):
    tab.lr.setText("fast")
    dialogs["answers"]["save"] = str(tmp_path / "never.json")
    tab.save_settings()
    assert dialogs["error"] and not (tmp_path / "never.json").exists()
    tab.lr.setText("auto")


def test_a_cancelled_open_or_save_changes_nothing(tab, dialogs):
    before = tab.settings()
    dialogs["answers"]["save"] = ""
    tab.save_settings()
    dialogs["answers"]["open"] = ""
    tab.load_settings()
    assert tab.settings().epochs == before.epochs


# ---------------------------------------------------------------- the tokenizer

def test_a_tokenizer_is_trained_saved_and_chosen(tab, tmp_path, dialogs):
    target = tmp_path / "corpus_bpe512_tokenizer.json"
    dialogs["answers"]["save"] = str(target)
    tab.vocab.setValue(512)
    tab.tokenizer.setCurrentIndex(tab.tokenizer.findData("bpe"))
    tab.train_tokenizer()
    assert target.exists()
    assert tab.job is None
    assert tab.tokenizer.currentData() == "file"
    assert tab.tokenizer_path.text() == str(target)
    assert "read as" in tab.tokenizer_info.text()
    assert tab.studio.busy == ""


def test_a_tokenizer_file_of_another_model_is_read(tab, tmp_path, dialogs):
    """`use_tokenizer_file` takes the tokenizer.json of a saved model."""
    from auralite.engine.tokenizer_io import save_tokenizer
    from auralite.engine.tokenizers import BPETokenizer
    tokenizer = BPETokenizer()
    tokenizer.train(TEXT, vocab_size=256)
    path = tmp_path / "tokenizer.json"
    save_tokenizer(tokenizer, str(path))
    assert tab.use_tokenizer_file(str(path)) is True
    assert tab.tokenizer.currentData() == "file"
    assert tab.tokenizer_vocab > 0


def test_a_file_that_is_not_a_tokenizer_is_a_message(tab, tmp_path, dialogs):
    bad = tmp_path / "not_a_tokenizer.json"
    bad.write_text('{"nothing": "here"}', encoding="utf-8")
    dialogs["answers"]["open"] = str(bad)
    tab.choose_tokenizer_file()
    assert not tab.use_tokenizer_file(str(bad))
    assert dialogs["error"]


def test_a_cancelled_tokenizer_choice_changes_nothing(tab, dialogs):
    before = tab.tokenizer.currentData()
    dialogs["answers"]["open"] = ""
    tab.choose_tokenizer_file()
    assert tab.tokenizer.currentData() == before


def test_the_tokenizer_of_the_model_in_memory_is_saved(tab, tmp_path, dialogs, monkeypatch):
    saved = {}
    tab.studio.engine.tokenizer = object()

    def save_tokenizer(path):
        saved["path"] = path

    monkeypatch.setattr(tab.studio.engine, "save_tokenizer", save_tokenizer)
    dialogs["answers"]["save"] = str(tmp_path / "model_tokenizer.json")
    tab.save_tokenizer()
    assert saved["path"] == str(tmp_path / "model_tokenizer.json")
    assert "Tokenizer saved" in tab.panel.status.text()


def test_saving_a_tokenizer_there_is_none_of_is_a_message(tab, tmp_path, dialogs):
    tab.studio.engine.tokenizer = None
    dialogs["answers"]["save"] = str(tmp_path / "none.json")
    tab.save_tokenizer()
    assert dialogs["error"]


def test_training_a_tokenizer_without_data_says_which_data(tab, dialogs):
    tab.data.set_path("")
    tab.train_tokenizer()
    assert dialogs["error"]


def test_a_tokenizer_run_that_fails_is_reported(tab, tmp_path, dialogs, monkeypatch):
    def explode(*args, **kwargs):
        raise RuntimeError("the text could not be read")
    monkeypatch.setattr(tab.studio.engine, "train_tokenizer", explode)
    dialogs["answers"]["save"] = str(tmp_path / "never.json")
    tab.train_tokenizer()
    assert tab.job is None and tab.task == ""
    assert dialogs["error"] and tab.studio.busy == ""


def test_a_prepared_dataset_has_its_tokenizer_already(tab, tmp_path, dialogs, monkeypatch):
    """A dataset of shards is trained on as it is: no tokenizer, nothing to prepare."""
    from auralite.studio.datacheck import DataReport
    shards = tmp_path / "shards"
    shards.mkdir()
    report = DataReport(paths=[str(shards)], kind="shards")
    assert report.ok
    monkeypatch.setattr(tab.data, "report", report, raising=False)
    tab.train_tokenizer()
    tab.prepare_dataset()
    assert len(dialogs["error"]) == 2          # two answers, one per action


# ---------------------------------------------------------------- a prepared dataset

def test_data_is_prepared_into_a_folder_and_chosen(tab, tmp_path, dialogs):
    out = tmp_path / "prepared"
    out.mkdir()
    dialogs["answers"]["dir"] = str(out)
    tab.vocab.setValue(256)
    tab.prepare_dataset()
    assert not dialogs["error"], dialogs["error"]
    assert tab.job is None and tab.task == ""
    assert tab.data.paths() and "prepared" in tab.data.paths()[0]
    assert "ready" in tab.panel.status.text().lower()


def test_preparing_without_a_folder_changes_nothing(tab, dialogs):
    dialogs["answers"]["dir"] = ""
    tab.prepare_dataset()
    assert tab.job is None


def test_preparing_without_data_says_which_data(tab, dialogs):
    tab.data.set_path("")
    tab.prepare_dataset()
    assert dialogs["error"]    # `_data_ready` explains what is missing


def test_a_preparation_that_fails_is_reported(tab, tmp_path, dialogs, monkeypatch):
    out = tmp_path / "prepared_too"
    out.mkdir()
    dialogs["answers"]["dir"] = str(out)

    def explode(*args, **kwargs):
        raise RuntimeError("no room on the disk")

    import auralite.engine.shards as shards
    monkeypatch.setattr(shards, "prepare_dataset", explode)
    tab.prepare_dataset()
    assert tab.job is None and tab.task == ""
    assert dialogs["error"] and tab.studio.busy == ""


def test_the_epochs_are_recommended_for_the_text_and_the_size(tab, dialogs):
    tab.suggest_epochs()
    assert int(tab.epochs.value()) >= 1
    assert tab.suggest_hint.isVisible() or tab.suggest_hint.text()
    assert "tokens" in tab.suggest_hint.text()


def test_epochs_need_data_to_be_recommended(tab, dialogs):
    tab.data.set_path("")
    tab.suggest_epochs()
    assert dialogs["error"]


# ---------------------------------------------------------------- the worker

def test_joining_another_computer_needs_its_address(tab, dialogs):
    tab.join_address.setText("")
    tab.toggle_worker()
    assert dialogs["error"] and tab.worker_job is None


def test_joining_and_leaving_a_training_that_helped(tab, dialogs, monkeypatch):
    calls = {}

    def run_worker(address, on_status=None, stop_event=None):
        calls["address"] = address
        if on_status is not None:
            on_status("joined")
        return 3

    import auralite.engine.cluster as cluster
    monkeypatch.setattr(cluster, "run_worker", run_worker)
    tab.join_address.setText("192.168.1.10:29500")
    tab.toggle_worker()
    assert calls["address"] == "192.168.1.10:29500"
    assert tab.worker_job is None                       # the inline job finished
    assert tab.join_button.text() in ("Join", "Присоединиться")
    assert "3" in tab.worker_status.text()
    assert tab.studio.busy == ""


def test_a_worker_that_cannot_reach_the_main_computer_is_reported(tab, dialogs, monkeypatch):
    def refuse(address, on_status=None, stop_event=None):
        raise ConnectionError("nothing listens there")

    import auralite.engine.cluster as cluster
    monkeypatch.setattr(cluster, "run_worker", refuse)
    tab.join_address.setText("192.168.1.10")
    tab.toggle_worker()
    assert tab.worker_job is None
    assert dialogs["error"] and tab.studio.busy == ""


def test_leaving_while_helping_stops_the_worker(tab):
    import threading
    tab.worker_job = type("W", (), {"stop_event": threading.Event()})()
    tab.toggle_worker()
    assert tab.worker_job.stop_event.is_set()
    assert tab.worker_status.text()
    tab.worker_job = None


# ---------------------------------------------------------------- running

def test_starting_without_data_explains_why(tab, dialogs):
    tab.data.set_path("")
    tab.start()
    assert dialogs["error"] and tab.job is None


def test_a_run_that_fails_is_reported_and_the_window_is_free(tab, dialogs, monkeypatch):
    def explode(*args, **kwargs):
        raise RuntimeError("the model could not be built")
    monkeypatch.setattr("auralite.studio.qt.tab_train.pretrain_params",
                        lambda settings, kind: {"epochs": 1, "seq_length": 32,
                                                "batch_size": 2, "train_tokenizer": "bpe",
                                                "bpe_vocab_size": 128})
    monkeypatch.setattr(tab.studio.engine, "unload_model", lambda: None)
    # `start` reads the data and records the run before it trains; the reading is what
    # fails here, which is the same path a broken corpus takes
    monkeypatch.setattr("auralite.engine.load_training_data", explode)
    tab.start()
    assert tab.job is None                       # the inline job has finished
    assert dialogs["error"]
    assert tab.studio.busy == ""


def test_the_progress_of_a_task_reaches_the_panel(tab):
    tab._progress(("stage", "Reading the data…", 40.0))
    assert tab.panel.status.text()
    tab._progress(("task", {"stage": "merging", "percent": 10.0}))
    tab._progress(("train", (1, 3, 1.2, None)))
    tab._progress(("unloaded", None))


def test_the_end_of_a_task_is_described_in_the_panel(tab):
    tab.task = "prepare"
    tab._task_finished(None)
    assert tab.panel.status.text()
    assert tab.job is None


def test_stopping_a_task_stops_it_at_its_next_step(tab):
    import threading
    tab.job = type("J", (), {"stop_event": threading.Event()})()
    tab.task = "tokenizer"
    tab.finish()                                   # a task: Stop is what "finish" means
    assert tab.job.stop_event.is_set()
    tab.stop()
    assert tab.panel.status.text()
    tab.job = None
    tab.task = ""
    tab.finish()                                   # nothing to finish: no exception


def test_finishing_a_training_asks_it_to_end_after_the_epoch(tab):
    import threading
    job = type("J", (), {"stop_event": threading.Event(), "finish_event": threading.Event()})()
    tab.job, tab.task = job, "train"
    tab.finish()
    assert job.finish_event.is_set()
    tab.job, tab.task = None, ""


def test_the_end_of_a_training_is_written_up(tab, monkeypatch):
    """`_finished` writes the summary, ends the panel and tells the library."""
    emitted = []
    monkeypatch.setattr(type(tab.studio), "model_trained", lambda self, how: emitted.append(how))
    monkeypatch.setattr(type(tab.studio), "run_saved", lambda self, run: False)
    tab._how = "new"
    tab.task = "train"
    tab._finished({"epochs": 1, "stopped": False, "final_loss": 1.5})
    assert emitted == ["new"]
    assert tab.job is None and tab.panel.status.text()
    assert tab.studio.busy == ""
    assert time.time() > 0
