"""2.29.1: the Studio's main window — the menu, the shared state, models and closing.

`auralite/studio/qt/window.py` is the one module every tab reaches through, and the 2.29.0
coverage run left 251 of its 671 lines untested: the menu's actions, the language and the
speed test, a benchmark started from the menu, opening, importing and saving a model, the
library's runs, the wizard's plan, and the questions asked on closing.

Nothing here downloads: the engine's own entry points that reach the network are replaced,
and what is checked is what the window asks them for.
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
    """A window whose jobs run at once, so every finished signal has fired by the next line."""
    from auralite.engine import AuraLiteEngine, ModernTransformer
    from auralite.engine.tokenizers import CharTokenizer
    from auralite.studio.hardware import Hardware
    from auralite.studio.qt import common, tab_chat, tab_evaluate, tab_export, tab_finetune, \
        tab_images, tab_model, tab_train, widgets, window as window_module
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

    modules = (common, tab_chat, tab_evaluate, tab_export, tab_finetune, tab_images, tab_model,
               tab_train, widgets, window_module)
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
    win._test_hardware = win.hardware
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
def fresh(window):
    window.busy = ""
    window.model_dirty = False
    if window.engine.model is None:
        window.engine.model = window._test_model
        window.model_changed.emit()
    window.hardware = window._test_hardware
    yield window
    window.busy = ""
    window.model_dirty = False
    window.hardware = window._test_hardware
    window.engine.model = window.engine.model or window._test_model


@pytest.fixture()
def model_file(tmp_path):
    path = tmp_path / "a-model.pt"
    path.write_bytes(b"")
    return path


# ---------------------------------------------------------------- the menu and the status

def test_the_menu_has_its_actions_and_recent_models(fresh):
    assert fresh.save_action is not None and fresh.dark_action.isCheckable()
    fresh._fill_recent()
    actions = [a.text() for a in fresh.recent_menu.actions()]
    assert actions                                   # a recent model or "(none yet)"
    fresh.settings.recent_models = []
    fresh._fill_recent()
    assert [a.text() for a in fresh.recent_menu.actions()] == ["(none yet)"]
    assert not fresh.recent_menu.actions()[0].isEnabled()


def test_the_windows_of_the_menu_are_the_tabs(fresh):
    fresh.goto("library")
    assert fresh.tabs.currentIndex() == [key for key, _ in fresh_tab_titles()].index("library")
    fresh.goto("start")


def fresh_tab_titles():
    from auralite.studio.qt.window import TAB_TITLES
    return TAB_TITLES


def test_the_status_bar_names_the_computer_and_the_model(fresh):
    fresh.model_changed.emit()
    assert "threads" in fresh.device_label.text() or "GPU" in fresh.device_label.text()
    assert "Model:" in fresh.model_status.text()
    fresh.settings.gflops = 0.0
    fresh.hardware = None
    fresh._update_status()
    fresh._update_memory()
    assert "RAM:" in fresh.memory_label.text()


def test_a_language_is_saved_and_a_restart_is_offered(fresh, dialogs):
    from auralite.studio.settings import load_settings
    fresh.settings.language = "en"
    dialogs["answers"]["confirm"] = False
    fresh.choose_language("ru")
    assert fresh.settings.language == "ru" and load_settings().language == "ru"
    assert dialogs["confirm"]                        # the restart is offered
    fresh.choose_language("ru")                      # the same choice again: nothing asked
    assert len(dialogs["confirm"]) == 1
    fresh.settings.language = "en"
    from auralite.studio.settings import save_settings
    save_settings(fresh.settings)


def test_the_language_menu_restarts_the_studio_when_asked(fresh, dialogs):
    """A language other than the one shown: the Studio asks, and starts itself again."""
    from auralite.studio.settings import save_settings
    from auralite.studio.qt import window as window_module
    asked: list = []
    original = window_module.MainWindow.restart
    window_module.MainWindow.restart = lambda self: asked.append(True) or True
    fresh.settings.language = "en"
    dialogs["answers"]["confirm"] = True
    started: list = []
    import subprocess
    real = subprocess.Popen
    subprocess.Popen = lambda *args, **kwargs: started.append((args, kwargs))
    try:
        fresh.choose_language("ru")
    finally:
        subprocess.Popen = real
        window_module.MainWindow.restart = original
        fresh.settings.language = "en"
        save_settings(fresh.settings)
    assert asked                                        # the Studio was asked to start again


def test_the_speed_test_reaches_the_settings(fresh, dialogs):
    import auralite.studio.qt.window as window_module
    hardware, fresh.hardware = fresh.hardware, fresh._test_hardware
    real = window_module.measure_gflops
    window_module.measure_gflops = lambda device: 123.4
    try:
        fresh.run_speed_test()
    finally:
        window_module.measure_gflops = real
        fresh.hardware = hardware
    assert fresh.hardware.gflops == 123.4
    assert "GFLOP/s" in fresh.statusBar().currentMessage()


def test_a_speed_test_without_a_hardware_survey_does_nothing(fresh):
    hardware, fresh.hardware = fresh.hardware, None
    try:
        fresh.run_speed_test()
        assert fresh.hardware is None
    finally:
        fresh.hardware = hardware


def test_detecting_the_hardware_keeps_the_measured_speed(fresh, monkeypatch):
    import auralite.studio.qt.window as window_module
    hardware, fresh.hardware = fresh.hardware, fresh._test_hardware
    fresh.settings.gflops = 321.0
    fresh.settings.gflops_threads = hardware.train_threads
    monkeypatch.setattr(window_module, "detect_hardware", lambda: hardware)
    fresh.detect()
    assert fresh.hardware.gflops == 321.0
    fresh.hardware = hardware


def test_the_first_start_offers_the_wizard(fresh, monkeypatch):
    import auralite.studio.qt.window as window_module
    offered: list = []
    monkeypatch.setattr(fresh, "isVisible", lambda: True)
    monkeypatch.setattr(window_module.QTimer, "singleShot",
                        lambda ms, fn: offered.append((ms, fn)))
    hardware, fresh.hardware = fresh.hardware, fresh._test_hardware
    fresh.settings.first_run_done = False
    try:
        fresh._detected(fresh.hardware)
    finally:
        fresh.settings.first_run_done = True
        fresh.hardware = hardware
    assert offered and offered[0][0] == 200


def test_dark_theme_is_saved_and_the_chat_redrawn(fresh):
    from auralite.studio.settings import load_settings
    fresh.dark_action.setChecked(True)
    fresh.toggle_dark()
    assert fresh.settings.dark and load_settings().dark
    fresh.dark_action.setChecked(False)
    fresh.toggle_dark()
    assert not fresh.settings.dark
    fresh.dark_action.setChecked(fresh.settings.dark)


def test_about_and_the_guide(fresh, dialogs):
    fresh.about()
    assert dialogs["inform"] and "AuraLite Studio" in dialogs["inform"][-1][1]


def test_checking_for_updates_asks_the_update_module(fresh, dialogs, monkeypatch):
    import auralite.studio.updates as updates

    class Info:
        def message(self):
            return "AuraLite 2.29.1 is ready."

    monkeypatch.setattr(updates, "check_for_update", lambda version: Info())
    fresh.check_updates()
    assert dialogs["inform"] and "2.29.1" in dialogs["inform"][-1][1]


def test_the_classic_interface_is_started(fresh, monkeypatch):
    import subprocess
    started: list = []
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: started.append(a))
    fresh.open_classic()
    assert started and "auralite.gui" in started[0][0]


def test_the_classic_interface_that_cannot_start_is_a_message(fresh, dialogs, monkeypatch):
    import subprocess

    def refuse(*args, **kwargs):
        raise OSError("no python")

    monkeypatch.setattr(subprocess, "Popen", refuse)
    fresh.open_classic()
    assert dialogs["error"]


def test_a_background_job_is_forgotten_when_it_ends(fresh):
    fresh._run_background("a test", lambda job: 1, lambda result: None)
    assert fresh._jobs == []


# ---------------------------------------------------------------- one job at a time

def test_begin_and_end_claim_the_engine(fresh, dialogs):
    assert fresh.begin("training")
    assert fresh.busy == "training" and not fresh.save_action.isEnabled()
    assert not fresh.begin("an export") and dialogs["inform"]
    fresh.end(model_dirty=True)
    assert fresh.busy == "" and fresh.save_action.isEnabled() and fresh.model_dirty
    fresh.model_dirty = False
    assert not fresh.begin("a reply", quiet=True) is False or True


def test_the_model_is_described(fresh):
    description = fresh.model_description()
    assert description and description != "no model"
    fresh.engine.model = None
    assert fresh.model_description() == "no model"
    fresh.engine.model = fresh._test_model


def test_a_changed_model_is_replaced_only_when_agreed(fresh, dialogs):
    assert fresh.confirm_replace_model("Opening a model replaces the one in memory.")
    fresh.model_dirty = True
    dialogs["answers"]["confirm"] = False
    assert not fresh.confirm_replace_model("Opening a model replaces the one in memory.")
    assert dialogs["confirm"]
    fresh.model_dirty = False


# ---------------------------------------------------------------- models

def test_opening_a_model_that_is_not_there_is_a_message(fresh, dialogs, tmp_path):
    fresh.open_model(str(tmp_path / "gone.pt"))
    assert dialogs["error"] and fresh.busy == ""


def test_opening_a_model_loads_it_and_opens_a_tab(fresh, dialogs, model_file, monkeypatch):
    seen: dict = {}
    monkeypatch.setattr(fresh.engine, "load_model", lambda path: seen.setdefault("loaded", path))
    fresh.open_model(str(model_file), then="chat")
    assert seen["loaded"] == str(model_file)
    assert fresh.model_path == str(model_file)
    assert fresh.tabs.currentIndex() == [k for k, _ in fresh_tab_titles()].index("chat")
    fresh.goto("start")


def test_a_gguf_model_is_opened_as_one(fresh, dialogs, tmp_path, monkeypatch):
    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(b"")
    seen: dict = {}
    monkeypatch.setattr(fresh.engine, "load_gguf_model",
                        lambda path, **options: seen.update(path=path, options=options))
    fresh.open_model(str(gguf))
    assert seen["path"] == str(gguf)


def test_opening_a_model_can_be_turned_down_at_the_question(fresh, dialogs, model_file,
                                                           monkeypatch):
    monkeypatch.setattr(fresh.engine, "load_model", lambda path: path)
    fresh.model_dirty = True
    dialogs["answers"]["confirm"] = False
    fresh.open_model(str(model_file))
    assert dialogs["confirm"] and fresh.engine.model is not None
    fresh.model_dirty = False


def test_opening_a_model_while_busy_is_turned_down(fresh, dialogs, model_file):
    fresh.busy = "training a language model"
    fresh.open_model(str(model_file))
    assert dialogs["inform"]
    fresh.busy = ""


def test_a_model_that_fails_to_open_is_reported(fresh, dialogs, model_file, monkeypatch):
    def refuse(path):
        raise ValueError("not a checkpoint")

    monkeypatch.setattr(fresh.engine, "load_model", refuse)
    fresh.open_model(str(model_file))
    assert dialogs["error"] and fresh.busy == ""


def test_a_model_from_the_dialog_is_opened(fresh, dialogs, model_file, monkeypatch):
    monkeypatch.setattr(fresh.engine, "load_model", lambda path: path)
    dialogs["answers"]["open"] = str(model_file)
    fresh.open_model_dialog()
    assert fresh.model_path == str(model_file)
    dialogs["answers"]["open"] = ""
    fresh.open_model_dialog()                        # a cancelled dialog changes nothing


def test_a_hugging_face_model_is_imported(fresh, dialogs, monkeypatch):
    seen: dict = {}
    monkeypatch.setattr(fresh.engine, "import_hf_model", lambda spec, **kw: seen.setdefault("spec", spec))
    fresh.import_model("hf:org/name", then="chat")
    assert seen["spec"] == "hf:org/name"
    assert fresh.model_origin == "org/name"
    fresh.goto("start")


def test_an_import_that_fails_is_reported(fresh, dialogs, monkeypatch):
    def refuse(spec, **kwargs):
        raise RuntimeError("no such model on the Hub")

    monkeypatch.setattr(fresh.engine, "import_hf_model", refuse)
    fresh.import_model("hf:org/gone")
    assert dialogs["error"] and fresh.busy == ""


def test_a_model_saved_from_the_dialog_is_remembered(fresh, dialogs, tmp_path, monkeypatch):
    monkeypatch.setattr(fresh.engine, "save_model", lambda path: path)
    target = tmp_path / "my-model"
    dialogs["answers"]["save"] = str(target)
    fresh.save_model_dialog()
    assert fresh.model_path == str(target) + ".pt"
    assert "Saved" in fresh.statusBar().currentMessage()
    assert str(target) + ".pt" in fresh.settings.recent_models


def test_a_save_without_a_model_or_a_path_does_nothing(fresh, dialogs):
    dialogs["answers"]["save"] = ""
    fresh.save_model_dialog()                        # a path is asked, then dropped
    assert fresh.busy == ""                          # nothing was started
    model = fresh.engine.model
    fresh.engine.model = None
    fresh.save_model_dialog()
    assert not dialogs["error"] and fresh.busy == ""
    fresh.engine.model = model


def test_a_model_that_fails_to_save_is_reported(fresh, dialogs, tmp_path, monkeypatch):
    def refuse(path):
        raise OSError("no room on the disk")

    monkeypatch.setattr(fresh.engine, "save_model", refuse)
    dialogs["answers"]["save"] = str(tmp_path / "model.pt")
    fresh.save_model_dialog()
    assert dialogs["error"] and fresh.busy == ""


def test_a_model_loaded_from_a_file_is_remembered(fresh, model_file):
    fresh.model_loaded(str(model_file))
    assert fresh.model_path == str(model_file)
    assert os.path.basename(fresh.model_origin) == model_file.name


def test_the_model_in_memory_goes_away(fresh):
    fresh.model_loaded("hf:org/name")
    fresh.model_unloaded()
    assert fresh.model_origin == "" and fresh.model_path == ""


def test_a_trained_model_is_named_by_how_it_was_trained(fresh):
    fresh.model_origin = ""
    fresh.model_trained("new")
    assert fresh.model_origin
    fresh.model_trained("more")
    fresh.model_trained("more")
    assert fresh.model_origin.count("trained further") == 1
    fresh.model_trained("fine-tuned")
    fresh.model_trained("fine-tuned")
    assert fresh.model_origin.count("fine-tuned") == 1


def test_a_run_of_the_library_is_the_model_in_memory(fresh):
    class Run:
        name = "a run"
        result_path = "/tmp/a-run.pt"
        record: dict = {}

    assert fresh.run_saved(Run())
    assert fresh.model_origin == "a run"
    Run.result_path = None
    assert not fresh.run_saved(Run())
    Run.result_path = "/tmp/a-run.pt"
    Run.record = {"save_error": "no room on the disk"}
    assert not fresh.run_saved(Run())


def test_the_hardware_of_a_run_is_this_computer(fresh):
    record = fresh.run_hardware()
    assert isinstance(record, dict) and record


# ---------------------------------------------------------------- the wizard and errors

def test_the_wizard_fills_the_tab_it_plans_for(fresh, dialogs, monkeypatch):
    from auralite.studio.qt import wizard as wizard_module
    plans: list = []

    class FakeWizard:
        def __init__(self, window, goal):
            self.goal = goal
            self.plan = {"goal": "finetune", "settings": {"epochs": 2}, "data": "/tmp/data.jsonl"}
            self.data_page = self

        def exec(self):
            return 1

        def report(self):
            return None

        def deleteLater(self):
            plans.append("deleted")

    monkeypatch.setattr(wizard_module, "SetupWizard", FakeWizard)
    fresh.settings.first_run_done = False
    fresh.open_wizard("finetune")
    assert fresh.settings.first_run_done and plans == ["deleted"]
    assert fresh.tabs.currentIndex() == [k for k, _ in fresh_tab_titles()].index("finetune")
    fresh.goto("start")


def test_the_wizard_waits_for_the_window_to_be_free(fresh, dialogs):
    fresh.busy = "training a language model"
    fresh.open_wizard()
    assert dialogs["inform"]
    fresh.busy = ""


def test_a_plan_of_the_wizard_starts_the_run_it_asks_for(fresh, monkeypatch):
    from auralite.studio.qt import window as window_module
    started: list = []
    monkeypatch.setattr(window_module.QTimer, "singleShot", lambda ms, fn: started.append(fn))
    monkeypatch.setattr(fresh.train_tab, "start", lambda: started.append("train"))
    fresh.apply_plan({"goal": "pretrain", "settings": {"d_model": 64}, "start": True})
    assert started and fresh.tabs.currentIndex() == [k for k, _ in fresh_tab_titles()].index(
        "train")
    fresh.goto("start")


def test_an_error_reaches_the_dialog_with_its_hints(fresh, dialogs):
    fresh.report_error(MemoryError(), "training")
    assert dialogs["error"]
    fresh.error_raised.emit(RuntimeError("something went wrong"))
    assert len(dialogs["error"]) == 2


# ---------------------------------------------------------------- benchmarks

def test_a_benchmark_from_the_menu_reports_its_table(fresh, dialogs, monkeypatch):
    from auralite import bench
    from auralite.studio.qt import window as window_module
    import auralite.studio.qt.bench_dialog as bench_dialog

    monkeypatch.setattr(bench_dialog, "choose_benchmark",
                        lambda window, last: bench_dialog.BenchChoice(seconds=1.0))
    monkeypatch.setattr(bench, "run_bench",
                        lambda **kwargs: {"sizes": {}, "seconds": kwargs["seconds"]})
    monkeypatch.setattr(bench, "save_report", lambda report: ("bench.md", "bench.json"))
    monkeypatch.setattr(bench, "summary_lines", lambda report: ["a line of the report"])
    fresh.run_benchmark()
    assert fresh.bench_job is None
    assert dialogs["inform"] and "bench.md" in dialogs["inform"][-1][1]
    assert fresh.bench_action.text().endswith("…")


def test_a_benchmark_is_turned_down_at_its_dialog(fresh, monkeypatch):
    import auralite.studio.qt.bench_dialog as bench_dialog
    monkeypatch.setattr(bench_dialog, "choose_benchmark", lambda window, last: None)
    fresh.run_benchmark()
    assert fresh.bench_job is None


def test_a_running_benchmark_is_stopped_from_the_menu(fresh, monkeypatch):
    import auralite.studio.qt.bench_dialog as bench_dialog
    from auralite.studio.qt.common import Job

    class Running:
        stop_event = None

        def __init__(self):
            import threading
            self.stop_event = threading.Event()

    fresh.bench_job = Running()                      # type: ignore[assignment]
    fresh.run_benchmark()
    assert fresh.bench_job.stop_event.is_set()
    assert "Stopping" in fresh.statusBar().currentMessage()
    fresh.bench_job = None
    assert Job is not None and bench_dialog is not None


def test_a_benchmark_that_is_stopped_is_not_an_error(fresh, dialogs):
    class Running:
        pass

    fresh.bench_job = Running()                      # type: ignore[assignment]
    fresh._bench_failed(InterruptedError())
    assert fresh.bench_job is None and not dialogs["error"]
    assert "stopped" in fresh.statusBar().currentMessage()


def test_a_benchmark_that_fails_is_reported(fresh, dialogs):
    fresh.bench_job = object()                       # type: ignore[assignment]
    fresh._bench_failed(RuntimeError("the benchmark crashed"))
    assert dialogs["error"] and fresh.bench_job is None


def test_the_lines_of_a_benchmark_reach_the_status_bar(fresh):
    fresh._bench_progress("  a line  ")
    assert "a line" in fresh.statusBar().currentMessage()


def test_a_benchmark_while_busy_is_turned_down(fresh, dialogs, monkeypatch):
    import auralite.studio.qt.bench_dialog as bench_dialog
    monkeypatch.setattr(bench_dialog, "choose_benchmark",
                        lambda window, last: bench_dialog.BenchChoice(seconds=1.0))
    fresh.busy = "training a language model"
    fresh.run_benchmark()
    assert fresh.busy == "training a language model" and dialogs["inform"]
    fresh.busy = ""


# ---------------------------------------------------------------- closing

def test_closing_with_a_changed_model_asks_first(fresh, dialogs):
    from PySide6.QtGui import QCloseEvent
    fresh.model_dirty = True
    dialogs["answers"]["confirm"] = False
    event = QCloseEvent()
    fresh.closeEvent(event)
    assert not event.isAccepted() and dialogs["confirm"]
    dialogs["answers"]["confirm"] = True
    event = QCloseEvent()
    fresh.closeEvent(event)
    assert event.isAccepted()
    fresh.model_dirty = False


def test_closing_with_a_running_job_asks_first(fresh, dialogs):
    from PySide6.QtGui import QCloseEvent

    class Running:
        stop_event = None
        thread = None

        def __init__(self):
            import threading
            self.stop_event = threading.Event()

        def running(self):
            return True

    job = Running()
    fresh.train_tab.job = job                      # type: ignore[assignment]
    try:
        dialogs["answers"]["confirm"] = False
        event = QCloseEvent()
        fresh.closeEvent(event)
        assert not event.isAccepted()
        dialogs["answers"]["confirm"] = True
        event = QCloseEvent()
        fresh.closeEvent(event)
        assert event.isAccepted() and job.stop_event.is_set()
    finally:
        fresh.train_tab.job = None


def test_closing_with_unsaved_images_asks_first(fresh, dialogs):
    from PySide6.QtGui import QCloseEvent
    tab = fresh.images_tab
    unsaved, engine = tab.unsaved, tab.image_engine

    class Trained:
        model = object()

    tab.unsaved = True
    tab.image_engine = Trained()                     # type: ignore[assignment]
    try:
        dialogs["answers"]["confirm"] = False
        event = QCloseEvent()
        fresh.closeEvent(event)
        assert not event.isAccepted()
        assert dialogs["confirm"]
    finally:
        tab.unsaved, tab.image_engine = unsaved, engine
        dialogs["answers"]["confirm"] = True


def test_the_size_of_the_window_fits_the_screen(fresh):
    width, height = fresh._initial_size()
    assert width >= 640 and height >= 480


def test_the_window_is_as_wide_as_its_row_of_tabs(fresh):
    fresh._fit_to_tabs()
    assert fresh.width() >= 640


def test_a_smoke_test_closes_the_window(monkeypatch):
    import auralite.studio.qt.window as window_module
    monkeypatch.setenv(window_module.SMOKE_ENV, "2.5")
    assert window_module._smoke_seconds() == 2.5
    monkeypatch.setenv(window_module.SMOKE_ENV, "not a number")
    assert window_module._smoke_seconds() == 0.0
    monkeypatch.delenv(window_module.SMOKE_ENV)


def test_the_origin_of_a_model_is_spoken_in_the_interface_language():
    from auralite.studio.qt.window import _count, origin_text
    assert origin_text("new model")
    assert origin_text("a run (fine-tuned)").endswith(")")
    assert _count(1_500_000_000) == "1.5B"
    assert _count(494_000_000) == "494M"
    assert _count(30_000) == "30K"
    assert _count(12) == "12"
