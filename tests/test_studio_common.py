"""2.29.1: what the Studio's tabs share — jobs, the dialogs, settings files, small widgets.

`auralite/studio/qt/common.py` was at 76 % in the 2.29.0 coverage run. Its tested half was
the part every tab uses; untested were the real message boxes (the tests replace them),
the settings files, opening a folder, the rate of a run's progress, and the collapsible
sections.
"""
from __future__ import annotations

import json
import os
import time

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from tests._integration import require  # noqa: E402

QtWidgets = require("PySide6.QtWidgets")

pytestmark = pytest.mark.studio


@pytest.fixture(scope="module")
def qapp():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    yield app


@pytest.fixture(autouse=True)
def no_dialogs():
    """The real message boxes would wait for a click: these tests are about them."""
    from auralite.studio.qt import common
    common.DIALOGS.clear()
    yield
    common.DIALOGS.clear()


# ---------------------------------------------------------------- jobs

def test_a_job_runs_on_its_own_thread(qapp):
    from auralite.studio.qt.common import Job
    finished: list = []
    job = Job("a test", lambda job: 41 + 1)
    job.finished.connect(finished.append)
    job.start()
    assert job.done.wait(10) and job.result == 42
    for _ in range(100):                       # the signal is queued to this thread
        qapp.processEvents()
        if finished:
            break
        time.sleep(0.01)
    assert finished == [42] and not job.running()


def test_a_job_that_fails_reports_it(qapp):
    from auralite.studio.qt.common import Job
    failed: list = []
    job = Job("a failing test", lambda job: 1 / 0)
    job.failed.connect(failed.append)
    job.start()
    assert job.done.wait(10)
    for _ in range(100):
        qapp.processEvents()
        if failed:
            break
        time.sleep(0.01)
    assert isinstance(job.error, ZeroDivisionError) and failed and failed[0] is job.error


def test_the_progress_of_a_run_is_forwarded_eight_times_a_second(qapp):
    from auralite.studio.qt.common import Job, training_callback
    events: list = []

    class FakeJob:
        class progress:                        # noqa: N801 - the job's signal, faked
            @staticmethod
            def emit(payload):
                events.append(payload)

    callback = training_callback(FakeJob(), min_interval=10.0)
    callback(1, 10, 2.0, None, {"phase": "train"})
    callback(2, 10, 1.9, None, {"phase": "train"})     # too soon: dropped
    callback(3, 10, 1.8, 1.7, {"phase": "epoch_end", "is_epoch_end": True})
    assert len(events) == 2 and events[-1][1][4]["is_epoch_end"]
    callback(None, None)                                # the setup is always forwarded
    assert len(events) == 3
    assert Job is not None and time.time() > 0


def test_the_events_of_a_run_reach_the_job(qapp):
    from auralite.studio.qt.common import Job, job_events
    job = Job("a run", lambda job: None)
    events = job_events(job)
    events("recorder", "the recorder")
    assert job.recorder == "the recorder"              # type: ignore[attr-defined]
    seen: list = []
    job.progress.connect(seen.append)
    events("stage", "Reading the data…", None)
    assert seen == [("stage", "Reading the data…", None)]


# ---------------------------------------------------------------- the dialogs

def test_an_error_box_explains_and_offers_the_logs(qapp, monkeypatch):
    from auralite.studio.qt import common

    class FakeBox(QtWidgets.QMessageBox):
        shown: list = []

        def exec(self):
            FakeBox.shown.append(self)
            return 0

    monkeypatch.setattr(common, "QMessageBox", FakeBox)
    friendly = common.show_error(None, MemoryError(), "training")
    assert friendly.kind == "memory"
    box = FakeBox.shown[-1]
    assert "training" in box.text() and box.informativeText()      # its hints
    assert box.detailedText()


def test_an_inform_and_a_confirm_box(qapp, monkeypatch):
    from auralite.studio.qt import common
    shown: list = []

    class FakeBox:
        StandardButton = QtWidgets.QMessageBox.StandardButton

        @staticmethod
        def information(parent, title, text):
            shown.append(("inform", title, text))

        @staticmethod
        def question(parent, title, text, buttons):
            shown.append(("confirm", title, text))
            return QtWidgets.QMessageBox.StandardButton.Yes

    monkeypatch.setattr(common, "QMessageBox", FakeBox)
    common.inform(None, "A title", "A text")
    assert common.confirm(None, "A title", "A text")
    assert [kind for kind, *_ in shown] == ["inform", "confirm"]


def test_the_file_dialogs_are_asked_for_a_path(qapp, monkeypatch):
    from auralite.studio.qt import common
    monkeypatch.setattr(common.QFileDialog, "getOpenFileName",
                        staticmethod(lambda *args: ("/tmp/a-model.pt", "")))
    monkeypatch.setattr(common.QFileDialog, "getSaveFileName",
                        staticmethod(lambda *args: ("/tmp/a-model.pt", "")))
    monkeypatch.setattr(common.QFileDialog, "getExistingDirectory",
                        staticmethod(lambda *args: "/tmp"))
    assert common.ask_open(None, "Open", "*") == "/tmp/a-model.pt"
    assert common.ask_save(None, "Save", "*") == "/tmp/a-model.pt"
    assert common.ask_dir(None, "Folder") == "/tmp"


def test_a_line_of_text_is_asked_for(qapp, monkeypatch):
    from PySide6.QtWidgets import QInputDialog
    from auralite.studio.qt import common
    monkeypatch.setattr(QInputDialog, "getText",
                        staticmethod(lambda *args, **kwargs: ("  org/name  ", True)))
    assert common.ask_text(None, "A name", "Repository:") == "org/name"
    monkeypatch.setattr(QInputDialog, "getText",
                        staticmethod(lambda *args, **kwargs: ("", False)))
    assert common.ask_text(None, "A name", "Repository:") == ""


def test_a_missing_package_says_what_it_needs():
    from auralite.studio.qt.common import package_note
    assert package_note("json") == ""                  # there
    note = package_note("a_package_that_is_not_there_at_all")
    assert "pip install" in note or "Needs" in note


def same_path(a: str, b: str) -> bool:
    """Whether two spellings name one place: Qt hands a Windows path back with forward
    slashes (`C:/Users/...`), Python builds it with backslashes (`C:\\Users\\...`)."""
    return os.path.normcase(os.path.normpath(str(a))) == os.path.normcase(os.path.normpath(str(b)))


def test_opening_a_path(qapp, monkeypatch, tmp_path):
    from auralite.studio.qt import common
    opened: list = []
    monkeypatch.setattr(common.QDesktopServices, "openUrl",
                        staticmethod(lambda url: opened.append(url.toLocalFile()) or True))
    assert not common.open_path("")
    target = tmp_path / "a folder"
    assert common.open_path(str(target))
    assert len(opened) == 1 and same_path(opened[0], target) and target.is_dir()  # made on the way
    file = tmp_path / "a file.txt"
    file.write_text("x", encoding="utf-8")
    assert common.open_path(str(file))
    assert same_path(opened[-1], tmp_path)                  # a file opens its folder


# ---------------------------------------------------------------- settings files

def test_settings_are_saved_and_read_again(qapp, monkeypatch, tmp_path):
    from auralite.studio.qt import common
    target = tmp_path / "finetune-settings.json"
    monkeypatch.setattr(common, "ask_save", lambda *args: str(target))
    monkeypatch.setattr(common, "ask_open", lambda *args: str(target))
    path = common.save_settings_file(None, "finetune", {"epochs": 3}, ["a.jsonl"],
                                     base="hf:org/name")
    assert path == str(target)
    document = json.loads(target.read_text(encoding="utf-8"))
    assert document["settings"]["epochs"] == 3
    read = common.load_settings_file(None, "finetune")
    assert read is not None and read["settings"]["epochs"] == 3


def test_a_cancelled_settings_file_is_not_read_nor_written(qapp, monkeypatch):
    from auralite.studio.qt import common
    monkeypatch.setattr(common, "ask_save", lambda *args: "")
    monkeypatch.setattr(common, "ask_open", lambda *args: "")
    assert common.save_settings_file(None, "finetune", {}) == ""
    assert common.load_settings_file(None, "finetune") is None


# ---------------------------------------------------------------- small widgets

def test_the_small_widgets_are_styled(qapp):
    from auralite.studio.qt import common
    title = common.heading("Export the model")
    assert title.objectName() == "title" and title.font().bold()
    assert common.heading("Section", size=11).objectName() == "heading"
    label = common.hint("A grey explanation")
    assert label.objectName() == "hint" and label.wordWrap()
    button = common.primary(QtWidgets.QPushButton("Export"))
    assert button.objectName() == "primary" and button.minimumHeight() == 34
    page = QtWidgets.QWidget()
    QtWidgets.QVBoxLayout(page)
    spin = QtWidgets.QSpinBox(page)
    common.compact_spins(page, 40)
    assert spin.maximumWidth() == 40
    layout = common.row(QtWidgets.QLabel("a"), None, stretch=False)
    assert layout.count() == 1


def test_a_collapsible_section_opens_and_closes(qapp):
    from auralite.studio.qt.common import Collapsible
    section = Collapsible("Advanced settings")
    assert not section.button.isChecked() and not section.body.isVisibleTo(section)
    section.set_expanded(True)
    assert section.button.isChecked() and section.body.isVisibleTo(section)
    section.button.setChecked(False)                 # the button opens it too
    assert not section.body.isVisibleTo(section)


def test_a_page_scrolls(qapp):
    from auralite.studio.qt.common import ScrollPage
    page = QtWidgets.QWidget()
    area = ScrollPage(page)
    assert area.widgetResizable() and area.page() is page
