"""*Tools -> Benchmark* (2.23): the dialog that says what the benchmark measures.

`auralite/studio/qt/bench_dialog.py` was at 0 % in the 2.29.0 coverage run — the Studio's
window tests never open *Tools -> Benchmark*, so neither the dialog nor its "why Start is
greyed out" checks were measured. Opening it is cheap: it builds widgets and computes an
estimate, and starts nothing.
"""
from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from tests._integration import require  # noqa: E402

QtWidgets = require("PySide6.QtWidgets")

from auralite import bench  # noqa: E402
from auralite.studio.benchchoice import BenchChoice, check_choice, default_choice  # noqa: E402
from auralite.studio.catalog import CATALOG  # noqa: E402


pytestmark = pytest.mark.studio


@pytest.fixture(scope="module")
def qapp():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    yield app


@pytest.fixture()
def dialog(qapp):
    from auralite.studio.qt.bench_dialog import BenchDialog
    made = BenchDialog(None, default_choice())
    yield made
    made.deleteLater()


def test_the_dialog_opens_with_the_defaults(dialog):
    choice = dialog.choice()
    assert choice.seconds >= 15
    assert dialog.finetune.isChecked() == bool(default_choice().finetune)
    # the method list is the benchmark's; the default choice leaves it to the dialog
    assert [dialog.method.itemData(i) for i in range(dialog.method.count())]
    assert not dialog.problem.text()          # the defaults are a valid choice


def test_the_sizes_and_the_catalog_are_the_ones_the_benchmark_has(dialog):
    assert dialog.sizes == list(bench.SIZES)
    specs = [dialog.catalog.itemData(i) for i in range(dialog.catalog.count())]
    assert specs == [model.spec for model in CATALOG]


def test_a_fine_tune_of_a_catalog_model_is_estimated_with_its_download(dialog):
    dialog.finetune.setChecked(True)
    dialog.from_catalog.setChecked(True)
    dialog._update()
    assert dialog.group.isEnabled() and dialog.catalog.isEnabled()
    assert not dialog.path.isEnabled()
    assert "download" in dialog.estimate.text()
    assert dialog.model_spec() == str(dialog.catalog.currentData())


def test_a_fine_tune_of_a_model_on_disk_needs_a_real_path(dialog, tmp_path):
    dialog.finetune.setChecked(True)
    dialog.from_disk.setChecked(True)
    dialog.path.setText(str(tmp_path / "nowhere"))
    dialog._update()
    assert dialog.check()                      # a path that is not a model stops Start
    assert dialog.problem.text()
    assert not dialog.buttons.button(QtWidgets.QDialogButtonBox.StandardButton.Ok).isEnabled()
    assert "download" not in dialog.estimate.text()


def test_typing_a_path_switches_to_the_model_on_disk(dialog, tmp_path):
    dialog.finetune.setChecked(True)
    dialog.from_catalog.setChecked(True)
    dialog.path.setText(str(tmp_path / "a_model.pt"))
    assert dialog.from_disk.isChecked()
    assert dialog.model_spec() == str(tmp_path / "a_model.pt")


def test_the_folder_and_file_buttons_fill_the_path(dialog, tmp_path):
    from auralite.studio.qt import common
    answers = {"dir": str(tmp_path), "open": str(tmp_path / "model.pt")}
    saved = dict(common.DIALOGS)
    common.DIALOGS.update(dir=lambda title: answers["dir"],
                          open=lambda title: answers["open"])
    try:
        dialog._choose_folder()
        assert dialog.path.text() == str(tmp_path) and dialog.from_disk.isChecked()
        dialog._choose_file()
        assert dialog.path.text() == str(tmp_path / "model.pt")
        answers["dir"] = answers["open"] = ""      # cancelling changes nothing
        dialog.path.setText("")
        dialog._choose_folder()
        dialog._choose_file()
        assert dialog.path.text() == ""
    finally:
        common.DIALOGS.clear()
        common.DIALOGS.update(saved)


def test_without_a_fine_tune_the_group_is_greyed_out(dialog):
    dialog.finetune.setChecked(False)
    dialog._update()
    assert not dialog.group.isEnabled()
    assert dialog.model_spec() is None
    assert dialog.check() == ""


def test_the_seconds_are_bounded_and_change_the_estimate(dialog):
    dialog.seconds.setValue(15)
    short = dialog.estimate.text()
    dialog.seconds.setValue(300)
    long = dialog.estimate.text()
    assert short != long
    assert 15 <= dialog.choice().seconds <= 600


def test_choosing_a_benchmark_answers_the_dialog_from_dialogs(monkeypatch):
    """`choose_benchmark` is what the menu calls: a test answers it through DIALOGS."""
    from auralite.studio.qt import bench_dialog, common
    seen = []
    answer = BenchChoice(seconds=60.0, finetune=None, method="lora")
    common.DIALOGS["bench"] = lambda defaults: seen.append(defaults) or answer
    try:
        assert bench_dialog.choose_benchmark(None) is answer
        assert seen and isinstance(seen[0], BenchChoice)
        common.DIALOGS["bench"] = lambda defaults: None
        assert bench_dialog.choose_benchmark(None) is None
        common.DIALOGS["bench"] = lambda defaults: "not a choice"
        assert bench_dialog.choose_benchmark(None) is None
    finally:
        common.DIALOGS.pop("bench", None)


def test_a_choice_that_cannot_run_says_why():
    problem = check_choice(BenchChoice(seconds=60.0, finetune="/nonexistent/model.pt",
                                       method="lora"))
    assert problem and "model" in problem.lower()


def test_dialog_acceptance_and_cancellation_paths(monkeypatch):
    from auralite.studio.qt import bench_dialog
    from auralite.studio.benchchoice import BenchChoice

    monkeypatch.setattr(bench_dialog, "DIALOGS", {})
    choice = BenchChoice(seconds=45.0)

    class Dialog:
        def __init__(self, result):
            self.result = result

        def exec(self):
            return self.result

        def choice(self):
            return choice

    monkeypatch.setattr(bench_dialog, "BenchDialog",
                        lambda *_args: Dialog(bench_dialog.QDialog.DialogCode.Rejected))
    assert bench_dialog.choose_benchmark(start=choice) is None
    monkeypatch.setattr(bench_dialog, "BenchDialog",
                        lambda *_args: Dialog(bench_dialog.QDialog.DialogCode.Accepted))
    assert bench_dialog.choose_benchmark(start=choice) == choice
