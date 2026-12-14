"""2.29.1: the Studio's own widgets — the charts, the heatmap, the run panel, the picker.

`auralite/studio/qt/widgets.py` was at 62 % in the 2.29.0 coverage run: the window tests
drove the run panel and the data picker, never the painting of the charts, the insight
heatmap, or the arithmetic of the axes. Painting is checked by painting: Qt draws into an
image offscreen, so a chart that raises or leaves the canvas blank through a division by a
range of zero fails here, and a chart that draws does not.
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


def painted(widget, width: int = 420, height: int = 240) -> bool:
    """Draw `widget` offscreen (Qt paints it into a pixmap): True when it drew anything."""
    widget.resize(width, height)
    image = widget.grab().toImage()
    colors = {image.pixelColor(x, y).name() for x in range(0, width, 7)
              for y in range(0, height, 7)}
    return len(colors) > 1


# ---------------------------------------------------------------- the axis arithmetic

def test_the_axis_keeps_a_room_but_not_below_zero():
    from auralite.studio.qt.widgets import axis_range, tick_label
    low, high = axis_range([1.0, 2.0])
    assert low > 0 and high > 2.0                  # a loss is never drawn below zero
    low, high = axis_range([-1.0, 1.0])
    assert low < -1.0 and high > 1.0               # a value that is negative has the room
    low, high = axis_range([0.5, 0.5])             # a flat line still has a range
    assert high > low


def test_the_last_label_of_the_axis_stays_inside_the_widget():
    from auralite.studio.qt.widgets import tick_label
    rect, align = tick_label(10.0, 0.0, 100.0)
    assert rect.x() < 0                            # centred, it crosses the left edge a little
    rect, align = tick_label(99.0, 0.0, 100.0)
    assert rect.right() <= 100.0                   # the last one ends at the edge


# ---------------------------------------------------------------- painting

def test_the_loss_chart_without_points_says_where_they_appear(qapp):
    from auralite.studio.qt.widgets import LossChart
    chart = LossChart()
    chart.clear()
    assert painted(chart)                          # the message is drawn


def test_the_loss_chart_draws_a_run_and_its_validation(qapp):
    from auralite.studio.qt.widgets import LossChart
    chart = LossChart()
    chart.set_points([(0.0, 2.0), (50.0, 1.5), (100.0, 1.2)], [(50.0, 1.7), (100.0, 1.4)])
    assert painted(chart)
    chart.set_points([(10.0, 1.0)], [])            # one point: a dot, not a line
    assert painted(chart)


def test_the_curve_chart_of_one_run_and_of_several(qapp):
    from auralite.studio.qt.widgets import CurveChart
    chart = CurveChart()
    chart.set_series([("a run", [(0, 2.0), (10, 1.0)], [(5, 1.5)])])
    assert chart.colors() == [(chart.colors()[0][0], chart.colors()[0][1])]
    assert painted(chart)
    chart.set_series([("a run " * 6, [(0, 2.0), (10, 1.0)], [(5, 1.5)]),
                      ("another", [(0, 2.2)], [(0, 2.0), (10, 1.4)]),
                      ("a third", [], [])])
    assert len(chart.colors()) == 3
    assert painted(chart)
    chart.set_series([])                           # no curve yet: the empty text
    assert painted(chart)


def test_the_heat_color_runs_from_dark_to_bright():
    from auralite.studio.qt.widgets import heat_color
    assert heat_color(0.0).isValid() and heat_color(1.0).isValid()
    assert heat_color(0.0) != heat_color(1.0)
    assert heat_color(-5.0) == heat_color(0.0)     # out of range: the ends
    assert heat_color(5.0) == heat_color(1.0)


def test_the_insight_view_shows_nothing_bars_or_a_heatmap(qapp):
    import numpy as np
    from auralite.studio.qt.widgets import InsightView
    view = InsightView()
    assert painted(view)                           # its empty text
    view.show_bars([("the", 12), ("and", 7), ("a", 3)], "The most frequent tokens")
    assert view.mode == "bars" and view.minimumHeight() >= 220
    assert painted(view, 420, 260)
    matrix = np.array([[0.1, 0.9, 0.0], [0.5, 0.5, 0.5], [1.0, 0.0, 0.2]])
    view.show_heatmap(matrix, ["the", "cat", "sat"], "Layer 0, the average of 2 heads")
    assert view.mode == "heatmap" and painted(view, 520, 460)
    view.show_heatmap(matrix, ["a"] * 3)           # a title, no labels drawn
    assert painted(view, 520, 460)
    view.clear()
    assert view.mode == "" and view.matrix is None and painted(view)


def test_heatmap_skips_labels_that_would_overlap(qapp):
    from PySide6.QtCore import QRectF
    from PySide6.QtGui import QColor, QImage, QPainter
    from auralite.studio.qt.widgets import InsightView

    view = InsightView()
    view.show_heatmap([[0.2, 0.8, 0.1], [0.4, 0.2, 0.9], [0.1, 0.3, 0.6]],
                      ["first label", "second label", "third label"])
    image = QImage(40, 40, QImage.Format.Format_ARGB32)
    painter = QPainter(image)
    view._paint_heatmap(painter, QRectF(0, 0, 30, 30), QColor("black"))
    painter.end()
    assert not painter.isActive()

    # A label count that differs from the matrix columns omits both axes.
    view.show_heatmap([[0.4, 0.6], [0.1, 0.9]], ["one label"])
    painter = QPainter(image)
    view._paint_heatmap(painter, QRectF(0, 0, 30, 30), QColor("black"))
    painter.end()
    assert not painter.isActive()


# ---------------------------------------------------------------- the run panel

def test_the_run_panel_follows_a_run(qapp):
    from auralite.studio.qt.widgets import RunPanel
    panel = RunPanel("Start fine-tuning")
    assert panel.status.text() and not panel.finish_button.isEnabled()
    panel.begin("Starting…")
    assert panel.finish_button.isEnabled() and not panel.start_button.isEnabled()
    panel.show_progress((1, 2, 0.5, 0.6))
    assert panel.bar.value() > 0 and panel.status.text()
    panel.show_stage("Downloading", 42.0)
    assert panel.bar.value() == 420
    panel.show_stage("Converting", None)           # a stage that cannot tell its progress
    assert panel.bar.value() == 420
    panel.end("Done", complete=True)
    assert panel.bar.value() == 1000 and not panel.finish_button.isEnabled()


def test_finish_cools_the_learning_rate_down_first(qapp):
    from auralite.studio.qt.widgets import RunPanel
    panel = RunPanel()
    calls: list = []
    panel.finish_clicked.connect(lambda: calls.append(True))
    panel.begin()
    panel.finish_button.click()
    assert calls and not panel.finish_button.isEnabled()
    assert "cooling" in panel.status.text()


# ---------------------------------------------------------------- the data picker

@pytest.fixture()
def reports(monkeypatch):
    """The picker's reports, computed at once and here, not on a worker thread."""
    from auralite.studio.datacheck import DataReport
    from auralite.studio.qt import widgets

    class InlineJob(widgets.Job):
        def start(self):
            try:
                self.result = self._fn(self)
            except BaseException as exc:
                self.failed.emit(exc)
            else:
                self.finished.emit(self.result)
            return self

    answers: dict = {"report": None, "error": None, "names": []}
    monkeypatch.setattr(widgets, "Job", InlineJob)

    def inspect_data(paths):
        answers["names"].append(list(paths))
        if answers["error"] is not None:
            raise answers["error"]
        return answers["report"] or DataReport(paths=list(paths), kind="dialogs", files=1,
                                               records=4, tokens=100, problems=["a problem"],
                                               warnings=["a note"])

    monkeypatch.setattr(widgets, "inspect_data", inspect_data)
    return answers


def test_the_picker_reads_the_path_it_is_given(qapp, reports, tmp_path, monkeypatch):
    from auralite.studio.qt import widgets
    seen: list = []
    asked: dict = {"open": "", "dir": ""}
    monkeypatch.setattr(widgets, "ask_open", lambda *args: asked["open"])
    monkeypatch.setattr(widgets, "ask_dir", lambda *args: asked["dir"])
    picker = widgets.DataPicker("finetune")
    picker.changed.connect(seen.append)
    assert picker.paths() == []
    picker.inspect()
    assert picker.report is None and seen[-1] is None

    target = tmp_path / "dialogs.jsonl"
    target.write_text("", encoding="utf-8")
    asked["open"] = str(target)
    picker._pick_file()
    assert picker.paths() == [str(target)] and picker.start_dir == str(tmp_path)
    assert picker.report is not None and "a problem" in picker.summary.text()
    assert "a note" in picker.summary.text()

    asked["dir"] = str(tmp_path)
    picker._pick_folder()
    assert picker.paths() == [str(tmp_path)] and picker.start_dir == str(tmp_path)
    asked.update(open="", dir="")
    picker._pick_file()
    picker._pick_folder()
    assert picker.paths() == [str(tmp_path)]


def test_a_report_made_elsewhere_is_taken_as_it_is(qapp, reports):
    from auralite.studio.datacheck import DataReport
    from auralite.studio.qt import widgets
    picker = widgets.DataPicker("train")
    picker.set_report(DataReport(paths=["a path"], kind="text", tokens=10))
    assert picker.edit.text() == "a path" and picker.report is not None
    assert reports["names"] == []                  # nothing was read again


def test_a_path_that_cannot_be_read_is_a_problem_on_the_picker(qapp, reports):
    from auralite.studio.qt import widgets
    reports["error"] = OSError("the file is gone")
    picker = widgets.DataPicker()
    picker.set_path("a path")
    assert picker.report is not None and picker.report.problems
    assert "the file is gone" in picker.summary.text()


def test_a_report_of_another_path_is_ignored(qapp, reports):
    from auralite.studio.datacheck import DataReport
    from auralite.studio.qt import widgets
    picker = widgets.DataPicker()
    picker.edit.setText("the chosen path")
    picker._inspected(DataReport(paths=["another path"], kind="dialogs"))
    assert picker.report is None                   # the path changed meanwhile
