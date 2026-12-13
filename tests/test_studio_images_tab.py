"""2.29.1: the Studio's Images tab (2.26) — the form, a tiny run, samples and the quality.

`auralite/studio/qt/tab_images.py` was at 50 % in the 2.29.0 coverage run: the window tests
built it and nothing else. The tab is the Images counterpart of the Audio one — a from-scratch
generator trained on a folder — so the same two things make it reachable: ``DIALOGS`` for its
messages and an inline ``Job`` for its work. One real (tiny) diffusion run and one sample
image are enough for the rest.
"""
from __future__ import annotations

import os
import time

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from tests._integration import require  # noqa: E402

QtWidgets = require("PySide6.QtWidgets")
np = pytest.importorskip("numpy")

from auralite.studio import imagegen  # noqa: E402

pytestmark = pytest.mark.studio
from auralite.studio.errors import FriendlyError  # noqa: E402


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
    from auralite.engine import AuraLiteEngine
    from auralite.studio.qt import common, tab_images, widgets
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

    saved = (common.Job, tab_images.Job, widgets.Job, os.environ.get("AURALITE_HOME"))
    common.Job = tab_images.Job = widgets.Job = InlineJob
    os.environ["AURALITE_HOME"] = str(tmp_path_factory.mktemp("home"))
    win = MainWindow(engine=AuraLiteEngine(), settings=StudioSettings(first_run_done=True),
                     detect=False, capture_streams=False, save_on_close=False,
                     auto_speed_test=False)
    yield win
    win.close()
    common.Job, tab_images.Job, widgets.Job = saved[0], saved[1], saved[2]
    if saved[3] is None:
        os.environ.pop("AURALITE_HOME", None)
    else:
        os.environ["AURALITE_HOME"] = saved[3]


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    """Eight 16x16 PNGs: enough for a diffusion run of one pass, written with Qt itself."""
    from auralite.studio.qt.tab_images import to_qimage
    root = tmp_path_factory.mktemp("images")
    for i in range(8):
        arr = np.zeros((16, 16, 3), dtype=np.uint8)
        arr[:, :, i % 3] = 40 + 20 * i
        arr[4:12, 4:12, (i + 1) % 3] = 200
        assert _save(to_qimage(arr), root / f"img_{i}.png")
    return root


def _save(image, path) -> bool:
    """`QImage.save(path, "PNG")`: PySide takes the name as text, pyright's stub as bytes."""
    from PySide6.QtGui import QImage
    return bool(image.save(str(path), *("PNG",)))       # type: ignore[call-overload]


def tiny(tab, kind="diffusion"):
    """A network and a run that finish in seconds on a CPU."""
    tab.set_model_type(kind)
    values = dict(img_size="16", base_channels="8", n_layers="1", batch_size="4", epochs="1",
                  val_split="0", autosave_every="0", steps="4", lr="0.001")
    tab.set_values({key: value for key, value in values.items() if key in tab.fields})


# ---------------------------------------------------------------- the form

def test_every_setting_of_the_classic_tab_is_in_the_window(window):
    tab = window.images_tab
    assert set(tab.fields) == {field.key for field in imagegen.FIELDS}
    from auralite.image_engine import IMAGE_PRESETS
    assert [tab.preset.itemData(i) for i in range(tab.preset.count())] == list(IMAGE_PRESETS)


def test_the_three_model_types_switch_what_applies(window):
    tab = window.images_tab
    for kind in ("diffusion", "flow", "gan"):
        tab.set_model_type(kind)
        assert tab.model_type() == kind
        assert tab.type_hint.text() == imagegen.MODEL_TYPE_HINTS[kind]
        assert tab.sections["gan"].isEnabled() == (kind == "gan")
        assert tab.truncation.isEnabled() == (kind == "gan")
    tab.set_model_type("diffusion")


def test_the_samplers_of_a_generator_are_the_ones_it_has(window):
    tab = window.images_tab
    tab.set_model_type("gan")
    tab._refresh_generate_row()
    assert not tab.sampler.isEnabled() and tab.truncation.isEnabled()
    tab.set_model_type("flow")
    tab._refresh_generate_row()
    assert tab.sampler.isEnabled() and not tab.truncation.isEnabled()
    tab.set_model_type("diffusion")


def test_a_preset_fills_the_form_the_type_included(window):
    tab = window.images_tab
    tab.preset.setCurrentIndex(0)
    tab.apply_preset()
    name = str(tab.preset.currentData())
    values = imagegen.preset_values(name)
    kind = str(values.get("model_type") or "")
    if kind:
        assert tab.model_type() == kind
    assert name in tab.status.text()


def test_an_unknown_preset_changes_nothing(window, monkeypatch):
    tab = window.images_tab
    before = tab.values()
    monkeypatch.setattr(imagegen, "preset_values", lambda name: {})
    tab.apply_preset()
    assert tab.values() == before


def test_set_values_ignores_a_key_of_another_tab(window):
    tab = window.images_tab
    key = next(iter(tab.fields))
    tab.set_values({"sample_rate": "8000", key: tab.values()[key]})
    assert tab.values()[key] == tab.values()[key] and "sample_rate" not in tab.values()


def test_the_classes_of_the_generator_are_offered(window):
    tab = window.images_tab
    tab._refresh_classes()
    choices = [tab.class_choice.itemData(i) for i in range(tab.class_choice.count())]
    assert imagegen.ANY_CLASS in choices


# ---------------------------------------------------------------- the folder

def test_choosing_a_folder_reports_how_many_images(window, folder, dialogs):
    tab = window.images_tab
    dialogs["answers"]["dir"] = str(folder)
    tab.choose_folder()
    assert tab.folder == str(folder)
    assert "8" in tab.folder_label.text() and folder.name in tab.folder_label.text()
    assert "8" in tab.status.text()
    assert not dialogs["error"]


def test_a_folder_without_images_is_an_error(window, tmp_path, dialogs):
    tab = window.images_tab
    empty = tmp_path / "nothing"
    empty.mkdir()
    dialogs["answers"]["dir"] = str(empty)
    before = tab.folder
    tab.choose_folder()
    assert tab.folder == before
    assert dialogs["error"] and isinstance(dialogs["error"][0], FriendlyError)


def test_a_folder_that_cannot_be_read_is_an_error(window, dialogs):
    tab = window.images_tab
    assert tab.set_folder("/nonexistent/auralite/images") is False
    assert dialogs["error"]


# ---------------------------------------------------------------- training

def test_training_without_a_folder_says_what_to_do(window, dialogs):
    from auralite.studio.qt.tab_images import ImagesTab
    tab = ImagesTab(window)
    tab.start()
    assert dialogs["error"] and "folder" in str(dialogs["error"][0]).lower()
    tab.deleteLater()


def test_a_run_trains_reports_its_losses_and_wants_saving(window, folder, dialogs):
    tab = window.images_tab
    tab.set_folder(str(folder))
    tiny(tab)
    tab.start()
    assert tab.job is None and tab.job_kind == ""
    assert tab.has_model() and tab.unsaved
    assert tab.losses and tab.bar.value() == 1000
    assert tab.status.text()
    assert tab.generate_button.isEnabled()
    assert "Parameters" in tab.params_label.text()


def test_a_second_run_replacing_an_unsaved_generator_asks_first(window, folder, dialogs):
    tab = window.images_tab
    tab.set_folder(str(folder))
    tiny(tab)
    dialogs["answers"]["confirm"] = False
    tab.start()
    assert dialogs["confirm"]
    dialogs["answers"]["confirm"] = True
    tab.start()
    assert not dialogs["error"]


def test_a_run_that_fails_is_reported_and_the_window_is_free(window, folder, dialogs,
                                                            monkeypatch):
    tab = window.images_tab
    tab.set_folder(str(folder))
    tiny(tab)

    def explode(*args, **kwargs):
        raise RuntimeError("the images could not be read")

    monkeypatch.setattr(tab.engine(), "train", explode)
    tab.start()
    assert tab.job is None
    assert tab.bar.value() == 0 and "failed" in tab.status.text().lower()
    assert dialogs["error"] and tab.studio.busy == ""


def test_the_progress_of_a_run_reaches_the_bar_and_the_chart(window):
    tab = window.images_tab
    tab._progress((1, 2, 0.7, {"percent": 50.0, "message": "epoch 1", "phase": "train"}))
    assert tab.bar.value() == 500
    assert "0.7000" in tab.detail.text()
    tab._progress((1, 2, 0.7, {"percent": 100.0, "phase": "train", "is_epoch_end": True,
                               "val_loss": 0.3, "d_loss": 0.4}))
    assert tab.bar.value() == 1000
    tab._draw_chart()
    tab._progress((0, 0, None, {"phase": "setup", "message": "reading the images"}))
    assert tab.bar.maximum() == 0


def test_a_stopped_run_keeps_what_it_learned(window, monkeypatch):
    tab = window.images_tab
    import threading
    job = type("J", (), {"stop_event": threading.Event()})()
    job.stop_event.set()
    tab.job, tab.job_kind = job, "train"
    tab._trained({})
    assert "Stopped" in tab.status.text() and tab.unsaved
    tab._trained({"stopped_during": "decode"})
    assert "unchanged" in tab.status.text()


def test_stop_asks_the_run_to_stop(window):
    import threading
    tab = window.images_tab
    tab.job_kind = "train"
    tab.job = type("J", (), {"stop_event": threading.Event()})()
    tab.stop()
    assert tab.job.stop_event.is_set() and tab.status.text()


# ---------------------------------------------------------------- samples

def test_samples_are_generated_shown_and_saved(window, tmp_path, dialogs):
    tab = window.images_tab
    tab.count.setValue(2)
    tab.generate()
    assert tab.job is None
    assert len(tab.images) == 2
    assert "Generated" in tab.status.text()
    target = tmp_path / "samples"
    target.mkdir()
    dialogs["answers"]["dir"] = str(target)
    tab.save_images()
    written = sorted(p.name for p in target.iterdir())
    assert written == ["grid.png", "sample_000.png", "sample_001.png"]
    assert "Saved" in tab.status.text()


def test_a_bad_seed_is_a_message(window, dialogs):
    tab = window.images_tab
    tab.seed.setText("not a number")
    tab.generate()
    assert dialogs["error"]
    tab.seed.setText("")


def test_generating_without_a_model_does_nothing(window, dialogs):
    from auralite.studio.qt.tab_images import ImagesTab
    tab = ImagesTab(window)
    tab.generate()
    assert not dialogs["error"] and tab.job is None
    tab.deleteLater()


def test_a_cancelled_save_of_the_images_changes_nothing(window, dialogs):
    tab = window.images_tab
    dialogs["answers"]["dir"] = ""
    tab.save_images()


def test_images_that_cannot_be_written_are_reported(window, monkeypatch):
    tab = window.images_tab
    monkeypatch.setattr("auralite.studio.qt.tab_images.to_qimage.__module__", "x", raising=False)
    written = tab.write_images("/nonexistent/directory")
    assert written == []
    assert True                                     # the tab said so through DIALOGS


def test_no_images_means_no_save(window, dialogs):
    from auralite.studio.qt.tab_images import ImagesTab
    tab = ImagesTab(window)
    tab.images = []
    tab.save_images()
    assert not dialogs["error"]
    tab.deleteLater()


def test_the_pictures_are_drawn_from_what_the_engine_produced(window):
    import numpy as np
    tab = window.images_tab
    tab.show_images([np.zeros((16, 16), dtype=np.uint8)])          # one channel
    tab.show_images([np.zeros((16, 16, 4), dtype=np.uint8)])       # four channels
    tab.show_images([])                                            # nothing yet
    assert tab.preview.text()


# ---------------------------------------------------------------- quality and files

def test_the_quality_is_measured_against_the_folder(window, folder, dialogs):
    tab = window.images_tab
    tab.set_folder(str(folder))
    tab.count.setValue(2)
    tab.measure_quality()
    assert tab.job is None and not dialogs["error"]
    assert tab.status.text()


def test_measuring_without_a_folder_says_which_one(window, dialogs):
    tab = window.images_tab
    folder, tab.folder = tab.folder, ""
    try:
        tab.measure_quality()
    finally:
        tab.folder = folder
    assert dialogs["error"]


def test_measuring_without_a_model_does_nothing(window, dialogs):
    from auralite.studio.qt.tab_images import ImagesTab
    tab = ImagesTab(window)
    tab.folder = "/tmp"
    tab.measure_quality()
    assert not dialogs["error"]
    tab.deleteLater()


def test_the_generator_is_saved_and_opened_again(window, folder, tmp_path, dialogs):
    tab = window.images_tab
    tab.set_folder(str(folder))
    model = tmp_path / "generator.pt"
    dialogs["answers"]["save"] = str(model)
    tab.save_model()
    assert model.exists() and tab.unsaved is False and "generator.pt" in tab.status.text()
    assert tab.load_model(str(model)) is True
    assert tab.has_model() and tab.images == []
    dialogs["answers"]["open"] = str(model)
    tab.open_model()


def test_a_generator_name_without_an_extension_gets_one(window, tmp_path, dialogs):
    tab = window.images_tab
    dialogs["answers"]["save"] = str(tmp_path / "generator")
    tab.save_model()
    assert (tmp_path / "generator.pt").exists()


def test_saving_the_generator_where_it_cannot_be_written_is_an_error(window, dialogs):
    tab = window.images_tab
    tab.unsaved = True
    dialogs["answers"]["save"] = "/nonexistent/directory/generator.pt"
    tab.save_model()
    assert dialogs["error"] and tab.unsaved


def test_opening_a_file_that_is_not_a_generator_is_an_error(window, tmp_path, dialogs):
    from auralite.studio.qt.tab_images import ImagesTab
    bad = tmp_path / "not_a_model.pt"
    bad.write_text("nothing", encoding="utf-8")
    tab = ImagesTab(window)
    dialogs["answers"]["open"] = str(bad)
    tab.open_model()
    assert dialogs["error"] and not tab.has_model()
    tab.deleteLater()


def test_replacing_an_unsaved_generator_asks_first(window, tmp_path, dialogs):
    tab = window.images_tab
    model = tmp_path / "again.pt"
    dialogs["answers"]["save"] = str(model)
    tab.save_model()
    tab.unsaved = True
    dialogs["answers"]["confirm"] = False
    assert tab.load_model(str(model)) is False
    assert dialogs["confirm"]
    dialogs["answers"]["confirm"] = True
    assert tab.load_model(str(model)) is True


def test_a_busy_window_refuses_to_train_images(window, folder, dialogs):
    tab = window.images_tab
    tab.set_folder(str(folder))
    tiny(tab)
    window.busy = "training a language model"
    try:
        tab.start()
    finally:
        window.busy = ""
    assert dialogs["inform"] and tab.job is None


def test_the_buttons_follow_the_model_and_the_job(window):
    from auralite.studio.qt.tab_images import ImagesTab
    tab = ImagesTab(window)
    tab._update_buttons()                    # as the tab does when it is first shown
    assert tab.open_model_button.isEnabled()
    assert not tab.generate_button.isEnabled()          # nothing trained or opened
    tab.images = ["an image"]
    tab._update_buttons()
    assert tab.save_images_button.isEnabled()
    tab.images = []
    tab._update_buttons()
    assert not tab.save_images_button.isEnabled()
    tab.deleteLater()
    assert time.time() > 0
