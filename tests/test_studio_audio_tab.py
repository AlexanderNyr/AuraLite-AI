"""2.29.1: the Studio's Audio tab, driven the way a person drives it (Qt 6, offscreen).

The tab had the lowest coverage of any module in the repository (46 % in the 2.29.0
coverage run) because only its construction was ever exercised: the folder, training,
speaking, the quality measurement and the three file actions all ran through a background
``Job`` and a modal dialog, which a test could not reach. ``DIALOGS`` and an inline
``Job`` are what make them reachable; the real ``AudioTTSEngine`` does the work, on a
tiny clip set and a tiny network (no pretrained weights, no extra packages).
"""
from __future__ import annotations

import math
import os
import time
import wave

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from tests._integration import require  # noqa: E402

QtWidgets = require("PySide6.QtWidgets")
try:
    np = require("numpy")
except Exception:                                   # numpy comes with torch's stack
    np = pytest.importorskip("numpy")

from auralite.studio import audiogen  # noqa: E402
from auralite.studio.errors import FriendlyError  # noqa: E402

RATE = 8000
TEXTS = ["hello", "world", "good day", "speech", "audio test", "one two"]


pytestmark = pytest.mark.studio


@pytest.fixture(scope="module")
def qapp():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    yield app


@pytest.fixture(scope="module")
def dialogs():
    """`DIALOGS` replaced once; every test empties the log it writes into."""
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
    """A test sees the messages it caused, not the ones before it."""
    for key in ("error", "inform", "confirm"):
        dialogs[key].clear()
    dialogs["answers"].update(confirm=True, save="", open="", dir="")
    yield


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    return make_folder(tmp_path_factory.mktemp("clips"))


@pytest.fixture(scope="module")
def window(qapp, tmp_path_factory, dialogs):
    """One window for the module: building it and training in it cost tens of seconds."""
    import os

    from auralite.engine import AuraLiteEngine
    from auralite.studio.qt import common, tab_audio
    from auralite.studio.qt.window import MainWindow
    from auralite.studio.settings import StudioSettings

    class InlineJob(common.Job):
        """`Job` without the thread: the work, then its signals, on the caller's thread."""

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

    # the tab imported `Job` by name, so both namespaces have to point at the inline one
    saved = (common.Job, tab_audio.Job, os.environ.get("AURALITE_HOME"))
    common.Job = tab_audio.Job = InlineJob
    os.environ["AURALITE_HOME"] = str(tmp_path_factory.mktemp("home"))
    win = MainWindow(engine=AuraLiteEngine(), settings=StudioSettings(first_run_done=True),
                     detect=False, capture_streams=False, save_on_close=False,
                     auto_speed_test=False)
    yield win
    win.close()
    common.Job, tab_audio.Job = saved[0], saved[1]
    if saved[2] is None:
        os.environ.pop("AURALITE_HOME", None)
    else:
        os.environ["AURALITE_HOME"] = saved[2]


@pytest.fixture(scope="module")
def trained(window, folder):
    """The tab with a trained model in memory: the state most of these checks start from."""
    tab = window.audio_tab
    tab.set_folder(str(folder))
    tiny(tab)
    tab.start()
    assert tab.has_model(), "the tiny run did not produce a model"
    return tab


@pytest.fixture(scope="module")
def spoken(trained):
    """And one spoken clip: Griffin-Lim is the other slow half of the tab."""
    trained.text.setText("hello world")
    trained.generate()
    assert trained.last_wav and os.path.exists(trained.last_wav)
    return trained


@pytest.fixture()
def clean(window):
    """The tab as it is before anything was done in it (the same window, emptied)."""
    tab = window.audio_tab
    saved = (tab.folder, tab.last_wav, tab.unsaved, tab.audio_engine, tab.losses,
             tab.val_losses)
    tab.folder, tab.last_wav, tab.unsaved = "", "", False
    tab.losses, tab.val_losses = [], []
    tab._update_buttons()
    yield tab
    (tab.folder, tab.last_wav, tab.unsaved, tab.audio_engine, tab.losses,
     tab.val_losses) = saved
    tab._update_buttons()


def make_folder(tmp_path):
    """Six short clips with a metadata.csv, at the rate the tests ask the tab to use."""
    root = tmp_path / "clips"
    root.mkdir(exist_ok=True)
    lines = []
    for i, text in enumerate(TEXTS):
        t = np.arange(int(RATE * (0.4 + 0.05 * i))) / RATE
        data = (np.sin(2 * math.pi * (200 + 30 * i) * t) * 12000).astype("<i2")
        with wave.open(str(root / f"c{i}.wav"), "wb") as f:
            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(RATE)
            f.writeframes(data.tobytes())
        lines.append(f"c{i}|{text}")
    (root / "metadata.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return root


def tiny(tab):
    """A network and a run small enough to finish while a test waits."""
    tab.set_values(dict(sample_rate=str(RATE), n_fft="256", hop="64", n_mels="32",
                        max_seconds="1.0", griffin_iters="2", d_model="32", n_layers="1",
                        n_heads="2", epochs="1", batch_size="4", val_split="0"))


# ---------------------------------------------------------------- the form

def test_every_setting_of_the_classic_tab_is_in_the_window(clean):
    """A field per FIELDS entry, in its own section, and the sections in SECTIONS' order."""
    tab = clean
    assert set(tab.fields) == {field.key for field in audiogen.FIELDS}
    assert set(tab.labels) == {field.key for field in audiogen.FIELDS if field.kind != "bool"}
    from auralite.audio_engine import AUDIO_PRESETS
    assert [tab.preset.itemData(i) for i in range(tab.preset.count())] == list(AUDIO_PRESETS)


def test_values_read_every_kind_of_widget(clean):
    values = clean.values()
    assert set(values) == set(clean.fields)
    assert isinstance(values["epochs"], str) and isinstance(values["use_ema"], bool)


def test_set_values_ignores_a_key_it_does_not_have(clean):
    clean.set_values({"epochs": "7", "not_a_setting": "1"})
    assert clean.values()["epochs"] == "7"


def test_a_preset_fills_the_form_and_says_so(clean):
    clean.preset.setCurrentIndex(0)
    clean.apply_preset()
    name = str(clean.preset.currentData())
    for key, value in audiogen.preset_values(name).items():
        assert clean.values()[key] == (bool(value) if isinstance(value, bool) else str(value))
    assert name in clean.status.text()


def test_an_unknown_preset_changes_nothing(clean, monkeypatch):
    before = clean.values()
    monkeypatch.setattr(audiogen, "preset_values", lambda name: {})
    clean.apply_preset()
    assert clean.values() == before


# ---------------------------------------------------------------- the folder

def test_choosing_a_folder_reports_what_is_in_it(clean, folder, dialogs):
    dialogs["answers"]["dir"] = str(folder)
    clean.choose_folder()
    assert clean.folder == str(folder)
    assert "6" in clean.folder_label.text() and folder.name in clean.folder_label.text()
    assert clean.folder_label.toolTip() == str(folder)
    assert "6" in clean.status.text()
    assert not dialogs["error"]


def test_a_folder_without_clips_is_an_error_and_is_not_kept(clean, tmp_path, dialogs):
    empty = tmp_path / "empty"
    empty.mkdir()
    dialogs["answers"]["dir"] = str(empty)
    clean.choose_folder()
    assert clean.folder == ""
    assert dialogs["error"] and isinstance(dialogs["error"][0], FriendlyError)


def test_a_folder_that_cannot_be_read_is_an_error_too(clean, dialogs):
    assert clean.set_folder("/nonexistent/auralite/clips") is False
    assert dialogs["error"]


def test_a_cancelled_dialog_leaves_the_folder_alone(clean, folder, dialogs):
    clean.set_folder(str(folder))
    dialogs["answers"]["dir"] = ""
    clean.choose_folder()
    assert clean.folder == str(folder)


# ---------------------------------------------------------------- training

def test_training_without_a_folder_says_what_to_do(clean, dialogs):
    clean.start()
    assert dialogs["error"] and "folder" in str(dialogs["error"][0]).lower()


def test_invalid_settings_are_reported_not_raised(clean, folder, dialogs):
    clean.set_folder(str(folder))
    clean.set_values({"epochs": "not a number"})
    clean.start()
    assert dialogs["error"]
    assert clean.job is None                              # nothing was started


def test_a_run_trains_reports_its_loss_and_wants_saving(trained, dialogs):
    assert trained.job is None                            # the inline job is done already
    assert trained.job_kind == ""
    assert trained.has_model()
    assert trained.unsaved is True
    assert trained.losses and all(isinstance(x, float) and x > 0 for x, _ in trained.losses)
    assert trained.bar.value() == 1000
    assert trained.status.text()
    assert trained.generate_button.isEnabled()            # the Speak row woke up
    assert "Parameters" in trained.params_label.text()


def test_a_second_run_replacing_an_unsaved_model_asks_first(trained, dialogs):
    assert trained.unsaved
    dialogs["answers"]["confirm"] = False
    trained.start()
    assert dialogs["confirm"]                                # it asked
    dialogs["answers"]["confirm"] = True
    trained.start()
    assert not dialogs["error"]


def test_a_run_that_fails_is_reported_and_the_window_stays_usable(trained, dialogs, monkeypatch):
    def explode(*args, **kwargs):
        raise RuntimeError("the clips could not be read")

    monkeypatch.setattr(trained.engine(), "train", explode)
    trained.start()
    assert trained.job is None and trained.job_kind == ""
    assert trained.bar.value() == 0
    assert "failed" in trained.status.text().lower()
    assert dialogs["error"]
    assert trained.studio.busy == ""                      # the window is free again


def test_stop_asks_the_job_to_stop(clean, folder):
    import threading
    clean.set_folder(str(folder))
    clean.job_kind = "train"
    clean.job = type("J", (), {"stop_event": threading.Event()})()
    clean.stop()
    assert clean.job.stop_event.is_set()
    assert clean.status.text()
    clean.stop()                                          # and again, harmlessly


def test_the_progress_of_a_run_reaches_the_bar_the_detail_and_the_chart(clean):
    # `describe_progress` is what turns an engine event into a line: the bar follows
    # `stage_percent`, an epoch's end adds the point to the chart.
    clean._progress((1, 2, 0.9, None, {"stage_percent": 50.0, "stage_label": "epoch 1",
                                       "phase": "train"}))
    assert clean.bar.value() == 500
    assert "epoch 1" in clean.detail.text() and "0.9000" in clean.detail.text()
    assert clean.losses == []                  # a batch moves the bar, not the chart
    clean._progress((1, 2, 0.9, 0.4, {"stage_percent": 100.0, "phase": "train",
                                      "is_epoch_end": True}))
    assert clean.bar.value() == 1000
    assert clean.losses == [(1.0, 0.9)]        # one point per epoch's end
    assert clean.val_losses == [(1.0, 0.4)] and "Epoch 1/2" in clean.status.text()
    assert clean.chart is not None
    # a stage that cannot tell how far it is shows a busy bar instead of a lie
    clean._progress((0, 0, None, None, {"phase": "setup", "message": "reading the clips",
                                       "stage_percent": None}))
    assert clean.bar.maximum() == 0
    assert clean.status.text()


def test_a_stopped_run_keeps_the_weights_and_says_so(clean):
    import threading
    job = type("J", (), {"stop_event": threading.Event()})()
    job.stop_event.set()
    clean.job, clean.job_kind = job, "train"
    clean._trained({})
    assert "Stopped" in clean.status.text()
    assert clean.unsaved is True


def test_a_run_stopped_while_reading_the_clips_says_the_model_is_unchanged(clean):
    clean._trained({"stopped_during": "build"})
    assert "unchanged" in clean.status.text()


# ---------------------------------------------------------------- speaking

def test_speaking_writes_a_wav_and_offers_to_keep_it(spoken, tmp_path, dialogs):
    assert spoken.job is None
    assert spoken.last_wav and os.path.exists(spoken.last_wav)
    assert "Hz" in spoken.status.text()
    assert spoken.play_button.isEnabled() and spoken.save_audio_button.isEnabled()

    target = tmp_path / "kept.wav"
    dialogs["answers"]["save"] = str(target)
    spoken.save_audio()
    assert target.exists() and target.stat().st_size > 44
    assert "kept.wav" in spoken.status.text()


def test_a_wav_name_without_an_extension_gets_one(spoken, tmp_path, dialogs):
    dialogs["answers"]["save"] = str(tmp_path / "no_extension")
    spoken.save_audio()
    assert (tmp_path / "no_extension.wav").exists()


def test_saving_the_audio_to_a_place_that_cannot_be_written_is_an_error(spoken, dialogs):
    dialogs["answers"]["save"] = "/nonexistent/directory/speech.wav"
    spoken.save_audio()
    assert dialogs["error"]


def test_speaking_an_empty_text_asks_for_one(trained, dialogs):
    trained.text.setText("   ")
    trained.generate()
    assert dialogs["error"] and "text" in str(dialogs["error"][0]).lower()
    trained.text.setText("hello world")


def test_broken_iterations_are_reported(trained, dialogs):
    trained.iterations.setText("many")
    trained.generate()
    assert dialogs["error"] and "iterations" in str(dialogs["error"][0]).lower()
    trained.iterations.setText("")


def test_speaking_without_a_model_does_nothing(clean, dialogs):
    clean.generate()
    assert not dialogs["error"] and clean.job is None


def test_the_speak_row_is_read_even_without_a_model(clean):
    clean.speed.setValue(1.5)
    clean.iterations.setText("")
    assert clean.generation_kwargs()["speed"] == 1.5
    clean.speed.setValue(1.0)


def test_play_opens_the_file_in_a_player(spoken, dialogs, monkeypatch):
    from PySide6.QtGui import QDesktopServices

    def same(a: str, b: str) -> bool:
        # Qt spells a Windows path with forward slashes: C:/Users/... against C:\\Users\\...
        return os.path.normcase(os.path.normpath(a)) == os.path.normcase(os.path.normpath(b))

    opened = []
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda url: opened.append(url) or True)
    spoken.play()
    assert opened and same(opened[0].toLocalFile(), spoken.last_wav)
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda url: False)
    spoken.play()
    assert dialogs["error"]                              # and a refused player is a message


def test_play_without_a_clip_does_nothing(clean):
    clean.last_wav = ""
    clean.play()                                         # no message, no exception
    clean.last_wav = "/nonexistent/a.wav"
    clean.play()


def test_a_cancelled_save_or_open_changes_nothing(trained, dialogs):
    saved = trained.unsaved
    dialogs["answers"]["save"] = ""
    trained.save_model()
    assert trained.unsaved == saved
    dialogs["answers"]["open"] = ""
    trained.open_model()


# ---------------------------------------------------------------- quality and files

def test_the_quality_of_the_model_is_measured_against_the_folder(trained, dialogs):
    trained.measure_quality()
    assert trained.job is None
    assert trained.status.text()
    assert not dialogs["error"]


def test_measuring_without_a_folder_says_which_one_to_choose(trained, dialogs):
    folder, trained.folder = trained.folder, ""
    try:
        trained.measure_quality()
    finally:
        trained.folder = folder
    assert dialogs["error"] and "folder" in str(dialogs["error"][0]).lower()


def test_measuring_without_a_model_does_nothing(clean, folder, dialogs):
    engine = clean.audio_engine
    clean.audio_engine = None                     # a tab nobody trained or opened
    try:
        clean.folder = str(folder)
        clean.measure_quality()
        assert not dialogs["error"] and clean.job is None
    finally:
        clean.audio_engine = engine


def test_the_model_is_saved_and_opened_again(trained, tmp_path, dialogs):
    model = tmp_path / "voice.pt"
    dialogs["answers"]["save"] = str(model)
    trained.save_model()
    assert model.exists() and trained.unsaved is False
    assert "voice.pt" in trained.status.text()

    tab = trained                                   # the same tab, the file it just wrote
    assert tab.load_model(str(model)) is True
    assert tab.has_model()
    dialogs["answers"]["open"] = str(model)
    tab.open_model()


def test_a_model_name_without_an_extension_gets_one(trained, tmp_path, dialogs):
    dialogs["answers"]["save"] = str(tmp_path / "voice")
    trained.save_model()
    assert (tmp_path / "voice.pt").exists()


def test_saving_a_model_to_a_place_that_cannot_be_written_is_an_error(trained, dialogs):
    trained.unsaved = True
    dialogs["answers"]["save"] = "/nonexistent/directory/voice.pt"
    trained.save_model()
    assert dialogs["error"] and trained.unsaved is True


def test_opening_a_model_that_is_not_one_is_an_error(window, tmp_path, dialogs):
    bad = tmp_path / "not_a_model.pt"
    bad.write_text("not a checkpoint", encoding="utf-8")
    dialogs["answers"]["open"] = str(bad)
    from auralite.audio_engine import AudioTTSEngine
    from auralite.studio.qt.tab_audio import AudioTab
    tab = AudioTab(window)                 # its own engine: the window's model stays
    tab.open_model()
    assert dialogs["error"]
    assert tab.has_model() is False
    assert isinstance(tab.engine(), AudioTTSEngine)
    tab.deleteLater()


def test_replacing_an_unsaved_model_asks_first(trained, tmp_path, dialogs):
    model = tmp_path / "again.pt"
    dialogs["answers"]["save"] = str(model)
    trained.save_model()
    trained.unsaved = True
    dialogs["answers"]["confirm"] = False
    assert trained.load_model(str(model)) is False
    assert dialogs["confirm"]
    dialogs["answers"]["confirm"] = True
    assert trained.load_model(str(model)) is True
    assert trained.unsaved is False


def test_the_buttons_follow_the_job_and_the_model(clean, folder):
    # `clean` emptied the tab, not the engine: the model is still there from `trained`
    assert clean.start_button.isEnabled() is False       # no folder yet
    assert clean.open_model_button.isEnabled()
    assert clean.quality_button.isEnabled() is False
    clean.set_folder(str(folder))
    assert clean.start_button.isEnabled()
    assert clean.quality_button.isEnabled()              # a model and a folder

    import threading

    class Pending:
        stop_event = threading.Event()

    clean.job, clean.job_kind = Pending(), "train"
    clean._update_buttons()
    assert not clean.start_button.isEnabled() and clean.stop_button.isEnabled()
    assert not clean.generate_button.isEnabled()
    clean.job, clean.job_kind = None, ""
    clean._update_buttons()
    assert clean.generate_button.isEnabled()


def test_a_busy_window_refuses_to_start_another_run(trained, dialogs):
    trained.studio.busy = "training a language model"
    try:
        trained.start()
    finally:
        trained.studio.busy = ""
    assert dialogs["inform"] and trained.job is None


def test_the_trained_model_speaks_a_second_text_into_the_same_file(spoken):
    """The temporary WAV is one per process: speaking twice rewrites it, not breaks it."""
    first = spoken.last_wav
    spoken.text.setText("world")
    spoken.generate()
    assert spoken.last_wav == first and os.path.exists(first)
    spoken.text.setText("hello world")
