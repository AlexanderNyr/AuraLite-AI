"""The classic interface's Audio tab (AudioTabMixin): real AudioTTSEngine, doubled tkinter."""
from __future__ import annotations

import math
import os
import sys
import threading
import wave

import pytest

pytest.importorskip("torch")
np = pytest.importorskip("numpy")
pytest.importorskip("tkinter", reason="tkinter not available (headless environment)")
import importlib as _importlib  # noqa: E402

_importlib.import_module("tkinter.filedialog")
_importlib.import_module("tkinter.simpledialog")

from tests._gui_harness import InlineThread, build_gui_app, dialog_double  # noqa: E402
from tests._integration import require  # noqa: E402

RATE = 8000
TEXTS = ["hello", "world", "good day", "speech", "audio test", "one two"]


@pytest.fixture()
def app(tmp_path, monkeypatch):
    with build_gui_app(tmp_path, monkeypatch) as instance:
        yield instance


def make_folder(tmp_path):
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


def tiny_params(app, folder):
    app.audio_dir = str(folder)
    for key, value in dict(sample_rate=str(RATE), n_fft="256", hop="64", n_mels="32",
                           max_seconds="1.0", griffin_iters="2", d_model="32", n_layers="1",
                           n_heads="2", epochs="1", batch_size="4", val_split="0").items():
        app.aud_vars[key].set(value)


def status(app):
    return app.aud_status_label.config.call_args.kwargs["text"]


def state(button):
    return button.config.call_args.kwargs["state"]


@pytest.fixture()
def trained(app, monkeypatch, tmp_path):
    tiny_params(app, make_folder(tmp_path))
    monkeypatch.setattr(threading, "Thread", InlineThread)
    app.start_audio_training()
    return app


def test_the_tab_is_registered(app):
    assert "audio" in app._tab_names and app.audio_engine is not None


def test_every_preset_can_be_applied(app):
    from auralite.audio_engine import AUDIO_PRESETS

    for name in AUDIO_PRESETS:
        app.aud_preset_var.set(name)
        app._apply_audio_preset()
        assert name in status(app)
    app.aud_preset_var.set("does-not-exist")
    app._apply_audio_preset()


def test_folder_selection(app, tmp_path):
    folder = make_folder(tmp_path)
    with dialog_double("filedialog.askdirectory", str(folder)):
        app.select_audio_folder()
    assert app.audio_dir == str(folder)
    assert "6 clips" in app.aud_folder_label.config.call_args.kwargs["text"]
    assert state(app.aud_train_btn) == "normal"


def test_empty_folder_is_refused_and_cancel_keeps_state(app, tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    errors = sys.modules["tkinter.messagebox"].showerror
    errors.reset_mock()
    with dialog_double("filedialog.askdirectory", str(empty)):
        app.select_audio_folder()
    assert errors.called and not app.audio_dir
    with dialog_double("filedialog.askdirectory", ""):
        app.select_audio_folder()
    assert not app.audio_dir


def test_training_without_a_folder_does_nothing(app, monkeypatch):
    monkeypatch.setattr(threading, "Thread", InlineThread)
    app.audio_dir = None
    app.start_audio_training()
    assert app.audio_is_trained is False


def test_bad_settings_are_reported(app, tmp_path):
    tiny_params(app, make_folder(tmp_path))
    app.aud_vars["epochs"].set("abc")
    errors = sys.modules["tkinter.messagebox"].showerror
    errors.reset_mock()
    app.start_audio_training()
    assert errors.called and app.audio_is_trained is False


def test_training_runs_and_updates_the_tab(trained):
    app = trained
    assert app.audio_is_trained is True and app.audio_engine.model is not None
    assert app.audio_loss_history
    assert status(app).startswith("Training complete.")
    assert state(app.aud_gen_btn) == "normal" and state(app.aud_save_model_btn) == "normal"
    assert state(app.aud_quality_btn) == "normal"
    assert state(app.aud_stop_btn) == "disabled" and state(app.aud_train_btn) == "normal"
    assert "Parameters:" in app.aud_param_label.config.call_args.kwargs["text"]


def test_training_errors_are_reported(app, monkeypatch, tmp_path):
    tiny_params(app, make_folder(tmp_path))
    monkeypatch.setattr(threading, "Thread", InlineThread)

    def boom(*a, **k):
        raise RuntimeError("out of memory")

    monkeypatch.setattr(app.audio_engine, "train", boom)
    errors = sys.modules["tkinter.messagebox"].showerror
    errors.reset_mock()
    app.start_audio_training()
    assert "out of memory" in errors.call_args.args[1]
    assert state(app.aud_train_btn) == "normal" and state(app.aud_stop_btn) == "disabled"


def test_stop_button(app):
    app.audio_stop_event.clear()
    app.stop_audio_training()
    assert app.audio_stop_event.is_set()
    assert status(app) == "Stopping…"


def test_progress_updates_the_labels(app):
    app.audio_loss_history, app.audio_val_history = [], []
    app._audio_progress(1, 3, 0.5, 0.4, {"is_epoch_end": True, "stage_percent": 33.0})
    assert app.audio_loss_history == [0.5] and app.audio_val_history == [0.4]
    assert "0.5000" in status(app) and "val 0.4000" in status(app)
    assert app.aud_progress_var.get() == 33.0


def test_speaking_needs_a_model_and_a_text(app):
    errors = sys.modules["tkinter.messagebox"].showerror
    errors.reset_mock()
    app.speak_audio()
    assert not errors.called and not app._last_audio_wav


def test_speak_play_and_save(trained, tmp_path):
    app = trained
    app.aud_text_var.set("hello world")
    app.aud_speed_var.set("1.5")
    app.aud_iters_var.set("2")
    app.speak_audio()
    wav = app._last_audio_wav
    try:
        assert wav and os.path.exists(wav) and status(app).startswith("Spoke")
        assert state(app.aud_play_btn) == "normal" and state(app.aud_save_wav_btn) == "normal"
        target = tmp_path / "kept.wav"
        with dialog_double("filedialog.asksaveasfilename", str(target)):
            app.save_audio_clip()
        assert target.exists() and "kept.wav" in status(app)
    finally:
        if wav and os.path.exists(wav):
            os.remove(wav)


@pytest.mark.parametrize("field,value", [("aud_text_var", "  "), ("aud_iters_var", "many"),
                                         ("aud_speed_var", "fast")])
def test_speak_rejects_bad_input(trained, field, value):
    app = trained
    getattr(app, field).set(value)
    errors = sys.modules["tkinter.messagebox"].showerror
    errors.reset_mock()
    app.speak_audio()
    assert errors.called and not app._last_audio_wav


@pytest.mark.parametrize("name", ["voice.pt", "voice.safetensors"])
def test_save_and_load_model(trained, tmp_path, name):
    """Both checkpoint formats the dialog offers.

    2.29: the case used to name only a .safetensors file, so on a machine (and a CI leg)
    without the optional package the saved file did not exist and the assertion failed.
    The format is a parameter now: .pt always, .safetensors where it can be written.
    """
    if name.endswith(".safetensors"):
        require("safetensors")
    app = trained
    target = tmp_path / name
    with dialog_double("filedialog.asksaveasfilename", str(target)):
        app.save_audio_model()
    assert target.exists() and name in status(app)
    app.audio_is_trained = False
    with dialog_double("filedialog.askopenfilename", str(target)):
        app.load_audio_model()
    assert app.audio_is_trained is True and status(app).startswith("Loaded a 8000 Hz model")
    errors = sys.modules["tkinter.messagebox"].showerror
    errors.reset_mock()
    with dialog_double("filedialog.askopenfilename", str(tmp_path / "missing.pt")):
        app.load_audio_model()
    assert errors.called


def test_measure_quality(trained):
    app = trained
    app.measure_audio_quality()
    assert "Mel L1" in status(app) and "clips" in status(app)
    app.audio_dir = None
    errors = sys.modules["tkinter.messagebox"].showerror
    errors.reset_mock()
    app.measure_audio_quality()
    assert errors.called
