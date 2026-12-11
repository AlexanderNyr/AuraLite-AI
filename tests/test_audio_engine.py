"""Tests for the from-scratch text-to-speech trainer (audio_dsp + audio_engine)."""
import math
import os
import threading
import wave

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

from tests._integration import require  # noqa: E402
from auralite import audio_dsp
from auralite.audio_engine import (
    AUDIO_PRESETS, AudioTTS, AudioTTSEngine, CharVocab, collate_clips, scan_audio_folder,
    validate_audio_params,
)

RATE = 8000
TINY = dict(sample_rate=RATE, n_fft=256, hop=64, n_mels=32, d_model=32, n_layers=1, n_heads=2,
            epochs=2, batch_size=4, max_seconds=1.0, progress_every_seconds=0.0)
TEXTS = ["hello", "world", "good day", "speech", "audio test", "one two", "three", "four five"]


def _tone(path, seconds=0.5, freq=220.0, rate=RATE, channels=1):
    t = np.arange(int(rate * seconds)) / rate
    data = (np.sin(2 * math.pi * freq * t) * 12000).astype("<i2")
    if channels == 2:
        data = np.repeat(data[:, None], 2, axis=1).reshape(-1)
    with wave.open(str(path), "wb") as f:
        f.setnchannels(channels)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes(data.tobytes())


@pytest.fixture()
def folder(tmp_path):
    root = tmp_path / "clips"
    root.mkdir()
    lines = []
    for i, text in enumerate(TEXTS):
        _tone(root / f"c{i}.wav", seconds=0.4 + 0.05 * i, freq=200 + 30 * i)
        lines.append(f"c{i}|{text}")
    (root / "metadata.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(root)


@pytest.fixture()
def trained(folder):
    engine = AudioTTSEngine()
    engine.train(folder, dict(TINY))
    return engine


# ---- DSP ----
def test_wav_round_trip_and_resample(tmp_path):
    wav = torch.sin(torch.arange(4000) * 0.1) * 0.5
    path = str(tmp_path / "a.wav")
    audio_dsp.write_wav(path, wav, RATE)
    back, rate = audio_dsp.read_wav(path)
    assert rate == RATE and back.shape == wav.shape
    assert torch.allclose(back, wav, atol=1e-3)
    again, rate2 = audio_dsp.read_wav(path, 16000)
    assert rate2 == 16000 and abs(again.numel() - 8000) <= 1


def test_stereo_is_mixed_to_mono(tmp_path):
    _tone(tmp_path / "s.wav", channels=2)
    wav, _ = audio_dsp.read_wav(str(tmp_path / "s.wav"))
    assert wav.ndim == 1 and wav.numel() == RATE // 2


def test_log_mel_shape_and_vocoder():
    wav = torch.sin(torch.arange(RATE) * 0.2) * 0.5
    mel = audio_dsp.log_mel(wav, RATE, 256, 64, 32)
    assert mel.shape[0] == 32 and torch.isfinite(mel).all()
    out = audio_dsp.mel_to_wav(mel, RATE, 256, 64, iterations=4)
    assert out.numel() > 0 and float(out.abs().max()) <= 1.0


# ---- data ----
def test_scan_reads_metadata_and_side_files(folder):
    _tone(os.path.join(folder, "extra.wav"))
    with open(os.path.join(folder, "extra.txt"), "w", encoding="utf-8") as f:
        f.write("side text")
    _tone(os.path.join(folder, "orphan.wav"))             # no transcript: skipped
    pairs = dict(scan_audio_folder(folder))
    assert len(pairs) == len(TEXTS) + 1
    assert pairs[os.path.join(folder, "extra.wav")] == "side text"


def test_vocab_and_collate():
    vocab = CharVocab.build(["abc", "cab"])
    assert len(vocab) > 3 and vocab.encode("abc").ndim == 1
    assert CharVocab(vocab.chars).encode("abc").tolist() == vocab.encode("abc").tolist()


def test_validation_rules():
    assert validate_audio_params(dict(TINY)) == []
    assert validate_audio_params(dict(sample_rate=12345))
    assert validate_audio_params(dict(d_model=30, n_heads=4))
    assert validate_audio_params(dict(hop=2000, n_fft=512))
    assert validate_audio_params(dict(val_split=0.9))
    assert validate_audio_params(dict(epochs=0))
    for params in AUDIO_PRESETS.values():
        assert validate_audio_params(params) == []


# ---- model ----
def test_model_forward_backward():
    net = AudioTTS(vocab_size=20, n_mels=16, d_model=32, n_layers=1, n_heads=2)
    assert net.count_parameters() > 0
    tokens = torch.randint(4, 20, (2, 7))
    mask = torch.ones(2, 7, dtype=torch.bool)
    memory, log_len = net.encode(tokens, mask)
    assert log_len.shape[0] == 2
    mel = net.decode(memory, mask, torch.tensor([10, 12]), 12)
    assert mel.shape == (2, 12, 16)
    mel.mean().backward()
    assert any(p.grad is not None for p in net.parameters())


# ---- engine ----
def test_train_generate_evaluate(folder, trained, tmp_path):
    summary = trained.last_train_summary
    assert summary["epochs_run"] == 2 and summary["clips"] == len(TEXTS)
    assert not summary["stopped"] and math.isfinite(summary["final_loss"])
    out = str(tmp_path / "speech.wav")
    wav = trained.generate("hello world", out, speed=1.5, iterations=3)
    assert wav.numel() > 0 and os.path.getsize(out) > 44
    _, rate = audio_dsp.read_wav(out)
    assert rate == RATE
    result = trained.evaluate(folder, max_clips=4)
    assert result["clips"] == 4.0 and math.isfinite(result["mel_l1"])
    with pytest.raises(ValueError):
        trained.generate("   ")


@pytest.mark.parametrize("name", ["m.pt", "m.safetensors"])
def test_save_and_load_round_trip(trained, tmp_path, name):
    if name.endswith(".safetensors"):
        # the [test] legs of CI have no safetensors: there the case skips, in the
        # optional-deps job (which installs it) it runs for real
        require("safetensors")
    path = str(tmp_path / name)
    trained.save_model(path)
    other = AudioTTSEngine()
    cfg = other.load_model(path)
    assert cfg["sample_rate"] == RATE and other.count_parameters() == trained.count_parameters()
    a = trained.generate_mel("hello")
    b = other.generate_mel("hello")
    assert a.shape == b.shape and torch.allclose(a, b, atol=1e-4)


def test_load_rejects_foreign_checkpoint(tmp_path):
    path = str(tmp_path / "bad.pt")
    torch.save({"format": "something-else"}, path)
    with pytest.raises(ValueError):
        AudioTTSEngine().load_model(path)


def test_validation_split_early_stop_and_progress(folder):
    engine = AudioTTSEngine()
    seen = []
    params = dict(TINY, epochs=6, val_split=0.25, early_stopping_patience=1)
    engine.train(folder, params, progress_callback=lambda *a, **k: seen.append((a, k)))
    assert seen and engine.last_train_summary["best_score"] is not None
    assert engine.last_train_summary["epochs_run"] <= 6


def test_resume_keeps_the_architecture(folder, trained):
    before = trained.count_parameters()
    trained.train(folder, dict(TINY, continue_training=True, epochs=1, d_model=64))
    assert trained.count_parameters() == before


def test_stop_event_before_start(folder):
    engine = AudioTTSEngine()
    stop = threading.Event()
    stop.set()
    engine.train(folder, dict(TINY), stop_event=stop)
    summary = engine.last_train_summary
    assert summary.get("stopped_during") or summary.get("stopped")


def test_errors(tmp_path, folder):
    engine = AudioTTSEngine()
    with pytest.raises(ValueError):
        engine.train(folder, dict(TINY, sample_rate=1234))
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError):
        engine.train(str(empty), dict(TINY))
    with pytest.raises(RuntimeError):
        engine.generate("hello")
    with pytest.raises(RuntimeError):
        engine.save_model(str(tmp_path / "x.pt"))
