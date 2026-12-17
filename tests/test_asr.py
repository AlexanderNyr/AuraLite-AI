"""2.30.0: the other half of the audio engine - a recognizer trained from scratch.

Mechanics measured on real clips: the WER/CER arithmetic on known strings, the CTC
model's shapes and its loss on a folder, the checkpoints both ways, the CLI, and the
listener inside `audio-eval --asr`.
"""
import json
import math
import os
import threading
import wave

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

from auralite import cli  # noqa: E402
from auralite.asr_engine import (  # noqa: E402
    ASR_PRESETS, AudioASR, AudioASREngine, char_error_rate, validate_asr_params,
    word_error_rate)

RATE = 8000
TINY = dict(sample_rate=RATE, n_fft=256, hop=64, n_mels=32, d_model=32, n_layers=1,
            n_heads=2, epochs=8, batch_size=3, max_seconds=1.0, val_split=0.0,
            progress_every_seconds=0.0)
TEXTS = ["hello", "world", "good day", "speech test", "one two", "three four"]


@pytest.fixture()
def folder(tmp_path):
    root = tmp_path / "clips"
    root.mkdir()
    for i, text in enumerate(TEXTS):
        t = np.arange(int(RATE * 0.5)) / RATE
        data = (np.sin(2 * math.pi * (200 + 20 * i) * t) * 12000).astype("<i2")
        with wave.open(str(root / f"c{i}.wav"), "wb") as f:
            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(RATE)
            f.writeframes(data.tobytes())
        (root / f"c{i}.txt").write_text(text, encoding="utf-8")
    return str(root)


@pytest.fixture()
def trained(folder):
    engine = AudioASREngine()
    engine.train(folder, dict(TINY))
    return engine


# ---- how wrong a transcript is ----
def test_the_error_rates_are_edit_distances():
    assert word_error_rate("a b c", "a b c") == 0.0
    assert word_error_rate("a b c", "a x c") == pytest.approx(1 / 3)
    assert word_error_rate("a b c", "") == 1.0
    assert word_error_rate("", "") == 0.0 and word_error_rate("", "x") == 1.0
    assert word_error_rate("one two three", "one two") == pytest.approx(1 / 3)
    assert char_error_rate("abc", "axc") == pytest.approx(1 / 3)
    assert char_error_rate("a b c", "abc") == 0.0                # spaces are not characters
    assert char_error_rate("", "") == 0.0 and char_error_rate("", "x") == 1.0


def test_the_settings_are_validated():
    assert validate_asr_params(dict(AudioASREngine.DEFAULTS)) == []
    assert validate_asr_params(dict(ASR_PRESETS["tiny"])) == []
    for bad in ({"epochs": 0}, {"d_model": 30, "n_heads": 4}, {"sample_rate": 12345},
                {"lr": 0.0}, {"dropout": 1.5}, {"val_split": 0.9}, {"hop": 2000, "n_fft": 512},
                {"grad_clip": -1.0}, {"lr": "fast"}, {"n_layers": 100}):
        assert validate_asr_params({**AudioASREngine.DEFAULTS, **bad}), bad
    assert validate_asr_params({}) == []                     # every default is valid


# ---- the model ----
def test_the_model_says_one_class_per_frame():
    net = AudioASR(20, 64, d_model=32, n_layers=1, n_heads=2)
    logits = net(torch.randn(2, 30, 64), torch.ones(2, 30, dtype=torch.bool))
    assert logits.shape == (2, 30, 20) and net.count_parameters() > 0
    logits.mean().backward()
    assert any(p.grad is not None for p in net.parameters())


# ---- training ----
def test_a_run_learns_and_transcribes(trained, folder):
    summary = trained.last_train_summary
    losses = summary["history"]
    assert summary["epochs_run"] == 8
    assert losses[-1]["loss"] < losses[0]["loss"]          # the CTC loss falls
    assert summary["clips"] == len(TEXTS) and summary["parameters"] > 0
    text = trained.transcribe(os.path.join(folder, "c0.wav"))
    assert isinstance(text, str)                          # a toy run hears *something*
    scores = trained.evaluate(folder, max_clips=len(TEXTS))
    assert scores["clips"] == float(len(TEXTS))
    assert scores["wer"] >= 0.0 and scores["cer"] >= 0.0
    assert 0.0 <= scores["exact"] <= 1.0
    info = trained.describe()
    assert info["vocabulary"] > 4 and info["epochs_run"] == 8


def test_a_waveform_transcribes_like_its_file(trained, folder):
    from auralite.audio_dsp import read_wav
    wav, _ = read_wav(os.path.join(folder, "c0.wav"), RATE)
    assert trained.transcribe(wav) == trained.transcribe(os.path.join(folder, "c0.wav"))
    assert trained.transcribe(torch.zeros(10)) == ""      # too short to hear anything


def test_the_checkpoints_round_trip(trained, tmp_path):
    for name in ("asr.pt", "asr.safetensors"):
        path = str(tmp_path / name)
        trained.save_model(path)
        again = AudioASREngine()
        again.load_model(path)
        assert again.model is not None and again.describe()["vocabulary"] == \
            trained.describe()["vocabulary"]
    foreign = tmp_path / "foreign.pt"
    torch.save({"format": "something"}, str(foreign))
    with pytest.raises(ValueError, match="Not an AuraLite audio \\(ASR\\) checkpoint"):
        AudioASREngine().load_model(str(foreign))


def test_an_untrained_engine_says_what_it_needs(folder, tmp_path):
    engine = AudioASREngine()
    with pytest.raises(RuntimeError, match="No model in memory"):
        engine.transcribe(os.path.join(folder, "c0.wav"))
    with pytest.raises(RuntimeError, match="No model in memory"):
        engine.evaluate(folder)
    with pytest.raises(RuntimeError, match="Nothing to save"):
        engine.save_model("x.pt")
    with pytest.raises(ValueError, match="no clips"):
        engine.train(os.path.join(folder, "nowhere"), dict(TINY))
    # accents are all the transcripts have, and strip_accent removes them all
    bare = tmp_path / "bare"
    bare.mkdir()
    with wave.open(str(bare / "x.wav"), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(RATE)
        f.writeframes(b"\x00\x01" * RATE)
    (bare / "metadata.csv").write_text("x|\u0301\u0301\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no characters"):
        engine.train(str(bare), dict(TINY, phone_style="strip_accent"))
    # clips too short to analyze are the same story
    short = tmp_path / "short"
    short.mkdir()
    with wave.open(str(short / "x.wav"), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(RATE)
        f.writeframes(b"\x00\x01" * 10)
    (short / "x.txt").write_text("hello")
    with pytest.raises(ValueError, match="no clip could be read"):
        engine.train(str(short), dict(TINY))


def test_training_validates_before_it_starts():
    with pytest.raises(ValueError, match="epochs"):
        AudioASREngine().train("anywhere", {"epochs": 0})


def test_a_run_can_stop_early_and_keep_the_best(folder, tmp_path):
    stop = threading.Event()
    engine = AudioASREngine()
    # a stop before the decoding starts leaves nothing behind it
    stop.set()
    assert engine.train(folder, dict(TINY), stop_event=stop) == []
    assert engine.last_train_summary["stopped_during"] == "decode"
    # a stop at the end of an epoch keeps the weights trained so far
    stop = threading.Event()
    engine = AudioASREngine()

    def stop_at_epoch_end(epoch, epochs, loss, val, info=None):
        if (info or {}).get("is_epoch_end"):
            stop.set()

    losses = engine.train(folder, dict(TINY, epochs=4), progress_callback=stop_at_epoch_end,
                          stop_event=stop)
    assert len(losses) == 1 and engine.last_train_summary["stopped"] is True
    # a stop in the middle of an epoch finishes that epoch and ends the run
    stop = threading.Event()
    engine = AudioASREngine()

    def stop_after_first_batch(epoch, epochs, loss, val, info=None):
        if (info or {}).get("stage") == "train" and not (info or {}).get("is_epoch_end"):
            stop.set()

    losses = engine.train(folder, dict(TINY, epochs=4),
                          progress_callback=stop_after_first_batch, stop_event=stop)
    assert len(losses) == 1 and engine.last_train_summary["stopped"] is True
    # early stopping on a flat loss restores the best validation epoch
    engine = AudioASREngine()
    losses = engine.train(folder, dict(TINY, epochs=4, lr=1e-9, val_split=0.3,
                                       early_stopping_patience=1,
                                       restore_best_weights=True))
    assert len(losses) == 2                        # epoch 2 never improved on epoch 1
    assert engine.last_train_summary["best_score"] is not None


def test_a_measurement_of_an_empty_folder_is_an_error(trained, tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="no clips"):
        trained.evaluate(str(empty))


# ---- the CLI ----
def test_the_cli_trains_transcribes_and_measures(folder, tmp_path, capsys):
    model = str(tmp_path / "asr.pt")
    params = json.dumps({k: v for k, v in TINY.items()})
    assert cli.main(["asr-train", "--audio", folder, "--model", model,
                     "--params", params]) == 0
    out = capsys.readouterr().out
    assert "CTC loss" in out and "saved:" in out
    clip = os.path.join(folder, "c0.wav")
    assert cli.main(["asr-transcribe", "--model", model, "--audio", clip, "--json"]) == 0
    parsed = json.loads(capsys.readouterr().out.strip())
    assert parsed["audio"] == clip and isinstance(parsed["text"], str)
    assert cli.main(["asr-eval", "--model", model, "--audio", folder,
                     "--max-clips", "3", "--json"]) == 0
    scores = json.loads(capsys.readouterr().out.strip())
    assert "wer" in scores and "cer" in scores and scores["clips"] == 3.0
    assert cli.main(["asr-eval", "--model", str(tmp_path / "no.pt"),
                     "--audio", folder]) == 2
    assert "checkpoint not found" in capsys.readouterr().err
    assert cli.main(["asr-train", "--audio", folder, "--model", model,
                     "--params", '{"typo_epocs": 1}']) == 2
    assert "did you mean" in capsys.readouterr().err


def test_the_cli_reports_preset_and_short_paths(folder, tmp_path, capsys):
    model = str(tmp_path / "asr.pt")
    assert cli.main(["asr-train", "--audio", folder, "--model", model,
                     "--preset", "tiny", "--epochs", "1", "--sample-rate", str(RATE)]) == 0
    capsys.readouterr()
    assert cli.main(["asr-transcribe", "--model", model,
                     "--audio", os.path.join(folder, "c1.wav")]) == 0
    assert isinstance(capsys.readouterr().out.strip(), str)
    assert cli.main(["asr-transcribe", "--model", model,
                     "--audio", str(tmp_path / "missing.wav")]) == 2
    assert "clip not found" in capsys.readouterr().err


# ---- the listener inside audio-eval ----
def test_audio_eval_lets_a_recognizer_listen(trained, folder, tmp_path, capsys):
    from auralite.audio_engine import AudioTTSEngine
    tts = AudioTTSEngine()
    tts.train(folder, dict(sample_rate=RATE, n_fft=256, hop=64, n_mels=32, d_model=32,
                           n_layers=1, n_heads=2, epochs=1, batch_size=4,
                           max_seconds=1.0, progress_every_seconds=0.0,
                           griffin_iters=2))
    voice = str(tmp_path / "voice.pt")
    tts.save_model(voice)
    listener = str(tmp_path / "asr.pt")
    trained.save_model(listener)
    assert cli.main(["audio-eval", "--model", voice, "--audio", folder,
                     "--max-clips", "2", "--audio-quality", "--iterations", "2",
                     "--asr", listener]) == 0
    out = capsys.readouterr().out
    assert "intelligibility: WER" in out
    result = tts.evaluate(folder, max_clips=2, audio=True, iterations=2, asr=trained)
    assert result["audio_wer"] >= 0.0
