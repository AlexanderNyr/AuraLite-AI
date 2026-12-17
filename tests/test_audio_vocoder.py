"""2.30.0: the learned vocoder - a mel-to-waveform net trained from scratch, and the
multi-resolution STFT loss that trains it.

Every check is on real audio: sine-wave clips read back through the same WAV front-end
the engine uses. The net is deliberately tiny (16 channels, one epoch), so the suite
measures the contract - shapes, alignment, checkpoints, CLI - not the sound.
"""
import math
import wave

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

from auralite import audio_dsp  # noqa: E402
from auralite.audio_engine import AudioTTSEngine, validate_audio_params  # noqa: E402
from auralite.audio_vocoder import (  # noqa: E402
    VOCODER_FORMAT, NeuralVocoder, _clip_tensors, train_vocoder, upsample_factors)
from tests._integration import require  # noqa: E402

RATE = 8000
TINY = dict(sample_rate=RATE, n_fft=256, hop=64, n_mels=32, d_model=32, n_layers=1,
            n_heads=2, epochs=2, batch_size=4, max_seconds=1.0, progress_every_seconds=0.0)
NEURAL = dict(vocoder="neural", vocoder_epochs=1, vocoder_channels=16)
TEXTS = ["hello", "world", "good day", "speech test"]


def _folder(tmp_path):
    root = tmp_path / "clips"
    root.mkdir()
    lines = []
    for i, text in enumerate(TEXTS):
        t = np.arange(int(RATE * 0.5)) / RATE
        data = (np.sin(2 * math.pi * (200 + 30 * i) * t) * 12000).astype("<i2")
        with wave.open(str(root / f"c{i}.wav"), "wb") as f:
            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(RATE)
            f.writeframes(data.tobytes())
        lines.append(f"c{i}|{text}")
    (root / "metadata.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(root)


@pytest.fixture()
def folder(tmp_path):
    return _folder(tmp_path)


@pytest.fixture()
def trained_neural(folder):
    engine = AudioTTSEngine()
    engine.train(folder, dict(TINY, **NEURAL))
    return engine


# ---- the loss and Fast Griffin-Lim ----
def test_multi_resolution_loss_is_zero_for_identical_and_positive_for_different():
    a = torch.sin(torch.arange(4000) * 0.05)
    same = audio_dsp.multi_resolution_stft_loss(a, a.clone())
    noisy = a + 0.1 * torch.randn(4000)
    different = audio_dsp.multi_resolution_stft_loss(noisy, a)
    assert float(same) < 1e-4
    assert float(different) > 10 * float(same)
    assert same.dim() == 0                            # one scalar, differentiable


def test_multi_resolution_loss_skips_windows_longer_than_the_clip():
    a, b = torch.randn(200), torch.randn(200)
    partial = audio_dsp.multi_resolution_stft_loss(a, b, resolutions=((1024, 256), (64, 16)))
    assert float(partial) > 0                          # only the small window counted
    none = audio_dsp.multi_resolution_stft_loss(a, b, resolutions=((4096, 512),))
    assert float(none) == 0.0                          # nothing to compare it with


def test_fast_griffin_lim_changes_the_waveform_but_not_its_length():
    mel = torch.log(torch.rand(32, 20).clamp(min=0.01))
    plain = audio_dsp.mel_to_wav(mel, RATE, 256, 64, iterations=6)
    fast = audio_dsp.mel_to_wav(mel, RATE, 256, 64, iterations=6, momentum=0.5)
    assert plain.shape == fast.shape
    assert not torch.allclose(plain, fast)             # the extrapolation is felt
    negative = audio_dsp.mel_to_wav(mel, RATE, 256, 64, iterations=6, momentum=-1.0)
    assert torch.allclose(plain, negative)             # clamped to 0 = the plain algorithm


# ---- the net ----
def test_upsample_factors_multiply_to_the_hop():
    assert upsample_factors(64) == (8, 8)
    assert upsample_factors(128) == (8, 8, 2)
    assert upsample_factors(256) == (8, 8, 4)
    assert math.prod(upsample_factors(2048)) == 2048
    with pytest.raises(ValueError):
        upsample_factors(100)                          # 4 * 25: an odd factor is left
    with pytest.raises(ValueError):
        upsample_factors(0)


@pytest.mark.parametrize("hop", [64, 256])
def test_the_vocoder_speaks_frames_times_hop_samples(hop):
    net = NeuralVocoder(32, hop, channels=16)
    mel = torch.randn(1, 32, 13)                       # odd frame count on purpose
    wav = net(mel)
    assert wav.shape == (1, 13 * hop)
    assert float(wav.detach().abs().max()) <= 1.0      # tanh
    wav2 = net(mel.repeat(2, 1, 1))                    # a batch of two
    assert wav2.shape == (2, 13 * hop)
    assert net.count_parameters() > 0
    assert net.spec["format"] == VOCODER_FORMAT
    assert net.spec["hop"] == hop and net.spec["n_mels"] == 32


def test_a_2d_mel_is_spoken_without_a_batch_dimension():
    net = NeuralVocoder(32, 64, channels=16)
    assert net(torch.randn(32, 5)).shape == (1, 5 * 64)


# ---- training the vocoder ----
def test_train_vocoder_fits_and_reports(folder):
    cfg = dict(TINY, **NEURAL)
    net = NeuralVocoder(32, 64, channels=16)
    reports = []
    pairs = [(f"{folder}/c{i}.wav", t) for i, t in enumerate(TEXTS)]
    result = train_vocoder(net, pairs, cfg,
                           on_batch=lambda d, t, loss: reports.append((d, loss)),
                           progress_every=0.0)
    assert result["epochs_run"] == 1 and result["stopped"] is False
    assert result["losses"] and result["losses"][0] > 0
    assert reports and reports[-1][1] == result["losses"][-1]


def test_train_vocoder_stops_on_request_and_skips_unreadable_clips(folder):
    cfg = dict(TINY, **{**NEURAL, "vocoder_epochs": 3})
    net = NeuralVocoder(32, 64, channels=16)
    calls = []

    def stop_after_two():
        calls.append(1)
        return len(calls) > 2

    pairs = [("no/such/clip.wav", "x")] + [(f"{folder}/c{i}.wav", t)
                                           for i, t in enumerate(TEXTS)]
    result = train_vocoder(net, pairs, cfg, should_stop=stop_after_two)
    assert result["stopped"] is True
    assert result["epochs_run"] == 1                   # the second epoch stopped at once
    net(torch.randn(32, 4))                            # the weights trained so far stay


def test_train_vocoder_with_nothing_to_read_trains_nothing(tmp_path):
    cfg = dict(TINY, **NEURAL)
    net = NeuralVocoder(32, 64, channels=16)
    result = train_vocoder(net, [("missing.wav", "x")], cfg, progress_every=0.0)
    assert result["losses"] == [] and result["epochs_run"] == 0 and result["stopped"] is False


def test_clip_tensors_align_the_waveform_to_the_frames(folder, tmp_path):
    tensors = _clip_tensors(f"{folder}/c0.wav", TINY, torch.device("cpu"))
    assert tensors is not None
    mel, wav = tensors
    assert mel.shape[0] == 32                          # (n_mels, frames)
    assert wav.numel() == mel.shape[-1] * 64           # frames * hop, padded or cut
    assert _clip_tensors("missing.wav", TINY, torch.device("cpu")) is None
    short = str(tmp_path / "short.wav")
    with wave.open(short, "wb") as f:                  # too short for two STFT windows
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(RATE)
        f.writeframes(b"\x00\x00" * 10)
    assert _clip_tensors(short, TINY, torch.device("cpu")) is None


# ---- the engine ----
def test_a_neural_run_trains_a_vocoder_and_speaks_with_it(trained_neural):
    summary = trained_neural.last_train_summary
    assert summary["vocoder"] == "neural"
    assert summary["vocoder_parameters"] > 0 and summary["vocoder_epochs_run"] == 1
    assert summary["vocoder_loss"] is not None
    wav = trained_neural.generate("hello")
    assert wav.numel() > 0 and float(wav.abs().max()) <= 0.95 + 1e-6
    info = trained_neural.describe()
    assert info["vocoder"] == "neural" and info["vocoder_parameters"] == summary["vocoder_parameters"]


def test_a_griffin_run_says_so_and_keeps_the_momentum(trained_neural, folder):
    engine = AudioTTSEngine()
    engine.train(folder, dict(TINY, griffin_iters=4, griffin_momentum=0.4))
    assert engine.last_train_summary["vocoder"] == "griffin"
    assert engine.describe()["vocoder"] == "griffin"
    wav = engine.generate("hello", iterations=3)
    assert wav.numel() > 0


def test_the_neural_vocoder_travels_through_both_checkpoint_kinds(trained_neural, tmp_path):
    for name in ("voice.pt", "voice.safetensors"):
        if name.endswith(".safetensors"):
            require("safetensors")     # skipped on the [test] legs, real in optional-deps
        path = str(tmp_path / name)
        trained_neural.save_model(path)
        again = AudioTTSEngine()
        again.load_model(path)
        assert again.vocoder is not None
        assert again.describe()["vocoder"] == "neural"
        assert again.vocoder.spec["channels"] == 16
        assert again.generate("hi").numel() > 0


def test_a_checkpoint_without_a_vocoder_still_speaks_with_griffin_limp(folder, tmp_path):
    engine = AudioTTSEngine()
    engine.train(folder, dict(TINY))
    path = str(tmp_path / "plain.pt")
    engine.save_model(path)
    again = AudioTTSEngine()
    again.load_model(path)
    assert again.vocoder is None and again.describe()["vocoder"] == "griffin"
    assert again.generate("hi", iterations=2).numel() > 0


def test_a_continued_run_keeps_training_its_vocoder(trained_neural, folder):
    before = trained_neural.vocoder.count_parameters()
    trained_neural.train(folder, dict(TINY, epochs=1, continue_training=True))
    assert trained_neural.vocoder is not None
    assert trained_neural.vocoder.count_parameters() == before    # the same net, trained on
    assert trained_neural.last_train_summary["vocoder_parameters"] == before


def test_a_stop_request_skips_the_vocoder_stage_but_keeps_the_voice(folder):
    engine = AudioTTSEngine()
    import threading
    stop = threading.Event()
    batches = []

    def stop_after_first_batch(epoch, epochs, loss, val, info=None):
        if info and info.get("phase") == "train":
            batches.append(1)
            if len(batches) >= 1:
                stop.set()

    engine.train(folder, dict(TINY, **NEURAL), progress_callback=stop_after_first_batch,
                 stop_event=stop)
    assert engine.last_train_summary["stopped"] is True
    assert engine.last_train_summary["vocoder"] == "neural"       # it was asked for
    assert "vocoder_parameters" not in engine.last_train_summary  # but never reached
    assert engine.vocoder is None
    assert engine.generate("hi", iterations=2).numel() > 0        # the voice is kept


def test_a_vocoder_without_its_spec_is_refused(trained_neural, tmp_path):
    path = str(tmp_path / "broken.pt")
    trained_neural.save_model(path)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    payload.pop("vocoder_spec")
    torch.save(payload, path)
    with pytest.raises(ValueError, match="vocoder without its own spec"):
        AudioTTSEngine().load_model(path)
    payload["vocoder_spec"] = dict(trained_neural.vocoder.spec, format="something-else")
    payload["vocoder_state"] = trained_neural.vocoder.state_dict()
    torch.save(payload, path)
    with pytest.raises(ValueError, match="vocoder without its own spec"):
        AudioTTSEngine().load_model(path)


def test_evaluate_measures_the_audio_through_the_neural_vocoder(trained_neural, folder):
    result = trained_neural.evaluate(folder, max_clips=2, audio=True)
    assert result["mel_l1"] > 0 and result["clips"] == 2
    assert "audio_lsd_db" in result and "audio_length_ratio" in result


def test_the_vocoder_settings_are_validated():
    for bad in ({"vocoder": "wavenet"}, {"vocoder_epochs": 0}, {"vocoder_channels": 4},
                {"vocoder_batch_size": 0}, {"vocoder_lr": 0.0}, {"vocoder_lr": 2.0},
                {"griffin_momentum": 1.5}, {"griffin_momentum": -0.1},
                {"vocoder": "neural", "hop": 100}):
        errors = validate_audio_params({**AudioTTSEngine.DEFAULTS, **bad})
        assert errors, bad
    assert validate_audio_params({**AudioTTSEngine.DEFAULTS, "vocoder": "neural"}) == []


# ---- the CLI ----
def test_the_cli_trains_with_the_vocoder_and_reports_it(folder, tmp_path, capsys):
    from auralite import cli
    model = str(tmp_path / "voice.pt")
    argv = ["audio-train", "--audio", folder, "--model", model, "--vocoder", "neural",
            "--params", '{"epochs": 1, "max_seconds": 1.0, "n_fft": 256, "hop": 64,'
                        ' "n_mels": 32, "d_model": 32, "n_layers": 1, "n_heads": 2,'
                        ' "batch_size": 4, "sample_rate": 8000, "vocoder_epochs": 1,'
                        ' "vocoder_channels": 16, "griffin_iters": 2}']
    assert cli.main(argv) == 0
    out = capsys.readouterr().out
    assert "vocoder neural (" in out
    assert cli.main(["audio-info", "--model", model]) == 0
    assert "vocoder: neural (" in capsys.readouterr().out
    wav = str(tmp_path / "hello.wav")
    assert cli.main(["audio-generate", "--model", model, "--text", "hello", "--out", wav]) == 0
    assert (tmp_path / "hello.wav").stat().st_size > 44


def test_the_cli_reports_a_griffin_checkpoint(folder, tmp_path, capsys):
    from auralite import cli
    model = str(tmp_path / "plain.pt")
    argv = ["audio-train", "--audio", folder, "--model", model,
            "--params", '{"epochs": 1, "max_seconds": 1.0, "n_fft": 256, "hop": 64,'
                        ' "n_mels": 32, "d_model": 32, "n_layers": 1, "n_heads": 2,'
                        ' "batch_size": 4, "sample_rate": 8000, "griffin_iters": 2}']
    assert cli.main(argv) == 0
    capsys.readouterr()
    assert cli.main(["audio-info", "--model", model]) == 0
    assert "vocoder: Griffin-Lim" in capsys.readouterr().out
