"""2.30.0: the prosody of the voice - pauses at punctuation, and pitch & energy heads.

What can be measured without a trained voice: where a text is paused and for how long,
what the pitch track makes of a sine wave and of noise, that the model's two heads shape
the decoder's conditioning, that a checkpoint carries (or does not carry) its prosody and
speaks at the settings it is given, and what the CLI and the shared form expose.
"""
import math
import wave

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

from auralite import audio_dsp  # noqa: E402
from auralite.audio_engine import (  # noqa: E402
    CLAUSE_PAUSES, AudioClipDataset, AudioTTS, AudioTTSEngine, CharVocab, collate_clips,
    pause_segments, scan_audio_folder, validate_audio_params)
from auralite.studio import audiogen  # noqa: E402

RATE = 8000
TINY = dict(sample_rate=RATE, n_fft=256, hop=64, n_mels=32, d_model=32, n_layers=1,
            n_heads=2, epochs=2, batch_size=4, max_seconds=1.0, progress_every_seconds=0.0)
TEXTS = ["hello", "world", "good day", "speech test", "one two", "three four"]


def _folder(tmp_path):
    root = tmp_path / "clips"
    root.mkdir()
    lines = []
    for i, text in enumerate(TEXTS):
        t = np.arange(int(RATE * 0.5)) / RATE
        data = (np.sin(2 * math.pi * (200 + 20 * i) * t) * 12000).astype("<i2")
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
def trained(folder):
    engine = AudioTTSEngine()
    engine.train(folder, dict(TINY))
    return engine


# ---- where the text is paused ----
def test_pause_segments_cut_at_the_clause_marks():
    assert pause_segments("No marks here") == [("No marks here", 0.0)]
    segments = pause_segments("Hello, world: fine - really.")
    assert segments == [("Hello,", 0.08), (" world:", 0.12), (" fine -", 0.08),
                        (" really.", 0.0)]
    assert pause_segments("Tail comma,") == [("Tail comma,", 0.08)]
    assert pause_segments("") == [("", 0.0)]


def test_pause_scales_and_zero_keeps_the_text_whole():
    assert pause_segments("a, b", 2.0) == [("a,", 0.16), (" b", 0.0)]
    assert pause_segments("a, b", 0.0) == [("a, b", 0.0)]
    assert set(pause_segments("a, b; c")) == {("a,", 0.08), (" b;", 0.10), (" c", 0.0)}


def test_every_clause_mark_has_its_gap():
    for mark, gap in CLAUSE_PAUSES.items():
        assert gap > 0
        assert pause_segments(f"one{mark} two")[0] == (f"one{mark}", gap)


# ---- what the analysis hears ----
def test_frame_f0_follows_a_sine_and_ignores_noise():
    t = torch.arange(RATE) / RATE
    wav = torch.sin(2 * math.pi * 220.0 * t) * 0.5
    f0 = audio_dsp.frame_f0(wav, RATE, 1024, 256)
    voiced = f0[f0 > 0]
    assert voiced.numel() > f0.numel() // 2
    assert abs(float(voiced.mean()) - 220.0) < 3.0
    noisy = audio_dsp.frame_f0(torch.randn(RATE) * 0.1, RATE, 1024, 256)
    assert (noisy > 0).sum() <= noisy.numel() // 10
    assert audio_dsp.frame_f0(torch.zeros(10), RATE, 1024, 256).numel() == 0


def test_frame_f0_refuses_a_lag_range_it_cannot_search():
    wav = torch.sin(2 * math.pi * 300.0 * torch.arange(2048) / RATE) * 0.5
    empty = audio_dsp.frame_f0(wav, RATE, 8, 2, fmin=20000.0, fmax=22050.0)
    assert empty.shape[0] > 0 and (empty == 0).all()      # no usable lag: all unvoiced


def test_utterance_prosody_scales_pitch_and_energy():
    t = torch.arange(RATE) / RATE
    loud = audio_dsp.utterance_prosody(torch.sin(2 * math.pi * 200.0 * t) * 0.5,
                                       RATE, 1024, 256)
    quiet = audio_dsp.utterance_prosody(torch.sin(2 * math.pi * 200.0 * t) * 0.05,
                                        RATE, 1024, 256)
    assert abs(loud[0] - math.log2(2.0)) < 0.05            # 200 Hz is one octave over 100
    assert loud[1] > quiet[1] + 1.0                        # 20 dB is a lot of log RMS
    assert audio_dsp.utterance_prosody(torch.zeros(4096), RATE, 1024, 256) == (0.0, -10.0)
    noise = audio_dsp.utterance_prosody(torch.randn(RATE) * 0.3, RATE, 1024, 256)
    assert noise[0] == 0.0                                 # nothing voiced


# ---- the model's two heads ----
def test_the_prosody_heads_predict_and_condition_the_decoder():
    net = AudioTTS(20, 16, d_model=32, n_layers=1, n_heads=2, prosody=True)
    net.eval()                                    # no dropout: the comparisons are exact
    tokens = torch.randint(4, 20, (2, 7))
    mask = torch.ones(2, 7, dtype=torch.bool)
    truth = torch.tensor([[1.0, -1.0], [0.0, 0.5]])
    mel, log_len, predicted = net(tokens, mask, torch.tensor([10, 12]), 12, truth)
    assert mel.shape == (2, 12, 16) and predicted.shape == (2, 2)
    alone, _, _ = net(tokens, mask, torch.tensor([10, 12]), 12)      # its own prediction
    assert alone.shape == mel.shape and not torch.allclose(alone, mel)
    other, _, _ = net(tokens, mask, torch.tensor([10, 12]), 12, truth * 2.0)
    assert not torch.allclose(other, mel)                            # conditioning is felt
    shifted, _, _ = net(tokens, mask, torch.tensor([10, 12]), 12,
                        truth + torch.tensor([[2.0, 0.0], [2.0, 0.0]]))
    assert not torch.allclose(shifted, mel)                          # pitch changes it
    predicted.mean().backward()
    assert net.f0_head.weight.grad is not None


def test_a_model_without_prosody_predicts_zeros_and_ignores_the_scalars():
    net = AudioTTS(20, 16, d_model=32, n_layers=1, n_heads=2)
    net.eval()                                    # no dropout: the comparisons are exact
    tokens = torch.randint(4, 20, (1, 5))
    mask = torch.ones(1, 5, dtype=torch.bool)
    memory, _ = net.encode(tokens, mask)
    assert torch.equal(net.predict_prosody(memory, mask), torch.zeros(1, 2))
    plain = net.decode(memory, mask, torch.tensor([6]), 6)
    with_prosody = net.decode(memory, mask, torch.tensor([6]), 6, torch.zeros(1, 2))
    assert torch.allclose(plain, with_prosody)                       # nothing to condition
    mel, _, predicted = net(tokens, mask, torch.tensor([6]), 6)
    assert mel.shape == (1, 6, 16) and predicted is None


# ---- the engine ----
def test_a_run_learns_the_prosody_and_speaks_at_the_settings(trained):
    assert trained.describe()["prosody"] is True
    plain = trained.generate("hello world", pauses=0.0, iterations=2)
    pitched = trained.generate("hello world", pauses=0.0, pitch=1.4, energy=0.6,
                               iterations=2)
    assert plain.numel() > 0 and pitched.numel() > 0
    assert trained.last_generation["segments"] == 1
    # the same text through the same model: only the conditioning differs
    assert not torch.allclose(plain, pitched)


def test_the_pauses_travel_through_generate(trained):
    spoken = trained.generate("hello, world", pauses=1.0, iterations=2)
    assert trained.last_generation["segments"] == 2
    assert abs(trained.last_generation["pauses"] - 0.08) < 1e-9
    assert spoken.numel() > 0
    one_breath = trained.generate("hello, world", pauses=0.0, iterations=2)
    assert one_breath.numel() > 0
    assert trained.last_generation["segments"] == 1
    assert trained.last_generation["pauses"] == 0.0


def test_the_voice_settings_are_refused_when_they_are_nonsense(trained):
    for kwargs in ({"pitch": 0.0}, {"energy": -1.0}, {"pauses": -0.5}):
        with pytest.raises(ValueError):
            trained.generate("hello", iterations=2, **kwargs)


def test_a_run_without_prosody_says_so_and_still_speaks(folder):
    engine = AudioTTSEngine()
    engine.train(folder, dict(TINY, prosody=False))
    assert engine.describe()["prosody"] is False
    assert engine.last_train_summary["final_loss"] is not None
    assert engine.generate("hi", pitch=1.5, iterations=2).numel() > 0   # a no-op setting
    assert engine.model.prosody is False


def test_the_prosody_travels_through_the_checkpoint_and_a_plain_one_loads_plain(
        trained, folder, tmp_path):
    path = str(tmp_path / "voice.pt")
    trained.save_model(path)
    again = AudioTTSEngine()
    again.load_model(path)
    assert again.describe()["prosody"] is True
    assert again.generate("hi", iterations=2).numel() > 0
    plain = AudioTTSEngine()
    plain.train(folder, dict(TINY, prosody=False))
    plain_path = str(tmp_path / "plain.pt")
    plain.save_model(plain_path)
    loaded = AudioTTSEngine()
    loaded.load_model(plain_path)
    assert loaded.describe()["prosody"] is False and loaded.model.prosody is False


def test_a_continued_run_keeps_its_prosody(trained, folder):
    assert trained.model.prosody is True
    trained.train(folder, dict(TINY, epochs=1, prosody=False, continue_training=True))
    assert trained.model.prosody is True          # the capability is architecture
    assert trained.config["prosody"] is True


def test_the_prosody_loss_weights_are_settings(folder):
    engine = AudioTTSEngine()
    engine.train(folder, dict(TINY))
    data = AudioClipDataset(scan_audio_folder(folder), CharVocab.build(TEXTS), dict(TINY))
    batch = collate_clips(data.items[:2])
    net = engine.model
    heavy = float(engine._loss(net, batch, torch.device("cpu"), 1.0, 0.1, 5.0, 5.0))
    light = float(engine._loss(net, batch, torch.device("cpu"), 1.0, 0.1, 0.0, 0.0))
    assert heavy > light                            # the two heads are in the loss
    assert batch["prosody"].shape == (2, 2)


def test_the_prosody_settings_are_validated():
    for bad in ({"f0_weight": -0.1}, {"f0_weight": 101.0}, {"energy_weight": -1.0},
                {"energy_weight": 101.0}):
        errors = validate_audio_params({**AudioTTSEngine.DEFAULTS, **bad})
        assert errors, bad
    assert validate_audio_params({**AudioTTSEngine.DEFAULTS, "f0_weight": 0.0}) == []


# ---- the shared form and the CLI ----
def test_the_form_carries_the_new_settings():
    values = audiogen.defaults()
    assert values["prosody"] is True
    assert values["f0_weight"] == "0.1" and values["energy_weight"] == "0.05"
    params = audiogen.train_params(values)
    assert params["prosody"] is True and params["f0_weight"] == 0.1
    kwargs = audiogen.generation_kwargs(speed="1.2", pitch="0.8", energy="1.5", pauses="0")
    assert kwargs == {"speed": 1.2, "iterations": None, "pitch": 0.8, "energy": 1.5,
                      "pauses": 0.0, "speaker": None}
    clamped = audiogen.generation_kwargs(pitch="10", pauses="-3")
    assert clamped["pitch"] == audiogen.MAX_SPEED and clamped["pauses"] == 0.0
    assert audiogen.generation_kwargs()["pauses"] == 1.0
    with pytest.raises(ValueError):
        audiogen.generation_kwargs(pitch="loud")


def test_the_cli_speaks_with_the_voice_settings(folder, tmp_path, capsys):
    from auralite import cli
    model = str(tmp_path / "voice.pt")
    params = ('{"epochs": 1, "max_seconds": 1.0, "n_fft": 256, "hop": 64, "n_mels": 32,'
              ' "d_model": 32, "n_layers": 1, "n_heads": 2, "batch_size": 4,'
              ' "sample_rate": 8000, "griffin_iters": 2}')
    assert cli.main(["audio-train", "--audio", folder, "--model", model, "--params", params]) == 0
    capsys.readouterr()
    assert cli.main(["audio-info", "--model", model]) == 0
    out = capsys.readouterr().out
    assert "prosody: pitch & energy heads" in out
    wav = str(tmp_path / "hi.wav")
    assert cli.main(["audio-generate", "--model", model, "--text", "hello, world",
                     "--out", wav, "--pitch", "1.2", "--energy", "0.9",
                     "--pauses", "2", "--iterations", "2"]) == 0
    assert (tmp_path / "hi.wav").stat().st_size > 44
    assert cli.main(["audio-train", "--audio", folder, "--model", str(tmp_path / "np.pt"),
                     "--no-prosody", "--params", params]) == 0
    capsys.readouterr()
    assert cli.main(["audio-info", "--model", str(tmp_path / "np.pt")]) == 0
    assert "prosody: off" in capsys.readouterr().out
