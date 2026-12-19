"""2.30.0: the data side of the audio engine - clip formats, cleaning, augmentations.

Real clips through the real front-end: WAV and (with the ``[audio]`` extra) FLAC and Ogg,
the silence trim and the loudness levelling measured on sine waves, and the three batch
augmentations (gain, pitch, SpecAugment) measured on the mel they change.
"""
import math
import random
import wave

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

from auralite import audio_dsp  # noqa: E402
from auralite.audio_engine import (  # noqa: E402
    AudioClipDataset, AudioTTSEngine, CharVocab, _augment_mel_batch, _mel_band_hz,
    scan_audio_folder, validate_audio_params)
from tests._integration import require  # noqa: E402

RATE = 8000
TINY = dict(sample_rate=RATE, n_fft=256, hop=64, n_mels=32, d_model=32, n_layers=1,
            n_heads=2, epochs=1, batch_size=4, max_seconds=1.0, progress_every_seconds=0.0)


def _sine(seconds=1.0, freq=220.0, amplitude=0.5, rate=RATE):
    t = torch.arange(int(rate * seconds)) / rate
    return torch.sin(2 * math.pi * freq * t) * amplitude


def _wav_file(path, wav, rate=RATE):
    data = (wav.clamp(-1, 1).numpy() * 12000).astype("<i2")
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes(data.tobytes())


@pytest.fixture()
def folder(tmp_path):
    root = tmp_path / "clips"
    root.mkdir()
    lines = []
    for i, text in enumerate(["hello", "world", "good day", "speech test"]):
        _wav_file(root / f"c{i}.wav", _sine(0.5, 200 + 30 * i))
        lines.append(f"c{i}|{text}")
    (root / "metadata.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(root)


# ---- the formats ----
def test_read_audio_reads_a_wav_the_way_the_standard_library_does(tmp_path):
    path = tmp_path / "a.wav"
    _wav_file(path, _sine(0.3))
    wav, rate = audio_dsp.read_audio(str(path), RATE)
    plain, plain_rate = audio_dsp.read_wav(str(path), RATE)
    assert rate == plain_rate == RATE
    assert torch.equal(wav, plain)
    resampled, new_rate = audio_dsp.read_audio(str(path), RATE * 2)
    assert new_rate == RATE * 2 and resampled.numel() == wav.numel() * 2


def test_read_audio_speaks_flac_and_ogg(tmp_path):
    soundfile = require("soundfile")     # skipped on the [test] legs, real in optional-deps
    source = _sine(0.5, 300.0).numpy().astype(np.float32)
    soundfile.write(str(tmp_path / "clip.flac"), source, RATE)   # FLAC is lossless
    soundfile.write(str(tmp_path / "clip.ogg"), source, RATE)    # Vorbis is perceptual
    for name, tolerance in (("clip.flac", 1e-3), ("clip.ogg", 5e-2)):
        wav, rate = audio_dsp.read_audio(str(tmp_path / name), RATE)
        assert rate == RATE and wav.numel() == source.shape[0]
        assert float((wav - torch.from_numpy(source)).abs().max()) < tolerance
    doubled, rate = audio_dsp.read_audio(str(tmp_path / "clip.flac"), RATE * 2)
    assert rate == RATE * 2 and doubled.numel() == source.shape[0] * 2   # resampled


def test_read_audio_names_the_extra_when_soundfile_is_missing(tmp_path, monkeypatch):
    monkeypatch.setitem(__import__("sys").modules, "soundfile", None)
    with pytest.raises(ValueError, match=r"\[audio\]"):
        audio_dsp.read_audio(str(tmp_path / "clip.flac"), RATE)


# ---- cleaning the clips ----
def test_clean_clip_trims_the_silence_around_a_clip():
    padded = torch.cat([torch.zeros(RATE), _sine(1.0), torch.zeros(RATE)])
    trimmed = audio_dsp.clean_clip(padded, RATE, trim_silence_db=-40.0)
    # one second of tone plus the 20 ms margin on each side
    assert abs(trimmed.numel() - RATE - 2 * (RATE // 50)) <= 2 * (RATE // 100)
    assert float(trimmed.abs().max()) > 0.4
    untouched = audio_dsp.clean_clip(padded, RATE)          # 0.0 = no trimming
    assert untouched.numel() == padded.numel()
    assert audio_dsp.clean_clip(torch.zeros(0), RATE, -40.0).numel() == 0
    # a clip that is all silence is kept whole - there is nothing to trim towards
    assert audio_dsp.clean_clip(torch.zeros(1000), RATE, -40.0).numel() == 1000


def test_clean_clip_levels_the_loudness_without_clipping():
    quiet = audio_dsp.clean_clip(_sine(0.5, amplitude=0.05), RATE, loudness_dbfs=-20.0)
    rms = float(quiet.pow(2).mean().sqrt())
    assert abs(rms - 10 ** (-20.0 / 20.0)) < 0.01
    loud = audio_dsp.clean_clip(_sine(0.5, amplitude=0.9), RATE, loudness_dbfs=-3.0)
    assert float(loud.abs().max()) <= 0.99 + 1e-6            # the peak cap wins
    unchanged = audio_dsp.clean_clip(_sine(0.5, amplitude=0.5), RATE)
    assert torch.allclose(unchanged, _sine(0.5, amplitude=0.5))
    silent = audio_dsp.clean_clip(torch.zeros(500), RATE, loudness_dbfs=-20.0)
    assert float(silent.abs().sum()) == 0.0                  # nothing to level


# ---- the batch augmentations ----
def _batch():
    mel = torch.randn(2, 30, 32)
    return {"mel": mel.clone(), "mel_len": torch.tensor([30, 20]),
            "prosody": torch.zeros(2, 2)}, mel


def test_the_augmentations_are_off_until_they_are_asked_for():
    batch, mel = _batch()
    _augment_mel_batch(batch, dict(sample_rate=RATE), random.Random(0))
    assert torch.equal(batch["mel"], mel)                    # the early return
    assert torch.equal(batch["prosody"], torch.zeros(2, 2))


def test_gain_shifts_the_whole_clip_by_the_decibel_shift_of_the_power():
    batch, mel = _batch()
    cfg = dict(sample_rate=RATE, gain_prob=1.0, gain_db=6.0)
    _augment_mel_batch(batch, cfg, random.Random(1))
    delta = batch["mel"][:, :20] - mel[:, :20]
    limit = 6.0 * math.log(10.0) / 10.0
    assert float(delta.abs().max()) <= limit + 1e-6
    for clip in delta:                                  # one constant shift per clip
        assert float(clip.std()) < 1e-5
    assert torch.equal(batch["mel"][1, 20:], mel[1, 20:])    # padding stays zero


def test_the_pitch_shift_moves_the_bands_and_corrects_the_prosody():
    batch, mel = _batch()
    cfg = dict(sample_rate=RATE, pitch_aug_prob=1.0, pitch_aug_bins=4,
               fmin=0.0, fmax=0.0)
    _augment_mel_batch(batch, cfg, random.Random(2))
    assert not torch.allclose(batch["mel"], mel)
    assert batch["prosody"][:, 0].abs().sum() > 0            # the pitch target moved
    assert torch.equal(batch["prosody"][:, 1], torch.zeros(2))   # energy untouched
    # a downward shift lowers the target pitch
    down = {"mel": mel.clone(), "mel_len": torch.tensor([30, 20]),
            "prosody": torch.zeros(2, 2)}

    class Fixed:
        def random(self):
            return 0.0                    # inside every probability

        def randint(self, a, b):
            return -3                     # the shift, downward

    _augment_mel_batch(down, cfg, Fixed())
    assert float(down["prosody"][0, 0]) < 0


def test_spec_augment_masks_frames_and_bands_with_the_mean():
    batch, mel = _batch()
    cfg = dict(sample_rate=RATE, specaug_prob=1.0, specaug_masks=2,
               specaug_time=5, specaug_freq=3)
    _augment_mel_batch(batch, cfg, random.Random(3))
    changed = (batch["mel"] - mel).abs().sum(dim=2) > 0
    assert bool(changed.any()) and not bool(changed.all())
    assert torch.equal(batch["mel"][1, 20:], mel[1, 20:])    # padding untouched


def test_the_band_axis_says_what_a_shift_is_worth():
    axis = _mel_band_hz(22050, 80, 0.0, 11025.0)
    assert len(axis) == 80 and axis[0] == pytest.approx(0.0, abs=1.0)
    assert axis[-1] == pytest.approx(11025.0, rel=0.01)
    assert all(a < b for a, b in zip(axis, axis[1:], strict=False))


# ---- the dataset, the cache and a run ----
def test_the_cache_key_covers_the_cleaning_settings(folder, tmp_path, monkeypatch):
    monkeypatch.setenv("AURALITE_HOME", str(tmp_path / "home"))
    pairs = scan_audio_folder(folder)
    vocab = CharVocab.build([t for _, t in pairs])
    plain = AudioClipDataset(pairs, vocab, dict(TINY, cache_max_clips=100))
    cleaned = AudioClipDataset(pairs, vocab, dict(TINY, cache_max_clips=100,
                                                  trim_silence_db=-40.0))
    assert plain.cache_hits == 0 and cleaned.cache_hits == 0   # different content, no hit
    again = AudioClipDataset(pairs, vocab, dict(TINY, cache_max_clips=100,
                                                trim_silence_db=-40.0))
    assert again.cache_hits == len(pairs)


def test_a_folder_may_hold_more_than_wav(folder, tmp_path):
    soundfile = require("soundfile")     # skipped on the [test] legs, real in optional-deps
    soundfile.write(str(tmp_path) + "/clips/extra.flac",
                    _sine(0.5, 330.0).numpy().astype(np.float32), RATE)
    with open(str(tmp_path) + "/clips/metadata.csv", "a", encoding="utf-8") as f:
        f.write("extra|a flac clip\n")
    paths = [p for p, _ in scan_audio_folder(folder)]
    assert any(p.endswith("extra.flac") for p in paths)
    engine = AudioTTSEngine()
    engine.train(folder, dict(TINY, trim_silence_db=-40.0, loudness_dbfs=-20.0,
                              gain_prob=1.0, pitch_aug_prob=1.0, specaug_prob=1.0))
    assert engine.last_train_summary["clips"] == 5
    assert math.isfinite(engine.last_train_summary["final_loss"])
    assert engine.generate("hi", iterations=2).numel() > 0


def test_the_new_settings_are_validated():
    for bad in ({"trim_silence_db": 5.0}, {"trim_silence_db": -200.0},
                {"loudness_dbfs": 3.0}, {"loudness_dbfs": -100.0},
                {"gain_prob": 1.5}, {"gain_db": -1.0}, {"gain_db": 30.0},
                {"pitch_aug_prob": 2.0}, {"pitch_aug_bins": -1},
                {"specaug_prob": -0.1}, {"specaug_time": -1},
                {"specaug_freq": -1}, {"specaug_masks": -1}):
        errors = validate_audio_params({**AudioTTSEngine.DEFAULTS, **bad})
        assert errors, bad
    assert validate_audio_params({**AudioTTSEngine.DEFAULTS, "trim_silence_db": -40.0,
                                  "loudness_dbfs": -20.0, "gain_prob": 0.5,
                                  "pitch_aug_prob": 0.5, "specaug_prob": 0.5}) == []


def test_the_cli_takes_the_new_settings(folder, tmp_path, capsys):
    from auralite import cli
    model = str(tmp_path / "voice.pt")
    params = ('{"epochs": 1, "max_seconds": 1.0, "n_fft": 256, "hop": 64, "n_mels": 32,'
              ' "d_model": 32, "n_layers": 1, "n_heads": 2, "batch_size": 4,'
              ' "sample_rate": 8000, "griffin_iters": 2, "trim_silence_db": -40.0,'
              ' "loudness_dbfs": -20.0, "gain_prob": 0.5, "specaug_prob": 0.5}')
    assert cli.main(["audio-train", "--audio", folder, "--model", model,
                     "--params", params]) == 0
    out = capsys.readouterr().out
    assert "saved:" in out and (tmp_path / "voice.pt").stat().st_size > 0
