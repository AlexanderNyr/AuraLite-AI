"""2.30.0: what the ear measures - the pitch metrics, comparing voices, streaming.

The F0 numbers are measured on sine waves and chirps (where the answer is known), the
comparison runs two real checkpoints over one folder, and the streaming pieces add up
to the clip `generate` writes.
"""
import math
import os
import wave

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

from auralite import cli  # noqa: E402
from auralite import audio_dsp  # noqa: E402
from auralite.audio_engine import (  # noqa: E402
    AudioTTSEngine, compare_voices, format_voice_comparison)

RATE = 8000
TINY = dict(sample_rate=RATE, n_fft=256, hop=64, n_mels=32, d_model=32, n_layers=1,
            n_heads=2, epochs=1, batch_size=4, max_seconds=1.0, progress_every_seconds=0.0,
            griffin_iters=2)


def _sine(freq, seconds=1.5, rate=RATE, amplitude=0.5):
    t = torch.arange(int(rate * seconds)) / rate
    return torch.sin(2 * math.pi * freq * t) * amplitude


def _chirp(f0, f1, seconds=1.5, rate=RATE):
    t = torch.arange(int(rate * seconds)) / rate
    phase = 2 * math.pi * (f0 * t + (f1 - f0) * t * t / (2 * seconds))
    return torch.sin(phase) * 0.5


@pytest.fixture(scope="module")
def voices(tmp_path_factory):
    root = tmp_path_factory.mktemp("metrics")
    clips = root / "clips"
    clips.mkdir()
    lines = []
    for i, text in enumerate(["hello", "world", "good day", "speech test"]):
        t = np.arange(int(RATE * 0.5)) / RATE
        data = (np.sin(2 * math.pi * (200 + 30 * i) * t) * 12000).astype("<i2")
        with wave.open(str(clips / f"c{i}.wav"), "wb") as f:
            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(RATE)
            f.writeframes(data.tobytes())
        lines.append(f"c{i}|{text}")
    (clips / "metadata.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    first, second = AudioTTSEngine(), AudioTTSEngine()
    first.train(str(clips), dict(TINY))
    second.train(str(clips), dict(TINY, seed=1))
    path_a, path_b = str(root / "a.pt"), str(root / "b.pt")
    first.save_model(path_a)
    second.save_model(path_b)
    return first, path_a, second, path_b, str(clips)


# ---- the pitch numbers ----
def test_the_pitch_error_is_semitones():
    same = audio_dsp.f0_metrics(_sine(220.0), _sine(220.0), RATE, 1024, 256)
    assert same["f0_rmse_semitones"] < 0.1 and same["vuv_error"] == 0.0
    assert same.get("f0_corr", 1.0) > 0.9                 # a flat contour may have no corr
    octave = audio_dsp.f0_metrics(_sine(440.0), _sine(220.0), RATE, 1024, 256)
    assert 11.5 < octave["f0_rmse_semitones"] < 12.5          # one octave is 12 st
    assert octave["vuv_error"] == 0.0                          # both voiced throughout


def test_the_voiced_decision_is_measured_too():
    vs_noise = audio_dsp.f0_metrics(torch.randn(RATE) * 0.3, _sine(220.0), RATE, 1024, 256)
    assert vs_noise["vuv_error"] > 0.5                         # noise is unvoiced
    silent = audio_dsp.f0_metrics(torch.zeros(2048), torch.zeros(2048), RATE, 1024, 256)
    assert silent == {"f0_rmse_semitones": 0.0, "vuv_error": 0.0, "f0_pairs": 0.0}


def test_the_contour_correlation_follows_the_pitch_track():
    rising = _chirp(150.0, 300.0)
    assert audio_dsp.f0_metrics(rising, rising.clone(), RATE, 1024, 256)["f0_corr"] > 0.99
    falling = _chirp(300.0, 150.0)
    assert audio_dsp.f0_metrics(falling, rising, RATE, 1024, 256)["f0_corr"] < -0.9


def test_the_quality_line_shows_the_pitch():
    from auralite.studio import audiogen
    text = audiogen.quality_text({"mel_l1": 0.5, "length_error": 0.1, "clips": 4,
                                  "audio_f0_rmse_semitones": 2.5,
                                  "audio_vuv_error": 0.12})
    assert "F0" in text and "2.5" in text and "V/UV" in text and "12%" in text
    plain = audiogen.quality_text({"mel_l1": 0.5, "length_error": 0.1, "clips": 4})
    assert "F0" not in plain


# ---- measuring a voice and comparing voices ----
def test_a_measurement_reports_the_pitch(voices, tmp_path):
    first, _, _, _, clips = voices
    result = first.evaluate(clips, max_clips=2, audio=True)
    assert "audio_f0_rmse_semitones" in result and "audio_vuv_error" in result
    assert math.isfinite(result["audio_f0_rmse_semitones"])
    assert 0.0 <= result["audio_vuv_error"] <= 1.0


def test_two_voices_speak_one_folder_side_by_side(voices, tmp_path):
    _, path_a, _, path_b, clips = voices
    result = compare_voices([path_a, path_b], clips, max_clips=2)
    rows = result["models"]
    assert len(rows) == 2 and rows[0]["model"].endswith("a.pt")
    assert rows[0]["mel_l1"] > 0 and "audio_f0_rmse_semitones" in rows[0]
    table = format_voice_comparison(result)
    assert "a.pt" in table and "b.pt" in table
    for column in ("mel L1", "LSD dB", "F0 st", "V/UV", "clips"):
        assert column in table
    with pytest.raises(ValueError, match="missing.pt"):
        compare_voices([str(tmp_path / "missing.pt")], clips, max_clips=1)


# ---- streaming ----
def test_the_stream_pieces_add_up_to_the_clip(voices):
    first, _, _, _, _ = voices
    pieces = list(first.generate_streaming("hello, world: good day.", iterations=2))
    assert len(pieces) >= 3                          # clauses and their silences
    joined = torch.cat(pieces)
    whole = first.generate("hello, world: good day.", iterations=2)
    assert joined.numel() == whole.numel()           # the same speech, levelled at the end
    assert first.last_generation["segments"] == 3 and first.last_generation["pauses"] > 0


def test_the_stream_validates_before_it_starts(voices):
    first, _, _, _, _ = voices
    with pytest.raises(ValueError):
        next(first.generate_streaming("   "))
    with pytest.raises(ValueError):
        next(first.generate_streaming("hi", pauses=-1))


# ---- the CLI ----
def test_the_cli_compares_and_streams(voices, tmp_path, capsys):
    _, path_a, _, path_b, clips = voices
    assert cli.main(["audio-compare", "--models", path_a, path_b, "--audio", clips,
                     "--max-clips", "2"]) == 0
    out = capsys.readouterr().out
    assert "a.pt" in out and "F0 st" in out
    assert cli.main(["audio-compare", "--models", path_a, "--audio", clips,
                     "--max-clips", "1", "--json"]) == 0
    parsed = __import__("json").loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert len(parsed["models"]) == 1 and "mel_l1" in parsed["models"][0]
    assert cli.main(["audio-compare", "--models", str(tmp_path / "no.pt"),
                     "--audio", clips]) == 2
    assert "checkpoint not found" in capsys.readouterr().err
    assert cli.main(["audio-compare", "--models", path_a,
                     "--audio", str(tmp_path / "no-folder")]) == 2
    # streaming writes the WAV piece by piece
    out_wav = str(tmp_path / "stream.wav")
    assert cli.main(["audio-generate", "--model", path_a, "--text",
                     "hello, world: good day.", "--out", out_wav, "--stream",
                     "--iterations", "2"]) == 0
    printed = capsys.readouterr().out
    assert "piece 1" in printed and "streamed" in printed
    with wave.open(out_wav, "rb") as handle:
        assert handle.getframerate() == RATE and handle.getnframes() > 0
    # and the measurement prints the pitch
    assert cli.main(["audio-eval", "--model", path_a, "--audio", clips,
                     "--max-clips", "1", "--audio-quality", "--iterations", "2"]) == 0
    assert "pitch: F0 error" in capsys.readouterr().out
