"""CLI tests for audio-train, audio-generate and audio-eval (from-scratch text-to-speech)."""
import json
import math
import wave

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

from tests._integration import require  # noqa: E402
from auralite import audio_dsp  # noqa: E402

RATE = 8000
TINY = dict(n_fft=256, hop=64, n_mels=32, d_model=32, n_layers=1, n_heads=2, batch_size=4,
            max_seconds=1.0, progress_every_seconds=0.0)
TEXTS = ["hello", "world", "good day", "speech", "audio test", "one two", "three", "four five"]


def _folder(tmp_path):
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


def _params(tmp_path):
    path = tmp_path / "p.json"
    path.write_text(json.dumps(TINY), encoding="utf-8")
    return path


def _train(main, tmp_path, model, *extra):
    return main(["audio-train", "--audio", str(_folder(tmp_path)), "--params",
                 str(_params(tmp_path)), "--sample-rate", str(RATE), "--epochs", "1",
                 "--val-split", "0", "--model", str(model), "--quiet", *extra])


def test_cli_audio_train_generate_and_eval(tmp_path, capsys):
    from auralite.cli import main

    model = tmp_path / "tts.pt"
    sample = tmp_path / "after.wav"
    rc = _train(main, tmp_path, model, "--sample", str(sample), "--sample-text", "hello")
    out = capsys.readouterr().out
    assert rc == 0 and model.exists() and "saved:" in out and "1 epochs" in out
    assert sample.exists() and "sample:" in out

    speech = tmp_path / "speech.wav"
    rc = main(["audio-generate", "--model", str(model), "--text", "hello world", "--out",
               str(speech), "--speed", "1.5", "--iterations", "2", "--quiet"])
    assert rc == 0 and "saved:" in capsys.readouterr().out
    _, rate = audio_dsp.read_wav(str(speech))
    assert rate == RATE

    rc = main(["audio-eval", "--model", str(model), "--audio", str(tmp_path / "clips"),
               "--max-clips", "4", "--quiet"])
    out = capsys.readouterr().out
    assert rc == 0 and "mel L1:" in out and "length error:" in out

    rc = main(["audio-eval", "--model", str(model), "--audio", str(tmp_path / "clips"),
               "--max-clips", "4", "--json", "--quiet"])
    result = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert rc == 0 and result["model"] == str(model) and math.isfinite(result["mel_l1"])
    assert result["clips"] == 4


def test_cli_audio_safetensors_and_resume(tmp_path, capsys):
    from auralite.cli import main

    require("safetensors")            # skipped on the [test] legs, real in optional-deps
    model = tmp_path / "tts.safetensors"
    assert _train(main, tmp_path, model) == 0
    assert model.exists()
    capsys.readouterr()
    again = tmp_path / "more.pt"
    assert main(["audio-train", "--audio", str(tmp_path / "clips"), "--params",
                 str(_params(tmp_path)), "--epochs", "1", "--val-split", "0", "--resume",
                 str(model), "--model", str(again), "--quiet"]) == 0
    assert again.exists()
    out = tmp_path / "s.wav"
    assert main(["audio-generate", "--model", str(model), "--text", "hello", "--out",
                 str(out), "--iterations", "2", "--quiet"]) == 0
    assert out.exists()


def test_cli_audio_train_rejects_bad_input(tmp_path, capsys):
    from auralite.cli import main

    folder = _folder(tmp_path)
    typo = tmp_path / "typo.json"
    typo.write_text(json.dumps({"epoch": 3}), encoding="utf-8")
    assert main(["audio-train", "--audio", str(folder), "--params", str(typo)]) == 2
    assert "did you mean 'epochs'" in capsys.readouterr().err
    assert main(["audio-train", "--audio", str(folder), "--preset", "huge"]) == 2
    assert "unknown --preset" in capsys.readouterr().err
    assert main(["audio-train", "--audio", str(folder), "--sample-rate", "12345"]) == 2
    assert "invalid audio training parameters" in capsys.readouterr().err
    assert main(["audio-train", "--audio", str(tmp_path / "nope")]) == 2
    assert "audio folder not found" in capsys.readouterr().err
    empty = tmp_path / "empty"
    empty.mkdir()
    assert main(["audio-train", "--audio", str(empty)]) == 2
    assert "no WAV clips" in capsys.readouterr().err


def test_cli_audio_generate_and_eval_errors(tmp_path, capsys):
    from auralite.cli import main

    missing = tmp_path / "nope.pt"
    assert main(["audio-generate", "--model", str(missing), "--text", "hi"]) == 2
    assert "checkpoint not found" in capsys.readouterr().err
    folder = _folder(tmp_path)
    assert main(["audio-eval", "--model", str(missing), "--audio", str(folder)]) == 2
    assert "checkpoint not found" in capsys.readouterr().err

    model = tmp_path / "tts.pt"
    assert _train(main, tmp_path, model) == 0
    capsys.readouterr()
    assert main(["audio-generate", "--model", str(model), "--text", "   ", "--out",
                 str(tmp_path / "x.wav"), "--quiet"]) == 2
    assert "error:" in capsys.readouterr().err
    empty = tmp_path / "empty"
    empty.mkdir()
    assert main(["audio-eval", "--model", str(model), "--audio", str(empty)]) == 2
    assert "no WAV clips" in capsys.readouterr().err
