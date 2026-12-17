"""2.30.0: a voice checkpoint exports as .pt2 - the mel model and its vocoder.

Real exports through torch.export: the program runs at other batch sizes and other
lengths than its example, the metadata travels inside the file, and the CLI routes
a voice checkpoint to the audio exporter.
"""
import math
import os
import wave

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

from auralite import cli  # noqa: E402
from auralite.audio_engine import (  # noqa: E402
    AudioTTSEngine, is_audio_checkpoint, load_audio_pt2)
from tests._integration import require  # noqa: E402

RATE = 8000
TINY = dict(sample_rate=RATE, n_fft=256, hop=64, n_mels=32, d_model=32, n_layers=1,
            n_heads=2, epochs=1, batch_size=4, max_seconds=1.0, progress_every_seconds=0.0,
            griffin_iters=2)
NEURAL = dict(vocoder="neural", vocoder_epochs=1, vocoder_channels=16)


@pytest.fixture(scope="module")
def voices(tmp_path_factory):
    root = tmp_path_factory.mktemp("export")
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
    plain, voiced = AudioTTSEngine(), AudioTTSEngine()
    plain.train(str(clips), dict(TINY))
    voiced.train(str(clips), dict(TINY, **NEURAL))
    plain_path, voiced_path = str(root / "voice.pt"), str(root / "neural.pt")
    plain.save_model(plain_path)
    voiced.save_model(voiced_path)
    return plain, plain_path, voiced, voiced_path


class TestExportPt2:
    def test_the_mel_model_runs_at_other_shapes(self, voices, tmp_path):
        plain, _, _, _ = voices
        out = str(tmp_path / "voice.pt2")
        info = plain.export_pt2(out)
        assert os.path.isfile(out) and info["vocoder"] is None
        module, meta = load_audio_pt2(out)
        assert meta["format"] == "auralite-audio-pt2"
        assert meta["max_frames"] == info["max_frames"] and meta["chars"]
        assert meta["config"]["sample_rate"] == RATE and meta["vocab_size"] > 4
        for batch, length in ((1, 12), (3, 5), (2, 8)):
            mel = module(torch.randint(4, meta["vocab_size"], (batch, length)))
            assert mel.shape == (batch, info["max_frames"], 32)
            assert bool(torch.isfinite(mel).all())

    def test_the_vocoder_travels_beside_it(self, voices, tmp_path):
        _, _, voiced, _ = voices
        out = str(tmp_path / "neural.pt2")
        info = voiced.export_pt2(out)
        assert info["vocoder"] and os.path.isfile(info["vocoder"])
        module, meta = load_audio_pt2(out)
        assert meta["vocoder"] == os.path.basename(info["vocoder"])
        vocoder, vmeta = load_audio_pt2(info["vocoder"])
        assert vmeta["format"] == "auralite-audio-vocoder-pt2" and vmeta["hop"] == 64
        wav = vocoder(torch.randn(2, 32, 13))
        assert wav.shape == (2, 13 * 64) and float(wav.abs().max()) <= 1.0

    def test_a_static_export_is_allowed(self, voices, tmp_path):
        plain, _, _, _ = voices
        out = str(tmp_path / "static.pt2")
        plain.export_pt2(out, dynamic=False, max_frames=20)
        module, meta = load_audio_pt2(out)
        assert meta["max_frames"] == 20
        assert module(torch.randint(4, meta["vocab_size"], (1, 8))).shape == (1, 20, 32)

    def test_export_says_what_it_needs(self, monkeypatch, tmp_path):
        with pytest.raises(RuntimeError, match="no model in memory"):
            AudioTTSEngine().export_pt2(str(tmp_path / "x.pt2"))
        monkeypatch.delattr(torch, "export", raising=False)
        with pytest.raises(RuntimeError, match="needs torch.export"):
            AudioTTSEngine().export_pt2(str(tmp_path / "x.pt2"))


class TestRouting:
    def test_a_voice_checkpoint_is_recognized(self, voices, tmp_path):
        _, plain_path, _, neural_path = voices
        assert is_audio_checkpoint(plain_path) is True
        assert is_audio_checkpoint(neural_path) is True
        assert is_audio_checkpoint(str(tmp_path / "missing.pt")) is False
        broken = tmp_path / "broken.pt"
        broken.write_bytes(b"not a checkpoint")
        assert is_audio_checkpoint(str(broken)) is False
        # a text checkpoint is not a voice one (a tiny real model, trained fast)
        from auralite import AuraLiteEngine
        text = AuraLiteEngine()
        text.train("the quick brown fox jumps over the lazy dog. " * 30,
                   {"epochs": 1, "d_model": 16, "n_heads": 2, "n_layers": 1, "d_ff": 32,
                    "seq_length": 16, "batch_size": 2, "bpe_vocab_size": 32,
                    "progress_every_seconds": 999})
        text_path = str(tmp_path / "text.pt")
        text.save_model(text_path)
        assert is_audio_checkpoint(text_path) is False

    def test_a_safetensors_voice_is_recognized(self, voices, tmp_path):
        require("safetensors")     # skipped on the [test] legs, real in optional-deps
        _, _, voiced, _ = voices
        path = str(tmp_path / "voice.safetensors")
        voiced.save_model(path)
        assert is_audio_checkpoint(path) is True

    def test_the_metadata_round_trips_inside_the_file(self, voices, tmp_path):
        from auralite.export import PT2_METADATA_FILE
        plain, _, _, _ = voices
        out = str(tmp_path / "meta.pt2")
        plain.export_pt2(out)
        program = torch.export.load(out)
        again = str(tmp_path / "copy.pt2")
        torch.export.save(program, again,
                          extra_files={PT2_METADATA_FILE: '{"format": "x"}'})
        module, meta = load_audio_pt2(again)
        assert meta["format"] == "x" and module is not None

    def test_the_cli_exports_a_voice_checkpoint(self, voices, tmp_path, capsys):
        _, plain_path, _, neural_path = voices
        out = str(tmp_path / "cli.pt2")
        assert cli.main(["export", "--model", plain_path, "--format", "pt2",
                         "--out", out]) == 0
        assert os.path.isfile(out)
        assert "exported:" in capsys.readouterr().out
        out2 = str(tmp_path / "cli-neural.pt2")
        assert cli.main(["export", "--model", neural_path, "--format", "pt2",
                         "--out", out2]) == 0
        assert os.path.isfile(out2) and os.path.isfile(str(tmp_path / "cli-neural.vocoder.pt2"))

    def test_other_formats_say_what_a_voice_exports_to(self, voices, tmp_path, capsys):
        _, plain_path, _, _ = voices
        assert cli.main(["export", "--model", plain_path, "--format", "onnx",
                         "--out", str(tmp_path / "x.onnx")]) == 2
        assert ".pt2 only" in capsys.readouterr().err
