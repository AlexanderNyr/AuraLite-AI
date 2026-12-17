"""2.30.0: a voice for every speaker, and a few clips to adapt it - multi-speaker
checkpoints and LoRA adapters.

A two-voice folder through the real trainer: the sub-folders name the speakers, the
checkpoint remembers them, and a small adapter learns one voice's new style over a
frozen base - saved alone, loaded onto the base, or merged into it.
"""
import math
import os
import wave

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

from auralite import cli  # noqa: E402
from auralite.audio_engine import (  # noqa: E402
    DEFAULT_SPEAKER, AudioTTSEngine, scan_audio_folder, scan_audio_folder_ex)

RATE = 8000
TINY = dict(sample_rate=RATE, n_fft=256, hop=64, n_mels=32, d_model=32, n_layers=1,
            n_heads=2, epochs=1, batch_size=4, max_seconds=1.0, progress_every_seconds=0.0,
            griffin_iters=2)


def _voice_folder(root, who, freq, clips=3):
    folder = root / who
    folder.mkdir(parents=True, exist_ok=True)
    for i in range(clips):
        t = np.arange(int(RATE * 0.5)) / RATE
        data = (np.sin(2 * math.pi * (freq + 10 * i) * t) * 12000).astype("<i2")
        with wave.open(str(folder / f"c{i}.wav"), "wb") as f:
            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(RATE)
            f.writeframes(data.tobytes())
        (folder / f"c{i}.txt").write_text(f"clip {i} of {who}", encoding="utf-8")


@pytest.fixture()
def two_voices(tmp_path):
    root = tmp_path / "clips"
    _voice_folder(root, "alice", 200.0)
    _voice_folder(root, "bob", 320.0)
    return str(root)


@pytest.fixture()
def trained(two_voices):
    engine = AudioTTSEngine()
    engine.train(two_voices, dict(TINY))
    return engine


# ---- the folder names the speakers ----
def test_the_sub_folders_name_the_speakers(two_voices, tmp_path):
    triples = scan_audio_folder_ex(two_voices)
    assert len(triples) == 6
    assert sorted({s for _, _, s in triples}) == ["alice", "bob"]
    assert all(len(p) == 2 for p in scan_audio_folder(two_voices))
    # a clip in the root is the default speaker
    root = tmp_path / "plain"
    root.mkdir()
    t = np.arange(int(RATE * 0.3)) / RATE
    data = (np.sin(2 * math.pi * 220 * t) * 12000).astype("<i2")
    with wave.open(str(root / "x.wav"), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(RATE)
        f.writeframes(data.tobytes())
    (root / "x.txt").write_text("hello")
    assert scan_audio_folder_ex(str(root)) == [(os.path.join(str(root), "x.wav"),
                                                "hello", DEFAULT_SPEAKER)]


def test_a_checkpoint_remembers_its_voices(trained):
    assert trained.describe()["speakers"] == ["alice", "bob"]
    alice = trained.generate("clip zero", speaker="alice", iterations=2)
    bob = trained.generate("clip zero", speaker="bob", iterations=2)
    assert alice.numel() > 0 and bob.numel() > 0
    first = trained.generate("clip zero", speaker="alice", iterations=2)
    assert torch.equal(alice, first)                     # the same voice, again
    with pytest.raises(ValueError, match="unknown speaker"):
        trained.generate("hi", speaker="carol")
    assert trained.generate("hi", iterations=2).numel() > 0   # the first voice, no name


def test_the_voices_travel_through_the_checkpoint(trained, tmp_path):
    path = str(tmp_path / "multi.pt")
    trained.save_model(path)
    again = AudioTTSEngine()
    again.load_model(path)
    assert again.describe()["speakers"] == ["alice", "bob"]
    assert again.generate("hi", speaker="bob", iterations=2).numel() > 0


def test_one_speaker_says_so_and_a_filter_keeps_one_voice_of_many(two_voices, tmp_path):
    solo = AudioTTSEngine()
    solo.train(two_voices, dict(TINY, speakers=["alice"]))
    assert solo.describe()["speakers"] == ["alice"]
    assert solo.last_train_summary["clips"] == 3
    assert solo.generate("hi", speaker="alice", iterations=2).numel() > 0
    with pytest.raises(ValueError, match="no clips for speakers"):
        solo.train(two_voices, dict(TINY, speakers=["nobody"]))
    # a checkpoint without a speaker list (the files of 2.29) speaks alone and
    # says so when a name is asked for
    engine = AudioTTSEngine()
    engine.train(two_voices, dict(TINY))
    path = str(tmp_path / "old.pt")
    engine.save_model(path)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    payload["model_state"] = {k: v for k, v in payload["model_state"].items()
                              if not k.startswith("speaker_embed.")}
    payload["ema_state"] = None
    payload["config"].pop("speakers", None)
    torch.save(payload, path)
    old = AudioTTSEngine()
    old.load_model(path)
    assert old.describe()["speakers"] == []
    assert old.generate("hi", iterations=2).numel() > 0
    with pytest.raises(ValueError, match="one speaker"):
        old.generate("hi", speaker="alice")


# ---- LoRA: a few clips over a frozen base ----
def test_an_adapter_is_small_and_trains_over_the_frozen_voice(two_voices):
    engine = AudioTTSEngine()
    engine.train(two_voices, dict(TINY))
    total = sum(p.numel() for p in engine.model.parameters())
    adapted = engine.enable_lora(4)
    assert adapted == 7                                  # 2x2 attn out + 2x2 ffn + head
    trainable = sum(p.numel() for p in engine.model.parameters() if p.requires_grad)
    assert 0 < trainable < total / 2
    engine.train(two_voices, dict(TINY, epochs=1, continue_training=True))
    assert engine.describe()["lora"] == 4
    assert engine.generate("hi", iterations=2).numel() > 0


def test_an_adapter_travels_alone_and_fits_its_base(two_voices, tmp_path):
    engine = AudioTTSEngine()
    engine.train(two_voices, dict(TINY))
    engine.save_model(str(tmp_path / "base.pt"))
    engine.enable_lora(4)
    engine.train(two_voices, dict(TINY, epochs=1, continue_training=True))
    adapter = str(tmp_path / "adapter.pt")
    engine.save_adapter(adapter)
    assert os.path.getsize(adapter) < 200_000
    # the adapter onto a fresh copy of its base
    base = AudioTTSEngine()
    base.load_model(str(tmp_path / "base.pt"))
    config = base.load_adapter(adapter)
    assert config["rank"] == 4 and base.describe()["lora"] == 4
    assert base.generate("hi", speaker="bob", iterations=2).numel() > 0
    # a LoRA checkpoint keeps its adapters
    engine.save_model(str(tmp_path / "lora.pt"))
    loaded = AudioTTSEngine()
    loaded.load_model(str(tmp_path / "lora.pt"))
    assert loaded.describe()["lora"] == 4


def test_a_merged_adapter_is_a_plain_voice_again(two_voices, tmp_path):
    engine = AudioTTSEngine()
    engine.train(two_voices, dict(TINY))                  # use_ema stays on
    engine.enable_lora(4)
    engine.train(two_voices, dict(TINY, epochs=1, continue_training=True))
    assert engine.merge_lora() == 7
    assert engine.describe()["lora"] == 0
    engine.save_model(str(tmp_path / "merged.pt"))
    plain = AudioTTSEngine()
    plain.load_model(str(tmp_path / "merged.pt"))
    assert plain.describe()["lora"] == 0
    assert plain.generate("hi", iterations=2).numel() > 0


def test_the_adapter_paths_say_what_is_missing(two_voices, tmp_path):
    engine = AudioTTSEngine()
    engine.train(two_voices, dict(TINY))
    with pytest.raises(RuntimeError, match="No LoRA adapters"):
        engine.save_adapter(str(tmp_path / "x.pt"))
    with pytest.raises(RuntimeError, match="No LoRA adapters"):
        engine.merge_lora()
    assert engine.enable_lora(4) > 0
    with pytest.raises(RuntimeError, match="already enabled"):
        engine.enable_lora(4)
    with pytest.raises(ValueError, match="unknown LoRA targets"):
        engine.model.enable_lora(4, ("bogus",))
    broken = tmp_path / "broken.pt"
    broken.write_bytes(b"not an adapter")
    with pytest.raises(ValueError, match="Refusing to load"):
        engine.load_adapter(str(broken))
    foreign = tmp_path / "foreign.pt"
    torch.save({"format": "something-else"}, str(foreign))
    with pytest.raises(ValueError, match="Not an AuraLite audio LoRA adapter"):
        engine.load_adapter(str(foreign))
    with pytest.raises(RuntimeError, match="No model in memory"):
        AudioTTSEngine().load_adapter(str(broken))
    with pytest.raises(RuntimeError, match="No model in memory"):
        AudioTTSEngine().enable_lora(4)
    with pytest.raises(RuntimeError, match="No model in memory"):
        AudioTTSEngine().merge_lora()


def test_the_adapter_fits_only_its_own_voice_and_layers(two_voices, tmp_path):
    engine = AudioTTSEngine()
    engine.train(two_voices, dict(TINY))
    engine.enable_lora(4)
    engine.train(two_voices, dict(TINY, epochs=1, continue_training=True))
    assert "in_features=" in repr(engine.model.encoder.layers[0].linear1)   # LoRALinear
    adapter = str(tmp_path / "a.pt")
    engine.save_adapter(adapter)
    # another vocabulary does not take the adapter
    other_root = tmp_path / "others"
    _voice_folder(other_root, "carol", 250.0)
    for text_file in other_root.rglob("*.txt"):
        text_file.write_text("zzz qqq xxx", encoding="utf-8")
    stranger = AudioTTSEngine()
    stranger.train(str(other_root), dict(TINY))
    with pytest.raises(ValueError, match="another vocabulary"):
        stranger.load_adapter(adapter)
    # the adapter's own layers must be the layers of the model it lands on
    base = AudioTTSEngine()
    base.train(two_voices, dict(TINY))
    base.enable_lora(4, ("attn",))
    with pytest.raises(ValueError, match="does not fit"):
        base.load_adapter(adapter)


def test_a_checkpoint_with_voices_but_no_names_gets_them_back(two_voices, tmp_path):
    engine = AudioTTSEngine()
    engine.train(two_voices, dict(TINY))
    path = str(tmp_path / "unnamed.pt")
    engine.save_model(path)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    payload["config"].pop("speakers", None)
    torch.save(payload, path)
    again = AudioTTSEngine()
    again.load_model(path)
    assert again.describe()["speakers"] == ["speaker-0", "speaker-1"]
    assert again.generate("hi", speaker="speaker-1", iterations=2).numel() > 0


# ---- the CLI ----
def test_the_cli_takes_the_voices_and_the_adapters(two_voices, tmp_path, capsys):
    model = str(tmp_path / "voice.pt")
    params = ('{"epochs": 1, "max_seconds": 1.0, "n_fft": 256, "hop": 64, "n_mels": 32,'
              ' "d_model": 32, "n_layers": 1, "n_heads": 2, "batch_size": 4,'
              ' "sample_rate": 8000, "griffin_iters": 2}')
    assert cli.main(["audio-train", "--audio", two_voices, "--model", model,
                     "--speakers", "alice", "--params", params]) == 0
    capsys.readouterr()
    assert cli.main(["audio-info", "--model", model]) == 0
    assert "speakers: alice" in capsys.readouterr().out
    adapter = str(tmp_path / "adapter.pt")
    assert cli.main(["audio-train", "--audio", two_voices, "--model", model,
                     "--resume", model, "--lora", "4", "--save-adapter", adapter,
                     "--params", params]) == 0
    capsys.readouterr()
    assert cli.main(["audio-info", "--model", model]) == 0
    assert "lora: rank 4" in capsys.readouterr().out
    wav = str(tmp_path / "hi.wav")
    assert cli.main(["audio-generate", "--model", model, "--text", "hello",
                     "--out", wav, "--speaker", "alice", "--iterations", "2"]) == 0
    assert (tmp_path / "hi.wav").stat().st_size > 44
    # --adapter speaks through an adapter; --adapter with --lora is refused
    out2 = str(tmp_path / "hi2.wav")
    assert cli.main(["audio-generate", "--model", model, "--text", "hello",
                     "--out", out2, "--adapter", adapter, "--iterations", "2"]) == 0
    assert cli.main(["audio-train", "--audio", two_voices, "--model", model,
                     "--resume", model, "--lora", "4", "--adapter", adapter]) == 2
    assert "choose one" in capsys.readouterr().err
