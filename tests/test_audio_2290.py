"""2.29.0: the text-to-speech improvements - conversion, long texts, cache, room, quality.

The engine is a from-scratch character model, so every check here is about a behaviour that
can be measured without a trained voice: the characters a transcript becomes, where a long
text is cut, whether a cached clip equals a decoded one, whether the loss weights and the
room change the numbers, what a checkpoint keeps, and what the CLI and the Studio tab show.
"""
import json
import math
import pathlib
import wave
from typing import TYPE_CHECKING

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

from auralite import audio_dsp  # noqa: E402
from tests._integration import require  # noqa: E402

if TYPE_CHECKING:                     # a type annotation only: nothing is imported at run time
    from auralite.audio_engine import AudioTTS

from auralite.audio_engine import (  # noqa: E402
    CHECKPOINT_VERSION, PHONE_STYLES, AudioClipDataset, AudioTTSEngine, CharVocab,
    _room_mel,
    normalize_text, scan_audio_folder, split_text,
)

RATE = 8000
TINY = dict(n_fft=256, hop=64, n_mels=32, d_model=32, n_layers=1, n_heads=2, batch_size=4,
            max_seconds=1.0, progress_every_seconds=0.0)
TEXTS = ["hello", "world", "good day", "speech", "audio test", "one two", "three", "four five"]


def _folder(tmp_path, texts=TEXTS, name="clips"):
    root = tmp_path / name
    root.mkdir(exist_ok=True)
    lines = []
    for i, text in enumerate(texts):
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


def _train(tmp_path, **overrides):
    """A one-epoch voice on the tiny folder; returns (engine, model path)."""
    params = dict(TINY, **overrides)
    folder = _folder(tmp_path)
    engine = AudioTTSEngine()
    engine.train(str(folder), params, progress_callback=None)
    model = tmp_path / "tts.pt"
    engine.save_model(str(model))
    return engine, model


def _trained(tmp_path, **overrides) -> tuple[AudioTTSEngine, "AudioTTS", CharVocab, "pathlib.Path"]:
    """`_train`, with the model and the vocabulary as values, not as Optional attributes.

    The engine keeps both as ``Optional`` (an engine may know nothing yet), so a test that
    reads ``engine.model`` gets ``AudioTTS | None`` and the type checker is right to say so.
    Here the two are asserted once, and the assertions are the ones a test wants anyway.
    """
    engine, model = _train(tmp_path, **overrides)
    assert engine.model is not None and engine.vocab is not None
    return engine, engine.model, engine.vocab, model


# --------------------------------------------------------------------------- the text form

def test_normalize_text_styles():
    assert normalize_text("Ärger   Welt!") == "ärger welt!"
    assert normalize_text("Ärger", "lower") == "ärger"
    # accents dropped: "Café" and "cafe" are one word for the vocabulary
    assert normalize_text("Café  NiÑo", "strip_accent") == "Cafe NiNo"   # case is kept
    assert normalize_text("Café  NiÑo", "lower_strip_accent") == "cafe nino"
    assert normalize_text("Café", "lower_strip_accent") == "cafe"
    # compatibility forms: full-width Latin and digits become ASCII
    assert normalize_text("ＡＢＣ１２３", "fold") == "ABC123"      # case is kept
    assert normalize_text("ＡＢＣ１２３", "lower_fold") == "abc123"
    assert normalize_text("ＡＢＣ", "lower") == "ａｂｃ"       # lower alone leaves them
    assert normalize_text("  a\t b\n c ") == "a b c"
    with pytest.raises(ValueError, match="phone_style"):
        normalize_text("x", "nonsense")


def test_phone_styles_tuple_is_the_accepted_set():
    assert set(PHONE_STYLES) == {"lower", "strip_accent", "fold", "lower_strip_accent",
                                 "lower_fold"}


def test_vocab_style_folds_the_characters():
    plain = CharVocab.build(["Café café CAFE"], style="lower")
    folded = CharVocab.build(["Café café CAFE"], style="lower_strip_accent")
    assert "é" in plain.chars and "é" not in folded.chars
    assert folded.style == "lower_strip_accent"
    # the same sentence in three spellings is one sequence under the folded style
    assert torch.equal(folded.encode("CAFÉ"), folded.encode("café"))
    assert torch.equal(folded.encode("CAFÉ"), folded.encode("cafe"))
    assert not torch.equal(plain.encode("CAFÉ"), plain.encode("cafe"))


def test_vocab_reports_the_characters_it_lacks():
    vocab = CharVocab.build(["hello world"], style="lower")
    assert vocab.unknown("hello") == {}
    unknown = vocab.unknown("hello xyz xyz")
    assert list(unknown) == ["x", "y", "z"] and unknown["x"] == 2
    assert vocab.unknown("HELLO") == {}                        # lower is applied first
    # the round trip through a checkpoint keeps the style
    again = CharVocab.from_checkpoint(vocab.chars, {"phone_style": vocab.style})
    assert again.style == "lower" and again.chars == vocab.chars


def test_vocab_size_can_be_capped():
    texts = ["aaaaabbbbcccdde"]
    full = CharVocab.build(texts, max_size=0)
    capped = CharVocab.build(texts, max_size=3)
    assert capped.chars == ["a", "b", "c"] and len(full) > len(capped)


# --------------------------------------------------------------------------- long texts

def test_split_text_keeps_the_words_in_order():
    text = ("First sentence here. Second one, with a comma; and a colon: then more words "
            "that keep going until the limit is reached. A last one?")
    pieces = split_text(text, max_seconds=1.0)
    assert len(pieces) > 1
    assert " ".join(pieces).replace("  ", " ") == text
    for piece in pieces[:-1]:
        assert len(piece) <= max(8, int(14.0))       # the limit plus the mark kept
    # a short text is one piece, and so is an empty one (which is no piece at all)
    assert split_text("hello", 10.0) == ["hello"]
    assert split_text("   ", 10.0) == []


def test_split_text_prefers_a_sentence_mark_over_a_comma():
    assert split_text("a" * 5 + ". " + "b" * 5 + ", " + "c" * 20, 1.0)[0].endswith(".")


def test_generate_speaks_a_long_text_in_pieces(tmp_path):
    engine, _ = _train(tmp_path)
    text = ("One sentence here. Another sentence follows it. And a third one; then a "
            "comma, and the rest of the text goes on for long enough to be cut.")
    # max_seconds=1.0 -> 14 characters a piece, so this is many pieces
    wav = engine.generate(text, max_seconds=1.0, iterations=2)
    assert engine.last_generation["pieces"] > 3
    assert wav.numel() > 0 and float(wav.abs().max()) <= 1.0
    # without the cap the whole text is one piece, as in 2.28
    engine.generate("hello world", max_seconds=100.0, iterations=2)
    assert engine.last_generation["pieces"] == 1


def test_speak_to_folder_writes_one_wav_per_text(tmp_path):
    engine, _ = _train(tmp_path)
    out = tmp_path / "many"
    written = engine.speak_to_folder(["one", "  ", "two three"], str(out), iterations=2)
    # Path.name, not a split on "/": the tests run on Windows, where the separator is "\\"
    assert [pathlib.Path(p).name for p in written] == ["0001.wav", "0002.wav"]
    rates = []
    for path in written:
        with wave.open(path) as handle:
            rates.append(handle.getframerate())
    assert rates == [int(engine.config["sample_rate"])] * 2


# --------------------------------------------------------------------------- the cache

def test_clip_cache_returns_the_same_clips(tmp_path, monkeypatch):
    monkeypatch.setenv("AURALITE_HOME", str(tmp_path / "home"))
    folder = _folder(tmp_path)
    pairs = scan_audio_folder(str(folder))
    vocab = CharVocab.build([t for _, t in pairs])
    cfg = dict(TINY, sample_rate=RATE, cache_max_clips=100)
    first = AudioClipDataset(pairs, vocab, cfg)
    second = AudioClipDataset(pairs, vocab, cfg)
    assert first.cache_hits == 0 and second.cache_hits == len(pairs)
    for (a_tokens, a_mel, a_pros, a_speaker), (b_tokens, b_mel, b_pros, b_speaker) in zip(
            first.items, second.items, strict=True):
        assert torch.equal(a_tokens, b_tokens) and torch.equal(a_mel, b_mel)
        assert torch.equal(a_pros, b_pros) and torch.equal(a_speaker, b_speaker)


def test_clip_cache_is_keyed_by_the_settings(tmp_path, monkeypatch):
    monkeypatch.setenv("AURALITE_HOME", str(tmp_path / "home"))
    pairs = scan_audio_folder(str(_folder(tmp_path)))
    vocab = CharVocab.build([t for _, t in pairs])
    base = dict(TINY, sample_rate=RATE, cache_max_clips=100)
    AudioClipDataset(pairs, vocab, base)
    # a different mel band count is a different clip: no hit, and different shapes
    other = AudioClipDataset(pairs, vocab, dict(base, n_mels=16))
    assert other.cache_hits == 0 and other.items[0][1].shape[-1] == 16


def test_clip_cache_forgets_a_changed_clip(tmp_path, monkeypatch):
    monkeypatch.setenv("AURALITE_HOME", str(tmp_path / "home"))
    folder = _folder(tmp_path)
    cfg = dict(TINY, sample_rate=RATE, cache_max_clips=100)
    pairs = scan_audio_folder(str(folder))
    vocab = CharVocab.build([t for _, t in pairs])
    AudioClipDataset(pairs, vocab, cfg)
    # a transcript that changed is a different training item, even at the same path
    pairs[0] = (pairs[0][0], pairs[0][1] + " again")
    again = AudioClipDataset(pairs, vocab, cfg)
    assert again.cache_hits == len(pairs) - 1


def test_train_reports_its_cache_hits(tmp_path, monkeypatch):
    monkeypatch.setenv("AURALITE_HOME", str(tmp_path / "home"))
    folder = _folder(tmp_path)                  # once: a rewritten clip is a different clip
    first = AudioTTSEngine()
    first.train(str(folder), dict(TINY, cache_max_clips=100))
    assert first.last_train_summary["cache_hits"] == 0        # the first run decodes
    second = AudioTTSEngine()
    second.train(str(folder), dict(TINY, cache_max_clips=100))
    assert second.last_train_summary["cache_hits"] == len(scan_audio_folder(str(folder)))


# --------------------------------------------------------------------------- the room

def test_room_smears_a_spectrogram_without_moving_its_scale():
    mel = torch.randn(60, 16) * 2.0 + 5.0
    out = _room_mel(mel, 0.2, 64, RATE)
    assert out.shape == mel.shape
    # a room blurs the frames in time; it does not change how loud the clip is overall
    assert not torch.allclose(out, mel, atol=1e-2)
    assert torch.allclose(out.mean(dim=0), mel.mean(dim=0), atol=0.5)
    # no room is no change
    assert torch.allclose(_room_mel(mel, 0.0, 64, RATE), mel, atol=1e-5)


def test_augmentation_changes_the_loss_of_a_run(tmp_path, monkeypatch):
    monkeypatch.setenv("AURALITE_HOME", str(tmp_path / "home"))
    plain, _ = _train(tmp_path, name="a")
    roomed_engine = AudioTTSEngine()
    roomed_engine.train(str(_folder(tmp_path)), dict(TINY, augment_prob=1.0, rt60_seconds=0.2))
    assert roomed_engine.last_train_summary["epochs_run"] == plain.last_train_summary["epochs_run"]
    assert roomed_engine.history and plain.history
    # the same weights, a different (reverberant) target: the losses cannot be identical
    assert roomed_engine.history[0]["loss"] != plain.history[0]["loss"]


# --------------------------------------------------------------------------- the loss

def test_loss_weights_are_settings(tmp_path):
    from auralite.audio_engine import collate_clips
    engine, net, vocab, _ = _trained(tmp_path)
    data = AudioClipDataset(scan_audio_folder(str(_folder(tmp_path))), vocab,
                            dict(engine.config))
    batch = collate_clips(data.items[:2])
    net.eval()
    with torch.no_grad():
        one = float(engine._loss(net, batch, torch.device("cpu"), 1.0, 0.1))
        two = float(engine._loss(net, batch, torch.device("cpu"), 2.0, 0.1))
        zero = float(engine._loss(net, batch, torch.device("cpu"), 0.0, 0.0))
    assert zero == 0.0 and two != one
    assert float(engine.mel_weight) == 1.0 and float(engine.len_weight) == 0.1


# --------------------------------------------------------------------------- checkpoints

def test_checkpoint_version_two_keeps_the_text_form_and_history(tmp_path):
    engine, _, _, model = _trained(tmp_path, phone_style="lower_strip_accent", max_phones=64)
    assert CHECKPOINT_VERSION == 3                   # 2.30: the vocoder travels in v3
    again = AudioTTSEngine()
    again.load_model(str(model))
    assert again.vocab is not None
    assert again.vocab.style == "lower_strip_accent"
    assert again.history and len(again.history) == engine.last_train_summary["epochs_run"]
    assert again.history[0]["epoch"] == 1
    info = again.describe()
    assert info["phone_style"] == "lower_strip_accent"
    assert info["parameters"] > 0 and info["vocabulary"] == len(again.vocab)
    assert info["chars_per_second"] and info["chars_per_second"] > 0


def test_a_version_one_checkpoint_still_loads(tmp_path):
    engine, _, _, model = _trained(tmp_path, sample_rate=RATE)
    payload = torch.load(str(model), map_location="cpu", weights_only=False)
    for key in ("vocab", "history", "summary", "checkpoint_version"):
        payload.pop(key, None)                       # what 2.28 wrote
    old = tmp_path / "old.pt"
    torch.save(payload, str(old))
    loaded = AudioTTSEngine()
    loaded.load_model(str(old))
    assert loaded.vocab is not None and loaded.vocab.style == "lower" and loaded.history == []
    assert loaded.config["sample_rate"] == RATE
    loaded.generate("hello", iterations=1)           # and it still speaks


def test_safetensors_checkpoint_keeps_the_text_form(tmp_path):
    require("safetensors")            # skipped on the [test] legs, real in optional-deps
    engine, _, _, _ = _trained(tmp_path, phone_style="lower_fold")
    path = tmp_path / "tts.safetensors"
    engine.save_model(str(path))
    again = AudioTTSEngine()
    again.load_model(str(path))
    assert again.vocab is not None and again.vocab.style == "lower_fold"


# --------------------------------------------------------------------------- evaluation

def test_evaluate_reports_audio_quality(tmp_path):
    engine, _ = _train(tmp_path)
    plain = engine.evaluate(str(_folder(tmp_path)), max_clips=3)
    assert "audio_lsd_db" not in plain
    measured = engine.evaluate(str(_folder(tmp_path)), max_clips=3, audio=True, iterations=2)
    for key in ("audio_lsd_db", "audio_snr_db", "audio_length_ratio", "audio_mel_l1"):
        assert key in measured and math.isfinite(measured[key])
    assert measured["audio_clips"] == 3.0


def test_audio_quality_numbers():
    tone = torch.sin(torch.arange(RATE) * 0.07)
    same = audio_dsp.audio_quality(tone, tone, RATE, 256, 64, 32)
    assert same["lsd_db"] == pytest.approx(0.0, abs=1e-6)
    assert same["snr_db"] == float("inf") and same["length_ratio"] == pytest.approx(1.0)
    half = audio_dsp.audio_quality(tone[:RATE // 2], tone, RATE, 256, 64, 32)
    assert half["length_ratio"] < 0.6
    quiet = audio_dsp.audio_quality(tone * 0.2, tone, RATE, 256, 64, 32)
    assert quiet["mel_l1"] > 0.0 and quiet["snr_db"] < same["snr_db"]


# --------------------------------------------------------------------------- CLI

def test_cli_audio_info_prints_what_the_model_is(tmp_path, capsys):
    from auralite.cli import main

    _, model = _train(tmp_path, phone_style="lower_fold")
    capsys.readouterr()
    assert main(["audio-info", "--model", str(model), "--quiet"]) == 0
    out = capsys.readouterr().out
    assert "parameters:" in out and "lower_fold" in out and "characters per second" in out
    assert main(["audio-info", "--model", str(model), "--json", "--quiet"]) == 0
    info = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert info["phone_style"] == "lower_fold" and info["parameters"] > 0
    assert main(["audio-info", "--model", str(tmp_path / "nope.pt")]) == 2
    assert "checkpoint not found" in capsys.readouterr().err


def test_cli_audio_generate_from_files(tmp_path, capsys):
    from auralite.cli import main

    _, model = _train(tmp_path)
    capsys.readouterr()
    document = tmp_path / "doc.txt"
    document.write_text("First sentence of the document. Second sentence, and a third one "
                        "that keeps going for a while so the text has to be cut.\n",
                        encoding="utf-8")
    out = tmp_path / "doc.wav"
    assert main(["audio-generate", "--model", str(model), "--text-file", str(document),
                 "--out", str(out), "--max-seconds", "1.0", "--gap", "0.05",
                 "--iterations", "2", "--quiet"]) == 0
    assert out.exists() and "pieces" in capsys.readouterr().out

    lines = tmp_path / "list.txt"
    lines.write_text("one two\nthree four\n\nfive six\n", encoding="utf-8")
    folder = tmp_path / "many"
    assert main(["audio-generate", "--model", str(model), "--texts", str(lines),
                 "--out-folder", str(folder), "--iterations", "2", "--quiet"]) == 0
    assert sorted(p.name for p in folder.iterdir()) == ["0001.wav", "0002.wav", "0003.wav"]
    assert "3 WAV files" in capsys.readouterr().out

    empty = tmp_path / "empty.txt"
    empty.write_text("\n\n", encoding="utf-8")
    assert main(["audio-generate", "--model", str(model), "--texts", str(empty),
                 "--out-folder", str(folder)]) == 2
    assert main(["audio-generate", "--model", str(model), "--text-file",
                 str(tmp_path / "missing.txt")]) == 2
    assert "error:" in capsys.readouterr().err


def test_cli_audio_eval_audio_quality_and_train_flags(tmp_path, capsys):
    from auralite.cli import main

    model = tmp_path / "tts.pt"
    folder = _folder(tmp_path)
    params = tmp_path / "p.json"
    params.write_text(json.dumps(TINY), encoding="utf-8")
    assert main(["audio-train", "--audio", str(folder), "--params", str(params),
                 "--sample-rate", str(RATE), "--epochs", "1", "--val-split", "0", "--model",
                 str(model), "--phone-style", "lower_fold", "--cache", "--augment", "1.0",
                 "--rt60", "0.2", "--quiet"]) == 0
    capsys.readouterr()
    assert main(["audio-eval", "--model", str(model), "--audio", str(folder), "--max-clips",
                 "3", "--audio-quality", "--iterations", "2", "--quiet"]) == 0
    out = capsys.readouterr().out
    assert "audio quality on 3 clips" in out and "LSD" in out
    assert main(["audio-eval", "--model", str(model), "--audio", str(folder), "--max-clips",
                 "3", "--audio-quality", "--iterations", "2", "--json", "--quiet"]) == 0
    result = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert "audio_lsd_db" in result and result["model"] == str(model)
    # an unknown conversion is a parse error, not a crash
    with pytest.raises(SystemExit):
        main(["audio-train", "--audio", str(folder), "--phone-style", "nonsense"])


# --------------------------------------------------------------------------- Studio

def test_studio_tab_exposes_the_new_settings():
    pytest.importorskip("torch")
    from auralite.studio import audiogen

    assert [key for key, _ in audiogen.SECTIONS][-1] == "text"
    values = audiogen.train_params(audiogen.defaults())
    assert values["phone_style"] == "lower"
    assert values["mel_weight"] == 1.0 and values["len_weight"] == 0.1
    assert values["cache_max_clips"] == 0 and values["augment_prob"] == 0.0
    assert values["max_parse_seconds"] > 0
    field = audiogen.FIELD_BY_KEY["phone_style"]
    assert field.kind == "choice" and "lower_fold" in field.choices
    # every new field is in a section the tab draws
    known = {key for key, _ in audiogen.SECTIONS}
    for key in ("phone_style", "mel_weight", "len_weight", "cache_max_clips", "augment_prob",
                "rt60_seconds", "max_parse_seconds", "max_phones"):
        assert audiogen.FIELD_BY_KEY[key].section in known


def test_studio_quality_text_shows_the_audio_numbers():
    pytest.importorskip("torch")
    from auralite.studio import audiogen

    text = audiogen.quality_text({"mel_l1": 0.5, "length_error": 0.125, "clips": 8,
                                  "audio_lsd_db": 12.25, "audio_snr_db": 4.5})
    assert "LSD" in text and "SNR" in text and "12.2" in text
    infinite = audiogen.quality_text({"mel_l1": 0.5, "length_error": 0.0, "clips": 1,
                                      "audio_lsd_db": 0.0, "audio_snr_db": float("inf")})
    assert "inf" in infinite


def test_validation_rejects_the_new_settings():
    from auralite.audio_engine import validate_audio_params

    assert validate_audio_params(dict(TINY, phone_style="nope"))
    assert validate_audio_params(dict(TINY, mel_weight=0.0))
    assert validate_audio_params(dict(TINY, len_weight=-1.0))
    assert validate_audio_params(dict(TINY, augment_prob=1.5))
    assert validate_audio_params(dict(TINY, rt60_seconds=-0.1))
    assert validate_audio_params(dict(TINY, cache_max_clips=-5))
    assert validate_audio_params(dict(TINY, max_parse_seconds=0.0))
    assert validate_audio_params(dict(TINY, phone_style="lower_fold",
                                      mel_weight=2.0, len_weight=0.0)) == []
