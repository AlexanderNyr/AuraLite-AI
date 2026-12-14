"""Decision and display paths for the shared benchmark choice model."""
from __future__ import annotations

from types import SimpleNamespace

from auralite.studio import benchchoice
from auralite.studio.benchchoice import BenchChoice


def test_default_choice_uses_benchmark_default():
    assert benchchoice.default_choice() == BenchChoice(seconds=60.0)


def test_check_choice_validates_method_selection_and_source(tmp_path):
    assert benchchoice.check_choice(BenchChoice(seconds=30, method="lora")) == ""
    assert "unknown method" in benchchoice.check_choice(BenchChoice(seconds=30, method="full"))
    assert "Choose the model" in benchchoice.check_choice(BenchChoice(seconds=30, finetune="  "))

    checkpoint = tmp_path / "model.safetensors"
    checkpoint.write_bytes(b"checkpoint")
    assert benchchoice.check_choice(BenchChoice(seconds=30, finetune=str(checkpoint))) == ""

    folder = tmp_path / "hf-model"
    folder.mkdir()
    (folder / "config.json").write_text("{}", encoding="utf-8")
    assert benchchoice.check_choice(BenchChoice(seconds=30, finetune=str(folder))) == ""


def test_check_choice_returns_benchmark_validation_error(tmp_path):
    problem = benchchoice.check_choice(
        BenchChoice(seconds=30, finetune=str(tmp_path / "missing.pt"), method="qlora")
    )
    assert str(tmp_path) in problem and "no such folder or file" in problem


def test_describe_known_hub_model_and_optional_method(monkeypatch):
    monkeypatch.setattr(
        "auralite.studio.catalog.find_model",
        lambda spec: SimpleNamespace(name="Catalog Qwen") if spec == "hf:org/model" else None,
    )
    assert benchchoice.describe(BenchChoice(seconds=7.25, finetune="hf:org/model", method="lora")) == (
        "7.25 s per size, fine-tuning Catalog Qwen (lora)"
    )
    assert benchchoice.describe(BenchChoice(seconds=5, finetune="hf:other/model")) == (
        "5 s per size, fine-tuning model"
    )


def test_describe_local_model_path_and_no_finetune():
    assert benchchoice.describe(BenchChoice(seconds=15)) == "15 s per size"
    assert benchchoice.describe(BenchChoice(seconds=15, finetune="/models/local")) == (
        "15 s per size, fine-tuning local"
    )
