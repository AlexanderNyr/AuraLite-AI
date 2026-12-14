"""Rare metric fallbacks and the CLI entry-point wrapper."""
from __future__ import annotations

import builtins
import runpy
import warnings
from types import SimpleNamespace

import pytest


def test_evaluation_empty_batch_and_zero_byte_bpb_fallback(monkeypatch):
    from auralite import eval as evaluation

    class Engine:
        params_used = {"seq_length": 64}
        device = "cpu"
        model = SimpleNamespace(eval=lambda: None)

        def encode(self, _text):
            return list(range(65))

    original_range = builtins.range

    def unusual_range(*args):
        if len(args) == 1:
            return original_range(*args)
        return [100]  # deliberately select an empty slice from full_starts

    monkeypatch.setattr(evaluation, "range", unusual_range, raising=False)
    loss, count = evaluation._compute_avg_token_loss(Engine(), "text")
    assert loss == float("inf") and count == 0

    byte_engine = SimpleNamespace(encode=lambda _text: [1, 2], decode=lambda _ids: "")
    assert evaluation._bits_per_byte(byte_engine, "text", avg_loss=1.0, n_pred=1) == float("inf")


def test_cli_main_sets_requested_device_and_prints_bpe_note(tmp_path, monkeypatch, capsys):
    from auralite import eval as evaluation

    test_file = tmp_path / "test.txt"
    test_file.write_text("some evaluation text", encoding="utf-8")
    engine = SimpleNamespace(device="auto", model=SimpleNamespace(count_parameters=lambda: 12),
                             vocab_size=8, tokenizer=SimpleNamespace(kind="bpe"),
                             load_model=lambda _path: None)
    monkeypatch.setattr(evaluation, "AuraLiteEngine", lambda: engine)
    monkeypatch.setattr(evaluation, "_compute_avg_token_loss", lambda *_args: (1.0, 2))
    monkeypatch.setattr(evaluation, "_bits_per_byte", lambda *_args: 0.5)
    monkeypatch.setattr(evaluation, "generate_sample", lambda *_args: "sample")
    assert evaluation.main(["--model", "model.pt", "--test", str(test_file), "--device", "cpu",
                            "--gen-length", "1"]) == 0
    assert str(engine.device) == "cpu"
    assert "not mislabeled BPT" in capsys.readouterr().out


def test_eval_module_main_guard_exits_from_help(monkeypatch):
    monkeypatch.setattr("sys.argv", ["auralite.eval", "--help"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        with pytest.raises(SystemExit) as exc:
            runpy.run_module("auralite.eval", run_name="__main__")
    assert exc.value.code == 0
