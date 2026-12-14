"""Edge tests for AuraLite's lm-evaluation compatibility wrapper."""
from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

import auralite.evaluation as evaluation


class TinyEngine:
    def __init__(self, max_seq_len=2):
        self.model = TinyModel(max_seq_len)
        self.tokenizer = object()
        self.device = "cpu"
        self.generated = []

    def encode(self, text):
        return {"": [], "a": [0], "b": [1], "ctx": [0, 1], "long": [0, 1, 2, 0, 1]}.get(text, [0])

    def generate(self, context, length):
        self.generated.append((context, length))
        return context + "oneSTOPtwoEND"


class TinyModel:
    def __init__(self, max_seq_len=2):
        self.max_seq_len = max_seq_len
        self.shapes = []

    def __call__(self, ids):
        self.shapes.append(tuple(ids.shape))
        # Tie-break to token zero, with descending logits.
        return torch.tensor([[[3.0, 2.0, 1.0] for _ in ids[0]]])


def request(*args):
    return SimpleNamespace(args=args)


def test_log_probs_and_loglikelihood_empty_greedy_and_non_greedy(monkeypatch):
    monkeypatch.setattr(
        "auralite.engine.compute_thread.run_on_compute_thread", lambda fn: fn()
    )
    wrapper = evaluation.AuraLiteLM(TinyEngine())
    assert wrapper.batch_size == 1 and wrapper.device == "cpu"
    results = wrapper.loglikelihood([
        request("", ""),
        request("", "a"),  # no conditioning context
        request("ctx", "a"),  # predicts token zero, greedy
        request("ctx", "b"),  # token one is not argmax
    ])
    assert results[0] == (0.0, True)
    assert results[1] == (float("-inf"), False)
    assert results[2][1] is True
    assert results[3][1] is False
    assert results[2][0] < 0 and results[3][0] < 0


def test_loglikelihood_marks_out_of_range_positions_impossible(monkeypatch):
    monkeypatch.setattr("auralite.engine.compute_thread.run_on_compute_thread", lambda fn: fn())
    wrapper = evaluation.AuraLiteLM(TinyEngine())
    wrapper._log_probs = lambda _ids: torch.empty((0, 3))
    result = wrapper.loglikelihood([request("ctx", "a")])
    assert result == [(float("-inf"), False)]


def test_generate_until_default_kwargs_and_earliest_stop():
    engine = TinyEngine()
    wrapper = evaluation.AuraLiteLM(engine)
    values = wrapper.generate_until([
        request("ctx", {"max_gen_toks": "9", "until": ["END", "STOP"]}),
        request("prefix", {"until": "STOP"}),
        request("raw", {"until": []}),
        request("bare"),
    ])
    assert values == ["one", "one", "oneSTOPtwoEND", "oneSTOPtwoEND"]
    assert engine.generated == [("ctx", 9), ("prefix", 256), ("raw", 256), ("bare", 256)]


def test_rolling_loglikelihood_short_and_sliding_windows(monkeypatch):
    monkeypatch.setattr("auralite.engine.compute_thread.run_on_compute_thread", lambda fn: fn())
    engine = TinyEngine(max_seq_len=2)
    wrapper = evaluation.AuraLiteLM(engine)
    scores = wrapper.loglikelihood_rolling([request("a"), request("long")])
    assert scores[0] == 0.0
    assert scores[1] < 0
    # Two-token windows score every target after the first token: [0:2], [2:4].
    assert engine.model.shapes == [(1, 2), (1, 2)]


def test_rolling_loglikelihood_defaults_missing_or_zero_context_window(monkeypatch):
    monkeypatch.setattr("auralite.engine.compute_thread.run_on_compute_thread", lambda fn: fn())
    engine = TinyEngine()
    engine.model.max_seq_len = 0
    wrapper = evaluation.AuraLiteLM(engine)
    assert wrapper.loglikelihood_rolling([request("ctx")])[0] < 0


def test_module_imports_when_optional_lm_eval_is_available(monkeypatch):
    lm_eval = ModuleType("lm_eval")
    lm_eval.__path__ = []
    lm_eval.evaluator = SimpleNamespace(simple_evaluate=lambda **kwargs: kwargs)
    api = ModuleType("lm_eval.api")
    api.__path__ = []
    model = ModuleType("lm_eval.api.model")
    model.LM = type("FakeLM", (), {})
    registry = ModuleType("lm_eval.api.registry")
    registry.register_model = lambda *_args, **_kwargs: None
    for name, module in {
        "lm_eval": lm_eval,
        "lm_eval.api": api,
        "lm_eval.api.model": model,
        "lm_eval.api.registry": registry,
    }.items():
        monkeypatch.setitem(__import__("sys").modules, name, module)

    source = Path(evaluation.__file__)
    spec = importlib.util.spec_from_file_location("auralite._evaluation_with_fake_lm_eval", source)
    imported = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(imported)
    assert imported.HAS_LM_EVAL is True
    assert issubclass(imported.AuraLiteLM, model.LM)


def test_print_and_save_results_use_stored_results_when_omitted(tmp_path, capsys):
    engine = TinyEngine()
    evaluator = evaluation.EvaluationEngine(engine)
    evaluator.results = {"results": {"tiny": {"count": 2, "description": "ok"}}}
    evaluator.print_results()
    assert "tiny" in capsys.readouterr().out
    target = tmp_path / "eval.json"
    evaluator.save_results(str(target))
    assert '"description": "ok"' in target.read_text()
