"""Unavailable native models and compile-row restoration in inference benchmarks."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from auralite.engine.inference_bench import InferenceBenchMixin


def test_prefill_requires_native_model():
    engine = SimpleNamespace(_native_model=lambda: None)
    with pytest.raises(RuntimeError, match="needs a native AuraLite model"):
        InferenceBenchMixin.bench_prefill(engine)


def test_compile_generation_row_restores_model_and_unlocks():
    class TinyModel:
        def __init__(self, **_kwargs):
            self.loaded = False

        def state_dict(self):
            return {"weight": torch.ones(1)}

        def load_state_dict(self, _state):
            self.loaded = True

        def to(self, _device):
            return self

        def eval(self):
            return self

    class Lock:
        def __init__(self):
            self.held = False

        def acquire(self):
            self.held = True

        def release(self):
            self.held = False

    model = TinyModel()
    engine = SimpleNamespace(
        model=model, device="cpu", _compiled_inference_model=object(),
        _native_model=lambda: model,
        _model_arch_kwargs=lambda _model: {"d_model": 4, "n_heads": 1,
                                           "n_kv_heads": 1, "n_layers": 1},
        model_lock=Lock(),
        generate=lambda *_args, **_kwargs: "ok",
        disable_inference_compile=lambda: False,
        enable_inference_compile=lambda: 0.2,
    )
    rows = InferenceBenchMixin.bench_generation_modes(
        engine, tokens=2, modes=(), include_compile=True, repeats=1)
    assert rows[0]["mode"] == "kv=fp32+compile"
    assert rows[0]["kv_bytes_per_token"] > 0
    assert engine.model is model and engine._compiled_inference_model is None
    assert not engine.model_lock.held
