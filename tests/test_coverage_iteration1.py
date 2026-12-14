"""Coverage iteration 1: package entrypoints, compatibility shims and CPU kernels.

The optional accelerator branches are covered with fakes where practical so this
suite does not need a CUDA device. Tests assert observable behavior, not source lines.
"""
from __future__ import annotations

import builtins
import importlib
import importlib.util
import json
import logging
import runpy
import sys
from pathlib import Path
from types import ModuleType

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


def _load_file(relative_path: str, module_name: str):
    target = ROOT / relative_path
    spec = importlib.util.spec_from_file_location(module_name, target)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_package_module_entrypoint_exits_with_cli_status(monkeypatch):
    from auralite import cli

    monkeypatch.setattr(cli, "main", lambda: 17)
    with pytest.raises(SystemExit) as exc:
        runpy.run_module("auralite", run_name="__main__")
    assert exc.value.code == 17


def test_classic_gui_module_entrypoint_calls_main(monkeypatch):
    from auralite.gui import app

    calls = []
    monkeypatch.setattr(app, "main", lambda: calls.append("main"))
    runpy.run_module("auralite.gui", run_name="__main__")
    assert calls == ["main"]


def test_studio_module_entrypoint_exits_with_main_status(monkeypatch):
    from auralite.studio import app

    monkeypatch.setattr(app, "main", lambda: 23)
    with pytest.raises(SystemExit) as exc:
        runpy.run_module("auralite.studio", run_name="__main__")
    assert exc.value.code == 23


def test_engine_compatibility_modules_reexport_the_same_objects():
    from auralite.engine import AuraLiteEngine, CosineWarmupScheduler, ParamValidationError
    from auralite.engine.engine import validate_params as engine_validate_params
    from auralite.engine.training import (
        AuraLiteEngine as training_engine,
        CosineWarmupScheduler as training_scheduler,
        recommend_epochs,
    )
    from auralite.engine.params import validate_params

    assert training_engine is AuraLiteEngine
    assert training_scheduler is CosineWarmupScheduler
    assert engine_validate_params is validate_params
    assert issubclass(ParamValidationError, Exception)
    assert callable(recommend_epochs)


def test_gui_theme_default_is_stable():
    from auralite.gui.theme import DEFAULT_THEME

    assert DEFAULT_THEME == {
        "name": "AuraLite Dark",
        "accent": "#7c3aed",
        "background": "#111827",
    }


def test_hf_backend_shim_reexports_available_integration(monkeypatch):
    sentinel = object()
    fake_integration = ModuleType("auralite.hf_integration")
    fake_integration.HFNotAvailableError = type("FakeHFNotAvailableError", (Exception,), {})
    fake_integration.HFDataset = sentinel
    fake_integration.HuggingFaceProxy = sentinel
    fake_integration.create_hf_proxy = lambda: sentinel
    monkeypatch.setitem(sys.modules, "auralite.hf_integration", fake_integration)

    module = _load_file("auralite/engine/hf_proxy.py", "auralite_test_hf_proxy_available")
    assert module.HFNotAvailableError is fake_integration.HFNotAvailableError
    assert module.HFDataset is sentinel
    assert module.HuggingFaceProxy is sentinel
    assert module.create_hf_proxy() is sentinel


def test_hf_backend_shim_falls_back_when_optional_import_fails(monkeypatch):
    original_import = builtins.__import__

    def fail_hf_integration(name, *args, **kwargs):
        if name == "auralite.hf_integration":
            raise RuntimeError("optional backend unavailable")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fail_hf_integration)
    module = _load_file("auralite/engine/hf_proxy.py", "auralite_test_hf_proxy_fallback")
    assert module.HFNotAvailableError is ImportError
    assert module.HFDataset is None
    assert module.HuggingFaceProxy is None
    assert module.create_hf_proxy is None


def test_stochastic_rounding_cpu_and_output_buffer_paths():
    from auralite.kernels.stochastic_round import (
        stochastic_round_to_dtype,
        triton_stochastic_round,
    )

    values = torch.tensor([-1.3, -0.5, 0.0, 0.5, 1.3], dtype=torch.float32)
    rounded_half = stochastic_round_to_dtype(values, torch.float16)
    assert rounded_half.dtype == torch.float16
    assert torch.equal(rounded_half, values.to(torch.float16))

    rounded_bf16 = stochastic_round_to_dtype(values, torch.bfloat16)
    assert rounded_bf16.dtype == torch.bfloat16
    assert torch.allclose(rounded_bf16.float(), values, atol=0.01)

    out = torch.empty_like(values, dtype=torch.float16)
    returned = triton_stochastic_round(values, torch.float16, out=out)
    assert returned is out
    assert torch.equal(returned, values.to(torch.float16))
    assert torch.equal(triton_stochastic_round(values, torch.float16), values.to(torch.float16))

    bf16_out = torch.empty_like(values, dtype=torch.bfloat16)
    returned_bf16 = triton_stochastic_round(values, torch.bfloat16, out=bf16_out)
    assert returned_bf16 is bf16_out
    assert torch.allclose(returned_bf16.float(), values, atol=0.01)
    no_buffer = triton_stochastic_round(values, torch.bfloat16)
    assert no_buffer.dtype == torch.bfloat16
    assert torch.allclose(no_buffer.float(), values, atol=0.01)


def test_stochastic_round_triton_kernel_and_cuda_dispatch_without_gpu(monkeypatch):
    calls = {"stores": 0, "launch": None}

    class Expr:
        def __add__(self, _other):
            return self

        def __radd__(self, _other):
            return self

        def __mul__(self, _other):
            return self

        def __rmul__(self, _other):
            return self

        def __lt__(self, _other):
            return self

        def __and__(self, _other):
            return self

        def to(self, *_args, **_kwargs):
            return self

    class FakeTL(ModuleType):
        constexpr = int
        int32 = object()
        float32 = object()
        bfloat16 = object()

        @staticmethod
        def program_id(_axis):
            return 0

        @staticmethod
        def arange(_start, _end):
            return Expr()

        @staticmethod
        def load(*_args, **_kwargs):
            return Expr()

        @staticmethod
        def rand(*_args, **_kwargs):
            return Expr()

        @staticmethod
        def store(*_args, **_kwargs):
            calls["stores"] += 1

    class FakeKernel:
        def __init__(self, fn):
            self.fn = fn

        def __getitem__(self, grid):
            calls["launch"] = grid

            def launch(*args, **kwargs):
                return self.fn(*args, **kwargs)
            return launch

    fake_tl = FakeTL("triton.language")
    fake_triton = ModuleType("triton")
    fake_triton.language = fake_tl
    fake_triton.jit = FakeKernel
    fake_triton.cdiv = lambda n, block: (n + block - 1) // block
    monkeypatch.setitem(sys.modules, "triton", fake_triton)
    monkeypatch.setitem(sys.modules, "triton.language", fake_tl)
    module = _load_file("auralite/kernels/stochastic_round.py", "auralite_test_fake_triton")
    monkeypatch.setattr(module.random, "randint", lambda _low, _high: 123)

    class FakeTensor:
        dtype = torch.bfloat16
        shape = (2, 3)
        is_cuda = True
        device = "fake-cuda"

        def contiguous(self):
            return self

        def view(self, *_shape):
            return self

        def numel(self):
            return 6

        def copy_(self, _other):
            return self

    source = FakeTensor()
    allocated = FakeTensor()
    monkeypatch.setattr(module.torch, "empty_like", lambda *_a, **_kw: allocated)
    assert module.HAS_TRITON is True

    # Exercise the decorated kernel body with symbolic stand-ins for Triton's DSL.
    module._stochastic_round_bf16_kernel.fn(Expr(), Expr(), 6, 123, BLOCK_SIZE=4096)
    assert calls["stores"] == 1

    result = module.triton_stochastic_round(source, torch.bfloat16)
    assert result is allocated
    assert calls["launch"] == (1,)

    provided = FakeTensor()
    assert module.triton_stochastic_round(source, torch.bfloat16, out=provided) is provided
    assert calls["launch"] == (1,)

    wrong_dtype = FakeTensor()
    wrong_dtype.dtype = torch.float32
    with pytest.raises(AssertionError, match="Out tensor must be bfloat16"):
        module.triton_stochastic_round(source, torch.bfloat16, out=wrong_dtype)


def test_swiglu_reference_and_fused_fallback():
    swiglu_module = importlib.import_module("auralite.kernels.swiglu")

    gate = torch.tensor([[1.0, -1.0]])
    up = torch.tensor([[2.0, 3.0]])
    assert torch.allclose(swiglu_module.swiglu(gate, up), torch.nn.functional.silu(gate) * up)

    fused = torch.cat((gate, up), dim=-1)
    assert torch.allclose(
        swiglu_module.apply_swiglu(fused),
        torch.nn.functional.silu(gate) * up,
    )


def test_swiglu_liger_dispatch_shape_with_cpu_fake(monkeypatch):
    swiglu_module = importlib.import_module("auralite.kernels.swiglu")
    seen = {}

    class FakeGateUp:
        shape = (2, 3, 8)
        is_cuda = True

        def view(self, *shape):
            seen["input_view"] = shape
            return "flat-gate-up"

    class FakeOutput:
        def view(self, shape):
            seen["output_view"] = shape
            return ("reshaped", tuple(shape))

    class FakeLiger:
        @staticmethod
        def apply(value, glu):
            seen["apply"] = (value, glu)
            return FakeOutput()

    monkeypatch.setattr(swiglu_module, "HAS_LIGER", True)
    monkeypatch.setattr(
        swiglu_module, "LigerFusedGateUpSiLUMulFunction", FakeLiger, raising=False
    )
    result = swiglu_module.apply_swiglu(FakeGateUp())

    assert result == ("reshaped", (2, 3, 4))
    assert seen["input_view"] == (-1, 8)
    assert seen["apply"] == ("flat-gate-up", True)
    assert seen["output_view"] == [2, 3, 4]


def test_engine_utility_logging_paths_and_json_payload(caplog):
    from auralite.engine.utils import get_logger, json_log

    name = "auralite.coverage.iteration1"
    logger = logging.getLogger(name)
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
    first = get_logger(name)
    assert len(first.handlers) == 1
    assert isinstance(first.handlers[0], logging.StreamHandler)
    assert first.handlers[0].formatter._fmt == "%(message)s"
    assert get_logger(name) is first
    assert len(first.handlers) == 1

    with caplog.at_level(logging.INFO, logger=name):
        json_log(first, logging.INFO, "coverage-event", item=object())
    payload = json.loads(caplog.records[-1].getMessage())
    assert payload["event"] == "coverage-event"
    assert payload["item"].startswith("<object object at")
    assert payload["request_id"]
    first.handlers.clear()


def test_engine_utility_paths_and_prompt_sanitization(tmp_path):
    from auralite.engine.utils import safe_path, sanitize_prompt

    base = tmp_path / "safe"
    base.mkdir()
    child = base / "nested" / "file.txt"
    assert safe_path(child, base) == child.resolve()
    assert safe_path(base, base) == base.resolve()
    with pytest.raises(ValueError, match="Path escapes allowed base directory"):
        safe_path("../outside.txt", base)
    assert sanitize_prompt("ab\x00cd") == "abcd"
    assert sanitize_prompt("abcdef", max_chars=3) == "abc"
    assert sanitize_prompt("abcdef", max_chars=0) == ""


def test_small_native_kernels_match_torch_references():
    rms = importlib.import_module("auralite.kernels.rms_norm")
    rope = importlib.import_module("auralite.kernels.rope_apply")
    sampling = importlib.import_module("auralite.kernels.sampling")

    values = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    weight = torch.tensor([1.0, 0.5, 1.5, 2.0])
    expected_norm = (values * torch.rsqrt(values.square().mean(-1, keepdim=True) + 1e-6)) * weight
    assert torch.allclose(rms.rms_norm(values, weight), expected_norm)

    rotated = rope.rotate_half(values)
    assert torch.equal(rotated, torch.tensor([[-3.0, -4.0, 1.0, 2.0]]))
    cos = torch.full_like(values, 0.5)
    sin = torch.full_like(values, 0.25)
    expected_rope = (values * cos + rotated * sin)
    assert torch.allclose(rope.rope_apply(values, cos, sin), expected_rope)

    logits = torch.tensor([4.0, 3.0, 2.0, 1.0])
    unchanged = sampling.top_k_top_p_filter(logits)
    assert torch.equal(unchanged, logits)
    assert unchanged.data_ptr() != logits.data_ptr()
    top_k = sampling.top_k_top_p_filter(logits, top_k=2)
    assert torch.isfinite(top_k).tolist() == [True, True, False, False]
    top_p = sampling.top_k_top_p_filter(logits, top_p=0.7)
    assert torch.isfinite(top_p).tolist() == [True, True, False, False]


def test_swiglu_detects_available_liger_module(monkeypatch):
    liger = ModuleType("liger_kernel")
    liger.__path__ = []
    ops = ModuleType("liger_kernel.ops")
    ops.__path__ = []
    swiglu = ModuleType("liger_kernel.ops.swiglu")
    sentinel = object()
    swiglu.LigerFusedGateUpSiLUMulFunction = sentinel
    monkeypatch.setitem(sys.modules, "liger_kernel", liger)
    monkeypatch.setitem(sys.modules, "liger_kernel.ops", ops)
    monkeypatch.setitem(sys.modules, "liger_kernel.ops.swiglu", swiglu)

    module = _load_file("auralite/kernels/swiglu.py", "auralite_test_fake_liger")
    assert module.HAS_LIGER is True
    assert module.LigerFusedGateUpSiLUMulFunction is sentinel
