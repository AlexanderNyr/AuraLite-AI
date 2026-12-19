"""Regression tests for quantized checkpoint reconstruction and packing.

These tests exercise the public engine save/load path, not a hand-built
state-dict load.  The tiny model keeps the CPU suite inexpensive while still
covering packed torch.ao state, optional torchao tensors, observers and QAT.
"""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from auralite.engine import AuraLiteEngine, CharTokenizer, ModernTransformer  # noqa: E402
from auralite.engine.safe_io import safe_torch_load  # noqa: E402
from auralite.quantization import (  # noqa: E402
    BitWidth,
    FakeQuantize,
    PackedLinear,
    QuantConfig,
    QuantMethod,
    QuantizationEngine,
    _QATLinear,
)
from auralite.quantization_backends import torchao_available  # noqa: E402


TEXT = "hello world this is a tiny calibration corpus " * 8


def _tokenizer():
    tokenizer = CharTokenizer()
    tokenizer.train(TEXT)
    return tokenizer


def _engine(tokenizer=None, **model_kwargs):
    tokenizer = tokenizer or _tokenizer()
    kwargs = dict(vocab_size=tokenizer.vocab_size, d_model=16, n_heads=4,
                  n_layers=1, d_ff=32, max_seq_len=16)
    kwargs.update(model_kwargs)
    torch.manual_seed(23)
    engine = AuraLiteEngine()
    engine.model = ModernTransformer(**kwargs).eval()
    engine.tokenizer = tokenizer
    engine.vocab_size = tokenizer.vocab_size
    return engine


def _config(method, bits):
    return dict(method=method, bits=bits, calibration_text=TEXT,
                calibration_samples=1, calibration_seq_length=8,
                gptq_group_size=8, qat_epochs=1)


def _roundtrip(engine, method, bits, tmp_path):
    q_model, result = engine.quantize_model(**_config(method, bits))
    assert not result.errors, result.errors
    ids = torch.randint(0, engine.vocab_size, (1, 8))
    with torch.inference_mode():
        expected = q_model(ids)
    path = str(tmp_path / f"{method}-{bits}.pt")
    # Deliberately omit config: the engine must remember what it quantized.
    engine.save_quantized_model(path)
    loaded = AuraLiteEngine()
    loaded.load_model(path)
    with torch.inference_mode():
        actual = loaded.model(ids)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    return loaded, path


_LEGACY_CHECKPOINT_KEYS = {
    "model_state", "quant_config", "quant_result", "vocab_size", "tokenizer",
    "params_used", "is_quantized", "d_model", "d_ff", "n_heads", "n_layers",
    "n_kv_heads", "max_seq_len", "dropout", "use_alibi", "lora_rank",
}
_LEGACY_QUANT_CONFIG_KEYS = {
    "method", "bits", "symmetric", "per_channel", "gptq_group_size",
}


def _write_legacy_copy(source, destination, *, remove_qat_state=False,
                       keep_quant_metadata=False):
    """Make the small, metadata-poor artifact written by the old writer."""
    payload = safe_torch_load(str(source), map_location="cpu")
    quant_metadata = payload.get("quant_metadata")
    payload = {key: value for key, value in payload.items()
               if key in _LEGACY_CHECKPOINT_KEYS}
    if keep_quant_metadata and quant_metadata is not None:
        payload["quant_metadata"] = quant_metadata
    payload["quant_config"] = {
        key: value for key, value in payload["quant_config"].items()
        if key in _LEGACY_QUANT_CONFIG_KEYS
    }
    source_state = payload["model_state"]
    state = source_state.copy()
    state_metadata = getattr(source_state, "_metadata", None)
    if remove_qat_state:
        for key in list(state):
            if "fake_quant" in key:
                del state[key]
    if state_metadata is not None:
        state._metadata = state_metadata
    payload["model_state"] = state
    torch.save(payload, destination)


@pytest.mark.parametrize("method,bits", [
    ("dynamic", "int8"),
    ("static", "int8"),
    ("gptq", "int4"),
    ("awq", "int4"),
    ("hqq", "int3"),
    ("qat", "int8"),
    ("half", "fp16"),
])
def test_engine_quantized_checkpoint_roundtrip(method, bits, tmp_path, monkeypatch):
    monkeypatch.delenv("AURALITE_QUANT_BACKEND", raising=False)
    loaded, path = _roundtrip(_engine(), method, bits, tmp_path)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    assert payload["quant_config"]["method"] == method
    assert payload["quant_config"]["bits"] == bits
    assert payload["quant_metadata"]["version"] == 1
    if method == "half":
        assert {p.dtype for p in loaded.model.parameters()} == {torch.float16}
    if method in ("gptq", "awq", "hqq"):
        layers = [m for m in loaded.model.modules() if isinstance(m, PackedLinear)]
        assert layers
        width = {"int3": 3, "int4": 4}[bits]
        assert all(m.packing_version == 2 for m in layers)
        assert all(m.packed_weight.shape[1] == (m.in_features * width + 7) // 8
                   for m in layers)
    if method == "qat":
        layers = [m for m in loaded.model.modules() if isinstance(m, _QATLinear)]
        assert layers
        assert all(isinstance(m.weight_fake_quant, FakeQuantize) for m in layers)
        assert all(m.weight_fake_quant._calibrated for m in layers)


@pytest.mark.skipif(not torchao_available(), reason="optional torchao is not installed")
def test_torchao_engine_checkpoint_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setenv("AURALITE_QUANT_BACKEND", "torchao")
    loaded, _ = _roundtrip(_engine(), "dynamic", "int8", tmp_path)
    assert loaded.model is not None


@pytest.mark.skipif(not torchao_available(), reason="optional torchao is not installed")
def test_legacy_torchao_checkpoint_infers_backend(tmp_path, monkeypatch):
    monkeypatch.setenv("AURALITE_QUANT_BACKEND", "torchao")
    loaded, source = _roundtrip(_engine(), "dynamic", "int8", tmp_path)
    ids = torch.randint(0, loaded.vocab_size, (1, 8))
    with torch.inference_mode():
        expected = loaded.model(ids)
    legacy_path = tmp_path / "legacy-torchao.pt"
    _write_legacy_copy(source, legacy_path)
    restored = AuraLiteEngine()
    restored.load_model(str(legacy_path))
    with torch.inference_mode():
        actual = restored.model(ids)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert restored.model._auralite_quant_backend == "torchao"


@pytest.mark.parametrize("method,bits,tied", [
    ("dynamic", "int8", False),
    ("half", "fp16", False),
    ("half", "fp16", True),
])
def test_legacy_tying_metadata_uses_only_reliable_evidence(
        method, bits, tied, tmp_path, monkeypatch):
    monkeypatch.delenv("AURALITE_QUANT_BACKEND", raising=False)
    loaded, source = _roundtrip(
        _engine(tie_word_embeddings=tied), method, bits, tmp_path)
    ids = torch.randint(0, loaded.vocab_size, (1, 8))
    with torch.inference_mode():
        expected = loaded.model(ids)
    legacy_path = tmp_path / f"legacy-{method}-{tied}.pt"
    _write_legacy_copy(source, legacy_path)
    restored = AuraLiteEngine()
    restored.load_model(str(legacy_path))
    assert restored.model.tie_word_embeddings is tied
    with torch.inference_mode():
        actual = restored.model(ids)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_legacy_qat_without_fake_quant_state_is_rejected(tmp_path):
    _loaded, source = _roundtrip(_engine(), "qat", "int8", tmp_path)
    legacy_path = tmp_path / "legacy-qat.pt"
    _write_legacy_copy(source, legacy_path, remove_qat_state=True)
    with pytest.raises(ValueError, match="no persistent fake-quantize state"):
        AuraLiteEngine().load_model(str(legacy_path))

    # Metadata alone must not make an incomplete artifact look restorable.
    incomplete_path = tmp_path / "incomplete-qat.pt"
    _write_legacy_copy(source, incomplete_path, remove_qat_state=True,
                       keep_quant_metadata=True)
    with pytest.raises(ValueError, match="no persistent fake-quantize state"):
        AuraLiteEngine().load_model(str(incomplete_path))


def test_architecture_and_init_settings_survive_quantized_save(tmp_path):
    engine = _engine(tie_word_embeddings=True, use_layer_scale=True,
                     layer_scale_init=0.003, depth_scaled_init=False,
                     truncated_init=False, init_std=0.03, pad_id=1)
    loaded, _ = _roundtrip(engine, "half", "fp16", tmp_path)
    model = loaded.model
    assert model.tie_word_embeddings is True
    assert model.use_layer_scale is True
    assert model.layer_scale_init == pytest.approx(0.003)
    assert model.depth_scaled_init is False
    assert model.truncated_init is False
    assert model.init_std == pytest.approx(0.03)
    assert model.pad_id == 1


def test_int3_bitstream_and_legacy_checkpoint(tmp_path):
    # Three-bit values cross byte boundaries; this is not 8 // 3 packing.
    layer = PackedLinear(5, 2, bits=3, group_size=5)
    weight = torch.tensor([[0.1, -0.2, 0.3, 0.7, -0.8],
                           [0.4, 0.2, -0.1, -0.5, 0.9]])
    scales = torch.ones(2, 1) * 0.2
    zeros = torch.ones(2, 1) * 3.5
    layer.pack_weights(weight, scales, zeros)
    assert layer.packed_weight.shape == (2, 2)  # ceil(5 * 3 / 8)
    q = torch.clamp(torch.round(weight / scales + zeros), 0, 7)
    expected = (q - layer.zeros.float()) * layer.scales.float()
    torch.testing.assert_close(layer._dequantize(), expected)

    engine = _engine()
    q_model, result = engine.quantize_model(**_config("hqq", "int3"))
    assert not result.errors
    for module in q_model.modules():
        if isinstance(module, PackedLinear):
            dequantized = module._dequantize()
            module.set_packing_version(1)
            module.pack_weights(dequantized, module.scales, module.zeros)
    ids = torch.randint(0, engine.vocab_size, (1, 8))
    with torch.inference_mode():
        expected_output = q_model(ids)
    path = str(tmp_path / "legacy-int3.pt")
    QuantizationEngine.save_quantized(
        q_model, path, QuantConfig(method=QuantMethod.HQQ, bits=BitWidth.INT3,
                                   gptq_group_size=8), tokenizer=engine.tokenizer)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    payload.pop("quant_metadata", None)
    payload["quant_config"].pop("packed_format", None)
    torch.save(payload, path)
    loaded = AuraLiteEngine()
    loaded.load_model(path)
    with torch.inference_mode():
        actual_output = loaded.model(ids)
    torch.testing.assert_close(actual_output, expected_output, rtol=0, atol=0)
    assert all(m.packing_version == 1 for m in loaded.model.modules()
               if isinstance(m, PackedLinear))


def test_calibration_rejects_zero_and_propagates_forward_errors():
    config = QuantConfig(method=QuantMethod.STATIC, bits=BitWidth.INT8,
                         calibration_text=TEXT, calibration_samples=0)
    assert any("calibration_samples >= 1" in error for error in config.validate())
    config.calibration_samples = -1
    assert any("calibration_samples >= 1" in error for error in config.validate())

    class BrokenModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(4, 4)

        def forward(self, ids):
            raise RuntimeError("deliberate calibration failure")

    tokenizer = _tokenizer()
    config = QuantConfig(method=QuantMethod.STATIC, bits=BitWidth.INT8,
                         calibration_text=TEXT, calibration_samples=1,
                         calibration_seq_length=8)
    _model, result = QuantizationEngine().quantize(
        BrokenModel(), config, tokenizer=tokenizer, device=torch.device("cpu"))
    assert any("Static calibration failed" in error for error in result.errors)


def test_fake_quantize_enabled_and_calibrated_state_roundtrip():
    fq = FakeQuantize(bits=8)
    fq(torch.randn(2, 3))
    fq.enabled = False
    restored = FakeQuantize(bits=8)
    restored.load_state_dict(fq.state_dict())
    assert restored._calibrated is True
    assert restored.enabled is False
    # A pre-mirror state dict remains strict-loadable.
    legacy = {key: value for key, value in fq.state_dict().items()
              if not key.endswith(("calibrated", "enabled_flag"))}
    restored.load_state_dict(legacy, strict=True)


def test_fake_quantize_batch_size_does_not_change_feature_axis():
    fq = FakeQuantize(bits=8, per_channel=True, channel_dim=0)
    first = torch.randn(2, 3, 4)
    second = torch.randn(5, 3, 4)
    fq(first)
    assert tuple(fq.scale.shape) == (4,)
    result = fq(second)
    assert result.shape == second.shape
    assert torch.isfinite(result).all()


def test_qat_rejects_empty_calibration_batches():
    class EmptyTokenizer:
        def encode(self, text):
            return []

    engine = _engine()
    config = QuantConfig(method=QuantMethod.QAT, bits=BitWidth.INT8,
                         calibration_text=TEXT, calibration_samples=1,
                         calibration_seq_length=8, qat_epochs=1)
    _model, result = QuantizationEngine().quantize(
        engine.model, config, tokenizer=EmptyTokenizer(), device=torch.device("cpu"))
    assert any("produced no input batches" in error for error in result.errors)
