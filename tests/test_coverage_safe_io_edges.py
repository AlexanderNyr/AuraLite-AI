"""Focused failure and compatibility paths for safe checkpoint I/O."""
from __future__ import annotations

import builtins
import logging
import sys
from unittest.mock import Mock

import pytest
import torch

from auralite.engine import safe_io


def test_numpy_rng_state_conversion_pass_through_and_malformed_values():
    already = {"kind": "CUSTOM", "keys": [1], "pos": 0}
    assert safe_io.numpy_rng_state_to_builtins(already) is already
    assert safe_io.numpy_rng_state_to_builtins(("bad",)) is None
    assert safe_io.numpy_rng_state_from_builtins(("state",)) == ("state",)
    assert safe_io.numpy_rng_state_from_builtins("not a mapping") is None
    assert safe_io.numpy_rng_state_from_builtins({"keys": [1]}) is None

    payload = {"keys": [1, 2], "pos": 4}
    restored = safe_io.numpy_rng_state_from_builtins(payload)
    assert restored[0] == "MT19937"
    assert restored[1].tolist() == [1, 2]
    assert restored[3:] == (0, 0.0)


def test_numpy_reconstruct_import_fallbacks(monkeypatch):
    original_import = builtins.__import__

    def core_missing(name, *args, **kwargs):
        if name == "numpy._core.multiarray":
            raise ImportError("simulate numpy 1.x")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", core_missing)
    globals_ = safe_io._numpy_reconstruct_globals()
    assert len(globals_) == 4

    def both_missing(name, *args, **kwargs):
        if name in {"numpy._core.multiarray", "numpy.core.multiarray"}:
            raise ImportError("simulate missing reconstruct")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", both_missing)
    globals_ = safe_io._numpy_reconstruct_globals()
    assert len(globals_) == 3


def test_safe_load_mmap_falls_back_when_format_does_not_support_it(monkeypatch):
    calls = []

    def fake_load(path, **kwargs):
        calls.append((path, kwargs))
        if kwargs.get("mmap"):
            raise RuntimeError("mmap is not supported for this file")
        return {"ok": True}

    monkeypatch.setattr(safe_io.torch, "load", fake_load)
    value = safe_io.safe_torch_load("legacy.pt", map_location="cpu", mmap=True)
    assert value == {"ok": True}
    assert calls[0][1] == {"map_location": "cpu", "weights_only": True, "mmap": True}
    assert calls[1][1] == {"map_location": "cpu", "weights_only": True}


def test_safe_load_non_mmap_error_and_unsafe_environment_opt_in(monkeypatch, caplog):
    calls = []

    def fake_load(_path, **kwargs):
        calls.append(kwargs)
        if kwargs["weights_only"]:
            raise RuntimeError("unsupported global")
        return {"unsafe": True}

    monkeypatch.setattr(safe_io.torch, "load", fake_load)
    monkeypatch.setenv("AURALITE_UNSAFE_LOAD", " on ")
    with caplog.at_level(logging.WARNING, logger="auralite"):
        assert safe_io.safe_torch_load("trusted.pt") == {"unsafe": True}
    assert [call["weights_only"] for call in calls] == [True, False]
    assert "Unsafe checkpoint load" in caplog.text

    calls.clear()
    monkeypatch.delenv("AURALITE_UNSAFE_LOAD")
    with pytest.raises(ValueError, match="Underlying error: RuntimeError: unsupported global"):
        safe_io.safe_torch_load("unsafe.pt")
    assert len(calls) == 1


def test_safe_load_mmap_only_swallows_mmap_runtime_error(monkeypatch):
    monkeypatch.setattr(safe_io, "_numpy_reconstruct_globals", lambda: [])
    monkeypatch.setattr(
        safe_io.torch, "load", Mock(side_effect=RuntimeError("corrupt tensor data"))
    )
    with pytest.raises(ValueError, match="corrupt tensor data"):
        safe_io.safe_torch_load("broken.pt", mmap=True)
    assert safe_io.torch.load.call_count == 1


def test_safetensors_dependency_errors_and_missing_metadata(monkeypatch, tmp_path):
    original_import = builtins.__import__

    def no_safetensors(name, *args, **kwargs):
        if name == "safetensors.torch" or name == "safetensors":
            raise ImportError("not installed")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_safetensors)
    with pytest.raises(ImportError, match="Install with: pip install safetensors"):
        safe_io.save_safetensors_checkpoint("ignored", {}, {})
    with pytest.raises(ImportError, match="safetensors is required to load"):
        safe_io.load_safetensors_checkpoint("ignored")

    monkeypatch.setattr(builtins, "__import__", original_import)
    path = tmp_path / "without-meta.safetensors"
    from safetensors.torch import save_file
    save_file({"weight": torch.ones(1)}, str(path), metadata={})
    with pytest.raises(ValueError, match="missing 'auralite' metadata"):
        safe_io.load_safetensors_checkpoint(str(path))


def test_safetensors_writer_contiguates_noncontiguous_tensors(tmp_path):
    path = tmp_path / "transposed.safetensors"
    tensor = torch.arange(12).reshape(3, 4).T
    assert not tensor.is_contiguous()
    assert safe_io.save_safetensors_checkpoint(str(path), {"weight": tensor}, {"ok": True}) == str(path)
    loaded = safe_io.load_safetensors_checkpoint(str(path))
    assert torch.equal(loaded["model_state"]["weight"], tensor)
