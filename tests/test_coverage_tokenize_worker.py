"""Isolated tests for the lightweight tokenizer subprocess worker."""
from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest

from auralite import _tokenize_worker as worker


def test_encode_units_tail_separator_dtype_and_empty_batch():
    def encode(texts):
        return [[ord(char) for char in text] for text in texts]

    tokens, lengths = worker.encode_units(
        encode, ["ab", "c", ""], [True, False, True], separator_id=99, dtype="int32"
    )
    assert tokens.dtype == np.int32
    assert tokens.tolist() == [97, 98, 99, 99, 99]
    assert lengths.tolist() == [3, 1, 1]

    empty_tokens, empty_lengths = worker.encode_units(encode, [], [], 3, "uint16")
    assert empty_tokens.dtype == np.uint16 and empty_tokens.size == 0
    assert empty_lengths.dtype == np.int64 and empty_lengths.size == 0

    no_separator, no_separator_lengths = worker.encode_units(encode, ["x"], [True], None, "int64")
    assert no_separator.tolist() == [120] and no_separator_lengths.tolist() == [1]


def test_encode_units_requires_one_tail_flag_per_text():
    with pytest.raises(ValueError, match="shorter than"):
        worker.encode_units(lambda texts: [[1] for _ in texts], ["a", "b"], [True], None, "int64")


def test_make_encoder_uses_fast_json_batch_fallback(monkeypatch):
    calls = {}

    class FakeTokenizer:
        @classmethod
        def from_str(cls, serialized):
            calls["serialized"] = serialized
            return cls()

        def encode_batch(self, texts, add_special_tokens=True):
            calls["batch"] = (texts, add_special_tokens)
            return [SimpleNamespace(ids=[len(text)]) for text in texts]

    module = types.ModuleType("tokenizers")
    module.Tokenizer = FakeTokenizer
    monkeypatch.setitem(sys.modules, "tokenizers", module)
    encode = worker.make_encoder({"fast_json": "{}"})
    assert encode(["a", "long"]) == [[1], [4]]
    assert calls == {"serialized": "{}", "batch": (["a", "long"], False)}


def test_make_encoder_prefers_encode_batch_fast(monkeypatch):
    class FakeTokenizer:
        @classmethod
        def from_str(cls, _serialized):
            return cls()

        def encode_batch_fast(self, texts, add_special_tokens=True):
            assert add_special_tokens is False
            return [SimpleNamespace(ids=[len(text) + 10]) for text in texts]

        def encode_batch(self, *_args, **_kwargs):
            raise AssertionError("fast method should take precedence")

    module = types.ModuleType("tokenizers")
    module.Tokenizer = FakeTokenizer
    monkeypatch.setitem(sys.modules, "tokenizers", module)
    assert worker.make_encoder({"fast_json": "fast"})(["x"]) == [[11]]


def test_make_encoder_from_auralite_tokenizer_dict(monkeypatch):
    calls = {}

    class TinyTokenizer:
        def encode(self, text):
            return [len(text), 7]

    def tokenizer_from_dict(spec):
        calls["spec"] = spec
        return TinyTokenizer()

    fake_module = types.ModuleType("auralite.engine.tokenizers")
    fake_module.tokenizer_from_dict = tokenizer_from_dict
    monkeypatch.setitem(sys.modules, "auralite.engine.tokenizers", fake_module)
    encode = worker.make_encoder({"tokenizer": {"type": "fake"}})
    assert encode(["abc", "x"]) == [[3, 7], [1, 7]]
    assert calls["spec"] == {"type": "fake"}


def test_init_worker_swallows_bare_package_setup_error(monkeypatch):
    monkeypatch.setattr(worker, "_bare_engine_package", lambda: (_ for _ in ()).throw(RuntimeError("fallback")))
    fake_module = types.ModuleType("auralite.engine.tokenizers")
    fake_module.tokenizer_from_dict = lambda _spec: SimpleNamespace(encode=lambda text: [len(text)])
    monkeypatch.setitem(sys.modules, "auralite.engine.tokenizers", fake_module)
    worker.init_worker({"tokenizer": {}})
    assert worker.encode_task(["abc"], [False], None, "int64")[0].tolist() == [3]


def test_encode_task_requires_initialized_worker(monkeypatch):
    monkeypatch.setattr(worker, "_ENCODE", None)
    with pytest.raises(RuntimeError, match="was not initialized"):
        worker.encode_task([], [], None, "int64")


def test_bare_engine_package_registration_and_existing_package(monkeypatch):
    package_name = "auralite.engine"
    prior = sys.modules.get(package_name)
    monkeypatch.delitem(sys.modules, package_name, raising=False)
    worker._bare_engine_package()
    package = sys.modules[package_name]
    assert package.__package__ == package_name
    assert package.__path__
    worker._bare_engine_package()
    assert sys.modules[package_name] is package
    if prior is not None:
        monkeypatch.setitem(sys.modules, package_name, prior)
