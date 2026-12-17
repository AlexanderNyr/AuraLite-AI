"""Line-by-line coverage for auralite/engine/_legacy.py (the 100 % gate).

Every test pins the branch named in its docstring: optional-dependency
guards (HF, chat module, GGUF), error paths (torch.compile, DDP, RNG restore,
NF4, quantization) and the delegation wrappers. Fakes stand in for runtimes
that cannot exist here (CUDA, llama.cpp streams, lm-eval); the real tiny
checkpoint covers the native-model paths.
"""
from __future__ import annotations

import ctypes
import importlib
import os
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import auralite.engine._legacy as legacy
from auralite.chat_interface import ChatHistory, ChatMessage
from auralite.engine._legacy import AuraLiteEngine


def _gguf_model_path() -> Path:
    """The tiny gguf file the suite downloads (repo checkout or CI)."""
    return Path(__file__).resolve().parents[1] / ".gguf" / "stories260K.gguf"


# ---------------------------------------------------------------------------
# module-level guards (bad env, import fallbacks, thread configuration)
# ---------------------------------------------------------------------------

def test_lazy_optimizer_bytes_falls_back_on_a_bad_env(monkeypatch):
    monkeypatch.setenv("AURALITE_LAZY_STATE_MB", "not-a-number")
    assert legacy._lazy_optimizer_bytes() == 256 << 20


def test_reload_with_broken_optional_imports_takes_the_fallback_branches():
    """187-191 / 200-207: the ImportError fallbacks of hf_integration and
    chat_interface run only when those imports fail; a reload with stubbed
    modules exercises them, then the module dictionary is restored verbatim
    so every identity check in the suite keeps seeing the original objects."""
    orig_hf = sys.modules.get("auralite.hf_integration")
    orig_chat = sys.modules.get("auralite.chat_interface")
    snapshot = dict(legacy.__dict__)
    try:
        sys.modules["auralite.hf_integration"] = types.ModuleType("auralite.hf_integration")
        sys.modules["auralite.chat_interface"] = types.ModuleType("auralite.chat_interface")
        importlib.reload(legacy)
        assert legacy.HAS_HF_SUPPORT is False
        assert legacy.HuggingFaceProxy is None
        assert legacy.HFNotAvailableError is Exception
        assert legacy.create_hf_proxy is None
        assert legacy.HAS_CHAT_SUPPORT is False
        assert legacy.ChatMessage is None
        assert legacy.CHAT_TEMPLATES == {}
        assert legacy.get_stop_tokens("chatml") == []
    finally:
        if orig_hf is None:
            sys.modules.pop("auralite.hf_integration", None)
        else:
            sys.modules["auralite.hf_integration"] = orig_hf
        if orig_chat is None:
            sys.modules.pop("auralite.chat_interface", None)
        else:
            sys.modules["auralite.chat_interface"] = orig_chat
        legacy.__dict__.clear()
        legacy.__dict__.update(snapshot)
    assert legacy.HAS_HF_SUPPORT is True
    assert legacy.AuraLiteEngine is snapshot["AuraLiteEngine"]


def test_configure_cpu_threads_swallows_a_torch_failure(monkeypatch):
    def boom(_n):
        raise RuntimeError("threads already started")
    monkeypatch.setattr(torch, "set_num_threads", boom)
    intra, inter = legacy.configure_cpu_threads()
    assert isinstance(intra, int) and isinstance(inter, int)


# ---------------------------------------------------------------------------
# __init__: CUDA tuning + torchrun/DDP auto-detection
# ---------------------------------------------------------------------------

def test_init_applies_cuda_tuning_and_ddp_from_the_environment(monkeypatch):
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    set_devices = []
    monkeypatch.setattr(torch.cuda, "set_device", set_devices.append)
    monkeypatch.setattr(legacy.dist, "init_process_group", lambda **kw: None)

    class _NoTf32:
        @property
        def allow_tf32(self):
            return False

        @allow_tf32.setter
        def allow_tf32(self, _value):
            raise AttributeError("torch built without tf32")
    monkeypatch.setattr(torch.backends.cuda, "matmul", _NoTf32())
    engine = AuraLiteEngine()
    assert engine.is_distributed is True
    assert engine.world_size == 1 and engine.local_rank == 0
    assert set_devices == [0]
    assert engine.device.type == "cuda"
    assert torch.backends.cudnn.benchmark is True


def test_init_ddp_failure_is_logged_and_ignored(monkeypatch):
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)

    def boom(**_kw):
        raise RuntimeError("no rendezvous here")
    monkeypatch.setattr(legacy.dist, "init_process_group", boom)
    engine = AuraLiteEngine()
    assert engine.is_distributed is False


# ---------------------------------------------------------------------------
# stop-string helpers
# ---------------------------------------------------------------------------

def test_resolve_stop_strings_swallows_a_broken_template_lookup(monkeypatch):
    def boom(_template):
        raise RuntimeError("no templates")
    monkeypatch.setattr(legacy, "get_stop_tokens", boom)
    assert AuraLiteEngine._resolve_stop_strings(None, None, "chatml") == []  # type: ignore[arg-type]


def test_stop_token_ids_skips_strings_that_fail_to_encode():
    class BadEncode:
        def encode(self, _s):
            raise ValueError("cannot encode")
    assert AuraLiteEngine._stop_token_ids(BadEncode(), ["x", "y"]) == set()  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# generate_chat: module guard, history shapes, GGUF and HF branches
# ---------------------------------------------------------------------------

def test_generate_chat_without_the_chat_module_raises(monkeypatch):
    monkeypatch.setattr(legacy, "HAS_CHAT_SUPPORT", False)
    with pytest.raises(RuntimeError, match="chat_interface"):
        AuraLiteEngine().generate_chat([{"role": "user", "content": "hi"}])


class _FakeGGUFChat:
    use_chat_completion = True

    def create_chat_completion(self, messages, **kw):
        self.messages = messages
        self.kw = kw
        return {"choices": [{"message": {"content": "  hi  "},
                             "finish_reason": "stop"}]}


def test_generate_chat_gguf_takes_a_history_that_is_not_a_list():
    engine = AuraLiteEngine()
    engine.backend = "gguf"
    fake = _FakeGGUFChat()
    engine.model = fake  # type: ignore[assignment]
    stats = {}
    history = (ChatMessage(role="user", content="hello"),)
    out = engine.generate_chat(history, stats=stats)
    assert out == "hi"
    assert fake.messages is history          # 663: chat_messages = messages
    assert stats["finish_reason"] == "stop"  # 681


class _BrokenGGUFChat:
    use_chat_completion = True

    def create_chat_completion(self, messages, **kw):
        return {}


def test_generate_chat_gguf_survives_a_malformed_result():
    engine = AuraLiteEngine()
    engine.backend = "gguf"
    engine.model = _BrokenGGUFChat()  # type: ignore[assignment]
    assert engine.generate_chat([{"role": "user", "content": "x"}]) == ""


class _FakeHFProxy:
    def generate(self, prompt, **kw):
        self.kwargs = kw
        return prompt + "answer"


def test_generate_chat_hf_min_p_and_prompt_stripping():
    engine = AuraLiteEngine()
    engine.backend = "huggingface"
    proxy = _FakeHFProxy()
    engine.hf_proxy = proxy  # type: ignore[assignment]
    out = engine.generate_chat([{"role": "user", "content": "hi"}], min_p=0.05)
    assert out == "answer"
    assert proxy.kwargs["min_p"] == 0.05     # 704


# ---------------------------------------------------------------------------
# generate_chat_streaming / _generate_chat_streaming_raw
# ---------------------------------------------------------------------------

def test_streaming_response_format_reaches_the_hf_grammar_check():
    engine = AuraLiteEngine()
    engine.backend = "huggingface"
    engine.hf_proxy = _FakeHFProxy()  # type: ignore[assignment]
    with pytest.raises(ValueError):          # structured_check refuses HF
        next(engine.generate_chat_streaming(
            [{"role": "user", "content": "hi"}],
            response_format={"type": "json_object"}))


def test_raw_chat_streaming_requires_the_chat_module(monkeypatch):
    monkeypatch.setattr(legacy, "HAS_CHAT_SUPPORT", False)
    engine = AuraLiteEngine()
    with pytest.raises(RuntimeError, match="chat_interface"):
        next(engine._generate_chat_streaming_raw(
            [{"role": "user", "content": "x"}]))


class _HFStreamWorks:
    def generate_streaming(self, prompt, **kw):
        self.kwargs = kw
        yield "Hel"
        yield "lo"
        yield "!!"


def test_streaming_hf_history_system_prompt_callback_and_stop():
    engine = AuraLiteEngine()
    engine.backend = "huggingface"
    proxy = _HFStreamWorks()
    engine.hf_proxy = proxy  # type: ignore[assignment]
    history = ChatHistory.from_list([{"role": "user", "content": "q"}])
    pieces = list(engine.generate_chat_streaming(
        history, system_prompt="sys", stop_tokens=["!!"], min_p=0.05,
        on_token=lambda _t: None))
    assert "".join(pieces) == "Hello"
    assert proxy.kwargs["min_p"] == 0.05     # 915-916


class _HFStreamTail:
    def generate_streaming(self, prompt, **kw):
        yield "ST"                            # a prefix of the stop string


def test_streaming_hf_yields_the_buffer_left_at_the_end():
    engine = AuraLiteEngine()
    engine.backend = "huggingface"
    engine.hf_proxy = _HFStreamTail()  # type: ignore[assignment]
    pieces = list(engine.generate_chat_streaming(
        [{"role": "user", "content": "q"}], stop_tokens=["STOP"]))
    assert pieces == ["ST"]                   # 924-925


class _HFStreamFallback:
    def generate_streaming(self, prompt, **kw):
        raise RuntimeError("streaming unsupported")

    def generate(self, prompt, **kw):
        return prompt                         # empty continuation


def test_streaming_hf_falls_back_and_skips_empty_pieces():
    engine = AuraLiteEngine()
    engine.backend = "huggingface"
    engine.hf_proxy = _HFStreamFallback()  # type: ignore[assignment]
    pieces = list(engine.generate_chat_streaming(
        [{"role": "user", "content": "hi"}]))
    assert pieces == []                       # 782 + 928-931


class _GGUFStreamWorks:
    use_chat_completion = True

    def create_chat_completion(self, messages, **kw):
        def chunks():
            yield {"choices": [{"delta": {}, "finish_reason": "length"}]}
            yield {"choices": [{"delta": {"content": "ok STOP"}}]}
        return chunks()


def test_streaming_gguf_records_finish_reason_and_stops():
    engine = AuraLiteEngine()
    engine.backend = "gguf"
    engine.model = _GGUFStreamWorks()  # type: ignore[assignment]
    stats = {}
    pieces = list(engine.generate_chat_streaming(
        [{"role": "user", "content": "q"}], stop_tokens=["STOP"], stats=stats))
    assert "".join(pieces) == "ok"
    assert stats["finish_reason"] == "stop"   # 882 + 889-891


class _GGUFStreamBroken:
    use_chat_completion = True

    def create_chat_completion(self, messages, **kw):
        def chunks():
            yield "not-a-dict"                # chunk["choices"] raises
            yield {"choices": [{"delta": {"content": "ST"}}]}
        return chunks()


def test_streaming_gguf_skips_bad_chunks_and_flushes_the_tail():
    engine = AuraLiteEngine()
    engine.backend = "gguf"
    engine.model = _GGUFStreamBroken()  # type: ignore[assignment]
    pieces = list(engine.generate_chat_streaming(
        [{"role": "user", "content": "q"}], stop_tokens=["STOP"]))
    assert pieces == ["ST"]                   # 892-893 + 895


def test_native_streaming_returns_before_zero_tokens(fresh_trained_engine):
    engine = fresh_trained_engine
    out = list(engine.generate_chat_streaming(
        [{"role": "user", "content": "hi"}], max_new_tokens=0))
    assert out == []                          # 937


def test_native_streaming_breaks_on_a_stop_token(fresh_trained_engine, monkeypatch):
    engine = fresh_trained_engine
    stop_char = next(ch for ch in "abcdefghijklmnopqrstuvwxyz"
                     if len(engine.encode(ch)) == 1)
    stop_id = engine.encode(stop_char)[0]

    def fake_iter(_ids, _length, _sp, **_kw):
        yield stop_id
    monkeypatch.setattr(engine, "_iter_token_ids", fake_iter)
    out = list(engine.generate_chat_streaming(
        [{"role": "user", "content": "hi"}], max_new_tokens=4,
        stop_tokens=[stop_char]))
    assert out == []                          # 950-951


class _DecoderTail:
    def __init__(self, step_value, flush_value):
        self._step = step_value
        self._flush = flush_value

    def step(self, _tok):
        return self._step

    def flush(self):
        return self._flush


def test_native_streaming_flush_yields_the_decoded_tail(fresh_trained_engine, monkeypatch):
    engine = fresh_trained_engine

    def fake_iter(_ids, _length, _sp, **_kw):
        yield 999
    monkeypatch.setattr(engine, "_iter_token_ids", fake_iter)
    monkeypatch.setattr(engine, "_stream_decoder",
                        lambda _ids: _DecoderTail("", "T"))
    out = list(engine.generate_chat_streaming(
        [{"role": "user", "content": "hi"}], max_new_tokens=4,
        stop_tokens=["xyz"]))
    assert out == ["T"]                       # 966


def test_native_streaming_yields_the_held_prefix_at_the_end(fresh_trained_engine, monkeypatch):
    engine = fresh_trained_engine

    def fake_iter(_ids, _length, _sp, **_kw):
        yield 999
    monkeypatch.setattr(engine, "_iter_token_ids", fake_iter)
    monkeypatch.setattr(engine, "_stream_decoder",
                        lambda _ids: _DecoderTail("xy", ""))
    out = list(engine.generate_chat_streaming(
        [{"role": "user", "content": "hi"}], max_new_tokens=4,
        stop_tokens=["xyz"]))
    assert out == ["xy"]                      # 968


# ---------------------------------------------------------------------------
# Hugging Face helpers: guards, dtype, hub delegation, evaluation
# ---------------------------------------------------------------------------

def test_load_hf_model_without_support_raises(monkeypatch):
    monkeypatch.setattr(legacy, "HAS_HF_SUPPORT", False)
    with pytest.raises(legacy.HFNotAvailableError):
        AuraLiteEngine().load_hf_model("some/model")


class _FakeHFLoadProxy:
    tokenizer = None

    def load_model(self, name, **kw):
        self.loaded = (name, kw)

    def apply_lora(self, **kw):
        self.lora = kw


def test_load_hf_model_maps_the_dtype_name():
    engine = AuraLiteEngine()
    proxy = _FakeHFLoadProxy()
    engine.hf_proxy = proxy  # type: ignore[assignment]
    engine.load_hf_model("m", torch_dtype="float16")
    assert proxy.loaded[1]["torch_dtype"] is torch.float16   # 1128


def test_hf_helpers_refuse_a_native_engine():
    engine = AuraLiteEngine()
    with pytest.raises(ValueError): engine.apply_lora_to_hf()       # 1190
    with pytest.raises(ValueError): engine.finetune_hf(["text"])    # 1220
    with pytest.raises(ValueError): engine.save_hf_lora("x")        # 1254
    with pytest.raises(ValueError): engine.load_hf_lora("x")        # 1260
    with pytest.raises(ValueError): engine.push_hf_model_to_hub("r")  # 1275-1276


def test_finetune_hf_needs_at_least_one_text():
    engine = AuraLiteEngine()
    engine.backend = "huggingface"
    engine.hf_proxy = _FakeHFLoadProxy()  # type: ignore[assignment]
    with pytest.raises(ValueError, match="non-empty"):
        engine.finetune_hf([])             # 1231


class _FakeHFHubProxy(_FakeHFLoadProxy):
    def push_to_hub(self, **kw):
        self.pushed = kw


def test_push_to_hub_and_hub_load_delegate_to_the_proxy():
    engine = AuraLiteEngine()
    engine.backend = "huggingface"
    proxy = _FakeHFHubProxy()
    engine.hf_proxy = proxy  # type: ignore[assignment]
    engine.push_hf_model_to_hub("user/repo", commit_message="msg")   # 1277
    assert proxy.pushed["repo_id"] == "user/repo"
    engine.load_hf_model_from_hub("user/other")                      # 1290
    assert proxy.loaded[0] == "user/other"


def test_evaluate_model_returns_the_harness_result(monkeypatch):
    import auralite.evaluation as evaluation

    class _Eval:
        def __init__(self, _engine):
            pass

        def evaluate(self, **kw):
            return {"acc": 0.5}
    monkeypatch.setattr(evaluation, "EvaluationEngine", _Eval)
    assert AuraLiteEngine().evaluate_model(tasks="arc_easy") == {"acc": 0.5}


def test_evaluate_model_propagates_a_missing_harness(monkeypatch):
    import auralite.evaluation as evaluation

    class _Eval:
        def __init__(self, _engine):
            pass

        def evaluate(self, **kw):
            raise evaluation.LMEvalNotAvailableError("no lm-eval")
    monkeypatch.setattr(evaluation, "EvaluationEngine", _Eval)
    with pytest.raises(evaluation.LMEvalNotAvailableError):
        AuraLiteEngine().evaluate_model()


# ---------------------------------------------------------------------------
# GGUF helpers: delegation, generate_text branches
# ---------------------------------------------------------------------------

class _GGUFLogLike:
    def loglikelihood_rolling(self, _text):
        return -1.5


def test_gguf_loglikelihood_rolling_delegates():
    engine = AuraLiteEngine()
    engine.backend = "gguf"
    engine.model = _GGUFLogLike()  # type: ignore[assignment]
    assert engine.gguf_loglikelihood_rolling("text") == -1.5   # 1347


def test_gguf_generate_text_requires_a_gguf_model():
    with pytest.raises(ValueError, match="GGUF"):
        AuraLiteEngine()._gguf_generate_text("p")              # 1369


class _GGUFChatGen:
    use_chat_completion = True

    def create_chat_completion(self, messages, **kw):
        return {"choices": [{"message": {"content": "y"},
                             "finish_reason": "stop"}]}


class _GGUFChatBroken:
    use_chat_completion = True

    def create_chat_completion(self, messages, **kw):
        return {}


class _GGUFPlainBroken:
    use_chat_completion = False

    def create_completion(self, prompt, **kw):
        return {}


def test_gguf_generate_text_chat_path_writes_the_finish_reason(monkeypatch):
    monkeypatch.setattr(legacy, "is_gguf_like", lambda _m: True)
    engine = AuraLiteEngine()
    engine.model = _GGUFChatGen()  # type: ignore[assignment]
    stats = {}
    assert engine._gguf_generate_text("prompt", stats=stats) == "prompty"
    assert stats["finish_reason"] == "stop"                     # 1381


def test_gguf_generate_text_chat_path_survives_a_bad_result(monkeypatch):
    monkeypatch.setattr(legacy, "is_gguf_like", lambda _m: True)
    engine = AuraLiteEngine()
    engine.model = _GGUFChatBroken()  # type: ignore[assignment]
    assert engine._gguf_generate_text("prompt") == "prompt"     # 1382-1383


def test_gguf_generate_text_completion_path_survives_a_bad_result(monkeypatch):
    monkeypatch.setattr(legacy, "is_gguf_like", lambda _m: True)
    engine = AuraLiteEngine()
    engine.model = _GGUFPlainBroken()  # type: ignore[assignment]
    assert engine._gguf_generate_text("prompt") == "prompt"     # 1395-1396


# ---------------------------------------------------------------------------
# compile / inference-compile paths
# ---------------------------------------------------------------------------

def test_compile_failure_reraises_when_the_cache_cannot_roll_back(fresh_trained_engine):
    engine = fresh_trained_engine
    engine._compiled_inference_model = object()  # type: ignore[assignment]

    def bad_truncate(_pos):
        raise ValueError("no rollback")
    engine.model.truncate_cache = bad_truncate   # type: ignore[attr-defined]
    exc = RuntimeError("compile blew up")
    with pytest.raises(RuntimeError) as ei:
        engine._eager_after_compile_failure(exc, (), {"use_cache": True})
    assert ei.value is exc                       # 1478-1479


def test_accepts_logits_to_keep_survives_an_uninspectable_forward():
    engine = AuraLiteEngine()
    engine.model = SimpleNamespace(forward=42)   # type: ignore[assignment]
    assert engine._accepts_logits_to_keep() is False   # 1492-1493


def test_enable_inference_compile_returns_early_when_already_compiled(fresh_trained_engine):
    engine = fresh_trained_engine
    engine._compiled_inference_model = object()  # type: ignore[assignment]
    assert engine.enable_inference_compile() == float(
        getattr(engine, "_compile_seconds", 0.0))       # 1515


def test_enable_inference_compile_debug_env_and_compile_failure(fresh_trained_engine, monkeypatch):
    engine = fresh_trained_engine
    monkeypatch.setenv("AURALITE_COMPILE_DEBUG", "1")

    def boom(*_a, **_kw):
        raise RuntimeError("no compiler")
    monkeypatch.setattr(torch, "compile", boom)
    assert engine.enable_inference_compile() == 0.0     # 1519 + 1523-1525


def test_enable_inference_compile_warmup_failure_returns_zero(fresh_trained_engine, monkeypatch):
    engine = fresh_trained_engine
    monkeypatch.setattr(torch, "compile",
                        lambda _model, **_kw: object())

    def boom_prefill(_tokens):
        raise RuntimeError("warmup failed")
    monkeypatch.setattr(engine, "_prefill", boom_prefill)
    assert engine.enable_inference_compile() == 0.0     # 1538-1541


def test_native_model_is_none_when_an_hf_proxy_is_set(fresh_trained_engine):
    engine = fresh_trained_engine
    engine.hf_proxy = object()  # type: ignore[assignment]
    assert engine._native_model() is None               # 1561


# ---------------------------------------------------------------------------
# attention_maps / token_frequencies guards
# ---------------------------------------------------------------------------

def test_attention_maps_refuses_hf_backends(fresh_trained_engine):
    engine = fresh_trained_engine
    engine.hf_proxy = object()  # type: ignore[assignment]
    with pytest.raises(RuntimeError, match="native"):
        engine.attention_maps("text", layer=0)          # 1608


def test_attention_maps_needs_transformer_layers():
    engine = AuraLiteEngine()
    engine.model = torch.nn.Linear(4, 4)  # type: ignore[assignment]
    with pytest.raises(RuntimeError, match="layers"):
        engine.attention_maps("text", layer=0)          # 1612


def test_attention_maps_reports_a_layer_that_did_not_capture(fresh_trained_engine):
    engine = fresh_trained_engine

    class _NoCapture(torch.nn.Module):
        layers = [object()]

        def forward(self, x, capture=None):
            return x
    engine.model = _NoCapture()  # type: ignore[assignment]
    with pytest.raises(RuntimeError, match="capture"):
        engine.attention_maps("hello", layer=0)         # 1633


def test_token_frequencies_requires_a_tokenizer():
    engine = AuraLiteEngine()
    with pytest.raises(ValueError, match="tokenizer"):
        engine.token_frequencies("abc")                 # 1662


def test_compile_for_inference_survives_a_failing_dynamo_reset(monkeypatch):
    engine = AuraLiteEngine()
    engine.model = torch.nn.Linear(2, 2)  # type: ignore[assignment]

    def boom_compile(*_a, **_kw):
        raise RuntimeError("no compiler")
    monkeypatch.setattr(torch, "compile", boom_compile)

    def boom_reset():
        raise RuntimeError("dynamo broken")
    monkeypatch.setattr(torch._dynamo, "reset", boom_reset)
    assert engine.compile_for_inference() is False      # 1701-1702


# ---------------------------------------------------------------------------
# checkpoint save/load: guards, atomic write, gguf env, RNG, INT8
# ---------------------------------------------------------------------------

def test_save_model_without_a_model_raises():
    with pytest.raises(ValueError):
        AuraLiteEngine().save_model("x.pt")             # 1733


def test_save_model_cleans_up_when_torch_save_fails(fresh_trained_engine, tmp_path, monkeypatch):
    engine = fresh_trained_engine

    def boom(*_a, **_kw):
        raise OSError("disk full")
    monkeypatch.setattr(torch, "save", boom)

    def boom_unlink(_path):
        raise OSError("busy")
    monkeypatch.setattr(os, "unlink", boom_unlink)
    target = tmp_path / "broken.pt"
    with pytest.raises(OSError, match="disk full"):
        engine.save_model(str(target))                  # 1809-1814
    assert not target.exists()


def test_v2181_entries_is_empty_without_a_native_model():
    assert AuraLiteEngine()._v2181_entries() == {}     # 1865


def test_resume_optimizer_from_file_without_a_source():
    assert AuraLiteEngine()._resume_optimizer_from_file() is None   # 1919


def test_resume_optimizer_from_file_ignores_a_missing_file(tmp_path):
    engine = AuraLiteEngine()
    engine._resume_optimizer_file = (str(tmp_path / "gone.pt"), 1, 2)
    assert engine._resume_optimizer_from_file() is None             # 1923-1924


def test_load_model_reads_the_gguf_environment(monkeypatch):
    path = _gguf_model_path()
    if not path.is_file():
        pytest.skip("the tiny gguf model is not downloaded")
    monkeypatch.setenv("AURALITE_GGUF_N_CTX", "512")
    monkeypatch.setenv("AURALITE_GGUF_N_GPU_LAYERS", "0")
    monkeypatch.setenv("AURALITE_GGUF_N_THREADS", "1")
    monkeypatch.setenv("AURALITE_GGUF_N_BATCH", "256")
    monkeypatch.setenv("AURALITE_GGUF_USE_CHAT", "1")
    monkeypatch.setenv("AURALITE_GGUF_USE_MMAP", "0")
    engine = AuraLiteEngine()
    engine.load_model(str(path))                        # 1953-1968
    assert engine.backend == "gguf"
    assert engine.is_gguf_model()


def _ckpt_with_rng(trained_ckpt_path, tmp_path, name, mutate):
    ckpt = torch.load(trained_ckpt_path, map_location="cpu",
                      weights_only=False)
    rng = dict(ckpt.get("rng_state") or {})
    mutate(rng)
    ckpt["rng_state"] = rng
    dst = tmp_path / name
    torch.save(ckpt, dst)
    return str(dst)


def test_load_model_restores_the_cuda_rng_state(trained_ckpt_path, tmp_path, monkeypatch):
    dst = _ckpt_with_rng(trained_ckpt_path, tmp_path, "rng_cuda.pt",
                         lambda rng: rng.__setitem__("cuda", [b"fake"]))
    engine = AuraLiteEngine()          # device chosen before the patch
    applied = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "set_rng_state_all", applied.append)
    engine.load_model(dst)             # 2074
    assert applied and applied[0] == [b"fake"]
    assert engine.model is not None


def test_load_model_logs_a_failed_rng_restore(trained_ckpt_path, tmp_path, monkeypatch):
    dst = _ckpt_with_rng(trained_ckpt_path, tmp_path, "rng_bad.pt",
                         lambda rng: rng.setdefault("torch",
                                                    torch.get_rng_state()))

    def boom(_state):
        raise RuntimeError("bad rng")
    monkeypatch.setattr(torch, "set_rng_state", boom)
    engine = AuraLiteEngine()
    engine.load_model(dst)             # 2079-2080
    assert engine.model is not None


def test_load_model_skips_int8_when_the_device_is_not_cpu(trained_ckpt_path, monkeypatch):
    class _FakeCudaDevice:
        type = "cuda"
    engine = AuraLiteEngine()
    engine.device = _FakeCudaDevice()  # type: ignore[assignment]
    real_load = legacy._safe_torch_load

    def cpu_load(path, map_location=None, **kw):
        return real_load(path, map_location="cpu", **kw)
    monkeypatch.setattr(legacy, "_safe_torch_load", cpu_load)
    monkeypatch.setattr(torch.nn.Module, "to",
                        lambda self, *_a, **_kw: self)
    engine.load_model(trained_ckpt_path, cpu_quantize=True)   # 2088
    assert engine.model is not None


def test_load_model_keeps_fp32_when_int8_quantization_fails(trained_ckpt_path, monkeypatch):
    engine = AuraLiteEngine()

    def boom(*_a, **_kw):
        raise RuntimeError("quant failed")
    monkeypatch.setattr(engine, "quantize_model", boom)
    engine.load_model(trained_ckpt_path, cpu_quantize=True)   # 2093-2094
    assert engine.model is not None


# ---------------------------------------------------------------------------
# import / unload / NF4 / export / benchmark guards
# ---------------------------------------------------------------------------

def test_import_hf_model_drops_the_compiled_model_first(monkeypatch):
    import auralite.engine.hf_models as hf_models

    class _Imported(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = torch.nn.Embedding(10, 4)

    class _Result:
        model = _Imported()
        tokenizer = None
        chat_template = "chatml"
        source = {"origin": "test"}
        info = {"architecture": "tiny"}

    monkeypatch.setattr(hf_models, "import_hf",
                        lambda _source, **kw: _Result())
    engine = AuraLiteEngine()
    engine._compiled_inference_model = object()  # type: ignore[assignment]
    engine.import_hf_model("some/model")                # 2119
    assert engine._compiled_inference_model is None
    assert engine.vocab_size == 10


def test_unload_model_drops_compiled_and_survives_a_libc_failure(monkeypatch):
    engine = AuraLiteEngine()
    engine._compiled_inference_model = object()  # type: ignore[assignment]
    engine.model = torch.nn.Linear(2, 2)  # type: ignore[assignment]

    def boom(_name):
        raise OSError("no libc")
    monkeypatch.setattr(ctypes, "CDLL", boom)
    engine.unload_model()                               # 2149 + 2177-2178
    assert engine.model is None


def test_quantize_nf4_requires_a_native_model():
    with pytest.raises(ValueError, match="native"):
        AuraLiteEngine().quantize_nf4()                 # 2191


def test_quantize_nf4_refuses_models_with_lora_adapters(monkeypatch):
    class _FakeBase:
        pass
    monkeypatch.setattr(legacy, "ModernTransformer", _FakeBase)
    engine = AuraLiteEngine()
    engine.model = _FakeBase()  # type: ignore[assignment]
    engine.model.lora_adapters = [object()]  # type: ignore[attr-defined]
    with pytest.raises(ValueError, match="LoRA"):
        engine.quantize_nf4()                           # 2193


def test_quantize_nf4_returns_zero_when_already_quantized(monkeypatch):
    import auralite.engine.nf4 as nf4

    class _FakeBase:
        pass
    monkeypatch.setattr(legacy, "ModernTransformer", _FakeBase)
    monkeypatch.setattr(nf4, "nf4_layers", lambda _m: [1])
    engine = AuraLiteEngine()
    engine.model = _FakeBase()  # type: ignore[assignment]
    assert engine.quantize_nf4() == 0                   # 2195


def test_quantize_nf4_drops_compiled_inference_first(monkeypatch):
    import auralite.engine.nf4 as nf4

    class _FakeBase:
        pass
    monkeypatch.setattr(legacy, "ModernTransformer", _FakeBase)
    monkeypatch.setattr(nf4, "nf4_layers", lambda _m: [])
    monkeypatch.setattr(nf4, "quantize_model_nf4",
                        lambda _m, **kw: 7)
    engine = AuraLiteEngine()
    engine.model = _FakeBase()  # type: ignore[assignment]
    engine._compiled_inference_model = object()  # type: ignore[assignment]
    assert engine.quantize_nf4() == 7                   # 2197


def test_export_hf_model_requires_a_native_model():
    with pytest.raises(ValueError, match="native"):
        AuraLiteEngine().export_hf_model("out_dir")     # 2205


def test_benchmark_quantization_delegates(monkeypatch):
    import auralite.quantization as quantization

    class _QE:
        def benchmark(self, *a, **kw):
            return ("fast", "slow")
    monkeypatch.setattr(quantization, "QuantizationEngine", _QE)
    out = AuraLiteEngine().benchmark_quantization(
        object(), object(), "text")                     # 2286-2288
    assert out == ("fast", "slow")


def test_save_quantized_model_without_a_model_raises():
    with pytest.raises(ValueError):
        AuraLiteEngine().save_quantized_model("x.pt")   # 2298
