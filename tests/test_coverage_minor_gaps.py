"""Small defensive branches found by the partitioned whole-package coverage sweep."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import torch

from auralite import _compat, bundle
from auralite.engine import decode_slots, losses
from auralite.engine.scheduler import CosineWarmupScheduler, WSDScheduler
from auralite.engine.sampling import SamplingParams, apply_penalties
from auralite.engine.train_control import TrainControl
from auralite.image_flow import FlowMatching
from auralite.gui.config import GuiConfig, save_config
from auralite.image_gan import GanDiscriminator, _groups
from auralite.studio import audiogen, errors, finetuneform, hardware, settings, wizardplan


def test_decode_layers_with_non_callable_modules_attribute():
    assert decode_slots.attention_layers(SimpleNamespace(modules=[])) == []


def test_linear_cross_entropy_without_autograd_skips_gradient_work():
    hidden = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    weight = torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, -1.0]])
    targets = torch.tensor([0, 1])
    loss = losses.linear_cross_entropy(hidden, weight, targets, chunk_tokens=1)
    assert torch.isfinite(loss) and loss.item() > 0


def test_save_config_wrapper_delegates_and_returns_path(tmp_path):
    path = tmp_path / "gui" / "settings.json"
    assert save_config(GuiConfig(language="ru"), path) == path
    assert GuiConfig.load(path).language == "ru"


def test_audio_preset_ignores_keys_without_a_form_field(monkeypatch):
    monkeypatch.setitem(audiogen.AUDIO_PRESETS, "__coverage_test__", {"not_a_field": 7})
    assert audiogen.preset_values("__coverage_test__") == {}


def test_memory_error_recognizes_optional_torch_error_names():
    OutOfMemoryError = type("OutOfMemoryError", (RuntimeError,), {})
    assert errors._is_memory(OutOfMemoryError("custom accelerator allocation failure"))


def test_whole_number_without_upper_bound_reports_minimum():
    try:
        finetuneform.whole("2", "epochs", low=3)
    except finetuneform.SettingsError as exc:
        assert "at least" in str(exc)
    else:
        raise AssertionError("expected SettingsError")


def test_greedy_sampling_and_penalty_for_history_with_no_valid_token_ids():
    assert SamplingParams(top_k=1).greedy
    assert SamplingParams(temperature=0.0, top_k=20).greedy
    logits = torch.tensor([0.5, 1.0])
    assert apply_penalties(logits, [-4, 7], repetition_penalty=1.2) is logits


def test_wsd_scheduler_sqrt_decay_shape():
    cosine = CosineWarmupScheduler(SimpleNamespace(param_groups=[{"lr": 1.0}]),
                                   warmup_steps=10, max_steps=100)
    assert cosine.replan(50) == 50 and cosine.warmup_steps == 5

    scheduler = WSDScheduler(SimpleNamespace(param_groups=[{"lr": 1.0}]),
                             warmup_steps=1, max_steps=10,
                             stable_ratio=0.5, min_lr_ratio=0.0, decay_type="sqrt")
    assert scheduler._scale(0.25) == 0.5


def test_gan_group_search_and_conditional_discriminator_without_label():
    assert _groups(50) == 2
    discriminator = GanDiscriminator(img_size=8, channels=1, base_channels=8,
                                     channel_mults=[1], num_res_blocks=1, num_classes=2)
    scores = discriminator(torch.randn(2, 1, 8, 8))
    assert scores.shape == (2,)


def test_bundle_path_resolution_error_falls_back_to_first_candidate(tmp_path, monkeypatch):
    candidate = tmp_path / "auralite"
    candidate.write_text("cli", encoding="utf-8")
    monkeypatch.setattr(bundle, "cli_program", lambda: tmp_path / "own")
    monkeypatch.setattr(bundle, "program_name", lambda *_args: "auralite")
    monkeypatch.setattr(Path, "resolve", lambda _self: (_ for _ in ()).throw(OSError("no resolve")))
    assert bundle.other_cli_on_path(str(tmp_path), system="linux") == candidate


def test_settings_non_object_and_unwritable_save(tmp_path, monkeypatch):
    malformed = tmp_path / "settings.json"
    malformed.write_text("[]", encoding="utf-8")
    assert settings.load_settings(malformed) == settings.StudioSettings()
    monkeypatch.setattr(settings.os, "replace", lambda *_args: (_ for _ in ()).throw(
        OSError("read-only folder")))
    assert not settings.save_settings(settings.StudioSettings(), tmp_path / "other.json")


def test_agent_form_falls_back_for_bad_timeout_and_formats_bad_results(monkeypatch):
    from auralite.studio import agentmode

    monkeypatch.setenv("AURALITE_AGENT_TOOL_TIMEOUT", "not-a-number")
    _steps, seconds = agentmode.form_defaults()
    assert seconds == agentmode.DEFAULTS["timeout"]

    class BadResult:
        success = False

        def to_text(self):
            raise RuntimeError("broken result")

    lines = agentmode.step_lines(SimpleNamespace(tool_calls=["shell"], tool_results=[BadResult()]))
    assert lines == [("→ Tool: shell", "tool"), ("[ERROR] broken result", "error")]


def test_train_control_terminal_and_resumed_eta_paths():
    idle = TrainControl(None, start_time=0, clock=lambda: 5)
    assert not idle.active
    idle.stop_reason = "already stopped"
    assert idle.after_step(1)

    resumed = TrainControl(SimpleNamespace(step_count=4), start_time=0,
                           time_budget_s=10, clock=lambda: 5)
    resumed.run_steps = 4
    resumed._steps_before = 4
    resumed.end_step = 8
    assert resumed.active and resumed.eta_seconds(default=12.0) == 12.0


def test_flow_matching_device_and_progress_stop():
    flow = FlowMatching(time_sampling="uniform")
    assert flow.to(torch.device("cpu")) is flow

    class ZeroVelocity(torch.nn.Module):
        def forward(self, images, times):
            return torch.zeros_like(images)

    count = []
    samples = flow.sample(ZeroVelocity(), n=1, channels=1, img_size=4, steps=3,
                          progress=lambda done, total: count.append((done, total)) or True)
    assert samples.shape == (1, 1, 4, 4) and count == [(1, 3)]


def test_windows_memory_probe_and_unknown_cuda_architecture(monkeypatch):
    monkeypatch.setattr(hardware.sys, "platform", "win32")
    assert hardware._memory_total("") >= 0
    assert not hardware._cuda_arch_supported(SimpleNamespace(cuda=SimpleNamespace(
        get_arch_list=lambda: ["sm_invalid", "other_80"])), 8, 0)


def test_wizard_recommendation_fallback_selection(monkeypatch):
    preset = SimpleNamespace(preset="small", params=1_000_000, memory=100,
                              fits=True, tokens_per_second=None, epoch_hours=None)
    recommendation = SimpleNamespace(presets=[preset], preset=None, warnings=[], measured=True)
    monkeypatch.setattr(wizardplan, "recommend_pretrain", lambda *_args: recommendation)
    table = wizardplan.model_table("pretrain", object(), None)
    assert table.rows and table.chosen == 0

    choice = wizardplan.choose("finetune", SimpleNamespace(options=[], settings={"epochs": 2}), 0)
    assert choice == {"base": "", "settings": {"epochs": 2}}


def test_alias_finder_declines_user_owned_old_name_and_invalid_real_spec(monkeypatch):
    finder = _compat._AliasFinder()
    user_module = SimpleNamespace()
    real_module = SimpleNamespace()
    monkeypatch.setitem(_compat.sys.modules, "gui", user_module)
    monkeypatch.setitem(_compat.sys.modules, "auralite.gui", real_module)
    assert finder.find_spec("gui.tabs") is None

    monkeypatch.setitem(_compat.sys.modules, "gui", real_module)
    monkeypatch.setattr(_compat.importlib.util, "find_spec",
                        lambda _name: (_ for _ in ()).throw(ValueError("bad module spec")))
    assert finder.find_spec("gui.tabs") is None


def test_insights_defensive_layer_count_and_two_dimensional_map():
    import numpy as np
    from auralite.studio import insights

    class BadModel:
        @property
        def layers(self):
            raise TypeError("layers is not sized")

    assert insights.layer_count(SimpleNamespace(model=BadModel())) == 0

    class Engine:
        def attention_maps(self, _text, **_kwargs):
            return np.array([[0.2, 0.8], [0.6, 0.4]])

        def encode(self, _text):
            return [3, 4]

        def decode(self, ids):
            return str(ids[0])

    matrix, labels, heads = insights.attention_view(Engine(), "hi")
    assert matrix.shape == (2, 2) and labels == ["3", "4"] and heads == 1


def test_context_window_updates_without_model_lock_and_handles_bad_tokenizer():
    from auralite.engine.context import ContextWindowMixin

    model = SimpleNamespace(context_window=None)
    model.set_context_window = lambda value: setattr(model, "context_window", value)
    engine = ContextWindowMixin()
    engine._context_window_setting = 128
    engine._native_model = lambda: model
    engine.set_context_window(64)
    assert model.context_window == 64

    class BrokenTokenizer:
        def decode(self, _ids):
            raise UnicodeError("decoder failed")

    engine.tokenizer, engine.vocab_size = BrokenTokenizer(), 4
    assert engine._token_byte_lengths() is None


def test_basic_and_torch_backends_expose_streaming_health_and_encoding():
    from auralite.engine.backends import BaseBackend, TorchBackend

    class EchoBackend(BaseBackend):
        name = "echo"

        def generate(self, prompt, **kwargs):
            return prompt + kwargs.get("suffix", "")

    assert list(EchoBackend().generate_streaming("hi", suffix="!")) == ["hi!"]
    assert EchoBackend().health() == {"backend": "echo", "ok": True}
    engine = SimpleNamespace(encode=lambda text: [ord(c) for c in text], model=None)
    assert TorchBackend(engine).encode("hi") == [104, 105]


def test_vllm_backend_with_mocked_optional_dependency(monkeypatch):
    import sys
    import types
    from auralite.engine.backends import VLLMBackend

    class SamplingParams:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class LLM:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def generate(self, prompts, params):
            if self.kwargs.get("empty"):
                return []
            return [SimpleNamespace(outputs=[SimpleNamespace(text=prompts[0] + str(params.kwargs))])]

    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(LLM=LLM,
                                                                    SamplingParams=SamplingParams))
    backend = VLLMBackend("model", dtype="half")
    assert backend.generate("hello", temperature=0.5) == "hello{'temperature': 0.5}"
    assert VLLMBackend("model", empty=True).generate("hello") == ""
