"""Recommendation text branches for long durations and constrained hardware."""
from __future__ import annotations

from types import SimpleNamespace

from auralite.studio import advisor
from auralite.studio.advisor import ModelFit, PresetFit, Recommendation
from auralite.studio.hardware import Hardware


def test_duration_and_preset_recommendation_text_edges():
    assert advisor._hours_text(None) == "?"
    assert "days" in advisor._hours_text(72)
    hw = Hardware(memory_total=8 << 30)
    rec = Recommendation("pretrain", hw, budget=4 << 30,
                         preset=PresetFit("tiny", 100_000, 1 << 30, True, None, 72))
    assert any("one pass over the data" in line for line in rec.lines())


def test_finetune_tight_multilingual_warning_branches(monkeypatch):
    model = next(m for m in advisor.CATALOG if not m.multilingual)
    fit = ModelFit(model=model, method="lora", memory=7 << 30, fits=True,
                   checkpointing=False, tokens_per_second=10, hours=1, tokens=100,
                   tight=True)
    monkeypatch.setattr(advisor, "_best_method", lambda *_args, **_kwargs: fit)
    hw = Hardware(memory_total=16 << 30, memory_available=12 << 30, gflops=100)
    data = SimpleNamespace(ok=True, tokens=100, script="cyrillic", kind="text",
                           longest_tokens=50, bytes=1000, records=1)
    recommendation = advisor.recommend_finetune(hw, data, models=[model])
    text = " ".join(recommendation.warnings)
    assert "fits only just" in text
    assert "no multilingual model" in text


def test_pretrain_warns_when_smallest_preset_does_not_fit(monkeypatch):
    monkeypatch.setattr(advisor, "_preset_fit",
                        lambda name, *_args, **_kwargs: PresetFit(name, 100_000, 9 << 30,
                                                                  False, None, None))
    recommendation = advisor.recommend_pretrain(Hardware(memory_total=8 << 30))
    assert any("even the" in warning and "needs about" in warning
               for warning in recommendation.warnings)
