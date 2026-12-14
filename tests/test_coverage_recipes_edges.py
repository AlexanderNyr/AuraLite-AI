"""Persistence and distributed-setting edge branches in Studio recipes."""
from __future__ import annotations

import pytest

from auralite.studio.recipes import (
    FineTuneSettings,
    SettingsError,
    TrainSettings,
    finetune_params,
    pretrain_params,
)


def test_finetune_settings_object_roundtrip_and_optional_limits_and_save():
    original = FineTuneSettings(method="full", max_steps=5, time_limit_min=2,
                                autosave_path="checkpoint.pt")
    assert FineTuneSettings.from_dict(original) is original
    params = finetune_params(original, "text")
    assert params["max_steps"] == 5
    assert params["time_budget_s"] == 120.0
    assert params["autosave_path"] == "checkpoint.pt"
    assert params["autosave_every"] == 1


def test_pretrain_distributed_guards_and_optional_settings(monkeypatch):
    with pytest.raises(SettingsError, match="dialogs train on this computer only"):
        pretrain_params(TrainSettings(cluster_workers=2), "dialogs")

    monkeypatch.setattr("auralite.engine.validate_params", lambda _params: [])
    params = pretrain_params(TrainSettings(use_ddp=True, cluster_workers=2,
                                           autosave_every=3, autosave_path="runs/model.pt"), "text")
    assert params["use_ddp"] is True
    assert params["cluster_workers"] == 2
    assert params["cluster_port"] == 29500
    assert params["autosave_every"] == 3
    assert params["autosave_path"] == "runs/model.pt"
