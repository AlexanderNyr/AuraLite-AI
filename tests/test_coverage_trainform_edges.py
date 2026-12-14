"""Restore uncommon engine parameters into the classic training form."""
from __future__ import annotations

from auralite.studio import trainform


def test_form_restores_tokenizer_accumulation_optimizer_and_schedule():
    form = trainform.form_from_params({
        "tokenizer_path": "/models/tokenizer.json",
        "accumulation_steps": 3,
        "optimizer": "muon",
        "lr_schedule": "cosine",
    })
    assert form["tokenizer"] == "file"
    assert form["tokenizer_path"] == "/models/tokenizer.json"
    assert form["accumulation"] == "3"
    assert form["optimizer"] == "muon"
    assert form["lr_schedule"] == "cosine"


def test_classic_config_keeps_an_explicit_lora_learning_rate():
    config = trainform.config_from_form({"lora_lr": "0.0007"})
    assert config["lora_lr"] == 0.0007
