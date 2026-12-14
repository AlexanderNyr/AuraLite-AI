"""Localized model description and defensive LoRA inspection branches."""
from __future__ import annotations

from types import SimpleNamespace


def test_model_info_localizes_label_and_special_values(monkeypatch):
    from auralite.studio import modelinfo

    monkeypatch.setattr(modelinfo, "language", lambda: "ru")
    monkeypatch.setattr(modelinfo, "tr", lambda text: f"T:{text}")
    lines = modelinfo._localize([
        "max_seq_len     : 1024 (trained length) bits/byte",
        "plain explanation",
        "  indented metadata",
    ])
    assert lines[0].startswith("T:max_seq_len   : T:1024")
    assert "T:(trained length)" in lines[0] and "T:bits/byte" in lines[0]
    assert lines[1] == "T:plain explanation" and lines[2] == "  indented metadata"


def test_merge_question_silently_handles_nf4_inspection_failure(monkeypatch):
    from auralite.engine import nf4
    from auralite.studio import modelinfo

    monkeypatch.setattr(nf4, "nf4_layers", lambda _model: (_ for _ in ()).throw(
        RuntimeError("unsupported model wrapper")))
    assert modelinfo.merge_question(SimpleNamespace(model=object())) == ""
