"""Serialization and validation edge cases for shared Studio settings files."""
from __future__ import annotations

import json

import pytest

from auralite.studio.settingsfile import SETTINGS_FORMAT, read_settings, write_settings


def test_write_read_settings_roundtrip_defaults_and_extra_fields(tmp_path):
    path = str(tmp_path / "設定.json")
    assert write_settings(path, "train", {"epochs": 3, "名前": "モデル"}, None, base="model.pt") == path
    raw = tmp_path.joinpath("設定.json").read_text(encoding="utf-8")
    assert "名前" in raw
    doc = read_settings(path, "train")
    assert doc == {
        "format": SETTINGS_FORMAT,
        "version": 1,
        "tab": "train",
        "settings": {"epochs": 3, "名前": "モデル"},
        "data": [],
        "base": "model.pt",
    }

    write_settings(path, "chat", {"temperature": 0.5}, ["a.jsonl"], marker=True)
    assert read_settings(path, "chat")["data"] == ["a.jsonl"]
    assert read_settings(path, "chat")["marker"] is True


def test_read_settings_rejects_non_mapping_or_wrong_format(tmp_path):
    path = tmp_path / "wrong.json"
    for content in ("[]", "null", json.dumps({"format": "other", "tab": "train"})):
        path.write_text(content, encoding="utf-8")
        with pytest.raises(ValueError, match="is not a settings file"):
            read_settings(str(path), "train")


def test_read_settings_requires_matching_tab_and_propagates_io_errors(tmp_path):
    path = tmp_path / "settings.json"
    write_settings(str(path), "train", {})
    with pytest.raises(ValueError, match="holds settings of the train tab, not of the chat tab"):
        read_settings(str(path), "chat")
    with pytest.raises(FileNotFoundError):
        read_settings(str(tmp_path / "missing.json"), "train")
    path.write_text("not json", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        read_settings(str(path), "train")
