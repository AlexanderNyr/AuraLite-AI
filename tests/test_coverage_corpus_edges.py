"""Empty, malformed and unusable corpus inputs."""
from __future__ import annotations

import pytest

from auralite.engine.corpus import DataFormatError, collect_files, data_kind, load_training_data


def test_corpus_rejects_empty_file_list(tmp_path):
    with pytest.raises(DataFormatError, match="no training data given"):
        collect_files([])


def test_corpus_reports_invalid_json_and_dialog_without_assistant_reply(tmp_path):
    malformed = tmp_path / "bad.json"
    malformed.write_text("{broken", encoding="utf-8")
    with pytest.raises(DataFormatError, match="not valid JSON"):
        load_training_data(malformed)

    dialog = tmp_path / "no-reply.jsonl"
    dialog.write_text('{"messages":[{"role":"user","content":"hello"}]}\n', encoding="utf-8")
    with pytest.raises(DataFormatError, match="no dialog with an assistant reply"):
        load_training_data(dialog)


def test_small_text_file_is_classified_as_text(tmp_path, monkeypatch):
    from auralite.engine import corpus

    text = tmp_path / "small.txt"
    text.write_text("hello world", encoding="utf-8")
    streamed_calls = []
    monkeypatch.setattr(corpus, "_streamed_sources", lambda *_args: streamed_calls.append(True))
    assert data_kind(text) == "text"
    assert streamed_calls == [True]
    monkeypatch.setattr(corpus, "_streamed_sources", lambda *_args: object())
    assert data_kind(text) == "big"
