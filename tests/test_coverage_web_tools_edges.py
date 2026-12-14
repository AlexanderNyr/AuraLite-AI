"""Fallback-only paths for web search, local vector cache, and chunking."""
from __future__ import annotations

import builtins

from auralite import web_tools


def test_ddg_url_unwrap_parser_error_returns_original(monkeypatch):
    monkeypatch.setattr(web_tools.urllib.parse, "urlparse",
                        lambda *_args, **_kwargs: (_ for _ in ()).throw(ValueError("bad url")))
    raw = "/l/?uddg=https%3A%2F%2Fexample.com"
    assert web_tools._clean_ddg_url(raw) == raw


def test_search_fallbacks_and_stopword_only_query(monkeypatch):
    monkeypatch.setattr(web_tools, "duckduckgo_search",
                        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("offline")))
    monkeypatch.setattr(web_tools, "wikipedia_search",
                        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("offline")))
    assert web_tools.build_web_context("query") == ""
    results = [{"title": "The answer", "url": "https://example.com", "snippet": "A useful fact"}]
    assert web_tools.re_rank_snippets("the and", results) == results


def test_optional_encoder_and_invalid_vector_file_fall_back_to_hash(tmp_path, monkeypatch):
    path = tmp_path / "rag.json"
    path.write_text("{bad", encoding="utf-8")
    original = builtins.__import__

    def fail_sentence_transformers(name, *args, **kwargs):
        if name == "sentence_transformers":
            raise ImportError("optional dependency missing")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fail_sentence_transformers)
    store = web_tools.SimpleVectorStore(str(path), dim=4)
    assert store._model is None and store.items == []
    assert len(store._embed("some text")) == 4


def test_semantic_chunking_flushes_short_text_before_long_sentence():
    chunks = web_tools.semantic_chunks("one. " + "oversized sentence", chunk_chars=7, overlap=2)
    assert chunks[0] == "one."
    assert all(len(chunk) <= 7 for chunk in chunks)
