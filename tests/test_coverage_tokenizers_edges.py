"""Empty special-token and no-merge tokenizer paths."""
from __future__ import annotations

import pytest

from auralite.engine.tokenizers import BPETokenizer, CharTokenizer, _special_regex


def test_empty_special_tokens_and_empty_character_streams():
    assert _special_regex([]) is None
    chars = CharTokenizer()
    assert list(chars._special_segments("")) == []
    assert list(chars._special_segments("plain")) == [("plain", None)]
    assert list(chars.iter_encode("")) == [([], 0)]
    with pytest.raises(ValueError, match="cannot be empty"):
        chars.add_special_tokens([""])


def test_bpe_training_stops_when_base_alphabet_fills_requested_vocab():
    tokenizer = BPETokenizer()
    tokenizer.train("a", vocab_size=2)
    assert tokenizer.train_stats["merges"] == 0
    assert tokenizer.vocab_size == 2
