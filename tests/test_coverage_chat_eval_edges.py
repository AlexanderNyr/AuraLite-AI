"""Chat-evaluation early exits for incompatible templates and empty encoded replies."""
from __future__ import annotations

from types import SimpleNamespace

import torch


def test_reply_loss_skips_dialogs_without_two_encoded_tokens(monkeypatch):
    from auralite.engine import chat_eval

    assert chat_eval.reply_loss(SimpleNamespace(default_chat_template="unknown"), []) is None
    monkeypatch.setattr(chat_eval, "encode_dialog", lambda *_args: ([1], [chat_eval.IGNORE_INDEX]))
    engine = SimpleNamespace(default_chat_template="chatml", model=torch.nn.Linear(1, 1),
                             tokenizer=object())
    assert chat_eval.reply_loss(engine, [[{"role": "assistant", "content": "x"}]]) is None


def test_reply_bits_per_byte_rejects_unknown_template_and_skips_missing_reply():
    from auralite.engine.chat_eval import reply_bits_per_byte

    assert reply_bits_per_byte(SimpleNamespace(default_chat_template="unknown"), []) is None
    engine = SimpleNamespace(default_chat_template="chatml", model=torch.nn.Linear(1, 1))
    assert reply_bits_per_byte(engine, [[{"role": "user", "content": "question"}]]) is None


def test_reply_bits_per_byte_skips_a_reply_that_encodes_to_nothing():
    from auralite.engine.chat_eval import reply_bits_per_byte

    engine = SimpleNamespace(default_chat_template="chatml", model=torch.nn.Linear(1, 1),
                             encode=lambda _text: [], decode=lambda _ids: "")
    dialog = [[{"role": "user", "content": "question"},
               {"role": "assistant", "content": "answer"}]]
    assert reply_bits_per_byte(engine, dialog) is None


def test_engine_chat_eval_requires_a_loaded_model():
    from auralite.engine.chat_eval import ChatEvalMixin

    try:
        ChatEvalMixin().evaluate_chat([])
    except ValueError as exc:
        assert str(exc) == "no model is loaded"
    else:
        raise AssertionError("expected an unloaded-model error")
