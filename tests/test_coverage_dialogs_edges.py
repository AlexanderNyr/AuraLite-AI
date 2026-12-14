"""Malformed and atypical dialog-record fallbacks."""
from __future__ import annotations

import pytest


def test_content_and_message_normalization_reject_bad_values():
    from auralite.engine import dialogs

    assert dialogs._content_text(None) == ""
    assert dialogs._content_text(["a", {"text": "b"}, {"type": "image", "text": "ignored"}]) == "ab"
    assert dialogs._content_text(42) is None
    assert dialogs._messages(["not a message"], "role", "content") is None
    assert dialogs._messages([{"role": "user", "content": object()}], "role", "content") is None
    assert dialogs.dialog_from_record(42) is None
    assert dialogs.dialog_from_record({"unrelated": True}) is None


def test_dialog_render_rejects_a_template_with_a_broken_assistant_frame(monkeypatch):
    from auralite.engine import dialogs

    monkeypatch.setitem(dialogs.CHAT_TEMPLATES["chatml"], "assistant", "broken{assistant}frame")
    with pytest.raises(ValueError, match="replies are not written"):
        dialogs._render_parts([{"role": "assistant", "content": "hello"}], "chatml")
