"""Defensive and representation branches of the Qwen3.5 linear-attention block."""
from __future__ import annotations

import pytest
import torch


def test_linear_attention_rejects_incompatible_heads_and_has_no_fixed_window():
    from auralite.engine.linear_attention import GatedDeltaNet

    with pytest.raises(ValueError, match="multiple"):
        GatedDeltaNet(8, num_k_heads=2, num_v_heads=3, k_head_dim=4, v_head_dim=4)
    layer = GatedDeltaNet(8, num_k_heads=1, num_v_heads=1, k_head_dim=4, v_head_dim=4)
    assert layer.attention_window() is None
    assert "k_heads=1" in layer.extra_repr() and "conv=4" in layer.extra_repr()


def test_linear_attention_discards_cache_with_a_different_batch(monkeypatch):
    from auralite.engine import linear_attention

    def fake_chunk(query, _key, value, _g, _beta, initial_state=None):
        assert initial_state is None
        batch, length, heads, value_dim = value.shape
        return torch.zeros_like(value), torch.zeros(batch, heads, 4, value_dim)

    monkeypatch.setattr(linear_attention, "chunk_gated_delta_rule", fake_chunk)
    layer = linear_attention.GatedDeltaNet(8, num_k_heads=1, num_v_heads=1,
                                          k_head_dim=4, v_head_dim=4)
    layer._length = 1
    layer._state = torch.zeros(2, 1, 4, 4)
    result = layer(torch.randn(1, 1, 8), start_pos=1, use_cache=True)
    assert result.shape == (1, 1, 8) and layer.cache_length == 2
