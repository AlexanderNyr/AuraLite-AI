"""Validation, bias-copy and checkpoint-shape edges for NF4 layers."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from auralite.engine.nf4 import NF4Linear, _NF4Matmul, dequantize_model_nf4, install_nf4_shells, quantize_nf4


def test_nf4_rejects_odd_or_too_small_block_sizes():
    weight = torch.ones(2, 2)
    for size in (1, 3):
        with pytest.raises(ValueError, match="even number"):
            quantize_nf4(weight, block_size=size)


def test_nf4_backward_skips_input_without_requested_gradient():
    ctx = SimpleNamespace(needs_input_grad=(False,))
    assert _NF4Matmul.backward(ctx, torch.ones(1, 2)) == (None, None)


def test_nf4_bias_dequantization_and_checkpoint_type_validation():
    model = nn.Sequential(nn.Linear(4, 3, bias=True))
    layer = NF4Linear.from_linear(model[0])
    model[0] = layer
    plain = layer.to_linear()
    assert plain.bias is not None
    assert torch.allclose(plain.bias, layer.bias)
    assert "nf4 block" in repr(layer)
    assert dequantize_model_nf4(model) == 1
    assert model[0].bias is not None and not model[0].bias.requires_grad

    invalid = nn.Sequential(nn.ReLU())
    with pytest.raises(ValueError, match="is not a linear layer"):
        install_nf4_shells(invalid, {"modules": ["0"]})
