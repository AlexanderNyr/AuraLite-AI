"""Invalid arguments and optimizer-loop skips for the local 8-bit AdamW."""
from __future__ import annotations

import pytest
import torch

from auralite.engine import optim8bit
from auralite.engine.optim8bit import AdamW8bit


def test_dynamic_code_map_rejects_an_invalid_generated_map(monkeypatch):
    monkeypatch.setattr(optim8bit.torch, "tensor", lambda *_args, **_kwargs: torch.zeros(3))
    with pytest.raises(RuntimeError, match="dynamic map has 3 values"):
        optim8bit.dynamic_map(True)


def test_adamw8bit_rejects_invalid_hyperparameters_and_sparse_gradients():
    parameter = torch.nn.Parameter(torch.ones(4))
    with pytest.raises(ValueError, match="invalid AdamW8bit hyperparameters"):
        AdamW8bit([parameter], lr=-1)

    optimizer = AdamW8bit([parameter], min_8bit_size=1)
    assert optimizer.step() is None  # no gradient: skip this parameter
    parameter.grad = torch.sparse_coo_tensor(torch.tensor([[0]]), torch.tensor([1.0]), (4,))
    with pytest.raises(RuntimeError, match="does not support sparse gradients"):
        optimizer.step()


def test_adamw8bit_step_runs_closure_with_gradients_enabled():
    parameter = torch.nn.Parameter(torch.tensor([2.0]))
    optimizer = AdamW8bit([parameter], lr=0.1)

    def closure():
        loss = parameter.square().sum()
        loss.backward()
        return loss

    result = optimizer.step(closure)
    assert result.item() == pytest.approx(4.0)
    assert parameter.item() < 2.0
