"""Uninitialized and reset averages for asynchronous loss telemetry."""
from __future__ import annotations

import torch

from auralite.engine.bookkeeper import AsyncBookkeeper


def test_bookkeeper_empty_averages_and_reset_clear_all_state():
    bookkeeper = AsyncBookkeeper(lag_steps=0)
    assert bookkeeper.get_avg_losses() == (0.0, 0.0, 0.0)
    assert bookkeeper.get_total_avg_losses() == (0.0, 0.0, 0.0)

    bookkeeper.submit_losses(torch.tensor(3.0), torch.tensor(2.0), torch.tensor(1.0))
    bookkeeper.submit_grad_norm(torch.tensor(0.5), step=1)
    bookkeeper.process_ready_items()
    assert bookkeeper.get_total_avg_losses() == (3.0, 2.0, 1.0)
    bookkeeper.reset()

    assert bookkeeper.loss_queue == []
    assert bookkeeper.grad_norm_queue == []
    assert bookkeeper.get_avg_losses() == (0.0, 0.0, 0.0)
    assert bookkeeper.get_total_avg_losses() == (0.0, 0.0, 0.0)
