"""Optional-import and plotting branches of the classic GUI visualization helpers."""
from __future__ import annotations

import builtins

import numpy as np
import pytest

from auralite.gui import visualizations


class AxisStub:
    def clear(self):
        pass

    def __getattr__(self, _name):
        return lambda *_args, **_kwargs: None


def test_matplotlib_import_failure_is_optional(monkeypatch):
    original = builtins.__import__

    def fail_matplotlib(name, *args, **kwargs):
        if name == "matplotlib":
            raise RuntimeError("broken optional install")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fail_matplotlib)
    assert not visualizations.available()


def test_attention_validation_mean_loss_legend_and_empty_token_label():
    axis = AxisStub()
    visualizations.plot_attention_heatmap(axis, np.ones((2, 3, 3)))
    with pytest.raises(ValueError, match="attention map"):
        visualizations.plot_attention_heatmap(axis, np.ones((3,)))
    visualizations.plot_loss_curve(axis, [1.0, 0.5], [1.2, 0.7])
    assert visualizations._visible("") == "∅"
