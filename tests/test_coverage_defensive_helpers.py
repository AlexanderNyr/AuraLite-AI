"""Error/fallback branches from a few small modules, with external work mocked out."""
from __future__ import annotations

import json
from types import SimpleNamespace

import torch

from auralite.engine import profiling
from auralite.gui import i18n as gui_i18n
from auralite.gui.tabs.console import ConsoleTabMixin, tk


def test_profiler_writes_diagnostic_json_if_trace_export_fails(tmp_path, monkeypatch):
    class BrokenProfiler:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def export_chrome_trace(self, _path):
            raise OSError("trace destination is unavailable")

    monkeypatch.setattr(torch.profiler, "profile", lambda **_kwargs: BrokenProfiler())
    trace = profiling.torch_profile(lambda: None, tmp_path, "diagnostic")
    assert json.loads(trace.read_text(encoding="utf-8")) == {
        "error": "trace destination is unavailable"
    }


def test_gui_translation_retries_without_format_arguments(monkeypatch):
    calls = []

    def translate(code, text, **kwargs):
        calls.append((code, text, kwargs))
        if kwargs:
            raise ValueError("catalogue placeholder mismatch")
        return text

    monkeypatch.setattr(gui_i18n._shared, "translate", translate)
    assert gui_i18n.tr("Saved: {path}", lang="en", path="file.pt") == "Saved: {path}"
    assert len(calls) == 2 and calls[1][2] == {}


def test_console_copy_ignores_tk_clipboard_errors():
    class BrokenText:
        def get(self, *_args):
            raise tk.TclError("widget is no longer available")

    app = SimpleNamespace(console_text=BrokenText(), root=object(), status_label=object())
    ConsoleTabMixin._copy_console(app)
