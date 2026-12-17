"""Logging bridge and tee survive writes after their GUI or stream closes."""
from __future__ import annotations

import logging
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from tests._integration import require  # noqa: E402

require("PySide6.QtCore")

from auralite.studio.qt.tab_log import _QtHandler, _Tee  # noqa: E402


class BrokenSignal:
    def emit(self, _line):
        raise RuntimeError("window closed")


class BrokenStream:
    def write(self, _text):
        raise OSError("stream closed")

    def flush(self):
        raise OSError("stream closed")


def test_log_handler_and_tee_swallow_closed_bridge_and_stream_errors():
    bridge = type("Bridge", (), {"line": BrokenSignal()})()
    handler = _QtHandler(bridge)  # type: ignore[arg-type]
    handler.emit(logging.LogRecord("test", logging.ERROR, __file__, 1, "broken", (), None))

    tee = _Tee(BrokenStream(), bridge)  # type: ignore[arg-type]
    assert tee.writable()
    assert tee.write("first\r\n  \nlast") == len("first\r\n  \nlast")
    assert tee.buffer_text == "last"
    tee.flush()
