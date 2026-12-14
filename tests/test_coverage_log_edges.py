"""Logging bridge and tee survive writes after their GUI or stream closes."""
from __future__ import annotations

import logging

from auralite.studio.qt.tab_log import _QtHandler, _Tee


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
    handler = _QtHandler(bridge)
    handler.emit(logging.LogRecord("test", logging.ERROR, __file__, 1, "broken", (), None))

    tee = _Tee(BrokenStream(), bridge)
    assert tee.writable()
    assert tee.write("first\r\n  \nlast") == len("first\r\n  \nlast")
    assert tee.buffer_text == "last"
    tee.flush()
