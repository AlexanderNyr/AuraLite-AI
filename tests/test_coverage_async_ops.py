"""Lifecycle and callback compatibility paths of the classic GUI async bridge."""
from __future__ import annotations

import queue
from types import SimpleNamespace

from auralite.gui.async_ops import TkAsyncBridge, _deliver


def test_poll_stops_rescheduling_after_root_destruction():
    bridge = TkAsyncBridge.__new__(TkAsyncBridge)
    bridge._closed = False
    bridge._scheduling = False
    bridge._polling = True
    bridge.queue = queue.Queue()
    bridge.interval_ms = 50
    bridge.root = SimpleNamespace(after=lambda *_args: (_ for _ in ()).throw(RuntimeError("closed")))
    bridge.poll()
    assert not bridge._polling
    bridge._polling = True
    bridge.stop_polling()
    assert not bridge._polling


def test_shutdown_ignores_an_already_stopped_loop():
    bridge = TkAsyncBridge.__new__(TkAsyncBridge)
    bridge._closed = False
    bridge._polling = True
    bridge.executor = SimpleNamespace(shutdown=lambda **_kwargs: None)

    class Loop:
        def stop(self):
            pass

        def call_soon_threadsafe(self, _callback):
            raise RuntimeError("loop already closed")

        def close(self):
            self.was_closed = True

    bridge.loop = Loop()
    bridge.thread = SimpleNamespace(join=lambda **_kwargs: None, is_alive=lambda: False)
    bridge.shutdown()
    assert bridge.loop.was_closed and bridge._closed


def test_deliver_retries_callbacks_that_only_accept_one_argument():
    received = []
    _deliver(lambda result: received.append(result), None, RuntimeError("failed"))
    assert received == [None]
