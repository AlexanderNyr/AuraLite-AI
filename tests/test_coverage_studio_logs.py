"""Coverage for desktop log paths and defensive exception-hook behavior."""
from __future__ import annotations

import logging
import sys
import threading
from types import SimpleNamespace

from auralite.studio import logs


def test_app_log_path_helpers_and_remove_missing_handler(tmp_path, monkeypatch):
    monkeypatch.setenv("AURALITE_HOME", str(tmp_path))
    assert logs.log_dir() == tmp_path / "logs"
    assert logs.log_path("x") == tmp_path / "logs" / "x.log"
    assert logs.output_path("x") == tmp_path / "logs" / "x-output.log"
    assert logs.faults_path("x") == tmp_path / "logs" / "x-faults.log"
    logs.remove_logging("not-configured")


def test_setup_logging_reinstalls_handler_detached_from_root(tmp_path, monkeypatch):
    monkeypatch.setenv("AURALITE_HOME", str(tmp_path))
    name = "coverage-reinstall"
    path = logs.setup_logging(name, level=logging.ERROR)
    handler = logs._handlers[str(path)]
    root = logging.getLogger()
    root.removeHandler(handler)
    try:
        assert logs.setup_logging(name, level=logging.WARNING) == path
        assert logs._handlers[str(path)] in root.handlers
        assert root.level == logging.WARNING
    finally:
        logs.remove_logging(name)


def test_main_exception_hook_keyboard_interrupt_and_callback_failure(monkeypatch, caplog):
    called = []
    original_hook = sys.excepthook
    monkeypatch.setattr(sys, "__excepthook__", lambda *args: called.append(args))
    logs.install_excepthooks(lambda exc: (_ for _ in ()).throw(RuntimeError("callback failed")))
    try:
        interrupt = KeyboardInterrupt("stop")
        sys.excepthook(KeyboardInterrupt, interrupt, None)
        assert called == [(KeyboardInterrupt, interrupt, None)]

        error = ValueError("main-thread crash")
        with caplog.at_level(logging.ERROR, logger="auralite.studio"):
            sys.excepthook(ValueError, error, None)
        assert "main-thread crash" in caplog.text
        assert "error handler failed" in caplog.text
    finally:
        sys.excepthook = original_hook


def test_thread_exception_hook_skips_exit_and_missing_value_then_catches_callback(monkeypatch, caplog):
    callback_values = []

    def callback(exc):
        callback_values.append(exc)
        raise RuntimeError("thread callback failed")

    original_hook = sys.excepthook
    original_thread_hook = threading.excepthook
    logs.install_excepthooks(callback)
    try:
        thread_hook = threading.excepthook
        thread_hook(SimpleNamespace(exc_type=SystemExit, exc_value=SystemExit(),
                                   exc_traceback=None, thread=SimpleNamespace(name="exit")))
        thread_hook(SimpleNamespace(exc_type=ValueError, exc_value=None,
                                   exc_traceback=None, thread=SimpleNamespace(name="empty")))
        assert callback_values == []

        exc = ValueError("worker crash")
        with caplog.at_level(logging.ERROR, logger="auralite.studio"):
            thread_hook(SimpleNamespace(exc_type=ValueError, exc_value=exc,
                                        exc_traceback=None, thread=SimpleNamespace(name="worker")))
        assert callback_values == [exc]
        assert "worker crash" in caplog.text
        assert "error handler failed" in caplog.text
    finally:
        sys.excepthook = original_hook
        threading.excepthook = original_thread_hook
