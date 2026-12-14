"""Small uncovered branches in shared logging configuration helpers."""
from __future__ import annotations

import logging

from auralite.engine.logging_utils import (
    DynamicStreamHandler,
    attach_handler,
    canonical_level,
    engine_logging,
    logger_name_for,
    reset_engine_logging,
)


def test_names_environment_and_handler_level(monkeypatch):
    assert logger_name_for() == "auralite"
    assert logger_name_for("") == "auralite"
    assert logger_name_for("engine") == "auralite"
    assert logger_name_for("hf") == "auralite.hf"

    monkeypatch.setenv("AURALITE_LOG_LEVEL", "debug")
    assert canonical_level() == "DEBUG"
    handler = DynamicStreamHandler("stdout", level=logging.WARNING)
    assert handler.level == logging.WARNING
    assert "stdout" in repr(handler)


def test_engine_logging_configures_level_on_existing_handler():
    logger = logging.getLogger("auralite")
    reset_engine_logging(level=logging.INFO)
    handler = logger.handlers[0]
    assert engine_logging(level=logging.ERROR, stream_name="stdout") is logger
    assert logger.level == logging.ERROR
    assert logger.handlers == [handler]
    reset_engine_logging()


def test_attach_handler_replace_append_and_optional_level():
    name = "auralite.coverage.attach"
    logger = logging.getLogger(name)
    for existing in list(logger.handlers):
        logger.removeHandler(existing)
    first = logging.NullHandler()
    second = logging.NullHandler()
    third = logging.NullHandler()
    try:
        assert attach_handler(name, first) is logger
        assert logger.handlers == [first]
        attach_handler(name, second, level="WARNING")
        assert logger.handlers == [first, second]
        assert logger.level == logging.WARNING
        attach_handler(name, third, level=logging.ERROR, replace=True)
        assert logger.handlers == [third]
        assert logger.level == logging.ERROR
    finally:
        logger.handlers.clear()
