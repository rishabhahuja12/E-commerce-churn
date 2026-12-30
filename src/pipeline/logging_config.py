"""Lightweight stdlib structured JSON logging for Retention BI V1."""
from __future__ import annotations

import json
import logging
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterator


class _JsonFormatter(logging.Formatter):
    _STANDARD_KEYS = {
        "name", "msg", "args", "levelname", "levelno", "pathname", "filename",
        "module", "exc_info", "exc_text", "stack_info", "lineno", "funcName",
        "created", "msecs", "relativeCreated", "thread", "threadName",
        "processName", "process", "message", "taskName",
    }

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "event": record.getMessage(),
        }
        for key, value in record.__dict__.items():
            if key not in self._STANDARD_KEYS and not key.startswith("_"):
                payload[key] = value
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def get_logger(name: str) -> logging.Logger:
    """Return a logger emitting single-line JSON records to stdout."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(_JsonFormatter())
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


@contextmanager
def log_duration(logger: logging.Logger, event: str, **fields: Any) -> Iterator[None]:
    """Emit a structured completion record with wall-clock duration_ms."""
    started = time.perf_counter()
    try:
        yield
    except Exception:
        duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
        logger.exception(event, extra={"status": "error", "duration_ms": duration_ms, **fields})
        raise
    else:
        duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
        logger.info(event, extra={"status": "ok", "duration_ms": duration_ms, **fields})
