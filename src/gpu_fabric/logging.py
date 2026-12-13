"""Structured logging with credential redaction."""

from __future__ import annotations

import json
import logging as _logging
import sys
from datetime import UTC, datetime
from typing import Any

from gpu_fabric.security.secrets import redact_mapping, redact_text

_CONTEXT: dict[str, Any] = {}
_RESERVED = {
    "name",
    "msg",
    "args",
    "levelname",
    "levelno",
    "pathname",
    "filename",
    "module",
    "exc_info",
    "exc_text",
    "stack_info",
    "lineno",
    "funcName",
    "created",
    "msecs",
    "relativeCreated",
    "thread",
    "threadName",
    "processName",
    "process",
    "taskName",
    "message",
    "asctime",
}


def bind_context(**values: Any) -> None:
    """Bind structured fields to all subsequent log records in this process."""
    _CONTEXT.update(values)


def clear_context() -> None:
    _CONTEXT.clear()


class JsonFormatter(_logging.Formatter):
    """Emit one JSON object per line, with secrets redacted."""

    def format(self, record: _logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname.lower(),
            "logger": record.name,
            "message": redact_text(record.getMessage()),
        }
        payload.update(_CONTEXT)
        for key, value in record.__dict__.items():
            if key not in _RESERVED and not key.startswith("_"):
                payload[key] = value
        if record.exc_info:
            payload["exception"] = redact_text(self.formatException(record.exc_info))
        return json.dumps(redact_mapping(payload), sort_keys=True, default=str)


class TextFormatter(_logging.Formatter):
    def format(self, record: _logging.LogRecord) -> str:
        base = super().format(record)
        return redact_text(base)


def configure_logging(
    level: str | int = "INFO",
    *,
    json_logs: bool = False,
    stream: Any = None,
) -> None:
    """Configure the root logger.

    Safe to call multiple times; existing handlers on the root logger are
    replaced to avoid duplicate output.
    """
    if isinstance(level, str):
        level = getattr(_logging, level.upper(), _logging.INFO)
    handler = _logging.StreamHandler(stream or sys.stderr)
    if json_logs:
        handler.setFormatter(JsonFormatter())
    else:
        handler.setFormatter(TextFormatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    root = _logging.getLogger("gpu_fabric")
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level)
    root.propagate = False


def get_logger(name: str = "gpu_fabric") -> _logging.Logger:
    if not name.startswith("gpu_fabric"):
        name = f"gpu_fabric.{name}"
    return _logging.getLogger(name)
