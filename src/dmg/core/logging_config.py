"""
Structured JSON logging with request/correlation ID context propagation
across all 6 Distributed Memory Grid modules.
"""

from __future__ import annotations

import contextvars
import json
import logging
import sys
from datetime import datetime, timezone
from typing import Any, Dict, Optional

request_id_ctx: contextvars.ContextVar[str] = contextvars.ContextVar(
    "dmg_request_id", default="-"
)
correlation_id_ctx: contextvars.ContextVar[str] = contextvars.ContextVar(
    "dmg_correlation_id", default="-"
)


class StructuredJSONFormatter(logging.Formatter):
    """Formats log records as single-line JSON objects for enterprise observability."""

    def format(self, record: logging.LogRecord) -> str:
        payload: Dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "request_id": request_id_ctx.get(),
            "correlation_id": correlation_id_ctx.get(),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        extra_fields = getattr(record, "extra_fields", None)
        if isinstance(extra_fields, dict):
            payload.update(extra_fields)
        return json.dumps(payload, default=str)


def get_logger(name: str, level: Optional[int] = None) -> logging.Logger:
    """Return a structured logger configured with JSON formatting."""
    logger = logging.getLogger(name)
    if level is not None:
        logger.setLevel(level)
    elif logger.level == logging.NOTSET:
        logger.setLevel(logging.INFO)

    if not logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(StructuredJSONFormatter())
        logger.addHandler(handler)
        logger.propagate = False
    return logger
