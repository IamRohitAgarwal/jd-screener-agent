"""Structured JSON logging configuration.

Call configure_logging() once at application startup (lifespan). After that,
every logger.info/warning/error call emits a single JSON line to stderr.

Pass structured context via the `extra=` parameter:
    logger.info("Pipeline starting", extra={"run_id": str(run_id)})
"""

import json
import logging
import traceback
from datetime import datetime, timezone

# Attributes that exist on every LogRecord — we don't re-emit these as extra fields.
_STDLIB_ATTRS = frozenset({
    "args", "created", "exc_info", "exc_text", "filename", "funcName",
    "levelname", "levelno", "lineno", "message", "module", "msecs", "msg",
    "name", "pathname", "process", "processName", "relativeCreated",
    "stack_info", "taskName", "thread", "threadName",
})


class _JsonFormatter(logging.Formatter):
    """Emit one compact JSON object per log line to stderr."""

    def format(self, record: logging.LogRecord) -> str:
        entry: dict = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }

        # Hoist any keys injected via extra={} into the top-level JSON object.
        for key, val in vars(record).items():
            if key not in _STDLIB_ATTRS and not key.startswith("_"):
                entry[key] = val

        if record.exc_info:
            entry["exception"] = "".join(
                traceback.format_exception(*record.exc_info)
            ).rstrip()

        return json.dumps(entry, ensure_ascii=False, default=str)


def configure_logging(log_level: str = "INFO") -> None:
    """Replace all root handlers with a single structured-JSON stderr handler.

    Safe to call multiple times (idempotent on subsequent calls with the same level).
    """
    handler = logging.StreamHandler()
    handler.setFormatter(_JsonFormatter())
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(log_level.upper())
