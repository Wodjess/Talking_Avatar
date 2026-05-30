"""Centralised logging setup.

A single ``setup_logging`` call configures the root logger with a compact,
greppable line format that includes a per-task ``job_id`` when available.
The pipeline logs each stage (validate -> tts -> lipsync -> mux) so progress
and failures are traceable end to end.
"""
from __future__ import annotations

import logging
import os
import sys


class JobIdFilter(logging.Filter):
    """Inject a ``job_id`` attribute so the format string never KeyErrors."""

    def filter(self, record: logging.LogRecord) -> bool:
        if not hasattr(record, "job_id"):
            record.job_id = "-"
        return True


_CONFIGURED = False


def setup_logging(level: str | None = None) -> None:
    global _CONFIGURED
    if _CONFIGURED:
        return

    log_level = (level or os.getenv("LOG_LEVEL", "INFO")).upper()
    handler = logging.StreamHandler(sys.stdout)
    handler.addFilter(JobIdFilter())
    handler.setFormatter(
        logging.Formatter(
            fmt="%(asctime)s %(levelname)-7s [%(name)s] [job=%(job_id)s] %(message)s",
            datefmt="%Y-%m-%dT%H:%M:%S",
        )
    )

    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(log_level)

    # Tame noisy third-party loggers.
    for noisy in ("uvicorn.access", "celery.worker.strategy"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    _CONFIGURED = True


def get_logger(name: str, job_id: str | None = None) -> logging.LoggerAdapter:
    """Return a logger adapter that stamps every record with ``job_id``."""
    return logging.LoggerAdapter(logging.getLogger(name), {"job_id": job_id or "-"})
