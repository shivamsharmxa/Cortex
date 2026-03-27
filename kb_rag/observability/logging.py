"""
Structured logging configuration for kb-rag.

Configures structlog with a consistent processor chain for both
development (human-readable console output) and production (JSON lines
suitable for log aggregators such as Datadog, Loki, or CloudWatch).

Call ``configure_logging`` once at process start — it is idempotent.
"""

from __future__ import annotations

import logging
from typing import Any


def configure_logging(
    log_format: str = "console",
    log_level: str = "INFO",
) -> None:
    """Initialise structlog and the stdlib root logger.

    Args:
        log_format: ``'json'`` for machine-parseable output (production);
                    ``'console'`` for coloured human-readable output (dev).
        log_level:  Minimum log level string — ``'DEBUG'``, ``'INFO'``,
                    ``'WARNING'``, or ``'ERROR'``.
    """
    import structlog

    numeric_level = getattr(logging, log_level.upper(), logging.INFO)

    # Root stdlib logger — structlog delegates to this
    logging.basicConfig(
        level=numeric_level,
        format="%(message)s",
        force=True,
    )

    shared_processors: list[Any] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.UnicodeDecoder(),
    ]

    if log_format == "json":
        final_processor: Any = structlog.processors.JSONRenderer()
    else:
        final_processor = structlog.dev.ConsoleRenderer(
            exception_formatter=structlog.dev.plain_traceback
        )

    structlog.configure(
        processors=shared_processors + [final_processor],
        wrapper_class=structlog.make_filtering_bound_logger(numeric_level),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )
