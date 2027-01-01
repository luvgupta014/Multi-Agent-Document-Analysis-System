"""
Logging configuration for the RAG system.

Call setup_logging() once at the start of each service entry-point. Level, folder,
rotation, retention and JSON output come from the `observability` settings.
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from loguru import logger

from rag_system.settings import Settings, get_settings

if TYPE_CHECKING:
    from loguru import Logger

# {extra[request_id]} is the API's X-Request-ID (Task 4), or "-" outside a request.
_FILE_FORMAT = (
    "{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {extra[request_id]} | "
    "{name}:{function}:{line} - {message}"
)


def setup_logging(service_name: str = "app", settings: Settings | None = None) -> Logger:
    """
    Configure loguru for a service.

    Args:
        service_name: Used as the log filename prefix.
        settings:     Settings to use; defaults to get_settings().
    """
    obs = (settings or get_settings()).observability
    obs.log_dir.mkdir(parents=True, exist_ok=True)
    logger.remove()
    logger.configure(extra={"request_id": "-"})

    fmt = (
        "<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | {extra[request_id]} | "
        "<cyan>{name}</cyan> - {message}"
    )

    logger.add(sys.stderr, level=obs.log_level, format=fmt, colorize=True)

    logger.add(
        obs.log_dir / f"{service_name}.log",
        rotation=obs.log_rotation,
        retention=obs.log_retention,
        level="DEBUG",
        format=_FILE_FORMAT,
        serialize=obs.json_logs,
        enqueue=True,
    )

    logger.add(
        obs.log_dir / f"{service_name}_errors.log",
        rotation=obs.log_rotation,
        retention="30 days",
        level="ERROR",
        format=_FILE_FORMAT,
        serialize=obs.json_logs,
        enqueue=True,
    )

    return logger
