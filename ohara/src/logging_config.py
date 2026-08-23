"""
Centralized loguru logging configuration.

Configures loguru as the sole logger, optionally with JSON output.
Call setup_logging() once at application startup.
"""

import sys

from loguru import logger

from src import config


def setup_logging() -> None:
    """Configure loguru as the application logger."""
    logger.remove()

    if config.LOG_JSON:
        logger.add(
            sys.stderr,
            level=config.LOG_LEVEL,
            serialize=True,
        )
    else:
        logger.add(
            sys.stderr,
            level=config.LOG_LEVEL,
            format=(
                "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
                "<level>{level: <8}</level> | "
                "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | "
                "<level>{message}</level>"
            ),
        )
