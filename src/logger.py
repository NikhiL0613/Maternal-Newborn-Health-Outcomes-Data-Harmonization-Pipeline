"""Structured logging for the pipeline using loguru."""

import sys
from loguru import logger

# Remove default handler
logger.remove()

# Console handler — clean, colored output
logger.add(
    sys.stdout,
    format="<green>{time:HH:mm:ss}</green> | <level>{level:<8}</level> | <cyan>{module}</cyan>:<cyan>{function}</cyan> — <level>{message}</level>",
    level="INFO",
    colorize=True,
)

# File handler — full debug log
logger.add(
    "outputs/pipeline.log",
    format="{time:YYYY-MM-DD HH:mm:ss} | {level:<8} | {module}:{function}:{line} — {message}",
    level="DEBUG",
    rotation="10 MB",
    retention="30 days",
)


def get_logger():
    return logger
