"""Centralised logging configuration.

Call :func:`setup_logging` once at application start-up to configure the
root logger with a consistent format and level.
"""
import logging
import os
import sys

LOG_FORMAT = (
    "%(asctime)s  %(levelname)-8s  %(name)s  %(message)s"
)
LOG_DATEFMT = "%Y-%m-%d %H:%M:%S"

_DEFAULT_LEVEL = logging.INFO


def setup_logging(level: int | str = _DEFAULT_LEVEL) -> logging.Logger:
    """Configure the root logger and return the project logger."""
    if isinstance(level, str):
        level = getattr(logging, level.upper(), _DEFAULT_LEVEL)

    # Silence verbose third-party loggers
    for noisy in ("tensorflow", "absl", "werkzeug", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter(LOG_FORMAT, LOG_DATEFMT))

    root = logging.getLogger()
    root.setLevel(level)
    # Avoid duplicate handlers if called more than once
    if not any(isinstance(h, logging.StreamHandler)
               and h.formatter is not None
               and h.formatter._style._fmt == LOG_FORMAT
               for h in root.handlers):
        root.addHandler(handler)

    return logging.getLogger("asl_translator")


def get_logger(name: str) -> logging.Logger:
    """Return a child logger for *name*."""
    return logging.getLogger(f"asl_translator.{name}")
