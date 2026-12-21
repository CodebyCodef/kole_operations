"""Logging to ``%LOCALAPPDATA%\\OtoKoleLocal\\OtoKole_log.txt``.

Every pipeline stage logs its duration. When a carve "looks wrong" on a client
machine, that log is the only evidence available.
"""

from __future__ import annotations

import logging
import sys
import time
from contextlib import contextmanager
from logging.handlers import RotatingFileHandler

from ..config import LOG_PATH

__all__ = ["setup_logging", "get_logger", "timed"]

_FORMAT = "%(asctime)s  %(levelname)-7s %(name)-18s %(message)s"


def setup_logging(verbose: bool = False) -> None:
    root = logging.getLogger()
    if root.handlers:
        return

    root.setLevel(logging.DEBUG if verbose else logging.INFO)
    formatter = logging.Formatter(_FORMAT, datefmt="%Y-%m-%d %H:%M:%S")

    file_handler = RotatingFileHandler(LOG_PATH, maxBytes=2_000_000,
                                       backupCount=2, encoding="utf-8")
    file_handler.setFormatter(formatter)
    root.addHandler(file_handler)

    if verbose:
        stream = logging.StreamHandler(sys.stderr)
        stream.setFormatter(formatter)
        root.addHandler(stream)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


@contextmanager
def timed(logger: logging.Logger, label: str):
    """Log how long a block took. Leaves the exception to the caller."""
    start = time.perf_counter()
    try:
        yield
    finally:
        logger.info("%s took %.2f s", label, time.perf_counter() - start)
