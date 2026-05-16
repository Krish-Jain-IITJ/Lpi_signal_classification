# src/utils/logger.py
"""
Centralised logging utility for the LPI Signal Classification project.

Purpose:
    Provides a factory function ``get_logger`` that returns a configured
    :class:`logging.Logger` instance.  All project modules call this instead of
    configuring loggers manually, guaranteeing consistent formatting and a
    single log file regardless of how many modules are active.

DRDO Deliverable: All modules (infrastructure utility).

Inputs:  module name (str), optional log-level override (str)
Outputs: :class:`logging.Logger`
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Optional

# --------------------------------------------------------------------------- #
_FMT = "%(asctime)s [%(levelname)-8s] %(name)s: %(message)s"
_DATE_FMT = "%Y-%m-%d %H:%M:%S"
_LOG_DIR = Path("logs")
_LOG_FILE = _LOG_DIR / "lpi_project.log"
_INITIALISED = False


def _bootstrap() -> None:
    """Initialise the root logger once (idempotent)."""
    global _INITIALISED  # noqa: PLW0603
    if _INITIALISED:
        return
    _LOG_DIR.mkdir(parents=True, exist_ok=True)

    root = logging.getLogger()
    if root.handlers:          # already configured (e.g. by Lightning / pytest)
        _INITIALISED = True
        return

    root.setLevel(logging.DEBUG)

    # Console handler — INFO and above
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter(_FMT, datefmt=_DATE_FMT))
    root.addHandler(ch)

    # File handler — DEBUG and above
    fh = logging.FileHandler(_LOG_FILE, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter(_FMT, datefmt=_DATE_FMT))
    root.addHandler(fh)

    _INITIALISED = True


def get_logger(name: str, level: Optional[str] = None) -> logging.Logger:
    """Return a named logger for *name*.

    Parameters
    ----------
    name:
        Logger name — pass ``__name__`` from the calling module.
    level:
        Optional override (e.g. ``"DEBUG"``).  If *None* the root level is
        inherited.

    Returns
    -------
    logging.Logger
    """
    _bootstrap()
    logger = logging.getLogger(name)
    if level is not None:
        logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    return logger


# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    log = get_logger(__name__, "DEBUG")
    log.debug("Debug message")
    log.info("Info message")
    log.warning("Warning message")
    log.error("Error message")
    print(f"Log file written to: {_LOG_FILE.resolve()}")
