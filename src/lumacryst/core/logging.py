"""Session logging to a rotating file in the user's log directory."""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

from lumacryst.core.paths import log_dir

LOG_FILENAME = "lumacryst.log"
_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"


def log_file(directory: Path | None = None) -> Path:
    return (directory or log_dir()) / LOG_FILENAME


def setup_logging(level: int = logging.INFO, directory: Path | None = None) -> Path:
    """Attach a rotating file handler to the ``lumacryst`` logger. Idempotent."""
    path = log_file(directory)
    path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("lumacryst")
    logger.setLevel(level)
    for h in logger.handlers:
        if isinstance(h, RotatingFileHandler) and Path(h.baseFilename) == path:
            return path
    handler = RotatingFileHandler(path, maxBytes=2_000_000, backupCount=3, encoding="utf-8")
    handler.setFormatter(logging.Formatter(_FORMAT))
    logger.addHandler(handler)
    return path


def recent_log_lines(n: int = 200, directory: Path | None = None) -> list[str]:
    """Return the last ``n`` lines of the current log file (empty if none)."""
    path = log_file(directory)
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        lines = fh.read().splitlines()
    return lines[-n:]
