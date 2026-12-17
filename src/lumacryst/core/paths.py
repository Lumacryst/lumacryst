"""Per-user directories for configuration, logs and caches (platform-appropriate)."""

from __future__ import annotations

import os
from pathlib import Path

from platformdirs import PlatformDirs

APP_NAME = "LumaCryst"
APP_AUTHOR = "LumaCryst"

_dirs = PlatformDirs(APP_NAME, APP_AUTHOR)


def config_dir() -> Path:
    return Path(_dirs.user_config_dir)


def log_dir() -> Path:
    return Path(_dirs.user_log_dir)


def cache_dir() -> Path:
    """``LUMACRYST_CACHE_DIR`` overrides it (tests, portable installs)."""
    root = os.environ.get("LUMACRYST_CACHE_DIR")
    return Path(root) if root else Path(_dirs.user_cache_dir)


def data_dir() -> Path:
    """Per-user data (recovery copies of unsaved tabs). ``LUMACRYST_DATA_DIR``
    overrides it (tests, portable installs)."""
    root = os.environ.get("LUMACRYST_DATA_DIR")
    return Path(root) if root else Path(_dirs.user_data_dir)


def redact_home(text: str) -> str:
    """Replace the user's home directory with ``~`` so reports don't leak usernames."""
    home = str(Path.home())
    if not home or home in ("/", "\\"):
        return text
    out = text.replace(home, "~")
    # Windows paths may appear with forward slashes too.
    return out.replace(home.replace("\\", "/"), "~")
