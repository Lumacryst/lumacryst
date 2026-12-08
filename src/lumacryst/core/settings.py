"""Persistent user settings (a small JSON file in the per-user config directory).

Holds choices that outlive a session, such as where the user's VASP POTCAR library is.
``LUMACRYST_CONFIG_DIR`` overrides the location (tests, portable installs).
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

from lumacryst.core.paths import config_dir

log = logging.getLogger(__name__)

FILE_NAME = "settings.json"


def settings_path() -> Path:
    root = os.environ.get("LUMACRYST_CONFIG_DIR")
    return (Path(root) if root else config_dir()) / FILE_NAME


def load() -> dict[str, Any]:
    path = settings_path()
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as e:  # unreadable or corrupt: start afresh, keep the file
        log.warning("Ignoring settings file %s: %s", path, e)
        return {}


def get(key: str, default: Any = None) -> Any:
    return load().get(key, default)


def set(key: str, value: Any) -> None:
    data = load()
    if value is None:
        data.pop(key, None)
    else:
        data[key] = value
    path = settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(path)  # atomic: a crash never leaves half a file


#: Settings that are how the app looks, as opposed to things the user pointed it to
#: (a POTCAR library, an API key) or told it (crash reporting, disabled plugins).
APPEARANCE = ("style", "theme", "ribbon_labels", "language")
BACKUP_NAME = "settings.backup.json"


def reset(everything: bool = False) -> list[str]:
    """Put settings back to their defaults; returns the names that were removed.

    By default only the appearance goes (drawing style, canvas, colours, theme, ribbon
    labels, language). ``everything`` also forgets the POTCAR folder, API keys, recent
    files and the rest. The file as it was is kept beside it as
    ``settings.backup.json``, so a reset can be taken back by hand.
    """
    data = load()
    gone = sorted(data) if everything else sorted(k for k in data if k in APPEARANCE)
    if not gone:
        return []
    path = settings_path()
    path.with_name(BACKUP_NAME).write_text(
        json.dumps(data, indent=2, sort_keys=True), encoding="utf-8"
    )
    kept = {k: v for k, v in data.items() if k not in gone}
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(kept, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(path)
    return gone
