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
