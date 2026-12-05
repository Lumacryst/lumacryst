"""The files opened lately, remembered between sessions (A08).

Kept in the settings file as a list of absolute paths, newest first. Nothing here
touches Qt: the list is ordinary data, so the CLI and the tests can read it too.

A path that has since been deleted or unmounted stays in the list rather than being
dropped silently — a file on a network share is not gone just because the share is
not mounted this morning — but ``exists`` lets the menu show it greyed out.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from lumacryst.core import settings

log = logging.getLogger(__name__)

#: How many files to remember. Ten fills a menu without burying the rest of it.
LIMIT = 10
#: The settings key.
KEY = "recent_files"


@dataclass(frozen=True)
class Recent:
    """One remembered file."""

    path: Path
    #: False when the file is not there now (deleted, or a share not mounted).
    exists: bool

    @property
    def label(self) -> str:
        """What the menu shows: the name, with its folder when that is not obvious."""
        parent = self.path.parent.name
        return f"{self.path.name} — {parent}" if parent else self.path.name


def entries(limit: int = LIMIT) -> list[Recent]:
    """The remembered files, newest first."""
    found: list[Recent] = []
    for text in settings.get(KEY, []) or []:
        if not isinstance(text, str):
            continue
        path = Path(text)
        if any(r.path == path for r in found):
            continue
        found.append(Recent(path=path, exists=_exists(path)))
        if len(found) >= limit:
            break
    return found


def remember(path: str | Path) -> list[Recent]:
    """Put a file at the top of the list and save it."""
    resolved = _resolve(path)
    kept = [str(resolved)]
    kept += [str(r.path) for r in entries(limit=LIMIT * 2) if r.path != resolved]
    settings.set(KEY, kept[:LIMIT])
    return entries()


def forget(path: str | Path) -> list[Recent]:
    """Drop one file from the list."""
    resolved = _resolve(path)
    kept = [str(r.path) for r in entries(limit=LIMIT * 2) if r.path != resolved]
    settings.set(KEY, kept)
    return entries()


def clear() -> None:
    settings.set(KEY, None)


def _resolve(path: str | Path) -> Path:
    try:
        return Path(path).expanduser().resolve()
    except OSError:  # a path on a share that is not answering
        return Path(path).expanduser().absolute()


def _exists(path: Path) -> bool:
    try:
        return path.exists()
    except OSError:  # a dead mount raises rather than answering False
        return False
