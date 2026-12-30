"""Recovering unsaved tabs after a crash (R31).

While LumaCryst runs, every tab with unsaved changes is written a few seconds after
each change, and every two minutes, as a project file (A07) into a folder of its own
for this run, with a ``manifest.json`` naming each tab. The folder holds an
operating-system lock for as long as the run lives: the lock goes when the process
ends, however it ends, so a folder whose lock can be taken belongs to a run that did
not close properly. A clean exit deletes its
folder. At the next start such folders are offered back.

Data files are embedded in the recovery project only up to ``EMBED_LIMIT`` (100 MB);
larger data are linked where they are, as the project format allows, so a two-minute
autosave never copies gigabytes of trajectory.

Headless: the window (``gui/main_window.py``) drives it with a timer.
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

EVERY = 120  # seconds between autosaves
SOON = 3  # seconds after a change before its copy is written
EMBED_LIMIT = 100e6
MANIFEST = "manifest.json"
LOCK = "running.lock"


def root() -> Path:
    """Where recovery folders live (``LUMACRYST_DATA_DIR`` overrides it)."""
    from lumacryst.core.paths import data_dir

    return data_dir() / "recovery"


# ------------------------------------------------------------------- process locks
def _lock(handle) -> bool:
    """Take an exclusive, non-blocking lock on an open file; False if another process
    holds it."""
    try:
        if os.name == "nt":
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:
        return False


def _unlock(handle) -> None:
    with contextlib.suppress(OSError):
        if os.name == "nt":
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _is_alive(folder: Path) -> bool:
    """True while the run that owns ``folder`` holds its lock."""
    path = folder / LOCK
    if not path.is_file():
        return False
    try:
        with open(path, "r+b") as handle:
            if _lock(handle):
                _unlock(handle)
                return False
            return True
    except OSError:  # unreadable: leave it alone
        return True


# ----------------------------------------------------------------- this run's folder
@dataclass
class Entry:
    key: str
    title: str
    file: str  # the recovery project, in the folder
    project_path: str | None  # the project the tab was saved as, if any
    source: str | None  # the file the tab came from, if any
    saved_at: float


class Autosave:
    """This run's recovery folder, made on the first save."""

    def __init__(self, base: Path | None = None):
        self._base = base
        self.folder: Path | None = None
        self._handle = None
        self._entries: dict[str, Entry] = {}
        self._saved: dict[str, object] = {}  # key -> what was saved (to skip repeats)

    def _open(self) -> Path:
        if self.folder is not None:
            return self.folder
        base = self._base or root()
        base.mkdir(parents=True, exist_ok=True)
        name = time.strftime("%Y%m%d-%H%M%S") + f"-{os.getpid()}-{id(self) % 10000:04d}"
        folder = base / name
        folder.mkdir()
        self._handle = open(folder / LOCK, "w+b")  # noqa: SIM115 (held while running)
        self._handle.write(b"L")
        self._handle.flush()
        _lock(self._handle)
        self.folder = folder
        return folder

    def save(self, key: str, state, view: dict, title: str, project_path=None,
             token=None) -> bool:  # fmt: skip
        """Write one tab; ``token`` (anything comparable, e.g. the pipeline state and
        style) skips the write when the tab has not changed since its last save.
        Returns whether a file was written."""
        from lumacryst.core.storage import is_remote
        from lumacryst.io import project

        if token is not None and self._saved.get(key) == token:
            return False
        folder = self._open()
        # A file on a network drive is linked, not copied: reading it again here would
        # hold up the window a few seconds after every edit.
        far = any(is_remote(ref) for ref in project.referenced_files(state))
        embed = not far and project.embedded_size(state) <= EMBED_LIMIT
        file = f"tab-{key}{project.EXTENSION}"
        partial = folder / f"tab-{key}.part{project.EXTENSION}"
        project.save(partial, state, view, embed=embed)
        os.replace(partial, folder / file)  # never a half-written recovery file
        source = getattr(getattr(state, "source", None), "path", None)
        self._entries[key] = Entry(key, title, file, str(project_path) if project_path else None,
                                   str(source) if source else None, time.time())  # fmt: skip
        self._saved[key] = token
        self._write_manifest()
        return True

    def forget(self, key: str) -> None:
        """A tab saved by the user, or closed: its recovery copy goes."""
        entry = self._entries.pop(key, None)
        self._saved.pop(key, None)
        if entry is not None and self.folder is not None:
            with contextlib.suppress(OSError):
                (self.folder / entry.file).unlink()
            self._write_manifest()

    def keys(self) -> set[str]:
        return set(self._entries)

    def _write_manifest(self) -> None:
        data = {"pid": os.getpid(), "tabs": [e.__dict__ for e in self._entries.values()]}
        text = json.dumps(data, indent=2)
        tmp = self.folder / (MANIFEST + ".part")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, self.folder / MANIFEST)

    def close(self) -> None:
        """A clean exit: nothing to recover."""
        if self._handle is not None:
            _unlock(self._handle)
            with contextlib.suppress(OSError):
                self._handle.close()
            self._handle = None
        if self.folder is not None:
            shutil.rmtree(self.folder, ignore_errors=True)
            self.folder = None
        self._entries.clear()
        self._saved.clear()


# ---------------------------------------------------------- after a run that crashed
@dataclass
class Orphan:
    folder: Path
    entries: list[Entry] = field(default_factory=list)

    @property
    def saved_at(self) -> float:
        return max((e.saved_at for e in self.entries), default=0.0)

    def path(self, entry: Entry) -> Path:
        return self.folder / entry.file


def _unlisted(folder: Path) -> list[Entry]:
    """The tabs found in a folder that has no readable list of them."""
    from lumacryst.io.project import EXTENSION

    return [
        Entry(p.stem[4:], f"Tab {p.stem[4:]}", p.name, None, None, p.stat().st_mtime)
        for p in sorted(folder.glob(f"tab-*{EXTENSION}"))
        if not p.stem.endswith(".part")
    ]


def orphans(base: Path | None = None) -> list[Orphan]:
    """Recovery folders of runs that did not close properly, newest first. Only
    folders that hold no tab are cleared away."""
    base = base or root()
    if not base.is_dir():
        return []
    found = []
    for folder in sorted(p for p in base.iterdir() if p.is_dir()):
        if _is_alive(folder):
            continue
        try:
            data = json.loads((folder / MANIFEST).read_text(encoding="utf-8"))
            entries = [Entry(**e) for e in data.get("tabs", [])]
        except (FileNotFoundError, ValueError, TypeError, AttributeError):
            entries = _unlisted(folder)  # the list is gone or damaged, the tabs may not be
        except OSError:  # held by another program for now: offered at the next start
            continue
        entries = [e for e in entries if (folder / e.file).is_file()]
        if not entries:
            shutil.rmtree(folder, ignore_errors=True)
            continue
        found.append(Orphan(folder, entries))
    return sorted(found, key=lambda o: o.saved_at, reverse=True)


def discard(orphan: Orphan) -> None:
    shutil.rmtree(orphan.folder, ignore_errors=True)
