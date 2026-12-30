"""A copy on this computer of a trajectory that lives on a slow drive (A05, A09).

The index pass reads such a file once, from its first byte to its last, so the copy
costs no extra traffic: every block is written down as it goes by. A frame the pass has
been past is then read from here, and the next time the same file is opened (same size,
same time of change) nothing but that check goes over the network.

Copies live in the cache folder, readable by this user only. They go when they have not
been used for :data:`KEEP_DAYS` days, or, oldest first, when together they pass
:data:`TOTAL_LIMIT`. The setting ``trajectory/local_copies`` turns them off.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import shutil
import time
from pathlib import Path

log = logging.getLogger(__name__)

SETTING = "trajectory/local_copies"
KEEP_DAYS = 14
TOTAL_LIMIT = 10 << 30
#: Room always left free on the disk.
MARGIN = 2 << 30
#: Files smaller than this are not worth a copy.
SMALLEST = 1 << 20

#: Copies this process is reading: never cleared away here.
_in_use: set[Path] = set()


def enabled() -> bool:
    from lumacryst.core import settings

    return bool(settings.get(SETTING, True))


def root() -> Path:
    from lumacryst.core.paths import cache_dir

    return cache_dir() / "copies"


def _folder(path: Path) -> Path:
    key = hashlib.sha1(str(Path(path).absolute()).encode("utf-8")).hexdigest()[:20]
    return root() / key


def _stamp(path: Path) -> list[int]:
    st = os.stat(path)
    return [int(st.st_size), int(st.st_mtime_ns)]


def find(path) -> Path | None:
    """The complete copy of ``path`` as it is now, if there is one."""
    folder = _folder(Path(path))
    try:
        if not (folder / "copy.json").is_file() or not enabled():
            return None
        meta = json.loads((folder / "copy.json").read_text(encoding="utf-8"))
        copy = folder / "data"
        if meta["stamp"] != _stamp(Path(path)) or copy.stat().st_size != meta["stamp"][0]:
            return None
        os.utime(folder / "copy.json")  # last used now
    except (OSError, ValueError, KeyError, TypeError):
        return None
    _in_use.add(folder)
    return copy


def prune(room_for: int = 0) -> None:
    """Clear away copies not used lately, and the oldest while they take too much."""
    try:
        folders = [p for p in root().iterdir() if p.is_dir() and p not in _in_use]
    except OSError:
        return
    found = []
    for folder in folders:
        try:
            meta = folder / "copy.json"
            used = (meta if meta.is_file() else folder).stat().st_mtime
            size = sum(p.stat().st_size for p in folder.iterdir())
        except OSError:
            continue
        # a folder without a copy.json is being written, or was left by a crash
        limit = KEEP_DAYS * 86400 if meta.is_file() else 86400
        if time.time() - used > limit:
            shutil.rmtree(folder, ignore_errors=True)
        elif meta.is_file():
            found.append((used, size, folder))
    total = sum(size for _used, size, _folder in found) + room_for
    for _used, size, folder in sorted(found):
        if total <= TOTAL_LIMIT:
            break
        shutil.rmtree(folder, ignore_errors=True)
        total -= size


class Spool:
    """The copy while it is being made. Blocks arrive in order, from one thread;
    :meth:`read` may be called from any."""

    def __init__(self, path: Path, stamp: list[int]):
        self.path = Path(path)
        self.stamp = stamp
        self.end = 0
        self.folder = _folder(self.path)
        root().mkdir(parents=True, exist_ok=True, mode=0o700)
        self.folder.mkdir(exist_ok=True, mode=0o700)
        _in_use.add(self.folder)
        (self.folder / "copy.json").unlink(missing_ok=True)
        self.part = self.folder / f"part-{os.getpid()}-{id(self)}"
        self._out = open(self.part, "wb", buffering=0)  # noqa: SIM115 - closed in done()

    @classmethod
    def start(cls, path: Path) -> Spool | None:
        """A copy of ``path`` if one is wanted and fits; None otherwise."""
        try:
            stamp = _stamp(path)
            size = stamp[0]
            if not SMALLEST <= size <= TOTAL_LIMIT or not enabled():
                return None
            prune(size)
            root().mkdir(parents=True, exist_ok=True, mode=0o700)
            if shutil.disk_usage(root()).free < size + MARGIN:
                log.info("%s: no room for a copy on this computer", path.name)
                return None
            return cls(path, stamp)
        except OSError as error:
            log.warning("%s: no copy on this computer (%s)", path.name, error)
            return None

    def write(self, offset: int, block: bytes) -> bool:
        """The next block. False once the copy cannot go on (a gap, a full disk)."""
        if self._out is None or offset > self.end:
            return False
        fresh = memoryview(block)[self.end - offset :]
        try:
            while len(fresh):
                n = self._out.write(fresh)
                self.end += n
                fresh = fresh[n:]
        except OSError as error:
            log.warning("%s: the copy stopped (%s)", self.path.name, error)
            return False
        return True

    def read(self, start: int, end: int) -> bytes | None:
        """Bytes [start, end), or None when they are not here (yet)."""
        if start < 0 or end > self.end:
            return None
        try:
            with open(self.part, "rb") as f:
                f.seek(start)
                data = f.read(end - start)
        except OSError:
            return None
        return data if len(data) == end - start else None

    def finish(self) -> Path | None:
        """Keep the copy, if it is whole and the original did not change meanwhile."""
        self._close()
        try:
            if self.end != self.stamp[0] or _stamp(self.path) != self.stamp:
                return None
            target = self.folder / "data"
            os.replace(self.part, target)
            meta = {"path": str(self.path), "stamp": self.stamp}
            (self.folder / "copy.json").write_text(json.dumps(meta), encoding="utf-8")
        except OSError as error:
            log.debug("%s: copy not kept (%s)", self.path.name, error)
            return None
        return target

    def _close(self) -> None:
        out, self._out = self._out, None
        if out is not None:
            with contextlib.suppress(OSError):
                out.close()

    def drop(self) -> None:
        self._close()
        with contextlib.suppress(OSError):
            self.part.unlink(missing_ok=True)
