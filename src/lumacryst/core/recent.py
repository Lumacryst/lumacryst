"""The files opened lately, remembered between sessions (A08).

Kept in the settings file as a list of absolute paths, newest first. Nothing here
touches Qt: the list is ordinary data, so the CLI and the tests can read it too.

``entries`` lists every remembered path, with ``exists`` saying whether it is still
there. The window calls ``prune`` before showing the list, so a file that was deleted
or moved drops out of it (the owner's choice, 21 Dec; until then it stayed, greyed
out, in case it was on a share not mounted that day).

Each file can also have a small picture of how it looked when it was last saved or
closed, for the welcome page (``thumbnail``, ``save_thumbnail``). The pictures are in
the cache folder, named by a hash of the path, and go when the list forgets the file.
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path

from lumacryst.core import settings

log = logging.getLogger(__name__)

#: How many files to remember. Ten fills a menu without burying the rest of it.
LIMIT = 10
#: The settings key.
KEY = "recent_files"
#: The size of a picture on the welcome page, in pixels (3 : 2).
THUMBNAIL = (240, 160)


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


def prune() -> list[Path]:
    """Forget the files that are no longer where they were (deleted or moved), with
    their pictures. Returns the paths forgotten."""
    gone = [item.path for item in entries(limit=LIMIT * 2) if not item.exists]
    for path in gone:
        forget(path)
    return gone


def remember(path: str | Path) -> list[Recent]:
    """Put a file at the top of the list and save it."""
    resolved = _resolve(path)
    kept = [str(resolved)]
    kept += [str(r.path) for r in entries(limit=LIMIT * 2) if r.path != resolved]
    settings.set(KEY, kept[:LIMIT])
    return entries()


def forget(path: str | Path) -> list[Recent]:
    """Drop one file from the list, and its picture."""
    resolved = _resolve(path)
    _drop_thumbnail(resolved)
    kept = [str(r.path) for r in entries(limit=LIMIT * 2) if r.path != resolved]
    settings.set(KEY, kept)
    return entries()


def clear() -> None:
    for item in entries(limit=LIMIT * 2):
        _drop_thumbnail(item.path)
    settings.set(KEY, None)


# ------------------------------------------------------------------ pictures
def thumbnail_path(path: str | Path) -> Path:
    """Where the picture of ``path`` is kept (whether or not there is one)."""
    from lumacryst.core.paths import cache_dir

    key = hashlib.sha1(str(_resolve(path)).encode("utf-8")).hexdigest()[:20]
    return cache_dir() / "thumbnails" / f"{key}.png"


def thumbnail(path: str | Path) -> Path | None:
    """The picture of ``path`` if one was kept."""
    found = thumbnail_path(path)
    return found if _exists(found) else None


def save_thumbnail(path: str | Path, image) -> Path | None:
    """Keep a small picture of ``path`` from an (H, W, 3 or 4) uint8 frame of the
    view: the middle of it at 3 : 2, made THUMBNAIL in size. None if it could not be
    written (a read-only cache must not stop a file from closing)."""
    import numpy as np
    from PIL import Image

    image = np.asarray(image)
    if image.ndim != 3 or image.shape[0] < 8 or image.shape[1] < 8:
        return None
    if image.dtype != np.uint8:
        image = np.clip(np.asarray(image, float) * (255 if image.max() <= 1.0 else 1), 0, 255)
        image = image.astype(np.uint8)
    h, w = image.shape[:2]
    want = THUMBNAIL[0] / THUMBNAIL[1]
    if w / h > want:  # too wide: keep the middle
        keep = round(h * want)
        image = image[:, (w - keep) // 2 : (w - keep) // 2 + keep]
    else:
        keep = round(w / want)
        image = image[(h - keep) // 2 : (h - keep) // 2 + keep]
    picture = Image.fromarray(np.ascontiguousarray(image[..., :3]))
    picture = picture.resize(THUMBNAIL, Image.Resampling.LANCZOS)
    target = thumbnail_path(path)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        picture.save(target)
    except OSError as e:
        log.warning("could not keep a picture of %s: %s", Path(path).name, e)
        return None
    return target


def _drop_thumbnail(path: Path) -> None:
    with contextlib.suppress(OSError):
        thumbnail_path(path).unlink(missing_ok=True)


def _resolve(path: str | Path) -> Path:
    from lumacryst.core.storage import is_remote

    if is_remote(path):  # looking at every folder on the way is a wait for each
        return Path(path).expanduser().absolute()
    try:
        return Path(path).expanduser().resolve()
    except OSError:  # a path on a share that is not answering
        return Path(path).expanduser().absolute()


def _exists(path: Path) -> bool:
    from lumacryst.core.storage import is_remote

    if is_remote(path):  # found out when it is opened, not while the menu is drawn
        return True
    try:
        return path.exists()
    except OSError:  # a dead mount raises rather than answering False
        return False
