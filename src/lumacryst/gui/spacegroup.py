"""Space groups worked out without stopping the window (item: large files).

spglib holds the interpreter lock for the whole search, so a worker thread cannot
keep the window painting through it, and there is no way to interrupt it. The search
therefore runs in a child interpreter with a time budget
(:func:`lumacryst.analysis.symmetry.spacegroup_label_within`), and this class waits
for that child on a pool thread — where the wait does release the lock — and says so
once the answer is in.
"""

from __future__ import annotations

import contextlib
import logging

from PySide6.QtCore import QObject, QThreadPool, Signal

log = logging.getLogger(__name__)


class SpaceGroupLookup(QObject):
    """Looks up a structure's space group in the background, once per structure."""

    #: (structure, label) — the label is "" when nothing was found in time.
    found = Signal(object, str)

    def __init__(self, parent: QObject | None = None):
        super().__init__(parent)
        self._busy: set[int] = set()

    def start(self, structure) -> bool:
        """Begin a search, unless one for this structure is already running."""
        key = id(structure)
        if key in self._busy:
            return False
        self._busy.add(key)
        QThreadPool.globalInstance().start(lambda: self._work(structure))
        return True

    def _work(self, structure) -> None:
        from lumacryst.analysis.symmetry import spacegroup_label_within

        label = ""
        try:
            label = spacegroup_label_within(structure)
        except Exception:  # a background nicety must never take the window down
            log.exception("space group lookup failed")
        finally:
            self._busy.discard(id(structure))
            with contextlib.suppress(RuntimeError):
                self.found.emit(structure, label)  # the window may have closed

    def wait(self, ms: int = 10_000) -> bool:
        """Wait for the searches to finish (tests)."""
        return QThreadPool.globalInstance().waitForDone(ms)
