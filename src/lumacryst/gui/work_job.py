"""A long calculation of one window as a background job, with progress and Stop.

The same shape as ``phonon_job.PhononJob`` (every signal carries the job), so the main
window can show it in its status bar; the work is any function of a progress callback.
"""

from __future__ import annotations

import time

from PySide6.QtCore import QThread, Signal

from lumacryst.core.cancel import Cancelled


class WorkJob(QThread):
    """``work(progress)`` runs in the thread; ``progress(done, total, text)`` raises
    :class:`Cancelled` once :meth:`stop` was called."""

    seconds = None  # no fixed duration

    progressed = Signal(object, int, int, str)
    done = Signal(object, object)
    failed = Signal(object, str)
    stopped = Signal(object)

    def __init__(self, label: str, work, parent=None):
        super().__init__(parent)
        self.label, self.work = label, work
        self.started_at = time.monotonic()
        self._stop = False
        self._said = 0.0
        self.text, self.done_count, self.total = "starting...", 0, 1

    def stop(self) -> None:
        self._stop = True

    def _progress(self, done: int, total: int, text: str) -> None:
        if self._stop:
            raise Cancelled()
        now = time.monotonic()
        if now - self._said < 0.2:  # some work reports every step of every relaxation
            return
        self._said = now
        self.done_count, self.total, self.text = done, total, text
        self.progressed.emit(self, done, total, text)

    def run(self) -> None:
        try:
            result = self.work(self._progress)
        except Cancelled:
            self.stopped.emit(self)
        except Exception as error:  # reported in the window, not raised on a thread
            self.failed.emit(self, str(error))
        else:
            self.done.emit(self, result)

    def time_left(self, done: int, total: int) -> str:
        """ ", about 5 min left" once there is enough to go by, else nothing."""
        if done < 3 or total <= done:
            return ""
        left = (time.monotonic() - self.started_at) / done * (total - done)
        return f", about {left / 60:.0f} min left" if left > 90 else ""
