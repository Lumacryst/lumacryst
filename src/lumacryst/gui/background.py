"""Writing and reading many files without holding the window up (R62).

A folder on a network share answers every file operation with a round trip, so writing
twenty run folders on the window's thread froze the window until the last file. Here the
work runs in a thread of its own while the window waits for it in an event loop: it keeps
drawing, says which folder it is at, and has a Stop button.
"""

from __future__ import annotations

import time

from PySide6.QtCore import (
    QCoreApplication,
    QEvent,
    QEventLoop,
    QObject,
    Qt,
    QThread,
    QTimer,
    Signal,
)
from PySide6.QtWidgets import QProgressDialog, QWidget

from lumacryst.core.cancel import Cancelled, reporting

#: Work shorter than this shows no progress box (ms).
PATIENCE = 400


class Stopped(ValueError):
    """The user pressed Stop; the message says how far the work got."""


class Background(QThread):
    """Runs ``work(report)`` off the window's thread. ``stop()`` ends the work at its
    next report."""

    progress = Signal(int, int, str)  # done, total, what
    done = Signal(object, object)  # result, error (Cancelled when stopped)

    def __init__(self, work, parent=None):
        super().__init__(parent)
        self._work = work
        self._stop = False
        self._last = 0.0

    def stop(self) -> None:
        self._stop = True

    def run(self) -> None:
        def report(done: int, total: int, what: str = "") -> None:
            if self._stop:
                self.progress.emit(int(done), int(total), str(what))  # how far it got
                raise Cancelled
            now = time.monotonic()
            if now - self._last < 0.05 and 0 < done < total:
                return  # the bar cannot show more than the screen refreshes
            self._last = now
            self.progress.emit(int(done), int(total), str(what))

        try:
            out = self._work(report)
        except Exception as error:  # Cancelled too: the window says which
            self.done.emit(None, error)
            return
        self.done.emit(out, None)


class _Wait(QObject):
    """The window's side of :func:`run_files`. Its methods are slots of an object that
    lives on the window's thread, so the worker's signals arrive there."""

    def __init__(self, owner: QWidget, label: str, work):
        super().__init__(owner)
        self.owner, self.label = owner, label
        self.loop = QEventLoop()
        self.out, self.error, self.finished = None, None, False
        self.at, self.total = 0, 0
        self.box: QProgressDialog | None = None
        self.job = Background(self._reported(work), self)
        self.job.progress.connect(self._progress, Qt.ConnectionType.QueuedConnection)
        self.job.done.connect(self._done, Qt.ConnectionType.QueuedConnection)

    @staticmethod
    def _reported(work):
        def run(report):
            with reporting(report):
                return work()

        return run

    def _progress(self, done: int, total: int, what: str) -> None:
        self.at, self.total = done, total
        if self.box is not None and not self.box.wasCanceled():
            self.box.setMaximum(total)
            self.box.setValue(done)
            self.box.setLabelText(f"{self.label}: {what}" if what else self.label)

    def _done(self, out, error) -> None:
        self.out, self.error, self.finished = out, error, True
        self.loop.quit()

    def _show(self) -> None:
        if self.finished:
            return
        self.box = QProgressDialog(self.label, "Stop", 0, 0, self.owner)
        self.box.setWindowTitle(self.owner.windowTitle())
        self.box.setAutoClose(False)
        self.box.setAutoReset(False)
        self.box.setMinimumDuration(0)
        self.box.setMinimumWidth(420)
        self.box.canceled.connect(self.job.stop)
        if self.total:
            self._progress(self.at, self.total, "")
        self.box.show()

    def eventFilter(self, _watched, event) -> bool:
        if event.type() == QEvent.Type.Close:  # it is waited for: stop first
            self.job.stop()
            event.ignore()
            return True
        return False

    def wait(self):
        window = self.owner.window()
        # its own controls wait, so nothing starts twice; every other window stays usable
        usable = self.owner.isEnabled()
        window.installEventFilter(self)
        timer = QTimer(self)
        timer.setSingleShot(True)
        timer.timeout.connect(self._show)
        try:
            self.owner.setEnabled(False)
            timer.start(PATIENCE)
            self.job.start()
            self.loop.exec()
            if not self.finished:  # the application is closing
                self.job.stop()
                self.job.wait(15000)
                QCoreApplication.sendPostedEvents(self, 0)
        finally:
            timer.stop()
            window.removeEventFilter(self)
            self.owner.setEnabled(usable)
            if self.box is not None:
                self.box.canceled.disconnect()
                self.box.close()
                self.box.deleteLater()
            self.job.wait(5000)
            self.deleteLater()
        if isinstance(self.error, Cancelled) or not self.finished:
            raise Stopped(f"{self.label}: stopped after {self.at} of {self.total}. What was "
                          "done until then is kept.")  # fmt: skip
        if self.error is not None:
            raise self.error
        return self.out


def run_files(owner: QWidget, label: str, work):
    """``work()`` in a worker thread; returns what it returns and raises what it raises,
    or :class:`Stopped`. Loops written with :func:`lumacryst.core.cancel.tracked` report
    their progress and can be stopped.

    ``work`` must not touch a widget: read the settings before calling this."""
    app = QCoreApplication.instance()
    if app is None or QThread.currentThread() is not app.thread():
        return work()
    return _Wait(owner, label, work).wait()


#: Atoms (over all frames) above which an analysis leaves the window's thread.
HEAVY = 2000


def heavy(owner: QWidget, label: str, work, atoms: int):
    """An analysis of ``atoms`` atoms: at once when there are few, otherwise as
    :func:`run_files`, with the window alive and a Stop button. A stopped analysis has no
    result, which is said as an error."""
    if atoms <= HEAVY:
        return work()
    try:
        return run_files(owner, label, work)
    except Stopped:
        raise ValueError(f"{label}: stopped.") from None
