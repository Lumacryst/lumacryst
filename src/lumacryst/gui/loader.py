"""Opening files without freezing the window.

A large file takes seconds to minutes to read, and anything that long on the GUI
thread makes the window stop repainting — the operating system then offers to kill
the application, which is what a user sees as a crash. So reading happens in a worker
thread, with a progress dialog that can cancel it, and the window stays alive.

Small files are read straight away: a dialog that flashes up for 50 ms is worse than
no dialog at all.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

from PySide6.QtCore import QEventLoop, QObject, Qt, QThread, QTimer, Signal
from PySide6.QtWidgets import QProgressDialog

from lumacryst.core.cancel import Cancelled

log = logging.getLogger(__name__)

#: Files smaller than this are read on the spot, without a progress dialog (bytes).
SMALL_FILE = 24 << 20
#: How long a read may take before the progress dialog appears (ms).
DIALOG_DELAY = 400
#: Shortest gap between two progress reports reaching the window (seconds).
PROGRESS_INTERVAL = 0.05


class _Worker(QObject):
    """Reads one file in a worker thread and reports what it did."""

    # qint64, not int: Qt's int is 32 bits, and a byte count past 2.1 GB overflows it.
    # Shiboken then leaves an exception set, which surfaces as a SystemError from the
    # next Qt call and takes the window down with it.
    progress = Signal("qint64", "qint64", str)  # done, total, what is happening
    finished = Signal(object, object)  # document (or None), error (or None)

    def __init__(self, path, opener):
        super().__init__()
        self.path = Path(path)
        self._opener = opener
        self._cancel = False
        self._last = 0.0

    def cancel(self) -> None:
        self._cancel = True

    def run(self) -> None:
        def report(done: int, total: int, what: str = "") -> None:
            if self._cancel:
                raise Cancelled  # checked every time, however often this is called
            now = time.monotonic()
            if now - self._last < PROGRESS_INTERVAL and 0 < done < total:
                return  # the bar cannot show more than the screen refreshes
            self._last = now
            self.progress.emit(int(done), int(total), what)

        try:
            document = self._opener(self.path, report)
        except Cancelled:
            self.finished.emit(None, None)  # cancelled: no document, no error
            return
        except Exception as e:
            self.finished.emit(None, e)
            return
        self.finished.emit(document, None)


def open_in_background(parent, path, opener, title: str = "Opening") -> tuple[object, object]:
    """Read a file in a worker thread, showing progress; returns (document, error).

    ``opener(path, report)`` does the reading and may call ``report(done, total, what)``
    as often as it likes; raising from inside it is reported to the caller. A cancelled
    read returns ``(None, None)``.
    """
    path = Path(path)
    thread = QThread(parent)
    worker = _Worker(path, opener)
    worker.moveToThread(thread)
    result: dict[str, object] = {"document": None, "error": None, "done": False}

    dialog = QProgressDialog(f"Reading {path.name}…", "Cancel", 0, 100, parent)
    dialog.setWindowTitle(title)
    dialog.setWindowModality(Qt.WindowModality.WindowModal)
    dialog.setAutoClose(False)
    dialog.setAutoReset(False)
    dialog.setMinimumDuration(DIALOG_DELAY)
    dialog.canceled.connect(worker.cancel)

    def on_progress(done: int, total: int, what: str) -> None:
        if total > 0:
            dialog.setMaximum(1000)
            dialog.setValue(min(1000, int(1000 * done / total)))
        else:
            dialog.setMaximum(0)  # unknown length: a busy indicator
        if what:
            dialog.setLabelText(f"{what} — {path.name}")

    loop = QEventLoop()

    def on_finished(document, error) -> None:
        result["document"], result["error"], result["done"] = document, error, True
        thread.quit()
        loop.quit()

    worker.progress.connect(on_progress)
    worker.finished.connect(on_finished)
    thread.started.connect(worker.run)
    thread.start()
    # a nested event loop keeps the window painting and the dialog live while the
    # worker reads; it ends as soon as the worker reports back
    if not result["done"]:
        loop.exec()
    thread.wait(5000)
    dialog.reset()
    dialog.deleteLater()
    worker.deleteLater()
    return result["document"], result["error"]


def is_small(path) -> bool:
    """True when a file is small enough to read without a progress dialog. Never on a
    network drive, where a few MB can take seconds."""
    from lumacryst.core.storage import is_remote

    if is_remote(path):
        return False
    try:
        return Path(path).stat().st_size <= SMALL_FILE
    except OSError:
        return True


def later(milliseconds: int, call) -> None:
    """Run ``call`` after the event loop has had a chance to repaint."""
    QTimer.singleShot(int(milliseconds), call)


def run_in_background(parent, work, title: str, label: str) -> tuple[object, object]:
    """Run ``work(report)`` in a worker thread behind a progress dialog.

    The same machinery as :func:`open_in_background`, for anything slow that is
    not a file read. Structure identification is why it exists: polyhedral
    template matching takes about a third of a millisecond an atom, so a
    100,000-atom polycrystal is half a minute, and done on the GUI thread that
    is a frozen window a user reports as a hang.

    ``work(report)`` may call ``report(done, total, what)`` as often as it likes.
    Returns ``(result, error)``; a cancelled run returns ``(None, None)``.
    """

    class _Job(_Worker):
        def __init__(self):
            super().__init__(Path("."), None)

        def run(self) -> None:
            def report(done: int, total: int, what: str = "") -> None:
                if self._cancel:
                    raise Cancelled
                now = time.monotonic()
                if now - self._last < PROGRESS_INTERVAL and 0 < done < total:
                    return
                self._last = now
                self.progress.emit(int(done), int(total), what)

            try:
                out = work(report)
            except Cancelled:
                self.finished.emit(None, None)
                return
            except Exception as e:
                self.finished.emit(None, e)
                return
            self.finished.emit(out, None)

    thread = QThread(parent)
    worker = _Job()
    worker.moveToThread(thread)
    result: dict[str, object] = {"out": None, "error": None, "done": False}

    dialog = QProgressDialog(label, "Cancel", 0, 100, parent)
    dialog.setWindowTitle(title)
    dialog.setWindowModality(Qt.WindowModality.WindowModal)
    dialog.setAutoClose(False)
    dialog.setAutoReset(False)
    dialog.setMinimumDuration(DIALOG_DELAY)
    dialog.canceled.connect(worker.cancel)

    def on_progress(done: int, total: int, what: str) -> None:
        if total > 0:
            dialog.setMaximum(1000)
            dialog.setValue(min(1000, int(1000 * done / total)))
        else:
            dialog.setMaximum(0)
        dialog.setLabelText(f"{label} — {what}" if what else label)

    loop = QEventLoop()

    def on_finished(out, error) -> None:
        result["out"], result["error"], result["done"] = out, error, True
        thread.quit()
        loop.quit()

    worker.progress.connect(on_progress)
    worker.finished.connect(on_finished)
    thread.started.connect(worker.run)
    thread.start()
    if not result["done"]:
        loop.exec()
    thread.wait(5000)
    dialog.reset()
    dialog.deleteLater()
    worker.deleteLater()
    return result["out"], result["error"]
