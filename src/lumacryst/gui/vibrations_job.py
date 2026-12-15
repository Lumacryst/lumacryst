"""Vibrations as a background job (K06, R30).

A Hessian by finite differences is six energy evaluations for every free atom; with
a machine-learned potential that is minutes, during which the window used to be
frozen. The loop runs here, reports each displacement, and stops between two when
asked. It has the same shape as ``gui.phonon_job.PhononJob``, so the main window
shows it in the status bar the same way.
"""

from __future__ import annotations

import time

from PySide6.QtCore import QThread, Signal

from lumacryst.analysis import vibrations
from lumacryst.core.cancel import Cancelled


class VibrationsJob(QThread):
    label = "Vibrations"
    seconds = None  # no fixed duration: progress is displacements done

    progressed = Signal(object, int, int, str)  # job, done, of, text
    done = Signal(object, object)  # job, VibrationReport
    failed = Signal(object, str)
    stopped = Signal(object)

    def __init__(self, structure, calculator: str, delta: float, parent=None):
        super().__init__(parent)
        self.structure = structure
        self.calculator = calculator
        self.delta = float(delta)
        self.started_at = time.monotonic()
        self._stop = False
        self.text, self.done_count, self.total = "starting...", 0, 0

    def stop(self) -> None:
        self._stop = True

    def _progress(self, done: int, total: int) -> None:
        if self._stop:
            raise Cancelled()
        self.done_count, self.total = done, total
        self.text = f"displacement {min(done + 1, total)} of {total}"
        self.progressed.emit(self, done, total, self.text)

    def run(self) -> None:
        try:
            report = vibrations.frequencies(
                self.structure, calculator=self.calculator, delta=self.delta,
                progress=self._progress,
            )  # fmt: skip
        except Cancelled:
            self.stopped.emit(self)
            return
        except Exception as e:  # reported in the window, not raised on a thread
            self.failed.emit(self, str(e))
            return
        self.done.emit(self, report)
