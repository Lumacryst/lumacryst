"""The forces of a phonon calculation as a background job (K05).

Forty displaced supercells with a machine-learned potential take minutes; done in
the window's own thread they froze it. The loop over the cells runs here, reports
each one, and stops between two cells when asked.
"""

from __future__ import annotations

import time

from PySide6.QtCore import QThread, Signal

from lumacryst.analysis import phonons as ph
from lumacryst.core.cancel import Cancelled


class PhononJob(QThread):
    """Every signal carries the job. The window that started it takes the result;
    the main window only shows its progress and Stop."""

    label = "Phonons"
    seconds = None  # no fixed duration: progress is cells done

    progressed = Signal(object, int, int, str)  # job, done, of, text
    done = Signal(object, object)  # job, PhononResult
    failed = Signal(object, str)
    stopped = Signal(object)

    def __init__(self, setup, calculator: str, structure, parent=None):
        super().__init__(parent)
        self.setup = setup
        self.calculator = calculator
        self.structure = structure
        self.started_at = time.monotonic()
        self._stop = False
        self.text, self.done_count, self.total = "starting...", 0, setup.n_displacements

    def stop(self) -> None:
        self._stop = True

    def _progress(self, done: int, total: int) -> None:
        if self._stop:
            raise Cancelled()
        self.done_count, self.total = done, total
        self.text = f"forces on displaced cell {min(done + 1, total)} of {total}"
        self.progressed.emit(self, done, total, self.text)

    def run(self) -> None:
        try:
            forces = ph.forces_from_calculator(
                self.setup, self.calculator, self.structure, progress=self._progress
            )
            self.text = "force constants, bands and thermal properties"
            self.progressed.emit(self, self.total, self.total, self.text)
            result = ph.compute(self.setup, forces)
        except Cancelled:
            self.stopped.emit(self)
            return
        except Exception as e:  # reported in the window, not raised on a thread
            self.failed.emit(self, str(e))
            return
        self.done.emit(self, result)
