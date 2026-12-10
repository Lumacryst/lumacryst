"""Quick Relax as a background job (I08).

A relaxation with a machine-learned potential on a CPU takes minutes. Run inside the
dialog it froze the whole window for that long, so it runs on a thread of its own:
the window stays usable, the tab's status bar shows how far it has got, the view
follows the atoms, and the result is applied as one step when it ends.
"""

from __future__ import annotations

import time

from PySide6.QtCore import QThread, Signal

from lumacryst.analysis import relax
from lumacryst.core.cancel import Cancelled

#: The view is not redrawn more often than this while a relaxation runs (seconds).
REDRAW_EVERY = 0.3


class RelaxJob(QThread):
    """One relaxation. Every signal carries the job, so the receiver knows which tab."""

    progressed = Signal(object, int, int, float)  # job, step, of, largest force
    moved = Signal(object, object, object)  # job, positions, cell
    done = Signal(object, object, object)  # job, atoms, report
    failed = Signal(object, str)

    def __init__(self, structure, settings: dict, parent=None):
        super().__init__(parent)
        self.structure = structure
        self.settings = dict(settings)
        self._stop = False
        self._drawn = 0.0

    def stop(self) -> None:
        """Stop after the step that is running; what was reached is kept."""
        self._stop = True

    def _watch(self, step: int, force: float, atoms) -> None:
        if self._stop:
            raise Cancelled()
        self.progressed.emit(self, int(step), int(self.settings.get("steps", 0)), float(force))
        now = time.monotonic()
        if now - self._drawn >= REDRAW_EVERY:
            self._drawn = now
            self.moved.emit(self, atoms.get_positions().copy(), atoms.cell.array.copy())

    def run(self) -> None:
        try:
            atoms, report = relax.relax(self.structure, watch=self._watch, **self.settings)
        except Exception as e:  # reported in the status bar, not raised on a thread
            self.failed.emit(self, str(e))
            return
        self.done.emit(self, atoms, report)


def relax_step(atoms, report):
    """The pipeline step that puts a relaxed geometry on the structure."""
    from lumacryst.pipeline.steps import Relax

    cell = None
    if report.cell_changed:
        cell = tuple(tuple(float(x) for x in row) for row in atoms.cell)
    return Relax(
        positions=tuple(tuple(float(x) for x in p) for p in atoms.positions),
        cell=cell,
        calculator=report.calculator,
        optimiser=report.optimiser,
        fmax=report.fmax,
        steps_taken=report.steps,
        converged=report.converged,
        energy_change=report.energy_change,
    )
