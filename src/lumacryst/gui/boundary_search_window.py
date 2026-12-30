"""Boundary Search: the lowest-energy structure of a grain boundary, found by trying (R49)."""

from __future__ import annotations

import time
from pathlib import Path

from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
)

from lumacryst.analysis import boundary_search as bs
from lumacryst.core.cancel import Cancelled
from lumacryst.gui.builder_dialogs import _spin
from lumacryst.gui.dft_post_windows import _FigureWindow
from lumacryst.gui.surface_tools_windows import _calculators
from lumacryst.gui.toasts import forward, tell

COLUMNS = ("Energy (J/m²)", "Density [n]", "Atoms", "Candidates")


class SearchJob(QThread):
    """The search in the background: every signal carries the job (as ``PhononJob``)."""

    label = "Boundary Search"
    seconds = None

    progressed = Signal(object, int, int, str)
    done = Signal(object, object)
    failed = Signal(object, str)
    stopped = Signal(object)

    def __init__(self, plan, calculator: str, keep: int, parent=None):
        super().__init__(parent)
        self.plan, self.calculator, self.keep = plan, calculator, keep
        self.started_at = time.monotonic()
        self._stop = False
        self._said = 0.0
        self.text, self.done_count, self.total = "starting...", 0, plan.shifts

    def stop(self) -> None:
        self._stop = True

    def _progress(self, done: int, total: int, text: str) -> None:
        if self._stop:
            raise Cancelled()
        now = time.monotonic()
        if now - self._said < 0.2:  # called at every step of every relaxation
            return
        self._said = now
        self.done_count, self.total, self.text = done, total, text
        self.progressed.emit(self, done, total, text)

    def run(self) -> None:
        try:
            result = bs.search(self.plan, self.calculator, self.keep, progress=self._progress)
        except Cancelled:
            self.stopped.emit(self)
        except Exception as error:  # reported in the window, not raised on a thread
            self.failed.emit(self, str(error))
        else:
            self.done.emit(self, result)


class BoundarySearchWindow(_FigureWindow):
    title = "Boundary Search"
    button = "Search"
    PANEL = 440
    note = (
        "One grain is shifted over the other on a grid, atoms that come too close are merged "
        "at several distances, and everything is relaxed: a few steps for all, to the end for "
        "the best. Energies are absolute, from a periodic cell with two copies of the same "
        "boundary. The cell along the boundary is the open one, so structures that repeat only "
        "over several cells are not found. The ranking is as good as the potential: relax the "
        "first few with DFT."
    )

    def __init__(self, main=None):
        super().__init__(main)
        self.axis = QComboBox()
        for label, key in (("The longest cell vector", None), ("a", 0), ("b", 1), ("c", 2)):
            self.axis.addItem(label, key)
        self.axis.setToolTip("The cell vector that crosses the boundary")
        self.spacing = _spin(0.3, 3.0, 1.0, 0.1, " Å", 1)
        self.spacing.setToolTip("Distance between the sideways shifts tried: half of it is "
                                "four times the work")  # fmt: skip
        self.thickness = _spin(6.0, 40.0, 10.0, 1.0, " Å", 1)
        self.thickness.setToolTip("Of each grain between two boundaries, at least")
        self.keep = QSpinBox()
        self.keep.setRange(1, 200)
        self.keep.setValue(12)
        self.keep.setToolTip("How many of the best are relaxed to the end")
        self.calculator = _calculators()
        self.form.addRow("Boundary across", self.axis)
        self.form.addRow("Step of the shifts", self.spacing)
        self.form.addRow("Grain thickness", self.thickness)
        self.form.addRow("Relax to the end", self.keep)
        self.form.addRow("Calculator", self.calculator)
        self.progress = QProgressBar()
        self.progress.setVisible(False)
        self.stop_button = QPushButton("Stop")
        self.stop_button.setToolTip("Keeps what has been computed so far")
        self.stop_button.clicked.connect(lambda: self.stop())
        self.stop_button.setVisible(False)
        row = QHBoxLayout()
        row.addWidget(self.progress, 1)
        row.addWidget(self.stop_button)
        self.left.insertLayout(2, row)
        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.doubleClicked.connect(lambda _i: self.open_selected())
        self.left.insertWidget(3, self.table, 1)
        self.open_button = QPushButton("Open Structure")
        self.open_button.setToolTip("The chosen structure in a new tab, at the size of the "
                                    "crystal it was built from")  # fmt: skip
        self.open_button.clicked.connect(lambda: self.open_selected())
        self.write_button = QPushButton("Write All…")
        self.write_button.setToolTip("Every structure found as a POSCAR, and the table")
        self.write_button.clicked.connect(lambda: self.write_dialog())
        for button in (self.open_button, self.write_button):
            button.setEnabled(False)
            self.buttons.addWidget(button)
        self._atoms = None
        self.job = None

    def set_data(self, data) -> None:
        s = getattr(data, "structure", None)
        self._atoms = s.to_ase() if s is not None and s.has_cell else None

    def plan(self) -> bs.Plan:
        if self._atoms is None:
            raise bs.BoundaryError("Open a grain-boundary cell first (Build → Grain Boundary).")
        return bs.read_grains(self._atoms, self.axis.currentData(),
                              float(self.thickness.value()),
                              float(self.spacing.value()))  # fmt: skip

    def _compute(self):
        """Search: starts the job; the result comes with its signal."""
        self.start()
        return None

    def start(self):
        if self.job is not None:
            return None
        plan = self.plan()
        self.summary.setPlainText(plan.summary() + "\n\nSearching. You can go on working.")
        self.table.setRowCount(0)
        self.figure.clear()
        self.canvas.draw_idle()
        job = SearchJob(plan, self.calculator.currentData(), int(self.keep.value()), self)
        job.progressed.connect(self._progressed)
        job.done.connect(self._done)
        job.failed.connect(self._failed)
        job.stopped.connect(self._stopped)
        self.job = job
        self._busy(True)
        if self.main is not None:
            self.main.watch_job(job)
        job.start()
        return job

    def stop(self) -> None:
        if self.job is not None:
            self.job.stop()
            self.stop_button.setEnabled(False)

    def _busy(self, on: bool) -> None:
        self.run.setEnabled(not on)
        self.progress.setVisible(on)
        self.progress.setRange(0, 0)
        self.stop_button.setVisible(on)
        self.stop_button.setEnabled(on)
        for button in (self.open_button, self.write_button):
            button.setEnabled(not on and self.result is not None)

    def _progressed(self, job, done: int, total: int, text: str) -> None:
        if job is not self.job:
            return
        self.progress.setRange(0, max(1, total))
        self.progress.setValue(done)
        if done >= 3:
            left = (time.monotonic() - job.started_at) / done * (total - done)
            text += f", about {left / 60:.0f} min left" if left > 90 else ""
        self.progress.setFormat(text)

    def _over(self, job) -> bool:
        if job is not self.job:
            return False
        self.job = None
        self._busy(False)
        return True

    def _done(self, job, result) -> None:
        if job is not self.job:
            return
        self.result = result
        self._over(job)
        self.summary.setPlainText(self._text())
        self._fill()
        self._draw()
        self.canvas.draw_idle()
        if self.main is not None:
            self.main.note_use("boundary_search")
        tell(self.main, "Boundary search ready",
             f"Lowest: {result.best.energy:.3f} J/m² from {result.tried} candidates",
             forward(self), "Show", started=job.started_at, window=self)  # fmt: skip

    def _failed(self, job, why: str) -> None:
        if self._over(job):
            self.summary.setPlainText(why)
            tell(self.main, "Boundary search failed", why.splitlines()[-1] if why else "",
                 forward(self), "Show", failed=True, window=self)  # fmt: skip

    def _stopped(self, job) -> None:
        if self._over(job):
            self.summary.setPlainText("Stopped before anything was computed.")

    # --------------------------------------------------------------- the results
    def _text(self) -> str:
        return self.result.plan.summary() + "\n\n" + self.result.summary()

    def _fill(self) -> None:
        found = self.result.found
        self.table.setRowCount(len(found))
        for r, f in enumerate(found):
            for c, text in enumerate((f"{f.energy:.4f}", f"{f.density:.3f}", str(len(f.atoms)),
                                      str(f.seen))):  # fmt: skip
                self.table.setItem(r, c, QTableWidgetItem(text))
        self.table.selectRow(0)

    def _draw(self) -> None:
        self.figure.clear()
        ax = self.figure.add_subplot()
        found = self.result.found
        ax.plot([f.density for f in found], [f.energy for f in found], "o", color="#0072B2",
                label="found")  # fmt: skip
        best = self.result.best
        ax.plot([best.density], [best.energy], "o", ms=11, mfc="none", mec="#D55E00",
                label=f"lowest, {best.energy:.3f} J/m²")  # fmt: skip
        if self.result.first is not None:
            ax.axhline(self.result.first, color="0.5", lw=0.9, ls="--",
                       label="joined without a shift")  # fmt: skip
        ax.set_xlim(-0.05, 1.05)
        ax.set_xlabel("Atoms in the boundary, [n] (fraction of a lattice plane)")
        ax.set_ylabel("Boundary energy (J/m²)")
        ax.legend(fontsize=8)

    def open_selected(self):
        if self.result is None or self.main is None:
            return None
        k = max(0, self.table.currentRow())
        found = self.result.found[k]
        atoms = self.result.structure(k)
        self.main.show_atoms(atoms, f"{self.result.plan.symbol} boundary {found.energy:.3f} J/m²")
        return atoms

    def write_dialog(self):
        folder = QFileDialog.getExistingDirectory(self, "Folder for the structures")
        return self.write(folder) if folder else None

    def write(self, folder) -> list[Path]:
        from ase.io import write

        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        paths = []
        for k in range(len(self.result.found)):
            path = folder / f"boundary_{k + 1:02d}.vasp"
            write(str(path), self.result.structure(k), format="vasp", direct=True)
            paths.append(path)
        (folder / "boundaries.csv").write_text(self.result.table(), encoding="utf-8")
        self.summary.setPlainText(self._text() + f"\n\nWrote {len(paths)} structures and "
                                  f"boundaries.csv to {folder.name}.")  # fmt: skip
        return paths

    def closeEvent(self, event) -> None:
        self.stop()
        super().closeEvent(event)
