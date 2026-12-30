"""Dynamics → Hydrogen Diffusion (R59): from the open metal to D(T) and a barrier."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtWidgets import QComboBox, QFileDialog, QHBoxLayout, QLineEdit, QPushButton

from lumacryst.gui.background import run_files
from lumacryst.gui.builder_dialogs import _ispin, _spin
from lumacryst.gui.dft_post_windows import _FigureWindow
from lumacryst.gui.lammps_dialog import LammpsInputsDialog


class DiffusionRunsDialog(LammpsInputsDialog):
    """The potential, run length and job script of every run, remembered apart from LAMMPS
    Inputs'. The temperature and the seed are each run's own."""

    SETTING = "hydrogen.runs"
    HIDDEN = ("temperature", "velocities", "seed")

    def __init__(self, structure, parent=None, folder=None):
        from lumacryst.core import settings as stored

        first = not stored.get(self.SETTING, {})
        super().__init__(structure, parent, folder)
        self.setWindowTitle("MD Runs for the Diffusion")
        for key in ("minimise", "nve", "tensile", "shear"):
            self.task.removeItem(self.task.findData(key))
        if first:
            self.task.setCurrentIndex(self.task.findData("npt"))
            self.timestep.setValue(0.5)  # a hydrogen vibrates fast
            self.run_time.setValue(500.0)
            self.dump_every.setValue(0.1)
        self._update()

    def _update(self, *_) -> None:
        super()._update()
        for key in self.HIDDEN:
            self.form.setRowVisible(self.rows[key], False)


class HydrogenWindow(_FigureWindow):
    """Runs, mean squared displacements and the Arrhenius line (R59)."""

    title = "Hydrogen Diffusion"
    button = "Show a Start"
    PANEL = 460
    note = (
        "D is the slope of the hydrogens' mean squared displacement over 6, with the drift of "
        "the crystal taken off; its error is the scatter over hydrogens, copies and four "
        "blocks of each run. The line is ln D against 1/T, weighted by those errors. A "
        "temperature where the hydrogens hardly hopped is left out and said. The MD is "
        "classical: no tunnelling."
    )

    def __init__(self, main=None):
        super().__init__(main)
        self.solute = QLineEdit("H")
        self.solute.setMaxLength(2)
        self.solute.setToolTip("H, or another atom that sits between the metal's: C, N, O, Li")
        self.site = QComboBox()
        for label, key in (("Octahedral", "octahedral"), ("Tetrahedral", "tetrahedral"),
                           ("Either", "any")):  # fmt: skip
            self.site.addItem(label, key)
        self.site.setToolTip("Where it starts. Octahedral in fcc, tetrahedral in bcc; it hops "
                             "away from there, and the start is thrown away")  # fmt: skip
        self.count = _ispin(1, 1000, 1)
        self.count.setToolTip("One is the dilute limit; several give better statistics but meet")
        self.length = _spin(5.0, 60.0, 10.0, 1.0, " Å", 1)
        self.length.setToolTip("The open cell is repeated to at least this")
        self.temperatures = QLineEdit("700 850 1000 1200 1400")
        self.copies = _ispin(1, 50, 3)
        self.copies.setToolTip("Runs of each temperature, with other sites and velocities")
        self.skip = _spin(0.0, 80.0, 20.0, 5.0, " %", 0)
        self.skip.setToolTip("The start of each run, thrown away when it is read")
        self.frame = _spin(0.0, 1000.0, 0.0, 0.1, " ps", 4)
        self.frame.setSpecialValueText("As the runs were written")
        self.frame.setToolTip("Only for runs of your own: folders with a temperature in their "
                              "names, such as 800K")  # fmt: skip
        write = QPushButton("Write Runs…")
        write.clicked.connect(lambda: self.write_dialog())
        read = QPushButton("Read Runs…")
        read.clicked.connect(lambda: self.read_dialog())
        table = QPushButton("Save Table…")
        table.clicked.connect(lambda: self.table_dialog())
        files = QHBoxLayout()
        for button in (write, read, table):
            files.addWidget(button)
        self.form.addRow("Solute", self.solute)
        self.form.addRow("Starts on sites", self.site)
        self.form.addRow("Atoms in each cell", self.count)
        self.form.addRow("Cell at least", self.length)
        self.form.addRow("Temperatures (K)", self.temperatures)
        self.form.addRow("Copies of each", self.copies)
        self.form.addRow("Equilibration", self.skip)
        self.form.addRow("Time between frames", self.frame)
        self.form.addRow("MD runs", files)
        self._atoms = None

    def set_data(self, data) -> None:
        s = getattr(data, "structure", None)
        self._atoms = s.to_ase() if s is not None and s.has_cell else None

    # ------------------------------------------------------------------- the runs
    def plan(self):
        from lumacryst.builders import hydrogen_diffusion as hb

        if self._atoms is None:
            raise ValueError("Open the metal or alloy first.")
        try:
            temperatures = [float(t) for t in self.temperatures.text().replace(",", " ").split()]
        except ValueError:
            raise ValueError("Temperatures: numbers in K, for example 700 850 1000") from None
        return hb.plan(self._atoms, temperatures, int(self.count.value()),
                       self.site.currentData(), int(self.copies.value()),
                       float(self.length.value()),
                       solute=self.solute.text().strip().capitalize() or "H")  # fmt: skip

    def _compute(self):
        """Show a Start: the first run's structure in a tab of its own."""
        from lumacryst.gui.surface_tools_windows import _open_in_tab

        scan = self.plan()
        self.summary.setPlainText(scan.summary())
        if self.main is not None:
            keep = self._atoms  # the tab that opens must not become the metal
            _open_in_tab(self.main, scan.runs[0].atoms, f"{scan.solute} start")
            self._atoms = keep
        return None

    def write_runs(self, folder, settings, job=None):
        from lumacryst.builders import hydrogen_diffusion as hb

        skip = float(self.skip.value()) / 100
        try:
            scan = self.plan()
            written = run_files(self, "Writing the runs",
                                lambda: hb.write(scan, folder, settings, job, skip))  # fmt: skip
        except (ValueError, OSError) as error:
            self.summary.setPlainText(str(error))
            return None
        self.summary.setPlainText(
            scan.summary() + f"\n\nWrote {len(written)} folders to {Path(folder).name}. Run them, "
            "then Read Runs with that folder; it can be read before all have finished."
        )
        return written

    def write_dialog(self):
        from lumacryst.core.data import Structure
        from lumacryst.gui.dialogs import exec_modal

        try:
            scan = self.plan()
        except ValueError as error:
            self.summary.setPlainText(str(error))
            return None
        dialog = DiffusionRunsDialog(Structure.from_ase(scan.runs[-1].atoms), self,
                                     Path.home() / "hydrogen_diffusion")  # fmt: skip
        if not exec_modal(dialog, self):
            return None
        dialog.remember()
        folder = Path(dialog.folder.text().strip()).expanduser()
        return self.write_runs(folder, dialog.settings(), dialog.job())

    # ------------------------------------------------------------------ the results
    def read_runs(self, folder):
        from lumacryst.analysis import hydrogen_diffusion as hd
        from lumacryst.builders.hydrogen_diffusion import MANIFEST

        frame = float(self.frame.value()) or None
        own = (Path(folder) / MANIFEST).is_file()
        # runs written here know their own share, which may not be the one set now
        skip = None if own else float(self.skip.value()) / 100
        solute = None if own else self.solute.text().strip().capitalize() or "H"
        try:
            result = run_files(self, "Reading the runs",
                               lambda: hd.read(folder, frame, skip, solute=solute))  # fmt: skip
        except (ValueError, OSError, KeyError) as error:
            self.summary.setPlainText(str(error))
            return None
        self.result = result
        self.summary.setPlainText(result.summary())
        self._draw()
        self.canvas.draw_idle()
        return result

    def read_dialog(self):
        folder = QFileDialog.getExistingDirectory(self, "Folder of the diffusion runs")
        return self.read_runs(folder) if folder else None

    def _draw(self) -> None:
        from matplotlib import colormaps

        from lumacryst.analysis.hydrogen_diffusion import A2_PS_TO_CM2_S as CM

        r = self.result
        self.figure.clear()
        left, right = self.figure.subplots(1, 2)
        shades = colormaps["plasma"](np.linspace(0.1, 0.85, max(len(r.points), 1)))
        for p, shade in zip(r.points, shades, strict=False):
            if p.msd is not None:
                left.plot(p.lag, p.msd, color=shade, lw=1.2, label=f"{p.temperature:g} K")
        left.set_xlabel("Time (ps)")
        left.set_ylabel(f"Mean squared displacement of {r.solute} (Å²)")
        left.legend(fontsize=8)
        shown = [p for p in r.points if p.d > 0]
        for p, shade in zip(r.points, shades, strict=False):
            if p.d > 0:
                fill = shade if p.usable else "none"
                right.errorbar(1000 / p.temperature, p.d * CM, yerr=p.error * CM, fmt="o",
                               color=shade, mfc=fill, capsize=2)  # fmt: skip
        if r.fit is not None and shown:
            x = np.linspace(min(1000 / p.temperature for p in shown),
                            max(1000 / p.temperature for p in shown), 100)  # fmt: skip
            t = 1000 / x
            line, spread = r.fit.d(t) * CM, r.fit.spread(t)
            right.plot(x, line, color="0.3", lw=1.2)
            right.fill_between(x, line / spread, line * spread, color="0.5", alpha=0.2, lw=0)
            right.set_title(f"$E_a$ = {r.fit.barrier:.3f} ± {r.fit.barrier_error:.3f} eV",
                            fontsize=10)  # fmt: skip
        right.set_yscale("log")
        right.set_xlabel("1000 / T (1/K)")
        right.set_ylabel("D (cm²/s)")

    def table_dialog(self):
        if self.result is None:
            self.summary.setPlainText("Read the runs first.")
            return None
        path, _ = QFileDialog.getSaveFileName(self, "Save Table", "diffusion.csv",
                                              "CSV (*.csv)")  # fmt: skip
        return self.save_table(path) if path else None

    def save_table(self, path) -> Path:
        Path(path).write_text(self.result.table(), encoding="utf-8")
        return Path(path)
