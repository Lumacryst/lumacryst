"""Thermal Expansion: volume, expansion, bulk modulus and heat capacity against temperature
by the quasi-harmonic approximation (R51a)."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QProgressBar,
    QPushButton,
    QSpinBox,
)

from lumacryst.analysis import phonons as ph
from lumacryst.analysis import quasi_harmonic as qh
from lumacryst.gui.background import run_files
from lumacryst.gui.builder_dialogs import _spin
from lumacryst.gui.dft_post_windows import _FigureWindow
from lumacryst.gui.ml_windows import TrainingDftDialog
from lumacryst.gui.surface_tools_windows import _calculators
from lumacryst.gui.toasts import forward, tell
from lumacryst.gui.work_job import WorkJob

#: More atoms than this in the open cell is not a unit cell, and one displacement each.
LARGEST_CELL = 200


class ThermalDftDialog(TrainingDftDialog):
    """The VASP settings and job script of the runs, remembered apart."""

    SETTING = "quasi_harmonic.dft"
    NOTE = ("Every run is a static calculation: nothing moves. Forces from small displacements "
            "need a tight convergence, so EDIFF is 1E-8, and one k-point mesh is used at every "
            "volume. POTCARs come from the folder set in Electronic → VASP "
            "Inputs. submit_all.sh submits each folder and skips those whose run has "
            "finished.")  # fmt: skip

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("DFT Inputs for the Thermal Expansion")


class ThermalWindow(_FigureWindow):
    title = "Thermal Expansion"
    button = "Compute in the App"
    PANEL = 460
    note = (
        "Phonons at several volumes give the free energy F(V, T); its minimum is the volume at "
        "each temperature (quasi-harmonic approximation, phonopy). Good to about half the "
        "melting point: the change of each vibration with temperature is left out, and so are "
        "electrons, magnetism and vacancies. Relax the crystal first."
    )

    def __init__(self, main=None):
        super().__init__(main)
        self.cells = [QSpinBox() for _ in range(3)]
        cells = QHBoxLayout()
        for box in self.cells:
            box.setRange(1, 12)
            box.setValue(2)
            cells.addWidget(box)
        self.points = QSpinBox()
        self.points.setRange(qh.LEAST, 21)
        self.points.setValue(9)
        self.low = _spin(-20.0, -0.5, -4.0, 0.5, " %", 1)
        self.high = _spin(0.5, 40.0, 8.0, 0.5, " %", 1)
        self.high.setToolTip("Further above than below: heat expands the crystal")
        span = QHBoxLayout()
        span.addWidget(self.low)
        span.addWidget(self.high)
        self.amplitude = _spin(0.001, 0.2, 0.01, 0.005, " Å", 3)
        self.hottest = _spin(100.0, 5000.0, 1000.0, 100.0, " K", 0)
        self.calculator = _calculators()
        write = QPushButton("Write Inputs…")
        write.clicked.connect(lambda: self.write_dialog())
        read = QPushButton("Read Runs…")
        read.clicked.connect(lambda: self.read_dialog())
        table = QPushButton("Save Table…")
        table.clicked.connect(lambda: self.table_dialog())
        files = QHBoxLayout()
        for button in (write, read, table):
            files.addWidget(button)
        self.form.addRow("Supercell", cells)
        self.form.addRow("Volumes", self.points)
        self.form.addRow("From, to", span)
        self.form.addRow("Displacement", self.amplitude)
        self.form.addRow("Up to", self.hottest)
        self.form.addRow("Calculator", self.calculator)
        self.form.addRow("DFT runs", files)
        self.progress = QProgressBar()
        self.progress.setVisible(False)
        self.stop_button = QPushButton("Stop")
        self.stop_button.clicked.connect(lambda: self.stop())
        self.stop_button.setVisible(False)
        row = QHBoxLayout()
        row.addWidget(self.progress, 1)
        row.addWidget(self.stop_button)
        self.left.insertLayout(2, row)
        self._structure = None
        self.job = None

    def set_data(self, data) -> None:
        s = getattr(data, "structure", None)
        self._structure = s if s is not None and s.has_cell else None
        if self._structure is not None and len(self._structure) <= LARGEST_CELL:
            for box, n in zip(self.cells, ph.suggested_supercell(self._structure.to_ase()),
                              strict=True):  # fmt: skip
                box.setValue(n)

    def _checked(self):
        if self._structure is None:
            raise ph.PhononError("Open a crystal first.")
        if len(self._structure) > LARGEST_CELL:
            raise ph.PhononError(f"The open structure has {len(self._structure)} atoms; this is "
                                 f"for a crystal's unit cell, up to {LARGEST_CELL}.")  # fmt: skip
        ph._need()
        return self._structure

    def _sampling(self) -> dict:
        return {"supercell": tuple(b.value() for b in self.cells),
                "amplitude": float(self.amplitude.value()), "points": int(self.points.value()),
                "low": self.low.value() / 100, "high": self.high.value() / 100}  # fmt: skip

    def _compute(self):
        """Compute in the App: starts the job; the result comes with its signal."""
        self.start()
        return None

    def start(self):
        if self.job is not None:
            return None
        structure, sampling = self._checked(), self._sampling()
        key, hottest = self.calculator.currentData(), float(self.hottest.value())
        self.summary.setPlainText("Computing the phonons at each volume. You can go on working.")
        self.figure.clear()
        self.canvas.draw_idle()
        job = WorkJob(self.title, lambda progress: qh.compute(
            structure, key, t_max=hottest, progress=progress, **sampling), self)  # fmt: skip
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

    def _progressed(self, job, done: int, total: int, text: str) -> None:
        if job is self.job:
            self.progress.setRange(0, max(1, total))
            self.progress.setValue(done)
            self.progress.setFormat(text + job.time_left(done, total))

    def _over(self, job) -> bool:
        if job is not self.job:
            return False
        self.job = None
        self._busy(False)
        return True

    def _done(self, job, result) -> None:
        if self._over(job):
            self._show(result)
            tell(self.main, "Thermal expansion ready",
                 f"{result.at('linear', 300) * 1e6:.1f} × 10⁻⁶ per K at 300 K", forward(self),
                 "Show", started=job.started_at, window=self)  # fmt: skip

    def _failed(self, job, why: str) -> None:
        if self._over(job):
            self.summary.setPlainText(why)
            tell(self.main, "Thermal expansion failed", why.splitlines()[-1] if why else "",
                 forward(self), "Show", failed=True, window=self)  # fmt: skip

    def _stopped(self, job) -> None:
        if self._over(job):
            self.summary.setPlainText("Stopped. Every volume is needed, so nothing is shown.")

    # ------------------------------------------------------------------- DFT runs
    def write_inputs(self, folder, settings=None, job=None, parallel=None):
        from lumacryst.io import potcar as pot

        try:
            structure, sampling = self._checked(), self._sampling()
            written = run_files(self, "Writing the inputs", lambda: qh.write(
                structure, folder, settings, pot.configured_library(), job, parallel,
                **sampling))  # fmt: skip
        except (ValueError, OSError, pot.PotcarError) as error:
            self.summary.setPlainText(str(error))
            return None
        self.summary.setPlainText(
            f"Wrote {len(written)} static runs to {Path(folder).name}: at each of "
            f"{sampling['points']} volumes the unit cell and its displaced supercells. Run them, "
            "then Read Runs with that folder."
        )
        return written

    def write_dialog(self):
        from lumacryst.gui.dialogs import exec_modal

        try:
            self._checked()
        except ValueError as error:
            self.summary.setPlainText(str(error))
            return None
        dialog = ThermalDftDialog(self)
        if not exec_modal(dialog, self):
            return None
        dialog.remember()
        folder = QFileDialog.getExistingDirectory(self, "Folder for the runs")
        if not folder:
            return None
        return self.write_inputs(folder, dialog.vasp_settings(), dialog.job(), dialog.parallel())

    def read_runs(self, folder):
        try:
            result = run_files(self, "Reading the runs",
                               lambda: qh.read(folder, float(self.hottest.value())))  # fmt: skip
        except (ValueError, OSError, KeyError) as error:
            self.summary.setPlainText(str(error))
            return None
        return self._show(result)

    def read_dialog(self):
        folder = QFileDialog.getExistingDirectory(self, "Folder of the runs")
        return self.read_runs(folder) if folder else None

    # --------------------------------------------------------------------- results
    def _show(self, result):
        self.result = result
        self.summary.setPlainText(result.summary())
        self._draw()
        self.canvas.draw_idle()
        if self.main is not None:
            self.main.note_use("quasi_harmonic")
        return result

    def _text(self) -> str:
        return self.result.summary()

    def _draw(self) -> None:
        r = self.result
        self.figure.clear()
        axes = self.figure.subplots(2, 2)
        t = r.temperatures
        for ax, y, label in (
            (axes[0, 0], r.volume, "Volume (Å³/atom)"),
            (axes[0, 1], r.linear * 1e6, "Linear expansion (10⁻⁶/K)"),
            (axes[1, 0], r.bulk_modulus, "Bulk modulus (GPa)"),
            (axes[1, 1], r.heat_capacity, "Heat capacity Cp (J/K/mol of atoms)"),
        ):
            ax.plot(t, y, color="#0072B2", lw=1.6)
            ax.set_xlabel("Temperature (K)")
            ax.set_ylabel(label, fontsize=9)
            ax.set_xlim(0, t[-1])
        past = r.volume > r.volumes.max()
        if past.any():  # an extrapolation: said in the summary, shown here
            for ax in axes.flat:
                ax.axvspan(t[past][0], t[-1], color="#D55E00", alpha=0.15, lw=0)

    def table_dialog(self):
        if self.result is None:
            self.summary.setPlainText("Compute or read the runs first.")
            return None
        path, _ = QFileDialog.getSaveFileName(self, "Save Table", "thermal_expansion.csv",
                                              "CSV (*.csv)")  # fmt: skip
        return self.save_table(path) if path else None

    def save_table(self, path) -> Path:
        Path(path).write_text(self.result.table(), encoding="utf-8")
        return Path(path)

    def closeEvent(self, event) -> None:
        self.stop()
        super().closeEvent(event)
