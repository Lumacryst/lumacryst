"""Phonons (K05) and mode animation (E17)."""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from lumacryst.analysis import calculators
from lumacryst.analysis import phonons as ph
from lumacryst.gui import theme
from lumacryst.gui.background import run_files
from lumacryst.gui.toasts import forward, tell


class PhononWindow(QWidget):
    def __init__(self, main=None):
        super().__init__(main, Qt.WindowType.Window)
        self.main = main
        self.setWindowTitle("Phonons")
        self.resize(980, 640)
        self.setup = None
        self.result = None
        self.structure = None

        self.cells = []
        row = QHBoxLayout()
        for _ in range(3):
            s = QSpinBox()
            s.setRange(1, 12)
            s.setValue(2)
            row.addWidget(s)
            self.cells.append(s)
        cells = QWidget()
        cells.setLayout(row)
        self.amplitude = QDoubleSpinBox()
        self.amplitude.setRange(0.001, 0.2)
        self.amplitude.setDecimals(3)
        self.amplitude.setValue(0.01)
        self.amplitude.setSuffix(" Å")
        self.calculator = QComboBox()
        for c in calculators.CALCULATORS.values():
            there = calculators.installed(c.key)
            self.calculator.addItem(c.name if there else f"{c.name} (Help → Add-ons)", c.key)
            self.calculator.model().item(self.calculator.count() - 1).setEnabled(there)
        from lumacryst.gui.model_choice import offer_models

        offer_models(self.calculator)
        form = QFormLayout()
        form.addRow("Supercell", cells)
        form.addRow("Displacement", self.amplitude)
        form.addRow("Calculator", self.calculator)
        self.run_button = QPushButton("Compute in the App")
        self.run_button.setToolTip(
            "Forces from the chosen calculator, in the background: the progress and Stop "
            "are here and in the main window's status bar"
        )
        self.run_button.clicked.connect(lambda: self.start())
        write = QPushButton("Write Displaced Cells…")
        write.clicked.connect(lambda: self.write_inputs())
        read = QPushButton("Read Forces from Runs…")
        read.clicked.connect(lambda: self.read_runs())
        self.reset_button = QPushButton("Reset")
        self.reset_button.setToolTip("Clear the results and plots, to start another calculation")
        self.reset_button.clicked.connect(lambda: self.reset())
        # one under the other: side by side, three labels did not fit and were cut off
        buttons = QVBoxLayout()
        for b in (self.run_button, write, read, self.reset_button):
            buttons.addWidget(b)
        self.progress = QProgressBar()
        self.progress.setTextVisible(True)
        self.progress.setVisible(False)
        self.stop_button = QPushButton("Stop")
        self.stop_button.setVisible(False)
        self.stop_button.clicked.connect(lambda: self.stop())
        running = QHBoxLayout()
        running.addWidget(self.progress, 1)
        running.addWidget(self.stop_button)
        self.job = None
        self.summary = QLabel("")
        self.summary.setWordWrap(True)
        self.summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)

        self.bands_figure = Figure(figsize=(7, 4.5), dpi=100)
        self.bands_canvas = FigureCanvasQTAgg(self.bands_figure)
        self.thermo_figure = Figure(figsize=(7, 4.5), dpi=100)
        self.thermo_canvas = FigureCanvasQTAgg(self.thermo_figure)
        self.modes = QListWidget()
        self.modes.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.mode_amplitude = QDoubleSpinBox()
        self.mode_amplitude.setRange(0.01, 2.0)
        self.mode_amplitude.setValue(0.3)
        self.mode_amplitude.setSuffix(" Å")
        animate = QPushButton("Animate in a New Tab")
        animate.clicked.connect(lambda: self.animate())
        export_modes = QPushButton("Export Modes…")
        export_modes.setToolTip(
            "Write every mode at Γ into a folder: a table of frequencies and atomic "
            "displacements, and one animation file per mode"
        )
        export_modes.clicked.connect(lambda: self.export_modes())
        mode_tab = QWidget()
        mode_lay = QVBoxLayout(mode_tab)
        mode_lay.addWidget(QLabel("Modes at Γ"))
        mode_lay.addWidget(self.modes, 1)
        mode_form = QFormLayout()
        mode_form.addRow("Largest displacement", self.mode_amplitude)
        mode_lay.addLayout(mode_form)
        mode_lay.addWidget(animate)
        mode_lay.addWidget(export_modes)
        self.tabs = QTabWidget()
        self.tabs.addTab(self.bands_canvas, "Bands and DOS")
        self.tabs.addTab(self.thermo_canvas, "Thermal Properties")
        self.tabs.addTab(mode_tab, "Modes")
        save = QPushButton("Export Figure…")
        save.clicked.connect(lambda: self.export_figure())

        left = QVBoxLayout()
        left.addLayout(form)
        left.addLayout(buttons)
        left.addLayout(running)
        left.addWidget(self.summary, 1)
        note = QLabel(
            theme.span(
                "Finite displacements with phonopy. In the app the forces come from a cheap "
                "potential; for DFT, write the displaced cells, run them, and read the forces "
                "back from the same folder."
            )
        )
        note.setWordWrap(True)
        left.addWidget(note)
        left.addWidget(save)
        left_widget = QWidget()
        left_widget.setLayout(left)
        left_widget.setFixedWidth(360)
        lay = QHBoxLayout(self)
        lay.addWidget(left_widget)
        lay.addWidget(self.tabs, 1)

    # ------------------------------------------------------------------ data
    def set_data(self, data) -> None:
        self.structure = data.structure if data is not None else None
        self.setup, self.result = None, None
        if self.structure is not None and self.structure.has_cell:
            for box, n in zip(self.cells, ph.suggested_supercell(self.structure.to_ase()),
                              strict=True):  # fmt: skip
                box.setValue(n)
        if not ph.available():
            from lumacryst.core import addons

            self.summary.setText(
                theme.span("Phonons need phonopy. " + addons.hint("phonopy"), "error")
            )

    def _setup(self):
        supercell = tuple(b.value() for b in self.cells)
        return ph.setup(self.structure, supercell, self.amplitude.value())

    def _fail(self, error) -> None:
        self.summary.setText(theme.span(str(error), "error"))

    def reset(self) -> None:
        """Forget the results and clear the plots, ready for another calculation."""
        if self.job is not None:
            return
        self.setup, self.result = None, None
        for figure, canvas in ((self.bands_figure, self.bands_canvas),
                               (self.thermo_figure, self.thermo_canvas)):  # fmt: skip
            figure.clear()
            canvas.draw_idle()
        self.modes.clear()
        self.summary.setText("")

    def compute_here(self):
        """Compute now, in this thread (scripts and tests; the button uses start)."""
        try:
            self.setup = self._setup()
            forces = ph.forces_from_calculator(self.setup, self.calculator.currentData(),
                                               self.structure)  # fmt: skip
            self.result = ph.compute(self.setup, forces)
        except ph.PhononError as e:
            self._fail(e)
            return None
        self._show(calculators.caveat(self.calculator.currentData()))
        return self.result

    # ------------------------------------------------------------------ background
    def start(self):
        """Compute in the background: the window, and the rest of the program, stay
        usable; progress and Stop are here and in the main window's status bar."""
        from lumacryst.gui.phonon_job import PhononJob

        if self.job is not None or self.structure is None:
            return None
        try:
            self.setup = self._setup()
        except ph.PhononError as e:
            self._fail(e)
            return None
        key = self.calculator.currentData()
        job = PhononJob(self.setup, key, self.structure, self)
        job.started_at = time.monotonic()
        job.progressed.connect(self._job_progressed)
        job.done.connect(self._job_done)
        job.failed.connect(self._job_failed)
        job.stopped.connect(self._job_stopped)
        self.job = job
        self._busy(True)
        self.progress.setRange(0, self.setup.n_displacements)
        self.progress.setValue(0)
        self.progress.setFormat(f"0 of {self.setup.n_displacements} displaced cells")
        self.summary.setText(
            f"Computing the forces on {self.setup.n_displacements} displaced supercells of "
            f"{len(self.setup.supercells[0])} atoms. You can go on working meanwhile."
        )
        if self.main is not None:
            self.main.watch_job(job)
        job.start()
        return job

    def stop(self) -> None:
        if self.job is not None:
            self.job.stop()
            self.stop_button.setEnabled(False)
            self.progress.setFormat("stopping after this cell...")

    def _busy(self, on: bool) -> None:
        self.run_button.setEnabled(not on)
        self.reset_button.setEnabled(not on)
        self.progress.setVisible(on)
        self.stop_button.setVisible(on)
        self.stop_button.setEnabled(on)

    def _job_progressed(self, job, done: int, total: int, text: str) -> None:
        if job is self.job:
            self.progress.setRange(0, max(1, total))
            self.progress.setValue(done)
            self.progress.setFormat(f"{done} of {total} displaced cells")

    def _job_over(self, job) -> bool:
        if job is not self.job:
            return False
        self.job = None
        self._busy(False)
        return True

    def _job_done(self, job, result) -> None:
        if self._job_over(job):
            self.result = result
            self._show(calculators.caveat(job.calculator))
            tell(self.main, "Phonons ready",
                 f"{self.setup.n_displacements} displaced cells computed; the dispersion "
                 "and the density of states are in the Phonons window",
                 forward(self), "Show", started=getattr(job, "started_at", None),
                 window=self)  # fmt: skip

    def _job_failed(self, job, why: str) -> None:
        if self._job_over(job):
            self._fail(why)
            tell(self.main, "Phonon calculation failed", str(why).splitlines()[-1],
                 forward(self), "Show", failed=True, window=self)  # fmt: skip

    def _job_stopped(self, job) -> None:
        if self._job_over(job):
            self.summary.setText("Stopped. Nothing was computed to the end.")

    def closeEvent(self, event) -> None:
        if self.job is not None:
            self.job.stop()
        super().closeEvent(event)

    def write_inputs(self, folder: str | None = None):
        try:
            self.setup = self._setup()
        except ph.PhononError as e:
            self._fail(e)
            return None
        folder = folder or QFileDialog.getExistingDirectory(self, "Folder for the Displaced Cells")
        if not folder:
            return None
        setup = self.setup
        try:
            paths = run_files(self, "Writing the displaced cells",
                              lambda: ph.write_displacements(setup, folder))  # fmt: skip
        except (ValueError, OSError) as e:
            self._fail(e)
            return None
        self.summary.setText(f"{len(paths)} displaced supercells written to disp-001 … in "
                             f"{Path(folder).name}, with phonopy_disp.yaml. Run each with the "
                             "same settings (a static run, tight EDIFF), then Read Forces "
                             "from Runs.")  # fmt: skip
        return paths

    def read_runs(self, folder: str | None = None):
        folder = folder or QFileDialog.getExistingDirectory(self, "Folder with the Runs")
        if not folder:
            return None
        try:
            self.setup = setup = self.setup or self._setup()
            self.result = run_files(self, "Reading the runs", lambda: ph.compute(
                setup, ph.forces_from_folder(setup, folder)))  # fmt: skip
        except (ValueError, OSError) as e:
            self._fail(e)
            return None
        self._show("forces from the runs in " + Path(folder).name)
        return self.result

    # ------------------------------------------------------------------ results
    def _show(self, source: str) -> None:
        r = self.result
        self.summary.setText((r.summary() + "\n" + source).replace("\n", "<br>"))
        f = self.bands_figure
        f.clear()
        grid = f.add_gridspec(1, 2, width_ratios=(3, 1), wspace=0.05)
        ax = f.add_subplot(grid[0])
        ax.plot(r.distances, r.frequencies, color="#1f5fbf", lw=1.2)
        for x, _label in r.labels:
            ax.axvline(x, color="0.75", lw=0.7)
        ax.axhline(0, color="0.4", lw=0.7)
        ax.set_xticks([x for x, _ in r.labels], [label for _, label in r.labels])
        ax.set_xlim(r.distances[0], r.distances[-1])
        ax.set_ylabel("Frequency (THz)")
        dos = f.add_subplot(grid[1], sharey=ax)
        dos.plot(r.dos, r.dos_frequencies, color="0.2", lw=1.0)
        dos.fill_betweenx(r.dos_frequencies, 0, r.dos, color="#1f5fbf", alpha=0.25)
        dos.set_xlabel("DOS")
        dos.tick_params(labelleft=False)
        self.bands_canvas.draw_idle()
        t = self.thermo_figure
        t.clear()
        ax = t.add_subplot(111)
        ax.plot(r.temperatures, r.free_energy, label="F (kJ/mol)")
        ax.plot(r.temperatures, r.entropy, label="S (J/K/mol)")
        ax.plot(r.temperatures, r.heat_capacity, label="Cv (J/K/mol)")
        ax.set_xlabel("Temperature (K)")
        ax.legend()
        self.thermo_canvas.draw_idle()
        self.modes.clear()
        for band, freq in ph.gamma_modes(r):
            self.modes.addItem(f"{band + 1}: {freq:8.3f} THz  ({freq * ph.THZ_TO_CM:7.1f} cm⁻¹)")
        if self.main is not None:
            self.main.note_use("phonons")

    def animate(self, band: int | None = None):
        if self.result is None or self.main is None:
            return None
        if band is None:
            band = max(0, self.modes.currentRow())
        from ase.io import write

        frames = ph.mode_frames(self.result, band, amplitude=self.mode_amplitude.value())
        folder = Path(tempfile.mkdtemp(prefix="lumacryst-mode-"))
        path = folder / f"mode-{band + 1}.extxyz"
        write(path, frames)
        self.main.open_file(path)
        return path

    def export_modes(self, folder: str | None = None):
        """Write every mode at Γ into a folder (table and animations)."""
        if self.result is None:
            self.summary.setText(theme.span("Compute the phonons first.", "error"))
            return None
        folder = folder or QFileDialog.getExistingDirectory(self, "Folder for the Modes")
        if not folder:
            return None
        try:
            result, amplitude = self.result, self.mode_amplitude.value()
            paths = run_files(self, "Writing the modes", lambda: ph.write_modes(
                result, folder, amplitude=amplitude))  # fmt: skip
        except (ValueError, OSError) as e:
            self._fail(e)
            return None
        self.summary.setText(
            f"{len(paths) - 1} modes written to {Path(folder).name}: modes.csv (frequencies "
            "and the displacement of each atom) and mode-001.extxyz ... to play."
        )
        return paths

    def export_figure(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Export Figure", "phonons.png",
                                              "PNG (*.png);;PDF (*.pdf);;SVG (*.svg)")  # fmt: skip
        if path:
            fig = self.thermo_figure if self.tabs.currentIndex() == 1 else self.bands_figure
            fig.savefig(path, dpi=300, bbox_inches="tight")
