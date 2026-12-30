"""The computational potentiostat (R44): cell, run folder and results, one window."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from lumacryst.gui.background import run_files
from lumacryst.gui.builder_dialogs import _ispin, _spin
from lumacryst.gui.ml_windows import _note, _summary_box
from lumacryst.gui.plot_toolbar import PlotToolbar

PAGES = ("cell", "run", "results")
SPECIES_COLOURS = {"OH": "#2b6cb0", "H": "#7a7a7a", "H2": "#c05cc0", "H3O+": "#2f9e44",
                   "O": "#8b1a1a", "dissolved metal": "#d4a017", "H2O": "#bbbbbb"}  # fmt: skip


def _row(*widgets) -> QWidget:
    box = QWidget()
    row = QHBoxLayout(box)
    row.setContentsMargins(0, 0, 0, 0)
    for w in widgets:
        row.addWidget(QLabel(w) if isinstance(w, str) else w)
    return box


class PotentiostatWindow(QWidget):
    title = "Potentiostat"

    def __init__(self, main=None):
        super().__init__(main, Qt.WindowType.Window)
        self.main = main
        self.setWindowTitle(self.title)
        self.resize(1120, 700)
        self.slab = None  # ase.Atoms of the open structure
        self.cell = None  # PotentiostatCell
        self.run = None  # io.potentiostat.Run
        self.species = None
        self.tabs = QTabWidget()
        self.tabs.addTab(self._cell_page(), "Cell")
        self.tabs.addTab(self._run_page(), "Run")
        self.tabs.addTab(self._results_page(), "Results")
        lay = QVBoxLayout(self)
        lay.addWidget(self.tabs)

    def show_page(self, page: str) -> None:
        self.tabs.setCurrentIndex(PAGES.index(page))

    def set_data(self, data) -> None:
        s = getattr(data, "structure", None)
        self.slab = s.to_ase() if s is not None and s.has_cell else None
        if self.slab is None:
            self.source_note.setText("Open a metal slab (or a cell built here) first.")
        elif "Ne" in self.slab.get_chemical_symbols():
            self.source_note.setText(f"The open structure ({s.formula}) holds a Ne layer: "
                                     "Use the Open Structure takes it as the cell.")  # fmt: skip
        else:
            self.source_note.setText(f"From the open slab: {s.formula}, {len(s)} atoms.")

    # ================================================================== cell
    def _cell_page(self) -> QWidget:
        from lumacryst.builders.fill import SALT_MIXTURES

        page = QWidget()
        form = QFormLayout()
        self.source_note = _note("Open a metal slab first.")
        self.electrolyte = QComboBox()
        self.electrolyte.addItem("Water", "water")
        for label in SALT_MIXTURES:
            self.electrolyte.addItem(label, label)
        self.electrolyte.addItem("None (empty cell)", "none")
        self.electrolyte.currentIndexChanged.connect(lambda _i: self._electrolyte_chosen())
        self.density = _spin(0.1, 5.0, 1.0, 0.05, " g/cm³", 3)
        self.count = _ispin(0, 5000, 0)
        self.count.setSpecialValueText("from the density")
        self.count.setToolTip("Molecules (water) or formula units (salt); the paper has "
                              "64 H2O in a 3 × 4 Mg(0001) cell")  # fmt: skip
        self.solutes = QLineEdit()
        self.solutes.setPlaceholderText("e.g. HF: 1, CrF2: 1")
        self.gap = _spin(6.0, 60.0, 16.65, 0.5, " Å", 2)
        self.vacuum = _spin(4.0, 60.0, 12.0, 1.0, " Å", 1)
        self.fixed_layers = _ispin(0, 20, 2)
        self.seed = _ispin(0, 1 << 30, 0)
        self.metal = QLineEdit()
        self.metal.setPlaceholderText("the metal's elements, if not guessed right")
        build = QPushButton("Build the Cell")
        build.clicked.connect(lambda: self.build())
        use = QPushButton("Use the Open Structure")
        use.setToolTip("A cell built here and equilibrated (for example with Run MD): its Ne "
                       "layer, metal and electrolyte are found again")  # fmt: skip
        use.clicked.connect(lambda: self.use_open())
        show = QPushButton("Open as Tab")
        show.clicked.connect(lambda: self.open_cell())
        form.addRow(self.source_note)
        form.addRow("Electrolyte", self.electrolyte)
        form.addRow("Density", self.density)
        form.addRow("Or a number", self.count)
        form.addRow("Solutes", self.solutes)
        form.addRow("Metal to Ne plane", self.gap)
        form.addRow("Vacuum", self.vacuum)
        form.addRow("Metal layers held", self.fixed_layers)
        form.addRow("Seed", self.seed)
        form.addRow("Metal elements", self.metal)
        form.addRow("", _row(build, use))
        form.addRow("", show)
        self.cell_summary = _summary_box()
        lay = QHBoxLayout(page)
        left = QVBoxLayout()
        left.addWidget(_note(
            "The cell of Surendralal et al. (Phys. Rev. Lett. 120, 246801, 2018): the open "
            "metal slab, an electrolyte, and a layer of Ne whose charge is set through the "
            "valence of its pseudopotential, so the cell stays neutral. The defaults are the "
            "paper's: 16.65 Å from the metal surface to the Ne plane, 12 Å of vacuum with the "
            "dipole correction in its middle. The electrolyte is laid out on a lattice and "
            "turned at random: equilibrate it before switching the potential on."))  # fmt: skip
        left.addLayout(form)
        left.addStretch(1)
        lay.addLayout(left, 1)
        lay.addWidget(self.cell_summary, 1)
        return page

    def _electrolyte_chosen(self) -> None:
        from lumacryst.builders.potentiostat_cell import salt_density

        data = self.electrolyte.currentData()
        if data == "water":
            self.density.setValue(1.0)
        elif data != "none":
            density = salt_density(data)
            if density:
                self.density.setValue(density)
        self.density.setEnabled(data != "none")
        self.count.setEnabled(data != "none")

    def cell_settings(self):
        from lumacryst.builders.potentiostat_cell import CellSettings

        return CellSettings(gap=self.gap.value(), vacuum=self.vacuum.value(),
                            electrolyte=self.electrolyte.currentData(),
                            density=self.density.value(),
                            count=int(self.count.value()) or None,
                            solutes=self.solutes.text(),
                            fixed_layers=int(self.fixed_layers.value()),
                            seed=int(self.seed.value()))  # fmt: skip

    def build(self):
        from lumacryst.builders.fill import FillError
        from lumacryst.builders.potentiostat_cell import CellError, build_cell

        if self.slab is None:
            self.cell_summary.setPlainText("Open a metal slab first.")
            return None
        try:
            self.cell = build_cell(self.slab, self.cell_settings())
        except (CellError, FillError, ValueError) as error:
            self.cell_summary.setPlainText(str(error))
            return None
        self.cell_summary.setPlainText(self.cell.summary())
        self._cell_changed()
        return self.cell

    def use_open(self):
        from lumacryst.builders.potentiostat_cell import CellError, cell_from_atoms

        if self.slab is None:
            self.cell_summary.setPlainText("Open the cell first.")
            return None
        metal = set(self.metal.text().replace(",", " ").split()) or None
        try:
            self.cell = cell_from_atoms(self.slab, metal)
        except CellError as error:
            self.cell_summary.setPlainText(str(error))
            return None
        self.cell_summary.setPlainText(self.cell.summary())
        self._cell_changed()
        return self.cell

    def open_cell(self):
        if self.cell is None and self.build() is None:
            return None
        if self.main is not None:
            from lumacryst.gui.surface_tools_windows import _open_in_tab

            _open_in_tab(self.main, self.cell.atoms, "Potentiostat cell")
        return self.cell

    def _cell_changed(self) -> None:
        if self.cell is not None:
            c = self.cell
            self.cell_note.setText(
                f"Cell: {c.atoms.get_chemical_formula()}, {len(c.atoms)} atoms, {c.n_counter} Ne."
            )

    # ================================================================== run
    def _run_page(self) -> QWidget:
        page = QWidget()
        form = QFormLayout()
        self.cell_note = _note("Build the cell on the first page.")
        self.kind = QComboBox()
        self.kind.addItem("Constant voltage, reached in steps", "constant")
        self.kind.addItem("Linear sweep (as in the paper)", "sweep")
        self.kind.addItem("Table of times and voltages", "table")
        self.kind.currentIndexChanged.connect(lambda _i: self._kind_chosen())
        self.target = _spin(-5.0, 5.0, 1.0, 0.05, " V", 3)
        self.ramp = _spin(0.0, 2.0, 0.17, 0.01, " V", 3)
        self.ramp.setSpecialValueText("at once")
        self.ramp.setToolTip("Steps of 0.15-0.20 V every few ps keep VASP converging "
                             "(Surendralal et al., Supplemental Material)")  # fmt: skip
        self.start = _spin(-5.0, 5.0, 0.86, 0.05, " V", 3)
        self.step = _spin(-2.0, 2.0, 0.17, 0.01, " V", 3)
        self.every = _spin(0.1, 100.0, 5.0, 0.5, " ps", 2)
        self.table = QLineEdit()
        self.table.setPlaceholderText("ps and V pairs, e.g. 0 0.5; 5 1.0; 10 1.5")
        self.hold = _spin(0.0, 100.0, 1.0, 0.5, " ps", 2)
        self.hold.setToolTip("At q = 0 first: gives the open-circuit voltage")
        self.total = _spin(0.5, 10000.0, 50.0, 5.0, " ps", 1)
        self.segment = _ispin(10, 100000, 250)
        self.segment.setToolTip("MD steps between two updates of the charge")
        self.timestep = _spin(0.1, 5.0, 1.0, 0.1, " fs", 2)
        self.temperature = _spin(1.0, 5000.0, 450.0, 25.0, " K", 1)
        self.encut = _spin(100.0, 2000.0, 500.0, 10.0, " eV", 0)
        self.spin = QCheckBox("Spin-polarised (ISPIN = 2)")
        self.gain = _spin(0.0, 10.0, 0.0, 0.01, " e/V", 4)
        self.gain.setSpecialValueText("learnt from the run")
        self.du_max = _spin(0.05, 2.0, 0.3, 0.05, " V", 2)
        self.du_max.setToolTip("The most voltage error corrected in one segment")
        saved = self._saved_job()
        self.vasp = QLineEdit(str(saved.get("vasp", "srun vasp_gam")))
        self.scheduler = QComboBox()
        self.scheduler.addItem("No batch script", "")
        self.scheduler.addItem("SLURM", "slurm")
        self.scheduler.addItem("PBS", "pbs")
        self.scheduler.setCurrentIndex(max(0, self.scheduler.findData(saved.get("scheduler", ""))))
        self.nodes = _ispin(1, 1000, int(saved.get("nodes", 1)))
        self.tasks = _ispin(1, 512, int(saved.get("tasks", 64)))
        self.walltime = QLineEdit(str(saved.get("walltime", "24:00:00")))
        self.partition = QLineEdit(str(saved.get("partition", "")))
        self.partition.setPlaceholderText("partition")
        self.modules = QLineEdit(str(saved.get("modules", "")))
        self.modules.setPlaceholderText("modules to load, separated by spaces")
        self.setup = QLineEdit(str(saved.get("setup", "")))
        self.setup.setPlaceholderText(
            "lines run after the modules, separated by ';', "
            "e.g. source ~/envs/py/bin/activate")  # fmt: skip
        self.setup.setToolTip(
            "Run in job.sh after the modules are loaded and before potentiostat.py: the "
            "controller needs Python 3.8 or later with NumPy, which the modules for VASP "
            "may not give (AlmaLinux 8's own python3 is 3.6). Separate several commands "
            "with ';'")  # fmt: skip
        write = QPushButton("Write Run Folder…")
        write.clicked.connect(lambda: self.write_dialog())
        preview = QPushButton("List the Targets")
        preview.clicked.connect(lambda: self.preview())
        form.addRow(self.cell_note)
        form.addRow("Voltage", self.kind)
        form.addRow("Target, step", _row(self.target, "in steps of", self.ramp))
        form.addRow("Sweep", _row(self.start, "then +", self.step))
        form.addRow("Every", self.every)
        form.addRow("Table", self.table)
        form.addRow("Open circuit first", self.hold)
        form.addRow("Run length", self.total)
        form.addRow("Segment, time step", _row(self.segment, "steps of", self.timestep))
        form.addRow("Temperature", self.temperature)
        form.addRow("Cutoff", _row(self.encut, self.spin))
        form.addRow("Gain, largest step", _row(self.gain, self.du_max))
        form.addRow("VASP command", self.vasp)
        form.addRow("Batch job", _row(self.scheduler, self.nodes, "×", self.tasks, self.walltime))
        form.addRow("Partition, modules", _row(self.partition, self.modules))
        form.addRow("Set-up line", self.setup)
        form.addRow("", _row(preview, write))
        self.run_summary = _summary_box()
        lay = QHBoxLayout(page)
        left = QVBoxLayout()
        left.addWidget(_note(
            "The run folder for VASP: the cell, POTCAR.base from your library, an INCAR with "
            "the paper's settings and the dipole correction, and potentiostat.py, which runs "
            "VASP in segments and after each one changes the charge q on the metal by "
            "C (U_target − <U>), the control loop of the paper's authors. It needs Python "
            "and NumPy on the cluster, not LumaCryst; run it again after the wall time and "
            "it carries on."))  # fmt: skip
        left.addLayout(form)
        left.addStretch(1)
        lay.addLayout(left, 1)
        lay.addWidget(self.run_summary, 1)
        self._kind_chosen()
        return page

    def _kind_chosen(self) -> None:
        kind = self.kind.currentData()
        self.target.setEnabled(kind == "constant")
        self.ramp.setEnabled(kind == "constant")
        self.start.setEnabled(kind == "sweep")
        self.step.setEnabled(kind == "sweep")
        self.every.setEnabled(kind != "table")
        self.table.setEnabled(kind == "table")

    def run_settings(self):
        from lumacryst.io.potentiostat import PotentiostatSettings, parse_table

        kind = self.kind.currentData()
        return PotentiostatSettings(
            kind=kind, target=self.target.value(), ramp_step=self.ramp.value(),
            start=self.start.value(), step=self.step.value(), every_ps=self.every.value(),
            table=parse_table(self.table.text()) if kind == "table" else [],
            hold_ps=self.hold.value(), total_ps=self.total.value(),
            steps_per_segment=int(self.segment.value()), timestep_fs=self.timestep.value(),
            temperature=self.temperature.value(), encut=self.encut.value(),
            spin=self.spin.isChecked(), gain=self.gain.value() or None,
            du_max=self.du_max.value(), vasp_command=self.vasp.text().strip() or "vasp_gam",
        )  # fmt: skip

    JOB_KEY = "potentiostat_job"

    @classmethod
    def _saved_job(cls) -> dict:
        from lumacryst.core import settings as stored

        saved = stored.get(cls.JOB_KEY, {}) or {}
        return saved if isinstance(saved, dict) else {}

    def remember_job(self) -> None:
        """Keep the VASP command and batch-job fields for the next session: they are the
        cluster's, not the run's."""
        from lumacryst.core import settings as stored

        stored.set(self.JOB_KEY, {
            "vasp": self.vasp.text(), "scheduler": self.scheduler.currentData() or "",
            "nodes": int(self.nodes.value()), "tasks": int(self.tasks.value()),
            "walltime": self.walltime.text(), "partition": self.partition.text(),
            "modules": self.modules.text(), "setup": self.setup.text(),
        })  # fmt: skip

    def _job(self):
        from lumacryst.io.jobscripts import JobSpec

        scheduler = self.scheduler.currentData()
        if not scheduler:
            return None
        command = self.vasp.text().split()[-1] if self.vasp.text().split() else "vasp_gam"
        setup = "\n".join(part.strip() for part in self.setup.text().split(";") if part.strip())
        return JobSpec(scheduler=scheduler, name="potentiostat", nodes=int(self.nodes.value()),
                       tasks_per_node=int(self.tasks.value()), walltime=self.walltime.text(),
                       partition=self.partition.text(), modules=self.modules.text().split(),
                       command=command, setup=setup)  # fmt: skip

    def preview(self):
        from lumacryst.io import potentiostat_driver as drv
        from lumacryst.io.potentiostat import PotentiostatError

        try:
            s = self.run_settings()
            schedule = s.schedule()
        except (PotentiostatError, ValueError) as error:
            self.run_summary.setPlainText(str(error))
            return None
        dt = s.steps_per_segment * s.timestep_fs / 1000.0
        lines = ["Segment start, target (open circuit taken as 0 V here):"]
        t, last = 0.0, object()
        count = 0
        while t < s.total_ps - 1e-9:
            u = drv.target_at(schedule, t, 0.0)
            if u != last:
                lines.append(f"  {t:8.2f} ps  " + ("q = 0 (open circuit)" if u is None
                                                    else f"{u:+.3f} V"))  # fmt: skip
                last = u
            t += dt
            count += 1
        lines.append(f"{count} segments of {s.steps_per_segment} steps")
        self.run_summary.setPlainText("\n".join(lines))
        return lines

    def write_run(self, folder):
        from lumacryst.io import potcar as pot
        from lumacryst.io.jobscripts import JobScriptError
        from lumacryst.io.potentiostat import PotentiostatError, write_run

        if self.cell is None and self.build() is None:
            self.run_summary.setPlainText("Build the cell on the first page first.")
            return None
        try:
            cell, settings, job = self.cell, self.run_settings(), self._job()
            written = run_files(self, "Writing the run", lambda: write_run(
                cell, folder, settings, library=pot.configured_library(), job=job))  # fmt: skip
        except (PotentiostatError, JobScriptError, ValueError, OSError) as error:
            self.run_summary.setPlainText(str(error))
            return None
        self.run_summary.setPlainText(written.summary())
        return written

    def write_dialog(self):
        folder = QFileDialog.getExistingDirectory(self, "An empty folder for the run")
        if not folder:
            return None
        self.remember_job()
        return self.write_run(folder)

    # ================================================================== results
    def _results_page(self) -> QWidget:
        page = QWidget()
        read = QPushButton("Read Run…")
        read.clicked.connect(lambda: self.read_dialog())
        species = QPushButton("Species")
        species.setToolTip(
            "What forms at the interface: OH, O, H, H2, H3O+ and metal "
            "that left the surface, by height against time (the paper's "
            "Fig. 2)"
        )
        species.clicked.connect(lambda: self.show_species())
        trajectory = QPushButton("Open Trajectory")
        trajectory.clicked.connect(lambda: self.open_trajectory())
        self.every_frame = _ispin(1, 10000, 10)
        self.every_frame.setToolTip("Every Nth MD step of the trajectory")
        self.results_summary = _summary_box()
        self.results_summary.setMaximumHeight(170)
        self.figure = Figure(figsize=(9, 4.2), dpi=100, layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.figure)
        lay = QVBoxLayout(page)
        lay.addWidget(_note(
            "The voltage and the charge against time from potentiostat.py's files (the "
            "paper's Fig. 3), the current the potentiostat supplies, and the species at the "
            "interface along the trajectory."))  # fmt: skip
        lay.addWidget(_row(read, species, trajectory, "every", self.every_frame, "steps"))
        lay.addWidget(self.results_summary)
        lay.addWidget(PlotToolbar(self.canvas, self))
        lay.addWidget(self.canvas, 1)
        return page

    def read_run(self, folder):
        from lumacryst.io.potentiostat import PotentiostatError, read_run

        try:
            self.run = run_files(self, "Reading the run", lambda: read_run(folder))
        except (PotentiostatError, OSError, KeyError, ValueError) as error:
            self.results_summary.setPlainText(str(error))
            return None
        self.species = None
        self.results_summary.setPlainText(self.run.summary())
        self._plot_run()
        return self.run

    def read_dialog(self):
        folder = QFileDialog.getExistingDirectory(self, "The potentiostat run folder")
        return self.read_run(folder) if folder else None

    def _plot_run(self) -> None:
        r = self.run
        self.figure.clear()
        ax = self.figure.add_subplot(1, 2, 1)
        ax.plot(r.t, r.u, color="#9ecae1", lw=0.6, label="instantaneous")
        if r.segments:
            mid = [0.5 * (s["t_start"] + s["t_end"]) for s in r.segments]
            ax.plot(mid, [s["u_mean"] for s in r.segments], "x-", color="#d62728", ms=4,
                    lw=0.8, label="segment average")  # fmt: skip
        ax.step(r.t, r.target, where="post", color="black", lw=1.2, label="target")
        ax.set_xlabel("t (ps)")
        ax.set_ylabel("U (V)")
        ax.legend(frameon=False, fontsize=8, loc="upper left")
        twin = ax.twinx()
        twin.plot(r.t, r.q, color="#2ca02c", lw=1.0)
        twin.set_ylabel("q on Ne (e)", color="#2ca02c")
        cx = self.figure.add_subplot(1, 2, 2)
        t, _i = r.current
        if len(t):
            cx.plot(t, r.current_density(), "o-", ms=3, color="#444444")
        cx.axhline(0, color="#bbbbbb", lw=0.8)
        cx.set_xlabel("t (ps)")
        cx.set_ylabel("current density (mA/cm²)")
        self.canvas.draw_idle()

    def show_species(self):
        from lumacryst.analysis.interface_species import SPECIES, timeline
        from lumacryst.io.potentiostat import read_frames

        if self.run is None:
            self.results_summary.setPlainText("Read a run first.")
            return None
        frames, times = read_frames(self.run.folder, int(self.every_frame.value()))
        if not frames:
            self.results_summary.setPlainText("No trajectory (XDATCAR) in the run's chunks.")
            return None
        metal = set(self.metal.text().replace(",", " ").split()) or None
        try:
            self.species = timeline(frames, times, metal)
        except ValueError as error:
            self.results_summary.setPlainText(str(error))
            return None
        self.results_summary.setPlainText(self.species.summary())
        self.figure.clear()
        ax = self.figure.add_subplot(1, 2, 1)
        for name in SPECIES:
            if name == "H2O" or not self.species.heights[name]:
                continue
            pts = np.array(self.species.heights[name])
            ax.plot(pts[:, 0], pts[:, 1], ".", ms=2, color=SPECIES_COLOURS[name], label=name)
        ax.axhline(0, color="#d4a017", lw=1)
        ax.set_xlabel("t (ps)")
        ax.set_ylabel("height above the metal surface (Å)")
        ax.legend(frameon=False, fontsize=8, markerscale=4)
        bx = self.figure.add_subplot(1, 2, 2)
        for name in SPECIES:
            c = self.species.counts[name]
            if name != "H2O" and c.any():
                bx.plot(self.species.times, c, color=SPECIES_COLOURS[name], label=name)
        bx.set_xlabel("t (ps)")
        bx.set_ylabel("number")
        bx.legend(frameon=False, fontsize=8)
        self.canvas.draw_idle()
        return self.species

    def open_trajectory(self):
        from ase.io import write

        from lumacryst.io.potentiostat import read_frames

        if self.run is None:
            self.results_summary.setPlainText("Read a run first.")
            return None
        frames, _times = read_frames(self.run.folder, int(self.every_frame.value()))
        if not frames:
            self.results_summary.setPlainText("No trajectory (XDATCAR) in the run's chunks.")
            return None
        path = Path(tempfile.mkdtemp(prefix="lumacryst-potentiostat-")) / "trajectory.extxyz"
        write(path, frames, format="extxyz")
        if self.main is not None:
            self.main.open_file(path)
        return path
