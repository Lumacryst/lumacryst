"""Dynamics → LAMMPS Inputs (R56): a LAMMPS run of the open structure, written to a folder."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from lumacryst.gui.builder_dialogs import _BuilderDialog, _ispin, _spin
from lumacryst.io import lammps_inputs as li

SETTING = "lammps.inputs"

#: Rows each task shows; the potential, type order and folder are always there.
ROWS = {
    "minimise": ("relax_cell", "cell_freedom", "pressure", "force_tolerance",
                 "max_iterations"),
    "nvt": ("temperature", "timestep", "run_time", "velocities", "seed", "dump_every"),
    "npt": ("temperature", "pressure", "barostat", "timestep", "run_time", "velocities",
            "seed", "dump_every"),
    "nve": ("temperature", "timestep", "run_time", "velocities", "seed", "dump_every"),
    "tensile": ("temperature", "pressure", "timestep", "equilibrate", "axis", "sides_free",
                "strain_rate", "max_strain", "seed", "dump_every"),
    "shear": ("temperature", "pressure", "timestep", "equilibrate", "plane", "strain_rate",
              "max_strain", "seed", "dump_every"),
}  # fmt: skip


def _combo(items: dict[str, str], chosen: str) -> QComboBox:
    box = QComboBox()
    for key, text in items.items():
        box.addItem(text, key)
    box.setCurrentIndex(max(box.findData(chosen), 0))
    return box


class LammpsInputsDialog(_BuilderDialog):
    """Task, potential and run settings; OK writes the folder. Choices are remembered."""

    SETTING = SETTING  # the name they are remembered under

    def __init__(self, structure, parent=None, folder: str | Path | None = None):
        super().__init__("LAMMPS Inputs", parent)
        from lumacryst.core import settings as stored

        self.structure = structure
        self.atoms = structure.to_ase()
        saved = stored.get(self.SETTING, {}) or {}
        if not isinstance(saved, dict):
            saved = {}
        d = li.LammpsSettings()

        def get(key, default):
            value = saved.get(key, default)
            return value if isinstance(value, type(default)) else default

        self.program = _combo({"lammps": "LAMMPS", "gpumd": "GPUMD (a NEP model, on a GPU)"},
                              get("program", d.program))  # fmt: skip
        self.program.setToolTip("GPUMD runs the same tasks with a trained NEP model: it "
                                "writes model.xyz and run.in, and needs an NVIDIA GPU")  # fmt: skip
        self.task = _combo(li.TASKS, get("task", d.task))
        self.style = _combo(li.POTENTIALS, get("pair_style", d.pair_style))
        self.potential = QLineEdit(get("potential", ""))
        self.potential.setPlaceholderText("e.g. Cu_mishin1.eam.alloy, as LAMMPS will find it")
        self.custom = QPlainTextEdit(get("custom_lines", ""))
        self.custom.setPlaceholderText("pair_style lj/cut 10.0\npair_coeff * * 0.0104 3.40")
        self.custom.setMaximumHeight(90)
        self.order = QLineEdit(" ".join(li.type_order(self.atoms)))
        self.order.setToolTip("The elements in LAMMPS type order. A potential file or "
                              "model lists its elements in its own order; any order "
                              "works as long as every element is named.")  # fmt: skip

        self.relax_cell = QCheckBox("Relax the cell too (fix box/relax)")
        self.relax_cell.setChecked(get("relax_cell", d.relax_cell))
        self.cell_freedom = _combo(li.CELL_FREEDOM, get("cell_freedom", d.cell_freedom))
        self.force_tolerance = _spin(1e-10, 1.0, get("force_tolerance", d.force_tolerance),
                                     1e-6, " eV/Å", 10)  # fmt: skip
        self.force_tolerance.setToolTip("LAMMPS stops when the length of the force vector "
                                        "of the whole system falls below this")  # fmt: skip
        self.max_iterations = _ispin(1, 10_000_000, get("max_iterations", d.max_iterations))

        self.temperature = _spin(0.0, 10000.0, get("temperature", d.temperature), 10.0,
                                 " K", 1)  # fmt: skip
        self.pressure = _spin(-1000.0, 1000.0, get("pressure", d.pressure), 0.1, " GPa", 4)
        self.pressure.setToolTip("The pressure the cell is relaxed or held at; in a test, "
                                 "the pressure on the free sides")  # fmt: skip
        self.barostat = _combo(li.CELL_FREEDOM, get("barostat", d.barostat))
        self.timestep = _spin(0.01, 10.0, get("timestep_fs", d.timestep_fs), 0.25, " fs", 3)
        self.run_time = _spin(0.001, 1.0e6, get("run_time", d.run_time), 1.0, " ps", 3)
        self.equilibrate = _spin(0.0, 1.0e4, get("equilibrate", d.equilibrate), 1.0, " ps", 3)
        self.equilibrate.setToolTip("Time at the temperature and pressure before loading")
        self.velocities = QCheckBox("Use the structure's velocities when it has them")
        self.velocities.setChecked(get("keep_velocities", d.keep_velocities))
        self.seed = _ispin(1, 900_000_000, get("seed", d.seed))
        self.dump_every = _spin(0.0, 1.0e4, get("dump_every", d.dump_every), 0.1, " ps", 4)
        self.dump_every.setSpecialValueText("No frames")
        self.axis = _combo({a: f"{a} (along cell vector {v})" for a, v in zip(
            li.AXES, "abc", strict=True)}, get("axis", d.axis))  # fmt: skip
        self.plane = _combo({p: f"{p}: {p[0]} moves in proportion to {p[1]}"
                             for p in li.PLANES}, get("plane", d.plane))  # fmt: skip
        self.sides_free = QCheckBox("Sides free (zero lateral stress); else held")
        self.sides_free.setChecked(get("sides_free", d.sides_free))
        self.strain_rate = _spin(0.001, 1000.0, get("strain_rate", d.strain_rate) / 1e9, 0.1,
                                 " × 10⁹ /s", 3)  # fmt: skip
        self.max_strain = _spin(0.0001, 5.0, get("max_strain", d.max_strain), 0.01, "", 4)

        self.folder = QLineEdit(str(folder) if folder else str(Path.home() / "lammps"))
        browse = QPushButton("Browse…")
        browse.clicked.connect(lambda: self.choose_folder())
        where = QHBoxLayout()
        where.addWidget(self.folder, 1)
        where.addWidget(browse)

        self.rows = {
            "relax_cell": self.relax_cell, "cell_freedom": self.cell_freedom,
            "pressure": self.pressure, "force_tolerance": self.force_tolerance,
            "max_iterations": self.max_iterations, "temperature": self.temperature,
            "barostat": self.barostat, "timestep": self.timestep, "run_time": self.run_time,
            "equilibrate": self.equilibrate, "velocities": self.velocities,
            "seed": self.seed, "dump_every": self.dump_every, "axis": self.axis,
            "plane": self.plane, "sides_free": self.sides_free,
            "strain_rate": self.strain_rate, "max_strain": self.max_strain,
        }  # fmt: skip
        f = self.form
        f.addRow("Program", self.program)
        f.addRow("Task", self.task)
        f.addRow("Potential", self.style)
        f.addRow("Potential file", self.potential)
        f.addRow("Lines", self.custom)
        f.addRow("Type order", self.order)
        f.addRow("", self.relax_cell)
        f.addRow("Cell", self.cell_freedom)
        f.addRow("Temperature", self.temperature)
        f.addRow("Pressure", self.pressure)
        f.addRow("Barostat", self.barostat)
        f.addRow("Force tolerance", self.force_tolerance)
        f.addRow("Iterations at most", self.max_iterations)
        f.addRow("Time step", self.timestep)
        f.addRow("Run for", self.run_time)
        f.addRow("Equilibrate for", self.equilibrate)
        f.addRow("Stretch along", self.axis)
        f.addRow("Shear", self.plane)
        f.addRow("", self.sides_free)
        f.addRow("Strain rate", self.strain_rate)
        f.addRow("Final strain", self.max_strain)
        f.addRow("", self.velocities)
        f.addRow("Random seed", self.seed)
        f.addRow("A frame every", self.dump_every)
        f.addRow("Folder", where)

        job = saved.get("job", {}) if isinstance(saved.get("job"), dict) else {}
        self.job_box = QGroupBox("A batch job script (job.sh)")
        self.job_box.setCheckable(True)
        self.job_box.setChecked(bool(saved.get("write_job", False)))
        self.scheduler = _combo({"slurm": "SLURM (sbatch)", "pbs": "PBS / Torque (qsub)"},
                                str(job.get("scheduler", "slurm")))  # fmt: skip
        self.nodes = _ispin(1, 512, int(job.get("nodes", 1)))
        self.tasks = _ispin(1, 512, int(job.get("tasks_per_node", 32)))
        self.walltime = QLineEdit(str(job.get("walltime", "24:00:00")))
        self.partition = QLineEdit(str(job.get("partition", "")))
        self.account = QLineEdit(str(job.get("account", "")))
        self.modules = QLineEdit(" ".join(job.get("modules", [])))
        self.modules.setPlaceholderText("e.g. lammps/2Aug2023 (space-separated)")
        self.command = QLineEdit(str(job.get("command", "")))
        self.command.setPlaceholderText("empty: lmp -in in.lammps")
        self.job_fields = QWidget()
        jf = QFormLayout(self.job_fields)
        jf.setContentsMargins(0, 0, 0, 0)
        QVBoxLayout(self.job_box).addWidget(self.job_fields)
        for label, w in (("Scheduler", self.scheduler), ("Nodes", self.nodes),
                         ("Tasks per node", self.tasks), ("Wall time", self.walltime),
                         ("Partition / queue", self.partition), ("Account", self.account),
                         ("Modules", self.modules), ("LAMMPS program", self.command)):  # fmt: skip
            jf.addRow(label, w)
        self.layout().insertWidget(1, self.job_box)

        self.task.currentIndexChanged.connect(self._update)
        self.style.currentIndexChanged.connect(self._update)
        self.program.currentIndexChanged.connect(self._program_changed)
        for line in (self.potential, self.order, self.folder, self.walltime):
            line.textChanged.connect(self._update)
        self.custom.textChanged.connect(self._update)
        for box in (self.relax_cell, self.velocities, self.sides_free):
            box.toggled.connect(self._update)
        for combo in (self.cell_freedom, self.barostat, self.axis, self.plane):
            combo.currentIndexChanged.connect(self._update)
        for spin in (self.force_tolerance, self.max_iterations, self.temperature,
                     self.pressure, self.timestep, self.run_time, self.equilibrate,
                     self.seed, self.dump_every, self.strain_rate, self.max_strain):  # fmt: skip
            spin.valueChanged.connect(self._update)
        self.job_box.toggled.connect(self._update)
        self.job_box.toggled.connect(self._fold)
        self._fold(self.job_box.isChecked())
        self._program_changed()  # sets the potential for GPUMD, then updates

    def _program_changed(self, *_) -> None:
        """GPUMD runs NEP models only: the potential follows the program."""
        gpumd = self.program.currentData() == "gpumd"
        if gpumd:
            self.style.setCurrentIndex(max(0, self.style.findData("nep")))
            if not self.potential.text().strip():
                self.potential.setText("nep.txt")
        self.style.setEnabled(not gpumd)
        self.order.setEnabled(not gpumd)
        self.command.setPlaceholderText("gpumd" if gpumd else "empty: lmp -in in.lammps")
        self._update()

    def _fold(self, open_: bool) -> None:
        self.job_fields.setVisible(bool(open_))
        self.adjustSize()

    def choose_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Folder for the LAMMPS inputs",
                                                  self.folder.text())  # fmt: skip
        if folder:
            self.folder.setText(folder)

    def settings(self) -> li.LammpsSettings:
        return li.LammpsSettings(
            task=self.task.currentData(), pair_style=self.style.currentData(),
            potential=self.potential.text().strip(),
            custom_lines=self.custom.toPlainText(), elements=tuple(self.order.text().split()),
            relax_cell=self.relax_cell.isChecked(), cell_freedom=self.cell_freedom.currentData(),
            force_tolerance=self.force_tolerance.value(),
            max_iterations=int(self.max_iterations.value()),
            temperature=self.temperature.value(), pressure=self.pressure.value(),
            barostat=self.barostat.currentData(), timestep_fs=self.timestep.value(),
            run_time=self.run_time.value(), equilibrate=self.equilibrate.value(),
            keep_velocities=self.velocities.isChecked(), seed=int(self.seed.value()),
            dump_every=self.dump_every.value(), axis=self.axis.currentData(),
            plane=self.plane.currentData(), strain_rate=self.strain_rate.value() * 1e9,
            max_strain=self.max_strain.value(), sides_free=self.sides_free.isChecked(),
            program=self.program.currentData(),
        )  # fmt: skip

    def job(self):
        from lumacryst.io.jobscripts import JobSpec

        if not self.job_box.isChecked():
            return None
        return JobSpec(scheduler=self.scheduler.currentData(), name="lammps", code="lammps",
                       nodes=int(self.nodes.value()), tasks_per_node=int(self.tasks.value()),
                       walltime=self.walltime.text().strip() or "24:00:00",
                       partition=self.partition.text().strip(),
                       account=self.account.text().strip(), modules=self.modules.text().split(),
                       command=self.command.text().strip())  # fmt: skip

    def _update(self, *_) -> None:
        task = self.task.currentData()
        shown = set(ROWS[task])
        for key, widget in self.rows.items():
            self.form.setRowVisible(widget, key in shown)
        self.form.setRowVisible(self.cell_freedom,
                                task == "minimise" and self.relax_cell.isChecked())  # fmt: skip
        self.form.setRowVisible(self.pressure, task != "minimise" or self.relax_cell.isChecked())
        custom = self.style.currentData() == "custom"
        self.form.setRowVisible(self.custom, custom)
        self.form.setRowVisible(self.potential, not custom)
        self.velocities.setEnabled(li.has_velocities(self.atoms))
        if not self.folder.text().strip():
            self._show(False, "Choose a folder for the inputs")
            return
        gpumd = self.program.currentData() == "gpumd"
        try:
            s = self.settings()
            if gpumd:
                from lumacryst.io import gpumd_inputs as gi

                notes = gi.check(self.atoms, s)
                gi.script(self.atoms, s)
            else:
                notes = li.check(self.atoms, s)
                li.script(self.atoms, s)
            if self.job_box.isChecked():
                from lumacryst.io import jobscripts

                jobscripts.check(self.job())
        except (li.LammpsInputError, ValueError) as error:
            self._show(False, str(error))
            return
        eq, main = li.steps_of(s)
        files = "model.xyz and run.in" if gpumd else f"{li.DATA_NAME} and {li.SCRIPT_NAME}"
        if gpumd and task in ("tensile", "shear"):
            files = "model.xyz, run.in and make_curve.py"
        lines = [f"Writes {files}"
                 + (" and job.sh (one GPU)" if self.job_box.isChecked() and gpumd
                    else " and job.sh" if self.job_box.isChecked() else "") + "."]  # fmt: skip
        if task in ("tensile", "shear"):
            how = (f"make_curve.py turns thermo.out into {li.CURVE_NAME}" if gpumd
                   else f"the curve goes to {li.CURVE_NAME}")  # fmt: skip
            lines.append(f"{eq:,} steps to equilibrate, then {main:,} steps of loading; "
                         f"{how} (strain, stress in GPa).")  # fmt: skip
        elif main:
            lines.append(f"{main:,} steps.")
        lines += [n[0].upper() + n[1:] + "." for n in notes]
        self._show(True, " ".join(lines))

    def remember(self) -> None:
        from lumacryst.core import settings as stored

        s = asdict(self.settings())
        s.pop("notes", None)
        s.pop("elements", None)
        job = self.job()
        previous = stored.get(self.SETTING, {}) or {}
        s["write_job"] = job is not None
        s["job"] = asdict(job) if job is not None else (
            previous.get("job", {}) if isinstance(previous, dict) else {})  # fmt: skip
        stored.set(self.SETTING, s)

    def write(self) -> li.LammpsInputs:
        result = li.write(self.atoms, Path(self.folder.text().strip()).expanduser(),
                          self.settings(), job=self.job())  # fmt: skip
        self.remember()
        return result
