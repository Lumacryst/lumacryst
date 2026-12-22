"""Running things: MD in the app, and batch scripts for a cluster (I07).

The MD window runs on a worker thread, so the window stays usable and the run can be
stopped; every frame is already on disk when Stop is pressed. When the run ends the
trajectory opens in a new tab, where the Dynamics tools (RDF, MSD, Run Log, …) work
on it as on any other run.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

from PySide6.QtCore import QObject, QThread, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from lumacryst.analysis import calculators
from lumacryst.analysis.md_run import ENSEMBLES, MDError, MDSettings, run_md
from lumacryst.core.cancel import Cancelled
from lumacryst.gui.builder_dialogs import _ispin, _spin
from lumacryst.gui.calculate_dialogs import _calculator_box
from lumacryst.gui.toasts import tell
from lumacryst.io import jobscripts as js

log = logging.getLogger(__name__)


# ======================================================================== MD
class _Worker(QObject):
    progressed = Signal(int, int)
    finished = Signal(object, str)  # report or None, error message

    def __init__(self, structure, settings: MDSettings, path: Path):
        super().__init__()
        self.structure, self.settings, self.path = structure, settings, path
        self.stop = False

    def run(self) -> None:
        def progress(step: int, total: int) -> None:
            self.progressed.emit(step, total)
            if self.stop:
                raise Cancelled

        try:
            report = run_md(self.structure, self.settings, self.path, progress=progress)
        except MDError as e:
            self.finished.emit(None, str(e))
            return
        except Exception as e:  # reported in the window, never raised at the user
            log.exception("MD run failed")
            self.finished.emit(None, f"the run stopped: {e}")
            return
        self.finished.emit(report, "")


class MDDialog(QDialog):
    """Run MD from the structure in the current tab."""

    def __init__(self, structure, parent=None, default_path: Path | None = None):
        super().__init__(parent)
        self.setWindowTitle("Run MD")
        self.structure = structure
        self.report = None
        self._thread: QThread | None = None
        self._worker: _Worker | None = None

        self.calculator = _calculator_box()
        self.ensemble = QComboBox()
        for key, text in ENSEMBLES.items():
            label, _, why = text.partition(": ")
            self.ensemble.addItem(label, key)
            self.ensemble.setItemData(self.ensemble.count() - 1, why, 3)  # tooltip role
        self.ensemble.setCurrentIndex(list(ENSEMBLES).index("langevin"))
        self.temperature = _spin(0.0, 20000.0, 300.0, 50.0, " K", 1)
        self.timestep = _spin(0.05, 20.0, 2.0, 0.5, " fs", 2)
        self.steps = _ispin(1, 1_000_000, 2000)
        self.interval = _ispin(1, 100_000, 10)
        self.friction = _spin(0.01, 1000.0, 10.0, 1.0, " /ps", 2)
        self.tau_t = _spin(1.0, 1e6, 100.0, 10.0, " fs", 1)
        self.pressure = _spin(-100.0, 1000.0, 0.0, 0.1, " GPa", 3)
        self.tau_p = _spin(10.0, 1e7, 1000.0, 100.0, " fs", 1)
        self.velocities = QCheckBox("Draw starting velocities at the temperature")
        self.velocities.setChecked(True)
        self.path = QLineEdit(str(default_path or Path.home() / "lumacryst-md.extxyz"))
        browse = QPushButton("Choose…")
        browse.clicked.connect(self._choose_path)
        where = QHBoxLayout()
        where.addWidget(self.path, 1)
        where.addWidget(browse)
        where_widget = QWidget()
        where_widget.setLayout(where)
        self.length = QLabel("")

        form = QFormLayout()
        form.addRow("Calculator", self.calculator)
        form.addRow("Ensemble", self.ensemble)
        form.addRow("Temperature", self.temperature)
        form.addRow("Timestep", self.timestep)
        form.addRow("Steps", self.steps)
        form.addRow("Write a frame every", self.interval)
        form.addRow("", self.length)
        self.rows = {
            "friction": ("Langevin friction", self.friction),
            "tau_t": ("Thermostat coupling", self.tau_t),
            "pressure": ("Pressure", self.pressure),
            "tau_p": ("Barostat coupling", self.tau_p),
        }
        for label, widget in self.rows.values():
            form.addRow(label, widget)
        form.addRow("", self.velocities)
        form.addRow("Save the run to", where_widget)
        self.form = form

        self.output = QPlainTextEdit()
        self.output.setReadOnly(True)
        self.output.setMinimumSize(560, 160)
        self.bar = QProgressBar()
        self.bar.setVisible(False)
        self.run_button = QPushButton("Run")
        self.stop_button = QPushButton("Stop")
        self.stop_button.setEnabled(False)
        self.run_button.clicked.connect(self.start)
        self.stop_button.clicked.connect(self.request_stop)
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        self.buttons.rejected.connect(self.reject)
        self.buttons.addButton(self.run_button, QDialogButtonBox.ButtonRole.ActionRole)
        self.buttons.addButton(self.stop_button, QDialogButtonBox.ButtonRole.ActionRole)
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(self.bar)
        layout.addWidget(self.output)
        layout.addWidget(self.buttons)

        for w in (self.ensemble,):
            w.currentIndexChanged.connect(self._sync)
        for w in (self.timestep, self.steps, self.interval):
            w.valueChanged.connect(self._sync)
        self._sync()
        self.output.setPlainText(
            calculators.describe()
            + "\n\nFor setting up and checking structures: a few picoseconds with a cheap "
            "potential. Frames are written as the run goes, so Stop keeps everything so "
            "far, and the run opens in a new tab when it ends."
        )

    def _choose_path(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Save the Run", self.path.text(),
                                              "Extended XYZ (*.extxyz *.xyz)")  # fmt: skip
        if path:
            self.path.setText(path)

    def _sync(self, *_) -> None:
        key = self.ensemble.currentData()
        shown = {
            "friction": key == "langevin",
            "tau_t": key in ("berendsen", "nose_hoover", "npt_berendsen"),
            "pressure": key == "npt_berendsen",
            "tau_p": key == "npt_berendsen",
        }
        for name, (_label, widget) in self.rows.items():
            widget.setVisible(shown[name])
            label = self.form.labelForField(widget)
            if label is not None:
                label.setVisible(shown[name])
        ps = self.steps.value() * self.timestep.value() / 1000.0
        frames = self.steps.value() // max(1, self.interval.value()) + 1
        self.length.setText(f"{ps:g} ps, {frames} frames")

    def settings(self) -> MDSettings:
        return MDSettings(
            calculator=self.calculator.currentData(), ensemble=self.ensemble.currentData(),
            temperature=self.temperature.value(), timestep=self.timestep.value(),
            steps=self.steps.value(), interval=min(self.interval.value(), self.steps.value()),
            friction=self.friction.value(), tau_t=self.tau_t.value(),
            pressure=self.pressure.value(), tau_p=self.tau_p.value(),
            initial_velocities=self.velocities.isChecked(),
        )  # fmt: skip

    # ------------------------------------------------------------------ running
    def start(self, wait: bool = False) -> None:
        """Start the run on a thread; ``wait`` runs it here instead (tests)."""
        settings = self.settings()
        try:
            settings.check()
        except MDError as e:
            self.output.setPlainText(str(e))
            return
        path = Path(self.path.text()).expanduser()
        if path.suffix.lower() not in (".extxyz", ".xyz"):
            path = path.with_suffix(".extxyz")
            self.path.setText(str(path))
        self.report = None
        self._started_at = time.monotonic()
        self._worker = _Worker(self.structure, settings, path)
        self._worker.progressed.connect(self._progress)
        self._worker.finished.connect(self._done)
        self.bar.setRange(0, settings.steps)
        self.bar.setValue(0)
        self.bar.setVisible(True)
        self.run_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self.output.setPlainText("Running…")
        if wait:
            self._worker.run()
            return
        self._thread = QThread(self)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.finished.connect(self._thread.quit)
        self._thread.start()

    def request_stop(self) -> None:
        if self._worker is not None:
            self._worker.stop = True
            self.stop_button.setEnabled(False)
            self.output.appendPlainText("Stopping after the next frame…")

    def _progress(self, step: int, total: int) -> None:
        self.bar.setValue(step)

    def _done(self, report, error: str) -> None:
        self.run_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        self.bar.setVisible(False)
        main = self.parent()
        started = getattr(self, "_started_at", None)
        if report is None:
            self.output.setPlainText(error)
            if error:
                tell(main, "MD run failed", str(error).splitlines()[-1], None, "",
                     failed=True, window=self)  # fmt: skip
            return
        self.report = report
        self.output.setPlainText(report.text())
        tell(main, "MD run finished",
             f"{report.frames} frame(s)"
             + (f" in {Path(report.path).name}" if report.path else ""),
             None, "", started=started, window=self)  # fmt: skip
        if report.frames and main is not None and hasattr(main, "open_file"):
            main.open_file(report.path)
            if hasattr(main, "note_use"):
                main.note_use("md_run")

    def reject(self) -> None:
        self.request_stop()
        if self._thread is not None and self._thread.isRunning():
            self._thread.quit()
            self._thread.wait(10000)
        super().reject()


# ======================================================================== I07
SETTINGS_KEY = "job_script"


class JobScriptDialog(QDialog):
    """A SLURM or PBS script, previewed as it is filled in (I07)."""

    def __init__(self, parent=None, folder: Path | None = None):
        from lumacryst.core import settings as stored

        super().__init__(parent)
        self.setWindowTitle("Job Script")
        saved = stored.get(SETTINGS_KEY) or {}
        spec = js.JobSpec.from_dict(saved) if isinstance(saved, dict) else js.JobSpec()

        self.scheduler = QComboBox()
        for key, label in js.SCHEDULERS.items():
            self.scheduler.addItem(label, key)
        self.code = QComboBox()
        for key, (label, _cmd) in js.CODES.items():
            self.code.addItem(label, key)
        self.command = QLineEdit(spec.command)
        self.command.setPlaceholderText("default for the program (VASP: chosen from the inputs)")
        self.launcher = QLineEdit(spec.launcher)
        self.launcher.setPlaceholderText("srun (SLURM) or mpirun -np N (PBS)")
        self.name = QLineEdit(spec.name)
        self.nodes = _ispin(1, 100_000, spec.nodes)
        self.tasks = _ispin(1, 4096, spec.tasks_per_node)
        self.cpus = _ispin(1, 1024, spec.cpus_per_task)
        self.gpus = _ispin(0, 64, spec.gpus_per_node)
        self.memory = _spin(0.0, 100_000.0, spec.memory_gb, 8.0, " GB", 1)
        self.memory.setSpecialValueText("site default")
        self.walltime = QLineEdit(spec.walltime)
        self.partition = QLineEdit(spec.partition)
        self.account = QLineEdit(spec.account)
        self.qos = QLineEdit(spec.qos)
        self.email = QLineEdit(spec.email)
        self.modules = QLineEdit(", ".join(spec.modules))
        self.modules.setPlaceholderText("vasp/6.4.3, intel-oneapi-mpi")
        self.setup = QPlainTextEdit(spec.setup)
        self.setup.setPlaceholderText("extra lines before the run, e.g. export I_MPI_PIN=1")
        self.setup.setMaximumHeight(60)
        self.folder = QLineEdit(str(folder) if folder else "")
        self.folder.setPlaceholderText("the folder with the inputs (optional)")
        browse = QPushButton("Choose…")
        browse.clicked.connect(self._choose_folder)
        for combo, value in ((self.scheduler, spec.scheduler), (self.code, spec.code)):
            index = combo.findData(value)
            combo.setCurrentIndex(max(index, 0))

        form = QFormLayout()
        form.addRow("Scheduler", self.scheduler)
        form.addRow("Program", self.code)
        form.addRow("Command", self.command)
        form.addRow("Launcher", self.launcher)
        form.addRow("Job name", self.name)
        form.addRow("Nodes", self.nodes)
        form.addRow("MPI tasks per node", self.tasks)
        form.addRow("CPUs per task", self.cpus)
        form.addRow("GPUs per node", self.gpus)
        form.addRow("Memory per node", self.memory)
        form.addRow("Walltime", self.walltime)
        form.addRow("Partition / queue", self.partition)
        form.addRow("Account", self.account)
        form.addRow("QOS", self.qos)
        form.addRow("E-mail", self.email)
        form.addRow("Modules", self.modules)
        form.addRow("Setup", self.setup)
        row = QHBoxLayout()
        row.addWidget(self.folder, 1)
        row.addWidget(browse)
        folder_widget = QWidget()
        folder_widget.setLayout(row)
        form.addRow("Inputs folder", folder_widget)
        left = QWidget()
        left.setLayout(form)

        self.preview = QPlainTextEdit()
        self.preview.setReadOnly(True)
        self.preview.setMinimumWidth(460)
        font = self.preview.font()
        font.setFamily("monospace")
        self.preview.setFont(font)
        self.notes = QLabel("")
        self.notes.setWordWrap(True)
        right = QVBoxLayout()
        right.addWidget(self.preview, 1)
        right.addWidget(self.notes)
        right_widget = QWidget()
        right_widget.setLayout(right)

        self.save_button = QPushButton("Save…")
        self.save_button.clicked.connect(lambda: self.save())
        copy = QPushButton("Copy")
        copy.clicked.connect(self._copy)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        bb.rejected.connect(self.reject)
        bb.addButton(self.save_button, QDialogButtonBox.ButtonRole.ActionRole)
        bb.addButton(copy, QDialogButtonBox.ButtonRole.ActionRole)
        top = QHBoxLayout()
        top.addWidget(left)
        top.addWidget(right_widget, 1)
        layout = QVBoxLayout(self)
        layout.addLayout(top)
        layout.addWidget(bb)

        for w in (self.scheduler, self.code):
            w.currentIndexChanged.connect(self.update_preview)
        for w in (self.nodes, self.tasks, self.cpus, self.gpus, self.memory):
            w.valueChanged.connect(self.update_preview)
        for w in (self.command, self.launcher, self.name, self.walltime, self.partition,
                  self.account, self.qos, self.email, self.modules, self.folder):  # fmt: skip
            w.textChanged.connect(self.update_preview)
        self.setup.textChanged.connect(self.update_preview)
        self.update_preview()

    def _choose_folder(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Inputs Folder", self.folder.text())
        if path:
            self.folder.setText(path)

    def spec(self) -> js.JobSpec:
        return js.JobSpec(
            scheduler=self.scheduler.currentData(), name=self.name.text().strip(),
            code=self.code.currentData(), command=self.command.text().strip(),
            launcher=self.launcher.text().strip(), nodes=self.nodes.value(),
            tasks_per_node=self.tasks.value(), cpus_per_task=self.cpus.value(),
            gpus_per_node=self.gpus.value(), memory_gb=self.memory.value(),
            walltime=self.walltime.text().strip(), partition=self.partition.text().strip(),
            account=self.account.text().strip(), qos=self.qos.text().strip(),
            email=self.email.text().strip(),
            modules=[m.strip() for m in self.modules.text().replace(";", ",").split(",")
                     if m.strip()],
            setup=self.setup.toPlainText(),
        )  # fmt: skip

    def resolved(self) -> tuple[js.JobSpec, list[str]]:
        spec, notes = self.spec(), []
        folder = self.folder.text().strip()
        if folder and Path(folder).is_dir():
            spec, notes = js.for_folder(spec, folder)
        return spec, notes + js.check(spec)

    def update_preview(self, *_) -> str:
        try:
            spec, notes = self.resolved()
            text = js.render(spec)
        except js.JobScriptError as e:
            self.preview.setPlainText("")
            self.notes.setText(f"<span style='color:#b3261e'>{e}</span>")
            self.save_button.setEnabled(False)
            return ""
        self.preview.setPlainText(text)
        notes.append(f"Submit with: {js.submit_command(spec)}")
        self.notes.setText("<br>".join(notes))
        self.save_button.setEnabled(True)
        return text

    def _copy(self) -> None:
        from PySide6.QtGui import QGuiApplication

        QGuiApplication.clipboard().setText(self.preview.toPlainText())

    def remember(self) -> None:
        from lumacryst.core import settings as stored

        data = self.spec().to_dict()
        data["command"] = ""  # the program's command belongs to one job, not the next
        stored.set(SETTINGS_KEY, data)

    def save(self, path: str | Path | None = None) -> Path | None:
        if path is None:
            start = Path(self.folder.text().strip() or Path.home()) / "job.sh"
            chosen, _ = QFileDialog.getSaveFileName(
                self, "Save Job Script", str(start), "Shell script (*.sh);;All files (*)"
            )
            if not chosen:
                return None
            path = chosen
        spec, _ = self.resolved()
        written = js.write(spec, path)
        self.remember()
        self.notes.setText(f"Saved {written.name}. Submit with: "
                           f"{js.submit_command(spec, written.name)}")  # fmt: skip
        return written
