"""Quick relaxation and vibrational frequencies inside the app (I08, K06).

Both windows lead with what the calculator is worth, because a relaxed structure or
a frequency table with nothing attached reads like a result, and these are not DFT.
"""

from __future__ import annotations

import logging
import time

from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
)

from lumacryst.analysis import calculators, relax, vibrations
from lumacryst.gui.builder_dialogs import _ispin, _spin
from lumacryst.gui.toasts import forward, tell

log = logging.getLogger(__name__)


def _calculator_box() -> QComboBox:
    box = QComboBox()
    for calculator in calculators.CALCULATORS.values():
        there = calculators.installed(calculator.key)
        label = calculator.name if there else f"{calculator.name} (Help → Add-ons)"
        box.addItem(label, calculator.key)
        item = box.model().item(box.count() - 1)
        item.setEnabled(there)
        if not there:  # say where to get it, on the entry that is greyed out
            item.setToolTip(calculators.hint(calculator.key))
    from lumacryst.gui.model_choice import offer_models

    return offer_models(box)


class _CalcDialog(QDialog):
    def __init__(self, title: str, structure, parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.main = parent
        self.structure = structure
        self.form = QFormLayout()
        self.output = QPlainTextEdit()
        self.output.setReadOnly(True)
        self.output.setMinimumSize(560, 220)
        self.run_button = QPushButton("Run")
        self.run_button.clicked.connect(self._run)
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        self.buttons.rejected.connect(self.reject)
        self.buttons.addButton(self.run_button, QDialogButtonBox.ButtonRole.ActionRole)
        layout = QVBoxLayout(self)
        layout.addLayout(self.form)
        layout.addWidget(self.output)
        layout.addWidget(self.buttons)

    def say(self, text: str) -> None:
        self.output.setPlainText(text)

    def _run(self) -> None:
        raise NotImplementedError


class RelaxDialog(_CalcDialog):
    """Push a structure downhill with a cheap potential (I08)."""

    def __init__(self, structure, parent=None):
        super().__init__("Quick Relax", structure, parent)
        self.calculator = _calculator_box()
        self.optimiser = QComboBox()
        for key, label in relax.OPTIMISERS.items():
            self.optimiser.addItem(label, key)
        if len(structure.positions) > relax.BFGS_UP_TO:  # BFGS would crawl (22 Dec)
            self.optimiser.setCurrentIndex(self.optimiser.findData("lbfgs"))
        self.fmax = _spin(0.001, 1.0, relax.DEFAULT_FMAX, 0.01, " eV/Å", 3)
        self.steps = _ispin(1, 5000, relax.DEFAULT_STEPS)
        self.cell = QComboBox()
        self.cell.addItem("Hold the cell fixed", False)
        self.cell.addItem("Relax the cell too", True)
        self.form.addRow("Calculator", self.calculator)
        self.form.addRow("Optimiser", self.optimiser)
        self.form.addRow("Until forces are under", self.fmax)
        self.form.addRow("At most", self.steps)
        self.form.addRow("Cell", self.cell)
        self.say(
            calculators.describe()
            + "\n\nThis is for making a structure usable, not for an energy you would "
            "publish. The cell is held fixed by default: relaxing it with a cheap "
            "potential is the quickest way to a plausible crystal with the wrong "
            "lattice constant.\n\nIt runs in the background: this window closes, the "
            "status bar shows how far it has got, and the result is applied as one "
            "step that can be undone."
        )

    def settings(self) -> dict:
        """What to run, as the keyword arguments of ``analysis.relax.relax``."""
        return {
            "calculator": self.calculator.currentData(),
            "optimiser": self.optimiser.currentData(),
            "fmax": self.fmax.value(),
            "steps": self.steps.value(),
            "relax_cell": bool(self.cell.currentData()),
        }

    def _run(self) -> None:
        self.accept()  # the main window starts the job (MainWindow.start_relax)


class VibrationsDialog(_CalcDialog):
    """Frequencies by finite differences, and the thermochemistry from them (K06)."""

    KINDS = (("adsorbate", "Adsorbate — harmonic"), ("gas", "Gas — ideal gas, rigid rotor"))

    def __init__(self, structure, parent=None):
        super().__init__("Vibrations", structure, parent)
        self.report = None
        self.calculator = _calculator_box()
        self.delta = _spin(0.001, 0.1, vibrations.DEFAULT_DELTA, 0.005, " Å", 4)
        self.kind = QComboBox()
        for key, label in self.KINDS:
            self.kind.addItem(label, key)
        self.temperature = _spin(1.0, 3000.0, 298.15, 10.0, " K", 2)
        self.form.addRow("Calculator", self.calculator)
        self.form.addRow("Displacement", self.delta)
        self.form.addRow("Thermochemistry", self.kind)
        self.form.addRow("Temperature", self.temperature)
        self.progress = QProgressBar()
        self.progress.setVisible(False)
        self.stop_button = QPushButton("Stop")
        self.stop_button.setVisible(False)
        self.stop_button.clicked.connect(lambda: self.stop())
        running = QHBoxLayout()
        running.addWidget(self.progress, 1)
        running.addWidget(self.stop_button)
        self.layout().insertLayout(2, running)
        self.job = None
        self.say(
            "Finite differences over the atoms the structure leaves free: a slab held "
            "with Fix Layers keeps its substrate out of the Hessian.\n\nRelax first. "
            "A Hessian at a geometry that is not a stationary point has imaginary "
            "modes that say more about the forces left in it than about the structure."
            "\n\nIt runs in the background: you can go on working, and the progress is "
            "here and in the status bar."
        )

    def _run(self) -> None:
        self.start()

    # ------------------------------------------------------------------ background
    def start(self):
        """Compute in the background (R30); the window and the program stay usable."""
        from lumacryst.gui.vibrations_job import VibrationsJob

        if self.job is not None:
            return None
        job = VibrationsJob(self.structure, self.calculator.currentData(), self.delta.value(),
                            self)  # fmt: skip
        job.started_at = time.monotonic()
        job.progressed.connect(self._job_progressed)
        job.done.connect(self._job_done)
        job.failed.connect(self._job_failed)
        job.stopped.connect(self._job_stopped)
        self.job = job
        self._busy(True)
        self.progress.setRange(0, 0)
        self.say("Computing the Hessian. You can go on working meanwhile.")
        if self.main is not None and hasattr(self.main, "watch_job"):
            self.main.watch_job(job)
        job.start()
        return job

    def stop(self) -> None:
        if self.job is not None:
            self.job.stop()
            self.stop_button.setEnabled(False)

    def _busy(self, on: bool) -> None:
        self.run_button.setEnabled(not on)
        self.progress.setVisible(on)
        self.stop_button.setVisible(on)
        self.stop_button.setEnabled(on)

    def _job_progressed(self, job, done: int, total: int, text: str) -> None:
        if job is self.job:
            self.progress.setRange(0, max(1, total))
            self.progress.setValue(done)

    def _job_over(self, job) -> bool:
        if job is not self.job:
            return False
        self.job = None
        self._busy(False)
        return True

    def _job_done(self, job, report) -> None:
        if self._job_over(job):
            self.show_report(report)
            tell(self.main, "Vibrations ready", "The frequencies and the thermochemistry "
                 "are in the Vibrations window", forward(self), "Show",
                 started=getattr(job, "started_at", None), window=self)  # fmt: skip

    def _job_failed(self, job, why: str) -> None:
        if self._job_over(job):
            self.report = None
            self.say(why)
            tell(self.main, "Vibration calculation failed", str(why).splitlines()[-1],
                 forward(self), "Show", failed=True, window=self)  # fmt: skip

    def _job_stopped(self, job) -> None:
        if self._job_over(job):
            self.say("Stopped. Nothing was computed to the end.")

    def closeEvent(self, event) -> None:
        if self.job is not None:
            self.job.stop()
        super().closeEvent(event)

    def reject(self) -> None:
        if self.job is not None:
            self.job.stop()
        super().reject()

    def compute_here(self):
        """Compute now, in this thread (scripts and tests; Run uses :meth:`start`)."""
        try:
            report = vibrations.frequencies(
                self.structure,
                calculator=self.calculator.currentData(),
                delta=self.delta.value(),
            )
        except Exception as e:  # reported here, not raised at the user
            self.report = None
            self.say(str(e))
            return None
        self.show_report(report)
        return report

    def show_report(self, report) -> None:
        self.report = report
        text = report.text()
        try:
            result = vibrations.thermochemistry(
                report,
                temperature=self.temperature.value(),
                kind=self.kind.currentData(),
                structure=self.structure,
            )
        except Exception as e:
            text += f"\n\nthermochemistry: {e}"
        else:
            text += f"\n\nat {self.temperature.value():g} K:\n{_thermo_text(result)}"
        self.say(text)


def _thermo_text(result) -> str:
    lines = []
    for field in ("zpe", "entropy", "enthalpy", "free_energy", "helmholtz"):
        value = getattr(result, field, None)
        if value is not None:
            lines.append(f"  {field.replace('_', ' ')} {value:+.4f} eV")
    return "\n".join(lines) or "  (no thermochemistry fields)"
