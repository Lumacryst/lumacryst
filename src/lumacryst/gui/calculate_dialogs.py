"""Quick relaxation and vibrational frequencies inside the app (I08, K06).

Both windows lead with what the calculator is worth, because a relaxed structure or
a frequency table with nothing attached reads like a result, and these are not DFT.
"""

from __future__ import annotations

import logging

from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
)

from lumacryst.analysis import calculators, relax, vibrations
from lumacryst.gui.builder_dialogs import _ispin, _spin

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
    return box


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
        self.say(
            "Finite differences over the atoms the structure leaves free: a slab held "
            "with Fix Layers keeps its substrate out of the Hessian.\n\nRelax first. "
            "A Hessian at a geometry that is not a stationary point has imaginary "
            "modes that say more about the forces left in it than about the structure."
        )

    def _run(self) -> None:
        try:
            report = vibrations.frequencies(
                self.structure,
                calculator=self.calculator.currentData(),
                delta=self.delta.value(),
            )
        except Exception as e:  # reported here, not raised at the user
            self.report = None
            self.say(str(e))
            return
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
