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
from lumacryst.core import addons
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
            item.setToolTip(addons.hint(calculator.key))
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
        self.result = None
        self.report = None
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
            "lattice constant."
        )

    def _run(self) -> None:
        try:
            atoms, report = relax.relax(
                self.structure,
                calculator=self.calculator.currentData(),
                optimiser=self.optimiser.currentData(),
                fmax=self.fmax.value(),
                steps=self.steps.value(),
                relax_cell=bool(self.cell.currentData()),
            )
        except Exception as e:  # reported here, not raised at the user
            self.result, self.report = None, None
            self.say(str(e))
            return
        self.result, self.report = atoms, report
        self.say(report.text() + "\n\nClose this window to apply it as a step.")

    def step(self):
        """The pipeline step that puts the relaxed geometry on the structure."""
        from lumacryst.pipeline.steps import Relax

        if self.result is None or self.report is None:
            return None
        cell = None
        if self.report.cell_changed:
            cell = tuple(tuple(float(x) for x in row) for row in self.result.cell)
        return Relax(
            positions=tuple(tuple(float(x) for x in p) for p in self.result.positions),
            cell=cell,
            calculator=self.report.calculator,
            optimiser=self.report.optimiser,
            fmax=self.report.fmax,
            steps_taken=self.report.steps,
            converged=self.report.converged,
            energy_change=self.report.energy_change,
        )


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
