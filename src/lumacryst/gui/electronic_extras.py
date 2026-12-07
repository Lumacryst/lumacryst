"""Bader charges, WAVECAR states, defect energies and piezoelectric tensors.

F08, F10, J10 and K08. Each is a small window over an analysis module, and each one
leads with the thing that is easy to get wrong rather than with the number: which
electron count a Bader charge was formed against, which state of a WAVECAR is on
screen, which terms went into a formation energy, and which of VASP's two
piezoelectric tensors is being quoted.
"""

from __future__ import annotations

import logging
from pathlib import Path

from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from lumacryst.analysis import bader as bader_analysis
from lumacryst.analysis import defect_energy as defects
from lumacryst.analysis import parchg
from lumacryst.analysis import piezoelectric as piezo
from lumacryst.gui.builder_dialogs import _ispin, _spin

log = logging.getLogger(__name__)


class _ReportDialog(QDialog):
    """A form, a Run button and the report it produced, as plain text to copy."""

    def __init__(self, title: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.main = parent
        self.form = QFormLayout()
        self.output = QPlainTextEdit()
        self.output.setReadOnly(True)
        self.output.setMinimumSize(560, 240)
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


def _file_row(form: QFormLayout, label: str, placeholder: str = "") -> QLineEdit:
    field = QLineEdit()
    field.setPlaceholderText(placeholder)
    browse = QPushButton("Choose…")

    def pick() -> None:
        chosen, _ = QFileDialog.getOpenFileName(None, f"Choose {label}")
        if chosen:
            field.setText(chosen)

    browse.clicked.connect(pick)
    # A plain QWidget, not a QLabel: a label sizes itself from its (empty) text and
    # ignores the layout inside it, which drew this row with no height at all -- the
    # field and the button were there and could not be seen.
    row = QHBoxLayout()
    row.setContentsMargins(0, 0, 0, 0)
    row.addWidget(field, 1)
    row.addWidget(browse)
    holder = QWidget()
    holder.setLayout(row)
    form.addRow(label, holder)
    return field


class BaderWindow(_ReportDialog):
    """Bader charges through the user's own program (F08)."""

    def __init__(self, structure, parent=None):
        super().__init__("Bader Charges", parent)
        self.structure = structure
        self.chgcar = _file_row(self.form, "CHGCAR", "the charge density to partition")
        self.aeccar0 = _file_row(self.form, "AECCAR0", "optional, but see below")
        self.aeccar2 = _file_row(self.form, "AECCAR2", "optional, but see below")
        self.potcar = _file_row(self.form, "POTCAR", "for ZVAL, to turn populations into charges")
        self.program = _file_row(self.form, "bader program", "left blank: found on your PATH")
        ok, why = bader_analysis.available()
        self.say(
            "Ready.\n\nThe basins should be found on AECCAR0 + AECCAR2, not on the "
            "valence density alone, and a charge needs the POTCAR's ZVAL: without it "
            "only populations can be reported."
            if ok
            else why
        )

    def _run(self) -> None:
        core = None
        if self.aeccar0.text() and self.aeccar2.text():
            core = (self.aeccar0.text(), self.aeccar2.text())
        valence = None
        try:
            if self.potcar.text():
                per_species = bader_analysis.valence_from_potcar(self.potcar.text())
                valence = _expand(per_species, self.structure)
            report = bader_analysis.run(
                self.chgcar.text(),
                structure=self.structure,
                core=core,
                valence=valence,
                hint=self.program.text() or None,
            )
        except Exception as e:  # reported here, not raised at the user
            self.say(str(e))
            return
        self.say(report.text())


def _expand(per_species: list[float], structure) -> list[float]:
    """One ZVAL per atom, from one per species in POSCAR order."""
    from lumacryst.analysis.bader import BaderError

    symbols = list(structure.symbols)
    order: list[str] = []
    for symbol in symbols:
        if symbol not in order:
            order.append(symbol)
    if len(order) != len(per_species):
        raise BaderError(
            f"the POTCAR has {len(per_species)} species and the structure has "
            f"{len(order)} ({', '.join(order)}): they must match, in the same order"
        )
    lookup = dict(zip(order, per_species, strict=True))
    return [lookup[s] for s in symbols]


class WavefunctionWindow(_ReportDialog):
    """One state of a WAVECAR, on a grid that draws like any other (F10)."""

    def __init__(self, structure, parent=None):
        super().__init__("Wavefunction from WAVECAR", parent)
        self.structure = structure
        self.grid = None
        self.report = None
        self.wavecar = _file_row(self.form, "WAVECAR", "the plane-wave coefficients")
        self.band = _ispin(1, 10_000, 1)
        self.kpoint = _ispin(1, 10_000, 1)
        self.spin = _ispin(1, 2, 1)
        self.quantity = QComboBox()
        for key, label in parchg.QUANTITIES.items():
            self.quantity.addItem(label, key)
        self.scale = _ispin(1, 4, 2)
        self.form.addRow("Band", self.band)
        self.form.addRow("k-point", self.kpoint)
        self.form.addRow("Spin", self.spin)
        self.form.addRow("Show", self.quantity)
        self.form.addRow("Grid scale", self.scale)
        self.inspect = QPushButton("What is in the file?")
        self.inspect.clicked.connect(self._inspect)
        self.buttons.addButton(self.inspect, QDialogButtonBox.ButtonRole.ActionRole)
        self.say("Choose a WAVECAR, then ask what is in it or run a state straight off.")

    def _inspect(self) -> None:
        try:
            found = parchg.states(self.wavecar.text())
        except Exception as e:
            self.say(str(e))
            return
        self.band.setMaximum(max(1, found["bands"]))
        self.kpoint.setMaximum(max(1, found["kpoints"]))
        self.spin.setMaximum(max(1, found["spins"]))
        self.say(
            f"{found['spins']} spin(s), {found['kpoints']} k-point(s), "
            f"{found['bands']} band(s)\n"
            f"its own grid is {'x'.join(str(n) for n in found['grid'])}"
        )

    def _run(self) -> None:
        try:
            grid, report = parchg.real_space(
                self.wavecar.text(),
                self.structure,
                band=self.band.value() - 1,
                kpoint=self.kpoint.value() - 1,
                spin=self.spin.value() - 1,
                quantity=self.quantity.currentData(),
                scale=self.scale.value(),
            )
        except Exception as e:
            self.say(str(e))
            return
        self.grid, self.report = grid, report
        self.say(report.text() + "\n\nClose this window to see it on the structure.")


class PiezoWindow(_ReportDialog):
    """Piezoelectric tensors, in both conventions where that is possible (K08)."""

    def __init__(self, parent=None):
        super().__init__("Piezoelectric Tensors", parent)
        self.report = None
        self.outcar = _file_row(self.form, "OUTCAR", "a run with LEPSILON and IBRION = 6")
        self.elastic = _file_row(self.form, "Elastic tensor", "optional CSV of C in GPa, for d")
        self.say(
            "VASP prints the total tensor and the ionic contribution separately; the "
            "electronic part is their difference. The columns are in VASP's own Voigt "
            "order, which is not the usual one, and are reordered on the way in."
        )

    def _run(self) -> None:
        try:
            report = piezo.read_outcar(self.outcar.text())
            if self.elastic.text():
                import numpy as np

                stiffness = np.loadtxt(self.elastic.text(), delimiter=",")
                piezo.with_elastic(report, stiffness)
        except Exception as e:
            self.say(str(e))
            return
        self.report = report
        extra = piezo.symmetry_note(report.e[report.parts[0]])
        self.say(report.text() + "\n" + extra)


class DefectEnergyWindow(_ReportDialog):
    """Formation energies and charge-transition levels (J10)."""

    def __init__(self, parent=None):
        super().__init__("Defect Formation Energies", parent)
        self.report = None
        self.name = QLineEdit("defect")
        self.bulk_energy = _spin(-1e6, 1e6, -110.0, 0.1, " eV", 6)
        self.vbm = _spin(-1e3, 1e3, 0.0, 0.1, " eV", 4)
        self.gap = _spin(0.0, 20.0, 1.0, 0.1, " eV", 4)
        self.states = QPlainTextEdit()
        self.states.setPlaceholderText(
            "one charge state per line: charge energy [correction] [alignment]\n"
            "  +1 -100.0 0.21 0.03\n   0 -100.5\n  -1 -100.2 0.19 -0.02"
        )
        self.states.setMinimumHeight(90)
        self.balance = QLineEdit()
        self.balance.setPlaceholderText("atoms removed from the bulk cell, e.g. O 1")
        self.potentials = QLineEdit()
        self.potentials.setPlaceholderText("chemical potentials, e.g. O -4.5")
        self.form.addRow("Name", self.name)
        self.form.addRow("Bulk energy", self.bulk_energy)
        self.form.addRow("VBM", self.vbm)
        self.form.addRow("Band gap", self.gap)
        self.form.addRow("Charge states", self.states)
        self.form.addRow("Species balance", self.balance)
        self.form.addRow("Chemical potentials", self.potentials)
        self.say(
            "The transition levels do not depend on the chemical potentials, so they "
            "can be left blank; the formation energies are then shifted by a constant."
        )

    def _run(self) -> None:
        try:
            states = _parse_states(self.states.toPlainText())
            report = defects.build(
                self.name.text() or "defect",
                bulk_energy=self.bulk_energy.value(),
                states=states,
                vbm=self.vbm.value(),
                band_gap=self.gap.value(),
                balance=_parse_pairs(self.balance.text(), int),
                potentials=_parse_pairs(self.potentials.text(), float) or None,
            )
        except Exception as e:
            self.say(str(e))
            return
        self.report = report
        self.say(report.text())


def _parse_states(text: str):
    """Charge states typed one per line."""
    states = []
    for number, line in enumerate(text.splitlines(), 1):
        parts = line.split()
        if not parts or line.lstrip().startswith("#"):
            continue
        if len(parts) < 2:
            raise defects.DefectError(f"line {number}: a charge and an energy, at least")
        try:
            charge = int(float(parts[0]))
            energy = float(parts[1])
            correction = float(parts[2]) if len(parts) > 2 else 0.0
            alignment = float(parts[3]) if len(parts) > 3 else 0.0
        except ValueError as e:
            raise defects.DefectError(f"line {number}: {line.strip()!r} is not numbers") from e
        states.append(defects.ChargeState(charge, energy, correction, alignment))
    if not states:
        raise defects.DefectError("no charge states were typed")
    return states


def _parse_pairs(text: str, kind):
    """ "O 1 Si -2" as a dict."""
    parts = text.replace(",", " ").split()
    if not parts:
        return {}
    if len(parts) % 2:
        raise defects.DefectError(f"{text!r} should be pairs of a symbol and a number")
    out = {}
    for symbol, value in zip(parts[0::2], parts[1::2], strict=True):
        try:
            out[symbol] = kind(float(value))
        except ValueError as e:
            raise defects.DefectError(f"{value!r} is not a number") from e
    return out


def _path_name(path: str) -> str:
    return Path(path).name if path else ""
