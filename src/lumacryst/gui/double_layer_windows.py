"""Constant-potential set-up (R26) and the electric double layer (R27)."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from PySide6.QtWidgets import QComboBox, QFileDialog, QHBoxLayout, QLabel, QLineEdit, QPushButton

from lumacryst.gui.background import run_files
from lumacryst.gui.builder_dialogs import _spin
from lumacryst.gui.dft_post_windows import _FigureWindow
from lumacryst.gui.energetics_windows import _text_box
from lumacryst.gui.md_windows import _AnalysisWindow


# ===================================================================== R26
class ConstantPotentialWindow(_FigureWindow):
    title = "Constant Potential"
    button = "Read Runs…"
    note = (
        "A series of slabs in an implicit electrolyte, each with a different number of "
        "electrons: each sets the electrode potential U, read from the Fermi level against "
        "the electrolyte's potential plateau. Write Inputs makes the folders (VASP with "
        "VASPsol, or Quantum ESPRESSO with Environ); Read Runs gives U, the surface charge, "
        "the potential of zero charge and the capacitance from finished VASP runs."
    )

    def __init__(self, main=None):
        super().__init__(main)
        self.run.clicked.disconnect()
        self.run.clicked.connect(lambda: self.read_dialog())
        self.code = QComboBox()
        self.code.addItem("VASP with VASPsol", "vasp")
        self.code.addItem("Quantum ESPRESSO with Environ", "environ")
        self.permittivity = _spin(1.0, 200.0, 78.4, 1.0, "", 2)
        self.ionic = _spin(0.0, 10.0, 1.0, 0.1, " M", 3)
        self.ionic.setToolTip("Ionic strength of a 1:1 electrolyte; 0 for a dielectric only")
        self.debye_label = QLabel()
        self.ionic.valueChanged.connect(lambda _v: self._debye())
        self.permittivity.valueChanged.connect(lambda _v: self._debye())
        self.tau = _spin(0.0, 0.01, 0.0, 0.0001, " eV/Å²", 6)
        self.first = _spin(-5.0, 5.0, -1.0, 0.25, " e", 3)
        self.last = _spin(-5.0, 5.0, 1.0, 0.25, " e", 3)
        self.step = _spin(0.01, 5.0, 0.5, 0.05, " e", 3)
        self.she = _spin(3.0, 6.0, 4.44, 0.01, " V", 3)
        self.she.setToolTip("Absolute potential of the standard hydrogen electrode: 4.44 V "
                            "(IUPAC); some VASPsol work uses 4.6 V")  # fmt: skip
        write = QPushButton("Write Inputs…")
        write.clicked.connect(lambda: self.write_dialog())
        electrons = QHBoxLayout()
        for w in (self.first, QLabel("to"), self.last, QLabel("by"), self.step):
            electrons.addWidget(w)
        self.form.addRow("Code", self.code)
        self.form.addRow("Permittivity", self.permittivity)
        self.form.addRow("Electrolyte", self.ionic)
        self.form.addRow("", self.debye_label)
        self.form.addRow("Cavity surface tension", self.tau)
        self.form.addRow("Extra electrons", electrons)
        self.form.addRow("", write)
        self.form.addRow("SHE, absolute", self.she)
        self._structure = None
        self._debye()

    def _debye(self) -> None:
        from lumacryst.io.constant_potential import debye_length

        d = debye_length(self.ionic.value(), self.permittivity.value())
        self.debye_label.setText("no electrolyte: a dielectric only" if not np.isfinite(d)
                                 else f"Debye length {d:.3g} Å")  # fmt: skip

    def set_data(self, data) -> None:
        s = getattr(data, "structure", None)
        self._structure = s if s is not None and s.has_cell else None

    def solvent(self):
        from lumacryst.io.constant_potential import Solvent

        return Solvent(permittivity=self.permittivity.value(), tau=self.tau.value(),
                       ionic_strength=self.ionic.value())  # fmt: skip

    def excess(self) -> list[float]:
        lo, hi, step = self.first.value(), self.last.value(), self.step.value()
        if hi < lo:
            lo, hi = hi, lo
        return list(np.round(np.arange(lo, hi + step / 2, step), 6))

    def write_inputs(self, folder):
        from lumacryst.io import constant_potential as cp
        from lumacryst.io import potcar as pot

        if self._structure is None:
            self.summary.setPlainText("Open the electrode slab first.")
            return None
        try:
            slab, excess, solvent = self._structure, self.excess(), self.solvent()
            if self.code.currentData() == "vasp":
                series = run_files(self, "Writing the series", lambda: cp.write_vasp(
                    slab, excess, folder, solvent, library=pot.configured_library()))  # fmt: skip
            else:
                series = run_files(self, "Writing the series", lambda: cp.write_environ(
                    slab, excess, folder, solvent))  # fmt: skip
        except (ValueError, OSError) as error:
            self.summary.setPlainText(str(error))
            return None
        self.summary.setPlainText(series.summary())
        return series

    def write_dialog(self):
        folder = QFileDialog.getExistingDirectory(self, "Folder for the series")
        return self.write_inputs(folder) if folder else None

    def read_runs(self, folder):
        from lumacryst.io import constant_potential as cp

        she = self.she.value()
        try:
            result = run_files(self, "Reading the runs", lambda: cp.read_series(folder, she))
        except (ValueError, OSError) as error:
            self.summary.setPlainText(str(error))
            return None
        self.result = result
        self.summary.setPlainText(result.summary())
        self._draw()
        self.canvas.draw_idle()
        return result

    def read_dialog(self):
        folder = QFileDialog.getExistingDirectory(self, "Folder of the finished series")
        return self.read_runs(folder) if folder else None

    def _compute(self):
        return self.result

    def _draw(self) -> None:
        r = self.result
        self.figure.clear()
        left = self.figure.add_subplot(121)
        u, s = r.potentials, r.charges
        left.plot(u, s, "o")
        if len(u) > 1:
            fit = np.polyfit(u, s, 1)
            x = np.linspace(u.min(), u.max(), 50)
            left.plot(x, np.polyval(fit, x), "-", c="0.5")
        left.axhline(0, c="0.8", lw=0.8)
        left.set_xlabel("U against SHE (V)")
        left.set_ylabel("σ per face (µC/cm²)")  # noqa: RUF001
        right = self.figure.add_subplot(122)
        right.plot(u, [p.grand for p in r.points], "o-")
        right.set_xlabel("U against SHE (V)")
        right.set_ylabel("Ω = E + ΔN Φ (eV)")


# ===================================================================== R27
class DoubleLayerWindow(_AnalysisWindow):
    title = "Double Layer"
    stem = "double_layer"
    default_frames = 200

    def __init__(self, parent=None):
        super().__init__(parent)
        self.axis = QComboBox()
        for k, name in enumerate("abc"):
            self.axis.addItem(name, k)
        self.axis.setCurrentIndex(2)
        self.bin = _spin(0.05, 2.0, 0.2, 0.05, " Å", 2)
        self.electrode = QLineEdit()
        self.electrode.setPlaceholderText("the commonest element not H or O")
        self.charges = QLineEdit("O -0.8476 H 0.4238")
        self.charges.setToolTip("Charges per element (here SPC/E water); leave empty to use the "
                                "run's own per-atom charges")  # fmt: skip
        self.view = QComboBox()
        for label in ("Density and orientation", "Charge and potential", "First-layer angles",
                      "Capacitance"):  # fmt: skip
            self.view.addItem(label)
        self.view.currentIndexChanged.connect(lambda _k: self.redraw())
        self.table = _text_box("# potential (V)   surface charge (µC/cm²)\n", 90)
        capacitance = QPushButton("Capacitance from the Table")
        capacitance.clicked.connect(lambda: self.capacitance())
        self.form.addRow("Normal along", self.axis)
        self.form.addRow("Bin", self.bin)
        self.form.addRow("Electrode", self.electrode)
        self.form.addRow("Charges", self.charges)
        self.form.addRow("Show", self.view)
        self.form.addRow("σ(U) table", self.table)  # noqa: RUF001
        self.form.addRow("", capacitance)
        self.capacity = None
        self._layout()

    def _charges(self) -> dict[str, float] | None:
        words = self.charges.text().split()
        if not words:
            return None
        if len(words) % 2:
            raise ValueError("charges are pairs: element and charge")
        return {words[k]: float(words[k + 1]) for k in range(0, len(words), 2)}

    def _compute(self):
        from lumacryst.analysis.double_layer import profiles

        electrode = tuple(self.electrode.text().split()) or None
        result = profiles(self.frames(), self.axis.currentData(), self.bin.value(),
                          self._charges(), electrode)  # fmt: skip
        self.summary.setPlainText(result.summary())
        return result

    def capacitance(self):
        from lumacryst.analysis.double_layer import DoubleLayerError, parse_capacitance

        try:
            self.capacity = parse_capacitance(self.table.toPlainText())
        except (DoubleLayerError, ValueError, IndexError) as error:
            self.summary.setPlainText(str(error))
            return None
        self.summary.setPlainText(self.capacity.summary())
        self.view.setCurrentIndex(3)
        self.redraw()
        return self.capacity

    def redraw(self) -> None:
        self.figure.clear()
        k = self.view.currentIndex()
        if k == 3 and self.capacity is not None:
            self._draw_capacitance()
        elif self.result is not None and k < 3:
            self._draw()
        self.canvas.draw_idle()

    def _draw_capacitance(self) -> None:
        c = self.capacity
        ax = self.figure.add_subplot(121)
        ax.plot(c.potential, c.charge, "o-")
        ax.set_xlabel("U (V)")
        ax.set_ylabel("σ (µC/cm²)")  # noqa: RUF001
        bx = self.figure.add_subplot(122)
        u, cd = c.differential()
        bx.plot(u, cd, "s-")
        bx.set_xlabel("U (V)")
        bx.set_ylabel("C = dσ/dU (µF/cm²)")  # noqa: RUF001

    def _draw(self) -> None:
        r = self.result
        k = self.view.currentIndex()
        span = r.electrode
        if k == 0:
            ax = self.figure.add_subplot(211)
            ax.plot(r.z, r.water_density)
            ax.set_ylabel("Water (g/cm³)")
            bx = self.figure.add_subplot(212, sharex=ax)
            bx.plot(r.z, r.cos_theta, ".-")
            bx.axhline(0, c="0.8", lw=0.8)
            bx.set_ylabel("<cos θ>")
            bx.set_xlabel("Height along the normal (Å)")
            for axis in (ax, bx):
                axis.axvspan(*span, color="0.9")
        elif k == 1:
            ax = self.figure.add_subplot(211)
            ax.plot(r.z, r.charge)
            ax.set_ylabel("Charge (e/Å³)")
            bx = self.figure.add_subplot(212, sharex=ax)
            bx.plot(r.z, r.potential)
            bx.set_ylabel("Potential (V)")
            bx.set_xlabel("Height along the normal (Å)")
            for axis in (ax, bx):
                axis.axvspan(*span, color="0.9")
        else:
            ax = self.figure.add_subplot(111)
            if r.first_layer.size:
                ax.hist(r.first_layer, bins=40, range=(-1, 1), density=True)
            ax.set_xlabel("cos θ, first layer (+1: H away from the electrode)")
            ax.set_ylabel("Probability density")

    def export_data(self, path):
        if self.result is None:
            return None
        r = self.result
        with open(path, "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["z_A", "water_g_cm3", "cos_theta", "charge_e_A3", "potential_V"])
            for row in zip(r.z, r.water_density, r.cos_theta, r.charge, r.potential,
                           strict=True):  # fmt: skip
                writer.writerow([f"{x:.6g}" for x in row])
        return Path(path)
