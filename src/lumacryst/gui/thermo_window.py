"""Free-Energy Corrections window (D16): ZPE, ∫C dT and TS from vibrational frequencies,
for adsorbates (harmonic) and gases (ideal gas)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from lumacryst.analysis.thermo import ThermoResult, adsorbate, gas, point_group
from lumacryst.core.data import DataCollection
from lumacryst.gui.plot_toolbar import PlotToolbar
from lumacryst.io.thermo import Frequencies, ThermoReadError, parse_list, read_frequencies
from lumacryst.visual import thermo as plots

FIGURE_FILTER = "PNG image (*.png);;PDF (*.pdf);;SVG (*.svg)"


class ThermoWindow(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent, Qt.WindowType.Window)
        self.setWindowTitle("Free-Energy Corrections")
        self.resize(1100, 640)
        self.data: DataCollection | None = None
        self.loaded: Frequencies | None = None
        self.result: ThermoResult | None = None
        self.scan: list[ThermoResult] = []

        open_outcar = QPushButton("Open OUTCAR…")
        open_outcar.clicked.connect(self.open_dialog)
        files = QHBoxLayout()
        files.addWidget(open_outcar)
        self.source = QLabel("Frequencies in cm⁻¹, one per line; imaginary as 120i.")
        self.source.setWordWrap(True)
        self.freqs = QPlainTextEdit()
        self.freqs.setPlaceholderText("3657\n1595\n3756")
        self.freqs.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self.freqs.textChanged.connect(self.recompute)

        self.model = QComboBox()
        self.model.addItem("Adsorbate (harmonic)", "adsorbate")
        self.model.addItem("Gas (ideal gas)", "gas")
        self.temperature = QDoubleSpinBox()
        self.temperature.setRange(1.0, 5000.0)
        self.temperature.setDecimals(2)
        self.temperature.setValue(298.15)
        self.temperature.setSuffix(" K")
        self.pressure = QDoubleSpinBox()
        self.pressure.setRange(1e-6, 1e9)
        self.pressure.setDecimals(3)
        self.pressure.setValue(101325.0)
        self.pressure.setSuffix(" Pa")
        self.use_floor = QCheckBox("Raise modes below")
        self.floor = QDoubleSpinBox()
        self.floor.setRange(1.0, 500.0)
        self.floor.setValue(50.0)
        self.floor.setSuffix(" cm⁻¹")
        floor_row = QHBoxLayout()
        floor_row.addWidget(self.use_floor)
        floor_row.addWidget(self.floor)
        self.geometry = QComboBox()
        for label, key in (("automatic", None), ("nonlinear", "nonlinear"),
                           ("linear", "linear"), ("monatomic", "monatomic")):  # fmt: skip
            self.geometry.addItem(label, key)
        self.sigma = QSpinBox()
        self.sigma.setRange(0, 60)
        self.sigma.setSpecialValueText("automatic")
        self.spin = QDoubleSpinBox()
        self.spin.setRange(0.0, 10.0)
        self.spin.setSingleStep(0.5)
        self.spin.setDecimals(1)
        for w in (self.model, self.geometry):
            w.currentIndexChanged.connect(self.recompute)
        for w in (self.temperature, self.pressure, self.floor, self.spin):
            w.valueChanged.connect(self.recompute)
        self.sigma.valueChanged.connect(self.recompute)
        self.use_floor.toggled.connect(self.recompute)

        form = QFormLayout()
        form.addRow("Model", self.model)
        form.addRow("Temperature", self.temperature)
        form.addRow("", floor_row)
        self.gas_form = QFormLayout()
        self.gas_form.addRow("Pressure", self.pressure)
        self.gas_form.addRow("Geometry", self.geometry)
        self.gas_form.addRow("Symmetry number", self.sigma)
        self.gas_form.addRow("Spin S", self.spin)
        self.gas_box = QWidget()
        self.gas_box.setLayout(self.gas_form)

        self.summary = QPlainTextEdit()
        self.summary.setReadOnly(True)
        self.summary.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))

        save_fig = QPushButton("Save Figure…")
        save_fig.clicked.connect(self.figure_dialog)
        save_csv = QPushButton("Export Data…")
        save_csv.clicked.connect(self.csv_dialog)
        exports = QHBoxLayout()
        exports.addWidget(save_fig)
        exports.addWidget(save_csv)

        left = QVBoxLayout()
        left.addWidget(QLabel("<b>Frequencies</b>"))
        left.addLayout(files)
        left.addWidget(self.source)
        left.addWidget(self.freqs, 1)
        left.addLayout(form)
        left.addWidget(self.gas_box)
        left.addWidget(self.summary, 1)
        left.addLayout(exports)
        panel = QWidget()
        panel.setLayout(left)
        panel.setFixedWidth(430)

        self.figure = Figure(figsize=(6, 4.4), dpi=100, layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.toolbar = PlotToolbar(self.canvas, self)
        right = QVBoxLayout()
        right.addWidget(self.toolbar)
        right.addWidget(self.canvas, 1)
        layout = QHBoxLayout(self)
        layout.addWidget(panel)
        layout.addLayout(right, 1)
        self.recompute()

    def set_data(self, data: DataCollection | None) -> None:
        self.data = data
        self.recompute()

    # ------------------------------------------------------------------ input
    def open_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "OUTCAR of a frequency run, or a list",
                                              "", "OUTCAR or text (OUTCAR* *.txt *.dat);;"
                                              "All files (*)")  # fmt: skip
        if path:
            self.load(path)

    def load(self, path) -> bool:
        try:
            f = read_frequencies(path)
        except ThermoReadError as e:
            self.summary.setPlainText(str(e))
            return False
        self.loaded = f
        info = [f"{f.n_modes} modes from {f.source}"]
        if f.energy is not None:
            info.append(f"E = {f.energy:.4f} eV")
        if f.moment is not None:
            info.append(f"moment {f.moment:.2f} μB → S = {f.spin:g}")
        self.source.setText(", ".join(info))
        for w in (self.spin, self.freqs):
            w.blockSignals(True)
        self.spin.setValue(f.spin)
        lines = [f"{v:.2f}" for v in f.real] + [f"{v:.2f}i" for v in f.imaginary]
        self.freqs.setPlainText("\n".join(lines))
        for w in (self.spin, self.freqs):
            w.blockSignals(False)
        self.recompute()
        return True

    def molecule(self):
        """The gas molecule: from the OUTCAR, else the open structure."""
        if self.loaded is not None and self.loaded.atoms is not None:
            return self.loaded.atoms, self.loaded.source
        if self.data is not None and self.data.structure is not None:
            from lumacryst.analysis.dimensionality import classify

            kind = classify(self.data.structure)[0]
            if kind in ("molecule", "cluster"):
                return self.data.structure.to_ase(), "the open structure"
            return None, f"the open structure is a {kind}, not a molecule"
        return None, "nothing is open"

    # ------------------------------------------------------------------ compute
    def recompute(self) -> None:
        is_gas = self.model.currentData() == "gas"
        self.gas_box.setVisible(is_gas)
        self.result, self.scan = None, []
        text = self.freqs.toPlainText().strip()
        if not text:
            self.summary.setPlainText("Open the OUTCAR of a frequency run (IBRION = 5–8) or type "
                                      "the frequencies.")  # fmt: skip
            self._draw()
            return
        try:
            f = parse_list(text)
            energy = self.loaded.energy if self.loaded is not None and self.loaded.energy else 0.0
            floor = self.floor.value() if self.use_floor.isChecked() else None
            if is_gas:
                atoms, where = self.molecule()
                if atoms is None:
                    raise ValueError(f"a gas needs its structure ({where}): open the OUTCAR of "
                                     "the frequency run or the molecule")  # fmt: skip
                kw = {"atoms": atoms, "pressure": self.pressure.value(), "energy": energy,
                      "geometry": self.geometry.currentData(),
                      "symmetry_number": self.sigma.value() or None, "spin": self.spin.value(),
                      "floor": floor, "frequencies": f.real, "imaginary": f.imaginary}  # fmt: skip
                fn = gas
            else:
                kw = {"energy": energy, "floor": floor, "frequencies": f.real,
                      "imaginary": f.imaginary}  # fmt: skip
                fn = adsorbate
            self.result = fn(temperature=self.temperature.value(), **kw)
            top = max(1000.0, 1.5 * self.temperature.value())
            self.scan = [fn(temperature=float(t), **kw) for t in np.linspace(10.0, top, 100)]
        except (ThermoReadError, ValueError) as e:
            self.summary.setPlainText(str(e))
            self._draw()
            return
        text = self.result.text
        if is_gas:
            auto = point_group(atoms)
            text += (
                f"\nMolecule from {where}; point group gives {auto[0]}, symmetry number {auto[1]}"
            )
        self.summary.setPlainText(text)
        self._draw()

    def _draw(self) -> None:
        self.figure.clear()
        if self.scan:
            plots.draw(self.figure, self.scan, self.result)
        self.canvas.draw_idle()

    # ------------------------------------------------------------------ export
    def figure_dialog(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Save Figure", "free_energy.png",
                                              FIGURE_FILTER)  # fmt: skip
        if path:
            self.export_figure(path)

    def export_figure(self, path, dpi: int = 300) -> Path:
        self.figure.savefig(path, dpi=dpi, bbox_inches="tight")
        return Path(path)

    def csv_dialog(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Export Data", "free_energy.csv",
                                              "CSV (*.csv)")  # fmt: skip
        if path:
            self.export_csv(path)

    def export_csv(self, path) -> Path | None:
        return None if self.result is None else plots.export_csv(self.result, self.scan, path)
