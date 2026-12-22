"""Simulated diffraction: powder patterns and electron diffraction (H06, H09)."""

from __future__ import annotations

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt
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
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from lumacryst.analysis.diffraction import (
    SHAPES,
    X_RAY_SOURCES,
    DiffractionError,
    electron,
    powder,
)
from lumacryst.gui.plot_toolbar import PlotToolbar

#: How many reflections to name in the plot before it gets crowded.
LABELS = 8


def _spin(low, high, value, step=1.0, suffix="", decimals=2) -> QDoubleSpinBox:
    box = QDoubleSpinBox()
    box.setRange(low, high)
    box.setValue(value)
    box.setSingleStep(step)
    box.setDecimals(decimals)
    if suffix:
        box.setSuffix(suffix)
    return box


class DiffractionWindow(QWidget):
    """Powder X-ray and neutron patterns, and single-crystal electron diffraction.

    The powder tab draws a broadened profile rather than a stick plot, because that is
    what a diffractometer produces and what the pattern has to be compared with. The
    strongest reflections are named on the plot, and the whole list — angle, d-spacing,
    hkl, multiplicity, intensity — can be copied or saved as CSV for a refinement.
    """

    def __init__(self, parent=None):
        super().__init__(parent, Qt.WindowType.Window)
        self.setWindowTitle("Simulated Diffraction")
        self.resize(1040, 660)
        self.main = parent
        self.data = None
        self.pattern = None
        self.electron_pattern = None

        # ---------------------------------------------------------- powder tab
        self.kind = QComboBox()
        self.kind.addItem("X-ray", "xray")
        self.kind.addItem("Neutron", "neutron")
        self.radiation = QComboBox()
        for name, length in X_RAY_SOURCES.items():
            self.radiation.addItem(f"{name}  ({length:.5f} Å)", name)
        self.wavelength = _spin(0.1, 10.0, 1.54184, 0.01, " Å", 5)
        self.low = _spin(0.0, 179.0, 10.0, 5.0, "°", 1)
        self.high = _spin(1.0, 180.0, 90.0, 5.0, "°", 1)
        self.width = _spin(0.01, 5.0, 0.15, 0.01, "°", 3)
        self.shape = QComboBox()
        for name in SHAPES:
            self.shape.addItem(name, name)
        self.sticks = QCheckBox("Show the reflections as sticks too")
        self.sticks.setChecked(True)
        self.name_peaks = QCheckBox("Name the strongest reflections")
        self.name_peaks.setChecked(True)
        form = QFormLayout()
        form.addRow("Radiation", self.kind)
        form.addRow("Anode line", self.radiation)
        form.addRow("Wavelength", self.wavelength)
        form.addRow("From", self.low)
        form.addRow("To", self.high)
        form.addRow("Peak width (FWHM)", self.width)
        form.addRow("Peak shape", self.shape)
        form.addRow("", self.sticks)
        form.addRow("", self.name_peaks)
        self.figure = Figure(figsize=(6, 3.2), dpi=100)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.toolbar = PlotToolbar(self.canvas, self)
        self.table = QPlainTextEdit()
        self.table.setReadOnly(True)
        self.table.setMaximumHeight(140)
        copy = QPushButton("Copy the reflections")
        copy.clicked.connect(self.copy_table)
        save = QPushButton("Save as CSV…")
        save.clicked.connect(self.save_csv)
        buttons = QHBoxLayout()
        buttons.addWidget(copy)
        buttons.addWidget(save)
        buttons.addStretch(1)
        powder_tab = QWidget()
        layout = QVBoxLayout(powder_tab)
        top = QHBoxLayout()
        left = QVBoxLayout()
        left.addLayout(form)
        left.addStretch(1)
        top.addLayout(left, 0)
        plot = QVBoxLayout()
        plot.addWidget(self.toolbar)
        plot.addWidget(self.canvas, 1)
        top.addLayout(plot, 1)
        layout.addLayout(top, 1)
        layout.addWidget(self.table)
        layout.addLayout(buttons)

        # -------------------------------------------------------- electron tab
        self.voltage = _spin(1.0, 1000.0, 200.0, 20.0, " kV", 1)
        self.beam_u, self.beam_v, self.beam_w = (QSpinBox() for _ in range(3))
        for box, value in ((self.beam_u, 0), (self.beam_v, 0), (self.beam_w, 1)):
            box.setRange(-9, 9)
            box.setValue(value)
        beam = QWidget()
        row = QHBoxLayout(beam)
        row.setContentsMargins(0, 0, 0, 0)
        for box in (self.beam_u, self.beam_v, self.beam_w):
            row.addWidget(box)
        self.spot_labels = QCheckBox("Name the spots")
        self.spot_labels.setChecked(True)
        electron_form = QFormLayout()
        electron_form.addRow("Accelerating voltage", self.voltage)
        electron_form.addRow("Beam direction [u v w]", beam)
        electron_form.addRow("", self.spot_labels)
        self.electron_figure = Figure(figsize=(4.2, 4.2), dpi=100)
        self.electron_canvas = FigureCanvasQTAgg(self.electron_figure)
        self.electron_toolbar = PlotToolbar(self.electron_canvas, self)
        self.electron_note = QLabel()
        self.electron_note.setWordWrap(True)
        electron_tab = QWidget()
        electron_layout = QVBoxLayout(electron_tab)
        electron_top = QHBoxLayout()
        side = QVBoxLayout()
        side.addLayout(electron_form)
        side.addWidget(self.electron_note)
        side.addStretch(1)
        electron_top.addLayout(side, 0)
        right = QVBoxLayout()
        right.addWidget(self.electron_toolbar)
        right.addWidget(self.electron_canvas, 1)
        electron_top.addLayout(right, 1)
        electron_layout.addLayout(electron_top, 1)

        self.tabs = QTabWidget()
        self.tabs.addTab(powder_tab, "Powder")
        self.tabs.addTab(electron_tab, "Electron")
        self.tabs.currentChanged.connect(self.recompute)
        outer = QVBoxLayout(self)
        outer.addWidget(self.tabs)

        self.kind.currentIndexChanged.connect(self._retune)
        self.radiation.currentIndexChanged.connect(self._retune)
        for widget in (self.wavelength, self.low, self.high, self.voltage):
            widget.valueChanged.connect(self.recompute)
        for box in (self.beam_u, self.beam_v, self.beam_w):
            box.valueChanged.connect(self.recompute)
        for box in (self.sticks, self.name_peaks, self.spot_labels):
            box.toggled.connect(self.redraw)
        self.width.valueChanged.connect(self.redraw)
        self.shape.currentIndexChanged.connect(self.redraw)
        self._retune()

    # ------------------------------------------------------------------ inputs
    def _retune(self, *_) -> None:
        xray = self.kind.currentData() == "xray"
        self.radiation.setEnabled(xray)
        label = self.radiation.parentWidget()
        if label is not None:
            self.radiation.setToolTip("" if xray else "Anode lines apply to X-rays only")
        if xray:
            self.wavelength.setValue(X_RAY_SOURCES[self.radiation.currentData()])
        self.recompute()

    def set_data(self, data) -> None:
        self.data = data
        self.recompute()

    # --------------------------------------------------------------- computing
    def recompute(self, *_) -> None:
        if self.data is None or self.data.structure is None:
            self.table.setPlainText("Open a structure first.")
            return
        if self.tabs.currentIndex() == 1:
            self._recompute_electron()
            return
        if self.high.value() <= self.low.value():
            self.table.setPlainText("The 2θ range must run upwards.")
            return
        try:
            self.pattern = powder(
                self.data.structure,
                kind=self.kind.currentData(),
                radiation=self.radiation.currentData(),
                wavelength=(
                    None if self.kind.currentData() == "xray" else float(self.wavelength.value())
                ),
                two_theta_range=(float(self.low.value()), float(self.high.value())),
            )
        except DiffractionError as error:
            self.pattern = None
            self.table.setPlainText(str(error))
            self.figure.clear()
            self.canvas.draw_idle()
            return
        self.table.setPlainText(self.report())
        self.redraw()

    def _recompute_electron(self) -> None:
        beam = (self.beam_u.value(), self.beam_v.value(), self.beam_w.value())
        try:
            self.electron_pattern = electron(
                self.data.structure, voltage=float(self.voltage.value()), beam=beam
            )
        except DiffractionError as error:
            self.electron_pattern = None
            self.electron_note.setText(str(error))
            self.electron_figure.clear()
            self.electron_canvas.draw_idle()
            return
        self.electron_note.setText(self.electron_pattern.describe())
        self.redraw()

    def report(self) -> str:
        if self.pattern is None:
            return ""
        lines = [self.pattern.describe(), "", "2θ (°)\td (Å)\thkl\tmult\tI"]
        for reflection in self.pattern.reflections:
            h, k, l = reflection.hkl  # noqa: E741
            lines.append(
                f"{reflection.two_theta:.4f}\t{reflection.d_spacing:.5f}\t"
                f"{h} {k} {l}\t{reflection.multiplicity}\t{reflection.intensity:.2f}"
            )
        return "\n".join(lines)

    # ---------------------------------------------------------------- drawing
    def redraw(self, *_) -> None:
        if self.tabs.currentIndex() == 1:
            self._draw_electron()
        else:
            self._draw_powder()

    def _draw_powder(self) -> None:
        self.figure.clear()
        if self.pattern is None or not self.pattern.reflections:
            self.canvas.draw_idle()
            return
        axes = self.figure.add_subplot(111)
        try:
            grid, curve = self.pattern.profile(width=float(self.width.value()),
                                               shape=self.shape.currentData())  # fmt: skip
        except DiffractionError as error:
            self.table.setPlainText(str(error))
            return
        peak = float(curve.max()) or 1.0
        axes.plot(grid, 100.0 * curve / peak, lw=1.2, color="#1f77b4")
        if self.sticks.isChecked():
            axes.vlines(self.pattern.two_theta, 0, self.pattern.intensity, color="#888",
                        lw=0.8, alpha=0.8)  # fmt: skip
        if self.name_peaks.isChecked():
            for reflection in self.pattern.strongest(LABELS):
                axes.annotate(
                    reflection.label(),
                    (reflection.two_theta, reflection.intensity),
                    textcoords="offset points", xytext=(0, 4), ha="center", fontsize=7,
                )  # fmt: skip
        axes.set_xlabel("2θ (degrees)")
        axes.set_ylabel("Intensity (normalised)")
        axes.set_xlim(*self.pattern.two_theta_range)
        axes.set_ylim(0, 115)
        axes.set_title(self.pattern.describe(), fontsize=9)
        self.figure.tight_layout()
        self.canvas.draw_idle()

    def _draw_electron(self) -> None:
        self.electron_figure.clear()
        pattern = self.electron_pattern
        if pattern is None or not pattern.spots:
            self.electron_canvas.draw_idle()
            return
        axes = self.electron_figure.add_subplot(111)
        x = np.array([s.x for s in pattern.spots])
        y = np.array([s.y for s in pattern.spots])
        intensity = np.array([s.intensity for s in pattern.spots])
        scale = 220.0 * intensity / (intensity.max() or 1.0)
        axes.scatter(x, y, s=np.clip(scale, 2.0, 220.0), c="#222", alpha=0.85)
        if self.spot_labels.isChecked():
            strongest = sorted(pattern.spots, key=lambda s: -s.intensity)[:LABELS]
            for spot in strongest:
                axes.annotate(spot.label(), (spot.x, spot.y), textcoords="offset points",
                              xytext=(5, 3), fontsize=7, color="#1f77b4")  # fmt: skip
        axes.set_aspect("equal")
        axes.set_xlabel("1/Å")
        axes.set_ylabel("1/Å")
        axes.set_title(pattern.describe(), fontsize=9)
        self.electron_figure.tight_layout()
        self.electron_canvas.draw_idle()

    # ----------------------------------------------------------------- output
    def copy_table(self) -> None:
        from PySide6.QtGui import QGuiApplication

        QGuiApplication.clipboard().setText(self.report())
        if self.main is not None:
            self.main.statusBar().showMessage("Reflections copied to the clipboard", 4000)

    def save_csv(self) -> None:
        if self.pattern is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save the pattern", "pattern.csv",
                                              "CSV file (*.csv)")  # fmt: skip
        if not path:
            return
        self.write_csv(path)

    def write_csv(self, path) -> str:
        """Write the reflections and the profile as CSV. Returns the path."""
        from pathlib import Path

        lines = ["two_theta_deg,d_spacing_A,h,k,l,multiplicity,intensity"]
        for reflection in self.pattern.reflections:
            h, k, l = reflection.hkl  # noqa: E741
            lines.append(
                f"{reflection.two_theta:.6f},{reflection.d_spacing:.6f},{h},{k},{l},"
                f"{reflection.multiplicity},{reflection.intensity:.4f}"
            )
        Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
        if self.main is not None:
            self.main.statusBar().showMessage(f"Saved {Path(path).name}", 4000)
        return str(path)
