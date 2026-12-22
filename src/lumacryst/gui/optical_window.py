"""Optical constants from the dielectric function, and the d-band centre (L01, D15)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QPlainTextEdit,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from lumacryst.analysis.optical import (
    COMPONENTS,
    DEFAULT_WINDOW,
    QUANTITIES,
    OpticalError,
    band_centre,
    from_electronic,
)
from lumacryst.gui.plot_toolbar import PlotToolbar


class OpticalWindow(QWidget):
    """Optical constants, and the centre of a projected band.

    Both read a finished DFT run: the optical tab needs a dielectric function (a run
    with ``LOPTICS``), the band tab needs projections (``LORBIT``). Each says which is
    missing rather than showing an empty plot, because that is the question a user has
    when the window comes up blank.
    """

    def __init__(self, parent=None):
        super().__init__(parent, Qt.WindowType.Window)
        self.setWindowTitle("Optical Constants and Band Centres")
        self.resize(1020, 660)
        self.main = parent
        self.data = None
        self.optical = None
        self.centres: list = []

        self.tabs = QTabWidget()
        self.tabs.addTab(self._optical_tab(), "Optical")
        self.tabs.addTab(self._band_tab(), "Band centre")
        self.tabs.currentChanged.connect(self.recompute)
        outer = QVBoxLayout(self)
        outer.addWidget(self.tabs)

    # ------------------------------------------------------------------- tabs
    def _optical_tab(self) -> QWidget:
        self.quantity = QComboBox()
        for key, (label, units) in QUANTITIES.items():
            self.quantity.addItem(f"{label}{f' ({units})' if units else ''}", key)
        self.quantity.setCurrentIndex(list(QUANTITIES).index("absorption"))
        self.component = QComboBox()
        for name in COMPONENTS:
            self.component.addItem(name, name)
        self.at_energy = _spin(0.0, 200.0, 2.0, 0.1, " eV", 3)
        self.figure, self.canvas, self.toolbar = _figure(self)
        self.note = QPlainTextEdit()
        self.note.setReadOnly(True)
        self.note.setMaximumHeight(110)
        form = QFormLayout()
        form.addRow("Show", self.quantity)
        form.addRow("Direction", self.component)
        form.addRow("Report at", self.at_energy)
        self.quantity.currentIndexChanged.connect(self.redraw)
        self.component.currentIndexChanged.connect(self.recompute)
        self.at_energy.valueChanged.connect(self.redraw)
        return _lay_out(form, self.toolbar, self.canvas, self.note, self.save_csv)

    def _band_tab(self) -> QWidget:
        self.orbital = QComboBox()
        for name in ("d", "p", "s", "f"):
            self.orbital.addItem(f"{name} band", name)
        self.low = _spin(-100.0, 0.0, DEFAULT_WINDOW[0], 1.0, " eV", 2)
        self.high = _spin(0.0, 100.0, DEFAULT_WINDOW[1], 1.0, " eV", 2)
        self.band_figure, self.band_canvas, self.band_toolbar = _figure(self)
        self.band_note = QPlainTextEdit()
        self.band_note.setReadOnly(True)
        self.band_note.setMaximumHeight(130)
        form = QFormLayout()
        form.addRow("Orbital", self.orbital)
        form.addRow("Window from", self.low)
        form.addRow("to", self.high)
        self.orbital.currentIndexChanged.connect(self.recompute)
        for widget in (self.low, self.high):
            widget.valueChanged.connect(self.recompute)
        return _lay_out(form, self.band_toolbar, self.band_canvas, self.band_note,
                        self.save_csv)  # fmt: skip

    # -------------------------------------------------------------- computing
    def set_data(self, data) -> None:
        self.data = data
        self.recompute()

    def electronic(self):
        return getattr(self.data, "electronic", None) if self.data is not None else None

    def recompute(self, *_) -> None:
        if self.tabs.currentIndex() == 1:
            self._recompute_band()
            return
        electronic = self.electronic()
        if electronic is None:
            self.optical = None
            self.note.setPlainText(
                "Open a finished DFT run (vasprun.xml) to see its optical constants."
            )
            self._clear(self.figure, self.canvas)
            return
        try:
            self.optical = from_electronic(electronic, self.component.currentData())
        except OpticalError as error:
            self.optical = None
            self.note.setPlainText(str(error))
            self._clear(self.figure, self.canvas)
            return
        self.redraw()

    def _recompute_band(self) -> None:
        electronic = self.electronic()
        dos = getattr(electronic, "dos", None) if electronic is not None else None
        if dos is None:
            self.centres = []
            self.band_note.setPlainText(
                "Open a run with a density of states (vasprun.xml) to see band centres."
            )
            self._clear(self.band_figure, self.band_canvas)
            return
        orbital = self.orbital.currentData()
        window = (float(self.low.value()), float(self.high.value()))
        found = []
        projected = getattr(dos, "projected", {}) or {}
        elements = sorted({name.split()[0] for name in projected if name.endswith(f" {orbital}")})
        for element in elements:
            try:
                found.append(
                    band_centre(dos, element, electronic.efermi, window=window, orbital=orbital)
                )
            except OpticalError:
                continue
        self.centres = found
        if not found:
            available = sorted({n.split()[1] for n in projected if len(n.split()) == 2})
            if available:
                extra = f" It has: {', '.join(available)}."
            else:
                extra = " Re-run with LORBIT = 11 for projections."
            self.band_note.setPlainText(f"This run has no {orbital} projections.{extra}")
            self._clear(self.band_figure, self.band_canvas)
            return
        self.redraw()

    def _clear(self, figure, canvas) -> None:
        figure.clear()
        canvas.draw_idle()

    # ---------------------------------------------------------------- drawing
    def redraw(self, *_) -> None:
        if self.tabs.currentIndex() == 1:
            self._draw_band()
        else:
            self._draw_optical()

    def _draw_optical(self) -> None:
        self.figure.clear()
        if self.optical is None:
            self.canvas.draw_idle()
            return
        key = self.quantity.currentData()
        label, units = QUANTITIES[key]
        values = self.optical.quantity(key)
        axes = self.figure.add_subplot(111)
        axes.plot(self.optical.energies, values, lw=1.3, color="#1f77b4")
        axes.set_xlabel("Photon energy (eV)")
        axes.set_ylabel(f"{label}{f' ({units})' if units else ''}")
        axes.set_xlim(0, float(self.optical.energies.max()))
        if key == "absorption":
            axes.set_yscale("symlog", linthresh=1e2)
        axes.axvline(float(self.at_energy.value()), color="#888", lw=0.8, ls="--")
        self.figure.tight_layout()
        self.canvas.draw_idle()
        energy = float(self.at_energy.value())
        lines = [self.optical.describe(), ""]
        for name, (title, unit) in QUANTITIES.items():
            lines.append(f"{title} at {energy:g} eV: {self.optical.at(energy, name):.5g} {unit}")
        lines += self.optical.warnings
        self.note.setPlainText("\n".join(lines))
        self._last = (self.optical.energies, values, ("energy_eV", key))

    def _draw_band(self) -> None:
        self.band_figure.clear()
        if not self.centres:
            self.band_canvas.draw_idle()
            return
        electronic = self.electronic()
        dos = electronic.dos
        energies = np.asarray(dos.energies, float) - float(electronic.efermi)
        axes = self.band_figure.add_subplot(111)
        for entry in self.centres:
            density = np.asarray(dos.projected[entry.key], float)
            if density.ndim == 2:
                density = density.sum(axis=0)
            (line,) = axes.plot(energies, density, lw=1.2, label=entry.key)
            axes.axvline(entry.centre, color=line.get_color(), lw=1.0, ls="--")
        axes.axvline(0.0, color="#333", lw=0.9)
        axes.set_xlim(float(self.low.value()), float(self.high.value()))
        axes.set_xlabel("E − E_F (eV)")
        axes.set_ylabel("Projected DOS (states/eV)")
        axes.legend(fontsize=8)
        self.band_figure.tight_layout()
        self.band_canvas.draw_idle()
        lines = [entry.describe() for entry in self.centres]
        for entry in self.centres:
            lines += entry.warnings
        self.band_note.setPlainText("\n".join(lines))
        first = self.centres[0]
        density = np.asarray(dos.projected[first.key], float)
        if density.ndim == 2:
            density = density.sum(axis=0)
        self._last = (energies, density, ("energy_eV", first.key.replace(" ", "_")))

    # ----------------------------------------------------------------- output
    def save_csv(self) -> None:
        if getattr(self, "_last", None) is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save the numbers", "optical.csv",
                                              "CSV file (*.csv)")  # fmt: skip
        if path:
            self.write_csv(path)

    def write_csv(self, path) -> str:
        first, second, names = self._last
        lines = [f"{names[0]},{names[1]}"]
        lines += [f"{a:.8g},{b:.8g}" for a, b in zip(first, second, strict=True)]
        Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
        if self.main is not None:
            self.main.statusBar().showMessage(f"Saved {Path(path).name}", 4000)
        return str(path)


def _spin(low, high, value, step=1.0, suffix="", decimals=2) -> QDoubleSpinBox:
    box = QDoubleSpinBox()
    box.setRange(low, high)
    box.setValue(value)
    box.setSingleStep(step)
    box.setDecimals(decimals)
    if suffix:
        box.setSuffix(suffix)
    return box


def _figure(parent, width=6.0, height=3.6):
    figure = Figure(figsize=(width, height), dpi=100)
    canvas = FigureCanvasQTAgg(figure)
    return figure, canvas, PlotToolbar(canvas, parent)


def _lay_out(form, toolbar, canvas, note, save) -> QWidget:
    tab = QWidget()
    outer = QVBoxLayout(tab)
    body = QHBoxLayout()
    side = QVBoxLayout()
    side.addLayout(form)
    side.addStretch(1)
    button = QPushButton("Save the numbers…")
    button.clicked.connect(save)
    side.addWidget(button)
    body.addLayout(side, 0)
    right = QVBoxLayout()
    right.addWidget(toolbar)
    right.addWidget(canvas, 1)
    body.addLayout(right, 1)
    outer.addLayout(body, 1)
    outer.addWidget(note)
    return tab
