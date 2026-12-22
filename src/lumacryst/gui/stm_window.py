"""Simulated STM images from a partial charge density (H08)."""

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
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from lumacryst.analysis.stm import (
    DEFAULT_DENSITY,
    DEFAULT_HEIGHT,
    MODES,
    STMError,
    image,
)
from lumacryst.gui.plot_toolbar import PlotToolbar

#: Colour maps an STM image is usually shown in.
COLOURMAPS = ("afmhot", "gray", "copper", "viridis", "inferno")


class STMWindow(QWidget):
    """A simulated STM image in the Tersoff–Hamann approximation.

    Needs a partial charge density — VASP's PARCHG over a bias window, or an
    equivalent cube file. The window says so plainly when there is none, because the
    commonest mistake here is to expect an STM image from a structure alone: the image
    is a projection of a density, and without the density there is nothing to project.
    """

    def __init__(self, parent=None):
        super().__init__(parent, Qt.WindowType.Window)
        self.setWindowTitle("Simulated STM")
        self.resize(900, 620)
        self.main = parent
        self.data = None
        self.image = None

        self.mode = QComboBox()
        for key, label in MODES.items():
            self.mode.addItem(label, key)
        self.channel = QComboBox()
        self.height = _spin(0.2, 30.0, DEFAULT_HEIGHT, 0.1, " Å", 2)
        self.density = QDoubleSpinBox()
        self.density.setDecimals(8)
        self.density.setRange(1e-8, 10.0)
        self.density.setValue(DEFAULT_DENSITY)
        self.density.setSingleStep(1e-5)
        self.density.setSuffix(" e/Å³")
        self.repeat = QSpinBox()
        self.repeat.setRange(1, 6)
        self.repeat.setValue(2)
        self.smooth = QCheckBox("Interpolate the image")
        self.smooth.setChecked(True)
        self.atoms = QCheckBox("Mark the surface atoms")
        self.colourmap = QComboBox()
        for name in COLOURMAPS:
            self.colourmap.addItem(name, name)
        form = QFormLayout()
        form.addRow("Mode", self.mode)
        form.addRow("Density channel", self.channel)
        form.addRow("Tip height", self.height)
        form.addRow("Density contour", self.density)
        form.addRow("Repeat the cell", self.repeat)
        form.addRow("Colours", self.colourmap)
        form.addRow("", self.smooth)
        form.addRow("", self.atoms)

        self.note = QLabel()
        self.note.setWordWrap(True)
        self.figure = Figure(figsize=(5.2, 4.6), dpi=100)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.toolbar = PlotToolbar(self.canvas, self)
        save = QPushButton("Save the image…")
        save.clicked.connect(self.save_dialog)
        export = QPushButton("Export the heights…")
        export.clicked.connect(self.export_dialog)
        buttons = QHBoxLayout()
        buttons.addWidget(save)
        buttons.addWidget(export)
        buttons.addStretch(1)

        side = QVBoxLayout()
        side.addLayout(form)
        side.addWidget(self.note)
        side.addStretch(1)
        side.addLayout(buttons)
        plot = QVBoxLayout()
        plot.addWidget(self.toolbar)
        plot.addWidget(self.canvas, 1)
        outer = QHBoxLayout(self)
        outer.addLayout(side, 0)
        outer.addLayout(plot, 1)

        self.mode.currentIndexChanged.connect(self._retune)
        self.channel.currentIndexChanged.connect(self.recompute)
        for widget in (self.height, self.density):
            widget.valueChanged.connect(self.recompute)
        self.repeat.valueChanged.connect(self.redraw)
        self.colourmap.currentIndexChanged.connect(self.redraw)
        for box in (self.smooth, self.atoms):
            box.toggled.connect(self.redraw)
        self._retune()

    def _retune(self, *_) -> None:
        current = self.mode.currentData() == "current"
        self.density.setEnabled(current)
        self.height.setEnabled(not current)
        self.recompute()

    def set_data(self, data) -> None:
        self.data = data
        names = list(data.volumetric.names) if (data and data.volumetric) else []
        self.channel.blockSignals(True)
        self.channel.clear()
        for name in names:
            self.channel.addItem(name, name)
        self.channel.blockSignals(False)
        self.recompute()

    def recompute(self, *_) -> None:
        if self.data is None or self.data.volumetric is None:
            self.image = None
            self.note.setText(
                "A simulated STM image is a projection of a partial charge density. "
                "Open a PARCHG — or a cube file of the charge in the bias window — "
                "alongside the structure, and the image will appear here."
            )
            self.figure.clear()
            self.canvas.draw_idle()
            return
        try:
            self.image = image(
                self.data.volumetric,
                self.data.structure,
                mode=self.mode.currentData(),
                channel=self.channel.currentData(),
                height=float(self.height.value()),
                density=float(self.density.value()),
            )
        except STMError as error:
            self.image = None
            self.note.setText(str(error))
            self.figure.clear()
            self.canvas.draw_idle()
            return
        self.note.setText(self.image.describe())
        self.redraw()

    def redraw(self, *_) -> None:
        self.figure.clear()
        if self.image is None:
            self.canvas.draw_idle()
            return
        axes = self.figure.add_subplot(111)
        tiles = int(self.repeat.value())
        values = np.tile(self.image.values, (tiles, tiles))
        plane = np.asarray(self.image.plane, float) * tiles
        # draw in the plane's own frame, so a hexagonal surface is not shown as square
        rows, columns = values.shape
        a = np.linspace(0.0, 1.0, rows + 1)
        b = np.linspace(0.0, 1.0, columns + 1)
        grid_a, grid_b = np.meshgrid(a, b, indexing="ij")
        x = grid_a * plane[0][0] + grid_b * plane[1][0]
        y = grid_a * plane[0][1] + grid_b * plane[1][1]
        shading = "gouraud" if self.smooth.isChecked() else "flat"
        if shading == "gouraud":
            centres_a = 0.5 * (a[:-1] + a[1:])
            centres_b = 0.5 * (b[:-1] + b[1:])
            grid_a, grid_b = np.meshgrid(centres_a, centres_b, indexing="ij")
            x = grid_a * plane[0][0] + grid_b * plane[1][0]
            y = grid_a * plane[0][1] + grid_b * plane[1][1]
        mesh = axes.pcolormesh(x, y, values, cmap=self.colourmap.currentData(), shading=shading)
        bar = self.figure.colorbar(mesh, ax=axes)
        bar.set_label("Height (Å)" if self.image.mode == "current" else "Density (e/Å³)")
        if self.atoms.isChecked():
            self._mark_atoms(axes, tiles)
        axes.set_aspect("equal")
        axes.set_xlabel("x (Å)")
        axes.set_ylabel("y (Å)")
        axes.set_title(self.image.describe(), fontsize=9)
        self.figure.tight_layout()
        self.canvas.draw_idle()

    def _mark_atoms(self, axes, tiles: int) -> None:
        structure = self.data.structure if self.data else None
        if structure is None or not len(structure):
            return
        positions = np.asarray(structure.positions, float)
        heights = positions[:, 2]
        top = heights.max()
        surface = positions[heights > top - 1.0]
        plane = np.asarray(self.image.plane, float)
        for first in range(tiles):
            for second in range(tiles):
                shift = first * plane[0] + second * plane[1]
                axes.scatter(surface[:, 0] + shift[0], surface[:, 1] + shift[1], s=12,
                             facecolors="none", edgecolors="#39f", linewidths=0.8)  # fmt: skip

    # ----------------------------------------------------------------- output
    def save_dialog(self) -> None:
        if self.image is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save the image", "stm.png",
                                              "PNG image (*.png);;PDF (*.pdf)")  # fmt: skip
        if path:
            self.figure.savefig(path, dpi=200)
            if self.main is not None:
                self.main.statusBar().showMessage(f"Saved {path}", 4000)

    def export_dialog(self) -> None:
        if self.image is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export the values", "stm.csv",
                                              "CSV file (*.csv)")  # fmt: skip
        if path:
            self.write_csv(path)

    def write_csv(self, path) -> str:
        """Write the image as a grid of numbers. Returns the path."""
        from pathlib import Path

        np.savetxt(path, self.image.values, delimiter=",", fmt="%.6g")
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
