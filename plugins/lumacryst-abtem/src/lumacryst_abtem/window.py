"""The TEM / STEM Image window. GPL-3.0-or-later."""

from __future__ import annotations

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from lumacryst_abtem.simulate import TemError, TemSettings, simulate

MODES = (("HRTEM image", "hrtem"), ("Diffraction pattern", "diffraction"),
         ("STEM image (annular detector)", "stem"))  # fmt: skip


def _spin(low, high, value, step, suffix="", decimals=2) -> QDoubleSpinBox:
    box = QDoubleSpinBox()
    box.setRange(low, high)
    box.setDecimals(decimals)
    box.setSingleStep(step)
    box.setValue(value)
    box.setSuffix(suffix)
    return box


class TemWindow(QWidget):
    def __init__(self, main=None):
        super().__init__(main, Qt.WindowType.Window)
        self.main = main
        self.result = None
        self.setWindowTitle("TEM / STEM Image")
        self.resize(980, 620)
        self.mode = QComboBox()
        for label, key in MODES:
            self.mode.addItem(label, key)
        self.energy = _spin(20, 1500, 200, 20, " kV", 0)
        self.thickness = _spin(1, 2000, 50, 10, " Å", 1)
        self.width = _spin(5, 200, 20, 5, " Å", 1)
        self.sampling = _spin(0.01, 0.3, 0.06, 0.01, " Å", 3)
        self.defocus = _spin(-5000, 5000, -400, 50, " Å", 0)
        self.cs = _spin(-10, 10, 1.0, 0.1, " mm", 3)
        self.aperture = _spin(1, 60, 15, 1, " mrad", 1)
        self.inner = _spin(0, 300, 70, 5, " mrad", 0)
        self.outer = _spin(1, 400, 150, 5, " mrad", 0)
        form = QFormLayout()
        form.addRow("Simulate", self.mode)
        form.addRow("Beam energy", self.energy)
        form.addRow("Thickness along the beam", self.thickness)
        form.addRow("Width of the sample", self.width)
        form.addRow("Sampling", self.sampling)
        form.addRow("Defocus", self.defocus)
        form.addRow("Spherical aberration", self.cs)
        form.addRow("Aperture / convergence", self.aperture)
        form.addRow("Detector from", self.inner)
        form.addRow("Detector to", self.outer)
        run = QPushButton("Simulate")
        run.clicked.connect(lambda: self.compute())
        save = QPushButton("Save Figure…")
        save.clicked.connect(self.save_dialog)
        buttons = QHBoxLayout()
        buttons.addWidget(run)
        buttons.addWidget(save)
        self.summary = QPlainTextEdit()
        self.summary.setReadOnly(True)
        note = QLabel("The beam is along the cell's c axis: orient the crystal first "
                      "(Build → Orient Crystal). Multislice simulation by abTEM; this "
                      "plugin is GPL-3.0, separate from LumaCryst.")  # fmt: skip
        note.setWordWrap(True)
        left = QVBoxLayout()
        left.addLayout(form)
        left.addLayout(buttons)
        left.addWidget(self.summary, 1)
        left.addWidget(note)
        panel = QWidget()
        panel.setLayout(left)
        panel.setFixedWidth(380)
        self.figure = Figure(figsize=(6, 6), dpi=100, layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.figure)
        lay = QHBoxLayout(self)
        lay.addWidget(panel)
        lay.addWidget(self.canvas, 1)

    def settings(self) -> TemSettings:
        return TemSettings(mode=self.mode.currentData(), energy=self.energy.value(),
                           sampling=self.sampling.value(), thickness=self.thickness.value(),
                           width=self.width.value(), defocus=self.defocus.value(),
                           cs=self.cs.value(), aperture=self.aperture.value(),
                           inner=self.inner.value(), outer=self.outer.value())  # fmt: skip

    def atoms(self):
        data = getattr(self.main, "data", None)
        structure = getattr(data, "structure", None)
        return structure.to_ase() if structure is not None else None

    def compute(self):
        self.result = None
        atoms = self.atoms()
        try:
            if atoms is None:
                raise TemError("Open or build a structure first.")
            self.result = simulate(atoms, self.settings())
        except TemError as error:
            self.summary.setPlainText(str(error))
            self.figure.clear()
            self.canvas.draw_idle()
            return None
        self.summary.setPlainText(self.result.summary())
        self.draw()
        return self.result

    def draw(self) -> None:
        import numpy as np

        r = self.result
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        image = r.image
        if r.settings.mode == "diffraction":
            image = np.log10(image / image.max() + 1e-6)
            half = r.extent[0] / 2
            extent = (-half, half, -half, half)
        else:
            extent = (0, r.extent[0], 0, r.extent[1])
        ax.imshow(image.T, origin="lower", cmap="gray", extent=extent)
        ax.set_xlabel(f"x ({r.unit})")
        ax.set_ylabel(f"y ({r.unit})")
        self.canvas.draw_idle()

    def save_dialog(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save Figure", "tem.png",
                                              "Images (*.png *.pdf *.svg *.tif)")  # fmt: skip
        if path:
            self.figure.savefig(path, dpi=300)
