"""Fermi Surface window (J06): the sheets in the first Brillouin zone."""

from __future__ import annotations

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from lumacryst.analysis.fermi_surface import FermiSurfaceError, fermi_surface
from lumacryst.gui import theme
from lumacryst.gui.plot_toolbar import PlotToolbar

SHEET_COLORS = ("#3b75c4", "#d9822b", "#3f9e5a", "#c0392b", "#8e5bb5", "#b8860b")


class FermiSurfaceWindow(QWidget):
    def __init__(self, main=None):
        super().__init__(main, Qt.WindowType.Window)
        self.main = main
        self.setWindowTitle("Fermi Surface")
        self.resize(980, 660)
        self.data = None
        self.surface = None

        self.offset = QDoubleSpinBox()
        self.offset.setRange(-10.0, 10.0)
        self.offset.setDecimals(3)
        self.offset.setSingleStep(0.05)
        self.offset.setSuffix(" eV from E_F")
        self.resolution = QSpinBox()
        self.resolution.setRange(24, 160)
        self.resolution.setValue(64)
        self.opacity = QDoubleSpinBox()
        self.opacity.setRange(0.1, 1.0)
        self.opacity.setSingleStep(0.1)
        self.opacity.setValue(0.85)
        draw = QPushButton("Draw")
        draw.clicked.connect(self.compute)
        export = QPushButton("Export Figure…")
        export.clicked.connect(self.export)
        self.summary = QLabel("")
        self.summary.setWordWrap(True)
        form = QFormLayout()
        form.addRow("Energy", self.offset)
        form.addRow("Grid", self.resolution)
        form.addRow("Opacity", self.opacity)
        left = QVBoxLayout()
        left.addLayout(form)
        left.addWidget(draw)
        left.addWidget(self.summary, 1)
        note = QLabel(
            theme.span(
                "From the band energies of a run on a uniform k-mesh (a static or "
                "non-self-consistent vasprun.xml), unfolded by symmetry and interpolated."
            )
        )
        note.setWordWrap(True)
        left.addWidget(note)
        left.addWidget(export)
        left_widget = QWidget()
        left_widget.setLayout(left)
        left_widget.setFixedWidth(300)
        self.figure = Figure(figsize=(6, 6), dpi=100)
        self.canvas = FigureCanvasQTAgg(self.figure)
        toolbar = PlotToolbar(self.canvas, self)
        right = QVBoxLayout()
        right.addWidget(toolbar)
        right.addWidget(self.canvas, 1)
        from PySide6.QtWidgets import QHBoxLayout

        lay = QHBoxLayout(self)
        lay.addWidget(left_widget)
        lay.addLayout(right, 1)

    def set_data(self, data) -> None:
        self.data = data
        self.surface = None
        es = getattr(data, "electronic", None) if data is not None else None
        if es is None or es.bands is None:
            self.summary.setText("Open the vasprun.xml of a run on a uniform k-mesh first.")
        elif es.bands.path:
            self.summary.setText(
                theme.span(
                    "These bands are along a path. A Fermi surface needs a run on a uniform "
                    "mesh (a static run, or a non-self-consistent one on a denser mesh).",
                    "error",
                )
            )
        else:
            self.summary.setText("")

    def compute(self):
        es = getattr(self.data, "electronic", None) if self.data is not None else None
        if es is None or es.bands is None or es.bands.path:
            self.set_data(self.data)
            return None
        try:
            self.surface = fermi_surface(
                self.data.structure, es.bands.kpoints, es.bands.eigenvalues,
                es.efermi + self.offset.value(), resolution=self.resolution.value(),
            )  # fmt: skip
        except FermiSurfaceError as e:
            self.summary.setText(theme.span(str(e), "error"))
            return None
        self.summary.setText(self.surface.summary().replace("\n", "<br>"))
        self._draw()
        if self.main is not None:
            self.main.note_use("fermi_surface")
        return self.surface

    def _draw(self) -> None:
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection

        from lumacryst.analysis.kpath import brillouin_zone

        fs = self.surface
        f = self.figure
        f.clear()
        ax = f.add_subplot(111, projection="3d")
        faces = brillouin_zone(fs.reciprocal)
        for face in faces:
            loop = np.vstack([face, face[:1]])
            ax.plot(*loop.T, color="0.35", lw=0.8)
        for k, sheet in enumerate(fs.sheets):
            tris = sheet.vertices[sheet.faces]
            ax.add_collection3d(Poly3DCollection(
                tris, facecolor=SHEET_COLORS[k % len(SHEET_COLORS)],
                edgecolor="none", alpha=self.opacity.value(), shade=True))  # fmt: skip
        extent = float(np.max(np.abs(np.concatenate(faces)))) * 1.05
        for setter in (ax.set_xlim, ax.set_ylim, ax.set_zlim):
            setter(-extent, extent)
        ax.set_box_aspect((1, 1, 1), zoom=1.3)
        ax.set_proj_type("ortho")
        ax.set_axis_off()
        self.canvas.draw_idle()

    def export(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Export Figure", "fermi-surface.png",
                                              "PNG (*.png);;PDF (*.pdf);;SVG (*.svg)")  # fmt: skip
        if path:
            self.figure.savefig(path, dpi=300, bbox_inches="tight", transparent=True)
