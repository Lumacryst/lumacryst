"""The Wulff habit, and the nanocrystal or polycrystal it implies (D14, B21, B26)."""

from __future__ import annotations

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from lumacryst.builders.polycrystal import PolycrystalError, polycrystal
from lumacryst.builders.wulff import COMMON_FACETS, WulffError, habit

#: Colours for the facet families, in the order they are listed.
FAMILY_COLOURS = ("#4c78a8", "#f58518", "#54a24b", "#e45756", "#72b7b2", "#b279a2")


class WulffWindow(QWidget):
    """The equilibrium habit from surface energies, and the atoms it implies.

    The shape is the point of the window: changing one surface energy changes which
    facets survive, and that is far easier to see than to work out. The numbers beside
    it — the area each family takes, the anisotropy — are what the shape is judged by,
    and the buttons turn the shape into atoms.
    """

    def __init__(self, structure, parent=None):
        super().__init__(parent, Qt.WindowType.Window)
        self.setWindowTitle("Wulff Shape")
        self.resize(1000, 640)
        self.main = parent
        self.structure = structure
        self.habit = None

        self.table = QTableWidget(len(COMMON_FACETS), 3)
        self.table.setHorizontalHeaderLabels(["Facet", "Surface energy", "Area"])
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        for row, facet in enumerate(COMMON_FACETS):
            label = QTableWidgetItem("(" + " ".join(str(v) for v in facet) + ")")
            label.setFlags(Qt.ItemFlag.ItemIsEnabled)
            label.setData(Qt.ItemDataRole.UserRole, facet)
            self.table.setItem(row, 0, label)
            energy = QDoubleSpinBox()
            energy.setRange(0.0, 20.0)
            energy.setDecimals(3)
            energy.setSingleStep(0.05)
            energy.setSpecialValueText("not used")
            energy.setValue(1.0 if row < 3 else 0.0)
            energy.valueChanged.connect(self.recompute)
            self.table.setCellWidget(row, 1, energy)
            area = QTableWidgetItem("")
            area.setFlags(Qt.ItemFlag.ItemIsEnabled)
            self.table.setItem(row, 2, area)

        self.size = _spin(4.0, 200.0, 24.0, 2.0, " Å", 1)
        self.stoichiometric = QCheckBox("Trim to a whole number of formula units")
        self.grains = QSpinBox()
        self.grains.setRange(1, 200)
        self.grains.setValue(8)
        self.box = _spin(10.0, 400.0, 40.0, 5.0, " Å", 1)
        self.seed = QSpinBox()
        self.seed.setRange(0, 1_000_000)
        carve = QPushButton("Carve the nanocrystal")
        carve.clicked.connect(self.carve)
        grow = QPushButton("Build a polycrystal")
        grow.clicked.connect(self.grow)

        form = QFormLayout()
        form.addRow("Nanocrystal size", self.size)
        form.addRow("", self.stoichiometric)
        form.addRow("Polycrystal grains", self.grains)
        form.addRow("Polycrystal box", self.box)
        form.addRow("Random seed", self.seed)

        self.figure = Figure(figsize=(4.6, 4.6), dpi=100)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        self.note = QPlainTextEdit()
        self.note.setReadOnly(True)
        self.note.setMaximumHeight(120)

        side = QVBoxLayout()
        side.addWidget(self.table, 1)
        side.addLayout(form)
        buttons = QHBoxLayout()
        buttons.addWidget(carve)
        buttons.addWidget(grow)
        side.addLayout(buttons)
        right = QVBoxLayout()
        right.addWidget(self.toolbar)
        right.addWidget(self.canvas, 1)
        body = QHBoxLayout()
        body.addLayout(side, 0)
        body.addLayout(right, 1)
        outer = QVBoxLayout(self)
        outer.addLayout(body, 1)
        outer.addWidget(self.note)
        self.recompute()

    # ------------------------------------------------------------------ inputs
    def chosen(self) -> tuple[list[tuple[int, int, int]], list[float]]:
        facets, energies = [], []
        for row in range(self.table.rowCount()):
            widget = self.table.cellWidget(row, 1)
            value = float(widget.value())
            if value <= 0:
                continue
            facets.append(self.table.item(row, 0).data(Qt.ItemDataRole.UserRole))
            energies.append(value)
        return facets, energies

    def recompute(self, *_) -> None:
        facets, energies = self.chosen()
        for row in range(self.table.rowCount()):
            self.table.item(row, 2).setText("")
        if not facets:
            self.habit = None
            self.note.setPlainText("Give at least one facet a surface energy above zero.")
            self.figure.clear()
            self.canvas.draw_idle()
            return
        try:
            self.habit = habit(self.structure, facets, energies)
        except WulffError as error:
            self.habit = None
            self.note.setPlainText(str(error))
            self.figure.clear()
            self.canvas.draw_idle()
            return
        for row in range(self.table.rowCount()):
            facet = self.table.item(row, 0).data(Qt.ItemDataRole.UserRole)
            fraction = self.habit.area_fraction.get(tuple(facet))
            self.table.item(row, 2).setText("" if fraction is None else f"{100 * fraction:.1f}%")
        self.note.setPlainText("\n".join([self.habit.describe(), *self.habit.warnings]))
        self.redraw()

    def redraw(self) -> None:
        self.figure.clear()
        if self.habit is None:
            self.canvas.draw_idle()
            return
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection

        axes = self.figure.add_subplot(111, projection="3d")
        families = self.habit.families
        colour_of = {
            hkl: FAMILY_COLOURS[index % len(FAMILY_COLOURS)] for index, hkl in enumerate(families)
        }
        triangles = self.habit.vertices[self.habit.faces]
        colours = [colour_of.get(hkl, "#999999") for hkl in self.habit.face_miller]
        collection = Poly3DCollection(triangles, facecolors=colours, edgecolors="none", alpha=0.95)
        axes.add_collection3d(collection)
        reach = float(np.abs(self.habit.vertices).max()) * 1.05
        axes.set_xlim(-reach, reach)
        axes.set_ylim(-reach, reach)
        axes.set_zlim(-reach, reach)
        axes.set_box_aspect((1, 1, 1))
        axes.set_axis_off()
        handles = [
            f"({' '.join(str(v) for v in hkl)}) {100 * self.habit.area_fraction[hkl]:.0f}%"
            for hkl in families
        ]
        axes.set_title("  ".join(handles), fontsize=8)
        self.figure.tight_layout()
        self.canvas.draw_idle()

    # ----------------------------------------------------------------- actions
    def carve_params(self) -> dict:
        facets, energies = self.chosen()
        return {
            "facets": tuple(facets),
            "energies": tuple(energies),
            "size": round(float(self.size.value()), 3),
            "stoichiometric": self.stoichiometric.isChecked(),
        }

    def carve(self) -> bool:
        """Apply the nanocrystal as a step on the open structure (B21)."""
        from lumacryst.pipeline.steps import CarveNanocrystal

        if self.main is None or not self.chosen()[0]:
            return False
        return bool(self.main.apply_step(CarveNanocrystal(**self.carve_params())))

    def polycrystal_params(self) -> dict:
        return {
            "size": round(float(self.box.value()), 3),
            "grains": int(self.grains.value()),
            "seed": int(self.seed.value()),
        }

    def grow(self) -> bool:
        """Apply the polycrystal as a step on the open structure (B26)."""
        from lumacryst.pipeline.steps import BuildPolycrystal

        if self.main is None:
            return False
        try:  # a quick check, so the message is ours rather than a step error
            polycrystal(self.structure, **self.polycrystal_params())
        except PolycrystalError as error:
            self.note.setPlainText(str(error))
            return False
        return bool(self.main.apply_step(BuildPolycrystal(**self.polycrystal_params())))


def _spin(low, high, value, step=1.0, suffix="", decimals=2) -> QDoubleSpinBox:
    box = QDoubleSpinBox()
    box.setRange(low, high)
    box.setValue(value)
    box.setSingleStep(step)
    box.setDecimals(decimals)
    if suffix:
        box.setSuffix(suffix)
    return box
