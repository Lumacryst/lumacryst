"""Twisted bilayer builder (B23)."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QListWidget,
    QListWidgetItem,
    QSpinBox,
)

from lumacryst.builders.crystals import BuildError
from lumacryst.builders.moire import (
    LAYERS,
    build_moire,
    commensurate_angles,
    standard_layer,
)
from lumacryst.gui.builder_dialogs import _BuilderDialog, _spin


class MoireDialog(_BuilderDialog):
    """Pick a layer and a twist angle from the ones that actually fit (B23)."""

    def __init__(self, parent=None):
        super().__init__("Twisted Bilayer", parent)
        self.layer = QComboBox()
        for key, label in LAYERS.items():
            self.layer.addItem(label, key)
        self.layer.currentIndexChanged.connect(self.refill)
        self.angles = QListWidget()
        self.angles.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.angles.currentItemChanged.connect(lambda *_: self._update())
        self.max_atoms = QSpinBox()
        self.max_atoms.setRange(8, 20000)
        self.max_atoms.setValue(600)
        self.max_atoms.setSingleStep(100)
        self.max_atoms.valueChanged.connect(self.refill)
        self.spacing = _spin(1.0, 12.0, 3.35, 0.05, " Å")
        self.vacuum = _spin(0.0, 60.0, 15.0, 1.0, " Å")
        for widget in (self.spacing, self.vacuum):
            widget.valueChanged.connect(lambda *_: self._update())
        self.form.addRow("Layer", self.layer)
        self.form.addRow("Twist angle", self.angles)
        self.form.addRow("At most", self.max_atoms)
        self.form.addRow("Interlayer spacing", self.spacing)
        self.form.addRow("Vacuum", self.vacuum)
        self.refill()

    def refill(self) -> None:
        self.angles.clear()
        name = self.layer.currentData()
        try:
            layer = standard_layer(name)
        except BuildError as e:
            self._show(False, str(e))
            return
        per_layer = len(layer)
        limit = max(1, int(self.max_atoms.value()) // (2 * per_layer))
        found = commensurate_angles(layer.cell.array, max_index=8, max_cells=limit,
                                    max_angle=60.0, limit=40)  # fmt: skip
        for option in sorted(found, key=lambda c: c.angle):
            item = QListWidgetItem(f"{option.angle:8.4f}°   {option.atoms(per_layer)} atoms")
            item.setData(Qt.ItemDataRole.UserRole, option.angle)
            self.angles.addItem(item)
        if self.angles.count():
            self.angles.setCurrentRow(min(1, self.angles.count() - 1))
        self._update()

    def params(self) -> dict:
        item = self.angles.currentItem()
        return {
            "layer": self.layer.currentData(),
            "angle": float(item.data(Qt.ItemDataRole.UserRole)) if item else 0.0,
            "spacing": float(self.spacing.value()),
            "vacuum": float(self.vacuum.value()),
        }

    def _update(self) -> None:
        params = self.params()
        if not params["angle"]:
            self._show(False, "No commensurate angle fits in that many atoms.")
            return
        try:
            atoms, report = build_moire(
                standard_layer(params["layer"]),
                params["angle"],
                spacing=params["spacing"],
                vacuum=params["vacuum"],
            )
        except BuildError as e:
            self._show(False, str(e))
            return
        self._show(True, f"{atoms.get_chemical_formula()} · " + report.text.replace("\n", " · "))
