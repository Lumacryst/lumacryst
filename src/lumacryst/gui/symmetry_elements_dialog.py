"""Symmetry Elements (C04): choose which elements to draw, with what each colour means."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QIcon, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from lumacryst.analysis.symmetry_elements import KINDS, SymmetryElementError, counts, elements
from lumacryst.gui import theme
from lumacryst.visual.symmetry import LEGEND

#: Shown when the window opens on a structure with nothing chosen yet.
DEFAULT = ("2", "3", "4", "6", "mirror", "inversion")


def _swatch(rgba) -> QIcon:
    pix = QPixmap(14, 14)
    pix.fill(QColor.fromRgbF(*rgba[:3], 1.0))
    return QIcon(pix)


class SymmetryElementsWindow(QWidget):
    def __init__(self, main=None):
        super().__init__(main, Qt.WindowType.Window)
        self.main = main
        self.setWindowTitle("Symmetry Elements")
        self.resize(420, 440)
        self.boxes: dict[str, QCheckBox] = {}
        self.found = None
        self.tol = QDoubleSpinBox()
        self.tol.setDecimals(4)
        self.tol.setRange(1e-5, 0.5)
        self.tol.setSingleStep(0.001)
        self.tol.setValue(1e-3)
        self.tol.setSuffix(" Å")
        self.tol.valueChanged.connect(lambda _v: self.refresh())
        self.space_group = QLabel("")
        form = QFormLayout()
        form.addRow("Tolerance", self.tol)
        form.addRow("Space group", self.space_group)
        lay = QVBoxLayout(self)
        lay.addLayout(form)
        for key, label in KINDS.items():
            box = QCheckBox(label)
            box.setIcon(_swatch(LEGEND[key]))
            box.toggled.connect(lambda _on: self.apply())
            self.boxes[key] = box
            lay.addWidget(box)
        row = QHBoxLayout()
        for text, keys in (("Axes", ("2", "3", "4", "6")), ("All", tuple(KINDS)), ("None", ())):
            b = QPushButton(text)
            b.clicked.connect(lambda _=False, k=keys: self.choose(k))
            row.addWidget(b)
        lay.addLayout(row)
        note = QLabel(
            theme.span(
                "Screw axes are dashed in the colour of their order; elements are drawn where "
                "they meet one unit cell. Each is found from spglib's operations, so loosen the "
                "tolerance for a structure that is only nearly symmetric."
            )
        )
        note.setWordWrap(True)
        lay.addWidget(note)
        lay.addStretch(1)

    def set_data(self, data) -> None:
        current = tuple(self.main.style_.symmetry_kinds) if self.main is not None else ()
        self.refresh(data)
        self.choose(current or DEFAULT)

    def refresh(self, data=None) -> None:
        data = data if data is not None else (self.main.data if self.main else None)
        s = data.structure if data is not None else None
        self.found = None
        try:
            if s is None:
                raise SymmetryElementError("open a crystal first")
            found = elements(s, symprec=self.tol.value())
            n = counts(found, s.cell)
        except SymmetryElementError as e:
            self.space_group.setText(str(e))
            for box in self.boxes.values():
                box.setEnabled(False)
            return
        from lumacryst.analysis.symmetry import spacegroup_label

        self.found = found
        self.space_group.setText(spacegroup_label(s, symprec=self.tol.value()) or "—")
        for key, box in self.boxes.items():
            box.setText(f"{KINDS[key]} ({n[key]})")
            box.setEnabled(n[key] > 0)
        if self.main is not None and self.main.style_.symmetry_kinds:
            self.apply()

    def choose(self, keys) -> None:
        for key, box in self.boxes.items():
            box.blockSignals(True)
            box.setChecked(key in keys and box.isEnabled())
            box.blockSignals(False)
        self.apply()

    def chosen(self) -> tuple[str, ...]:
        return tuple(k for k, b in self.boxes.items() if b.isChecked() and b.isEnabled())

    def apply(self) -> None:
        if self.main is not None:
            self.main.set_style(symmetry_kinds=self.chosen(), symmetry_tol=self.tol.value())
