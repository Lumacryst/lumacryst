"""Builder dialogs: collect parameters, show a live preview line, return parameters.

The dialogs never build into the document themselves; the main window turns the
returned parameters into a new document or a pipeline step, so everything is
undoable and saveable.
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from lumacryst.builders.crystals import (
    CRYSTAL_LABELS,
    STANDARD_SURFACES,
    SURFACE_LABELS,
    BuildError,
    build_bulk,
    build_standard_surface,
    reference_lattice,
    slab_terminations,
)

OK_STYLE = "color:#2d3440"
ERR_STYLE = "color:#b35c00"


def _spin(lo, hi, value, step=1.0, suffix="", decimals=3) -> QDoubleSpinBox:
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(decimals)
    s.setSingleStep(step)
    s.setValue(value)
    s.setSuffix(suffix)
    return s


def _ispin(lo, hi, value) -> QSpinBox:
    s = QSpinBox()
    s.setRange(lo, hi)
    s.setValue(value)
    return s


class _BuilderDialog(QDialog):
    def __init__(self, title: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.form = QFormLayout()
        self.preview = QLabel()
        self.preview.setWordWrap(True)
        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addLayout(self.form)
        lay.addWidget(self.preview)
        lay.addWidget(self.buttons)

    def _show(self, ok: bool, text: str) -> None:
        self.preview.setText(f"<span style='{OK_STYLE if ok else ERR_STYLE}'>{text}</span>")
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(ok)


# ------------------------------------------------------------------------- bulk (B01)
class BulkDialog(_BuilderDialog):
    def __init__(self, parent=None):
        super().__init__("Bulk Crystal", parent)
        self.name = QLineEdit("Pt")
        self.name.setPlaceholderText("Element or formula, e.g. Pt, NaCl, SrTiO3")
        self.structure = QComboBox()
        self.structure.addItem("Reference structure of the element", None)
        for key, label in CRYSTAL_LABELS.items():
            self.structure.addItem(label, key)
        self.a = _spin(0.5, 50.0, 3.92, 0.01, " Å")
        self.c = _spin(0.5, 80.0, 4.28, 0.01, " Å")
        self.auto = QCheckBox("Use reference lattice constant")
        self.auto.setChecked(True)
        self.cubic = QCheckBox("Conventional cubic cell")
        self.form.addRow("Material", self.name)
        self.form.addRow("Structure", self.structure)
        self.form.addRow("", self.auto)
        self.form.addRow("a", self.a)
        self.form.addRow("c", self.c)
        self.form.addRow("", self.cubic)
        for w in (self.name.textChanged, self.structure.currentIndexChanged, self.a.valueChanged,
                  self.c.valueChanged, self.auto.toggled, self.cubic.toggled):  # fmt: skip
            w.connect(self._update)
        self._update()

    def params(self) -> dict:
        cs = self.structure.currentData()
        p = {
            "name": self.name.text().strip(),
            "crystalstructure": cs,
            "cubic": self.cubic.isChecked(),
        }
        if not self.auto.isChecked():
            p["a"] = round(self.a.value(), 6)
            if cs in ("hcp", "wurtzite"):
                p["c"] = round(self.c.value(), 6)
        return p

    def _update(self, *_):
        cs = self.structure.currentData()
        self.c.setEnabled(not self.auto.isChecked() and cs in ("hcp", "wurtzite"))
        self.a.setEnabled(not self.auto.isChecked())
        if self.auto.isChecked():
            _ref, a, c = reference_lattice(self.name.text().strip())
            if a:
                self.a.blockSignals(True)
                self.a.setValue(a)
                self.a.blockSignals(False)
            if c:
                self.c.blockSignals(True)
                self.c.setValue(c)
                self.c.blockSignals(False)
        try:
            atoms = build_bulk(**self.params())
        except BuildError as e:
            self._show(False, str(e))
            return
        a = atoms.cell.lengths()[0]
        self._show(True, f"{atoms.get_chemical_formula()} · {len(atoms)} atoms · |a| = {a:.3f} Å")


# ------------------------------------------------------------------------- standard surface (D02)
class SurfaceDialog(_BuilderDialog):
    def __init__(self, parent=None):
        super().__init__("Standard Surface", parent)
        self.surface = QComboBox()
        for key in STANDARD_SURFACES:
            self.surface.addItem(SURFACE_LABELS[key], key)
        self.symbol = QLineEdit("Pt")
        self.nx, self.ny, self.layers = _ispin(1, 30, 3), _ispin(1, 30, 3), _ispin(1, 40, 4)
        size = QWidget()
        row = QHBoxLayout(size)
        row.setContentsMargins(0, 0, 0, 0)
        for label, w in (("a", self.nx), ("b", self.ny), ("layers", self.layers)):
            row.addWidget(QLabel(label))
            row.addWidget(w)
        self.vacuum = _spin(0.0, 100.0, 15.0, 1.0, " Å", 2)
        self.orthogonal = QCheckBox("Orthogonal cell (when the facet allows it)")
        self.form.addRow("Facet", self.surface)
        self.form.addRow("Element", self.symbol)
        self.form.addRow("Size", size)
        self.form.addRow("Vacuum", self.vacuum)
        self.form.addRow("", self.orthogonal)
        for w in (self.surface.currentIndexChanged, self.symbol.textChanged, self.nx.valueChanged,
                  self.ny.valueChanged, self.layers.valueChanged, self.vacuum.valueChanged,
                  self.orthogonal.toggled):  # fmt: skip
            w.connect(self._update)
        self._update()

    def params(self) -> dict:
        return {
            "surface": self.surface.currentData(),
            "symbol": self.symbol.text().strip(),
            "size": (self.nx.value(), self.ny.value(), self.layers.value()),
            "vacuum": round(self.vacuum.value(), 4),
            "orthogonal": self.orthogonal.isChecked(),
        }

    def _update(self, *_):
        try:
            atoms = build_standard_surface(**self.params())
        except BuildError as e:
            self._show(False, str(e))
            return
        self._show(True, f"{atoms.get_chemical_formula()} · {len(atoms)} atoms")


# ------------------------------------------------------------------------- cleave (D01, D03)
class CleaveDialog(_BuilderDialog):
    def __init__(self, bulk_atoms, parent=None):
        super().__init__("Cleave Slab", parent)
        self.bulk = bulk_atoms
        self.h, self.k, self.l = _ispin(-9, 9, 1), _ispin(-9, 9, 1), _ispin(-9, 9, 1)
        miller = QWidget()
        row = QHBoxLayout(miller)
        row.setContentsMargins(0, 0, 0, 0)
        for w in (self.h, self.k, self.l):
            row.addWidget(w)
        self.thickness = _spin(2.0, 100.0, 10.0, 1.0, " Å", 2)
        self.vacuum = _spin(0.0, 100.0, 15.0, 1.0, " Å", 2)
        self.nx, self.ny = _ispin(1, 20, 1), _ispin(1, 20, 1)
        rep = QWidget()
        rrow = QHBoxLayout(rep)
        rrow.setContentsMargins(0, 0, 0, 0)
        for label, w in (("a", self.nx), ("b", self.ny)):
            rrow.addWidget(QLabel(label))
            rrow.addWidget(w)
        self.conventional = QCheckBox("Miller indices refer to the conventional cell")
        self.conventional.setChecked(True)
        self.terminations = QListWidget()
        self.terminations.setMinimumHeight(110)
        self.form.addRow("Miller (h k l)", miller)
        self.form.addRow("Min. thickness", self.thickness)
        self.form.addRow("Vacuum", self.vacuum)
        self.form.addRow("Repeat in plane", rep)
        self.form.addRow("", self.conventional)
        self.form.addRow("Termination", self.terminations)
        signals = (self.h.valueChanged, self.k.valueChanged, self.l.valueChanged,
                   self.thickness.valueChanged, self.vacuum.valueChanged,
                   self.conventional.toggled)  # fmt: skip
        for w in signals:
            w.connect(self._update)
        self.nx.valueChanged.connect(self._count)
        self.ny.valueChanged.connect(self._count)
        self.terminations.currentRowChanged.connect(self._count)
        self._terms = []
        self._update()

    def params(self) -> dict:
        return {
            "miller": (self.h.value(), self.k.value(), self.l.value()),
            "thickness": round(self.thickness.value(), 4),
            "vacuum": round(self.vacuum.value(), 4),
            "termination": max(self.terminations.currentRow(), 0),
            "repeat": (self.nx.value(), self.ny.value()),
            "conventional": self.conventional.isChecked(),
        }

    def _update(self, *_):
        p = self.params()
        self.terminations.clear()
        self._terms = []
        try:
            self._terms = slab_terminations(
                self.bulk, p["miller"], p["thickness"], p["vacuum"], p["conventional"]
            )
        except BuildError as e:
            self._show(False, str(e))
            return
        for term, _slab in self._terms:
            item = QListWidgetItem(term.label)
            if term.polar:
                item.setForeground(Qt.GlobalColor.darkYellow)
                item.setToolTip(
                    "Polar surface: the slab has a dipole. Consider a symmetric or "
                    "non-stoichiometric termination, or a dipole correction."
                )
            self.terminations.addItem(item)
        self.terminations.setCurrentRow(0)
        self._count()

    def _count(self, *_):
        if not self._terms:
            return
        k = max(self.terminations.currentRow(), 0)
        term = self._terms[k][0]
        n = term.n_atoms * self.nx.value() * self.ny.value()
        warn = " · <b>polar</b>" if term.polar else ""
        self._show(True, f"{len(self._terms)} termination(s) · selected: {n} atoms{warn}")
