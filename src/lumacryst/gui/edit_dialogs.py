"""Editing and selection dialogs (B05, B28, E11). Edits become undoable steps through
the main window; selections are view state."""

from __future__ import annotations

import numpy as np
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
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from lumacryst.analysis.selection import SelectionError, evaluate, slab_layers
from lumacryst.pipeline.steps import AddAtoms, TransformAtoms, mirror_matrix, rotation_matrix

SELECT_MODES = (("Replace the selection", "replace"), ("Add to the selection", "add"),
                ("Keep only within the selection", "intersect"),
                ("Remove from the selection", "remove"))  # fmt: skip


def _spin(lo, hi, value=0.0, step=0.1, suffix=" Å", decimals=4) -> QDoubleSpinBox:
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(decimals)
    s.setSingleStep(step)
    s.setValue(value)
    s.setSuffix(suffix)
    return s


def _vector_row(*boxes) -> QWidget:
    w = QWidget()
    lay = QHBoxLayout(w)
    lay.setContentsMargins(0, 0, 0, 0)
    for b in boxes:
        lay.addWidget(b)
    return w


# --------------------------------------------------------------------------- selection
class SelectExpressionDialog(QDialog):
    def __init__(self, main):
        super().__init__(main)
        self.main = main
        self.setWindowTitle("Select by Expression")
        self.resize(520, 300)
        self.expression = QLineEdit()
        self.expression.setPlaceholderText("z > 12 and element == 'O'")
        self.expression.textChanged.connect(self._preview)
        self.mode = QComboBox()
        for text, mode in SELECT_MODES:
            self.mode.addItem(text, mode)
        self.count = QLabel()
        self.count.setWordWrap(True)
        help_ = QLabel(
            "Names: x y z (Å), a b c (fractional), element, Z, index (from 1), layer (slab "
            "substrate, 1 = top), cn (coordination), fixed, r (distance from the centre).<br>"
            "Operators: &lt; &lt;= == != and or not in + − × / %. Functions: abs sqrt min max "
            "round.<br>Examples: <code>element in ('O', 'H') and z &gt; 15</code> · "
            "<code>layer &lt;= 2</code> · <code>cn &lt; 9</code>"
        )
        help_.setWordWrap(True)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                              | QDialogButtonBox.StandardButton.Cancel)  # fmt: skip
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        self.ok = bb.button(QDialogButtonBox.StandardButton.Ok)
        form = QFormLayout()
        form.addRow("Expression", self.expression)
        form.addRow("", self.mode)
        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(self.count)
        lay.addWidget(help_)
        lay.addWidget(bb)
        self.mask = None
        self._preview()

    def _preview(self) -> None:
        self.mask = None
        s = self.main.data.structure if self.main.data is not None else None
        if s is None:
            self.count.setText("Open a structure first.")
        elif self.expression.text().strip():
            try:
                self.mask = evaluate(self.expression.text(), s)
            except SelectionError as e:
                self.count.setText(f"<span style='color:#b35c00'>{e}</span>")
            else:
                self.count.setText(f"<b>{int(self.mask.sum())}</b> of {len(s)} atoms match.")
        else:
            self.count.setText("")
        self.ok.setEnabled(self.mask is not None)

    def apply(self) -> bool:
        if self.mask is None:
            return False
        self.main.set_selection(np.flatnonzero(self.mask), self.mode.currentData())
        return True


class LayerDialog(QDialog):
    """Pick slab layers (counted from the top) to select."""

    def __init__(self, main):
        super().__init__(main)
        self.main = main
        self.setWindowTitle("Select by Layer")
        self.resize(360, 360)
        s = main.data.structure
        self.layers = slab_layers(s)
        n = self.layers[~np.isnan(self.layers)]
        height = s.positions @ _normal(s)
        self.list = QListWidget()
        for k in range(1, int(n.max()) + 1 if len(n) else 1):
            idx = np.flatnonzero(self.layers == k)
            names = sorted(set(np.array(s.symbols)[idx]))
            item = QListWidgetItem(f"Layer {k}{' (top)' if k == 1 else ''}: {len(idx)} "
                                   f"{', '.join(names)} at {height[idx].mean():.2f} Å")  # fmt: skip
            item.setCheckState(Qt.CheckState.Unchecked)
            self.list.addItem(item)
        ads = int(np.isnan(self.layers).sum())
        self.adsorbates = QCheckBox(f"Adsorbates ({ads} atoms)")
        self.adsorbates.setEnabled(ads > 0)
        self.mode = QComboBox()
        for text, mode in SELECT_MODES:
            self.mode.addItem(text, mode)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                              | QDialogButtonBox.StandardButton.Cancel)  # fmt: skip
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addWidget(self.list, 1)
        lay.addWidget(self.adsorbates)
        lay.addWidget(self.mode)
        lay.addWidget(bb)

    def set_checked(self, layers, adsorbates: bool = False) -> None:
        for k in range(self.list.count()):
            self.list.item(k).setCheckState(Qt.CheckState.Checked if k + 1 in layers
                                            else Qt.CheckState.Unchecked)  # fmt: skip
        self.adsorbates.setChecked(adsorbates)

    def indices(self) -> np.ndarray:
        chosen = [k + 1 for k in range(self.list.count())
                  if self.list.item(k).checkState() == Qt.CheckState.Checked]  # fmt: skip
        mask = np.isin(self.layers, chosen)
        if self.adsorbates.isChecked():
            mask |= np.isnan(self.layers)
        return np.flatnonzero(mask)

    def apply(self) -> bool:
        self.main.set_selection(self.indices(), self.mode.currentData())
        return True


def _normal(s) -> np.ndarray:
    if not s.has_cell:
        return np.array([0.0, 0.0, 1.0])
    n = np.cross(s.cell[0], s.cell[1])
    n /= np.linalg.norm(n)
    return n if n @ s.cell[2] > 0 else -n


# --------------------------------------------------------------------------- editing
class AddAtomDialog(QDialog):
    def __init__(self, main):
        super().__init__(main)
        self.main = main
        self.setWindowTitle("Add Atom")
        s = main.data.structure
        self.element = QLineEdit("H")
        self.x, self.y, self.z = (_spin(-1000, 1000) for _ in range(3))
        self.fractional = QCheckBox("Fractional coordinates")
        self.fractional.setEnabled(s.has_cell)
        self.fractional.toggled.connect(self._units)
        self.at_selection = QPushButton("Centre of the Selected Atoms")
        self.at_selection.setEnabled(bool(main.selection))
        self.at_selection.clicked.connect(self.use_selection)
        self.lift = _spin(-20, 20, 0.0)
        self.lift.setToolTip("Move the new atom along the surface normal (c for crystals)")
        self.note = QLabel()
        self.note.setWordWrap(True)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                              | QDialogButtonBox.StandardButton.Cancel)  # fmt: skip
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        form = QFormLayout()
        form.addRow("Element", self.element)
        form.addRow("Position", _vector_row(self.x, self.y, self.z))
        form.addRow("", self.fractional)
        form.addRow("", self.at_selection)
        form.addRow("Then raise by", self.lift)
        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(self.note)
        lay.addWidget(bb)
        if main.selection:
            self.use_selection()

    def _units(self, frac: bool) -> None:
        for b in (self.x, self.y, self.z):
            b.setSuffix("" if frac else " Å")
            b.setSingleStep(0.01 if frac else 0.1)

    def use_selection(self) -> None:
        """The centroid of the selected atoms (minimum images), e.g. a hollow site."""
        from lumacryst.analysis.geometry import chain

        s = self.main.data.structure
        order = sorted(self.main.selection)
        centre = chain(s, order).mean(axis=0)
        self.fractional.setChecked(False)
        for b, v in zip((self.x, self.y, self.z), centre, strict=True):
            b.setValue(float(v))
        self.note.setText(f"At the centre of {len(order)} selected atom(s).")

    def step(self) -> AddAtoms:
        s = self.main.data.structure
        p = np.array([self.x.value(), self.y.value(), self.z.value()])
        frac = self.fractional.isChecked()
        if self.lift.value():
            cart = p @ s.cell if frac else p
            cart = cart + self.lift.value() * _normal(s)
            p, frac = cart, False
        return AddAtoms((self.element.text().strip(),), (tuple(p),), frac)


class TransformDialog(QDialog):
    """Move, rotate or mirror the selected atoms."""

    def __init__(self, main):
        super().__init__(main)
        self.main = main
        self.setWindowTitle("Move / Rotate / Mirror")
        s = main.data.structure
        self.indices = sorted(main.selection)
        self.tabs = QTabWidget()
        # move
        self.dx, self.dy, self.dz = (_spin(-1000, 1000) for _ in range(3))
        self.move_frac = QCheckBox("In fractions of a, b, c")
        self.move_frac.setEnabled(s.has_cell)
        move = QWidget()
        f = QFormLayout(move)
        f.addRow("Shift", _vector_row(self.dx, self.dy, self.dz))
        f.addRow("", self.move_frac)
        self.tabs.addTab(move, "Move")
        # rotate
        self.axis = QComboBox()
        for label in ("x", "y", "z", "a", "b", "c", "custom"):
            self.axis.addItem(label, label)
        self.axis.setCurrentIndex(2)
        self.ux, self.uy, self.uz = (_spin(-100, 100, 0.0, 0.1, "") for _ in range(3))
        self.uz.setValue(1.0)
        self.angle = _spin(-360, 360, 90.0, 5.0, "°", 3)
        self.centre = QComboBox()
        for label, key in (("Centre of the selection", "selection"),
                           ("Centre of the cell", "cell"), ("Origin", "origin")):  # fmt: skip
            self.centre.addItem(label, key)
        rot = QWidget()
        f = QFormLayout(rot)
        f.addRow("Axis", self.axis)
        f.addRow("Custom axis", _vector_row(self.ux, self.uy, self.uz))
        f.addRow("Angle", self.angle)
        f.addRow("About", self.centre)
        self.tabs.addTab(rot, "Rotate")
        # mirror
        self.plane = QComboBox()
        for label, key in (("Plane ⟂ x", "x"), ("Plane ⟂ y", "y"), ("Plane ⟂ z", "z"),
                           ("Plane ⟂ c (slab normal)", "normal")):  # fmt: skip
            self.plane.addItem(label, key)
        self.mirror_centre = QComboBox()
        for label, key in (("Through the centre of the selection", "selection"),
                           ("Through the centre of the cell", "cell"),
                           ("Through the origin", "origin")):  # fmt: skip
            self.mirror_centre.addItem(label, key)
        mir = QWidget()
        f = QFormLayout(mir)
        f.addRow("Mirror plane", self.plane)
        f.addRow("", self.mirror_centre)
        self.tabs.addTab(mir, "Mirror")
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                              | QDialogButtonBox.StandardButton.Cancel)  # fmt: skip
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel(f"{len(self.indices)} selected atom(s)"))
        lay.addWidget(self.tabs)
        lay.addWidget(bb)

    def _centre(self, key: str) -> np.ndarray:
        from lumacryst.analysis.geometry import chain

        s = self.main.data.structure
        if key == "selection":
            return chain(s, self.indices).mean(axis=0)
        if key == "cell" and s.has_cell:
            return s.cell.sum(axis=0) / 2
        return np.zeros(3)

    def step(self) -> TransformAtoms:
        s = self.main.data.structure
        tab = self.tabs.tabText(self.tabs.currentIndex())
        if tab == "Move":
            d = np.array([self.dx.value(), self.dy.value(), self.dz.value()])
            if self.move_frac.isChecked():
                d = d @ s.cell
            return TransformAtoms(tuple(self.indices), shift=tuple(d), label="Move")
        if tab == "Rotate":
            key = self.axis.currentData()
            axes = {"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1)}
            if key in axes:
                axis = np.array(axes[key], float)
            elif key in ("a", "b", "c") and s.has_cell:
                axis = s.cell["abc".index(key)]
            else:
                axis = np.array([self.ux.value(), self.uy.value(), self.uz.value()])
            r = rotation_matrix(axis, self.angle.value())
            return TransformAtoms(tuple(self.indices), tuple(r.ravel()),
                                  tuple(self._centre(self.centre.currentData())),
                                  label=f"Rotate {self.angle.value():g}° about {key}")  # fmt: skip
        key = self.plane.currentData()
        normal = _normal(s) if key == "normal" else np.eye(3)["xyz".index(key)]
        m = mirror_matrix(normal)
        return TransformAtoms(tuple(self.indices), tuple(m.ravel()),
                              tuple(self._centre(self.mirror_centre.currentData())),
                              label="Mirror")  # fmt: skip
