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

from lumacryst.analysis.selection import SelectionError, data_names, evaluate, slab_layers
from lumacryst.gui import theme
from lumacryst.gui.periodic_table import element_row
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
            "substrate, 1 = top), cn (coordination), fixed, r (distance from the centre), "
            "structure (after Analyze → Identify: 'bcc', 'fcc', 'hcp', 'other' ...).<br>"
            "Operators: &lt; &lt;= == != and or not in + − × / %. Functions: abs sqrt min max "
            "round.<br>Examples: <code>element in ('O', 'H') and z &gt; 15</code> · "
            "<code>layer &lt;= 2</code> · <code>cn &lt; 9</code> · "
            "<code>structure == 'other' and element == 'Fe'</code>"
        )
        help_.setWordWrap(True)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                              | QDialogButtonBox.StandardButton.Cancel)  # fmt: skip
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        self.ok = bb.button(QDialogButtonBox.StandardButton.Ok)
        self.paint = QPushButton("Colour These…")
        self.paint.setToolTip("Draw the atoms that match in a colour of their own, over any "
                              "other colouring, with a name in the legend; kept as a rule "
                              "(View → Colour) that follows edits and frames")  # fmt: skip
        self.paint.clicked.connect(lambda: self.colour_matches())
        bb.addButton(self.paint, QDialogButtonBox.ButtonRole.ActionRole)
        self.veil = QPushButton("Fade These")
        self.veil.setToolTip("Draw the atoms that match as a veil, so that the others show "
                             "through them; how strong is under View → Colour")  # fmt: skip
        self.veil.clicked.connect(lambda: self.fade_matches())
        bb.addButton(self.veil, QDialogButtonBox.ButtonRole.ActionRole)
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
                self.mask = evaluate(self.expression.text(), s, data_names(self.main.data))
            except SelectionError as e:
                self.count.setText(theme.span(str(e), "error"))
            else:
                self.count.setText(f"<b>{int(self.mask.sum())}</b> of {len(s)} atoms match.")
        else:
            self.count.setText("")
        self.ok.setEnabled(self.mask is not None)
        self.paint.setEnabled(self.mask is not None)
        self.veil.setEnabled(self.mask is not None)

    def apply(self) -> bool:
        if self.mask is None:
            return False
        self.main.set_selection(np.flatnonzero(self.mask), self.mode.currentData())
        return True

    def fade_matches(self) -> bool:
        """Draw the atoms the expression names faded (E19)."""
        if self.mask is None:
            return False
        self.main.set_style(fade=self.expression.text().strip())
        self.count.setText(f"<b>{int(self.mask.sum())}</b> atoms are faded; change it under "
                           "View → Colour.")  # fmt: skip
        return True

    def colour_matches(self, colour: str | None = None, label: str | None = None) -> bool:
        """Add a colour rule for the expression (asks for the colour and the legend
        label unless they are given)."""
        if self.mask is None:
            return False
        expression = self.expression.text().strip()
        if colour is None:
            from PySide6.QtGui import QColor
            from PySide6.QtWidgets import QColorDialog, QInputDialog

            picked = QColorDialog.getColor(QColor("#ff7f0e"), self, "Colour of these atoms")
            if not picked.isValid():
                return False
            colour = picked.name()
            guess = _label_for(expression)
            label, ok = QInputDialog.getText(self, "Legend", "Name in the legend", text=guess)
            if not ok:
                return False
        rules = (*self.main.style_.colour_rules, (expression, colour, (label or "").strip()))
        self.main.set_style(colour_rules=rules)
        self.count.setText(f"<b>{int(self.mask.sum())}</b> atoms drawn in {colour}; the rule "
                           "is listed under View → Colour.")  # fmt: skip
        return True


def _label_for(expression: str) -> str:
    """A legend name for an expression: the element or structure it names, if one."""
    import re

    found = re.fullmatch(r"\s*(element|structure)\s*==\s*['\"]([^'\"]+)['\"]\s*", expression)
    return found.group(2) if found else expression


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
        form.addRow("Element", element_row(self.element, self, set(s.symbols)))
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


class GeometryDialog(QDialog):
    """Set the distance, angle or dihedral of the atoms picked, in the order picked
    (R29)."""

    def __init__(self, main, indices=None):
        from lumacryst.builders import geometry

        super().__init__(main)
        self.main = main
        self.setWindowTitle("Set Distance / Angle")
        order = [i for i in getattr(main, "_selection_order", []) if i in main.selection]
        self.indices = tuple(int(i) for i in (indices if indices is not None else order))
        self.atoms = main.data.structure.to_ase()
        bonds = main.data.bonds
        self.pairs = bonds.pairs if bonds is not None else None
        self.kind, self.current, self.problem = None, None, ""
        try:
            self.kind, self.current = geometry.measure(self.atoms, self.indices)
        except geometry.GeometryError as error:
            self.problem = str(error)
        symbols = self.atoms.get_chemical_symbols()
        names = " – ".join(f"{symbols[i]}{i + 1}" for i in self.indices if i < len(symbols))
        unit = geometry.UNITS.get(self.kind, "")
        self.what = QLabel(f"{(self.kind or 'geometry').capitalize()} {names}")
        self.now = QLabel("" if self.current is None else f"{self.current:.4f} {unit}")
        limits = {"distance": (0.05, 1000.0), "angle": (0.1, 180.0), "dihedral": (-360.0, 360.0)}
        low, high = limits.get(self.kind, (0.0, 1.0))
        self.value = _spin(low, high, self.current or low, 0.01 if self.kind == "distance" else 1.0,
                           f" {unit}", 4)  # fmt: skip
        self.move = QComboBox()
        self.move.addItem("The last atom with everything bonded to it", "fragment")
        self.move.addItem("The last atom alone", "atom")
        self.note = QLabel("")
        self.note.setWordWrap(True)
        form = QFormLayout()
        form.addRow(self.what)
        form.addRow("Now", self.now)
        form.addRow("Set to", self.value)
        form.addRow("Move", self.move)
        form.addRow(self.note)
        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(self.buttons)
        self.value.valueChanged.connect(lambda *_: self.check())
        self.move.currentIndexChanged.connect(lambda *_: self.check())
        self.check()

    def step(self):
        from lumacryst.pipeline.steps import SetGeometry

        return SetGeometry(self.indices, float(self.value.value()), self.move.currentData())

    def check(self) -> bool:
        """Say what will move, or why the value cannot be set."""
        from lumacryst.builders import geometry

        ok, text = False, self.problem
        if not self.problem:
            try:
                group = geometry.moving_group(len(self.atoms), self.pairs, self.indices,
                                              self.move.currentData())  # fmt: skip
                geometry.set_geometry(self.atoms, self.indices, self.value.value(),
                                      self.move.currentData(), self.pairs)  # fmt: skip
                ok = True
                text = (f"{len(group)} atom{'s' if len(group) != 1 else ''} will move; the "
                        "first atoms picked stay where they are.")  # fmt: skip
            except geometry.GeometryError as error:
                text = str(error)
        self.note.setText(text if ok else theme.span(text, "error"))
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(ok)
        return ok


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


# -------------------------------------------------------------------------- defects (B11)
class DefectDialog(QDialog):
    """Vacancy, substitution or interstitial, optionally in a supercell made first."""

    KINDS = (("Vacancy", "vacancy"), ("Substitution", "substitution"),
             ("Interstitial", "interstitial"))  # fmt: skip

    def __init__(self, main):
        from lumacryst.builders.defects import site_orbits, supercell_for, widths

        super().__init__(main)
        self.main = main
        self.setWindowTitle("Point Defects")
        self.resize(540, 520)
        s = main.data.structure
        self.orbits = site_orbits(s)
        self._interstitials = None
        self.kind = QComboBox()
        for label, key in self.KINDS:
            self.kind.addItem(label, key)
        self.element = QLineEdit()
        self.sites = QListWidget()
        self.all_equivalent = QCheckBox("Fill every equivalent site")
        self.all_equivalent.setToolTip("Interstitials only: put an atom on every site of this "
                                       "kind in the cell (made before any supercell)")  # fmt: skip
        from PySide6.QtWidgets import QSpinBox

        self.repeat = []
        for _ in range(3):
            b = QSpinBox()
            b.setRange(1, 20)
            self.repeat.append(b)
        self.min_size = _spin(0, 50, 10.0, 1.0)
        self.min_size.setDecimals(1)
        auto = QPushButton("Choose")
        auto.setToolTip("Smallest supercell this wide in every periodic direction")
        auto.clicked.connect(self.choose_supercell)
        rep_row = _vector_row(*self.repeat)
        size_row = _vector_row(QLabel("at least"), self.min_size, auto)
        self.note = QLabel()
        self.note.setWordWrap(True)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                              | QDialogButtonBox.StandardButton.Cancel)  # fmt: skip
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        self.ok = bb.button(QDialogButtonBox.StandardButton.Ok)
        form = QFormLayout()
        form.addRow("Defect", self.kind)
        form.addRow("New element", element_row(self.element, self, set(s.symbols)))
        form.addRow("Site", self.sites)
        form.addRow("", self.all_equivalent)
        form.addRow("Supercell", rep_row)
        form.addRow("", size_row)
        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(self.note)
        lay.addWidget(bb)

        w = widths(s.cell)
        self._narrow = bool(min(w[i] for i in range(3) if s.pbc[i]) < 10.0) if any(s.pbc) else False
        if self._narrow and not main.selection:
            for b, n in zip(self.repeat, supercell_for(s, 10.0), strict=True):
                b.setValue(n)
        self.kind.currentIndexChanged.connect(self._fill_sites)
        self.element.textChanged.connect(self._update)
        self.sites.currentRowChanged.connect(self._update)
        self.all_equivalent.toggled.connect(self._update)
        for b in self.repeat:
            b.valueChanged.connect(self._update)
        self._fill_sites()

    # -- choices
    def choose_supercell(self) -> None:
        from lumacryst.builders.defects import supercell_for

        reps = supercell_for(self.main.data.structure, self.min_size.value())
        for b, n in zip(self.repeat, reps, strict=True):
            b.setValue(n)

    def interstitials(self):
        if self._interstitials is None:
            from lumacryst.builders.defects import DefectError, interstitial_sites

            try:
                self._interstitials = interstitial_sites(self.main.data.structure)
            except DefectError as e:
                self._interstitials = e
        return self._interstitials

    def _fill_sites(self, *_):
        kind = self.kind.currentData()
        self.sites.blockSignals(True)
        self.sites.clear()
        self.all_equivalent.setVisible(kind == "interstitial")
        self.element.setEnabled(kind != "vacancy")
        if kind == "interstitial":
            found = self.interstitials()
            if isinstance(found, Exception):
                self.sites.addItem(QListWidgetItem(str(found)))
            for site in found if isinstance(found, list) else ():
                item = QListWidgetItem(f"{site.label}  ×{site.multiplicity}")
                item.setData(Qt.ItemDataRole.UserRole, site)
                self.sites.addItem(item)
            if not self.element.text().strip():
                self.element.setText("H")
        else:
            if self.main.selection:
                n = len(self.main.selection)
                item = QListWidgetItem(f"The selected atoms ({n})")
                item.setData(Qt.ItemDataRole.UserRole, tuple(sorted(self.main.selection)))
                self.sites.addItem(item)
            for orbit in self.orbits:
                item = QListWidgetItem(f"{orbit.label}  ×{len(orbit.atoms)} in the cell")
                item.setData(Qt.ItemDataRole.UserRole, orbit)
                self.sites.addItem(item)
        self.sites.blockSignals(False)
        if self.sites.count():
            self.sites.setCurrentRow(0)
        self._update()

    # -- result
    def steps(self) -> list:
        """The supercell (if any) and the defect, as pipeline steps."""
        from lumacryst.builders.defects import SiteOrbit, equivalent_positions
        from lumacryst.pipeline.steps import PointDefect, Supercell

        kind = self.kind.currentData()
        item = self.sites.currentItem()
        choice = item.data(Qt.ItemDataRole.UserRole) if item else None
        if choice is None:
            raise ValueError("choose a site")
        el = self.element.text().strip()
        out = []
        repeat = tuple(b.value() for b in self.repeat)
        if kind == "interstitial":
            if self.all_equivalent.isChecked():
                pos = tuple(tuple(p) for p in equivalent_positions(self.main.data.structure,
                                                                    choice))  # fmt: skip
                defect = PointDefect(kind, (), el, pos, choice.kind)
                return [defect] + ([Supercell(repeat)] if repeat != (1, 1, 1) else [])
            defect = PointDefect(kind, (), el, (choice.position,), choice.kind)
        elif isinstance(choice, SiteOrbit):
            defect = PointDefect(kind, (choice.representative,), el, (), choice.label)
        else:
            defect = PointDefect(kind, choice, el, (), "selected atoms")
        if repeat != (1, 1, 1):
            out.append(Supercell(repeat))
        out.append(defect)
        return out

    def _update(self, *_):
        data = self.main.data
        n0 = len(data.structure)
        try:
            steps = self.steps()
            for st in steps:
                data = st.apply(data)
        except Exception as e:  # StepError, ValueError: shown, OK disabled
            self.ok.setEnabled(False)
            self.note.setText(theme.span(str(e), "error"))
            return
        from lumacryst.builders.defects import widths

        s = data.structure
        w = [widths(s.cell)[i] for i in range(3) if s.pbc[i]] if s.has_cell else []
        size = f"; the cell is {min(w):.1f} Å across at its narrowest" if w else ""
        warn = ""
        if w and min(w) < 8.0:
            warn = "<br>" + theme.span("The defect is close to its periodic images; consider a "
                                       "larger supercell.", "warn")  # fmt: skip
        self.ok.setEnabled(True)
        self.note.setText(" → ".join(st.describe() for st in steps)
                          + f"<br>{n0} → {len(s)} atoms{size}.{warn}")  # fmt: skip
