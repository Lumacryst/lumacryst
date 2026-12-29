"""Builder dialogs: collect parameters, show a live preview line, return parameters.

The dialogs never build into the document themselves; the main window turns the
returned parameters into a new document or a pipeline step, so everything is
undoable and saveable.
"""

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
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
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
    place_slab,
    reference_lattice,
    set_slab_vacuum,
    slab_terminations,
)
from lumacryst.gui import theme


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


def _as_ase(atoms):
    """An ``ase.Atoms``, from either an ASE or a pymatgen structure."""
    if atoms is None or hasattr(atoms, "get_positions"):
        return atoms
    try:
        from pymatgen.io.ase import AseAtomsAdaptor

        return AseAtomsAdaptor.get_atoms(atoms)
    except Exception:
        return None


#: Size of the picture shown beside a builder's settings.
PICTURE_SIZE = (340, 280)
#: How long to wait after the last change before drawing the picture (ms).
PICTURE_DELAY = 180
#: Structures larger than this are not drawn in the preview (it would be slow and
#: the picture would be a blur anyway).
PICTURE_MAX_ATOMS = 4000


class _BuilderDialog(QDialog):
    """Settings on the left, a short summary underneath, and — when ``picture`` is on —
    a drawing of what will be built on the right, so a choice can be seen before OK."""

    def __init__(self, title: str, parent=None, picture: bool = False):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.main = parent
        self.form = QFormLayout()
        self.preview = QLabel()
        self.preview.setWordWrap(True)
        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        self.picture: QLabel | None = None
        self._pending = None
        self._timer = None
        #: The last picture drawn, as pixels (handy for tests and for saving it).
        self.last_image = None
        left = QVBoxLayout()
        left.addLayout(self.form)
        left.addWidget(self.preview)
        left.addStretch(1)
        lay = QVBoxLayout(self)
        if picture:
            from PySide6.QtCore import QTimer

            self.picture = QLabel()
            self.picture.setFixedSize(*PICTURE_SIZE)
            self.picture.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.picture.setFrameShape(QFrame.Shape.StyledPanel)
            self.picture.setText(theme.span("Preview"))
            self._timer = QTimer(self)
            self._timer.setSingleShot(True)
            self._timer.setInterval(PICTURE_DELAY)
            self._timer.timeout.connect(self._draw_picture)
            body = QHBoxLayout()
            body.addLayout(left, 3)
            body.addWidget(self.picture, 2)
            lay.addLayout(body)
        else:
            lay.addLayout(left)
        lay.addWidget(self.buttons)

    def _show(self, ok: bool, text: str) -> None:
        self.preview.setText(text if ok else theme.span(text, "error"))
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(ok)

    # ----------------------------------------------------------------- the picture
    def show_structure(self, atoms, now: bool = False) -> None:
        """Draw ``atoms`` in the picture panel, a moment after the last change.

        ``atoms`` may be an ``ase.Atoms`` or a pymatgen structure (what the slab
        generator hands back), so builders can pass whatever they already have.
        """
        if self.picture is None:
            return
        self._pending = _as_ase(atoms)
        if now or self._timer is None:
            self._draw_picture()
        else:
            self._timer.start()

    def _draw_picture(self) -> bool:
        if self.picture is None:
            return False
        image = draw_structure(self.picture, self._pending, self.main)
        if image is None:
            return False
        self.last_image = image
        return True


def draw_structure(label, atoms, main=None):
    """Draw ``atoms`` (ASE or pymatgen) on a ``QLabel`` of ``PICTURE_SIZE``.

    Returns the picture as pixels, or None with the reason written on the label.
    Shared by the builders' previews and by Find a Structure."""
    atoms = _as_ase(atoms) if atoms is not None else None
    if atoms is None or len(atoms) == 0:
        label.setText(theme.span("Nothing to draw"))
        return None
    if len(atoms) > PICTURE_MAX_ATOMS:
        label.setText(theme.span(f"{len(atoms)} atoms: too many to preview"))
        return None
    from PySide6.QtGui import QImage, QPixmap

    from lumacryst.core.data import DataCollection, Structure
    from lumacryst.visual.build import Style, build_scene
    from lumacryst.visual.build import style_for_new_structure as fresh

    style = fresh(main.style_) if hasattr(main, "style_") else Style()
    try:
        from lumacryst.analysis.bonding import detect_bonds
        from lumacryst.render.realtime.view import render_image

        structure = Structure.from_ase(atoms)
        data = DataCollection(structure=structure, bonds=detect_bonds(structure))
        image = render_image(build_scene(data, style), size=PICTURE_SIZE)
    except Exception as e:
        label.setText(theme.span(f"Cannot draw this yet: {e}", "error"))
        return None
    h, w = image.shape[:2]
    qimage = QImage(bytes(image), w, h, 4 * w, QImage.Format.Format_RGBA8888)
    label.setPixmap(QPixmap.fromImage(qimage))
    return image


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
        text = f"{atoms.get_chemical_formula()} · {len(atoms)} atoms · |a| = {a:.3f} Å"
        note = atoms.info.get("magnetism_note")
        self._show(True, f"{text}<br>{note}" if note else text)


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
        self.position = _position_box()
        self.form.addRow("Vacuum", self.vacuum)
        self.form.addRow("Slab position", self.position)
        self.form.addRow("", self.orthogonal)
        for w in (self.surface.currentIndexChanged, self.symbol.textChanged, self.nx.valueChanged,
                  self.ny.valueChanged, self.layers.valueChanged, self.vacuum.valueChanged,
                  self.orthogonal.toggled, self.position.currentIndexChanged):  # fmt: skip
            w.connect(self._update)
        self._update()

    def params(self) -> dict:
        return {
            "surface": self.surface.currentData(),
            "symbol": self.symbol.text().strip(),
            "size": (self.nx.value(), self.ny.value(), self.layers.value()),
            "vacuum": round(self.vacuum.value(), 4),
            "orthogonal": self.orthogonal.isChecked(),
            # Only written when it is not the default, so a centred surface is saved
            # exactly as it was before the option existed.
            **({"position": "bottom"} if self.position.currentData() == "bottom" else {}),
        }

    def _update(self, *_):
        try:
            atoms = build_standard_surface(**self.params())
        except BuildError as e:
            self._show(False, str(e))
            return
        self._show(True, f"{atoms.get_chemical_formula()} · {len(atoms)} atoms")


def _position_box() -> QComboBox:
    """Where the slab sits in its cell (D01)."""
    box = QComboBox()
    box.addItem("Centred, vacuum on both sides", "centre")
    box.addItem("At the bottom, vacuum on top", "bottom")
    box.setToolTip(
        "The cell and the amount of vacuum are the same either way. At the bottom, "
        "the lowest layer sits at height 0, as many DFT set-ups expect."
    )
    return box


# ------------------------------------------------------------------------- cleave (D01, D03)
class CleaveDialog(_BuilderDialog):
    def __init__(self, bulk_atoms, parent=None):
        super().__init__("Cleave Slab", parent, picture=True)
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
        self.position = _position_box()
        self.form.addRow("Vacuum", self.vacuum)
        self.form.addRow("Slab position", self.position)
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
        self.position.currentIndexChanged.connect(self._count)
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
            "position": self.position.currentData(),
            "exact_vacuum": True,  # the vacuum typed is the vacuum made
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
            self.show_structure(None)
            return
        k = max(self.terminations.currentRow(), 0)
        term, slab = self._terms[k]
        n = term.n_atoms * self.nx.value() * self.ny.value()
        warn = " · <b>polar</b>" if term.polar else ""
        self._show(True, f"{len(self._terms)} termination(s) · selected: {n} atoms{warn}")
        # the picture shows one cell of the chosen termination: the repeats do not
        # change where the surface is cut, and one cell draws quickly
        from pymatgen.io.ase import AseAtomsAdaptor

        shown = AseAtomsAdaptor.get_atoms(slab)  # as cleave() will make it
        if self.vacuum.value() > 0:
            shown = set_slab_vacuum(shown, self.vacuum.value())
        self.show_structure(place_slab(shown, self.position.currentData()))


# ------------------------------------------------------------------------- nanoparticles (B07)
class NanoparticleDialog(_BuilderDialog):
    def __init__(self, parent=None):
        from PySide6.QtWidgets import QStackedWidget

        from lumacryst.builders.nanoparticles import SHAPE_LABELS

        super().__init__("Nanoparticle", parent)
        self.symbol = QLineEdit("Pt")
        self.shape = QComboBox()
        for key, label in SHAPE_LABELS.items():
            self.shape.addItem(label, key)
        self.auto = QCheckBox("Use reference lattice constant")
        self.auto.setChecked(True)
        self.a = _spin(1.0, 20.0, 3.92, 0.01, " Å")
        self.vacuum = _spin(0.0, 50.0, 10.0, 0.5, " Å")
        self.shells = _ispin(1, 20, 3)
        self.p, self.q, self.r = _ispin(1, 20, 3), _ispin(1, 20, 2), _ispin(0, 20, 0)
        self.length, self.cutoff = _ispin(2, 40, 5), _ispin(0, 19, 2)
        self.size = _ispin(10, 100000, 147)
        self.e100 = _spin(0.01, 10.0, 1.0, 0.05, " (100)")
        self.e111 = _spin(0.01, 10.0, 0.85, 0.05, " (111)")
        self.e110 = _spin(0.0, 10.0, 0.0, 0.05, " (110)")
        self.e110.setSpecialValueText("(110) not included")
        self.radius = _spin(1.0, 50.0, 6.0, 0.5, " Å")
        self.pages = QStackedWidget()
        for rows in ((("Shells", self.shells),),
                     (("p (along the 5-fold axis)", self.p), ("q", self.q),
                      ("r (Marks re-entrance)", self.r)),
                     (("Atoms per edge", self.length), ("Corner cutoff", self.cutoff)),
                     (("About this many atoms", self.size), ("Surface energies", self.e100),
                      ("", self.e111), ("", self.e110)),
                     (("Radius", self.radius),)):  # fmt: skip
            page = QWidget()
            f = QFormLayout(page)
            f.setContentsMargins(0, 0, 0, 0)
            for label, w in rows:
                f.addRow(label, w)
            self.pages.addWidget(page)
        from lumacryst.gui.periodic_table import element_row

        self.form.addRow("Element", element_row(self.symbol, self))
        self.form.addRow("Shape", self.shape)
        self.form.addRow(self.pages)
        self.form.addRow("", self.auto)
        self.form.addRow("a", self.a)
        self.form.addRow("Vacuum", self.vacuum)
        widgets = (self.shells, self.p, self.q, self.r, self.length, self.cutoff, self.size,
                   self.e100, self.e111, self.e110, self.radius, self.a, self.vacuum)  # fmt: skip
        for w in widgets:
            w.valueChanged.connect(self._update)
        self.symbol.textChanged.connect(self._update)
        self.shape.currentIndexChanged.connect(self._update)
        self.auto.toggled.connect(self._update)
        self._update()

    def params(self) -> dict:
        shape = self.shape.currentData()
        p = {"shape": shape, "symbol": self.symbol.text().strip(),
             "vacuum": round(self.vacuum.value(), 3)}  # fmt: skip
        if not self.auto.isChecked():
            p["a"] = round(self.a.value(), 6)
        if shape == "icosahedron":
            p["shells"] = self.shells.value()
        elif shape == "decahedron":
            p.update(p=self.p.value(), q=self.q.value(), r=self.r.value())
        elif shape == "octahedron":
            p.update(length=self.length.value(), cutoff=self.cutoff.value())
        elif shape == "wulff":
            surfaces, energies = [[1, 0, 0], [1, 1, 1]], [self.e100.value(), self.e111.value()]
            if self.e110.value() > 0:
                surfaces.append([1, 1, 0])
                energies.append(self.e110.value())
            p.update(size=self.size.value(), surfaces=surfaces, energies=energies)
        else:
            p["radius"] = round(self.radius.value(), 3)
        return p

    def _update(self, *_):
        from lumacryst.builders.nanoparticles import build_nanoparticle

        self.pages.setCurrentIndex(self.shape.currentIndex())
        self.a.setEnabled(not self.auto.isChecked())
        if self.auto.isChecked():
            _ref, a, _c = reference_lattice(self.symbol.text().strip())
            if a:
                self.a.blockSignals(True)
                self.a.setValue(a)
                self.a.blockSignals(False)
        try:
            atoms = build_nanoparticle(**self.params())
        except BuildError as e:
            self._show(False, str(e))
            return
        size = np.ptp(atoms.positions, axis=0).max()
        self._show(True, f"{atoms.get_chemical_formula()} · {len(atoms)} atoms · "
                         f"diameter {size:.1f} Å")  # fmt: skip


# ------------------------------------------------------------------------ space group (B02)
class SpaceGroupDialog(_BuilderDialog):
    """Space group, lattice parameters and one row per Wyckoff position."""

    def __init__(self, parent=None):
        from PySide6.QtWidgets import QHeaderView, QPushButton, QTableWidget

        from lumacryst.builders.spacegroup import EXAMPLES

        super().__init__("Crystal from Space Group", parent)
        self.example = QComboBox()
        self.example.addItem("Choose an example…", "")
        for ex in EXAMPLES:
            self.example.addItem(ex.name, ex.name)
        self.number = _ispin(1, 230, 225)
        self.symbol = QLabel()
        self.setting = QComboBox()
        self.system = QLabel()
        self.cell = [_spin(0.5, 100.0, 5.0, 0.01, " Å", 4) for _ in range(3)]
        self.cell += [_spin(1.0, 179.0, 90.0, 0.5, "°", 3) for _ in range(3)]
        sg_row = QWidget()
        h = QHBoxLayout(sg_row)
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(self.number)
        h.addWidget(self.symbol, 1)
        h.addWidget(self.setting)
        lengths, angles = QWidget(), QWidget()
        for row, boxes, names in ((lengths, self.cell[:3], "abc"), (angles, self.cell[3:], "αβγ")):
            h = QHBoxLayout(row)
            h.setContentsMargins(0, 0, 0, 0)
            for name, box in zip(names, boxes, strict=True):
                h.addWidget(QLabel(name))
                h.addWidget(box, 1)
        self.sites = QTableWidget(0, 5)
        self.sites.setHorizontalHeaderLabels(["Element", "x", "y", "z", "Multiplicity"])
        self.sites.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.sites.verticalHeader().setVisible(False)
        self.sites.setMinimumHeight(170)
        add, remove = QPushButton("Add Site"), QPushButton("Remove Site")
        buttons = QWidget()
        h = QHBoxLayout(buttons)
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(add)
        h.addWidget(remove)
        h.addStretch(1)
        hint = QLabel("One row per Wyckoff position (one atom of each orbit); fractions such "
                      "as 1/3 are fine.")  # fmt: skip
        hint.setWordWrap(True)
        self.form.addRow("Example", self.example)
        self.form.addRow("Space group", sg_row)
        self.form.addRow("Crystal system", self.system)
        self.form.addRow("Lengths", lengths)
        self.form.addRow("Angles", angles)
        self.form.addRow(hint)
        self.form.addRow(self.sites)
        self.form.addRow(buttons)
        self.resize(560, 560)

        self.example.currentIndexChanged.connect(self._load_example)
        self.number.valueChanged.connect(self._group_changed)
        self.setting.currentIndexChanged.connect(self._update)
        for box in self.cell:
            box.valueChanged.connect(self._update)
        self.sites.itemChanged.connect(self._update)
        add.clicked.connect(lambda: self.add_site())
        remove.clicked.connect(self.remove_site)
        self._loading = False
        self._group_changed()
        self.load(**_example_params("NaCl (rock salt)"))

    # -- editing
    def add_site(self, element: str = "", x="0", y="0", z="0") -> None:
        from PySide6.QtWidgets import QTableWidgetItem

        r = self.sites.rowCount()
        self._loading, was = True, self._loading
        self.sites.insertRow(r)
        for c, v in enumerate((element, x, y, z)):
            self.sites.setItem(r, c, QTableWidgetItem(str(v)))
        mult = QTableWidgetItem("")
        mult.setFlags(mult.flags() & ~Qt.ItemFlag.ItemIsEditable)
        self.sites.setItem(r, 4, mult)
        self._loading = was
        self._update()

    def remove_site(self) -> None:
        rows = sorted({i.row() for i in self.sites.selectedIndexes()}, reverse=True)
        if not rows and self.sites.rowCount():
            rows = [self.sites.rowCount() - 1]
        for r in rows:
            self.sites.removeRow(r)
        self._update()

    def load(self, spacegroup, setting, a, b, c, alpha, beta, gamma, sites) -> None:
        self._loading = True
        self.number.setValue(int(spacegroup))
        self._group_changed()
        self.setting.setCurrentIndex(max(0, self.setting.findData(int(setting))))
        for box, v in zip(self.cell, (a, b, c, alpha, beta, gamma), strict=True):
            box.setValue(float(v))
        self.sites.setRowCount(0)
        for row in sites:
            self.add_site(*[str(v) for v in row])
        self._loading = False
        self._update()

    def _load_example(self) -> None:
        name = self.example.currentData()
        if name:
            self.load(**_example_params(name))

    def _group_changed(self, *_):
        from lumacryst.builders.spacegroup import settings

        n = self.number.value()
        keep = self.setting.currentData()
        self.setting.blockSignals(True)
        self.setting.clear()
        for k, label in settings(n).items():
            self.setting.addItem(label, k)
        self.setting.setCurrentIndex(max(0, self.setting.findData(keep)))
        self.setting.setVisible(self.setting.count() > 1)
        self.setting.blockSignals(False)
        self._update()

    # -- result
    def params(self) -> dict:
        a, b, c, al, be, ga = (round(box.value(), 6) for box in self.cell)
        sites = []
        for r in range(self.sites.rowCount()):
            cells = [self.sites.item(r, k) for k in range(4)]
            sites.append([(x.text().strip() if x else "") for x in cells])
        return dict(spacegroup=self.number.value(), setting=self.setting.currentData() or 1,
                    a=a, b=b, c=c, alpha=al, beta=be, gamma=ga, sites=sites)  # fmt: skip

    def _update(self, *_):
        if self._loading:
            return
        from lumacryst.analysis.symmetry import analyze
        from lumacryst.builders.spacegroup import (
            FREE,
            build_from_spacegroup,
            crystal_system,
            multiplicity,
            parse_coordinate,
            symbol,
        )
        from lumacryst.core.data import Structure

        n, setting = self.number.value(), self.setting.currentData() or 1
        system = crystal_system(n, setting)
        self.symbol.setText(f"<b>{symbol(n, setting)}</b>")
        self.system.setText(system)
        for box, free in zip(self.cell, FREE[system], strict=True):
            box.setEnabled(free)
        p = self.params()
        self._loading = True
        for r, row in enumerate(p["sites"]):
            try:
                m = str(multiplicity(n, [parse_coordinate(x) for x in row[1:]], setting))
            except (ValueError, ZeroDivisionError):
                m = "?"
            self.sites.item(r, 4).setText(m)
        self._loading = False
        try:
            atoms = build_from_spacegroup(**p)
        except BuildError as e:
            self._show(False, str(e))
            return
        try:
            found = analyze(Structure.from_ase(atoms), 1e-3)
            note = "" if found.number == n else (
                f" — the atoms have higher symmetry: {found.label}")  # fmt: skip
            label = found.label
        except ValueError:
            note, label = "", "?"
        self._show(True, f"{len(atoms)} atoms in the conventional cell · {label}{note}")


def _example_params(name: str) -> dict:
    from lumacryst.builders.spacegroup import example

    return example(name)


# -------------------------------------------------------------------- molecules (B06)
class MoleculeDialog(_BuilderDialog):
    """Pick a molecule from the library, or type SMILES (B06)."""

    def __init__(self, parent=None):
        from lumacryst.builders.molecules import search, smiles_available

        super().__init__("Molecule", parent)
        self._search = search
        self.query = QLineEdit()
        self.query.setPlaceholderText("Search the library, e.g. water, CH3OH, benzene")
        self.query.textChanged.connect(self._refill)
        self.list = QListWidget()
        self.list.currentItemChanged.connect(lambda *_: self._update())
        self.smiles = QLineEdit()
        self.smiles.setPlaceholderText("SMILES, e.g. CC(=O)O" if smiles_available()
                                       else "SMILES needs RDKit: pip install rdkit")  # fmt: skip
        self.smiles.setEnabled(smiles_available())
        self.smiles.textChanged.connect(lambda *_: self._update())
        self.vacuum = _spin(0.0, 50.0, 0.0, 0.5, " Å")
        self.vacuum.setSpecialValueText("No cell")
        self.vacuum.valueChanged.connect(lambda *_: self._update())
        self.form.addRow("Find", self.query)
        self.form.addRow("Library", self.list)
        self.form.addRow("SMILES", self.smiles)
        self.form.addRow("Vacuum around it", self.vacuum)
        self._refill()

    def _refill(self) -> None:
        self.list.clear()
        for entry in self._search(self.query.text(), limit=400):
            item = QListWidgetItem(entry.label)
            item.setData(Qt.ItemDataRole.UserRole, entry.formula)
            self.list.addItem(item)
        if self.list.count():
            self.list.setCurrentRow(0)
        self._update()

    def params(self) -> dict:
        item = self.list.currentItem()
        name = "" if self.smiles.text().strip() else (
            item.data(Qt.ItemDataRole.UserRole) if item else "")  # fmt: skip
        return {"name": name, "smiles": self.smiles.text().strip(),
                "vacuum": float(self.vacuum.value())}  # fmt: skip

    def _update(self) -> None:
        from lumacryst.builders.molecules import build_molecule

        params = self.params()
        if not params["name"] and not params["smiles"]:
            self._show(False, "Choose a molecule or type SMILES.")
            return
        try:
            atoms = build_molecule(**params)
        except BuildError as e:
            self._show(False, str(e))
            return
        cell = (f", box {atoms.cell.lengths()[0]:.1f} × {atoms.cell.lengths()[1]:.1f} × "
                f"{atoms.cell.lengths()[2]:.1f} Å" if atoms.cell.rank == 3 else "")  # fmt: skip
        self._show(True, f"{atoms.get_chemical_formula()}, {len(atoms)} atoms{cell}")


# -------------------------------------------------------- tubes, ribbons, wires (B08, B22, B20)
class LowDimensionalDialog(_BuilderDialog):
    """A nanotube, a nanoribbon or a nanowire, with a picture of what you will get."""

    KINDS = (("tube", "Nanotube"), ("ribbon", "Nanoribbon"), ("wire", "Nanowire"))

    def __init__(self, parent=None, kind: str = "tube"):
        from PySide6.QtWidgets import QStackedWidget

        from lumacryst.builders.lowdim import EDGES, SECTIONS

        super().__init__("Nanotube, Ribbon or Wire", parent, picture=True)
        self.kind = QComboBox()
        for key, label in self.KINDS:
            self.kind.addItem(label, key)
        # the tool that was pressed decides what is shown: Nanowire used to open on
        # Nanotube like the other two
        self.kind.setCurrentIndex(max(0, self.kind.findData(kind)))

        self.symbol = QLineEdit("C")
        # The tube and the ribbon share the element, on two pages: one widget cannot
        # sit on both (the tube page had a label and no field), so the ribbon has its
        # own, kept the same.
        self.ribbon_symbol = QLineEdit("C")
        self.symbol.textChanged.connect(self.ribbon_symbol.setText)
        self.ribbon_symbol.textChanged.connect(self.symbol.setText)
        self.n, self.m = _ispin(1, 60, 6), _ispin(0, 60, 6)
        self.length = _ispin(1, 40, 2)
        # multi-walled tubes (R52)
        self.walls = _ispin(1, 10, 1)
        self.walls.setToolTip("How many concentric walls. More than one: walls of the "
                              "inner tube's family at the spacing below, or the walls "
                              "you type")  # fmt: skip
        self.wall_mode = QComboBox()
        self.wall_mode.addItem("Chosen for you, at a spacing", "auto")
        self.wall_mode.addItem("Typed below", "typed")
        self.wall_spacing = _spin(2.0, 10.0, 3.4, 0.05, " Å")
        self.wall_spacing.setToolTip("Between neighbouring walls: 3.4 Å for carbon (graphite's "
                                     "layer spacing), about 3.3 Å for boron nitride")  # fmt: skip
        self.wall_materials = QLineEdit("")
        self.wall_materials.setPlaceholderText("all of the element above, or e.g. C BN MoS2")
        self.wall_materials.setToolTip(
            "One material per wall, inside out: C, Si, Ge, BN, MoS2, or sheet for the "
            "hexagonal sheet that is open. Empty: every wall of the element above. When "
            "typing the walls, put the material before n m, as BN 10 10"
        )
        self.max_length = _spin(5.0, 200.0, 60.0, 5.0, " Å", 1)
        self.max_length.setToolTip(
            "Walls of different materials repeat at different lengths along the tube: each "
            "is stretched or squeezed to a common repeat no longer than this. Short for DFT "
            "(more strain), long for MD (less); the strain of each wall is shown"
        )
        self.wall_list = QLineEdit("5 5, 10 10, 15 15")
        self.wall_list.setToolTip("Each wall as n m, inside out, separated by commas. Walls "
                                  "of one family (all armchair or all zigzag) share a period; "
                                  "others are fitted to a common length, and the strain "
                                  "this takes is shown")  # fmt: skip
        self.width = _ispin(1, 40, 3)
        self.ribbon_length = _ispin(1, 40, 4)
        self.edge = QComboBox()
        for name in EDGES:
            self.edge.addItem(name.capitalize(), name)

        self.wire_symbol = QLineEdit("Si")
        self.structure = QComboBox()
        for name in ("diamond", "fcc", "bcc", "hcp", "sc"):
            self.structure.addItem(name, name)
        self.a = _spin(1.0, 20.0, 5.43, 0.01, " Å")
        self.direction = [_ispin(-9, 9, v) for v in (0, 0, 1)]
        self.diameter = _spin(2.0, 100.0, 12.0, 0.5, " Å")
        self.wire_length = _ispin(1, 20, 2)
        self.section = QComboBox()
        for name in SECTIONS:
            self.section.addItem(name.capitalize(), name)

        self.vacuum = _spin(0.0, 50.0, 10.0, 0.5, " Å")
        self.cap = QCheckBox("Cap the dangling bonds with hydrogen")
        #: What was read from the structure that is open, or None (see below).
        self.from_open = self._use_open_crystal()
        # A wire from the open crystal, a ribbon from the open sheet (R34): compounds
        # as well as elements. Offered when the open structure is one or the other.
        from lumacryst.builders.lowdim import as_sheet

        data = getattr(parent, "data", None)
        opened = data.structure.to_ase() if data is not None and data.structure else None
        self.open_atoms = opened
        is_crystal = opened is not None and len(opened) > 0 and bool(all(opened.pbc))
        self.open_sheet = as_sheet(opened) if opened is not None else None
        if self.open_sheet is not None:
            is_crystal = False  # vacuum one way: a sheet, not a crystal to cut a wire from
        formula = opened.get_chemical_formula("metal", empirical=True) if opened else ""
        self.wire_source = QComboBox()
        self.wire_source.addItem("An element (below)", "element")
        if is_crystal:
            self.wire_source.addItem(f"The open structure ({formula})", "open")
            if self.from_open is None:  # not an element the dialog can name: use it as it is
                self.wire_source.setCurrentIndex(1)
        self.ribbon_source = QComboBox()
        self.ribbon_source.addItem("A honeycomb sheet of an element (below)", "element")
        if self.open_sheet is not None:
            self.ribbon_source.addItem(f"The open sheet ({formula})", "open")
            self.ribbon_source.setCurrentIndex(1)
        elif is_crystal:
            # said, not hidden: a ribbon is cut from a sheet, so a bulk crystal needs
            # a slab first (owner, 21 Dec, with rutile open)
            self.ribbon_source.addItem(
                f"The open structure ({formula}): cleave a slab first", "needs_sheet"
            )
            item = self.ribbon_source.model().item(1)
            item.setEnabled(False)
            item.setToolTip("A ribbon is cut from a sheet: a layer with vacuum above and "
                            "below. Make one from this crystal with Surface → Cleave Slab, "
                            "then open this dialog again.")  # fmt: skip
        self.ribbon_source.setToolTip(
            "A ribbon is cut from a sheet: a honeycomb sheet of an element, or the open "
            "structure when it is a slab or a 2D layer (a compound too). For a bulk "
            "crystal, cleave a slab first.")  # fmt: skip
        self.ribbon_axis = QComboBox()
        self.ribbon_axis.addItem("Wide along the first in-plane axis", 0)
        self.ribbon_axis.addItem("Wide along the second in-plane axis", 1)

        direction_row = QWidget()
        row = QHBoxLayout(direction_row)
        row.setContentsMargins(0, 0, 0, 0)
        for box in self.direction:
            row.addWidget(box)

        self.pages = QStackedWidget()
        for rows in (
            (
                ("Element", self._with_table(self.symbol, "sheet")),
                ("n", self.n),
                ("m", self.m),
                ("Length", self.length),
                ("Walls", self.walls),
                ("Choose walls", self.wall_mode),
                ("Wall spacing", self.wall_spacing),
                ("Wall materials", self.wall_materials),
                ("Walls (n m, inside out)", self.wall_list),
                ("Longest repeat", self.max_length),
            ),
            (
                ("From", self.ribbon_source),
                ("Element", self._with_table(self.ribbon_symbol, "sheet")),
                ("Cut", self.ribbon_axis),
                ("Width", self.width),
                ("Length", self.ribbon_length),
                ("Edge", self.edge),
            ),
            (
                ("From", self.wire_source),
                ("Element", self._with_table(self.wire_symbol, "wire")),
                ("Crystal", self.structure),
                ("a", self.a),
                ("Along [uvw]", direction_row),
                ("Diameter", self.diameter),
                ("Length", self.wire_length),
                ("Cross-section", self.section),
            ),
        ):
            page = QWidget()
            form = QFormLayout(page)
            form.setContentsMargins(0, 0, 0, 0)
            for label, widget in rows:
                form.addRow(label, widget)
            self.pages.addWidget(page)

        self.form.addRow("Build", self.kind)
        self.form.addRow(self.pages)
        self.form.addRow("Vacuum", self.vacuum)
        self.form.addRow("", self.cap)

        for widget in (self.walls, self.wall_spacing):
            widget.valueChanged.connect(self._update)
        self.wall_mode.currentIndexChanged.connect(self._update)
        self.wall_list.textChanged.connect(self._update)
        self.wall_materials.textChanged.connect(self._update)
        self.max_length.valueChanged.connect(self._update)
        self.symbol.textChanged.connect(self._spacing_for_element)
        for widget in (self.n, self.m, self.length, self.width, self.ribbon_length,
                       self.a, self.diameter, self.wire_length, self.vacuum,
                       *self.direction):  # fmt: skip
            widget.valueChanged.connect(self._update)
        for widget in (self.kind, self.edge, self.structure, self.section, self.wire_source,
                       self.ribbon_source, self.ribbon_axis):  # fmt: skip
            widget.currentIndexChanged.connect(self._update)
        for widget in (self.symbol, self.wire_symbol):
            widget.textChanged.connect(self._update)
        self.cap.toggled.connect(self._update)
        self._update()

    def _with_table(self, field, what: str) -> QWidget:
        """The element field with a button that opens the periodic table beside it."""
        holder = QWidget()
        row = QHBoxLayout(holder)
        row.setContentsMargins(0, 0, 0, 0)
        button = QPushButton("Periodic Table…")
        button.setToolTip("Choose the element from the periodic table; elements that "
                          "cannot be built are greyed out")  # fmt: skip
        button.clicked.connect(lambda: self.choose_element(what))
        row.addWidget(field, 1)
        row.addWidget(button)
        self.table_buttons = {**getattr(self, "table_buttons", {}), what: button}
        return holder

    def allowed_elements(self, what: str) -> set[str]:
        from lumacryst.builders.lowdim import SHEET_ELEMENTS, wire_elements

        return set(wire_elements()) if what == "wire" else set(SHEET_ELEMENTS)

    def choose_element(self, what: str, symbol: str | None = None) -> str | None:
        """Pick the element from the periodic table (``symbol`` skips the dialog). For
        a wire the element's usual crystal and lattice constant are filled in too."""
        from lumacryst.builders.lowdim import wire_elements
        from lumacryst.gui.dialogs import exec_modal
        from lumacryst.gui.periodic_table import PeriodicTableDialog

        allowed = self.allowed_elements(what)
        field = self.wire_symbol if what == "wire" else self.symbol
        if symbol is None:
            prompt = ("Elements with an fcc, bcc, hcp, diamond or simple cubic crystal."
                      if what == "wire" else
                      "Elements that form a honeycomb sheet with a known bond length.")  # fmt: skip
            dialog = PeriodicTableDialog(self, current=field.text().strip(), allowed=allowed,
                                         prompt=prompt)  # fmt: skip
            symbol = dialog.symbol if exec_modal(dialog) else None
            dialog.deleteLater()
        if symbol is None or symbol not in allowed:
            return None
        if what == "wire":
            name, a = wire_elements()[symbol]
            for box in (self.wire_symbol, self.structure, self.a):
                box.blockSignals(True)
            self.wire_symbol.setText(symbol)
            self.structure.setCurrentIndex(max(0, self.structure.findData(name)))
            self.a.setValue(a)
            for box in (self.wire_symbol, self.structure, self.a):
                box.blockSignals(False)
            self._update()
        else:
            field.setText(symbol)
        return symbol

    def _use_open_crystal(self):
        """Start the wire from the crystal that is open, when it is one the dialog can
        name (an fcc, bcc, hcp, diamond or simple cubic element): its element, its
        structure and its lattice constant, in place of the dialog's silicon."""
        from lumacryst.builders.lowdim import elemental_crystal

        data = getattr(self.main, "data", None)
        structure = data.structure if data is not None else None
        if structure is None:
            return None
        found = elemental_crystal(structure.to_ase())
        if found is None:
            return None
        symbol, name, a = found
        self.wire_symbol.setText(symbol)
        self.structure.setCurrentIndex(max(0, self.structure.findData(name)))
        self.a.setValue(a)
        return found

    def _spacing_for_element(self, symbol: str) -> None:
        from lumacryst.builders.lowdim import DEFAULT_WALL_SPACING, WALL_SPACING

        self.wall_spacing.setValue(WALL_SPACING.get(symbol.strip(), DEFAULT_WALL_SPACING))

    def wall_pairs(self) -> list[tuple]:
        """The walls, inside out: chosen for the inner (n, m), or as typed. A wall is
        (n, m), of the element above, or (material, n, m) when materials are named."""
        from lumacryst.builders.lowdim import TUBE_BONDS, choose_mixed_walls, choose_walls

        materials = self.wall_materials.text().replace(",", " ").split()
        if self.wall_mode.currentData() == "typed":
            walls = []
            for part in self.wall_list.text().split(","):
                words = part.replace("(", " ").replace(")", " ").split()
                if not words:
                    continue
                if len(words) == 3 and not words[0].lstrip("-").isdigit():
                    walls.append((words[0], int(words[1]), int(words[2])))
                    continue
                if len(words) != 2:
                    raise ValueError("type each wall as n m, or as material n m (BN 10 10), "
                                     "separated by commas")  # fmt: skip
                walls.append((int(words[0]), int(words[1])))
            if any(len(w) == 3 for w in walls):
                symbol = self.symbol.text().strip() or "C"
                walls = [w if len(w) == 3 else (symbol, *w) for w in walls]
            return walls
        if materials:
            return choose_mixed_walls(self.n.value(), self.m.value(), materials,
                                      self.wall_spacing.value(), self.sheets())  # fmt: skip
        symbol = self.symbol.text().strip() or "C"
        return choose_walls(self.n.value(), self.m.value(), self.walls.value(),
                            self.wall_spacing.value(), TUBE_BONDS.get(symbol, 1.42))  # fmt: skip

    def sheets(self) -> dict | None:
        """The open structure as a sheet, when a wall is to be made of it ("sheet")."""
        from lumacryst.builders.lowdim import sheet_from_atoms

        words = (self.wall_materials.text() + " " + self.wall_list.text()).replace(",", " ")
        if "sheet" not in words.split():
            return None
        data = getattr(self.main, "data", None)
        if data is None or data.structure is None:
            raise ValueError("a wall of the open sheet needs a sheet open (a 2D hexagonal cell)")
        return {"sheet": sheet_from_atoms(data.structure.to_ase()).to_dict()}

    def multiwalled(self) -> bool:
        return self.kind.currentData() == "tube" and (
            self.walls.value() > 1
            or self.wall_mode.currentData() == "typed"
            or bool(self.wall_materials.text().split())
        )

    def params(self) -> dict:
        kind = self.kind.currentData()
        common = {"kind": kind, "vacuum": round(self.vacuum.value(), 3),
                  "passivate": self.cap.isChecked()}  # fmt: skip
        if kind == "tube" and self.multiwalled():
            walls = tuple(tuple(w) for w in self.wall_pairs())
            made = {**common, "kind": "walls", "walls": walls, "length": self.length.value(),
                    "symbol": self.symbol.text().strip() or "C"}  # fmt: skip
            if any(len(w) == 3 for w in walls):  # walls of several materials (R52)
                made["max_length"] = round(self.max_length.value(), 2)
                sheets = self.sheets()
                if sheets:
                    made["sheets"] = sheets
            return made
        if kind == "tube":
            return {**common, "n": self.n.value(), "m": self.m.value(),
                    "length": self.length.value(),
                    "symbol": self.symbol.text().strip() or "C"}  # fmt: skip
        if kind == "ribbon":
            return {**common, "n": self.width.value(), "m": self.ribbon_length.value(),
                    "edge": self.edge.currentData(),
                    "symbol": self.symbol.text().strip() or "C"}  # fmt: skip
        return {**common, "bulk_name": self.wire_symbol.text().strip() or "Si",
                "bulk_crystalstructure": self.structure.currentData(),
                "bulk_a": round(self.a.value(), 6),
                "bulk_cubic": True,
                "direction": tuple(box.value() for box in self.direction),
                "diameter": round(self.diameter.value(), 3),
                "length": self.wire_length.value(),
                "section": self.section.currentData()}  # fmt: skip

    def step(self):
        """The step that cuts the open structure, or None when the dialog builds from
        an element (a new structure, from :meth:`params`)."""
        from lumacryst.pipeline.steps import CutRibbon, CutWire

        kind = self.kind.currentData()
        common = {"vacuum": round(self.vacuum.value(), 3), "passivate": self.cap.isChecked()}
        if kind == "wire" and self.wire_source.currentData() == "open":
            return CutWire(direction=tuple(box.value() for box in self.direction),
                           diameter=round(self.diameter.value(), 3),
                           length=self.wire_length.value(),
                           section=self.section.currentData(), **common)  # fmt: skip
        if kind == "ribbon" and self.ribbon_source.currentData() == "open":
            return CutRibbon(width=self.width.value(), length=self.ribbon_length.value(),
                             axis=int(self.ribbon_axis.currentData()), **common)  # fmt: skip
        return None

    def _sync_sources(self) -> None:
        """Grey out what does not apply to the source chosen."""
        from_element = self.wire_source.currentData() == "element"
        for widget in (self.wire_symbol, self.structure, self.a, self.table_buttons["wire"]):
            widget.setEnabled(from_element)
        sheet_element = self.ribbon_source.currentData() == "element"
        self.ribbon_symbol.setEnabled(sheet_element)
        self.edge.setEnabled(sheet_element)
        self.ribbon_axis.setEnabled(not sheet_element)

    def _update(self, *_):
        from lumacryst.builders.lowdim import BuildError as LowDimError
        from lumacryst.builders.lowdim import build_from_params, tube_diameter
        from lumacryst.pipeline.steps import StepError

        self.pages.setCurrentIndex(self.kind.currentIndex())
        self._sync_sources()
        typed = self.wall_mode.currentData() == "typed"
        named = bool(self.wall_materials.text().split())
        self.walls.setEnabled(not typed and not named)
        self.wall_spacing.setEnabled((self.walls.value() > 1 or named) and not typed)
        self.wall_mode.setEnabled(self.walls.value() > 1 or typed or named)
        self.wall_list.setEnabled(typed)
        self.max_length.setEnabled(
            named
            or (
                typed
                and any(
                    w and not w[0].lstrip("-").isdigit()
                    for w in (p.split() for p in self.wall_list.text().split(","))
                )
            )
        )
        for box in (self.n, self.m):
            box.setEnabled(not typed)
        report = None
        try:
            params = self.params()
            step = self.step()
            if step is not None:
                atoms = step.apply(self.main.data).structure.to_ase()
            elif params["kind"] == "walls":
                from lumacryst.builders.lowdim import passivate, walls_tube

                wall_params = {k: v for k, v in params.items() if k not in ("kind", "passivate")}
                atoms, report = walls_tube(**wall_params)
                if params["passivate"]:
                    atoms = passivate(atoms)
            else:
                atoms = build_from_params(**params)
        except (LowDimError, BuildError, StepError, ValueError, RuntimeError) as e:
            self._show(False, str(e))
            return
        note = f"{atoms.get_chemical_formula()} · {len(atoms)} atoms"
        if report is not None:
            note += f" · {report.text()} · {2 * report.radii[-1]:.2f} Å across"
        elif params["kind"] == "tube":
            note += f" · {tube_diameter(atoms):.2f} Å across"
        extent = np.ptp(atoms.positions[:, 2]) if len(atoms) else 0.0
        self._show(True, f"{note} · {extent:.1f} Å long")
        self.show_structure(atoms)
