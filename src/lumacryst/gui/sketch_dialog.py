"""Draw a molecule (Build → Sketch): a 2D drawing made into a 3D structure.

Click on empty paper to place an atom of the chosen element; click an atom to
change it to that element; drag from an atom to make a bond to a new atom or to
another atom; click a bond, or drag along it again, to step it single → double →
triple; right-click deletes. Hydrogens are filled in when the molecule is built.

From Canvas brings the molecule that is open into the sketcher to go on drawing it,
and Build then puts the new molecule in its place (Undo brings the old one back).
"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from lumacryst.builders.crystals import BuildError
from lumacryst.builders.sketch import Redrawn, Sketch, to_smiles
from lumacryst.core import addons
from lumacryst.gui import theme

ELEMENTS = ("C", "H", "N", "O", "S", "P", "F", "Cl", "Br", "I")
#: Pixels between bonded atoms when a new atom is dragged out.
BOND_PX = 48.0
PICK_PX = 12.0


class SketchCanvas(QWidget):
    changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(520, 380)
        self.setMouseTracking(True)
        self.atoms: list[list] = []  # [element, x, y]
        self.bonds: list[list[int]] = []  # [i, j, order]
        self.element = "C"
        self._drag: tuple[int, QPointF] | None = None
        self._hover = QPointF()
        self._history: list[tuple[list, list]] = []
        self._zoom = 1.0  # the view: screen = model * zoom + offset
        self._offset = QPointF(0.0, 0.0)
        self._pan: QPointF | None = None

    # ------------------------------------------------------------------ model
    def sketch(self) -> Sketch:
        return Sketch([(e, float(x), float(y)) for e, x, y in self.atoms],
                      [(int(i), int(j), int(o)) for i, j, o in self.bonds])  # fmt: skip

    def _remember(self) -> None:
        self._history.append(([a[:] for a in self.atoms], [b[:] for b in self.bonds]))
        del self._history[:-50]

    def undo(self) -> None:
        if self._history:
            self.atoms, self.bonds = self._history.pop()
            self.update()
            self.changed.emit()

    def clear(self) -> None:
        self._remember()
        self.atoms, self.bonds = [], []
        self.update()
        self.changed.emit()

    def add_atom(self, element: str, x: float, y: float) -> int:
        self.atoms.append([element, float(x), float(y)])
        return len(self.atoms) - 1

    def bond(self, i: int, j: int, order: int | None = None) -> None:
        """Join two atoms, or step the order of the bond already there."""
        for b in self.bonds:
            if {b[0], b[1]} == {i, j}:
                b[2] = order if order else (b[2] % 3) + 1
                return
        self.bonds.append([i, j, order or 1])

    def delete_atom(self, k: int) -> None:
        self.atoms.pop(k)
        kept = []
        for i, j, o in self.bonds:
            if k in (i, j):
                continue
            kept.append([i - (i > k), j - (j > k), o])
        self.bonds = kept

    def add_ring(self, size: int = 6, aromatic: bool = True) -> None:
        """A ring in the middle of the paper (benzene when ``aromatic``)."""
        self._remember()
        c = QPointF(self.width() / 2, self.height() / 2)
        r = BOND_PX / (2 * np.sin(np.pi / size))
        start = len(self.atoms)
        for k in range(size):
            a = 2 * np.pi * k / size - np.pi / 2
            self.add_atom("C", c.x() + r * np.cos(a), c.y() + r * np.sin(a))
        for k in range(size):
            order = 2 if aromatic and size == 6 and k % 2 == 0 else 1
            self.bonds.append([start + k, start + (k + 1) % size, order])
        self.update()
        self.changed.emit()

    # ------------------------------------------------------------------ view
    def _model(self, p: QPointF) -> QPointF:
        """A point of the widget in the drawing's own coordinates."""
        return QPointF((p.x() - self._offset.x()) / self._zoom,
                       (p.y() - self._offset.y()) / self._zoom)  # fmt: skip

    def zoom_by(self, factor: float, about: QPointF | None = None) -> None:
        """Zoom in or out, keeping the point ``about`` (the middle by default) still."""
        about = about or QPointF(self.width() / 2, self.height() / 2)
        new = float(np.clip(self._zoom * factor, 0.2, 8.0))
        fixed = self._model(about)
        self._zoom = new
        self._offset = QPointF(about.x() - fixed.x() * new, about.y() - fixed.y() * new)
        self.update()

    def fit(self) -> None:
        """Show the whole drawing, centred."""
        if not self.atoms:
            self._zoom, self._offset = 1.0, QPointF(0.0, 0.0)
        else:
            xy = np.array([a[1:] for a in self.atoms], float)
            lo, hi = xy.min(axis=0) - BOND_PX, xy.max(axis=0) + BOND_PX
            size = np.maximum(hi - lo, 1.0)
            self._zoom = float(np.clip(min(self.width() / size[0], self.height() / size[1]),
                                       0.2, 2.5))  # fmt: skip
            mid = (lo + hi) / 2
            self._offset = QPointF(self.width() / 2 - mid[0] * self._zoom,
                                   self.height() / 2 - mid[1] * self._zoom)  # fmt: skip
        self.update()

    def rotate(self, degrees: float) -> None:
        """Turn the drawing about its middle (the molecule itself, so it can be undone)."""
        if not self.atoms:
            return
        self._remember()
        xy = np.array([a[1:] for a in self.atoms], float)
        mid = (xy.min(axis=0) + xy.max(axis=0)) / 2
        c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
        turned = (xy - mid) @ np.array([[c, s], [-s, c]]) + mid
        for atom, (x, y) in zip(self.atoms, turned, strict=True):
            atom[1], atom[2] = float(x), float(y)
        self.update()
        self.changed.emit()

    def wheelEvent(self, event) -> None:
        self.zoom_by(1.15 if event.angleDelta().y() > 0 else 1 / 1.15, event.position())

    # ------------------------------------------------------------------ picking
    def atom_at(self, p: QPointF) -> int | None:
        best, best_d = None, PICK_PX
        for k, (_e, x, y) in enumerate(self.atoms):
            d = np.hypot(p.x() - x, p.y() - y)
            if d < best_d:
                best, best_d = k, d
        return best

    def bond_at(self, p: QPointF) -> int | None:
        best, best_d = None, 6.0
        for n, (i, j, _o) in enumerate(self.bonds):
            a = np.array(self.atoms[i][1:], float)
            b = np.array(self.atoms[j][1:], float)
            q = np.array([p.x(), p.y()])
            t = np.clip((q - a) @ (b - a) / max((b - a) @ (b - a), 1e-9), 0, 1)
            d = np.linalg.norm(a + t * (b - a) - q)
            if d < best_d and 0.15 < t < 0.85:
                best, best_d = n, d
        return best

    # ------------------------------------------------------------------ mouse
    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.MiddleButton:
            self._pan = event.position()  # drag with the wheel pressed to move the view
            return
        p = self._model(event.position())
        if event.button() == Qt.MouseButton.RightButton:
            k = self.atom_at(p)
            if k is not None:
                self._remember()
                self.delete_atom(k)
            else:
                n = self.bond_at(p)
                if n is not None:
                    self._remember()
                    self.bonds.pop(n)
            self.update()
            self.changed.emit()
            return
        if event.button() != Qt.MouseButton.LeftButton:
            return
        k = self.atom_at(p)
        if k is not None:
            self._drag = (k, p)
            return
        n = self.bond_at(p)
        self._remember()
        if n is not None:
            self.bonds[n][2] = (self.bonds[n][2] % 3) + 1
        else:
            self.add_atom(self.element, p.x(), p.y())
        self.update()
        self.changed.emit()

    def mouseMoveEvent(self, event) -> None:
        if self._pan is not None:
            step = event.position() - self._pan
            self._pan = event.position()
            self._offset = self._offset + step
            self.update()
            return
        self._hover = self._model(event.position())
        if self._drag is not None:
            self.update()

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.MiddleButton:
            self._pan = None
            return
        if self._drag is None:
            return
        k, start = self._drag
        self._drag = None
        p = self._model(event.position())
        self._remember()
        if np.hypot(p.x() - start.x(), p.y() - start.y()) < 5:
            self.atoms[k][0] = self.element  # a click on an atom changes its element
        else:
            other = self.atom_at(p)
            if other is None:
                # a new atom one bond length away, in the direction dragged
                x0, y0 = self.atoms[k][1:]
                d = np.array([p.x() - x0, p.y() - y0])
                d = d / (np.linalg.norm(d) or 1.0) * BOND_PX
                other = self.add_atom(self.element, x0 + d[0], y0 + d[1])
            if other != k:
                self.bond(k, other)
        self.update()
        self.changed.emit()

    # ------------------------------------------------------------------ drawing
    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        dark = theme.is_dark()
        p.fillRect(self.rect(), QColor(40, 40, 44) if dark else QColor(255, 255, 255))
        ink = QColor(225, 225, 225) if dark else QColor(30, 30, 30)
        p.translate(self._offset)
        p.scale(self._zoom, self._zoom)
        for i, j, order in self.bonds:
            a = np.array(self.atoms[i][1:], float)
            b = np.array(self.atoms[j][1:], float)
            d = b - a
            n = np.array([-d[1], d[0]]) / (np.linalg.norm(d) or 1.0)
            p.setPen(QPen(ink, 2.0))
            for k in range(order):
                off = n * 4.0 * (k - (order - 1) / 2)
                p.drawLine(QPointF(*(a + off)), QPointF(*(b + off)))
        if self._drag is not None:
            k, _start = self._drag
            p.setPen(QPen(QColor(30, 115, 240), 1.5, Qt.PenStyle.DashLine))
            p.drawLine(QPointF(*self.atoms[k][1:]), self._hover)
        font = QFont()
        font.setPointSize(11)
        font.setBold(True)
        p.setFont(font)
        hs = self.sketch().implicit_hydrogens() if self.atoms else []
        for k, (el, x, y) in enumerate(self.atoms):
            label = el if el != "C" or not any(k in (i, j) for i, j, _o in self.bonds) else ""
            if label and k < len(hs) and hs[k] and el != "H":
                label += "H" + (str(hs[k]) if hs[k] > 1 else "")
            if label:
                rect = QRectF(x - 16, y - 10, 32, 20) if len(label) < 3 else \
                    QRectF(x - 22, y - 10, 44, 20)  # fmt: skip
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(40, 40, 44) if dark else QColor(255, 255, 255))
                p.drawEllipse(QPointF(x, y), 11, 11)
                p.setPen(_element_color(el, dark))
                p.drawText(rect, Qt.AlignmentFlag.AlignCenter, label)
            else:
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(ink)
                p.drawEllipse(QPointF(x, y), 2.5, 2.5)
        p.end()


def _element_color(el: str, dark: bool) -> QColor:
    colors = {
        "N": (40, 80, 230), "O": (220, 40, 40), "S": (200, 160, 0), "P": (230, 120, 0),
        "F": (60, 170, 60), "Cl": (40, 160, 40), "Br": (150, 40, 40), "I": (120, 0, 160),
    }  # fmt: skip
    if el in colors:
        return QColor(*colors[el])
    return QColor(225, 225, 225) if dark else QColor(30, 30, 30)


class SketchDialog(QDialog):
    """The sketcher, with the element palette and the SMILES of what is drawn."""

    def __init__(self, parent=None, from_canvas=None):
        """``from_canvas`` gives the open molecule as a sketch (a
        :class:`~lumacryst.builders.sketch.Redrawn`), or raises BuildError saying why
        it cannot; None when nothing is open."""
        from lumacryst.builders.molecules import smiles_available

        super().__init__(parent)
        self.setWindowTitle("Sketch a Molecule")
        self._from_canvas = from_canvas
        self.canvas = SketchCanvas(self)
        palette = QHBoxLayout()
        self.element_group = QButtonGroup(self)
        for el in ELEMENTS:
            b = QPushButton(el)
            b.setCheckable(True)
            b.setFixedWidth(40)
            b.setChecked(el == "C")
            b.clicked.connect(lambda _=False, e=el: self.set_element(e))
            self.element_group.addButton(b)
            palette.addWidget(b)
        other = QPushButton("Other…")
        other.clicked.connect(self._other)
        palette.addWidget(other)
        palette.addStretch(1)
        tools = QHBoxLayout()
        self.from_canvas_button = QPushButton("From Canvas")
        self.from_canvas_button.setToolTip(
            "Bring the molecule that is open into the sketcher, to go on drawing it"
            if from_canvas
            else "Open or build a molecule first"
        )
        self.from_canvas_button.setEnabled(from_canvas is not None)
        self.from_canvas_button.clicked.connect(self.load_from_canvas)
        tools.addWidget(self.from_canvas_button)
        for text, fn in (("Benzene", lambda: self.canvas.add_ring(6, True)),
                         ("Ring (6)", lambda: self.canvas.add_ring(6, False)),
                         ("Ring (5)", lambda: self.canvas.add_ring(5, False)),
                         ("Undo", self.canvas.undo), ("Clear", self.canvas.clear),
                         ("Zoom In", lambda: self.canvas.zoom_by(1.25)),
                         ("Zoom Out", lambda: self.canvas.zoom_by(0.8)),
                         ("Fit", self.canvas.fit),
                         ("Turn Left", lambda: self.canvas.rotate(-15.0)),
                         ("Turn Right", lambda: self.canvas.rotate(15.0))):  # fmt: skip
            b = QPushButton(text)
            b.clicked.connect(fn)
            tools.addWidget(b)
        tools.addStretch(1)
        self.hydrogens = QCheckBox("Fill in hydrogens")
        self.hydrogens.setChecked(True)
        self.replace = QCheckBox("Replace the open molecule")
        self.replace.setToolTip("Build into the open tab instead of a new one; "
                                "Undo brings back the molecule that was there")  # fmt: skip
        self.replace.setVisible(False)
        self.smiles = QLineEdit()
        self.smiles.setReadOnly(True)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        if not smiles_available():
            self.status.setText(
                theme.span(
                    "Without RDKit the molecule is built flat, as drawn, not as a 3D "
                    "geometry relaxed with MMFF. " + addons.hint("rdkit")
                )
            )
        hint = QLabel(
            theme.span(
                "Click to place an atom; drag from an atom to bond a new one or join two; click "
                "a bond to make it double or triple; right-click to delete. The wheel zooms; "
                "drag with the wheel pressed to move the drawing."
            )
        )
        hint.setWordWrap(True)
        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Build")
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addLayout(palette)
        lay.addLayout(tools)
        lay.addWidget(self.canvas, 1)
        lay.addWidget(hint)
        row = QHBoxLayout()
        row.addWidget(QLabel("SMILES"))
        row.addWidget(self.smiles, 1)
        row.addWidget(self.hydrogens)
        lay.addLayout(row)
        lay.addWidget(self.status)
        lay.addWidget(self.replace)
        lay.addWidget(self.buttons)
        self.canvas.changed.connect(self._update)
        self._update()

    def load_from_canvas(self) -> bool:
        """Put the open molecule on the paper (what was drawn can be had back with Undo)."""
        if self._from_canvas is None:
            return False
        try:
            redrawn = self._from_canvas()
        except BuildError as e:
            self.status.setText(theme.span(f"Cannot draw this: {e}", "error"))
            return False
        self.load(redrawn)
        return True

    def load(self, redrawn: Redrawn) -> None:
        c = self.canvas
        c._remember()
        c.atoms = [[e, float(x), float(y)] for e, x, y in redrawn.sketch.atoms]
        c.bonds = [[int(i), int(j), int(o)] for i, j, o in redrawn.sketch.bonds]
        self.hydrogens.setChecked(redrawn.hydrogens)
        self.replace.setVisible(True)
        self.replace.setChecked(True)
        c.fit()
        c.changed.emit()
        if redrawn.note and not redrawn.sketch.problems():
            self.status.setText(theme.span(redrawn.note))

    def replaces(self) -> bool:
        """Whether Build should put the molecule in place of the open one."""
        return not self.replace.isHidden() and self.replace.isChecked()

    def set_element(self, element: str) -> None:
        self.canvas.element = element

    def _other(self) -> None:
        from lumacryst.gui.periodic_table import pick_element

        el = pick_element(self, "Choose an Element", self.canvas.element)
        if el:
            self.set_element(el)
            for b in self.element_group.buttons():
                b.setChecked(False)

    def _update(self) -> None:
        ok = bool(self.canvas.atoms)
        try:
            sketch = self.canvas.sketch()
            self.smiles.setText(to_smiles(sketch) if ok else "")
            problems = sketch.problems() if ok else []
        except BuildError as e:
            problems = [str(e)]
        if problems:
            self.status.setText(theme.span("; ".join(problems), "error"))
        elif ok:
            self.status.setText("")
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(ok and not problems)

    def params(self) -> dict:
        s = self.canvas.sketch()
        return {"atoms": tuple((e, round(x, 2), round(y, 2)) for e, x, y in s.atoms),
                "bonds": tuple(tuple(b) for b in s.bonds),
                "hydrogens": self.hydrogens.isChecked()}  # fmt: skip
