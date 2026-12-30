"""Interstitials panel (B11): put atoms between the atoms, with a live preview.

A live session like the Adsorption Sites panel. Every interstitial site of the
structure is marked; the pale atom is what Place would add. The arrows step it
from site to site, a fill takes every free site of a kind (optionally kept apart),
and "At coordinates" puts the preview anywhere. Nothing changes until Place, and
each Place is one step that Undo takes back.

The sites are found once for the *host* and kept while atoms are only being added
through this panel: the atom just placed must not redraw the map of voids it was
chosen from, and on a large supercell the search takes a second or two.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import replace

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDockWidget,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from lumacryst.builders.adsorption import spaced_sites
from lumacryst.builders.defects import DefectError, InterstitialSite, every_interstitial_site
from lumacryst.gui import theme
from lumacryst.pipeline.steps import PointDefect
from lumacryst.visual.build import Style, preview_radii
from lumacryst.visual.elements import element_colors
from lumacryst.visual.scene import SphereBatch

MARKER_RADIUS = 0.2  # Å
CURRENT_SCALE = 1.7
GHOST_WHITEN = 0.45
SEE_INSIDE_SCALE = 0.28  # atom size while looking between the atoms
TAKEN_WITHIN = 0.6  # Å: a site with an atom this close is occupied
#: Marker colours per kind of site (Okabe–Ito, distinguishable without colour vision).
KIND_COLORS = (
    (0.90, 0.62, 0.00), (0.34, 0.71, 0.91), (0.00, 0.62, 0.45), (0.80, 0.47, 0.65),
    (0.00, 0.45, 0.70), (0.84, 0.37, 0.00), (0.94, 0.89, 0.26),
)  # fmt: skip


def kind_of(site: InterstitialSite) -> str:
    """What the site-type box groups by: the shape and what it is made of."""
    env = "".join(f"{el}{site.neighbours.count(el)}" for el in sorted(set(site.neighbours)))
    return f"{site.kind} ({env})"


def _minimum_image(delta: np.ndarray, cell: np.ndarray) -> np.ndarray:
    frac = delta @ np.linalg.inv(cell)
    return (frac - np.round(frac)) @ cell


class InterstitialPanel(QDockWidget):
    """Right-hand dock. The main window draws its markers and preview and applies
    :meth:`step_for` when Place is pressed."""

    changed = Signal()
    place_requested = Signal()

    def __init__(self, parent=None):
        super().__init__("Interstitials", parent)
        self.setObjectName("InterstitialPanel")
        self.sites: list[InterstitialSite] = []
        self.kinds: list[str] = []
        self.occupied = np.zeros(0, bool)
        self.structure = None
        self.current: int | None = None
        self._host: np.ndarray | None = None  # positions the sites were found for
        self._host_cell: np.ndarray | None = None

        body = QWidget()
        lay = QVBoxLayout(body)
        self.info = QLabel()
        self.info.setWordWrap(True)
        lay.addWidget(self.info)
        self.see_inside = QCheckBox("Shrink the atoms to see between them")
        self.see_inside.setToolTip(
            "Interstitial sites are inside the crystal. While this panel is open the "
            "atoms are drawn small so the sites and the preview can be seen. Your "
            "display settings are not changed."
        )
        self.see_inside.setChecked(True)
        self.see_inside.toggled.connect(lambda _on: self.changed.emit())
        lay.addWidget(self.see_inside)

        box = QGroupBox("Place interstitial")
        form = QFormLayout(box)
        self.element = QLineEdit("H")
        self.element.setMaxLength(2)
        self.target = QComboBox()
        self.target.setToolTip("Which sites the arrows step through and a fill takes")
        self.fill = QCheckBox("Fill every free site of this type")
        self.spacing = QDoubleSpinBox()
        self.spacing.setRange(0.0, 50.0)
        self.spacing.setSingleStep(0.5)
        self.spacing.setSuffix(" Å")
        self.spacing.setSpecialValueText("No minimum")
        self.spacing.setToolTip("Leave out sites closer than this to another interstitial")
        self.spacing.setEnabled(False)
        self.fill.toggled.connect(self.spacing.setEnabled)
        self.manual = QCheckBox("At coordinates")
        self.manual.setToolTip("Put the preview at a position you type, not on a marked site")
        self.fractional = QCheckBox("Fractional")
        self.coords = []
        for _ in range(3):
            spin = QDoubleSpinBox()
            spin.setDecimals(4)
            spin.setRange(-9999.0, 9999.0)
            spin.setSingleStep(0.1)
            spin.setEnabled(False)
            self.coords.append(spin)
        self.fractional.setEnabled(False)
        row = QHBoxLayout()
        for spin in self.coords:
            row.addWidget(spin)
        form.addRow("Element", self.element)
        form.addRow("Site type", self.target)
        form.addRow("", self.fill)
        form.addRow("Keep apart", self.spacing)
        manual_row = QHBoxLayout()
        manual_row.addWidget(self.manual)
        manual_row.addWidget(self.fractional)
        form.addRow(manual_row)
        form.addRow(row)

        self.previous = QToolButton()
        self.previous.setArrowType(Qt.ArrowType.LeftArrow)
        self.previous.setToolTip("Previous site (Left arrow)")
        self.next = QToolButton()
        self.next.setArrowType(Qt.ArrowType.RightArrow)
        self.next.setToolTip("Next site (Right arrow)")
        self.where = QLabel()
        self.where.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.where.setWordWrap(True)
        cycle = QHBoxLayout()
        cycle.addWidget(self.previous)
        cycle.addWidget(self.where, 1)
        cycle.addWidget(self.next)
        form.addRow(cycle)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        form.addRow(self.summary)
        self.place_button = QPushButton("Place")
        self.place_button.setToolTip("Add what the preview shows (Enter)")
        self.done_button = QPushButton("Done")
        self.done_button.setToolTip("Close this panel and remove the preview")
        buttons = QHBoxLayout()
        buttons.addWidget(self.place_button, 1)
        buttons.addWidget(self.done_button)
        form.addRow(buttons)
        lay.addWidget(box)

        hint = QLabel(theme.span(
            "The pale atom is a preview. Step through the sites with the arrows, or "
            "click a marker to move the preview there and click it again to place. "
            "Ctrl+Z undoes."
        ))  # fmt: skip
        hint.setWordWrap(True)
        lay.addWidget(hint)
        lay.addStretch(1)
        self.setWidget(body)
        self.setMinimumWidth(270)

        self.previous.clicked.connect(lambda: self.step(-1))
        self.next.clicked.connect(lambda: self.step(+1))
        self.place_button.clicked.connect(self.place_requested.emit)
        self.done_button.clicked.connect(self.close)
        self.element.textChanged.connect(lambda _t: self._settings_changed())
        self.target.currentIndexChanged.connect(lambda _i: self._settings_changed())
        self.spacing.valueChanged.connect(lambda _v: self._settings_changed())
        self.fill.toggled.connect(lambda _on: self._settings_changed())
        self.manual.toggled.connect(self._manual_toggled)
        self.fractional.toggled.connect(self._fractional_toggled)
        for spin in self.coords:
            spin.valueChanged.connect(lambda _v: self._settings_changed())
        self.changed.connect(self._describe)

    # ------------------------------------------------------------------ keys
    def keyPressEvent(self, event):
        if not self.handle_key(event.key()):
            super().keyPressEvent(event)

    def handle_key(self, key) -> bool:
        """Arrow keys step, Enter places. Also called for keys pressed in the view."""
        if key in (Qt.Key.Key_Left, "ArrowLeft"):
            self.step(-1)
        elif key in (Qt.Key.Key_Right, "ArrowRight"):
            self.step(+1)
        elif key in (Qt.Key.Key_Return, Qt.Key.Key_Enter, "Enter"):
            self.place_requested.emit()
        else:
            return False
        return True

    # ------------------------------------------------------------------ sites
    def recompute(self, structure) -> None:
        """Find the sites of ``structure``, or keep them when it is the host with
        atoms added to it (our own placements, or their undo)."""
        self.structure = structure
        if structure is None:
            self._forget()
            self.info.setText("Open a crystal to see its interstitial sites.")
            self.changed.emit()
            return
        if not self._same_host(structure):
            self._forget()
            try:
                self.sites = every_interstitial_site(structure)
            except DefectError as e:
                self.info.setText(theme.span(str(e), "error"))
                self._fill_targets()
                self.changed.emit()
                return
            self.kinds = [kind_of(s) for s in self.sites]
            self._host = np.array(structure.positions, float)
            self._host_cell = np.array(structure.cell, float)
        self.occupied = self._taken(structure)
        self._fill_targets()
        free = int((~self.occupied).sum())
        added = len(structure) - len(self._host)
        self.info.setText(
            f"<b>{len(self.sites)}</b> interstitial sites, {free} free"
            + (f"; {added} atom{'s' if added != 1 else ''} added here" if added else "")
            + "."
        )
        self._keep_current(after_placing=True)
        self.changed.emit()

    def _forget(self) -> None:
        self.sites, self.kinds, self.occupied = [], [], np.zeros(0, bool)
        self._host = self._host_cell = None
        self.current = None

    def _same_host(self, structure) -> bool:
        if self._host is None or not structure.has_cell or len(structure) < len(self._host):
            return False
        if not np.allclose(structure.cell, self._host_cell, atol=1e-6):
            return False
        return bool(np.allclose(structure.positions[: len(self._host)], self._host, atol=1e-6))

    def _taken(self, structure) -> np.ndarray:
        taken = np.zeros(len(self.sites), bool)
        extra = np.asarray(structure.positions[len(self._host) :], float)
        if not len(extra) or not self.sites:
            return taken
        at = np.array([s.position for s in self.sites])
        if len(extra) > 50:  # a whole grain or layer put in, not the few placed here
            return self._taken_by_many(at, extra)
        for p in extra:
            d = _minimum_image(at - p, self._host_cell)
            taken |= np.einsum("ij,ij->i", d, d) < TAKEN_WITHIN**2
        return taken

    def _taken_by_many(self, at, extra) -> np.ndarray:
        from ase import Atoms
        from scipy.spatial import cKDTree

        from lumacryst.core.neighbors import with_images

        def boxed(points):
            return Atoms(numbers=np.ones(len(points), int), positions=points,
                         cell=self._host_cell, pbc=True)  # fmt: skip

        tree = cKDTree(with_images(boxed(extra), TAKEN_WITHIN))
        return tree.query(with_images(boxed(at), TAKEN_WITHIN)[: len(at)])[0] < TAKEN_WITHIN

    def _fill_targets(self) -> None:
        wanted = self.target.currentData()
        counts = Counter(self.kinds)
        free = Counter(k for k, taken in zip(self.kinds, self.occupied, strict=True) if not taken)
        self.target.blockSignals(True)
        self.target.clear()
        self.target.addItem("Any type", None)
        for kind in sorted(counts):
            self.target.addItem(f"{kind}  ({free.get(kind, 0)} free of {counts[kind]})", kind)
        self.target.setCurrentIndex(max(0, self.target.findData(wanted)))
        self.target.blockSignals(False)

    # ------------------------------------------------------------------ live session
    def candidates(self) -> list[int]:
        kind = self.target.currentData()
        return [k for k in range(len(self.sites))
                if not self.occupied[k] and (kind is None or self.kinds[k] == kind)]  # fmt: skip

    def _keep_current(self, after_placing: bool = False) -> None:
        cands = self.candidates()
        if not cands:
            self.current = None
        elif self.current not in cands:
            later = [k for k in cands if self.current is not None and k > self.current]
            self.current = later[0] if (after_placing and later) else cands[0]

    def _settings_changed(self) -> None:
        self._keep_current()
        self.changed.emit()

    def _manual_toggled(self, on: bool) -> None:
        for spin in self.coords:
            spin.setEnabled(on)
        self.fractional.setEnabled(on)
        if on and self.current is not None:  # start from the site being previewed
            self._show_point(np.asarray(self.sites[self.current].position))
        self._settings_changed()

    def _fractional_toggled(self, on: bool) -> None:
        """Keep the point where it is and show it in the other coordinates."""
        s = self.structure
        if s is None or not s.has_cell:
            return
        values = np.array([spin.value() for spin in self.coords])
        cell = np.array(s.cell, float)
        self._show_point(values @ np.linalg.inv(cell) if on else values @ cell, convert=False)
        self._settings_changed()

    def _show_point(self, point, convert: bool = True) -> None:
        s = self.structure
        if convert and self.fractional.isChecked() and s is not None and s.has_cell:
            point = np.asarray(point) @ np.linalg.inv(np.array(s.cell, float))
        for spin, value in zip(self.coords, point, strict=True):
            spin.blockSignals(True)
            spin.setValue(float(value))
            spin.blockSignals(False)

    def typed_position(self) -> np.ndarray:
        """The typed coordinates, Cartesian (Å)."""
        values = np.array([spin.value() for spin in self.coords])
        s = self.structure
        if self.fractional.isChecked() and s is not None and s.has_cell:
            return values @ np.array(s.cell, float)
        return values

    def step(self, delta: int) -> None:
        cands = self.candidates()
        if not cands or self.manual.isChecked():
            return
        at = cands.index(self.current) if self.current in cands else -1 if delta > 0 else 0
        self.current = cands[(at + delta) % len(cands)]
        self.changed.emit()

    def pick(self, index: int) -> bool:
        """A marker was clicked: True when that should place (it was already the
        previewed site); otherwise the preview moves there."""
        if not 0 <= index < len(self.sites) or self.occupied[index]:
            return False
        if self.manual.isChecked():
            self.manual.setChecked(False)
        elif index == self.current:
            return True
        kind = self.target.currentData()
        if kind is not None and self.kinds[index] != kind:
            self.target.blockSignals(True)
            self.target.setCurrentIndex(max(0, self.target.findData(self.kinds[index])))
            self.target.blockSignals(False)
        self.current = index
        self.changed.emit()
        return False

    def chosen(self) -> list[int]:
        cands = self.candidates()
        if self.manual.isChecked() or self.current is None or self.current not in cands:
            return []
        if not self.fill.isChecked():
            return [self.current]
        s = self.structure
        return spaced_sites(
            self.sites, cands, minimum=self.spacing.value(), cell=s.cell, pbc=s.pbc,
            taken=np.flatnonzero(self.occupied), start=cands.index(self.current),
        )  # fmt: skip

    def positions(self) -> list[tuple[float, float, float]]:
        """Where Place would put atoms."""
        if self.manual.isChecked():
            return [tuple(float(x) for x in self.typed_position())]
        return [self.sites[k].position for k in self.chosen()]

    def problem(self) -> str:
        """Why Place cannot be pressed, or an empty string."""
        from ase.data import atomic_numbers

        symbol = self.element.text().strip()
        if symbol not in atomic_numbers or symbol == "X":
            return f"{symbol!r} is not an element." if symbol else "Type an element."
        s = self.structure
        if s is None:
            return "Open a crystal first."
        points = self.positions()
        if not points:
            if self.sites:
                return "Every site of this type is taken."
            return "No sites were found here. Tick At coordinates to place by position."
        if self.manual.isChecked() and len(s):
            d = np.asarray(s.positions) - np.asarray(points[0])
            if s.has_cell:
                d = _minimum_image(d, np.array(s.cell, float))
            nearest = float(np.sqrt(np.einsum("ij,ij->i", d, d).min()))
            if nearest < PointDefect.MIN_DISTANCE:
                return f"That is {nearest:.2f} Å from an atom: too close."
        return ""

    def step_for(self):
        """The pipeline step for what the preview shows, or None."""
        if self.problem():
            return None
        points = self.positions()
        if self.manual.isChecked():
            x, y, z = points[0]
            label = f"{x:.3f}, {y:.3f}, {z:.3f}"
        else:
            kinds = {self.sites[k].kind for k in self.chosen()}
            label = next(iter(kinds)) if len(kinds) == 1 else "mixed sites"
        return PointDefect("interstitial", (), self.element.text().strip(), tuple(points), label)

    # ------------------------------------------------------------------ drawing
    def view_style(self, style: Style) -> Style:
        """The style to draw with while the panel is open: the user's, with the atoms
        small enough to see the voids. Never stored, so closing the panel is enough
        to get the usual picture back."""
        if not self.see_inside.isChecked():
            return style
        mode = "ball-and-stick" if style.mode == "space-filling" else style.mode
        return replace(style, mode=mode, atom_scale=min(style.atom_scale, SEE_INSIDE_SCALE))

    def markers(self, style: Style) -> SphereBatch | None:
        if self.manual.isChecked():
            shown = [k for k in range(len(self.sites)) if not self.occupied[k]]
        else:
            shown = self.candidates()
        if not shown:
            return None
        order = sorted(set(self.kinds))
        centres = np.array([self.sites[k].position for k in shown])
        colors = np.array([(*KIND_COLORS[order.index(self.kinds[k]) % len(KIND_COLORS)], 1.0)
                           for k in shown])  # fmt: skip
        sizes = np.full(len(shown), MARKER_RADIUS)
        if self.current in shown and not self.manual.isChecked():
            sizes[shown.index(self.current)] *= CURRENT_SCALE
        return SphereBatch(centres, sizes, colors, np.array(shown), role="site")

    def preview(self, style: Style) -> SphereBatch | None:
        from ase.data import atomic_numbers

        symbol = self.element.text().strip()
        points = self.positions()
        if not points or symbol not in atomic_numbers or symbol == "X":
            return None
        numbers = np.full(len(points), atomic_numbers[symbol])
        colors = np.array(element_colors(numbers, style.color_scheme), float)
        colors[:, :3] += (1.0 - colors[:, :3]) * GHOST_WHITEN
        return SphereBatch(np.array(points), preview_radii(numbers, style), colors,
                           np.full(len(points), -1), role="preview")  # fmt: skip

    def _describe(self) -> None:
        cands = self.candidates()
        problem = self.problem()
        manual = self.manual.isChecked()
        self.place_button.setEnabled(not problem)
        for widget in (self.previous, self.next):
            widget.setEnabled(len(cands) > 1 and not manual)
        for widget in (self.target, self.fill):
            widget.setEnabled(not manual)
        self.spacing.setEnabled(self.fill.isChecked() and not manual)
        count = len(self.positions()) if not problem else 0
        self.place_button.setText(f"Place {count}" if count > 1 else "Place")
        if manual:
            self.where.setText("At the coordinates above")
        elif self.current is not None and self.current in cands:
            site = self.sites[self.current]
            self.where.setText(f"{site.label} · {cands.index(self.current) + 1} of {len(cands)}")
        else:
            self.where.setText("No free site")
        if problem:
            self.summary.setText(theme.span(problem, "error"))
        elif count > 1:
            symbol = self.element.text().strip()
            self.summary.setText(f"Would add <b>{count}</b> {symbol}, on {count} of "
                                 f"{len(cands)} free sites.")  # fmt: skip
        else:
            self.summary.setText("")
