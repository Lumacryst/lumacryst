"""Adsorption Sites panel (D04, D06, D07): show site markers, filter them by type,
and place adsorbates with a live preview.

The panel is a *live session*: what Place would add is always drawn in the main
view as pale atoms, on the site the arrow buttons (or a click on a marker) chose,
or on every site a fill would take. Nothing changes in the structure until Place
is pressed, and each Place is one step that Undo takes back.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDockWidget,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from lumacryst.builders.adsorption import (
    ADSORBATES,
    DEFAULT_HEIGHTS,
    SITE_COLORS,
    SITE_KINDS,
    SITE_LABELS,
    SUBSURFACE_KINDS,
    Site,
    SiteError,
    find_sites,
    make_adsorbate,
    spaced_sites,
    substrate_mask,
)
from lumacryst.gui import theme
from lumacryst.pipeline.steps import AddAdlayer, AddAdsorbate
from lumacryst.visual.build import Style, atom_radii, preview_radii
from lumacryst.visual.elements import element_colors
from lumacryst.visual.scene import SphereBatch

MARKER_RADIUS = 0.24  # Å
MARKER_CLEARANCE = 0.18  # Å above the atom surfaces
CURRENT_SCALE = 1.7  # the chosen site's marker, relative to the others
GHOST_WHITEN = 0.45  # how far preview atoms are faded toward white


def _swatch(rgb) -> QIcon:
    pm = QPixmap(14, 14)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setBrush(QColor.fromRgbF(*rgb))
    p.setPen(QColor(0, 0, 0, 60))
    p.drawEllipse(1, 1, 12, 12)
    p.end()
    return QIcon(pm)


class AdsorptionPanel(QDockWidget):
    """Right-hand dock. The main window asks it for markers and placement settings."""

    changed = Signal()  # filters, settings or the chosen site changed: redraw
    place_requested = Signal()  # Place pressed: the main window applies step_for()
    clear_requested = Signal()  # Clear Adsorbates pressed

    def __init__(self, parent=None):
        super().__init__("Adsorption Sites", parent)
        self.setObjectName("AdsorptionPanel")
        self.sites: list[Site] = []
        self.occupied: np.ndarray = np.zeros(0, bool)
        self.structure = None
        #: Index of the site the preview sits on (the start site of a fill).
        self.current: int | None = None

        body = QWidget()
        lay = QVBoxLayout(body)
        self.info = QLabel()
        self.info.setWordWrap(True)
        lay.addWidget(self.info)

        # which face, and at the surface or below it (R46)
        self.face = QComboBox()
        self.face.addItem("Top face", "top")
        self.face.addItem("Bottom face", "bottom")
        self.depth = QComboBox()
        self.depth.addItem("At the surface", "surface")
        self.depth.addItem("First subsurface (between layers 1 and 2)", "subsurface")
        self.depth.setToolTip("Subsurface sites are the octahedral and tetrahedral voids "
                              "between the first and second layers, named by the surface "
                              "site above them; an atom placed there sits in the void")  # fmt: skip
        where = QFormLayout()
        where.addRow("Face", self.face)
        where.addRow("Where", self.depth)
        lay.addLayout(where)
        self.face.currentIndexChanged.connect(lambda _i: self.recompute(self.structure))
        self.depth.currentIndexChanged.connect(lambda _i: self.recompute(self.structure))

        self.kind_box = QGroupBox("Show sites")
        kind_lay = QVBoxLayout(self.kind_box)
        self.kind_checks: dict[str, QCheckBox] = {}
        for kind in SITE_KINDS:
            cb = QCheckBox(SITE_LABELS[kind])
            cb.setIcon(_swatch(SITE_COLORS[kind]))
            cb.setChecked(True)
            cb.toggled.connect(lambda _on: self._settings_changed())
            kind_lay.addWidget(cb)
            self.kind_checks[kind] = cb
        self.morph_checks: dict[str, QCheckBox] = {}
        for m, text in (("terrace", "Terrace sites"), ("step", "Step sites"),
                        ("vertex", "Vertex sites"), ("edge", "Edge sites"),
                        ("facet", "Facet sites")):  # fmt: skip
            cb = QCheckBox(text)
            cb.setChecked(True)
            cb.toggled.connect(lambda _on: self._settings_changed())
            kind_lay.addWidget(cb)
            self.morph_checks[m] = cb
        self.show_occupied = QCheckBox("Show occupied sites")
        self.show_occupied.toggled.connect(lambda _on: self._settings_changed())
        kind_lay.addWidget(self.show_occupied)
        lay.addWidget(self.kind_box)

        place = QGroupBox("Place adsorbate")
        pform = QFormLayout(place)
        self.adsorbate = QComboBox()
        self.adsorbate.addItems(list(ADSORBATES))
        self.adsorbate.setCurrentText("CO")
        self.auto_height = QCheckBox("Default for each site type")
        self.auto_height.setChecked(True)
        self.height = QDoubleSpinBox()
        self.height.setRange(0.3, 6.0)
        self.height.setSingleStep(0.05)
        self.height.setSuffix(" Å")
        self.height.setValue(1.8)
        self.height.setEnabled(False)
        self.auto_height.toggled.connect(lambda on: self.height.setEnabled(not on))
        self.rotation = QDoubleSpinBox()
        self.rotation.setRange(-180.0, 180.0)
        self.rotation.setSingleStep(15.0)
        self.rotation.setSuffix(" °")
        self.target = QComboBox()
        self.target.setToolTip("Which sites the arrows step through and a fill takes")
        self.fill = QCheckBox("Fill every free site of this type")
        self.spacing = QDoubleSpinBox()
        self.spacing.setRange(0.0, 20.0)
        self.spacing.setSingleStep(0.25)
        self.spacing.setSuffix(" Å")
        self.spacing.setSpecialValueText("No minimum")
        self.spacing.setToolTip(
            "Leave out sites closer than this to an adsorbate, for a partial layer. "
            "The arrows then shift the layer to its other registries."
        )
        self.spacing.setEnabled(False)
        self.fill.toggled.connect(self.spacing.setEnabled)
        pform.addRow("Adsorbate", self.adsorbate)
        pform.addRow("Height", self.auto_height)
        pform.addRow("", self.height)
        pform.addRow("Rotation", self.rotation)
        pform.addRow("Site type", self.target)
        pform.addRow("", self.fill)
        pform.addRow("Keep apart", self.spacing)

        self.previous = QToolButton()
        self.previous.setArrowType(Qt.ArrowType.LeftArrow)
        self.previous.setToolTip("Previous site (Left arrow)")
        self.next = QToolButton()
        self.next.setArrowType(Qt.ArrowType.RightArrow)
        self.next.setToolTip("Next site (Right arrow)")
        self.where = QLabel()
        self.where.setAlignment(Qt.AlignmentFlag.AlignCenter)
        cycle = QHBoxLayout()
        cycle.addWidget(self.previous)
        cycle.addWidget(self.where, 1)
        cycle.addWidget(self.next)
        pform.addRow(cycle)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        pform.addRow(self.summary)
        self.place_button = QPushButton("Place")
        self.place_button.setToolTip("Add what the preview shows (Enter)")
        self.done_button = QPushButton("Done")
        self.done_button.setToolTip("Close this panel and remove the preview")
        buttons = QHBoxLayout()
        buttons.addWidget(self.place_button, 1)
        buttons.addWidget(self.done_button)
        pform.addRow(buttons)
        self.clear_button = QPushButton("Clear Adsorbates")
        self.clear_button.setToolTip(
            "Remove every adsorbate from the surface, leaving the slab or particle "
            "(one step, which Undo takes back)"
        )
        pform.addRow(self.clear_button)
        lay.addWidget(place)

        self.previous.clicked.connect(lambda: self.step(-1))
        self.next.clicked.connect(lambda: self.step(+1))
        self.place_button.clicked.connect(self.place_requested.emit)
        self.clear_button.clicked.connect(self.clear_requested.emit)
        self.done_button.clicked.connect(self.close)
        for box in (self.adsorbate, self.target):
            box.currentIndexChanged.connect(lambda _i: self._settings_changed())
        for spin in (self.height, self.rotation, self.spacing):
            spin.valueChanged.connect(lambda _v: self._settings_changed())
        for check in (self.auto_height, self.fill):
            check.toggled.connect(lambda _on: self._settings_changed())
        self.changed.connect(self._describe)

        hint = QLabel(theme.span(
            "The pale atoms are a preview. Step through the sites with the arrows, or "
            "click a marker to move the preview there and click it again to place. "
            "Ctrl+Z undoes."
        ))  # fmt: skip
        hint.setWordWrap(True)
        lay.addWidget(hint)
        lay.addStretch(1)
        self.setWidget(body)
        self.setMinimumWidth(260)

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
        before = [s.position for s in self.sites]
        self.structure = structure
        self.sites, self.occupied = [], np.zeros(0, bool)
        if structure is None:
            self.current = None
            self.info.setText("Open a slab to see its adsorption sites.")
            self.changed.emit()
            return
        face, depth = self.face.currentData(), self.depth.currentData()
        try:
            self.sites = find_sites(structure, face=face, depth=depth)
        except SiteError as e:
            self.info.setText(theme.span(str(e), "error"))
            self.current = None
            self.changed.emit()
            return
        now = [s.position for s in self.sites]
        if len(now) != len(before) or not np.allclose(now, before, atol=1e-6):
            self.current = None  # another surface: its site numbers mean nothing here
        self.occupied = self._occupied(structure)
        counts = Counter(s.kind for s in self.sites)
        free_of = Counter(s.kind for s, taken in zip(self.sites, self.occupied, strict=True)
                          if not taken)  # fmt: skip
        for kind, cb in self.kind_checks.items():
            n = counts.get(kind, 0)
            left = free_of.get(kind, 0)
            cb.setText(f"{SITE_LABELS[kind]}  ({n})" if left == n
                       else f"{SITE_LABELS[kind]}  ({left} free of {n})")  # fmt: skip
            cb.setVisible(n > 0)
        morphologies = {s.morphology for s in self.sites}
        for m, cb in self.morph_checks.items():
            cb.setVisible(len(morphologies) > 1 and m in morphologies)
        particle = bool(morphologies & {"vertex", "edge", "facet"})
        for cb in self.morph_checks.values():  # a subsurface site's "morphology" is a name
            cb.setVisible(cb.isVisible() and depth == "surface")
        free = int((~self.occupied).sum())
        where = ("particle" if particle
                 else f"{face} surface" if depth == "surface"
                 else f"first subsurface layer, below the {face} face")  # fmt: skip
        self.info.setText(
            f"<b>{len(self.sites)}</b> sites "
            + ("in the " if depth == "subsurface" else "on the ")
            + where
            + (f", {len(self.sites) - free} occupied" if free < len(self.sites) else "")
            + "."
        )
        wanted = self.target.currentData()
        self.target.blockSignals(True)
        self.target.clear()
        self.target.addItem("Any shown type", None)
        for kind in SITE_KINDS:
            if counts.get(kind):
                self.target.addItem(f"{SITE_LABELS[kind]}  ({free_of.get(kind, 0)} free)", kind)
        self.target.setCurrentIndex(max(0, self.target.findData(wanted)))
        self.target.blockSignals(False)
        self._keep_current(after_placing=True)
        self.changed.emit()

    # ------------------------------------------------------------------ live session
    def candidates(self) -> list[int]:
        """Free, shown sites of the chosen type: what the arrows step through."""
        kind = self.target.currentData()
        shown = (k for k in self.visible_indices() if not self.occupied[k])
        return [k for k in shown if kind is None or self.sites[k].kind == kind]

    def _keep_current(self, after_placing: bool = False) -> None:
        """Keep the preview on a site that can still be used. After a placement the
        site just filled is gone, and the preview moves on to the one after it, so
        pressing Place again and again walks along the surface."""
        cands = self.candidates()
        if not cands:
            self.current = None
        elif self.current not in cands:
            later = [k for k in cands if self.current is not None and k > self.current]
            self.current = later[0] if (after_placing and later) else cands[0]

    def _settings_changed(self) -> None:
        self._keep_current()
        self.changed.emit()

    def step(self, delta: int) -> None:
        """Move the preview to the next (+1) or previous (-1) candidate site."""
        cands = self.candidates()
        if not cands:
            return
        at = cands.index(self.current) if self.current in cands else -1 if delta > 0 else 0
        self.current = cands[(at + delta) % len(cands)]
        self.changed.emit()

    def pick(self, index: int) -> bool:
        """A marker was clicked. Returns True when that should place: it was already
        the previewed site. Otherwise the preview moves there."""
        if not 0 <= index < len(self.sites) or self.occupied[index]:
            return False
        if index == self.current:
            return True
        kind = self.target.currentData()
        if kind is not None and self.sites[index].kind != kind:
            self.target.blockSignals(True)  # follow the click to its site type
            self.target.setCurrentIndex(max(0, self.target.findData(self.sites[index].kind)))
            self.target.blockSignals(False)
        self.current = index
        self.changed.emit()
        return False

    def chosen(self) -> list[int]:
        """The sites Place would use: the previewed one, or the whole fill."""
        cands = self.candidates()
        if self.current is None or self.current not in cands:
            return []
        if not self.fill.isChecked():
            return [self.current]
        s = self.structure
        return spaced_sites(
            self.sites, cands, minimum=self.spacing.value(),
            cell=s.cell if s.has_cell else None, pbc=s.pbc if s.has_cell else (False,) * 3,
            taken=np.flatnonzero(self.occupied), start=cands.index(self.current),
        )  # fmt: skip

    def step_for(self):
        """The pipeline step for what the preview shows, or None when it shows nothing."""
        chosen = self.chosen()
        if not chosen:
            return None
        name = self.adsorbate.currentText()
        sites = [self.sites[k] for k in chosen]
        if len(sites) == 1:
            site = sites[0]
            return AddAdsorbate(name, site.position, site.normal, self.height_for(site.kind),
                                self.rotation.value(), site=site.kind)  # fmt: skip
        kinds = {s.kind for s in sites}
        where = f"{next(iter(kinds))} sites" if len(kinds) == 1 else "sites"
        return AddAdlayer(
            species=(name,) * len(sites),
            positions=tuple(s.position for s in sites),
            normals=tuple(s.normal for s in sites),
            heights=tuple(self.height_for(s.kind) for s in sites),
            label=f"Add {len(sites)} {name} at {where}",
            rotation=self.rotation.value(),
        )

    def preview(self, style: Style) -> SphereBatch | None:
        """The atoms Place would add, faded so they read as not yet there."""
        chosen = self.chosen()
        if not chosen or self.structure is None:
            return None
        mol = make_adsorbate(self.adsorbate.currentText())
        if self.rotation.value():
            mol.rotate(self.rotation.value(), (0, 0, 1))
        upright = mol.positions.copy()
        centres = []
        for k in chosen:
            site = self.sites[k]
            n = np.asarray(site.normal, float)
            n = n / np.linalg.norm(n)
            if np.allclose(n, (0, 0, 1)):
                rotated = upright
            else:
                turned = mol.copy()
                turned.rotate((0, 0, 1), n)
                rotated = turned.positions
            centres.append(rotated + np.asarray(site.position) + self.height_for(site.kind) * n)
        numbers = np.tile(mol.numbers, len(chosen))
        colors = np.array(element_colors(numbers, style.color_scheme), float)
        colors[:, :3] += (1.0 - colors[:, :3]) * GHOST_WHITEN
        return SphereBatch(
            np.concatenate(centres), preview_radii(numbers, style), colors,
            np.full(len(numbers), -1), role="preview",
        )  # fmt: skip

    def _describe(self) -> None:
        """Say where the preview is and what Place would do."""
        cands = self.candidates()
        chosen = self.chosen()
        ready = bool(chosen)
        self.place_button.setEnabled(ready)
        self.previous.setEnabled(len(cands) > 1)
        self.next.setEnabled(len(cands) > 1)
        if not ready:
            self.where.setText("No free site")
            self.summary.setText(
                theme.span("Every site shown is taken. Show more site types above, or "
                           "undo a placement.") if self.sites else ""
            )  # fmt: skip
            return
        site = self.sites[self.current]
        self.where.setText(f"{site.label} · {cands.index(self.current) + 1} of {len(cands)}")
        name = self.adsorbate.currentText()
        if len(chosen) == 1 and not self.fill.isChecked():
            self.place_button.setText("Place")
            self.summary.setText("")
            return
        self.place_button.setText(f"Place {len(chosen)}")
        text = f"Would add <b>{len(chosen)}</b> {name}, on {len(chosen)} of {len(cands)} free sites"
        if all(s.morphology in ("terrace", "step") for s in self.sites):
            # One adsorbate per on-top site is a monolayer, as in the coverage tool (D08).
            tops = max(1, sum(1 for s in self.sites if s.kind == "ontop"))
            text += f". Adds {len(chosen) / tops:.2f} ML"
        self.summary.setText(text + ".")

    def _occupied(self, structure) -> np.ndarray:
        """A site is occupied when an adsorbate atom sits above it (within 0.9 Å sideways),
        or, for a subsurface site, when an atom that is not the host's sits in its void
        (within 0.8 Å)."""
        occ = np.zeros(len(self.sites), bool)
        if not self.sites:
            return occ
        normal = np.asarray(self.sites[0].normal, float)
        try:
            ads = structure.positions[~substrate_mask(structure, normal)]
        except SiteError:
            ads = np.zeros((0, 3))
        from lumacryst.builders.adsorption import _METALLOID_AND_NONMETAL

        numbers = np.asarray(structure.numbers)
        light = np.isin(numbers, list(_METALLOID_AND_NONMETAL))
        guests = structure.positions[light] if (~light).any() else np.zeros((0, 3))
        cell = structure.cell if structure.has_cell else np.zeros((3, 3))
        images = [i * cell[0] + j * cell[1] for i in (-1, 0, 1) for j in (-1, 0, 1)]
        ext = np.concatenate([ads + im for im in images]) if len(ads) else ads
        inside = np.concatenate([guests + im for im in images]) if len(guests) else guests
        for k, s in enumerate(self.sites):
            if s.kind in SUBSURFACE_KINDS:
                if len(inside):
                    occ[k] = bool(np.linalg.norm(inside - np.asarray(s.position), axis=1).min()
                                  < 0.8)  # fmt: skip
                continue
            if not len(ext):
                continue
            n = np.asarray(s.normal)
            rel = ext - np.asarray(s.position)
            up = rel @ n
            lateral = np.linalg.norm(rel - np.outer(up, n), axis=1)
            occ[k] = bool(np.any((up > 0.3) & (up < 3.5) & (lateral < 0.9)))
        return occ

    def visible_indices(self) -> list[int]:
        out = []
        for k, s in enumerate(self.sites):
            if not self.kind_checks[s.kind].isChecked():
                continue
            if not self.morph_checks.get(s.morphology, self.morph_checks["terrace"]).isChecked():
                continue
            if self.occupied[k] and not self.show_occupied.isChecked():
                continue
            out.append(k)
        return out

    def markers(self, style: Style) -> SphereBatch | None:
        """Marker spheres resting just above the atoms that form each visible site."""
        idx = self.visible_indices()
        if not idx or self.structure is None:
            return None
        s = self.structure
        radii = atom_radii(np.asarray(s.numbers), style, s)  # as the atoms are drawn
        centres, colors = [], []
        for k in idx:
            site = self.sites[k]
            n = np.asarray(site.normal)
            p = np.asarray(site.position)
            if site.kind in SUBSURFACE_KINDS:  # in the void itself, between the layers
                centres.append(p)
                colors.append((*SITE_COLORS[site.kind], 1.0))
                continue
            lift = 0.0
            for a in site.atoms:
                rel = p - s.positions[a]
                lateral = np.linalg.norm(rel - (rel @ n) * n)
                r = float(radii[a])
                if lateral < r:
                    lift = max(lift, np.sqrt(r * r - lateral * lateral) - rel @ n)
            centres.append(p + n * (lift + MARKER_CLEARANCE + MARKER_RADIUS * 0.5))
            colors.append((*SITE_COLORS[site.kind], 1.0))
        sizes = np.full(len(idx), MARKER_RADIUS)
        if self.current in idx:
            sizes[idx.index(self.current)] *= CURRENT_SCALE
        return SphereBatch(np.array(centres), sizes, np.array(colors), np.array(idx), role="site")

    def height_for(self, kind: str) -> float:
        if self.auto_height.isChecked():
            return DEFAULT_HEIGHTS.get(kind, 1.5)
        return self.height.value()
