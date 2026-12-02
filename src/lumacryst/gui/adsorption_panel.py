"""Adsorption Sites panel (D04, D06, D07): show site markers, filter them by type,
and place adsorbates by clicking a marker."""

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
    QLabel,
    QVBoxLayout,
    QWidget,
)

from lumacryst.builders.adsorption import (
    ACAT_SURFACES,
    ADSORBATES,
    DEFAULT_HEIGHTS,
    SITE_COLORS,
    SITE_KINDS,
    SITE_LABELS,
    Site,
    SiteError,
    find_sites,
    substrate_mask,
)
from lumacryst.visual.build import Style, atom_radii
from lumacryst.visual.scene import SphereBatch

MARKER_RADIUS = 0.24  # Å
MARKER_CLEARANCE = 0.18  # Å above the atom surfaces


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

    changed = Signal()  # filters changed: markers must be redrawn

    def __init__(self, parent=None):
        super().__init__("Adsorption Sites", parent)
        self.setObjectName("AdsorptionPanel")
        self.sites: list[Site] = []
        self.occupied: np.ndarray = np.zeros(0, bool)
        self.structure = None

        body = QWidget()
        lay = QVBoxLayout(body)
        self.info = QLabel()
        self.info.setWordWrap(True)
        lay.addWidget(self.info)

        self.engine = QComboBox()
        self.engine.addItem("LumaCryst (any slab)", ("lumacryst", None))
        for facet in ACAT_SURFACES:
            self.engine.addItem(f"ACAT: {facet}", ("acat", facet))
        self.engine.setToolTip(
            "LumaCryst finds sites on any slab without knowing the facet.\n"
            "ACAT needs the facet and gives ACAT's own site labels."
        )
        self.engine.currentIndexChanged.connect(lambda _i: self.recompute(self.structure))
        form = QFormLayout()
        form.addRow("Engine", self.engine)
        lay.addLayout(form)

        self.kind_box = QGroupBox("Show sites")
        kind_lay = QVBoxLayout(self.kind_box)
        self.kind_checks: dict[str, QCheckBox] = {}
        for kind in SITE_KINDS:
            cb = QCheckBox(SITE_LABELS[kind])
            cb.setIcon(_swatch(SITE_COLORS[kind]))
            cb.setChecked(True)
            cb.toggled.connect(lambda _on: self.changed.emit())
            kind_lay.addWidget(cb)
            self.kind_checks[kind] = cb
        self.morph_checks: dict[str, QCheckBox] = {}
        for m, text in (("terrace", "Terrace sites"), ("step", "Step sites")):
            cb = QCheckBox(text)
            cb.setChecked(True)
            cb.toggled.connect(lambda _on: self.changed.emit())
            kind_lay.addWidget(cb)
            self.morph_checks[m] = cb
        self.show_occupied = QCheckBox("Show occupied sites")
        self.show_occupied.toggled.connect(lambda _on: self.changed.emit())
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
        pform.addRow("Adsorbate", self.adsorbate)
        pform.addRow("Height", self.auto_height)
        pform.addRow("", self.height)
        pform.addRow("Rotation", self.rotation)
        lay.addWidget(place)

        hint = QLabel(
            "<span style='color:#5a6170'>Click a marker in the view to place the adsorbate "
            "there. Ctrl+Z undoes.</span>"
        )
        hint.setWordWrap(True)
        lay.addWidget(hint)
        lay.addStretch(1)
        self.setWidget(body)
        self.setMinimumWidth(240)

    # ------------------------------------------------------------------ sites
    def recompute(self, structure) -> None:
        self.structure = structure
        self.sites, self.occupied = [], np.zeros(0, bool)
        if structure is None:
            self.info.setText("Open a slab to see its adsorption sites.")
            self.changed.emit()
            return
        engine, facet = self.engine.currentData()
        try:
            self.sites = find_sites(structure, engine=engine, surface=facet)
        except SiteError as e:
            self.info.setText(f"<span style='color:#b35c00'>{e}</span>")
            self.changed.emit()
            return
        self.occupied = self._occupied(structure)
        counts = Counter(s.kind for s in self.sites)
        for kind, cb in self.kind_checks.items():
            n = counts.get(kind, 0)
            cb.setText(f"{SITE_LABELS[kind]}  ({n})")
            cb.setVisible(n > 0)
        has_steps = any(s.morphology == "step" for s in self.sites)
        for cb in self.morph_checks.values():
            cb.setVisible(has_steps)
        free = int((~self.occupied).sum())
        self.info.setText(
            f"<b>{len(self.sites)}</b> sites on the top surface"
            + (f", {len(self.sites) - free} occupied" if free < len(self.sites) else "")
            + "."
        )
        self.changed.emit()

    def _occupied(self, structure) -> np.ndarray:
        """A site is occupied when an adsorbate atom sits above it (within 0.9 Å sideways)."""
        ads = structure.positions[~substrate_mask(structure)]
        occ = np.zeros(len(self.sites), bool)
        if len(ads) == 0:
            return occ
        cell = structure.cell
        images = [i * cell[0] + j * cell[1] for i in (-1, 0, 1) for j in (-1, 0, 1)]
        ext = np.concatenate([ads + im for im in images])
        for k, s in enumerate(self.sites):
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
        radii = atom_radii(np.asarray(s.numbers), style)
        centres, colors = [], []
        for k in idx:
            site = self.sites[k]
            n = np.asarray(site.normal)
            p = np.asarray(site.position)
            lift = 0.0
            for a in site.atoms:
                rel = p - s.positions[a]
                lateral = np.linalg.norm(rel - (rel @ n) * n)
                r = float(radii[a])
                if lateral < r:
                    lift = max(lift, np.sqrt(r * r - lateral * lateral) - rel @ n)
            centres.append(p + n * (lift + MARKER_CLEARANCE + MARKER_RADIUS * 0.5))
            colors.append((*SITE_COLORS[site.kind], 1.0))
        n_vis = len(idx)
        return SphereBatch(
            np.array(centres), np.full(n_vis, MARKER_RADIUS), np.array(colors), np.array(idx),
            role="site",
        )  # fmt: skip

    def height_for(self, kind: str) -> float:
        if self.auto_height.isChecked():
            return DEFAULT_HEIGHTS.get(kind, 1.5)
        return self.height.value()
