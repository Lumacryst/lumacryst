"""Display options (E05, E06, E10): polyhedra, lattice planes and labels. Changes show
at once; everything is part of the style, so it is saved with the project."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

LABEL_MODES = (("Element and number (Ti3)", "element+number"), ("Element (Ti)", "element"),
               ("Number (3)", "number"))  # fmt: skip


class DisplayOptionsDialog(QDialog):
    def __init__(self, main):
        super().__init__(main)
        self.main = main
        self.setWindowTitle("Display Options")
        self.resize(460, 420)
        self.tabs = QTabWidget()
        self.tabs.addTab(self._polyhedra_tab(), "Polyhedra")
        self.tabs.addTab(self._planes_tab(), "Lattice Planes")
        self.tabs.addTab(self._labels_tab(), "Labels")
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        bb.rejected.connect(self.close)
        lay = QVBoxLayout(self)
        lay.addWidget(self.tabs)
        lay.addWidget(bb)
        self.sync()

    # ------------------------------------------------------------------ polyhedra
    def _polyhedra_tab(self) -> QWidget:
        self.poly_on = QCheckBox("Show coordination polyhedra")
        self.poly_on.toggled.connect(lambda on: self.main.set_style(show_polyhedra=on))
        self.centers = QListWidget()
        self.centers.itemChanged.connect(lambda _i: self._centers_changed())
        self.poly_auto = QLabel()
        self.poly_auto.setWordWrap(True)
        self.opacity = QDoubleSpinBox()
        self.opacity.setRange(0.05, 1.0)
        self.opacity.setSingleStep(0.05)
        self.opacity.valueChanged.connect(lambda v: self.main.set_style(polyhedra_opacity=v))
        self.edges = QCheckBox("Draw edges")
        self.edges.toggled.connect(lambda on: self.main.set_style(polyhedra_edges=on))
        auto = QPushButton("Automatic Centres")
        auto.clicked.connect(lambda: self.main.set_style(polyhedra_centers=()) or self.sync())
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.addWidget(self.poly_on)
        lay.addWidget(QLabel("Central atoms (polyhedra are drawn around them):"))
        lay.addWidget(self.centers, 1)
        lay.addWidget(self.poly_auto)
        form = QFormLayout()
        form.addRow("Opacity", self.opacity)
        lay.addLayout(form)
        row = QHBoxLayout()
        row.addWidget(self.edges)
        row.addStretch(1)
        row.addWidget(auto)
        lay.addLayout(row)
        return w

    def _centers_changed(self) -> None:
        chosen = tuple(self.centers.item(k).text() for k in range(self.centers.count())
                       if self.centers.item(k).checkState() == Qt.CheckState.Checked)  # fmt: skip
        self.main.set_style(polyhedra_centers=chosen, show_polyhedra=True)
        self.sync()

    # ------------------------------------------------------------------ planes
    def _planes_tab(self) -> QWidget:
        self.h, self.k, self.l = (self._index_box() for _ in range(3))
        self.k.setValue(1)
        self.l.setValue(1)
        self.h.setValue(1)
        self.distance = QDoubleSpinBox()
        self.distance.setRange(-10.0, 10.0)
        self.distance.setSingleStep(0.25)
        self.distance.setValue(1.0)
        self.distance.setSuffix(" × d")
        add = QPushButton("Add")
        add.clicked.connect(self.add_plane)
        # Look before adding: the plane is drawn while this is down, and follows the
        # numbers; nothing is added to the list until Add.
        self.preview = QPushButton("Preview")
        self.preview.setCheckable(True)
        self.preview.setToolTip("Show this plane in the view without adding it to the list")
        self.preview.toggled.connect(self._show_preview)
        for box in (self.h, self.k, self.l, self.distance):
            box.valueChanged.connect(self._show_preview)
        self.through = QPushButton("Through Selected Atoms")
        self.through.setToolTip(
            "Set (h k l) and the distance to the lattice plane that best passes through "
            "the atoms selected in the view (three or more)"
        )
        self.through.clicked.connect(lambda: self.through_selection())
        self.through_note = QLabel("")
        self.through_note.setWordWrap(True)
        row = QHBoxLayout()
        for label, box in (("h", self.h), ("k", self.k), ("l", self.l)):
            row.addWidget(QLabel(label))
            row.addWidget(box)
        row.addWidget(QLabel("distance"))
        row.addWidget(self.distance)
        row.addWidget(self.preview)
        row.addWidget(add)
        second = QHBoxLayout()
        second.addWidget(self.through)
        second.addWidget(self.through_note, 1)
        self.planes = QTableWidget(0, 3)
        self.planes.setHorizontalHeaderLabels(["(h k l)", "Distance", "d (Å)"])
        self.planes.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.planes.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.planes.verticalHeader().setVisible(False)
        remove = QPushButton("Remove")
        remove.clicked.connect(self.remove_planes)
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.addLayout(row)
        lay.addLayout(second)
        lay.addWidget(QLabel("Distance from the origin in units of the interplanar spacing d; "
                             "the plane is drawn inside the displayed cells."))  # fmt: skip
        lay.addWidget(self.planes, 1)
        lay.addWidget(remove, 0, Qt.AlignmentFlag.AlignRight)
        return w

    @staticmethod
    def _index_box() -> QSpinBox:
        box = QSpinBox()
        box.setRange(-12, 12)
        return box

    def typed_plane(self):
        """(h, k, l, distance) as the boxes have it, or None for (0 0 0)."""
        hkl = (self.h.value(), self.k.value(), self.l.value())
        return (*hkl, float(self.distance.value())) if any(hkl) else None

    def _show_preview(self, *_) -> None:
        """Draw the typed plane while Preview is down; it is not in the list."""
        plane = self.typed_plane() if self.preview.isChecked() else None
        self.main.preview_plane(plane)

    def through_selection(self, indices=None) -> bool:
        """Set the boxes to the lattice plane through the selected atoms, and show it."""
        from ase.geometry import find_mic

        from lumacryst.analysis.slices import plane_through
        from lumacryst.gui import theme

        data = self.main.data
        if data is None or data.structure is None:
            return False
        structure = data.structure
        clicked = None
        if indices is None:
            order = getattr(self.main, "_selection_order", None) or sorted(self.main.selection)
            indices = list(order)
            # atoms selected by a click are taken where they were clicked: two corners
            # of the cell are one atom, and only the click says which was meant
            if getattr(self.main, "_picked", None):
                clicked = [p for _, p in self.main.picked_points(indices)]
        try:
            found = plane_through(structure, indices, points=clicked)
        except ValueError as e:
            self.through_note.setText(theme.span(str(e).capitalize() + ".", "error"))
            return False
        if clicked is not None:
            distance = found.level
        else:
            # The distance that puts the plane through these very atoms, as they are
            # drawn (wrapped into the cell), not through an equivalent plane a lattice
            # vector away.
            cell = np.asarray(structure.cell, float)
            positions = np.asarray(structure.positions, float)[[int(i) for i in indices]]
            steps, _ = find_mic(positions - positions[0], cell, pbc=True)
            first = (positions[0] @ np.linalg.inv(cell)) % 1.0
            fractional = first + steps @ np.linalg.inv(cell)
            hkl = np.asarray(found.plane.hkl, float)
            distance = float(np.mean(fractional @ hkl))
        boxes = (self.h, self.k, self.l, self.distance)
        for box in boxes:
            box.blockSignals(True)
        for box, value in zip((self.h, self.k, self.l), found.plane.hkl, strict=True):
            box.setValue(int(value))
        self.distance.setValue(distance)
        for box in boxes:
            box.blockSignals(False)
        h, k, l_ = found.plane.hkl
        note = f"({h} {k} {l_}) at {distance:.3f} d"
        if found.angle > 0.05:
            note += f", {found.angle:.1f}° from the plane through the atoms"
        self.through_note.setText(theme.span(note + ". Add keeps it."))
        self.preview.setChecked(True)
        self._show_preview()
        return True

    def add_plane(self) -> bool:
        plane = self.typed_plane()
        if plane is None:
            return False
        self.preview.setChecked(False)  # it is a real plane now
        self.main.set_style(planes=(*self.main.style_.planes, plane))
        self.sync()
        return True

    def done(self, result: int) -> None:
        self.main.preview_plane(None)  # a preview does not outlive the window
        super().done(result)

    def remove_planes(self) -> None:
        rows = {i.row() for i in self.planes.selectedIndexes()}
        planes = tuple(p for r, p in enumerate(self.main.style_.planes) if r not in rows)
        self.main.set_style(planes=planes)
        self.sync()

    # ------------------------------------------------------------------ labels
    def _labels_tab(self) -> QWidget:
        self.labels_on = QCheckBox("Show atom labels")
        self.labels_on.toggled.connect(lambda on: self.main.set_style(show_labels=on))
        self.label_mode = QComboBox()
        for text, mode in LABEL_MODES:
            self.label_mode.addItem(text, mode)
        self.label_mode.currentIndexChanged.connect(
            lambda _i: self.main.set_style(label_mode=self.label_mode.currentData())
        )
        self.label_size = QDoubleSpinBox()
        self.label_size.setRange(0.1, 3.0)
        self.label_size.setSingleStep(0.05)
        self.label_size.setSuffix(" Å")
        self.label_size.valueChanged.connect(lambda v: self.main.set_style(label_size=v))
        self.axes_on = QCheckBox("Show the axis triad in the corner of the view")
        self.axes_on.toggled.connect(lambda on: self.main.set_style(show_axes=on))
        w = QWidget()
        form = QFormLayout(w)
        form.addRow(self.labels_on)
        form.addRow("Text", self.label_mode)
        form.addRow("Size", self.label_size)
        form.addRow(self.axes_on)
        note = QLabel(
            "Labels are drawn in the view and in exported images, not in "
            "path-traced ones; atoms on the cell boundary are labelled once."
        )
        note.setWordWrap(True)
        form.addRow(note)
        return w

    # ------------------------------------------------------------------ sync
    def sync(self) -> None:
        """Show the current style (after edits elsewhere, undo, opening a project)."""
        from lumacryst.visual.decorations import auto_centers, d_spacing

        st, data = self.main.style_, self.main.data
        widgets = (self.poly_on, self.centers, self.opacity, self.edges, self.planes,
                   self.labels_on, self.label_mode, self.label_size, self.axes_on)  # fmt: skip
        for wdg in widgets:
            wdg.blockSignals(True)
        try:
            self.poly_on.setChecked(st.show_polyhedra)
            self.opacity.setValue(st.polyhedra_opacity)
            self.edges.setChecked(st.polyhedra_edges)
            self.centers.clear()
            s = data.structure if data is not None else None
            auto = auto_centers(s, data.bonds) if s is not None else ()
            chosen = st.polyhedra_centers or auto
            for element in sorted(set(s.symbols)) if s is not None else []:
                item = QListWidgetItem(element)
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                item.setCheckState(Qt.CheckState.Checked if element in chosen
                                   else Qt.CheckState.Unchecked)  # fmt: skip
                self.centers.addItem(item)
            self.poly_auto.setText(
                ("Automatic: " + (", ".join(auto) or "none found")) if not st.polyhedra_centers
                else "Chosen by hand.")  # fmt: skip
            self.planes.setRowCount(len(st.planes))
            cell = s.cell if s is not None and s.has_cell else None
            for r, (h, k, l, dist) in enumerate(st.planes):  # noqa: E741
                d = f"{d_spacing(cell, (h, k, l)):.4f}" if cell is not None else ""
                for c, text in enumerate((f"({h} {k} {l})", f"{dist:g} × d", d)):
                    self.planes.setItem(r, c, QTableWidgetItem(text))
            self.labels_on.setChecked(st.show_labels)
            self.label_mode.setCurrentIndex(max(0, self.label_mode.findData(st.label_mode)))
            self.label_size.setValue(st.label_size)
            self.axes_on.setChecked(st.show_axes)
        finally:
            for wdg in widgets:
                wdg.blockSignals(False)
