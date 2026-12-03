"""Display options (E05, E06, E10): polyhedra, lattice planes and labels. Changes show
at once; everything is part of the style, so it is saved with the project."""

from __future__ import annotations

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
        row = QHBoxLayout()
        for label, box in (("h", self.h), ("k", self.k), ("l", self.l)):
            row.addWidget(QLabel(label))
            row.addWidget(box)
        row.addWidget(QLabel("distance"))
        row.addWidget(self.distance)
        row.addWidget(add)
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

    def add_plane(self) -> bool:
        hkl = (self.h.value(), self.k.value(), self.l.value())
        if not any(hkl):
            return False
        planes = (*self.main.style_.planes, (*hkl, float(self.distance.value())))
        self.main.set_style(planes=planes)
        self.sync()
        return True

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
