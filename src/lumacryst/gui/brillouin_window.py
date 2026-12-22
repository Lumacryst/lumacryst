"""Brillouin Zone window (C08): the first zone with its high-symmetry k-path, from the
loaded band structure or a standard convention; saves line-mode KPOINTS files."""

from __future__ import annotations

from pathlib import Path

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from lumacryst.analysis.kpath import (
    CONVENTIONS,
    KPath,
    kpath_from_bands,
    standard_kpath,
    write_kpoints,
)
from lumacryst.core.data import DataCollection
from lumacryst.gui import theme
from lumacryst.gui.plot_toolbar import PlotToolbar
from lumacryst.visual import brillouin
from lumacryst.visual.brillouin import ZoneSettings

FIGURE_FILTER = "PNG image (*.png);;PDF (*.pdf);;SVG (*.svg)"


class BrillouinWindow(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent, Qt.WindowType.Window)
        self.setWindowTitle("Brillouin Zone")
        self.resize(980, 640)
        self.data: DataCollection | None = None
        self.kpath: KPath | None = None
        self._syncing = False

        self.source = QComboBox()
        self.show_path = QCheckBox("k-path")
        self.show_labels = QCheckBox("Point labels")
        self.show_vectors = QCheckBox("Reciprocal vectors b₁ b₂ b₃")
        for box, on in ((self.show_path, True), (self.show_labels, True),
                        (self.show_vectors, False)):  # fmt: skip
            box.setChecked(on)
        self.divisions = QSpinBox()
        self.divisions.setRange(2, 1000)
        self.divisions.setValue(40)
        self.divisions.setSuffix(" points per segment")
        self.info = QLabel("")
        self.info.setWordWrap(True)
        self.info.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.warning = QLabel("")
        self.warning.setWordWrap(True)
        self.warning.setStyleSheet(theme.style("warn"))

        self.save_kpoints_button = QPushButton("Save KPOINTS…")
        self.save_cell_button = QPushButton("Save Primitive Cell (POSCAR)…")
        self.export_button = QPushButton("Export Figure…")

        form = QFormLayout()
        form.addRow("Path", self.source)
        form.addRow(self.show_path)
        form.addRow(self.show_labels)
        form.addRow(self.show_vectors)
        form.addRow("KPOINTS", self.divisions)
        left = QVBoxLayout()
        left.addLayout(form)
        left.addWidget(self.info)
        left.addWidget(self.warning)
        for b in (self.save_kpoints_button, self.save_cell_button, self.export_button):
            left.addWidget(b)
        left.addStretch(1)
        left_widget = QWidget()
        left_widget.setLayout(left)
        left_widget.setFixedWidth(310)

        self.figure = Figure(figsize=(6, 6), dpi=100)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.toolbar = PlotToolbar(self.canvas, self)
        hint = QLabel("Drag to rotate, right-drag to zoom.")
        hint.setStyleSheet(theme.style("muted"))
        right = QVBoxLayout()
        right.addWidget(self.toolbar)
        right.addWidget(self.canvas, 1)
        right.addWidget(hint)
        outer = QHBoxLayout(self)
        outer.addWidget(left_widget)
        outer.addLayout(right, 1)

        self.source.currentIndexChanged.connect(self._source_changed)
        for box in (self.show_path, self.show_labels, self.show_vectors):
            box.toggled.connect(self.redraw)
        self.save_kpoints_button.clicked.connect(self.save_kpoints_dialog)
        self.save_cell_button.clicked.connect(self.save_cell_dialog)
        self.export_button.clicked.connect(self.export_dialog)

    # ------------------------------------------------------------------ data
    def set_data(self, data: DataCollection) -> None:
        self.data = data
        es = data.electronic
        self._syncing = True
        try:
            current = self.source.currentData()
            self.source.clear()
            if es is not None and es.bands is not None and es.bands.path and es.bands.labels:
                self.source.addItem("From the band-structure calculation", "calculation")
            for key, label in CONVENTIONS.items():
                self.source.addItem(label, key)
            if current and self.source.findData(current) >= 0:
                self.source.setCurrentIndex(self.source.findData(current))
        finally:
            self._syncing = False
        self._source_changed()

    def _source_changed(self, *_args) -> None:
        if self._syncing or self.data is None:
            return
        key = self.source.currentData()
        s = self.data.structure
        try:
            if key == "calculation":
                self.kpath = kpath_from_bands(s, self.data.electronic.bands)
            else:
                self.kpath = standard_kpath(s, key)
        except Exception as e:  # symmetry search failed, odd cell, ...
            self.kpath = None
            self.info.setText(f"No k-path: {e}")
            self.figure.clear()
            self.canvas.draw_idle()
            return
        self._update_text()
        self.redraw()

    def _update_text(self) -> None:
        kp, s = self.kpath, self.data.structure
        lines = [f"<b>{kp.text}</b>"]
        if kp.structure is not None:
            from lumacryst.analysis.symmetry import spacegroup_label

            lines.append(f"Primitive cell: {len(kp.structure)} atoms, "
                         f"{spacegroup_label(kp.structure)}")  # fmt: skip
        lines.append("Points (fractional, reciprocal basis):")
        for lab, f in kp.points.items():
            lines.append(f"&nbsp;&nbsp;{lab}: ({f[0]:.4f}, {f[1]:.4f}, {f[2]:.4f})")
        self.info.setText("<br>".join(lines))
        if kp.structure is not None and not kp.matches_cell(s.cell):
            self.warning.setText(
                "This standard path is defined for the standard primitive cell, which "
                "differs from the current cell. Use it with the primitive cell: save "
                "both the KPOINTS and the POSCAR."
            )
        else:
            self.warning.setText("")
        self.save_cell_button.setEnabled(kp.structure is not None)

    def settings(self) -> ZoneSettings:
        return ZoneSettings(
            show_path=self.show_path.isChecked(),
            show_labels=self.show_labels.isChecked(),
            show_vectors=self.show_vectors.isChecked(),
        )

    def redraw(self, *_args) -> None:
        if self.kpath is None:
            return
        brillouin.draw(self.figure, self.kpath, self.settings())
        self.canvas.draw_idle()

    # ------------------------------------------------------------------ saving
    def save_kpoints_dialog(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Save KPOINTS", "KPOINTS", "All files (*)")
        if path:
            self.save_kpoints(path)

    def save_kpoints(self, path: str | Path) -> Path:
        write_kpoints(self.kpath, path, self.divisions.value())
        return Path(path)

    def save_cell_dialog(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Save Primitive Cell", "POSCAR",
                                              "All files (*)")  # fmt: skip
        if path:
            self.save_cell(path)

    def save_cell(self, path: str | Path) -> Path | None:
        from lumacryst.io.writers import WriteError, write_structure

        try:
            write_structure(DataCollection(structure=self.kpath.structure), path, format="vasp")
        except WriteError as e:
            QMessageBox.warning(self, "Could not save", str(e))
            return None
        return Path(path)

    def export_dialog(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Export Figure", "brillouin-zone.png",
                                              FIGURE_FILTER)  # fmt: skip
        if path:
            self.export_figure(path)

    def export_figure(self, path: str | Path, dpi: int = 300) -> Path:
        self.figure.savefig(path, dpi=dpi, bbox_inches="tight", transparent=True)
        return Path(path)
