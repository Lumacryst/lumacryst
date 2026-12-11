"""Atomic strain (M05) and cluster analysis (M09) windows.

Both put their per-atom result on the structure as a property (A12) when asked, so
the atoms can be coloured by it (E09), selected by it (E11) and exported with it.
A stored property belongs to the structure as it is now: for a trajectory it is the
value at the frame where it was computed, and the window says so.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from lumacryst.analysis.atomic_strain import StrainError, atomic_strain, suggested_cutoff
from lumacryst.analysis.clusters import ClusterError, find_clusters
from lumacryst.gui import theme


def _spin(lo, hi, value, step, suffix, decimals=2) -> QDoubleSpinBox:
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(decimals)
    s.setSingleStep(step)
    s.setValue(value)
    s.setSuffix(suffix)
    return s


def _store(main, name: str, values: np.ndarray, unit: str = "") -> bool:
    """Put a per-atom array on the structure as an undoable step and colour by it."""
    from lumacryst.pipeline.steps import SetProperty

    clean = np.where(np.isfinite(values), values, 0.0)
    if not main.apply_step(SetProperty(name=name, values=tuple(clean.tolist()), unit=unit)):
        return False
    main.set_style(color_by=name, color_map="viridis", color_range=None)
    return True


# ======================================================================== M05
class AtomicStrainWindow(QWidget):
    REFERENCES = (("frame", "A frame of this run"), ("original", "The structure before any "
                  "edits"), ("file", "Another file"))  # fmt: skip

    def __init__(self, main=None):
        super().__init__(main, Qt.WindowType.Window)
        self.main = main
        self.setWindowTitle("Atomic Strain")
        self.resize(560, 420)
        self.result = None

        self.reference = QComboBox()
        for key, label in self.REFERENCES:
            self.reference.addItem(label, key)
        self.frame = QSpinBox()
        self.frame.setRange(0, 0)
        self.path = QLineEdit()
        self.path.setPlaceholderText("the reference structure, same atoms in the same order")
        browse = QPushButton("Choose…")
        browse.clicked.connect(self._choose)
        row = QHBoxLayout()
        row.addWidget(self.path, 1)
        row.addWidget(browse)
        self.path_row = QWidget()
        self.path_row.setLayout(row)
        self.cutoff = _spin(0.5, 20.0, 3.0, 0.1, " Å")
        self.cell = QCheckBox("Leave out the deformation of the cell itself")
        self.cell.setToolTip("Map the structure back into the reference cell first, so only "
                             "what the atoms did on their own counts")  # fmt: skip
        form = QFormLayout()
        form.addRow("Reference", self.reference)
        form.addRow("Frame", self.frame)
        form.addRow("File", self.path_row)
        form.addRow("Neighbour cutoff", self.cutoff)
        form.addRow("", self.cell)
        self.form = form

        self.summary = QLabel("")
        self.summary.setWordWrap(True)
        self.summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        compute = QPushButton("Compute")
        compute.clicked.connect(self.compute)
        self.colour_buttons = []
        buttons = QHBoxLayout()
        buttons.addWidget(compute)
        for label, key in (("Colour by Shear", "shear"), ("Colour by D²min", "d2min"),
                           ("Colour by Volumetric", "volumetric")):  # fmt: skip
            b = QPushButton(label)
            b.clicked.connect(lambda _=False, k=key: self.colour_by(k))
            b.setEnabled(False)
            self.colour_buttons.append(b)
            buttons.addWidget(b)
        self.select_button = QPushButton("Select the Most Strained 5 %")
        self.select_button.setEnabled(False)
        self.select_button.clicked.connect(lambda: self.select_top())
        note = QLabel(
            theme.span(
                "Green–Lagrange strain from the best affine map of each atom's neighbours "
                "(Falk–Langer); D²min is what no affine map explains. Neighbours are taken "
                "in the reference. A cutoff between the first and second shells is usual."
            )
        )
        note.setWordWrap(True)
        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addLayout(buttons)
        lay.addWidget(self.select_button)
        lay.addWidget(self.summary, 1)
        lay.addWidget(note)
        self.reference.currentIndexChanged.connect(self._sync)

    def _choose(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Reference Structure")
        if path:
            self.path.setText(path)

    def _sync(self, *_) -> None:
        key = self.reference.currentData()
        for widget, shown in ((self.frame, key == "frame"), (self.path_row, key == "file")):
            widget.setVisible(shown)
            label = self.form.labelForField(widget)
            if label is not None:
                label.setVisible(shown)

    def set_data(self, data) -> None:
        doc = self.main.document if self.main is not None else None
        n = doc.n_frames if doc is not None else 1
        self.frame.setRange(0, max(0, n - 1))
        model = self.reference.model()
        model.item(0).setEnabled(n > 1)
        if n < 2 and self.reference.currentData() == "frame":
            self.reference.setCurrentIndex(1)
        elif n > 1:
            self.reference.setCurrentIndex(0)
        if data is not None and data.structure is not None and len(data.structure):
            self.cutoff.setValue(suggested_cutoff(data.structure))
        self.result = None
        for b in (*self.colour_buttons, self.select_button):
            b.setEnabled(False)
        self.summary.setText("")
        self._sync()

    def _reference_structure(self):
        from lumacryst.pipeline.document import PipelineState

        key = self.reference.currentData()
        doc = self.main.document
        if key == "frame":
            return doc.frame_data(self.frame.value()).structure
        if key == "original":
            return doc.evaluator.evaluate(PipelineState(doc.state.source, ()), doc.frame).structure
        from lumacryst.io.readers import read_structure

        path = Path(self.path.text().strip()).expanduser()
        if not path.is_file():
            raise StrainError("choose the reference file")
        return read_structure(path, bonds=False).structure

    def compute(self):
        if self.main is None or self.main.data is None:
            return None
        try:
            ref = self._reference_structure()
            self.result = atomic_strain(ref, self.main.data.structure, self.cutoff.value(),
                                        self.cell.isChecked())  # fmt: skip
        except Exception as e:  # shown here, not raised at the user
            self.result = None
            self.summary.setText(f"<span style='color:#b3261e'>{e}</span>")
            return None
        frame = self.main.document.frame if self.main.document.n_frames > 1 else None
        text = self.result.summary().replace("\n", "<br>")
        if frame is not None:
            text += f"<br>Computed at frame {frame}; colouring stores the values of this frame."
        self.summary.setText(text)
        for b in (*self.colour_buttons, self.select_button):
            b.setEnabled(True)
        self.main.note_use("atomic_strain")
        return self.result

    def colour_by(self, key: str) -> bool:
        if self.result is None:
            return False
        name, values, unit = {
            "shear": ("shear strain", self.result.shear, ""),
            "d2min": ("D2min", self.result.d2min, "Å²"),
            "volumetric": ("volumetric strain", self.result.volumetric, ""),
        }[key]
        return _store(self.main, name, values, unit)

    def select_top(self, fraction: float = 0.05) -> list[int]:
        if self.result is None:
            return []
        shear = np.where(np.isfinite(self.result.shear), self.result.shear, -np.inf)
        k = max(1, round(fraction * len(shear)))
        picked = np.argsort(shear)[::-1][:k].tolist()
        self.main.set_selection(picked)
        return picked


# ======================================================================== M09
COLUMNS = ("#", "Atoms", "Formula", "Centre (Å)", "Rg (Å)", "Infinite along")


class ClustersWindow(QWidget):
    def __init__(self, main=None):
        super().__init__(main, Qt.WindowType.Window)
        self.main = main
        self.setWindowTitle("Clusters")
        self.resize(640, 480)
        self.result = None

        self.cutoff = _spin(0.3, 20.0, 3.0, 0.1, " Å")
        self.elements = QLineEdit()
        self.elements.setPlaceholderText("all elements (or e.g. Ni Cr)")
        self.min_size = QSpinBox()
        self.min_size.setRange(1, 1_000_000)
        self.min_size.setValue(1)
        self.over_run = QCheckBox("Count over the whole run as well")
        form = QFormLayout()
        form.addRow("Cutoff", self.cutoff)
        form.addRow("Elements", self.elements)
        form.addRow("Smallest cluster", self.min_size)
        form.addRow("", self.over_run)
        self.summary = QLabel("")
        self.summary.setWordWrap(True)
        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.itemSelectionChanged.connect(self._select_rows)
        compute = QPushButton("Find Clusters")
        compute.clicked.connect(self.compute)
        self.colour_button = QPushButton("Colour by Cluster")
        self.colour_button.clicked.connect(self.colour)
        copy = QPushButton("Copy Table")
        copy.clicked.connect(self.copy)
        buttons = QHBoxLayout()
        buttons.addWidget(compute)
        buttons.addWidget(self.colour_button)
        buttons.addStretch(1)
        buttons.addWidget(copy)
        note = QLabel(theme.span("Atoms closer than the cutoff, directly or through others, "
                                 "are one cluster, across periodic boundaries. Select rows "
                                 "to select their atoms."))  # fmt: skip
        note.setWordWrap(True)
        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addLayout(buttons)
        lay.addWidget(self.summary)
        lay.addWidget(self.table, 1)
        lay.addWidget(note)

    def set_data(self, data) -> None:
        self.result = None
        self.table.setRowCount(0)
        self.summary.setText("")
        doc = self.main.document if self.main is not None else None
        self.over_run.setEnabled(doc is not None and doc.n_frames > 1)
        if data is not None and data.structure is not None and len(data.structure):
            self.cutoff.setValue(suggested_cutoff(data.structure))

    def _elements(self) -> tuple[str, ...]:
        return tuple(e for e in self.elements.text().replace(",", " ").split() if e)

    def compute(self):
        if self.main is None or self.main.data is None:
            return None
        try:
            self.result = find_clusters(self.main.data.structure, self.cutoff.value(),
                                        self._elements(), self.min_size.value())  # fmt: skip
        except ClusterError as e:
            self.result = None
            self.summary.setText(f"<span style='color:#b3261e'>{e}</span>")
            return None
        text = self.result.summary().replace("\n", "<br>")
        if self.over_run.isChecked() and self.over_run.isEnabled():
            text += "<br>" + self._over_run()
        self.summary.setText(text)
        self._fill()
        self.main.note_use("clusters")
        return self.result

    def _over_run(self) -> str:
        from lumacryst.analysis.clusters import largest_over_frames

        doc = self.main.document
        n = doc.n_frames
        frames = range(0, n, max(1, n // 200))
        series = largest_over_frames((doc.frame_data(f).structure for f in frames),
                                     self.cutoff.value(), self._elements(),
                                     self.min_size.value())  # fmt: skip
        big = series["largest"]
        return (f"over {len(big)} frames: {series['clusters'].mean():.1f} clusters on "
                f"average; the largest {big.min()}–{big.max()} atoms "
                f"(first frame {big[0]}, last {big[-1]})")  # fmt: skip

    def _fill(self) -> None:
        clusters = self.result.clusters if self.result else []
        shown = clusters[:5000]
        self.table.setRowCount(len(shown))
        for r, c in enumerate(shown):
            centre = "—" if c.infinite else " ".join(f"{v:.2f}" for v in c.centre)
            rg = "—" if c.infinite else f"{c.radius_of_gyration:.2f}"
            axes = "".join(a for a, on in zip("abc", c.percolates, strict=True) if on) or "—"
            for col, value in enumerate((c.index + 1, c.size, c.formula, centre, rg, axes)):
                item = QTableWidgetItem()
                item.setData(Qt.ItemDataRole.DisplayRole, value)
                self.table.setItem(r, col, item)
        self.table.resizeColumnsToContents()

    def _select_rows(self) -> None:
        if self.result is None or self.main is None:
            return
        rows = {i.row() for i in self.table.selectedIndexes()}
        atoms = [int(a) for r in rows for a in self.result.clusters[r].atoms]
        if atoms:
            self.main.set_selection(atoms)

    def colour(self) -> bool:
        if self.result is None and self.compute() is None:
            return False
        labels = self.result.labels.astype(float) + 1.0  # 0 = in no cluster
        ok = _store(self.main, "cluster", labels)
        if ok:
            self.main.set_style(color_map="labels")
        return ok

    def copy(self) -> str:
        lines = ["\t".join(COLUMNS)]
        for r in range(self.table.rowCount()):
            lines.append("\t".join(self.table.item(r, c).text() for c in range(len(COLUMNS))))
        text = "\n".join(lines)
        QApplication.clipboard().setText(text)
        return text
