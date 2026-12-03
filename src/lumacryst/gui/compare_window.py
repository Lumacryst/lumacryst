"""Compare Structures window (C09): the open structure against a file or its unedited
source, with per-atom displacements after the best match."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from lumacryst.analysis.compare import CompareError, Comparison, compare
from lumacryst.gui import theme


def _spin(lo, hi, value, step, decimals=2, suffix="") -> QDoubleSpinBox:
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(decimals)
    s.setSingleStep(step)
    s.setValue(value)
    s.setSuffix(suffix)
    return s


class CompareWindow(QDialog):
    def __init__(self, main):
        super().__init__(main)
        self.main = main
        self.setWindowTitle("Compare Structures")
        self.resize(640, 640)
        self.result: Comparison | None = None
        self.other = None  # Structure B
        self.other_name = ""

        self.source = QComboBox()
        self.source.addItem("A file…", "file")
        self.source.addItem("The structure before any edits", "unedited")
        self.browse = QPushButton("Choose File…")
        self.browse.clicked.connect(self.choose_file)
        self.b_label = QLabel("—")
        self.scale = QCheckBox("Allow different volumes (compare the arrangement only)")
        self.ltol = _spin(0.01, 1.0, 0.2, 0.05)
        self.stol = _spin(0.01, 1.0, 0.3, 0.05)
        self.angle = _spin(0.1, 30.0, 5.0, 1.0, 1, "°")
        self.rmsd = _spin(0.001, 2.0, 0.1, 0.05, 3, " Å")
        tol = QWidget()
        h = QHBoxLayout(tol)
        h.setContentsMargins(0, 0, 0, 0)
        for label, w in (("lengths", self.ltol), ("sites", self.stol), ("angles", self.angle),
                         ("molecules", self.rmsd)):  # fmt: skip
            h.addWidget(QLabel(label))
            h.addWidget(w)
        self.run = QPushButton("Compare")
        self.run.setDefault(True)
        self.run.clicked.connect(self.compare)

        self.verdict = QLabel()
        self.verdict.setWordWrap(True)
        self.summary = QTableWidget(0, 3)
        self.summary.setHorizontalHeaderLabels(["", "A (open)", "B"])
        self.summary.verticalHeader().setVisible(False)
        self.summary.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.summary.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.atoms = QTableWidget(0, 4)
        self.atoms.setHorizontalHeaderLabels(["Atom of A", "Element", "Atom of B",
                                              "Displacement (Å)"])  # fmt: skip
        self.atoms.verticalHeader().setVisible(False)
        self.atoms.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.atoms.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.atoms.setSortingEnabled(True)
        self.threshold = _spin(0.0, 10.0, 0.1, 0.05, 3, " Å")
        select = QPushButton("Select Atoms That Moved More Than")
        select.clicked.connect(self.select_moved)
        copy = QPushButton("Copy Table")
        copy.clicked.connect(self.copy)
        row = QWidget()
        h = QHBoxLayout(row)
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(select)
        h.addWidget(self.threshold)
        h.addStretch(1)
        h.addWidget(copy)

        form = QFormLayout()
        form.addRow("Compare with", _row(self.source, self.browse))
        form.addRow("B", self.b_label)
        form.addRow("", self.scale)
        form.addRow("Tolerances", tol)
        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(self.run)
        lay.addWidget(self.verdict)
        lay.addWidget(self.summary)
        lay.addWidget(self.atoms, 1)
        lay.addWidget(row)
        self.source.currentIndexChanged.connect(self._source_changed)
        self._source_changed()

    # -- B
    def _source_changed(self, *_):
        unedited = self.source.currentData() == "unedited"
        self.browse.setVisible(not unedited)
        if unedited:
            self.set_unedited()
        else:
            self.other, self.other_name = None, ""
            self.b_label.setText("—")
        self.run.setEnabled(self.other is not None)

    def set_unedited(self) -> None:
        from lumacryst.pipeline.document import PipelineState

        doc = self.main.document
        if doc is None:
            return
        data = doc.evaluator.evaluate(PipelineState(doc.state.source, ()), doc.frame)
        self.other, self.other_name = data.structure, "the structure before any edits"
        n = len(doc.state.steps)
        self.b_label.setText(f"{doc.state.source.describe()} without its {n} edit(s)"
                             if n else "No edits yet: B is the same as A")  # fmt: skip
        self.run.setEnabled(True)

    def choose_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Structure to Compare With")
        if path:
            self.set_file(path)

    def set_file(self, path) -> bool:
        from lumacryst.core.paths import redact_home
        from lumacryst.io.readers import ReadError, read_structure

        try:
            data = read_structure(path, bonds=False)
        except (ReadError, OSError, ValueError) as e:
            self.b_label.setText(theme.span(str(e), "error"))
            self.other = None
            self.run.setEnabled(False)
            return False
        self.other, self.other_name = data.structure, Path(path).name
        self.b_label.setText(redact_home(str(path)))
        self.run.setEnabled(True)
        return True

    # -- comparing
    def compare(self) -> Comparison | None:
        a = self.main.data.structure if self.main.data else None
        if self.source.currentData() == "unedited":
            self.set_unedited()  # the document may have changed since
        if a is None or self.other is None:
            return None
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            self.result = compare(a, self.other, ltol=self.ltol.value(), stol=self.stol.value(),
                                  angle_tol=self.angle.value(), scale=self.scale.isChecked(),
                                  rmsd_tol=self.rmsd.value())  # fmt: skip
        except CompareError as e:
            self.verdict.setText(theme.span(str(e), "error"))
            self.result = None
            return None
        finally:
            QApplication.restoreOverrideCursor()
        self._show(self.result)
        return self.result

    def _show(self, r: Comparison) -> None:
        c = theme.colours()
        colour = c.ok if r.same else (c.warn if r.same_framework else c.error)
        lines = [f"<b style='color:{colour};font-size:14pt'>{r.verdict}</b>"]
        if r.rms is not None:
            lines.append(f"Displacements after the best match: RMS {r.rms:.4f} Å, largest "
                         f"{r.max_displacement:.4f} Å")  # fmt: skip
        if r.volume_change is not None and abs(r.volume_change) >= 5e-5:
            lines.append(f"Volume per atom of B: {r.volume_change * 100:+.2f} % against A")
        lines += [f"<i>{n}</i>" for n in r.notes]
        self.verdict.setText("<br>".join(lines))

        rows = [("Formula", r.a.formula, r.b.formula), ("Atoms", r.a.n_atoms, r.b.n_atoms)]
        if r.a.periodic or r.b.periodic:
            rows.append(("Space group", r.a.spacegroup, r.b.spacegroup))
            rows.append(("Volume per atom (Å³)", _f(r.a.volume_per_atom), _f(r.b.volume_per_atom)))
            names = ("a (Å)", "b (Å)", "c (Å)", "α (°)", "β (°)", "γ (°)")  # noqa: RUF001
            for k, name in enumerate(names):
                rows.append((name, _f(r.a.cellpar[k] if r.a.cellpar else None),
                             _f(r.b.cellpar[k] if r.b.cellpar else None)))  # fmt: skip
        self.summary.setRowCount(len(rows))
        for i, row in enumerate(rows):
            for j, v in enumerate(row):
                self.summary.setItem(i, j, QTableWidgetItem(str(v)))
        self.summary.setFixedHeight(min(260, 28 + 24 * len(rows)))

        self.atoms.setSortingEnabled(False)
        d = r.displacements
        self.atoms.setRowCount(0 if d is None else len(d))
        symbols = self.main.data.structure.symbols
        for i in range(0 if d is None else len(d)):
            j = r.mapping[i] if r.mapping else ""
            for c, v in enumerate((i + 1, symbols[i], "" if j == "" else int(j) + 1, d[i])):
                item = QTableWidgetItem()
                item.setData(Qt.ItemDataRole.DisplayRole,
                             round(float(v), 5) if c == 3 else v)  # fmt: skip
                self.atoms.setItem(i, c, item)
        self.atoms.setSortingEnabled(True)
        self.atoms.sortItems(3, Qt.SortOrder.DescendingOrder)

    def select_moved(self) -> None:
        r = self.result
        if r is None or r.displacements is None:
            return
        moved = np.flatnonzero(r.displacements > self.threshold.value())
        self.main.set_selection(moved.tolist())

    def copy(self) -> None:
        lines = ["\t".join(self.atoms.horizontalHeaderItem(c).text() for c in range(4))]
        for i in range(self.atoms.rowCount()):
            lines.append("\t".join(self.atoms.item(i, c).text() for c in range(4)))
        QApplication.clipboard().setText("\n".join(lines))


def _row(*widgets) -> QWidget:
    w = QWidget()
    h = QHBoxLayout(w)
    h.setContentsMargins(0, 0, 0, 0)
    for x in widgets:
        h.addWidget(x)
    return w


def _f(v) -> str:
    return "" if v is None else f"{v:.4f}"
