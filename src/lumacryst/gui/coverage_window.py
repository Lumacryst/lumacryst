"""Identify Coverage window (D08): which sites the adsorbates occupy, and the coverage."""

from __future__ import annotations

import csv
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from lumacryst.analysis.coverage import CoverageResult, identify
from lumacryst.core.data import DataCollection
from lumacryst.gui import theme

COLUMNS = ("Adsorbate", "Binds via", "Site", "Height (Å)", "Offset (Å)", "Site atoms")


class CoverageWindow(QWidget):
    def __init__(self, main=None):
        super().__init__(main, Qt.WindowType.Window)
        self.main = main
        self.setWindowTitle("Identify Coverage")
        self.resize(760, 420)
        self.data: DataCollection | None = None
        self.result: CoverageResult | None = None
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        self.summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.itemSelectionChanged.connect(self._select)
        note = QLabel(
            "A large offset means the adsorbate sits between sites (it may have moved during "
            "the relaxation). Select rows to select those atoms."
        )
        note.setWordWrap(True)
        export = QPushButton("Export CSV…")
        export.clicked.connect(self.export_dialog)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        buttons.addWidget(export)
        lay = QVBoxLayout(self)
        lay.addWidget(self.summary)
        lay.addWidget(self.table, 1)
        lay.addWidget(note)
        lay.addLayout(buttons)

    def set_data(self, data: DataCollection | None) -> None:
        self.data = data
        self.result = None
        self.table.setRowCount(0)
        s = data.structure if data is not None else None
        if s is None:
            self.summary.setText("Open a slab or particle with adsorbates.")
            return
        try:
            self.result = identify(s)
        except Exception as e:  # no substrate, no sites, odd geometry: say so
            self.summary.setText(theme.span(str(e), "error"))
            return
        res = self.result
        if not res.adsorbates:
            self.summary.setText(f"No adsorbates on the {res.n_surface_atoms} surface atoms.")
            return
        cov = ", ".join(f"{k} <b>{v:.3f} ML</b>" for k, v in res.coverage().items())
        self.summary.setText(f"{len(res.adsorbates)} adsorbate(s) on {res.n_surface_atoms} "
                             f"surface atoms · {cov}")  # fmt: skip
        self.table.setRowCount(len(res.adsorbates))
        symbols = s.symbols
        for r, a in enumerate(res.adsorbates):
            cells = (a.formula, f"{symbols[a.binding_atom]}{a.binding_atom + 1}", a.site_label,
                     f"{a.height:.3f}", f"{a.offset:.3f}",
                     " ".join(f"{symbols[i]}{i + 1}" for i in a.site.atoms))  # fmt: skip
            for c, text in enumerate(cells):
                item = QTableWidgetItem(text)
                if c == 4 and a.offset > 0.5:
                    item.setForeground(Qt.GlobalColor.darkYellow)
                self.table.setItem(r, c, item)
        self.table.resizeColumnsToContents()

    def _select(self) -> None:
        if self.result is None or self.main is None:
            return
        rows = {i.row() for i in self.table.selectedIndexes()}
        atoms = [i for r in rows for i in self.result.adsorbates[r].atoms]
        self.main.set_selection(atoms)

    def export_dialog(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Export Coverage", "coverage.csv",
                                              "CSV (*.csv)")  # fmt: skip
        if path:
            self.export(path)

    def export(self, path) -> Path | None:
        if self.result is None:
            return None
        path = Path(path)
        symbols = self.data.structure.symbols
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            for k, v in self.result.coverage().items():
                w.writerow([f"# coverage {k}", f"{v:.6f} ML"])
            w.writerow(["adsorbate", "atoms", "binding atom", "site", "morphology",
                        "height (A)", "offset (A)", "site atoms"])  # fmt: skip
            for a in self.result.adsorbates:
                w.writerow([a.formula, " ".join(str(i + 1) for i in a.atoms),
                            f"{symbols[a.binding_atom]}{a.binding_atom + 1}", a.site.kind,
                            a.site.morphology, f"{a.height:.4f}", f"{a.offset:.4f}",
                            " ".join(str(i + 1) for i in a.site.atoms)])  # fmt: skip
        return path
