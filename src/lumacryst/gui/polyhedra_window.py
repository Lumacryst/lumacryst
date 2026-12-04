"""Polyhedron metrics (H03): volume, distortion, elongation and angle variance."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from lumacryst.analysis.polyhedra import Polyhedron, grouped, polyhedra, table
from lumacryst.core.data import DataCollection
from lumacryst.gui import theme

GROUP_COLUMNS = ("Element", "Sites", "CN", "Mean d (Å)", "Volume (Å³)", "D", "⟨λ⟩",
                 "σ² (deg²)", "ECoN")  # fmt: skip
SITE_COLUMNS = ("Atom", "Element", "Ligands", "Shape", "Mean d (Å)", "Volume (Å³)", "D",
                "⟨λ⟩", "σ² (deg²)", "ECoN")  # fmt: skip


def _table(columns) -> QTableWidget:
    t = QTableWidget(0, len(columns))
    t.setHorizontalHeaderLabels(columns)
    t.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    t.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    t.verticalHeader().setVisible(False)
    t.horizontalHeader().setStretchLastSection(True)
    t.setSortingEnabled(True)
    return t


def _number(value, digits: int = 4) -> QTableWidgetItem:
    item = QTableWidgetItem()
    if value is None:
        item.setData(Qt.ItemDataRole.DisplayRole, "—")
    else:
        item.setData(Qt.ItemDataRole.DisplayRole, round(float(value), digits))
    return item


class PolyhedraWindow(QWidget):
    """One row per central element, and one per site (H03)."""

    def __init__(self, main=None):
        super().__init__(main, Qt.WindowType.Window)
        self.main = main
        self.setWindowTitle("Polyhedron Metrics")
        self.resize(760, 520)
        self.data: DataCollection | None = None
        self.result: list[Polyhedron] = []

        self.summary = QLabel()
        self.summary.setWordWrap(True)
        self.groups = _table(GROUP_COLUMNS)
        self.sites = _table(SITE_COLUMNS)
        self.sites.itemSelectionChanged.connect(self._select_sites)
        note = QLabel(theme.span(
            "D is Baur's distortion index, ⟨λ⟩ the quadratic elongation and σ² the bond "
            "angle variance (Robinson, Gibbs & Ribbe 1971); ⟨λ⟩ and σ² are defined for "
            "tetrahedra and octahedra only. ECoN is Hoppe's effective coordination "
            "number. The polyhedra follow the bond rules; select a row to select that site."
        ))  # fmt: skip
        note.setWordWrap(True)
        copy = QPushButton("Copy Table")
        copy.clicked.connect(self.copy)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        buttons.addWidget(copy)
        lay = QVBoxLayout(self)
        lay.addWidget(self.summary)
        lay.addWidget(self.groups, 2)
        lay.addWidget(QLabel("Every site"))
        lay.addWidget(self.sites, 3)
        lay.addWidget(note)
        lay.addLayout(buttons)

    def set_data(self, data: DataCollection | None) -> None:
        self.data = data
        self.result = []
        for t in (self.groups, self.sites):
            t.setRowCount(0)
        s = data.structure if data is not None else None
        if s is None or len(s) == 0:
            self.summary.setText("Open or build a structure first.")
            return
        centers = self.main.style_.polyhedra_centers if self.main is not None else ()
        self.result = polyhedra(data, centers=tuple(centers))
        if not self.result:
            self.summary.setText(theme.span(
                "No coordination polyhedra found. Polyhedra are drawn around cations "
                "bonded to at least three more electronegative atoms; check the bond rules."
            ))  # fmt: skip
            return
        elements = ", ".join(sorted({p.element for p in self.result}))
        self.summary.setText(f"{len(self.result)} polyhedra around <b>{elements}</b>")
        rows = grouped(self.result)
        self.groups.setSortingEnabled(False)
        self.groups.setRowCount(len(rows))
        for r, g in enumerate(rows):
            self.groups.setItem(r, 0, QTableWidgetItem(g.element))
            self.groups.setItem(r, 1, _number(g.n_sites, 0))
            self.groups.setItem(r, 2, QTableWidgetItem(g.cn))
            for c, value in enumerate((g.mean_length, g.volume, g.distortion, g.elongation,
                                       g.angle_variance, g.econ), start=3):  # fmt: skip
                self.groups.setItem(r, c, _number(value, 5 if c == 5 else 4))
        self.groups.setSortingEnabled(True)

        self.sites.setSortingEnabled(False)
        self.sites.setRowCount(len(self.result))
        for r, p in enumerate(self.result):
            self.sites.setItem(r, 0, _number(p.center, 0))
            self.sites.setItem(r, 1, QTableWidgetItem(p.element))
            self.sites.setItem(r, 2, QTableWidgetItem(p.formula))
            self.sites.setItem(r, 3, QTableWidgetItem(p.kind))
            for c, value in enumerate((p.mean_length, p.volume, p.distortion, p.elongation,
                                       p.angle_variance, p.econ), start=4):  # fmt: skip
                self.sites.setItem(r, c, _number(value, 5 if c == 6 else 4))
        self.sites.setSortingEnabled(True)
        for t in (self.groups, self.sites):
            t.resizeColumnsToContents()

    def _select_sites(self) -> None:
        if not self.result or self.main is None:
            return
        rows = {i.row() for i in self.sites.selectedIndexes()}
        atoms = [int(self.sites.item(r, 0).data(Qt.ItemDataRole.DisplayRole)) for r in rows]
        if atoms:
            self.main.set_selection(atoms)

    def copy(self) -> str:
        text = table(self.result)
        QApplication.clipboard().setText(text)
        return text
