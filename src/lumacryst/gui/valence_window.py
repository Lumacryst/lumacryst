"""Bond-valence sums and oxidation states (H04)."""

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

from lumacryst.analysis.valence import Valences, bond_valence, grouped, table
from lumacryst.core.data import DataCollection
from lumacryst.gui import theme

GROUP_COLUMNS = ("Element", "Oxidation", "Atoms", "BVS", "Deviation")
SITE_COLUMNS = ("Atom", "Element", "Oxidation", "Bonds", "Mean d (Å)", "BVS", "Deviation")


def _table(columns) -> QTableWidget:
    t = QTableWidget(0, len(columns))
    t.setHorizontalHeaderLabels(columns)
    t.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    t.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    t.verticalHeader().setVisible(False)
    t.horizontalHeader().setStretchLastSection(True)
    t.setSortingEnabled(True)
    return t


def _cell(value, digits=3, signed=False) -> QTableWidgetItem:
    item = QTableWidgetItem()
    if value is None:
        item.setData(Qt.ItemDataRole.DisplayRole, "—")
    elif isinstance(value, str):
        item.setData(Qt.ItemDataRole.DisplayRole, value)
    elif signed:
        item.setData(Qt.ItemDataRole.DisplayRole, f"{value:+.{digits}f}")
    else:
        item.setData(Qt.ItemDataRole.DisplayRole, round(float(value), digits))
    return item


class ValenceWindow(QWidget):
    """Bond-valence sums against the oxidation states that balance the charge (H04)."""

    def __init__(self, main=None):
        super().__init__(main, Qt.WindowType.Window)
        self.main = main
        self.setWindowTitle("Bond Valence")
        self.resize(700, 500)
        self.data: DataCollection | None = None
        self.result: Valences | None = None

        self.summary = QLabel()
        self.summary.setWordWrap(True)
        self.groups = _table(GROUP_COLUMNS)
        self.sites = _table(SITE_COLUMNS)
        self.sites.itemSelectionChanged.connect(self._select_sites)
        note = QLabel(theme.span(
            "The sum over a cation's bonds should come close to its oxidation state; a "
            "large deviation points at a strained or mis-measured site. Parameters follow "
            "O'Keeffe & Brese (1991) with b = 0.37 Å; the states come from pymatgen's "
            "charge-balanced search. The bonds are the ones the viewport draws."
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
        lay.addWidget(QLabel("Every atom"))
        lay.addWidget(self.sites, 3)
        lay.addWidget(note)
        lay.addLayout(buttons)

    def set_data(self, data: DataCollection | None) -> None:
        self.data = data
        for t in (self.groups, self.sites):
            t.setRowCount(0)
        self.result = bond_valence(data) if data is not None else None
        if self.result is None or not self.result.sites:
            message = self.result.note if self.result is not None else ""
            self.summary.setText(theme.span(message or "Open or build a structure first."))
            return
        res = self.result
        charge = "" if res.charge is None else f" · total charge {res.charge:+d}"
        states = ("oxidation states from pymatgen" if res.oxidation_states is not None
                  else "no charge-balanced oxidation states")  # fmt: skip
        self.summary.setText(f"{len(res.sites)} atoms · {states}{charge}")
        rows = grouped(res)
        self.groups.setSortingEnabled(False)
        self.groups.setRowCount(len(rows))
        for r, row in enumerate(rows):
            ox = "—" if row.oxidation is None else f"{row.oxidation:+d}"
            for c, value in enumerate((row.element, ox, row.n_atoms, row.bvs)):
                self.groups.setItem(r, c, _cell(value, 0 if c == 2 else 3))
            self.groups.setItem(r, 4, _cell(row.deviation, signed=True))
        self.groups.setSortingEnabled(True)

        self.sites.setSortingEnabled(False)
        self.sites.setRowCount(len(res.sites))
        for r, s in enumerate(res.sites):
            ox = "—" if s.oxidation is None else f"{s.oxidation:+d}"
            for c, value in enumerate((s.atom, s.element, ox, s.n_bonds, s.mean_length, s.bvs)):
                self.sites.setItem(r, c, _cell(value, 0 if c in (0, 3) else 3))
            self.sites.setItem(r, 6, _cell(s.deviation, signed=True))
        self.sites.setSortingEnabled(True)
        if res.note:
            self.summary.setText(self.summary.text() + "<br>" + theme.span(res.note))
        for t in (self.groups, self.sites):
            t.resizeColumnsToContents()

    def _select_sites(self) -> None:
        if self.result is None or self.main is None:
            return
        rows = {i.row() for i in self.sites.selectedIndexes()}
        atoms = [int(self.sites.item(r, 0).data(Qt.ItemDataRole.DisplayRole)) for r in rows]
        if atoms:
            self.main.set_selection(atoms)

    def copy(self) -> str:
        text = table(self.result) if self.result is not None else ""
        QApplication.clipboard().setText(text)
        return text
