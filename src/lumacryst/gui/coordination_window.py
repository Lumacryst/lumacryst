"""Coordination window (H07): coordination numbers from the bonds that are drawn."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from lumacryst.analysis.coordination import Coordination, coordination, table
from lumacryst.core.data import DataCollection
from lumacryst.gui import theme

ELEMENT_COLUMNS = ("Element", "Atoms", "Mean CN", "Range", "Neighbours")
CN_COLUMNS = ("CN", "Atoms", "Elements")


def _table(columns) -> QTableWidget:
    t = QTableWidget(0, len(columns))
    t.setHorizontalHeaderLabels(columns)
    t.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    t.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    t.verticalHeader().setVisible(False)
    t.horizontalHeader().setStretchLastSection(True)
    return t


class CoordinationWindow(QWidget):
    def __init__(self, main=None):
        super().__init__(main, Qt.WindowType.Window)
        self.main = main
        self.setWindowTitle("Coordination")
        self.resize(620, 460)
        self.data: DataCollection | None = None
        self.result: Coordination | None = None

        self.summary = QLabel()
        self.summary.setWordWrap(True)
        self.hydrogen = QCheckBox("Count hydrogen bonds too")
        self.hydrogen.toggled.connect(lambda _on: self.set_data(self.data))
        self.elements = _table(ELEMENT_COLUMNS)
        self.elements.itemSelectionChanged.connect(self._select_elements)
        self.distribution = _table(CN_COLUMNS)
        self.distribution.itemSelectionChanged.connect(self._select_cn)
        note = QLabel(theme.span("The numbers follow the bond rules (Bond Rules in the View "
                                 "tab). Select a row to select those atoms."))  # fmt: skip
        note.setWordWrap(True)
        copy = QPushButton("Copy Table")
        copy.clicked.connect(self.copy)
        buttons = QHBoxLayout()
        buttons.addWidget(self.hydrogen)
        buttons.addStretch(1)
        buttons.addWidget(copy)
        lay = QVBoxLayout(self)
        lay.addWidget(self.summary)
        lay.addWidget(self.elements, 3)
        lay.addWidget(QLabel("Atoms by coordination number"))
        lay.addWidget(self.distribution, 2)
        lay.addWidget(note)
        lay.addLayout(buttons)

    def set_data(self, data: DataCollection | None) -> None:
        self.data = data
        self.result = None
        for t in (self.elements, self.distribution):
            t.setRowCount(0)
        s = data.structure if data is not None else None
        if s is None or len(s) == 0:
            self.summary.setText("Open or build a structure first.")
            return
        self.result = coordination(data, hydrogen_bonds=self.hydrogen.isChecked())
        res = self.result
        n_bonds = len(data.bonds) if data.bonds is not None else 0
        if not n_bonds:
            # A reported "mean CN 0.00" is a wrong answer, not a missing one: it
            # reads as a measurement. With no bonds there is nothing to count,
            # and the useful thing is to say why and where to change it.
            self.summary.setText(
                f"{len(s)} atoms · <b>no bonds are drawn</b>, so there is no "
                "coordination to report. Open Bond Rules to set a rule that "
                "gives this structure bonds."
            )
        else:
            self.summary.setText(f"{len(s)} atoms · {n_bonds} bonds · mean coordination "
                                 f"<b>{res.mean:.2f}</b>")  # fmt: skip
        self.elements.setRowCount(len(res.elements))
        for r, row in enumerate(res.elements):
            cells = (row.element, str(row.n_atoms), f"{row.mean:.2f}", row.range_text,
                     row.environment)  # fmt: skip
            for c, text in enumerate(cells):
                self.elements.setItem(r, c, QTableWidgetItem(text))
        rows = res.distribution()
        self.distribution.setRowCount(len(rows))
        for r, (cn, count, elements) in enumerate(rows):
            for c, text in enumerate((str(cn), str(count), elements)):
                item = QTableWidgetItem()
                item.setData(Qt.ItemDataRole.DisplayRole, int(text) if c < 2 else text)
                self.distribution.setItem(r, c, item)
        for t in (self.elements, self.distribution):
            t.resizeColumnsToContents()

    # -- selection
    def _select_elements(self) -> None:
        if self.result is None or self.main is None:
            return
        rows = {i.row() for i in self.elements.selectedIndexes()}
        atoms = [i for r in rows for i in self.result.of_element(self.result.elements[r].element)]
        if atoms:
            self.main.set_selection(atoms)

    def _select_cn(self) -> None:
        if self.result is None or self.main is None:
            return
        values = {int(self.distribution.item(i.row(), 0).text())
                  for i in self.distribution.selectedIndexes()}  # fmt: skip
        atoms = [i for cn in values for i in self.result.atoms_with(cn)]
        if atoms:
            self.main.set_selection(atoms)

    def copy(self) -> str:
        text = table(self.result) if self.result is not None else ""
        QApplication.clipboard().setText(text)
        return text
