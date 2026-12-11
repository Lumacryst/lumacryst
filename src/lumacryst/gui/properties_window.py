"""Per-atom properties (A12): what the structure carries, importing and editing them."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFileDialog,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from lumacryst.analysis import properties as props
from lumacryst.core.data import DataCollection
from lumacryst.gui import theme
from lumacryst.pipeline.steps import RemoveProperty, SetProperty

COLUMNS = ("Property", "Unit", "Where from", "Lowest", "Highest", "Mean")


class PropertiesWindow(QWidget):
    def __init__(self, main=None):
        super().__init__(main, Qt.WindowType.Window)
        self.main = main
        self.setWindowTitle("Atom Properties")
        self.resize(680, 420)
        self.data: DataCollection | None = None
        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.itemSelectionChanged.connect(self._enable)
        self.summary = QLabel()
        self.summary.setWordWrap(True)

        self.colour = QPushButton("Colour By This")
        self.colour.clicked.connect(self.colour_by)
        self.set_selected = QPushButton("Set for Selected Atoms…")
        self.set_selected.clicked.connect(lambda: self.set_for_selection())
        self.remove = QPushButton("Remove")
        self.remove.clicked.connect(self.remove_property)
        load = QPushButton("Import…")
        load.clicked.connect(self.import_dialog)
        buttons = QHBoxLayout()
        for b in (load, self.set_selected, self.remove):
            buttons.addWidget(b)
        buttons.addStretch(1)
        buttons.addWidget(self.colour)
        note = QLabel(theme.span("Computed properties follow the structure; imported ones "
                                 "are kept with it and saved in the project."))  # fmt: skip
        note.setWordWrap(True)
        lay = QVBoxLayout(self)
        lay.addWidget(self.summary)
        lay.addWidget(self.table, 1)
        lay.addWidget(note)
        lay.addLayout(buttons)

    # -- contents
    def set_data(self, data: DataCollection | None) -> None:
        self.data = data
        self.table.setRowCount(0)
        rows = props.properties(data) if data is not None else []
        s = data.structure if data is not None else None
        self.summary.setText(f"{len(s)} atoms · {len(rows)} properties" if s is not None
                             else "Open or build a structure first.")  # fmt: skip
        self.table.setRowCount(len(rows))
        for r, p in enumerate(rows):
            lo, hi = p.range()
            v = p.finite
            cells = (p.name, p.unit, "file" if p.stored else "computed", f"{lo:.4g}",
                     f"{hi:.4g}", f"{v.mean():.4g}" if len(v) else "")  # fmt: skip
            for c, text in enumerate(cells):
                item = QTableWidgetItem(text)
                item.setData(Qt.ItemDataRole.UserRole, p.name if c == 0 else None)
                self.table.setItem(r, c, item)
        self.table.resizeColumnsToContents()
        self._enable()

    def selected(self) -> str | None:
        rows = {i.row() for i in self.table.selectedIndexes()}
        if len(rows) != 1:
            return None
        item = self.table.item(next(iter(rows)), 0)
        return item.text() if item else None

    def array_of(self, name: str | None) -> str | None:
        """The array a property is stored in; only those can be changed or removed."""
        if not name or self.data is None:
            return None
        return props.array_name(self.data, name)

    def _enable(self) -> None:
        name = self.selected()
        self.colour.setEnabled(bool(name))
        self.remove.setEnabled(self.array_of(name) is not None)
        self.set_selected.setEnabled(bool(name) and bool(getattr(self.main, "selection", None)))

    # -- actions
    def colour_by(self) -> None:
        name = self.selected()
        if name and self.main is not None:
            self.main.set_style(color_by=name)

    def remove_property(self) -> bool:
        array = self.array_of(self.selected())
        if array is None or self.main is None:
            return False
        return self.main.apply_step(RemoveProperty(array))

    def set_for_selection(self, value: float | None = None) -> bool:
        name = self.selected()
        if not name or self.main is None or not self.main.selection:
            return False
        array = self.array_of(name) or name
        if value is None:
            value, ok = QInputDialog.getDouble(
                self, "Set Property", f"{name} for {len(self.main.selection)} atom(s):",
                0.0, -1e9, 1e9, 4,
            )  # fmt: skip
            if not ok:
                return False
        return self.main.apply_step(
            SetProperty(array, (float(value),), tuple(sorted(self.main.selection)))
        )

    def import_dialog(self) -> bool:
        filter_ = "Text or CSV (*.txt *.csv *.dat);;All files (*)"
        path, _ = QFileDialog.getOpenFileName(self, "Import a Property", "", filter_)
        if not path:
            return False
        name, ok = QInputDialog.getText(self, "Import a Property", "Name:",
                                        text=Path(path).stem)  # fmt: skip
        return self.import_file(path, name) if ok and name.strip() else False

    def import_file(self, path, name: str, column: int = -1) -> bool:
        """One value per atom, from a text or CSV file (the last numeric column)."""
        if self.main is None or self.main.data is None:
            return False
        try:
            values = read_column(path, column, len(self.main.data.structure))
        except (OSError, ValueError) as e:
            QMessageBox.warning(self, "Import a Property", str(e))
            return False
        return self.main.apply_step(SetProperty(name.strip(), tuple(values)))


def read_column(path, column: int = -1, n_atoms: int | None = None) -> np.ndarray:
    """Numbers from a text or CSV file: one row per atom, the chosen column."""
    rows = []
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line or line.startswith(("#", "!")):
            continue
        parts = [p for p in line.replace(",", " ").split() if p]
        numbers = []
        for p in parts:
            try:
                numbers.append(float(p))
            except ValueError:
                numbers.append(np.nan)
        if np.isnan(numbers).all():
            continue  # a header line
        rows.append(numbers)
    if not rows:
        raise ValueError("no numbers found in the file")
    width = max(len(r) for r in rows)
    table = np.array([r + [np.nan] * (width - len(r)) for r in rows], float)
    col = table[:, column]
    if np.isnan(col).all() and width > 1:
        col = table[:, 0]
    if n_atoms is not None and len(col) != n_atoms:
        raise ValueError(f"the file has {len(col)} values, the structure {n_atoms} atoms")
    return col
