"""Density Difference dialog (F03): current grid + Σ weight × other files."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from lumacryst.analysis.difference import GridMismatch, difference
from lumacryst.core.data import DataCollection
from lumacryst.core.paths import redact_home
from lumacryst.gui import theme
from lumacryst.io.volumetric import VolumetricReadError, read_volumetric
from lumacryst.pipeline.steps import DensityDifference

INTRO = (
    "Current data plus each file times its weight, e.g. AB − A − B for the charge moved "
    "when A and B bind. All grids must share the cell and the number of grid points."
)
FILTER = (
    "Volumetric data (CHGCAR* CHG* PARCHG* AECCAR* LOCPOT* ELFCAR* *.cube *.xsf);;All files (*)"
)


class DifferenceDialog(QDialog):
    def __init__(self, data: DataCollection, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Density Difference")
        self.resize(640, 420)
        self.data = data
        self.grids: dict[str, object] = {}
        intro = QLabel(INTRO)
        intro.setWordWrap(True)
        self.channel = QComboBox()
        for name in data.volumetric.names:
            self.channel.addItem(name, name)
        self.channel.currentIndexChanged.connect(self.check)
        source = Path(data.source).name if data.source else "current data"
        form = QFormLayout()
        form.addRow("Current", QLabel(source))
        form.addRow("Channel", self.channel)

        self.table = QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(["File", "Weight"])
        self.table.horizontalHeader().setStretchLastSection(False)
        self.table.setColumnWidth(0, 440)
        add = QPushButton("Add…")
        add.clicked.connect(self.add_dialog)
        remove = QPushButton("Remove")
        remove.clicked.connect(self.remove_selected)
        row = QHBoxLayout()
        row.addWidget(add)
        row.addWidget(remove)
        row.addStretch(1)
        self.report = QLabel()
        self.report.setWordWrap(True)
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                                        | QDialogButtonBox.StandardButton.Cancel)  # fmt: skip
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addWidget(intro)
        layout.addLayout(form)
        layout.addWidget(self.table, 1)
        layout.addLayout(row)
        layout.addWidget(self.report)
        layout.addWidget(self.buttons)
        self.check()

    # ------------------------------------------------------------------ files
    def add_dialog(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(self, "Densities to combine", "", FILTER)
        for p in paths:
            self.add_file(p)

    def add_file(self, path, weight: float = -1.0) -> None:
        path = str(path)
        r = self.table.rowCount()
        self.table.insertRow(r)
        item = QTableWidgetItem(redact_home(path))
        item.setData(Qt.ItemDataRole.UserRole, path)
        item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
        self.table.setItem(r, 0, item)
        spin = QDoubleSpinBox()
        spin.setRange(-10, 10)
        spin.setDecimals(3)
        spin.setValue(weight)
        spin.valueChanged.connect(self.check)
        self.table.setCellWidget(r, 1, spin)
        self.check()

    def remove_selected(self) -> None:
        for r in sorted({i.row() for i in self.table.selectedIndexes()}, reverse=True):
            self.table.removeRow(r)
        self.check()

    def files(self) -> list[str]:
        return [self.table.item(r, 0).data(Qt.ItemDataRole.UserRole)
                for r in range(self.table.rowCount())]  # fmt: skip

    def weights(self) -> list[float]:
        return [self.table.cellWidget(r, 1).value() for r in range(self.table.rowCount())]

    # ------------------------------------------------------------------ check
    def check(self) -> bool:
        ok_button = self.buttons.button(QDialogButtonBox.StandardButton.Ok)
        files = self.files()
        if not files:
            self.report.setText("Add the densities to subtract (weight −1) or add (+1).")
            ok_button.setEnabled(False)
            return False
        try:
            grids = []
            for f in files:
                if f not in self.grids:
                    self.grids[f] = read_volumetric(f)[1]
                grids.append(self.grids[f])
            _diff, report = difference(self.data.volumetric, grids, self.channel.currentData(),
                                       self.weights(), [Path(f).name for f in files])  # fmt: skip
        except (VolumetricReadError, GridMismatch, ValueError) as e:
            self.report.setText(theme.span(str(e), "error"))
            ok_button.setEnabled(False)
            return False
        self.report.setText(report.text)
        ok_button.setEnabled(True)
        return True

    def step(self) -> DensityDifference:
        return DensityDifference(tuple(self.files()), tuple(self.weights()),
                                 self.channel.currentData() or "")  # fmt: skip
