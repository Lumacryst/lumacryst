"""Symmetry window (C01, C02, C05, B04, C03): space group, Wyckoff positions and the
cells derived from them, with an adjustable tolerance."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QFontDatabase, QGuiApplication
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from lumacryst.analysis.symmetry import DEFAULT_ANGLE, DEFAULT_SYMPREC, SymmetryInfo, analyze
from lumacryst.core.data import DataCollection

PRESETS = (("Exact (0.00001 Å)", 1e-5), ("Tight (0.001 Å)", 1e-3),
           ("Normal (0.01 Å)", DEFAULT_SYMPREC), ("Loose (0.1 Å)", 0.1))  # fmt: skip


class SymmetryWindow(QWidget):
    def __init__(self, main=None):
        super().__init__(main, Qt.WindowType.Window)
        self.main = main
        self.setWindowTitle("Symmetry")
        self.resize(760, 560)
        self.data: DataCollection | None = None
        self.info: SymmetryInfo | None = None

        self.preset = QComboBox()
        for label, value in PRESETS:
            self.preset.addItem(label, value)
        self.preset.setCurrentIndex(2)
        self.symprec = QDoubleSpinBox()
        self.symprec.setDecimals(5)
        self.symprec.setRange(1e-5, 1.0)
        self.symprec.setSingleStep(0.001)
        self.symprec.setValue(DEFAULT_SYMPREC)
        self.symprec.setSuffix(" Å")
        self.angle = QDoubleSpinBox()
        self.angle.setRange(-1.0, 20.0)
        self.angle.setValue(DEFAULT_ANGLE)
        self.angle.setSuffix("°")
        self.angle.setSpecialValueText("spglib's choice")
        self.preset.currentIndexChanged.connect(
            lambda _i: self.symprec.setValue(self.preset.currentData())
        )
        self.symprec.valueChanged.connect(lambda _v: self.update_info())
        self.angle.valueChanged.connect(lambda _v: self.update_info())
        form = QFormLayout()
        form.addRow("Tolerance", self.preset)
        form.addRow("Positions", self.symprec)
        form.addRow("Lattice angles", self.angle)

        self.header = QLabel()
        self.header.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.header.setWordWrap(True)
        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(
            ["Element", "Wyckoff", "Site symmetry", "Atoms", "x", "y", "z"]
        )
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.verticalHeader().setVisible(False)
        self.table.itemSelectionChanged.connect(self._select_atoms)
        self.notes = QPlainTextEdit()
        self.notes.setReadOnly(True)
        self.notes.setMaximumHeight(70)
        self.notes.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))

        self.primitive = QPushButton("Primitive Cell")
        self.primitive.clicked.connect(lambda: self.apply_cell("primitive"))
        self.conventional = QPushButton("Conventional Cell")
        self.conventional.clicked.connect(lambda: self.apply_cell("conventional"))
        self.symmetrize_button = QPushButton("Symmetrize")
        self.symmetrize_button.setToolTip("Move atoms onto the exact symmetry found at this "
                                          "tolerance (same cell, same atom order)")  # fmt: skip
        self.symmetrize_button.clicked.connect(self.apply_symmetrize)
        copy = QPushButton("Copy")
        copy.clicked.connect(lambda: QGuiApplication.clipboard().setText(
            self.info.text if self.info else ""))  # fmt: skip
        buttons = QHBoxLayout()
        for b in (self.primitive, self.conventional, self.symmetrize_button):
            buttons.addWidget(b)
        buttons.addStretch(1)
        buttons.addWidget(copy)

        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(self.header)
        lay.addWidget(self.table, 1)
        lay.addWidget(self.notes)
        lay.addLayout(buttons)

    def set_data(self, data: DataCollection | None) -> None:
        self.data = data
        self.update_info()

    @property
    def tolerances(self) -> tuple[float, float]:
        return self.symprec.value(), self.angle.value()

    def update_info(self) -> None:
        self.info = None
        self.table.setRowCount(0)
        s = self.data.structure if self.data is not None else None
        crystal = s is not None and s.has_cell and all(s.pbc)
        for b in (self.primitive, self.conventional, self.symmetrize_button):
            b.setEnabled(crystal)
        if s is None or len(s) == 0:
            self.header.setText("Open a structure.")
            self.notes.setPlainText("")
            return
        try:
            self.info = analyze(s, *self.tolerances)
        except ValueError as e:
            self.header.setText(str(e))
            self.notes.setPlainText("")
            return
        info = self.info
        if not info.periodic:
            self.header.setText(f"<b>Point group {info.symbol}</b> "
                                f"({info.n_operations} operations)")  # fmt: skip
            self.notes.setPlainText("\n".join(info.notes))
            return
        self.header.setText(
            f"<b>{info.symbol}</b> (No. {info.number}) · {info.crystal_system} · point group "
            f"{info.point_group} · Hall {info.hall}<br>{info.n_atoms} atoms here, "
            f"{info.n_primitive} in the primitive cell, {info.n_conventional} in the "
            "conventional cell"
        )
        self.table.blockSignals(True)
        self.table.setRowCount(len(info.sites))
        for r, w in enumerate(info.sites):
            cells = (w.element, w.label, w.site_symmetry, str(len(w.atoms)),
                     *(f"{x:.5f}" for x in w.frac))  # fmt: skip
            for c, text in enumerate(cells):
                self.table.setItem(r, c, QTableWidgetItem(text))
        self.table.resizeColumnsToContents()
        self.table.blockSignals(False)
        self.notes.setPlainText("\n".join(info.notes) or "Select a row to select those atoms "
                                "in the view.")  # fmt: skip

    def _select_atoms(self) -> None:
        if self.info is None or self.main is None:
            return
        rows = {i.row() for i in self.table.selectedIndexes()}
        atoms = [a for r in rows for a in self.info.sites[r].atoms]
        self.main.set_selection(atoms)

    def apply_cell(self, kind: str) -> bool:
        from lumacryst.pipeline.steps import StandardCell

        symprec, angle = self.tolerances
        return self.main.apply_step(StandardCell(kind, symprec, angle))

    def apply_symmetrize(self) -> bool:
        from lumacryst.pipeline.steps import Symmetrize

        return self.main.apply_step(Symmetrize(self.tolerances[0]))
