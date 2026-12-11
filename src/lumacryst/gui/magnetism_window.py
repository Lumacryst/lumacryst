"""Magnetism window (L04): what a spin-polarised run converged to.

A summary (order, cell moment, energy), the check against the starting MAGMOM, the
site-moment table and the controls of the moment arrows in the 3D view. Clicking a row
selects that atom.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from lumacryst.analysis.magnetism import classify, moment_table, order_check, table_csv
from lumacryst.core.data import DataCollection
from lumacryst.core.paths import redact_home
from lumacryst.gui import theme

STATUS_ROLES = {"flipped": "error", "quenched": "warn", "induced": "muted"}


class MagnetismWindow(QWidget):
    arrows_changed = Signal(bool, object)  # show, scale (Å/μB or None = automatic)
    atom_clicked = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent, Qt.WindowType.Window)
        self.setWindowTitle("Magnetism")
        self.resize(760, 560)
        self.data: DataCollection | None = None
        self.rows: list = []
        self.header: list[str] = []

        self.summary = QLabel()
        self.summary.setWordWrap(True)
        self.summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.check = QLabel()
        self.check.setWordWrap(True)
        self.notes = QLabel()
        self.notes.setWordWrap(True)
        self.notes.setStyleSheet(theme.style("muted"))

        self.table = QTableWidget()
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.verticalHeader().setVisible(False)
        self.table.cellClicked.connect(lambda r, _c: self.atom_clicked.emit(int(self.rows[r][0])))

        self.show_arrows = QCheckBox("Arrows in the 3D view")
        self.show_arrows.setChecked(True)
        self.scale = QDoubleSpinBox()
        self.scale.setRange(0.0, 5.0)
        self.scale.setSingleStep(0.1)
        self.scale.setDecimals(2)
        self.scale.setSpecialValueText("automatic")
        self.scale.setSuffix(" Å/μB")
        self.scale.setToolTip("Arrow length per μB (automatic: the largest arrow pokes "
                              "0.7 Å out of its atom)")  # fmt: skip
        for w in (self.show_arrows, self.scale):
            (w.toggled if w is self.show_arrows else w.valueChanged).connect(self._arrows)
        self.export = QPushButton("Export CSV…")
        self.export.clicked.connect(lambda: self.export_csv())

        controls = QHBoxLayout()
        controls.addWidget(self.show_arrows)
        controls.addWidget(QLabel("Scale"))
        controls.addWidget(self.scale)
        controls.addStretch(1)
        controls.addWidget(self.export)
        layout = QVBoxLayout(self)
        for w in (self.summary, self.check):
            layout.addWidget(w)
        layout.addWidget(self.table, 1)
        layout.addWidget(self.notes)
        layout.addLayout(controls)

    # ------------------------------------------------------------------ data
    def set_data(self, data: DataCollection | None) -> None:
        self.data = data
        m = data.magnetism if data is not None else None
        if m is None or data.structure is None:
            self.summary.setText("No magnetic moments: open a spin-polarised OUTCAR "
                                 "(or a vasprun.xml with its OUTCAR).")  # fmt: skip
            self.check.clear()
            self.notes.clear()
            self.table.clear()
            self.table.setRowCount(0)
            self.rows = []
            return
        symbols = data.structure.symbols
        kind = classify(m, symbols)
        check = order_check(m)
        lines = [f"<b>{kind.text}</b>"]
        if kind.per_element:
            means = ", ".join(f"{el} {v:.2f} μB" for el, v in kind.per_element.items())
            lines.append(f"Mean |m|: {means}")
        if m.energy is not None:
            lines.append(f"Energy {m.energy:.6f} eV ({m.energy / len(m):.6f} eV/atom)")
        self.summary.setText("<br>".join(lines))
        c = theme.colours()
        color = c.ok if check.kept else (c.muted if "unknown" in check.counts else c.error)
        self.check.setText(f'<span style="color:{color}">{check.text}</span>')
        notes = list(m.notes)
        notes.append("Site moments are integrated inside spheres around the atoms (RWIGS), "
                     "so they do not add up to the cell moment.")  # fmt: skip
        if m.source:
            notes.append(f"From {redact_home(m.source)}")
        self.notes.setText("\n".join(notes))
        self.header, self.rows = moment_table(symbols, m, check)
        self._fill()

    def _fill(self) -> None:
        self.table.clear()
        self.table.setColumnCount(len(self.header))
        self.table.setRowCount(len(self.rows))
        self.table.setHorizontalHeaderLabels(self.header)
        status_col = len(self.header) - 1
        for r, row in enumerate(self.rows):
            for c, v in enumerate(row):
                text = "" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))
                item = QTableWidgetItem(text)
                if isinstance(v, (int, float)) and c != 1:
                    item.setTextAlignment(
                        Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                    )
                if c == status_col and v in STATUS_ROLES:
                    item.setForeground(QColor(getattr(theme.colours(), STATUS_ROLES[v])))
                self.table.setItem(r, c, item)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)

    # ------------------------------------------------------------------ actions
    def _arrows(self, *_):
        value = self.scale.value()
        self.arrows_changed.emit(self.show_arrows.isChecked(), value if value > 0 else None)

    def export_csv(self, path: str | Path | None = None) -> Path | None:
        if not self.rows:
            return None
        if path is None:
            path, _ = QFileDialog.getSaveFileName(self, "Export moments", "moments.csv",
                                                  "CSV (*.csv)")  # fmt: skip
            if not path:
                return None
        path = Path(path)
        path.write_text(table_csv(self.header, self.rows), encoding="utf-8")
        return path
