"""Measure panel (H01): click atoms in the view to measure distances, angles and dihedrals.

The clicked periodic images are used, so a distance across the cell boundary is the one
seen on screen. Each finished measurement is added to the table.
"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (
    QAbstractItemView,
    QButtonGroup,
    QDockWidget,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QRadioButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from lumacryst.analysis.geometry import Measurement

KINDS = (("Distance", 2), ("Angle", 3), ("Dihedral", 4))


class MeasurePanel(QDockWidget):
    #: Emitted when the panel is closed (the main window leaves measure mode).
    closed = Signal()
    #: Emitted when the picks or the kind change (the main window redraws the lines).
    changed = Signal()

    def __init__(self, parent=None):
        super().__init__("Measure", parent)
        self.setObjectName("MeasurePanel")
        self.picks: list[tuple[int, object]] = []  # (atom, position of the clicked image)
        self.current: Measurement | None = None
        self.history: list[Measurement] = []

        self.kind = QButtonGroup(self)
        kinds = QHBoxLayout()
        for k, (label, n) in enumerate(KINDS):
            b = QRadioButton(label)
            b.setChecked(k == 0)
            self.kind.addButton(b, n)
            kinds.addWidget(b)
        self.kind.idClicked.connect(lambda _n: self.reset())
        self.hint = QLabel()
        self.hint.setWordWrap(True)
        self.result = QLabel()
        self.result.setWordWrap(True)
        self.result.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)

        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Atoms", "Value", "Details"])
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setStretchLastSection(True)
        copy = QPushButton("Copy All")
        copy.clicked.connect(self.copy)
        clear = QPushButton("Clear")
        clear.clicked.connect(self.clear_history)
        buttons = QHBoxLayout()
        buttons.addWidget(copy)
        buttons.addWidget(clear)

        lay = QVBoxLayout()
        lay.addLayout(kinds)
        lay.addWidget(self.hint)
        lay.addWidget(self.result)
        lay.addWidget(self.table, 1)
        lay.addLayout(buttons)
        body = QWidget()
        body.setLayout(lay)
        self.setWidget(body)
        self._update_hint()

    @property
    def needed(self) -> int:
        return self.kind.checkedId()

    def set_kind(self, n: int) -> None:
        self.kind.button(n).setChecked(True)
        self.reset()

    # ------------------------------------------------------------------ picks
    def add_pick(self, atom: int, position, structure) -> Measurement | None:
        """Add a clicked atom; returns the measurement when enough atoms are picked."""
        import numpy as np

        from lumacryst.analysis.geometry import measure_atoms

        if len(self.picks) >= self.needed:
            self.picks = []
        if (
            self.picks
            and self.picks[-1][0] == int(atom)
            and np.allclose(self.picks[-1][1], position, atol=1e-6)
        ):
            return None  # the same atom clicked again: ignore it
        self.picks.append((int(atom), position))
        self.current = None
        if len(self.picks) == self.needed:
            atoms = [a for a, _ in self.picks]
            try:
                self.current = measure_atoms(structure, atoms, [p for _, p in self.picks])
            except ValueError as e:
                self.picks = []
                self.result.setText(str(e))
                self.changed.emit()
                return None
            self.history.append(self.current)
            self._add_row(self.current)
        self._update_hint()
        self.changed.emit()
        return self.current

    def reset(self) -> None:
        """Forget the atoms picked so far (the table stays)."""
        self.picks = []
        self.current = None
        self._update_hint()
        self.changed.emit()

    def _update_hint(self) -> None:
        name = {2: "distance", 3: "angle", 4: "dihedral"}[self.needed]
        n = len(self.picks) if len(self.picks) < self.needed else 0
        order = {2: "", 3: " (the angle is at the 2nd atom)",
                 4: " (about the bond between the 2nd and 3rd)"}[self.needed]  # fmt: skip
        self.hint.setText(f"Click {self.needed - n} more atom{'s' if self.needed - n > 1 else ''}"
                          f" for a {name}{order}. Click empty space to start again.")  # fmt: skip
        if self.current is not None:
            self.result.setText(f"<b>{self.current.value_text}</b> {self.current.name}")
        elif self.picks:
            self.result.setText("Picked: " + ", ".join(f"#{a + 1}" for a, _ in self.picks))
        else:
            self.result.setText("")

    def _add_row(self, m: Measurement) -> None:
        r = self.table.rowCount()
        self.table.insertRow(r)
        details = m.text.split(": ", 1)[1].split("; ", 1)
        cells = (m.name, m.value_text, details[1] if len(details) > 1 else "")
        for c, text in enumerate(cells):
            self.table.setItem(r, c, QTableWidgetItem(text))
        self.table.scrollToBottom()

    def clear_history(self) -> None:
        self.history.clear()
        self.table.setRowCount(0)

    def as_text(self) -> str:
        """Tab-separated, ready to paste into a spreadsheet."""
        lines = ["kind\tatoms\tvalue\tunit\tdistances (Å)\tangles (°)"]
        for m in self.history:
            lines.append("\t".join([m.kind, m.name, f"{m.value:.4f}", m.unit,
                                    " ".join(f"{d:.4f}" for d in m.distances),
                                    " ".join(f"{a:.3f}" for a in m.angles)]))  # fmt: skip
        return "\n".join(lines)

    def copy(self) -> None:
        QGuiApplication.clipboard().setText(self.as_text())

    def closeEvent(self, event) -> None:
        super().closeEvent(event)
        self.closed.emit()
