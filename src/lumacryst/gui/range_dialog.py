"""View → Drawing Range (E03): which part of the lattice to draw.

VESTA's boundary. The range is in fractional coordinates, so 0 to 1 is the cell, 0
to 2 is two cells, −0.5 to 1.5 puts the cell in the middle of what is drawn, and 0
to 0.5 cuts it in half. Only the drawing changes: the structure, the exports and the
undo history are the same afterwards.
"""

from __future__ import annotations

from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QVBoxLayout,
    QWidget,
)

from lumacryst.gui import theme

STEP = 0.25
LIMIT = 10.0


def _spin(value: float) -> QDoubleSpinBox:
    box = QDoubleSpinBox()
    box.setRange(-LIMIT, LIMIT)
    box.setDecimals(3)
    box.setSingleStep(STEP)
    box.setValue(value)
    return box


class DrawingRangeDialog(QDialog):
    """Six numbers: where the drawn box starts and ends along a, b and c."""

    def __init__(self, main):
        super().__init__(main)
        self.main = main
        self.setWindowTitle("Drawing Range")
        style = main.style_
        self._was = (style.range_lo, style.range_hi)

        lo = style.range_lo or (0.0, 0.0, 0.0)
        hi = style.range_hi or tuple(float(n) for n in style.repeat)
        self.lows = [_spin(float(v)) for v in lo]
        self.highs = [_spin(float(v)) for v in hi]

        form = QFormLayout(self)
        for axis, low, high in zip("abc", self.lows, self.highs, strict=True):
            row = QWidget()
            line = QHBoxLayout(row)
            line.setContentsMargins(0, 0, 0, 0)
            line.addWidget(low)
            line.addWidget(QLabel("to"))
            line.addWidget(high)
            form.addRow(f"Along {axis}", row)

        self.live = QCheckBox("Show while I change it")
        self.live.setChecked(True)
        form.addRow("", self.live)
        note = QLabel(theme.span(
            "Fractions of the cell: 0 to 1 is one cell, 0 to 2 is two, −0.5 to 1.5 "
            "centres it. Display only — the structure itself is unchanged."
        ))  # fmt: skip
        note.setWordWrap(True)
        form.addRow(note)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
            | QDialogButtonBox.StandardButton.Reset
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.cancel)
        buttons.button(QDialogButtonBox.StandardButton.Reset).clicked.connect(self.whole_cells)
        form.addRow(buttons)

        for box in self.lows + self.highs:
            box.valueChanged.connect(self._changed)

        layout = self.layout()
        if isinstance(layout, QVBoxLayout):  # pragma: no cover - QFormLayout is the layout
            pass

    # ----------------------------------------------------------------- behaviour
    def values(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        lo = tuple(float(b.value()) for b in self.lows)
        hi = tuple(max(float(h.value()), float(low.value()))
                   for h, low in zip(self.highs, self.lows, strict=True))  # fmt: skip
        return lo, hi  # type: ignore[return-value]

    def _changed(self) -> None:
        if self.live.isChecked():
            self.apply()

    def apply(self) -> None:
        lo, hi = self.values()
        self.main.set_style(range_lo=lo, range_hi=hi)

    def whole_cells(self) -> None:
        """Back to the repeat count: no range of our own."""
        for axis, (low, high) in enumerate(zip(self.lows, self.highs, strict=True)):
            low.blockSignals(True)
            high.blockSignals(True)
            low.setValue(0.0)
            high.setValue(float(self.main.style_.repeat[axis]))
            low.blockSignals(False)
            high.blockSignals(False)
        self.main.set_style(range_lo=None, range_hi=None)

    def cancel(self) -> None:
        self.main.set_style(range_lo=self._was[0], range_hi=self._was[1])
        self.reject()

    def accept(self) -> None:
        self.apply()
        super().accept()
