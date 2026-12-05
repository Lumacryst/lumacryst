"""Render → Ambient Occlusion (G01): darken what the light cannot reach.

Two numbers: how strong the shading is, and how far from a point a neighbour may be
and still shade it. The viewport shows both at once; a saved picture and a movie use
the same settings, and a path-traced render works it out properly from the light.
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QLabel,
    QSlider,
)

from lumacryst.gui import theme
from lumacryst.render.realtime import occlusion

#: What the slider's 0–100 means.
SCALE = 100.0


class OcclusionDialog(QDialog):
    """Strength and radius for the viewport's ambient occlusion."""

    def __init__(self, main):
        super().__init__(main)
        self.main = main
        self.setWindowTitle("Ambient Occlusion")
        style = main.style_
        self._was = (style.ambient_occlusion, style.ao_radius)

        self.strength = QSlider(Qt.Orientation.Horizontal)
        self.strength.setRange(0, 100)
        self.strength.setValue(round(style.ambient_occlusion * SCALE))
        self.amount = QLabel()
        self.radius = QDoubleSpinBox()
        self.radius.setRange(0.2, 20.0)
        self.radius.setSingleStep(0.5)
        self.radius.setDecimals(2)
        self.radius.setSuffix(" Å")
        self.radius.setValue(float(style.ao_radius))
        self.note = QLabel()
        self.note.setWordWrap(True)

        form = QFormLayout(self)
        form.addRow("Strength", self.strength)
        form.addRow("", self.amount)
        form.addRow("Reach", self.radius)
        form.addRow(self.note)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.cancel)
        form.addRow(buttons)

        self.strength.valueChanged.connect(self.apply)
        self.radius.valueChanged.connect(self.apply)

        usable, why = occlusion.available()
        if not usable:
            self.strength.setEnabled(False)
            self.radius.setEnabled(False)
            self.note.setText(theme.span(why))
        else:
            self.note.setText(theme.span(
                "Shading from the shape alone: no light source moves, and the "
                "structure is unchanged. A path-traced render works this out from "
                "the light itself and ignores these settings."
            ))  # fmt: skip
        self._show_amount()

    def _show_amount(self) -> None:
        value = self.strength.value()
        self.amount.setText(theme.span("off" if not value else f"{value}%"))

    def apply(self) -> None:
        self._show_amount()
        self.main.set_style(ambient_occlusion=self.strength.value() / SCALE,
                            ao_radius=float(self.radius.value()))  # fmt: skip

    def cancel(self) -> None:
        self.main.set_style(ambient_occlusion=self._was[0], ao_radius=self._was[1])
        self.reject()

    def accept(self) -> None:
        self.apply()
        super().accept()
