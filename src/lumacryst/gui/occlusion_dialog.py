"""Render → Occlusion & Shadows (G01): the two depth effects of the viewport.

*Occlusion* darkens what the sky cannot reach — crevices, channels, the gap between
two shells. *Shadows* darken what the key light cannot reach, which is what makes an
atom look as though it is resting on a surface rather than floating over it. Both are
computed from the depth buffer, both need a backend that can read it, and both are
carried into a saved picture. A path-traced render works all of it out from the light
itself and ignores these settings.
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
        self.setWindowTitle("Occlusion & Shadows")
        style = main.style_
        self._was = (style.ambient_occlusion, style.ao_radius, style.shadows,
                     style.shadow_reach)  # fmt: skip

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
        self.shadow = QSlider(Qt.Orientation.Horizontal)
        self.shadow.setRange(0, 100)
        self.shadow.setValue(round(style.shadows * SCALE))
        self.shadow_amount = QLabel()
        self.shadow_reach = QDoubleSpinBox()
        self.shadow_reach.setRange(0.5, 40.0)
        self.shadow_reach.setSingleStep(1.0)
        self.shadow_reach.setDecimals(2)
        self.shadow_reach.setSuffix(" Å")
        self.shadow_reach.setValue(float(style.shadow_reach))
        self.note = QLabel()
        self.note.setWordWrap(True)

        form = QFormLayout(self)
        form.addRow(QLabel(theme.span("Ambient occlusion")))
        form.addRow("Strength", self.strength)
        form.addRow("", self.amount)
        form.addRow("Reach", self.radius)
        form.addRow(QLabel(theme.span("Soft shadows")))
        form.addRow("Strength", self.shadow)
        form.addRow("", self.shadow_amount)
        form.addRow("Reach", self.shadow_reach)
        form.addRow(self.note)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.cancel)
        form.addRow(buttons)

        for widget in (self.strength, self.radius, self.shadow, self.shadow_reach):
            widget.valueChanged.connect(self.apply)

        usable, why = occlusion.available()
        if not usable:
            for widget in (self.strength, self.radius, self.shadow, self.shadow_reach):
                widget.setEnabled(False)
            self.note.setText(theme.span(why))
        else:
            self.note.setText(theme.span(
                "Both are worked out from the shape on screen: no light source moves "
                "and the structure is unchanged. Shadows can only be cast by what the "
                "camera can see, so something off screen casts nothing; a path-traced "
                "render computes the real thing and ignores these settings."
            ))  # fmt: skip
        self._show_amount()

    def _show_amount(self) -> None:
        for slider, label in ((self.strength, self.amount), (self.shadow, self.shadow_amount)):
            value = slider.value()
            label.setText(theme.span("off" if not value else f"{value}%"))

    def apply(self) -> None:
        self._show_amount()
        self.main.set_style(ambient_occlusion=self.strength.value() / SCALE,
                            ao_radius=float(self.radius.value()),
                            shadows=self.shadow.value() / SCALE,
                            shadow_reach=float(self.shadow_reach.value()))  # fmt: skip

    def cancel(self) -> None:
        was = self._was
        self.main.set_style(ambient_occlusion=was[0], ao_radius=was[1],
                            shadows=was[2], shadow_reach=was[3])  # fmt: skip
        self.reject()

    def accept(self) -> None:
        self.apply()
        super().accept()
