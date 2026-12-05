"""View → Background (G12): the colour behind the structure.

One of the presets, a colour of your own, or a gradient between two. The canvas and
a saved picture use it; the cell edges, the labels and the axes pick a light or a
dark ink to suit, as they already did.
"""

from __future__ import annotations

from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QColorDialog,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QPushButton,
)

from lumacryst.gui import theme
from lumacryst.visual.build import BACKGROUND_LABELS, BACKGROUNDS, resolve_background

#: The second colour of a gradient: the presets, a custom colour, or no gradient.
TOP_LABELS = {"none": "None (flat colour)", **{k: BACKGROUND_LABELS[k] for k in BACKGROUNDS},
              "custom": "Custom…"}  # fmt: skip


def _swatch(rgba) -> str:
    r, g, b = (round(255 * float(x)) for x in tuple(rgba)[:3])
    return f"#{r:02x}{g:02x}{b:02x}"


class BackgroundDialog(QDialog):
    """The canvas colour, flat or as a gradient."""

    def __init__(self, main):
        super().__init__(main)
        self.main = main
        self.setWindowTitle("Background")
        style = main.style_
        self._was = (style.background_mode, style.background, style.background_top_mode,
                     style.background_top_custom)  # fmt: skip
        self.custom = tuple(style.background)
        self.custom_top = tuple(style.background_top_custom)

        self.mode = QComboBox()
        for name, label in BACKGROUND_LABELS.items():
            self.mode.addItem(label, name)
        self.mode.setCurrentIndex(max(0, self.mode.findData(style.background_mode)))
        self.colour = QPushButton("Choose…")
        self.colour.clicked.connect(lambda: self.pick("bottom"))

        self.top_mode = QComboBox()
        for name, label in TOP_LABELS.items():
            self.top_mode.addItem(label, name)
        self.top_mode.setCurrentIndex(max(0, self.top_mode.findData(style.background_top_mode)))
        self.top_colour = QPushButton("Choose…")
        self.top_colour.clicked.connect(lambda: self.pick("top"))

        self.preview = QLabel()
        self.preview.setMinimumHeight(54)
        self.preview.setAutoFillBackground(True)
        note = QLabel(theme.span(
            "A gradient is drawn in the window and in a saved picture. A path-traced "
            "render uses the colour at the bottom."
        ))  # fmt: skip
        note.setWordWrap(True)

        form = QFormLayout(self)
        form.addRow("Colour", self.mode)
        form.addRow("", self.colour)
        form.addRow("Gradient to", self.top_mode)
        form.addRow("", self.top_colour)
        form.addRow(self.preview)
        form.addRow(note)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.cancel)
        form.addRow(buttons)

        self.mode.currentIndexChanged.connect(self.apply)
        self.top_mode.currentIndexChanged.connect(self.apply)
        self.apply()

    # ----------------------------------------------------------------- behaviour
    def colours(self) -> tuple[tuple, tuple | None]:
        """(bottom, top) as the canvas will show them; top is None when flat."""
        from lumacryst.gui import theme as app_theme

        bottom = resolve_background(self.mode.currentData(), app_theme.is_dark(), self.custom)
        chosen = self.top_mode.currentData()
        if chosen in ("none", ""):
            return bottom, None
        top = self.custom_top if chosen == "custom" else BACKGROUNDS.get(chosen)
        return bottom, (tuple(float(x) for x in top) if top is not None else None)

    def pick(self, which: str) -> None:
        start = self.custom if which == "bottom" else self.custom_top
        chosen = QColorDialog.getColor(QColor(_swatch(start)), self, "Background colour")
        if not chosen.isValid():
            return
        rgba = (chosen.redF(), chosen.greenF(), chosen.blueF(), 1.0)
        box = self.mode if which == "bottom" else self.top_mode
        if which == "bottom":
            self.custom = rgba
        else:
            self.custom_top = rgba
        box.setCurrentIndex(max(0, box.findData("custom")))
        self.apply()

    def apply(self) -> None:
        bottom, top = self.colours()
        self.colour.setEnabled(self.mode.currentData() == "custom")
        self.top_colour.setEnabled(self.top_mode.currentData() == "custom")
        stop = _swatch(top if top is not None else bottom)
        self.preview.setStyleSheet(
            "border: 1px solid palette(mid); border-radius: 4px; background: "
            f"qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 {stop}, "
            f"stop:1 {_swatch(bottom)});"
        )
        self.main.set_style(
            background_mode=self.mode.currentData(),
            background=bottom,
            background_top_mode=self.top_mode.currentData(),
            background_top_custom=self.custom_top,
        )

    def cancel(self) -> None:
        mode, background, top_mode, top_custom = self._was
        self.main.set_style(
            background_mode=mode,
            background=background,
            background_top_mode=top_mode,
            background_top_custom=top_custom,
        )
        self.reject()

    def accept(self) -> None:
        self.apply()
        super().accept()
