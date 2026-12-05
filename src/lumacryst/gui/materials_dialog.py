"""Render → Materials (G12): what each surface is made of, and how it is lit.

The choice belongs to the style, so the viewport shows it at once, a recipe carries
it, and a path-traced render picks it up without being told twice. The viewport has
one lighting model for the whole scene, so there it is the atoms' material that sets
the highlight and the see-through ones that change what you can look through; the
path tracer uses all of it.
"""

from __future__ import annotations

from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
)

from lumacryst.gui import theme
from lumacryst.visual import materials as library

LIGHTING_LABELS = {
    "studio": "Studio: key and fill",
    "soft": "Soft: even, low contrast",
    "dramatic": "Dramatic: strong key, deep shadows",
    "daylight": "Daylight: bright, open shade",
    "rim": "Rim: dark, lit from behind",
}
SURFACE_LABELS = {
    "atoms": "Atoms",
    "bonds": "Bonds",
    "polyhedra": "Polyhedra",
    "isosurfaces": "Isosurfaces",
}


class MaterialsDialog(QDialog):
    """One material per surface, plus the lighting a render uses."""

    def __init__(self, main, focus: str = "material"):
        super().__init__(main)
        self.main = main
        self.setWindowTitle("Materials and Lighting")
        style = main.style_
        self._was = (style.materials, style.lighting)

        chosen = library.as_dict(style.materials)
        self.pickers: dict[str, QComboBox] = {}
        form = QFormLayout(self)
        for surface in library.SURFACES:
            box = QComboBox()
            for name, material in library.LIBRARY.items():
                box.addItem(material.label, name)
            box.setCurrentIndex(max(0, box.findData(chosen[surface])))
            box.currentIndexChanged.connect(self.apply)
            self.pickers[surface] = box
            form.addRow(SURFACE_LABELS[surface], box)

        self.lighting = QComboBox()
        for name in library.LIGHTING:
            self.lighting.addItem(LIGHTING_LABELS.get(name, name.capitalize()), name)
        self.lighting.setCurrentIndex(max(0, self.lighting.findData(style.lighting)))
        self.lighting.currentIndexChanged.connect(self.apply)
        form.addRow("Lighting", self.lighting)

        note = QLabel(theme.span(
            "The viewport shows the atoms' finish and what the see-through materials "
            "let you look through; glass and the lighting are drawn in full by "
            "Render → Path Trace."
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
        buttons.button(QDialogButtonBox.StandardButton.Reset).clicked.connect(self.defaults)
        form.addRow(buttons)

        if focus == "lighting":
            self.lighting.setFocus()
        else:
            self.pickers["atoms"].setFocus()

    def values(self) -> tuple[tuple[str, str], ...]:
        return library.as_pairs({s: b.currentData() for s, b in self.pickers.items()})

    def apply(self) -> None:
        self.main.set_style(materials=self.values(), lighting=self.lighting.currentData())

    def defaults(self) -> None:
        for surface, box in self.pickers.items():
            box.blockSignals(True)
            box.setCurrentIndex(max(0, box.findData(library.DEFAULTS[surface])))
            box.blockSignals(False)
        self.lighting.blockSignals(True)
        self.lighting.setCurrentIndex(0)
        self.lighting.blockSignals(False)
        self.apply()

    def cancel(self) -> None:
        self.main.set_style(materials=self._was[0], lighting=self._was[1])
        self.reject()

    def accept(self) -> None:
        self.apply()
        super().accept()
