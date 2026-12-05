"""View → Vectors (E07) and Dynamics → Displacements (M04).

Which per-atom vectors to draw on the atoms, how long, and from which atoms. The
list is whatever this structure actually carries — the forces of a relaxation step,
the velocities or momenta of an MD frame, the magnetic moments of a run, any
three-component column an extended-XYZ file brought with it — plus the displacement
from a reference frame when the file holds more than one.
"""

from __future__ import annotations

import numpy as np
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QLabel,
    QSpinBox,
    QWidget,
)

from lumacryst.analysis.displacement import DisplacementError, displacements
from lumacryst.gui import theme
from lumacryst.visual import vectors as vector_fields

NONE = "none"
AUTO = "auto"
DISPLACEMENTS = "displacements"


class VectorsDialog(QDialog):
    """Pick the vectors to draw and how to draw them."""

    def __init__(self, main, source: str | None = None):
        super().__init__(main)
        self.main = main
        self.setWindowTitle("Vectors")
        style = main.style_
        self._was = (style.vector_source, style.vector_scale, style.vector_threshold,
                     style.vector_extra)  # fmt: skip

        self.extra = dict(style.vector_extra) if isinstance(style.vector_extra, dict) else {}
        self.source = QComboBox()
        self.source.addItem("None", NONE)
        self.source.addItem("Magnetic moments (if any)", AUTO)
        for field in self.available():
            if field.key == "moments":
                continue
            self.source.addItem(f"{field.label} ({field.unit})" if field.unit else field.label,
                                field.key)  # fmt: skip
        if self.frames() > 1 and self.source.findData(DISPLACEMENTS) < 0:
            self.source.addItem("Displacements from a frame (Å)", DISPLACEMENTS)

        wanted = source or style.vector_source
        index = self.source.findData(wanted)
        self.source.setCurrentIndex(index if index >= 0 else 0)

        self.reference = QSpinBox()
        self.reference.setRange(1, max(1, self.frames()))
        self.reference.setValue(1)
        self.reference.setSuffix(f" of {self.frames()}")

        self.automatic = QCheckBox("Scale to fit")
        self.automatic.setChecked(style.vector_scale is None)
        self.scale = QDoubleSpinBox()
        self.scale.setDecimals(3)
        self.scale.setRange(0.001, 1000.0)
        self.scale.setValue(float(style.vector_scale or 1.0))
        self.scale.setSuffix(" Å per unit")
        self.scale.setEnabled(style.vector_scale is not None)
        self.automatic.toggled.connect(lambda on: self.scale.setEnabled(not on))

        self.threshold = QDoubleSpinBox()
        self.threshold.setDecimals(4)
        self.threshold.setRange(0.0, 1e6)
        self.threshold.setValue(float(style.vector_threshold))
        self.threshold.setToolTip("Atoms whose vector is shorter than this get no arrow.")

        self.note = QLabel()
        self.note.setWordWrap(True)

        form = QFormLayout(self)
        form.addRow("Draw", self.source)
        self._reference_row = QWidget()
        form.addRow("Reference frame", self.reference)
        form.addRow("Length", self.automatic)
        form.addRow("", self.scale)
        form.addRow("Ignore below", self.threshold)
        form.addRow(self.note)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.cancel)
        form.addRow(buttons)

        self.source.currentIndexChanged.connect(self.apply)
        self.automatic.toggled.connect(self.apply)
        self.scale.valueChanged.connect(self.apply)
        self.threshold.valueChanged.connect(self.apply)
        self.reference.valueChanged.connect(self.apply)
        self.apply()

    # ----------------------------------------------------------------- data
    def frames(self) -> int:
        document = getattr(self.main, "document", None)
        return int(getattr(document, "n_frames", 1) or 1)

    def available(self):
        data = getattr(self.main, "data", None)
        return vector_fields.fields(data, self.extra) if data is not None else []

    def chosen(self) -> str:
        return str(self.source.currentData())

    def _displacements(self) -> str:
        """Work out the displacements from the chosen frame; returns a note."""
        document = getattr(self.main, "document", None)
        data = getattr(self.main, "data", None)
        if document is None or data is None or self.frames() < 2:
            return "This file holds one frame, so there is nothing to compare with."
        frame = self.reference.value() - 1
        try:
            reference = document.frame_data(frame).structure
            found = displacements(data.structure, reference, label=f"frame {frame + 1}")
        except DisplacementError as e:
            self.extra.pop(DISPLACEMENTS, None)
            return f"Cannot compare with that frame: {e}"
        except Exception as e:  # a frame that cannot be read is not worth a crash
            self.extra.pop(DISPLACEMENTS, None)
            return f"Frame {frame + 1} could not be read ({e})."
        self.extra[DISPLACEMENTS] = found.vectors
        return found.text(data.structure)

    # ----------------------------------------------------------------- behaviour
    def apply(self) -> None:
        source = self.chosen()
        is_displacement = source == DISPLACEMENTS
        self.reference.setEnabled(is_displacement)
        message = ""
        if is_displacement:
            message = self._displacements()
        elif source not in (NONE, AUTO):
            field = vector_fields.by_key(self.main.data, source, self.extra)
            if field is not None:
                message = field.describe()
                biggest = float(field.sizes.max(initial=0.0))
                if self.automatic.isChecked() and biggest > 0:
                    self.scale.setValue(vector_fields.REACH / biggest)
        elif source == AUTO:
            message = "The magnetic moments, as before, with their own settings."
        self.note.setText(theme.span(message) if message else "")
        self.main.set_style(
            vector_source=source,
            vector_scale=None if self.automatic.isChecked() else float(self.scale.value()),
            vector_threshold=float(self.threshold.value()),
            vector_extra=dict(self.extra) if self.extra else None,
        )

    def cancel(self) -> None:
        source, scale, threshold, extra = self._was
        self.main.set_style(vector_source=source, vector_scale=scale,
                            vector_threshold=threshold, vector_extra=extra)  # fmt: skip
        self.reject()

    def summary(self) -> str:
        """What the dialog is currently reporting (tests, status bar)."""
        return self.note.text()


def displacement_vectors(main, reference: int = 0) -> np.ndarray | None:
    """Displacements of the current frame from ``reference``, for use without a
    dialog (the command binds straight to this when a trajectory is open)."""
    document = getattr(main, "document", None)
    data = getattr(main, "data", None)
    if document is None or data is None or int(getattr(document, "n_frames", 1) or 1) < 2:
        return None
    found = displacements(data.structure, document.frame_data(reference).structure,
                          label=f"frame {reference + 1}")  # fmt: skip
    return found.vectors
