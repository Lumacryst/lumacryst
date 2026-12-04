"""Look along a lattice direction or normal to a plane (G08)."""

from __future__ import annotations

import numpy as np
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QRadioButton,
    QSpinBox,
    QVBoxLayout,
)

from lumacryst.builders.crystals import BuildError
from lumacryst.builders.orient import cartesian, normal_of
from lumacryst.gui import theme

COMMON = {
    "[0 0 1]": (False, (0, 0, 1)),
    "[1 1 0]": (False, (1, 1, 0)),
    "[1 1 1]": (False, (1, 1, 1)),
    "(1 0 0)": (True, (1, 0, 0)),
    "(1 1 0)": (True, (1, 1, 0)),
    "(1 1 1)": (True, (1, 1, 1)),
}


class ViewDirectionDialog(QDialog):
    """Three indices and a choice: a direction to look along, or a plane to face."""

    def __init__(self, main, plane: bool = False):
        super().__init__(main)
        self.main = main
        self.setWindowTitle("View Direction")
        self._camera = main.camera_state()

        self.direction = QRadioButton("Along the direction [u v w]")
        self.plane = QRadioButton("Normal to the plane (h k l)")
        (self.plane if plane else self.direction).setChecked(True)
        self.spins = []
        row = QHBoxLayout()
        for i, start in enumerate((0, 0, 1)):
            sp = QSpinBox()
            sp.setRange(-99, 99)
            sp.setValue(start)
            sp.setToolTip("Index " + "uvw"[i] + " / " + "hkl"[i])
            sp.valueChanged.connect(self.apply)
            row.addWidget(sp)
            self.spins.append(sp)
        row.addStretch(1)
        self.flip = QCheckBox("From the other side")
        self.flip.toggled.connect(self.apply)
        self.note = QLabel()
        self.note.setWordWrap(True)
        self.direction.toggled.connect(self.apply)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                                   | QDialogButtonBox.StandardButton.Cancel)  # fmt: skip
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addWidget(self.direction)
        lay.addWidget(self.plane)
        lay.addLayout(row)
        lay.addWidget(self.flip)
        lay.addWidget(self.note)
        lay.addWidget(buttons)
        self.apply()

    def indices(self) -> tuple[int, int, int]:
        return tuple(sp.value() for sp in self.spins)  # type: ignore[return-value]

    def vector(self) -> np.ndarray | None:
        """The Cartesian direction the camera should look from, or None if it is (0 0 0)."""
        cell = self.main.data.structure.cell
        idx = self.indices()
        if not any(idx):
            return None
        try:
            v = normal_of(cell, idx) if self.plane.isChecked() else cartesian(cell, idx)
        except (BuildError, np.linalg.LinAlgError):
            return None
        v = np.asarray(v, float)
        return -v if self.flip.isChecked() else v

    def apply(self) -> bool:
        v = self.vector()
        if v is None:
            self.note.setText(theme.span("Give at least one non-zero index."))
            return False
        ok = self.main.look_towards(v)
        idx = self.indices()
        label = f"({idx[0]} {idx[1]} {idx[2]})" if self.plane.isChecked() \
            else f"[{idx[0]} {idx[1]} {idx[2]}]"  # fmt: skip
        what = "facing the plane" if self.plane.isChecked() else "looking along"
        self.note.setText(theme.span(f"{what.capitalize()} {label}"))
        return ok

    def reject(self) -> None:
        self.main.restore_camera(self._camera)
        super().reject()
