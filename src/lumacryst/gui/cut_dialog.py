"""Slice dialog (E12): cut away part of the view to look inside a structure."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from lumacryst.gui import theme
from lumacryst.visual import cut as cut_plane

STEPS = 1000
#: Named directions: the label, the normal, and whether it needs a cell.
DIRECTIONS = (("a* (1 0 0)", (1.0, 0.0, 0.0), True), ("b* (0 1 0)", (0.0, 1.0, 0.0), True),
              ("c* (0 0 1)", (0.0, 0.0, 1.0), True), ("Diagonal (1 1 1)", (1.0, 1.0, 1.0), True),
              ("x", (1.0, 0.0, 0.0), False), ("y", (0.0, 1.0, 0.0), False),
              ("z", (0.0, 0.0, 1.0), False))  # fmt: skip


def _spin(decimals=3, step=0.05) -> QDoubleSpinBox:
    s = QDoubleSpinBox()
    s.setRange(-1e6, 1e6)
    s.setDecimals(decimals)
    s.setSingleStep(step)
    return s


class CutDialog(QDialog):
    """Applies to the view as you change it; Cancel puts the whole structure back."""

    FIELDS = ("cut_normal", "cut_offset", "cut_thickness", "cut_flip", "cut_show_plane")

    def __init__(self, main):
        super().__init__(main)
        self.main = main
        self.setWindowTitle("Slice")
        self.resize(460, 330)
        self._style = main.style_
        self._syncing = True
        s = main.data.structure if main.data else None
        self.has_cell = bool(s is not None and s.has_cell)

        self.enabled = QCheckBox("Cut away part of the view")
        self.enabled.setChecked(main.style_.cut_normal is not None)
        self.direction = QComboBox()
        for label, normal, needs_cell in DIRECTIONS:
            if needs_cell == self.has_cell:
                self.direction.addItem(label, normal)
        self.direction.addItem("Custom…", None)
        self.h, self.k, self.l = (_spin(2, 1.0) for _ in range(3))
        custom = QWidget()
        row = QHBoxLayout(custom)
        row.setContentsMargins(0, 0, 0, 0)
        for w in (self.h, self.k, self.l):
            row.addWidget(w)
        self.custom_row = custom
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, STEPS)
        self.offset = _spin()
        where = QWidget()
        row = QHBoxLayout(where)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.slider, 3)
        row.addWidget(self.offset, 1)
        self.thickness = _spin()
        self.thickness.setRange(0.0, 1e6)
        self.thickness.setSpecialValueText("everything on one side")
        self.flip = QCheckBox("Keep the other side")
        self.show_plane = QCheckBox("Draw the cutting plane")
        self.show_plane.setChecked(main.style_.cut_show_plane)
        self.note = QLabel()
        self.note.setWordWrap(True)
        unit = "units of d" if self.has_cell else "Å"
        hint = QLabel(theme.span(f"The structure is not changed; distances are in {unit} "
                                 "along the normal."))  # fmt: skip
        hint.setWordWrap(True)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                              | QDialogButtonBox.StandardButton.Cancel)  # fmt: skip
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)

        form = QFormLayout()
        form.addRow("", self.enabled)
        form.addRow("Normal", self.direction)
        form.addRow("h k l" if self.has_cell else "x y z", custom)
        form.addRow("Plane at", where)
        form.addRow("Keep a slab", self.thickness)
        form.addRow("", self.flip)
        form.addRow("", self.show_plane)
        form.addRow(hint)
        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(self.note)
        lay.addWidget(bb)

        current = cut_plane.from_style(main.style_)
        if current is not None:
            self._show_normal(current.normal)
            self.thickness.setValue(current.thickness)
            self.flip.setChecked(current.flip)
        else:
            self._show_normal(self.direction.itemData(0) or (0.0, 0.0, 1.0))
        self._syncing = False
        self._rescale(current.offset if current else None)
        self.direction.currentIndexChanged.connect(self._direction_changed)
        self.slider.valueChanged.connect(self._slider_moved)
        for w in (self.h, self.k, self.l):
            w.valueChanged.connect(self._normal_changed)
        self.offset.valueChanged.connect(self.apply)
        self.thickness.valueChanged.connect(self.apply)
        for c in (self.enabled, self.flip, self.show_plane):
            c.toggled.connect(self.apply)
        self.apply()

    # -- the plane
    def normal(self) -> tuple[float, float, float]:
        return (round(self.h.value(), 4), round(self.k.value(), 4), round(self.l.value(), 4))

    def _show_normal(self, normal) -> None:
        self._syncing = True
        try:
            for w, v in zip((self.h, self.k, self.l), normal, strict=True):
                w.setValue(float(v))
            index = next((i for i in range(self.direction.count())
                          if self.direction.itemData(i)
                          and np.allclose(self.direction.itemData(i), normal)), None)  # fmt: skip
            self.direction.setCurrentIndex(self.direction.count() - 1 if index is None else index)
        finally:
            self._syncing = False

    def _direction_changed(self, *_):
        normal = self.direction.currentData()
        if normal is not None:
            self._show_normal(normal)
            self._rescale()
        self.custom_row.setEnabled(self.direction.currentData() is None)
        self.apply()

    def _normal_changed(self, *_):
        if self._syncing:
            return
        self._rescale()
        self.apply()

    def _rescale(self, offset: float | None = None) -> None:
        """Set the slider to the span of the structure along the current normal."""
        s = self.main.data.structure if self.main.data else None
        if s is None or not np.any(self.normal()):
            return
        cell = s.cell if s.has_cell else None
        lo, hi = cut_plane.span(np.asarray(s.positions), cell, self.normal())
        self._lo, self._hi = lo, hi
        value = offset if offset is not None else (lo + hi) / 2
        self._syncing = True
        try:
            self.offset.setRange(lo - (hi - lo), hi + (hi - lo))
            self.offset.setSingleStep((hi - lo) / 50 or 0.01)
            self.offset.setValue(value)
            self.thickness.setSingleStep((hi - lo) / 50 or 0.01)
            self.slider.setValue(self._to_slider(value))
        finally:
            self._syncing = False

    def _to_slider(self, value: float) -> int:
        span = self._hi - self._lo or 1.0
        return round(float(np.clip((value - self._lo) / span, 0, 1)) * STEPS)

    def _slider_moved(self, value: int) -> None:
        if self._syncing:
            return
        self._syncing = True
        try:
            self.offset.setValue(self._lo + (self._hi - self._lo) * value / STEPS)
        finally:
            self._syncing = False
        self.apply()

    # -- applying
    def settings(self) -> dict:
        if not self.enabled.isChecked() or not np.any(self.normal()):
            return {"cut_normal": None}
        return {
            "cut_normal": self.normal(),
            "cut_offset": round(self.offset.value(), 6),
            "cut_thickness": round(self.thickness.value(), 6),
            "cut_flip": self.flip.isChecked(),
            "cut_show_plane": self.show_plane.isChecked(),
        }

    def apply(self, *_):
        if self._syncing:
            return
        on = self.enabled.isChecked()
        for w in (self.direction, self.slider, self.offset, self.thickness, self.flip,
                  self.show_plane, self.custom_row):  # fmt: skip
            w.setEnabled(on)
        if on:
            self.custom_row.setEnabled(self.direction.currentData() is None)
            if not self._syncing and self.slider.isEnabled():
                self._syncing = True
                self.slider.setValue(self._to_slider(self.offset.value()))
                self._syncing = False
        self.main.set_style(**self.settings())
        self._describe()

    def _describe(self) -> None:
        s = self.main.data.structure if self.main.data else None
        if s is None:
            return
        scene = self.main.graph.render_scene
        shown = sum(len(b) for b in scene.spheres if b.role == "atom")
        self.note.setText(f"{shown} of the drawn atoms are left." if self.enabled.isChecked()
                          else theme.span("Nothing is cut away."))  # fmt: skip

    def reject(self) -> None:
        self.main.set_style(**{f: getattr(self._style, f) for f in self.FIELDS})
        super().reject()
