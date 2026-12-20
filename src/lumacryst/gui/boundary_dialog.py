"""Grain-boundary builder: pick a Σ, then a boundary plane (B18)."""

from __future__ import annotations

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QWidget,
)

from lumacryst.builders.boundaries import (
    MAX_SIGMA,
    BoundaryError,
    grain_boundary,
    planes_for,
    sigma_values,
)
from lumacryst.gui.builder_dialogs import _BuilderDialog, _ispin, _spin

#: Common rotation axes, offered as a shortcut past the spin boxes.
AXES = ((0, 0, 1), (1, 1, 0), (1, 1, 1), (1, 1, 2))


#: How long a choice must rest before the boundary is built, in ms.
SETTLE_MS = 250


class BoundaryDialog(_BuilderDialog):
    """Build a CSL grain boundary from the open crystal.

    The rotation angle is deliberately not typeable. Only a discrete set of angles
    gives a coincidence lattice, and a rounded one gives none at all, so the choice
    offered is a Σ and the exact angles that belong to it.
    """

    def __init__(self, structure, parent=None):
        super().__init__("Grain Boundary", parent, picture=True)
        self.structure = structure
        self.u, self.v, self.w = _ispin(-9, 9, 0), _ispin(-9, 9, 0), _ispin(-9, 9, 1)
        axis = QWidget()
        row = QHBoxLayout(axis)
        row.setContentsMargins(0, 0, 0, 0)
        for widget in (self.u, self.v, self.w):
            row.addWidget(widget)
            widget.valueChanged.connect(lambda *_: self._axis_settle.start())
        self.cutoff = _ispin(3, MAX_SIGMA, 13)
        self.cutoff.valueChanged.connect(lambda *_: self._axis_settle.start())
        self.sigmas = QListWidget()
        self.sigmas.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.sigmas.setMinimumHeight(90)
        self.sigmas.currentRowChanged.connect(self._fill_planes)
        self.planes = QListWidget()
        self.planes.setMinimumHeight(110)
        self.planes.currentRowChanged.connect(self._update)
        self.expand = _ispin(1, 8, 2)
        self.vacuum = _spin(0.0, 60.0, 0.0, 1.0, " Å", 2)
        self.shift_a = _spin(0.0, 1.0, 0.0, 0.05, "", 3)
        self.shift_b = _spin(0.0, 1.0, 0.0, 0.05, "", 3)
        shift = QWidget()
        srow = QHBoxLayout(shift)
        srow.setContentsMargins(0, 0, 0, 0)
        for label, widget in (("a", self.shift_a), ("b", self.shift_b)):
            srow.addWidget(QLabel(label))
            srow.addWidget(widget)
        self.normal = QCheckBox("Keep c perpendicular to the boundary")
        self.form.addRow("Rotation axis [u v w]", axis)
        self.form.addRow("Σ up to", self.cutoff)
        self.form.addRow("Coincidence", self.sigmas)
        self.form.addRow("Boundary plane", self.planes)
        self.form.addRow("Expand grains", self.expand)
        self.form.addRow("Vacuum at each boundary", self.vacuum)
        self.form.addRow("In-plane shift", shift)
        self.form.addRow("", self.normal)
        for widget in (self.expand, self.vacuum, self.shift_a, self.shift_b):
            widget.valueChanged.connect(self._update)
        self.normal.toggled.connect(self._update)
        self._found: list = []
        self._built: dict = {}  # params → (atoms, report): going back to a choice is instant
        # Build once the choice has settled: typing an axis or running down a list with
        # the arrow keys would otherwise build every boundary passed on the way.
        self._settle = QTimer(self)
        self._settle.setSingleShot(True)
        self._settle.setInterval(SETTLE_MS)
        self._settle.timeout.connect(self._build)
        self._axis_settle = QTimer(self)
        self._axis_settle.setSingleShot(True)
        self._axis_settle.setInterval(SETTLE_MS)
        self._axis_settle.timeout.connect(self.refill)
        self.refill()

    # ------------------------------------------------------------------ the lists
    def axis(self) -> tuple[int, int, int]:
        return (self.u.value(), self.v.value(), self.w.value())

    def refill(self) -> None:
        """Enumerate Σ for the chosen axis."""
        self.sigmas.clear()
        self.planes.clear()
        self._found = []
        if not any(self.axis()):
            self._show(False, "The rotation axis cannot be [0 0 0].")
            return
        try:
            self._found = sigma_values(self.structure, self.axis(), self.cutoff.value())
        except BoundaryError as error:
            self._show(False, str(error))
            return
        for entry in self._found:
            for index, angle in enumerate(entry.angles):
                item = QListWidgetItem(f"Σ{entry.sigma:<4d} {angle:9.4f}°")
                item.setData(Qt.ItemDataRole.UserRole, (entry.sigma, index, angle))
                self.sigmas.addItem(item)
        if self.sigmas.count():
            self.sigmas.setCurrentRow(0)
        else:
            self._show(False, f"No Σ up to {self.cutoff.value()} about that axis.")

    def _choice(self):
        item = self.sigmas.currentItem()
        return item.data(Qt.ItemDataRole.UserRole) if item else None

    def _fill_planes(self, *_) -> None:
        self.planes.clear()
        choice = self._choice()
        if choice is None:
            return
        _sigma, _index, angle = choice
        first = None
        self.planes.blockSignals(True)
        for plane in planes_for(self.axis(), angle):
            item = QListWidgetItem(plane.describe())
            item.setData(Qt.ItemDataRole.UserRole, plane.plane)
            self.planes.addItem(item)
            if first is None and plane.kind == "Symmetric tilt":
                first = self.planes.count() - 1
        if self.planes.count():
            # the symmetric tilt is what most people come for (and what papers name)
            self.planes.setCurrentRow(first if first is not None else 0)
        self.planes.blockSignals(False)
        if not self.planes.count():
            self._show(False, "No boundary plane could be enumerated for that rotation.")
            return
        self._update()

    # ------------------------------------------------------------------ the result
    def params(self) -> dict:
        choice = self._choice() or (5, 0, 0.0)
        item = self.planes.currentItem()
        plane = item.data(Qt.ItemDataRole.UserRole) if item else (1, 0, 0)
        return {
            "axis": self.axis(),
            "sigma": int(choice[0]),
            "angle_index": int(choice[1]),
            "plane": tuple(int(v) for v in plane),
            "expand_times": self.expand.value(),
            "vacuum": round(self.vacuum.value(), 4),
            "ab_shift": (round(self.shift_a.value(), 4), round(self.shift_b.value(), 4)),
            "normal": self.normal.isChecked(),
        }

    def _update(self, *_) -> None:
        """Build after the choice has settled (see ``SETTLE_MS``); at once if it was
        built before."""
        if not self.planes.count() or self._choice() is None:
            return
        if self._key() in self._built:
            self._settle.stop()
            self._build()
        else:
            self._show(True, "Building…")
            self._settle.start()

    def _key(self):
        choice = self._choice()
        return (repr(sorted(self.params().items())), choice[2] if choice else None)

    def _build(self) -> None:
        if not self.planes.count() or self._choice() is None:
            return
        params = self.params()
        choice = self._choice()
        key = self._key()
        if key in self._built:
            atoms, report = self._built[key]
            self._report(atoms, report)
            return
        try:
            atoms, report = grain_boundary(
                self.structure,
                axis=params["axis"],
                sigma=params["sigma"],
                angle=choice[2],
                plane=params["plane"],
                expand_times=params["expand_times"],
                vacuum=params["vacuum"],
                ab_shift=params["ab_shift"],
                normal=params["normal"],
            )
        except BoundaryError as error:
            self._show(False, str(error))
            return
        if len(self._built) > 64:
            self._built.clear()
        self._built[key] = (atoms, report)
        self._report(atoms, report)

    def _report(self, atoms, report) -> None:
        text = f"{atoms.get_chemical_formula()} · {report.summary()}"
        notes = [w for w in report.warnings if not w.startswith("Atoms that the two grains")]
        if notes:
            text += "<br>" + "<br>".join(notes)
        self._show(True, text)
        self.show_structure(atoms)
