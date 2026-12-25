"""Tidying the cell, rolling and twisting, and initial velocities (B34, B29, B36)."""

from __future__ import annotations

from PySide6.QtWidgets import QCheckBox, QComboBox, QLabel

from lumacryst.builders.cells import METHODS, CellError, rebox, reduce_cell, unskew
from lumacryst.builders.deform import AXES, DeformError, maxwell_boltzmann, roll, twist
from lumacryst.gui.builder_dialogs import _BuilderDialog, _ispin, _spin

#: What the cell dialog can do, in the order it is offered.
OPERATIONS = {
    "reduce": "Reduce — shortest lattice vectors for the same lattice",
    "unskew": "Unskew — bring every tilt within half the box beside it",
    "rebox": "Rebox — a box around a finite structure, or wrap a periodic one",
}


class CellDialog(_BuilderDialog):
    """Reduce, unskew or rebox the cell (B34).

    None of these change the crystal: each rewrites the periodicity, and the summary
    shows the cell before and after so that is visible rather than asserted.
    """

    def __init__(self, structure, parent=None):
        super().__init__("Tidy Cell", parent, picture=True)
        self.structure = structure
        self.operation = QComboBox()
        for key, label in OPERATIONS.items():
            self.operation.addItem(label, key)
        self.method = QComboBox()
        for key, label in METHODS.items():
            self.method.addItem(label, key)
        self.orient = QCheckBox("Also rotate into the form MD codes store (a along x)")
        self.padding = _spin(0.0, 60.0, 10.0, 1.0, " Å", 1)
        self.cubic = QCheckBox("Make the box cubic")
        self.before = QLabel()
        self.before.setWordWrap(True)
        self.form.addRow("Operation", self.operation)
        self.form.addRow("Method", self.method)
        self.form.addRow("", self.orient)
        self.form.addRow("Margin", self.padding)
        self.form.addRow("", self.cubic)
        self.form.addRow("Now", self.before)
        self.operation.currentIndexChanged.connect(self._retune)
        self.method.currentIndexChanged.connect(self._update)
        self.orient.toggled.connect(self._update)
        self.cubic.toggled.connect(self._update)
        self.padding.valueChanged.connect(self._update)
        self._describe_current()
        self._retune()

    def _describe_current(self) -> None:
        from lumacryst.builders.cells import _geometry, tilt_factor

        cell = self.structure.cell
        lengths, angles, volume = _geometry(cell)
        a, b, c = lengths
        alpha, beta, gamma = angles
        tilt = tilt_factor(cell)
        self.before.setText(
            f"a b c = {a:.3f} {b:.3f} {c:.3f} Å · "
            f"α β γ = {alpha:.2f} {beta:.2f} {gamma:.2f}° · "  # noqa: RUF001
            f"{volume:.2f} Å³ · worst tilt {tilt:.2f}"
            + (" (LAMMPS will refuse this)" if tilt > 0.5 else "")
        )

    def _retune(self, *_) -> None:
        """Show only the settings the chosen operation uses."""
        which = self.operation.currentData()
        for widget, used in ((self.method, which == "reduce"),
                             (self.orient, which == "unskew"),
                             (self.padding, which == "rebox"),
                             (self.cubic, which == "rebox")):  # fmt: skip
            widget.setEnabled(used)
            label = self.form.labelForField(widget)
            if label is not None:
                label.setEnabled(used)
        self._update()

    def params(self) -> dict:
        return {
            "operation": self.operation.currentData(),
            "method": self.method.currentData(),
            "orient": self.orient.isChecked(),
            "padding": round(self.padding.value(), 4),
            "cubic": self.cubic.isChecked(),
        }

    def _update(self, *_) -> None:
        params = self.params()
        atoms = self.structure.to_ase()
        try:
            if params["operation"] == "reduce":
                out, report = reduce_cell(atoms, params["method"])
            elif params["operation"] == "unskew":
                out, report = unskew(atoms, orient=params["orient"])
            else:
                out, report = rebox(atoms, padding=params["padding"], cubic=params["cubic"])
        except CellError as error:
            self._show(False, str(error))
            return
        self._show(True, report.summary())
        self.show_structure(out)


class DeformDialog(_BuilderDialog):
    """Roll a sheet into a tube, bend it to a radius, or twist it (B29)."""

    def __init__(self, structure, parent=None, mode: str = "roll"):
        super().__init__("Twist" if mode == "twist" else "Roll / Bend", parent, picture=True)
        self.structure = structure
        self.mode = mode
        self.along = QComboBox()
        self.normal = QComboBox()
        self.axis = QComboBox()
        for box in (self.along, self.normal, self.axis):
            for index, name in enumerate(AXES):
                box.addItem(name, index)
        self.along.setCurrentIndex(0)
        self.normal.setCurrentIndex(2)
        self.axis.setCurrentIndex(2)
        self.by = QComboBox()
        self.by.addItem("a full turn — close it into a tube", "tube")
        self.by.addItem("an angle", "angle")
        self.by.addItem("a radius", "radius")
        self.turn = _spin(1.0, 3600.0, 90.0, 5.0, "°", 1)
        self.radius = _spin(0.5, 200.0, 10.0, 0.5, " Å", 2)
        self.twist_by = _spin(-3600.0, 3600.0, 180.0, 10.0, "°", 1)
        self.vacuum = _spin(0.0, 60.0, 12.0, 1.0, " Å", 1)
        if mode == "twist":
            self.form.addRow("Twist about", self.axis)
            self.form.addRow("End to end", self.twist_by)
        else:
            self.form.addRow("Roll along", self.along)
            self.form.addRow("Sheet normal", self.normal)
            self.form.addRow("Roll by", self.by)
            self.form.addRow("Angle", self.turn)
            self.form.addRow("Radius", self.radius)
            self.form.addRow("Vacuum", self.vacuum)
        for box in (self.along, self.normal, self.axis, self.by):
            box.currentIndexChanged.connect(self._retune)
        for widget in (self.turn, self.radius, self.twist_by, self.vacuum):
            widget.valueChanged.connect(self._update)
        self._retune()

    def _retune(self, *_) -> None:
        if self.mode != "twist":
            which = self.by.currentData()
            for widget, used in ((self.turn, which == "angle"), (self.radius, which == "radius")):
                widget.setEnabled(used)
                label = self.form.labelForField(widget)
                if label is not None:
                    label.setEnabled(used)
        self._update()

    def params(self) -> dict:
        if self.mode == "twist":
            return {"axis": self.axis.currentData(), "turn": round(self.twist_by.value(), 4)}
        which = self.by.currentData()
        return {
            "along": self.along.currentData(),
            "normal": self.normal.currentData(),
            "turn": 360.0 if which == "tube" else round(self.turn.value(), 4),
            "radius": round(self.radius.value(), 4) if which == "radius" else 0.0,
            "vacuum": round(self.vacuum.value(), 4),
        }

    def _update(self, *_) -> None:
        params = self.params()
        atoms = self.structure.to_ase()
        try:
            if self.mode == "twist":
                out, report = twist(atoms, **params)
            else:
                out, report = roll(
                    atoms, along=params["along"], normal=params["normal"],
                    turn=params["turn"], vacuum=params["vacuum"],
                    radius=params["radius"] or None,
                )  # fmt: skip
        except DeformError as error:
            self._show(False, str(error))
            return
        text = report.summary()
        if report.warnings:
            text += "\n" + report.warnings[0]
        self._show(True, text)
        self.show_structure(out)


class VelocityDialog(_BuilderDialog):
    """Initial velocities from a Maxwell–Boltzmann distribution (B36)."""

    def __init__(self, structure, parent=None):
        super().__init__("Initial Velocities", parent)
        self.structure = structure
        self.temperature = _spin(0.0, 10000.0, 300.0, 25.0, " K", 1)
        self.stationary = QCheckBox("Remove the net momentum, so the cell does not drift")
        self.stationary.setChecked(True)
        self.no_rotation = QCheckBox("Remove the net spin (for a cluster or molecule)")
        self.exact = QCheckBox("Rescale to exactly this temperature")
        self.seed = _ispin(0, 1_000_000, 0)
        self.form.addRow("Temperature", self.temperature)
        self.form.addRow("", self.stationary)
        self.form.addRow("", self.no_rotation)
        self.form.addRow("", self.exact)
        self.form.addRow("Random seed", self.seed)
        self.temperature.valueChanged.connect(self._update)
        self.seed.valueChanged.connect(self._update)
        for box in (self.stationary, self.no_rotation, self.exact):
            box.toggled.connect(self._update)
        self._update()

    def params(self) -> dict:
        return {
            "temperature": round(self.temperature.value(), 4),
            "stationary": self.stationary.isChecked(),
            "no_rotation": self.no_rotation.isChecked(),
            "exact": self.exact.isChecked(),
            "seed": int(self.seed.value()),
        }

    def _update(self, *_) -> None:
        try:
            _atoms, report = maxwell_boltzmann(self.structure.to_ase(), **self.params())
        except DeformError as error:
            self._show(False, str(error))
            return
        self._show(True, report.summary())


class DislocationDialog(_BuilderDialog):
    """Insert a straight dislocation into the bulk crystal (B19)."""

    def __init__(self, structure, parent=None):
        from PySide6.QtWidgets import QLineEdit

        from lumacryst.builders.dislocation import CUBIC_CONSTANTS, PRESETS

        super().__init__("Dislocation", parent, picture=True)
        self.structure = structure
        self.preset = QComboBox()
        self.preset.addItem("Custom", None)
        for name in PRESETS:
            self.preset.addItem(name, name)
        self.line = QLineEdit("1 1 -2")
        self.plane = QLineEdit("1 1 1")
        self.burgers = QLineEdit("-0.5 0.5 0")
        self.burgers.setToolTip("b in fractions of the cell vectors: ½[1̄10] is -0.5 0.5 0")
        self.radius = _spin(5.0, 200.0, 30.0, 5.0, " Å", 1)
        self.length = _spin(0.0, 500.0, 0.0, 5.0, " Å", 1)
        self.length.setSpecialValueText("one repeat")
        self.shell = _spin(0.0, 50.0, 5.0, 1.0, " Å", 1)
        self.elastic = QComboBox()
        self.elastic.addItem("Isotropic (Poisson's ratio)", "iso")
        self.elastic.addItem("Anisotropic, cubic (C11, C12, C44)", "cubic")
        self.nu = _spin(-0.9, 0.49, 0.33, 0.01, "", 3)
        self.c11 = _spin(1.0, 2000.0, 168.4, 1.0, " GPa", 1)
        self.c12 = _spin(1.0, 2000.0, 121.4, 1.0, " GPa", 1)
        self.c44 = _spin(1.0, 2000.0, 75.4, 1.0, " GPa", 1)
        symbols = set(structure.symbols)
        known = [el for el in symbols if el in CUBIC_CONSTANTS]
        if len(symbols) == 1 and known:
            c11, c12, c44 = CUBIC_CONSTANTS[known[0]]
            for box, value in ((self.c11, c11), (self.c12, c12), (self.c44, c44)):
                box.setValue(value)
            self.elastic.setCurrentIndex(1)
        self.what = QComboBox()
        self.what.addItem("Straight dislocation", "line")
        self.what.addItem("Loop (a disc of planes out or in)", "loop")
        self.loop_kind = QComboBox()
        self.loop_kind.addItem("Vacancy loop (planes taken out)", "vacancy")
        self.loop_kind.addItem("Interstitial loop (planes put in)", "interstitial")
        self.loop_plane = QLineEdit("1 1 1")
        self.loop_plane.setToolTip("fcc: a {111} plane (Frank loop, b = ⅓<111>). bcc: (1 1 1) "
                                   "for ½<111> or (1 0 0) for <100>")  # fmt: skip
        self.loop_radius = _spin(2.0, 200.0, 10.0, 1.0, " Å", 1)
        self.loop_centre = QLineEdit("0.5 0.5 0.5")
        self.loop_centre.setToolTip("The loop's centre in fractions of the cell vectors")
        self.form.addRow("Build", self.what)
        self.form.addRow("Loop", self.loop_kind)
        self.form.addRow("Loop plane (hkl)", self.loop_plane)
        self.form.addRow("Loop radius", self.loop_radius)
        self.form.addRow("Loop centre", self.loop_centre)
        self.form.addRow("Preset", self.preset)
        self.form.addRow("Line direction [uvw]", self.line)
        self.form.addRow("Glide plane (hkl)", self.plane)
        self.form.addRow("Burgers vector b", self.burgers)
        self.form.addRow("Cylinder radius", self.radius)
        self.form.addRow("Length along the line", self.length)
        self.form.addRow("Fixed outer shell", self.shell)
        self.form.addRow("Elastic field", self.elastic)
        self.form.addRow("Poisson's ratio", self.nu)
        self.form.addRow("C11", self.c11)
        self.form.addRow("C12", self.c12)
        self.form.addRow("C44", self.c44)
        self.preset.currentIndexChanged.connect(self._preset)
        self.elastic.currentIndexChanged.connect(self._retune)
        self.what.currentIndexChanged.connect(self._retune)
        self.loop_kind.currentIndexChanged.connect(self._update)
        for w in (self.loop_plane, self.loop_centre):
            w.textChanged.connect(self._update)
        self.loop_radius.valueChanged.connect(self._update)
        for w in (self.line, self.plane, self.burgers):
            w.textChanged.connect(self._update)
        for w in (self.radius, self.length, self.shell, self.nu, self.c11, self.c12, self.c44):
            w.valueChanged.connect(self._update)
        self._retune()

    def _preset(self, *_) -> None:
        from lumacryst.builders.dislocation import PRESETS

        name = self.preset.currentData()
        if name is None:
            return
        line, plane, b, _lattice = PRESETS[name]
        for w, v in ((self.line, line), (self.plane, plane), (self.burgers, b)):
            w.blockSignals(True)
            w.setText(" ".join(f"{x:g}" for x in v))
            w.blockSignals(False)
        self._update()

    def _retune(self, *_) -> None:
        cubic = self.elastic.currentData() == "cubic"
        loop = self.what.currentData() == "loop"
        line = not loop
        rows = [
            (self.nu, line and not cubic),
            (self.c11, line and cubic),
            (self.c12, line and cubic),
            (self.c44, line and cubic),
        ]
        rows += [
            (w, line)
            for w in (
                self.preset,
                self.line,
                self.plane,
                self.burgers,
                self.radius,
                self.length,
                self.shell,
                self.elastic,
            )
        ]
        rows += [(w, loop) for w in (self.loop_kind, self.loop_plane, self.loop_radius,
                                     self.loop_centre)]  # fmt: skip
        for widget, used in rows:
            widget.setVisible(used)
            label = self.form.labelForField(widget)
            if label is not None:
                label.setVisible(used)
        self._update()

    @staticmethod
    def _triple(text: str, kind=float) -> tuple:
        parts = text.replace(",", " ").split()
        if len(parts) != 3:
            raise ValueError("give three numbers")
        return tuple(kind(float(p)) if kind is int else kind(p) for p in parts)

    def step(self):
        """The step this dialog builds: a straight dislocation or a loop."""
        from lumacryst.pipeline.steps import InsertDislocation, InsertLoop

        if self.what.currentData() == "loop":
            return InsertLoop(**self.loop_params())
        return InsertDislocation(**self.params())

    def loop_params(self) -> dict:
        return {
            "plane": self._triple(self.loop_plane.text(), int),
            "radius": round(self.loop_radius.value(), 4),
            "kind": self.loop_kind.currentData(),
            "centre": self._triple(self.loop_centre.text()),
        }

    def params(self) -> dict:
        cubic = ()
        if self.elastic.currentData() == "cubic":
            cubic = (self.c11.value(), self.c12.value(), self.c44.value())
        return {
            "line": self._triple(self.line.text(), int),
            "plane": self._triple(self.plane.text(), int),
            "burgers": self._triple(self.burgers.text()),
            "radius": round(self.radius.value(), 4),
            "length": round(self.length.value(), 4),
            "nu": round(self.nu.value(), 4),
            "cubic": cubic,
            "fixed_shell": round(self.shell.value(), 4),
        }

    def _update(self, *_) -> None:
        from lumacryst.builders.crystals import BuildError
        from lumacryst.builders.dislocation import build_dislocation

        if self.what.currentData() == "loop":
            from lumacryst.builders.dislocation_loop import build_loop

            try:
                p = self.loop_params()
                out, report = build_loop(self.structure.to_ase(), p["plane"], p["radius"],
                                         p["kind"], p["centre"])  # fmt: skip
            except (BuildError, ValueError) as error:
                self._show(False, str(error))
                return
            self._show(True, "<br>".join([report.summary(), *report.notes]))
            self.show_structure(out)
            return
        try:
            p = self.params()
            out, report = build_dislocation(
                self.structure.to_ase(), p["line"], p["plane"], p["burgers"],
                radius=p["radius"], length=p["length"], nu=p["nu"],
                cubic=p["cubic"] or None, fixed_shell=p["fixed_shell"],
            )  # fmt: skip
        except (BuildError, ValueError) as error:
            self._show(False, str(error))
            return
        self._show(True, report.summary())
        self.show_structure(out)
