"""Dialogs that change the structure itself: strain, tidy up, orient, merge, rattle
(B12, B15, B27, B30, B31). Each returns a pipeline step, so every change is undoable."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from lumacryst.gui import theme
from lumacryst.gui.background import run_files
from lumacryst.pipeline.steps import (
    Center,
    ChangeSetting,
    ConvertUnits,
    CoreShell,
    InsertCrack,
    InsertStackingFault,
    MergeStructures,
    OrientCrystal,
    Rattle,
    RemoveDuplicates,
    RoundCoordinates,
    Separate,
    SetElement,
    SetOccupancy,
    SortAtoms,
    SpinSpiral,
    Step,
    StepError,
    Strain,
    SwapAxes,
)

VOIGT = ("εxx", "εyy", "εzz", "εyz", "εxz", "εxy")


def _spin(lo, hi, value=0.0, step=0.1, suffix="", decimals=3) -> QDoubleSpinBox:
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(decimals)
    s.setSingleStep(step)
    s.setValue(value)
    s.setSuffix(suffix)
    return s


def _int_spin(value=0, lo=-99, hi=99) -> QSpinBox:
    s = QSpinBox()
    s.setRange(lo, hi)
    s.setValue(value)
    return s


def _row(*widgets) -> QWidget:
    w = QWidget()
    h = QHBoxLayout(w)
    h.setContentsMargins(0, 0, 0, 0)
    for x in widgets:
        h.addWidget(x)
    return w


class _StepDialog(QDialog):
    """A dialog that builds one step and shows what it will do."""

    def __init__(self, main, title: str):
        super().__init__(main)
        self.main = main
        self.setWindowTitle(title)
        self.form = QFormLayout()
        self.note = QLabel()
        self.note.setWordWrap(True)
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                                        | QDialogButtonBox.StandardButton.Cancel)  # fmt: skip
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        self.ok = self.buttons.button(QDialogButtonBox.StandardButton.Ok)
        lay = QVBoxLayout(self)
        lay.addLayout(self.form)
        lay.addWidget(self.note)
        lay.addWidget(self.buttons)

    @property
    def structure(self):
        return self.main.data.structure if self.main.data else None

    def step(self) -> Step:
        raise NotImplementedError

    def preview(self, step: Step) -> str:
        """What the step would do, tried out on the current data."""
        return step.describe()

    def _update(self, *_):
        try:
            step = self.step()
            text = self.preview(step)
        except (StepError, ValueError) as e:
            self.ok.setEnabled(False)
            self.note.setText(theme.span(str(e), "error"))
            return
        self.ok.setEnabled(True)
        self.note.setText(text)


class StrainDialog(_StepDialog):
    """Apply a strain to the cell (B12)."""

    PRESETS = (("Custom", None), ("Hydrostatic (all three axes)", "hydro"),
               ("Uniaxial along a", "a"), ("Uniaxial along b", "b"),
               ("Uniaxial along c", "c"), ("Biaxial in the ab plane", "ab"),
               ("Shear in the ab plane", "shear"))  # fmt: skip

    def __init__(self, main):
        super().__init__(main, "Strain")
        self.preset = QComboBox()
        for label, key in self.PRESETS:
            self.preset.addItem(label, key)
        self.preset.setCurrentIndex(1)
        self.amount = _spin(-50, 200, 1.0, 0.1, " %")
        self.components = [_spin(-50, 200, 0.0, 0.1, " %") for _ in VOIGT]
        self.scale = QCheckBox("Move the atoms with the cell")
        self.scale.setChecked(True)
        self.form.addRow("Strain", self.preset)
        self.form.addRow("Amount", self.amount)
        for label, w in zip(VOIGT, self.components, strict=True):
            self.form.addRow(label, w)
        self.form.addRow("", self.scale)
        self.preset.currentIndexChanged.connect(self._preset_changed)
        self.amount.valueChanged.connect(self._preset_changed)
        for w in self.components:
            w.valueChanged.connect(self._update)
        self.scale.toggled.connect(self._update)
        self._preset_changed()

    def _preset_changed(self, *_):
        key = self.preset.currentData()
        self.amount.setEnabled(key is not None)
        for w in self.components:
            w.setEnabled(key is None)
        if key is not None:
            v = self.amount.value()
            values = {"hydro": (v, v, v, 0, 0, 0), "a": (v, 0, 0, 0, 0, 0),
                      "b": (0, v, 0, 0, 0, 0), "c": (0, 0, v, 0, 0, 0),
                      "ab": (v, v, 0, 0, 0, 0), "shear": (0, 0, 0, 0, 0, v)}[key]  # fmt: skip
            for w, value in zip(self.components, values, strict=True):
                w.blockSignals(True)
                w.setValue(value)
                w.blockSignals(False)
        self._update()

    def step(self) -> Strain:
        voigt = tuple(round(w.value() / 100, 8) for w in self.components)
        return Strain(voigt, self.scale.isChecked())

    def preview(self, step: Strain) -> str:
        s = self.structure
        if s is None or not s.has_cell:
            raise StepError("straining needs a unit cell")
        volume = np.linalg.det(np.asarray(s.cell, float) @ step.matrix())
        before = np.linalg.det(np.asarray(s.cell, float))
        return f"{step.describe()} · volume {volume / before - 1:+.3%}"


class StressDialog(_StepDialog):
    """Strain the cell by the amount a stress causes (B33): ε = C⁻¹·sigma."""

    PRESETS = (("Custom", None), ("Pressure (hydrostatic)", "pressure"),
               ("Uniaxial along x", "x"), ("Uniaxial along y", "y"),
               ("Uniaxial along z", "z"), ("Biaxial in the xy plane", "xy"),
               ("Shear in the xy plane", "shear"))  # fmt: skip
    EXAMPLE = "176 121 121 0 0 0\n121 176 121 0 0 0\n121 121 176 0 0 0\n" \
              "0 0 0 82 0 0\n0 0 0 0 82 0\n0 0 0 0 0 82"  # fmt: skip

    def __init__(self, main):
        super().__init__(main, "Apply Stress")
        self.preset = QComboBox()
        for label, key in self.PRESETS:
            self.preset.addItem(label, key)
        self.preset.setCurrentIndex(2)
        self.amount = _spin(-500, 500, 1.0, 0.1, " GPa")
        self.amount.setToolTip("Tension is positive; a pressure is entered as a positive "
                               "number and compresses")  # fmt: skip
        self.components = [_spin(-500, 500, 0.0, 0.1, " GPa") for _ in VOIGT]
        self.matrix = QPlainTextEdit(self.EXAMPLE)
        self.matrix.setMaximumHeight(120)
        self.matrix.setToolTip("Elastic constants Cij in GPa: six rows of six, or the upper "
                               "triangle, in the same axes as the structure. The numbers "
                               "shown are an example (copper): replace them.")  # fmt: skip
        self.fit = QPushButton("Use the Fit")
        self.fit.setToolTip("The last fit of Electronic → Elastic Constants")
        self.fit.clicked.connect(self.use_fit)
        self.form.addRow("Stress", self.preset)
        self.form.addRow("Amount", self.amount)
        for label, w in zip(VOIGT, self.components, strict=True):
            self.form.addRow(label.replace("ε", "Stress "), w)
        self.form.addRow("Elastic constants", self.matrix)
        self.form.addRow("", self.fit)
        self.preset.currentIndexChanged.connect(self._preset_changed)
        self.amount.valueChanged.connect(self._preset_changed)
        for w in self.components:
            w.valueChanged.connect(self._update)
        self.matrix.textChanged.connect(self._update)
        self._preset_changed()

    def use_fit(self) -> bool:
        window = getattr(self.main, "elastic_window", None)
        result = getattr(window, "result", None) if window is not None else None
        if result is None:
            self.note.setText(
                theme.span(
                    "There is no fit yet: fit the elastic constants in "
                    "Electronic → Elastic Constants first.",
                    "error",
                )
            )
            return False
        self.matrix.setPlainText(
            "\n".join(" ".join(f"{v:.3f}" for v in row) for row in np.asarray(result.matrix, float))
        )
        return True

    def _preset_changed(self, *_):
        key = self.preset.currentData()
        self.amount.setEnabled(key is not None)
        for w in self.components:
            w.setEnabled(key is None)
        if key is not None:
            v = self.amount.value()
            values = {"pressure": (-v, -v, -v, 0, 0, 0), "x": (v, 0, 0, 0, 0, 0),
                      "y": (0, v, 0, 0, 0, 0), "z": (0, 0, v, 0, 0, 0),
                      "xy": (v, v, 0, 0, 0, 0), "shear": (0, 0, 0, 0, 0, v)}[key]  # fmt: skip
            for w, value in zip(self.components, values, strict=True):
                w.blockSignals(True)
                w.setValue(value)
                w.blockSignals(False)
        self._update()

    def report(self):
        from lumacryst.analysis.elastic_surface import parse_matrix
        from lumacryst.builders.crack import strain_for_stress

        return strain_for_stress([w.value() for w in self.components],
                                 parse_matrix(self.matrix.toPlainText()))  # fmt: skip

    def step(self) -> Strain:
        return Strain(tuple(round(v, 10) for v in self.report().strain), True)

    def preview(self, step: Strain) -> str:
        s = self.structure
        if s is None or not s.has_cell:
            raise StepError("applying a stress needs a unit cell")
        return self.report().summary()


class BicrystalDialog(_StepDialog):
    """Two grains with flat boundaries, at any angle (B26)."""

    def __init__(self, main):
        super().__init__(main, "Bicrystal")
        self.sides = [_spin(8.0, 600.0, value, 5.0, " Å", 1) for value in (80.0, 40.0, 40.0)]
        box_row = QHBoxLayout()
        for w in self.sides:
            box_row.addWidget(w)
        self.normal = QComboBox()
        self.axis = QComboBox()
        for axis in "xyz":
            self.normal.addItem(axis, axis)
            self.axis.addItem(axis, axis)
        self.axis.setCurrentIndex(2)
        self.angle = _spin(-180.0, 180.0, 20.0, 1.0, "°", 3)
        self.symmetric = QCheckBox("Turn the two grains by half the angle each, in opposite senses")
        self.symmetric.setChecked(True)
        self.fit = QCheckBox("Fit the box to the crystal along the rotation axis")
        self.fit.setChecked(True)
        self.coincident = QCheckBox("Fit the box to a coincidence of the two grains (a Σ angle)")
        self.coincident.setToolTip(
            "Rounds the sides in the boundary plane to a length both grains repeat over, "
            "so there are no seams at those faces. It exists only for coincidence angles, "
            "such as 36.87° about [0 0 1] (Σ5)"
        )
        self.second_grain = QComboBox()
        self.second_grain.addItem("The same crystal", None)
        self.second_grain.addItem("Another crystal, from a file…", "file")
        self.second_grain.currentIndexChanged.connect(self._second_changed)
        self.second_atoms = None
        self.second_label = ""
        self.merge = _spin(0.0, 5.0, 0.0, 0.1, " Å", 2)
        self.merge.setSpecialValueText("automatic")
        self.merge.setToolTip(
            "Of two atoms closer than this across a boundary one is removed; "
            "automatic is 0.7 of the crystal's nearest-neighbour distance"
        )
        self.direction = QLineEdit()
        self.direction.setPlaceholderText("u v w, e.g. 1 1 0; empty: the crystal as it is")
        self.direction.setToolTip(
            "The lattice direction to lie along the rotation axis. The crystal is turned "
            "for you; no need to re-cut its cell first"
        )
        self.reference = QLineEdit()
        self.reference.setPlaceholderText(
            "u v w, perpendicular to the first; empty: chosen for you"
        )
        self.reference.setToolTip(
            "The lattice direction to lie across: along the boundary normal for a tilt "
            "boundary (in a cubic crystal, the plane the grains are turned away from), "
            "along the next box axis for a twist boundary"
        )
        self.shift = [_spin(-50.0, 50.0, 0.0, 0.1, " Å", 3) for _ in range(3)]
        shift_row = QHBoxLayout()
        for w in self.shift:
            shift_row.addWidget(w)
        self.grid = [QSpinBox(), QSpinBox()]
        for w in self.grid:
            w.setRange(1, 20)
            w.setValue(5)
        self.grid_format = QComboBox()
        for label, key in (("POSCAR", "vasp"), ("Extended XYZ", "extxyz"),
                           ("LAMMPS data", "lammps-data")):  # fmt: skip
            self.grid_format.addItem(label, key)
        save_grid = QPushButton("Save a Grid of Shifts…")
        save_grid.setToolTip(
            "Write this bicrystal at a grid of rigid shifts of the second grain along the "
            "boundary, to find the shift of lowest energy (Surface → Grain-Boundary Energy)"
        )
        save_grid.clicked.connect(lambda: self.save_grid())
        grid_row = QHBoxLayout()
        grid_row.addWidget(self.grid[0])
        grid_row.addWidget(QLabel("×"))
        grid_row.addWidget(self.grid[1])
        grid_row.addWidget(self.grid_format)
        grid_row.addWidget(save_grid)
        self.form.addRow("Box (x, y, z)", box_row)
        self.form.addRow("Boundaries normal to", self.normal)
        self.form.addRow("Rotation axis", self.axis)
        self.form.addRow("Direction along the axis", self.direction)
        self.form.addRow("Direction across", self.reference)
        self.form.addRow("Misorientation angle", self.angle)
        self.form.addRow("", self.symmetric)
        self.form.addRow("", self.fit)
        self.form.addRow("", self.coincident)
        self.form.addRow("Second grain", self.second_grain)
        self.form.addRow("Shift of the second grain (x, y, z)", shift_row)
        self.form.addRow("Merge distance", self.merge)
        self.form.addRow("Shift scan", grid_row)
        for w in (*self.sides, self.angle, self.merge, *self.shift):
            w.valueChanged.connect(self._update)
        for w in (self.normal, self.axis):
            w.currentIndexChanged.connect(self._update)
        for w in (self.symmetric, self.fit, self.coincident):
            w.toggled.connect(self._update)
        for w in (self.direction, self.reference):
            w.textChanged.connect(self._update)
        self._update()

    def _second_changed(self, *_) -> None:
        if self.second_grain.currentData() == "file" and self.second_atoms is None:
            path, _ = QFileDialog.getOpenFileName(self, "Crystal for the second grain")
            if not path or not self.set_second(path):
                self.second_grain.blockSignals(True)
                self.second_grain.setCurrentIndex(0)
                self.second_grain.blockSignals(False)
        self._update()

    def set_second(self, path) -> bool:
        """Read the second grain's crystal from a file. False if it cannot be used."""
        from lumacryst.io.readers import ReadError, read_structure

        try:
            data = read_structure(path, bonds=False)
        except ReadError as error:
            self.note.setText(theme.span(str(error), "error"))
            return False
        if data.structure is None or not data.structure.has_cell:
            self.note.setText(theme.span("The second grain needs a periodic crystal.", "error"))
            return False
        self.second_atoms = data.structure.to_ase()
        self.second_label = f"{data.structure.formula} ({Path(path).name})"
        index = self.second_grain.findData("file")
        self.second_grain.setItemText(index, self.second_label)
        self.second_grain.setCurrentIndex(index)
        return True

    @staticmethod
    def _indices(field: QLineEdit, what: str):
        text = field.text().replace(",", " ").replace("[", " ").replace("]", " ").split()
        if not text:
            return None
        try:
            values = tuple(int(v) for v in text)
        except ValueError:
            raise ValueError(f"{what}: three whole numbers, like 1 1 0") from None
        if len(values) != 3 or not any(values):
            raise ValueError(f"{what}: three whole numbers, like 1 1 0")
        return values

    def save_grid(self, folder: str | None = None):
        """Write the bicrystal at a grid of in-plane shifts into a folder."""
        from lumacryst.builders.polycrystal import PolycrystalError, write_shift_grid

        try:
            step = self.step()
            self.preview(step)
        except (StepError, ValueError) as e:
            self.note.setText(theme.span(str(e), "error"))
            return None
        folder = folder or QFileDialog.getExistingDirectory(self, "Folder for the Shifted Cells")
        if not folder:
            return None
        try:
            structure, counts = self.structure, tuple(w.value() for w in self.grid)
            fmt, arguments = self.grid_format.currentData(), step._arguments()
            paths = run_files(self, "Writing the shifted cells", lambda: write_shift_grid(
                structure, folder, counts=counts, fmt=fmt, **arguments))  # fmt: skip
        except (PolycrystalError, ValueError, OSError) as e:
            self.note.setText(theme.span(str(e), "error"))
            return None
        self.note.setText(
            f"{len(paths)} structures written to {Path(folder).name}, with shifts.csv listing "
            "the shift of each. Run them with one set of settings and compare the energies in "
            "Surface → Grain-Boundary Energy."
        )
        return paths

    def step(self) -> Step:
        from lumacryst.pipeline.steps import BuildBicrystal

        return BuildBicrystal(
            box=tuple(round(float(w.value()), 3) for w in self.sides),
            normal=self.normal.currentData(), axis=self.axis.currentData(),
            angle=round(float(self.angle.value()), 4), symmetric=self.symmetric.isChecked(),
            fit=self.fit.isChecked(), merge=round(float(self.merge.value()), 3),
            shift=tuple(round(float(w.value()), 4) for w in self.shift),
            direction=self._indices(self.direction, "The direction along the axis"),
            reference=self._indices(self.reference, "The direction across"),
            coincident=self.coincident.isChecked(), **self._second_fields(),
        )  # fmt: skip

    def _second_fields(self) -> dict:
        atoms = self.second_atoms if self.second_grain.currentData() == "file" else None
        if atoms is None:
            return {}

        def rows(values):
            return tuple(tuple(round(float(x), 6) for x in row) for row in values)

        return {
            "second_symbols": tuple(atoms.get_chemical_symbols()),
            "second_positions": rows(atoms.positions),
            "second_cell": rows(atoms.cell[:]),
            "second_name": self.second_label,
        }

    def preview(self, step: Step) -> str:
        """What will be built, without building it: the kind, the fitted box and an
        estimate of the atoms (the build itself takes seconds for a large box)."""
        from lumacryst.builders.polycrystal import AXES, PolycrystalError, bicrystal_plan

        structure = self.structure
        if structure is None or not structure.has_cell:
            raise StepError("a bicrystal is built from a periodic crystal: open one first")
        if step.reference is not None and step.direction is None:
            raise StepError("the direction across needs the direction along the axis as well")
        try:
            plan = bicrystal_plan(structure, **{k: v for k, v in step._arguments().items()
                                                if k not in ("merge", "shift")})  # fmt: skip
        except PolycrystalError as error:
            raise StepError(str(error)) from error
        sides = [float(v) for v in plan.sides]
        period = plan.period
        placed = ""
        if plan.direction is not None:
            placed = " [{} {} {}] lies along {}, [{} {} {}] along {}.".format(
                *plan.direction, step.axis, *plan.reference, plan.across
            )
        density = len(structure) / abs(float(np.linalg.det(np.asarray(structure.cell, float))))
        count = density * sides[0] * sides[1] * sides[2]
        if count > 2_000_000:
            raise StepError(f"about {count:,.0f} atoms: ask for a smaller box")
        kind = "twist" if step.axis == step.normal else "tilt"
        text = (
            f"A {kind} boundary: two grains, each {sides[AXES[step.normal]] / 2:.1f} Å thick "
            f"along {step.normal}, about {count:,.0f} atoms in a {sides[0]:.2f} × "
            f"{sides[1]:.2f} × {sides[2]:.2f} Å box."
        )
        text += placed or " The crystal is used as it is oriented now."
        if period <= 0:
            text += (
                f" It has no lattice vector along {step.axis}: type the direction that is "
                "to lie along the axis."
            )
        text += (
            " Any angle can be built, so the grains do not in general repeat with the box "
            "along the boundary; Build → Grain Boundary makes the boundaries that do."
        )
        return text


class CellDialog(_StepDialog):
    """Set the cell's lengths and angles directly (B12)."""

    def __init__(self, main):
        super().__init__(main, "Edit Cell")
        from ase.cell import Cell

        structure = self.structure
        if structure is not None and structure.has_cell:
            start = [float(v) for v in Cell(np.asarray(structure.cell, float)).cellpar()]
        else:
            start = [10.0, 10.0, 10.0, 90.0, 90.0, 90.0]
        self.lengths = [_spin(0.1, 5000.0, v, 0.1, " Å", 5) for v in start[:3]]
        self.angles = [_spin(1.0, 179.0, v, 1.0, "°", 4) for v in start[3:]]
        length_row, angle_row = QHBoxLayout(), QHBoxLayout()
        for w in self.lengths:
            length_row.addWidget(w)
        for w in self.angles:
            angle_row.addWidget(w)
        self.scale = QCheckBox("Move the atoms with the cell")
        self.scale.setChecked(structure is not None and structure.has_cell)
        self.scale.setEnabled(structure is not None and structure.has_cell)
        self.scale.setToolTip(
            "Ticked: the atoms keep their fractional coordinates, so the crystal is strained. "
            "Unticked: they stay where they are in space and only the box changes"
        )
        self.form.addRow("a, b, c", length_row)
        self.form.addRow("alpha, beta, gamma", angle_row)
        self.form.addRow("", self.scale)
        for w in (*self.lengths, *self.angles):
            w.valueChanged.connect(self._update)
        self.scale.toggled.connect(self._update)
        self._update()

    def step(self) -> Step:
        from lumacryst.pipeline.steps import SetCell

        return SetCell(
            tuple(round(float(w.value()), 6) for w in self.lengths),
            tuple(round(float(w.value()), 6) for w in self.angles),
            self.scale.isChecked(),
        )

    def preview(self, step: Step) -> str:
        structure = self.structure
        new = step.new_cell(structure.cell if structure is not None else np.zeros((3, 3)))
        volume = abs(float(np.linalg.det(new)))
        text = f"The new cell has a volume of {volume:.3f} Å³"
        if structure is not None and structure.has_cell:
            old = abs(float(np.linalg.det(np.asarray(structure.cell, float))))
            text += f", {100 * (volume / old - 1):+.2f} % against {old:.3f} Å³ now."
            if step.scale_atoms:
                text += " The atoms are carried along: the crystal is strained by that much."
            else:
                text += (
                    " The atoms stay where they are: atoms outside the new box are not removed, "
                    "and they are drawn wrapped into it."
                )
        else:
            text += ". The structure has no cell yet; it gets this one, periodic in all three."
        return text


class CrackDialog(_StepDialog):
    """Put the displacement field of a crack tip into the crystal (B32)."""

    def __init__(self, main):
        super().__init__(main, "Crack")
        self.mode = QComboBox()
        for label, key in (("I: opening", "I"), ("II: sliding (in-plane shear)", "II"),
                           ("III: tearing (out-of-plane shear)", "III")):  # fmt: skip
            self.mode.addItem(label, key)
        self.k = _spin(0.0, 50.0, 0.5, 0.05, " MPa·√m")
        self.mu = _spin(0.1, 1000.0, 50.0, 1.0, " GPa", 2)
        self.nu = _spin(-0.9, 0.49, 0.30, 0.01, "", 3)
        self.front = QComboBox()
        self.normal = QComboBox()
        for axis in "xyz":
            self.front.addItem(axis, axis)
            self.normal.addItem(axis, axis)
        self.front.setCurrentIndex(2)
        self.normal.setCurrentIndex(1)
        self.tip = [_spin(0.0, 1.0, 0.5, 0.05, "", 3) for _ in range(3)]
        tip_row = QHBoxLayout()
        for w in self.tip:
            tip_row.addWidget(w)
        self.plane_stress = QCheckBox("Plane stress (a thin sheet)")
        self.vacuum = _spin(0.0, 100.0, 10.0, 1.0, " Å", 1)
        self.gamma = _spin(0.01, 20.0, 1.5, 0.1, " J/m²", 2)
        griffith = QPushButton("Set K to Griffith's")
        griffith.setToolTip("K = √(2·gamma·E'): where a brittle crack can just grow")
        griffith.clicked.connect(self.use_griffith)
        fit = QPushButton("Moduli from the Fit")
        fit.setToolTip("Shear modulus and Poisson's ratio (Hill averages) from the last fit "
                       "of Electronic → Elastic Constants")  # fmt: skip
        fit.clicked.connect(self.use_fit)
        self.form.addRow("Mode", self.mode)
        self.form.addRow("Stress intensity K", self.k)
        self.form.addRow("Shear modulus", self.mu)
        self.form.addRow("Poisson's ratio", self.nu)
        self.form.addRow("", fit)
        self.form.addRow("Surface energy", self.gamma)
        self.form.addRow("", griffith)
        self.form.addRow("Crack front along", self.front)
        self.form.addRow("Crack plane normal", self.normal)
        self.form.addRow("Tip at (fractional)", tip_row)
        self.form.addRow("", self.plane_stress)
        self.form.addRow("Vacuum across the crack", self.vacuum)
        for w in (self.k, self.mu, self.nu, self.vacuum, *self.tip):
            w.valueChanged.connect(self._update)
        for w in (self.mode, self.front, self.normal):
            w.currentIndexChanged.connect(self._update)
        self.plane_stress.toggled.connect(self._update)
        self._update()

    def use_griffith(self) -> None:
        from lumacryst.builders.crack import griffith_k

        young = 2 * self.mu.value() * (1 + self.nu.value())
        self.k.setValue(griffith_k(self.gamma.value(), young, self.nu.value(),
                                   self.plane_stress.isChecked()))  # fmt: skip

    def use_fit(self) -> bool:
        from lumacryst.builders.crack import isotropic_moduli

        window = getattr(self.main, "elastic_window", None)
        result = getattr(window, "result", None) if window is not None else None
        if result is None:
            self.note.setText(
                theme.span(
                    "There is no fit yet: fit the elastic constants in "
                    "Electronic → Elastic Constants first.",
                    "error",
                )
            )
            return False
        mu, nu, _young = isotropic_moduli(result.matrix)
        self.mu.setValue(mu)
        self.nu.setValue(nu)
        return True

    def step(self) -> InsertCrack:
        return InsertCrack(self.mode.currentData(), self.k.value(), self.mu.value(),
                           self.nu.value(), tuple(w.value() for w in self.tip),
                           self.front.currentData(), self.normal.currentData(),
                           self.plane_stress.isChecked(), self.vacuum.value())  # fmt: skip

    def preview(self, step: InsertCrack) -> str:
        from lumacryst.builders.crack import CrackError, insert_crack

        s = self.structure
        if s is None:
            raise StepError("open a structure first")
        if len(s) > 200_000:
            return step.describe()
        try:
            return insert_crack(s.to_ase(), **step._arguments())[1].summary()
        except CrackError as e:
            raise StepError(str(e)) from e


class CoreShellDialog(_StepDialog):
    """Shells for a shell-model potential (B35)."""

    ACTIONS = (("Add shells", "add"), ("Remove shells", "remove"),
               ("Bind shells to their cores", "bind"))  # fmt: skip

    def __init__(self, main):
        super().__init__(main, "Core–Shell Model")
        self.action = QComboBox()
        for label, key in self.ACTIONS:
            self.action.addItem(label, key)
        self.elements = QLineEdit(self._anions())
        self.elements.setPlaceholderText("e.g. O or Ti O")
        self.charges = QLineEdit()
        self.charges.setPlaceholderText("e.g. O -2.86  Ti -35.86")
        self.charges.setToolTip("The charge of each element's shell. The core keeps the rest "
                                "of the ion's charge, so set the ions' charges first")  # fmt: skip
        self.mass = _spin(0.0, 50.0, 10.0, 1.0, " %", 1)
        self.mass.setToolTip("The share of the ion's mass given to the shell: about 10 % for "
                             "shells that move in the dynamics, 0 for shells relaxed at "
                             "every step")  # fmt: skip
        self.cutoff = _spin(0.05, 3.0, 0.8, 0.05, " Å", 2)
        self.form.addRow("Action", self.action)
        self.form.addRow("Elements", self.elements)
        self.form.addRow("Shell charges", self.charges)
        self.form.addRow("Mass of the shell", self.mass)
        self.form.addRow("Pair within", self.cutoff)
        self.action.currentIndexChanged.connect(self._update)
        for w in (self.elements, self.charges):
            w.textChanged.connect(self._update)
        for w in (self.mass, self.cutoff):
            w.valueChanged.connect(self._update)
        self._update()

    def _anions(self) -> str:
        s = self.structure
        if s is None:
            return ""
        symbols = list(dict.fromkeys(s.to_ase().get_chemical_symbols()))
        return " ".join(x for x in symbols if x in ("O", "S", "Se", "F", "Cl", "Br", "I", "N"))

    def step(self) -> CoreShell:
        words = self.charges.text().replace(",", " ").replace("=", " ").split()
        if len(words) % 2:
            raise StepError("give the shell charges as pairs: an element, then its charge")
        try:
            charges = tuple((words[k], float(words[k + 1])) for k in range(0, len(words), 2))
        except ValueError as e:
            raise StepError("a shell charge is a number, e.g. O -2.86") from e
        action = self.action.currentData()
        self.charges.setEnabled(action == "add")
        self.mass.setEnabled(action == "add")
        self.cutoff.setEnabled(action == "bind")
        self.elements.setEnabled(action != "bind")
        return CoreShell(action, tuple(self.elements.text().replace(",", " ").split()),
                         charges, self.mass.value() / 100.0, self.cutoff.value())  # fmt: skip

    def preview(self, step: CoreShell) -> str:
        from lumacryst.builders.coreshell import CoreShellError

        s = self.structure
        if s is None:
            raise StepError("open a structure first")
        try:
            return step.run(s.to_ase())[1].summary()
        except CoreShellError as e:
            raise StepError(str(e)) from e


class SettingDialog(_StepDialog):
    """Another setting of the space group, or any change of axes (C06)."""

    def __init__(self, main):
        super().__init__(main, "Space-Group Setting")
        from lumacryst.builders import settings

        self.choice = QComboBox()
        self.typed = QLineEdit()
        self.typed.setPlaceholderText("e.g. c,a,b or a-b,a+b,c;0,0,1/4")
        self.typed.setToolTip("The new axes in terms of the old, then (after a semicolon) "
                              "the shift of the origin, as in International Tables")  # fmt: skip
        self.tolerance = _spin(0.00001, 0.5, 0.01, 0.01, " Å", 5)
        self.form.addRow("Setting", self.choice)
        self.form.addRow("Or type the axes", self.typed)
        self.form.addRow("Tolerance", self.tolerance)
        self._problem = ""
        s = self.structure
        try:
            found = settings.settings(s.to_ase()) if s is not None else []
        except settings.SettingError as e:
            found, self._problem = [], str(e)
        for entry in found:
            self.choice.addItem(entry.label, entry.hall_number)
        target = next((k for k, e in enumerate(found) if not e.current), 0)
        self.choice.setCurrentIndex(target)
        self.choice.currentIndexChanged.connect(self._update)
        self.typed.textChanged.connect(self._update)
        self.tolerance.valueChanged.connect(self._update)
        self._update()

    def step(self) -> ChangeSetting:
        text = self.typed.text().strip()
        self.choice.setEnabled(not text)
        if not text and self.choice.count() == 0:
            raise StepError(self._problem or "this structure has no space-group settings")
        return ChangeSetting(0 if text else int(self.choice.currentData()), text,
                             self.tolerance.value())  # fmt: skip

    def preview(self, step: ChangeSetting) -> str:
        from lumacryst.builders.settings import SettingError

        s = self.structure
        if s is None:
            raise StepError("open a structure first")
        try:
            return step.run(s.to_ase())[1].summary()
        except SettingError as e:
            raise StepError(str(e)) from e


class CleanDialog(_StepDialog):
    """Sort the atoms, drop duplicates, rename an element (B15)."""

    ACTIONS = (("Sort the atoms", "sort"), ("Remove duplicate atoms", "duplicates"),
               ("Rename an element", "rename"),
               ("Round the coordinates", "round"),
               ("Read the coordinates as another unit", "units"),
               ("Swap axes", "swap"),
               ("Set the occupancy of the selected sites", "occupancy"))  # fmt: skip
    SWAPS = (("x ↔ y (mirror image)", (1, 0, 2)), ("y ↔ z (mirror image)", (0, 2, 1)),
             ("x ↔ z (mirror image)", (2, 1, 0)), ("x → y → z → x (a rotation)", (2, 0, 1)),
             ("x → z → y → x (a rotation)", (1, 2, 0)))  # fmt: skip
    UNITS = (("bohr", "bohr"), ("nanometres", "nm"), ("picometres", "pm"))
    ORDERS = (("by element", "element"), ("along x", "x"), ("along y", "y"), ("along z", "z"),
              ("along a", "a"), ("along b", "b"), ("along c", "c"))  # fmt: skip

    def __init__(self, main):
        super().__init__(main, "Tidy Up")
        self.action = QComboBox()
        for label, key in self.ACTIONS:
            self.action.addItem(label, key)
        self.order = QComboBox()
        for label, key in self.ORDERS:
            self.order.addItem(label, key)
        self.reverse = QCheckBox("Reversed")
        self.tolerance = _spin(0.001, 5.0, 0.1, 0.01, " Å")
        self.same = QCheckBox("Only atoms of the same element")
        self.same.setChecked(True)
        self.decimals = QSpinBox()
        self.decimals.setRange(0, 12)
        self.decimals.setValue(4)
        self.fractional = QCheckBox("Fractional coordinates")
        self.fractional.setChecked(True)
        self.round_cell = QCheckBox("The cell too")
        self.unit = QComboBox()
        for label, key in self.UNITS:
            self.unit.addItem(label, key)
        self.old = QComboBox()
        self.new = QComboBox()
        for symbol in sorted(set(self.structure.symbols)) if self.structure else []:
            self.old.addItem(symbol, symbol)
        from ase.data import chemical_symbols

        for symbol in chemical_symbols[1:119]:
            self.new.addItem(symbol, symbol)
        self.form.addRow("Action", self.action)
        self.form.addRow("Order", _row(self.order, self.reverse))
        self.form.addRow("Within", self.tolerance)
        self.form.addRow("", self.same)
        self.form.addRow("Rename", _row(self.old, QLabel("→"), self.new))
        self.form.addRow("Decimals", _row(self.decimals, self.fractional, self.round_cell))
        self.form.addRow("Written in", self.unit)
        self.swap = QComboBox()
        for label, order in self.SWAPS:
            self.swap.addItem(label, order)
        self.occupancy = QLineEdit()
        self.occupancy.setPlaceholderText("Fe 0.6 Ni 0.4   (less than 1 in all: partly vacant)")
        self.form.addRow("Axes", self.swap)
        self.form.addRow("The sites hold", self.occupancy)
        self.swap.currentIndexChanged.connect(self._update)
        self.occupancy.textChanged.connect(self._update)
        self.action.currentIndexChanged.connect(self._action_changed)
        for w in (self.order, self.old, self.new, self.unit):
            w.currentIndexChanged.connect(self._update)
        self.tolerance.valueChanged.connect(self._update)
        self.decimals.valueChanged.connect(self._update)
        for c in (self.reverse, self.same, self.fractional, self.round_cell):
            c.toggled.connect(self._update)
        self._action_changed()

    def _action_changed(self, *_):
        key = self.action.currentData()
        for w in (self.order, self.reverse):
            w.setVisible(key == "sort")
        for w in (self.tolerance, self.same):
            w.setVisible(key == "duplicates")
        for w in (self.old, self.new):
            w.setVisible(key == "rename")
        for w in (self.decimals, self.fractional, self.round_cell):
            w.setVisible(key == "round")
        self.unit.setVisible(key == "units")
        self.swap.setVisible(key == "swap")
        self.occupancy.setVisible(key == "occupancy")
        self._update()

    def step(self) -> Step:
        key = self.action.currentData()
        if key == "sort":
            return SortAtoms(self.order.currentData(), self.reverse.isChecked())
        if key == "duplicates":
            return RemoveDuplicates(round(self.tolerance.value(), 4), self.same.isChecked())
        if key == "round":
            return RoundCoordinates(int(self.decimals.value()), self.fractional.isChecked(),
                                    self.round_cell.isChecked())  # fmt: skip
        if key == "units":
            return ConvertUnits(self.unit.currentData())
        if key == "swap":
            return SwapAxes(tuple(self.swap.currentData()))
        if key == "occupancy":
            words = self.occupancy.text().replace(",", " ").split()
            if len(words) % 2 or not words:
                raise StepError("give pairs of an element and a fraction: Fe 0.6 Ni 0.4")
            try:
                species = tuple((words[k], float(words[k + 1])) for k in range(0, len(words), 2))
            except ValueError as e:
                raise StepError("a fraction is a number such as 0.25") from e
            chosen = tuple(sorted(self.main.selection))
            if not chosen:
                raise StepError("Select the atoms on the sites to change first.")
            return SetOccupancy(chosen, species)
        s = self.structure
        old, new = self.old.currentData(), self.new.currentData()
        if s is None or not old:
            raise StepError("this structure has no elements to rename")
        indices = tuple(int(i) for i, sym in enumerate(s.symbols) if sym == old)
        if not indices:
            raise StepError(f"no {old} atoms here")
        if old == new:
            raise StepError("choose a different element")
        return SetElement(indices, new)

    def preview(self, step: Step) -> str:
        s = self.structure
        if isinstance(step, ConvertUnits) and s is not None and s.has_cell:
            import numpy as np

            a = float(np.linalg.norm(s.cell[0]))
            return f"a: {a:g} Å → {a * step.factor():g} Å"
        if isinstance(step, RemoveDuplicates) and s is not None:
            n = len(step.duplicates(s))
            if not n:
                raise StepError("No atoms are within that distance of one another.")
            return f"{n} atom(s) would go, {len(s) - n} left"
        return step.describe()


class CenterDialog(_StepDialog):
    """Centre the atoms in the cell, on the origin, or in new vacuum (B14)."""

    WAYS = (("In the unit cell", "cell"), ("On the origin", "origin"),
            ("In a box of vacuum", "vacuum"))  # fmt: skip

    def __init__(self, main):
        super().__init__(main, "Centre")
        self.about = QComboBox()
        for label, key in self.WAYS:
            self.about.addItem(label, key)
        self.vacuum = _spin(0.0, 100.0, 10.0, 0.5, " Å")
        self.axes = [QCheckBox(name) for name in ("a", "b", "c")]
        for box in self.axes:
            box.setChecked(True)
        self.form.addRow("Centre", self.about)
        self.form.addRow("Vacuum each side", self.vacuum)
        self.form.addRow("Along", _row(*self.axes))
        self.about.currentIndexChanged.connect(self._way_changed)
        self.vacuum.valueChanged.connect(self._update)
        for box in self.axes:
            box.toggled.connect(self._update)
        self._way_changed()

    def _way_changed(self, *_):
        self.vacuum.setVisible(self.about.currentData() == "vacuum")
        self._update()

    def step(self) -> Step:
        return Center(
            about=self.about.currentData(),
            vacuum=round(self.vacuum.value(), 3),
            axes=tuple(box.isChecked() for box in self.axes),
        )


class StackingFaultDialog(_StepDialog):
    """Put a stacking fault into the crystal by changing its stacking (R54)."""

    def __init__(self, main):
        super().__init__(main, "Stacking Fault")
        from lumacryst.builders.planar_fault import FCC_KINDS, HCP_KINDS, LABELS, _lattice_of
        from lumacryst.builders.stacking_fault import FaultError

        self.kind = QComboBox()
        self.lattice = None
        s = self.structure
        try:
            self.lattice = _lattice_of(s.to_ase())[0] if s is not None and s.has_cell else None
        except FaultError:
            self.lattice = None
        for key in HCP_KINDS if self.lattice == "hcp" else FCC_KINDS:
            self.kind.addItem(LABELS[key], key)
        self.hcp_layers = _int_spin(2, 1, 12)
        self.hcp_layers.setToolTip("How many planes in hcp stacking. An odd number turns the "
                                   "stacking round, so a periodic cell holds a second "
                                   "boundary")  # fmt: skip
        self.layers = _int_spin(12, 6, 120)
        self.layers.setToolTip("The least number of close-packed planes in the cell")
        self.position = _spin(0.0, 1.0, 0.5, 0.05, "", 2)
        self.position.setToolTip("Where the fault sits, as a fraction of the height")
        self.slab = QCheckBox("A slab with vacuum (one boundary, two surfaces)")
        self.slab.setToolTip("Unticked: a periodic cell with no surface, c tilted so that "
                             "the image carries on the stacking")  # fmt: skip
        self.vacuum = _spin(0.0, 100.0, 15.0, 1.0, " Å", 1)
        self.repeat = [_int_spin(1, 1, 40), _int_spin(1, 1, 40)]
        self.form.addRow("Fault", self.kind)
        self.form.addRow("Planes of hcp stacking", self.hcp_layers)
        self.form.addRow("Planes in the cell", self.layers)
        self.form.addRow("Fault at height", self.position)
        self.form.addRow("", self.slab)
        self.form.addRow("Vacuum", self.vacuum)
        self.form.addRow("Repeat in the plane", _row(*self.repeat))
        for w in (self.hcp_layers, self.layers, *self.repeat):
            w.valueChanged.connect(self._update)
        for w in (self.position, self.vacuum):
            w.valueChanged.connect(self._update)
        self.kind.currentIndexChanged.connect(self._update)
        self.slab.toggled.connect(self._update)
        self._update()

    def step(self) -> InsertStackingFault:
        return InsertStackingFault(
            kind=self.kind.currentData() or "intrinsic", layers=self.layers.value(),
            hcp_layers=self.hcp_layers.value(), position=self.position.value(),
            slab=self.slab.isChecked(), vacuum=self.vacuum.value(),
            repeat=(self.repeat[0].value(), self.repeat[1].value()),
        )  # fmt: skip

    def preview(self, step: InsertStackingFault) -> str:
        self.hcp_layers.setEnabled(step.kind == "hcp")
        self.vacuum.setEnabled(step.slab)
        if self.lattice is None:
            raise StepError("open an fcc crystal (the fault goes on {111}) or an hcp one "
                            "(on the basal plane), of one element")  # fmt: skip
        out = step.apply(self.main.data)
        text = out.metadata.get("stacking_fault", step.describe())
        return text.replace("\n", "<br>") + f"<br>{len(out.structure)} atoms."


class OrientDialog(_StepDialog):
    """Cut a new cell along chosen lattice directions (B27)."""

    def __init__(self, main):
        super().__init__(main, "Orient Crystal")
        self.vectors = [[_int_spin(1 if i == k else 0) for k in range(3)] for i in range(3)]
        # For a slab the useful question is "a rectangular cell in the surface plane",
        # which is c along [0 0 1]; for a bulk crystal [1 1 1] is the usual example.
        from lumacryst.analysis.dimensionality import classify

        slab = classify(main.data.structure if main.data is not None else None)[0] == "slab"
        self.axis = [_int_spin(v) for v in ((0, 0, 1) if slab else (1, 1, 1))]
        self.max_index = _int_spin(6, 1, 12)
        self.standard = QCheckBox("Turn a along x and b into the xy plane")
        self.standard.setChecked(True)
        find = QPushButton("Find an Orthogonal Cell")
        find.clicked.connect(self.find_orthogonal)
        for name, row in zip("abc", self.vectors, strict=True):
            self.form.addRow(f"New {name}", _row(*row))
        self.form.addRow("", self.standard)
        self.form.addRow("c along [u v w]", _row(*self.axis, self.max_index))
        self.form.addRow("", find)
        for w in [x for row in self.vectors for x in row]:
            w.valueChanged.connect(self._update)
        self.standard.toggled.connect(self._update)
        self._update()

    def directions(self):
        return [tuple(float(w.value()) for w in row) for row in self.vectors]

    def find_orthogonal(self) -> bool:
        from lumacryst.builders.crystals import BuildError
        from lumacryst.builders.orient import orthogonal_cell

        s = self.structure
        if s is None or not s.has_cell:
            return False
        axis = [w.value() for w in self.axis]
        try:
            found = orthogonal_cell(s.cell, axis, self.max_index.value())
        except BuildError as e:
            self.note.setText(theme.span(str(e), "error"))
            return False
        if found is None:
            self.note.setText(theme.span(
                f"No orthogonal cell with c along {axis} up to index {self.max_index.value()}; "
                "try a larger index.", "warn"))  # fmt: skip
            return False
        for row, values in zip(self.vectors, found, strict=True):
            for w, v in zip(row, values, strict=True):
                w.setValue(int(v))
        return True

    def step(self) -> OrientCrystal:
        a, b, c = self.directions()
        return OrientCrystal(a, b, c, self.standard.isChecked())

    def preview(self, step: OrientCrystal) -> str:
        s = self.structure
        if s is None or not s.has_cell:
            raise StepError("orienting needs a unit cell")
        ratio = abs(np.linalg.det(np.array(self.directions())))
        if ratio < 1e-9:
            raise StepError("the three directions must not lie in one plane")
        atoms = round(len(s) * ratio)
        return f"{step.describe()} · about {atoms} atoms in the new cell"


class MergeDialog(_StepDialog):
    """Stack another structure on this one, or merge it in (B30)."""

    def __init__(self, main):
        super().__init__(main, "Merge or Stack")
        self.path = QLabel(theme.span("Choose a structure file."))
        self.path.setWordWrap(True)
        self._path = ""
        choose = QPushButton("Choose File…")
        choose.clicked.connect(self.choose_file)
        self.mode = QComboBox()
        self.mode.addItem("Stack along an axis", "stack")
        self.mode.addItem("Merge into this cell", "merge")
        self.axis = QComboBox()
        for k, name in enumerate("abc"):
            self.axis.addItem(name, k)
        self.axis.setCurrentIndex(2)
        self.gap = _spin(-10, 50, 2.0, 0.1, " Å")
        self.offset = [_spin(-1000, 1000, 0.0, 0.5) for _ in range(3)]
        self.fractional = QCheckBox("Fractional")
        self.fractional.toggled.connect(self._update)
        self.strain = _spin(0.0, 100.0, 50.0, 5.0, " %")
        self.strain.setToolTip("How much in-plane mismatch to strain away when stacking")
        self.form.addRow("Structure", _row(self.path, choose))
        self.form.addRow("How", self.mode)
        self.form.addRow("Axis", self.axis)
        self.form.addRow("Gap", self.gap)
        self.form.addRow("Allow mismatch", self.strain)
        self.form.addRow("Offset", _row(*self.offset, self.fractional))
        self.mode.currentIndexChanged.connect(self._mode_changed)
        self.axis.currentIndexChanged.connect(self._update)
        for w in (self.gap, self.strain, *self.offset):
            w.valueChanged.connect(self._update)
        self._mode_changed()

    def _mode_changed(self, *_):
        stacking = self.mode.currentData() == "stack"
        for w in (self.axis, self.gap, self.strain):
            w.setVisible(stacking)
        for w in (*self.offset, self.fractional):
            w.setVisible(not stacking)
        self._update()

    def choose_file(self) -> str:
        from lumacryst.io.readers import FILE_FILTER

        path, _ = QFileDialog.getOpenFileName(self, "Structure to Add", "", FILE_FILTER)
        if path:
            self.set_path(path)
        return path

    def set_path(self, path: str) -> None:
        from lumacryst.core.paths import redact_home

        self._path = str(path)
        self.path.setText(redact_home(self._path))
        self._update()

    def step(self) -> MergeStructures:
        return MergeStructures(
            self._path, self.mode.currentData(), self.axis.currentData(),
            round(self.gap.value(), 4), tuple(round(w.value(), 4) for w in self.offset),
            self.fractional.isChecked(), round(self.strain.value() / 100, 4),
        )  # fmt: skip

    def preview(self, step: MergeStructures) -> str:
        if not self._path:
            raise StepError("choose a structure to add")
        other = step.other()
        s = self.structure
        total = len(other) + (len(s) if s is not None else 0)
        return f"{step.describe()} · {len(other)} atoms added, {total} in all"


class RattleDialog(_StepDialog):
    """Random displacements, or pushing overlapping atoms apart (B31)."""

    def __init__(self, main):
        super().__init__(main, "Rattle")
        self.action = QComboBox()
        self.action.addItem("Displace the atoms at random", "rattle")
        self.action.addItem("Push apart atoms that are too close", "separate")
        self.amplitude = _spin(0.001, 5.0, 0.05, 0.01, " Å")
        self.seed = _int_spin(0, 0, 10**6)
        self.only_selected = QCheckBox("Only the selected atoms")
        self.only_selected.setEnabled(bool(getattr(main, "selection", None)))
        self.distance = _spin(0.1, 10.0, 0.8, 0.1, " Å")
        self.form.addRow("Action", self.action)
        self.form.addRow("Amount", self.amplitude)
        self.form.addRow("Seed", self.seed)
        self.form.addRow("", self.only_selected)
        self.form.addRow("Closer than", self.distance)
        self.action.currentIndexChanged.connect(self._action_changed)
        for w in (self.amplitude, self.distance):
            w.valueChanged.connect(self._update)
        self.seed.valueChanged.connect(self._update)
        self.only_selected.toggled.connect(self._update)
        self._action_changed()

    def _action_changed(self, *_):
        rattling = self.action.currentData() == "rattle"
        for w in (self.amplitude, self.seed, self.only_selected):
            w.setVisible(rattling)
        self.distance.setVisible(not rattling)
        self._update()

    def step(self) -> Step:
        if self.action.currentData() == "separate":
            return Separate(round(self.distance.value(), 4))
        indices = ()
        if self.only_selected.isChecked() and self.main.selection:
            indices = tuple(sorted(self.main.selection))
        return Rattle(round(self.amplitude.value(), 5), self.seed.value(), indices)


class SpinSpiralDialog(_StepDialog):
    """A spin cycloid or helix from a propagation vector (L05)."""

    KINDS = (("Cycloid: k and the axis span the plane", "cycloid"),
             ("Helix: the moments turn about k", "helix"),
             ("Plane perpendicular to the axis", "plane"))  # fmt: skip

    def __init__(self, main):
        from lumacryst.analysis.magnetic_order import MAGNETIC

        super().__init__(main, "Spin Spiral")
        self.k = [_spin(-1.0, 1.0, v, 0.01, decimals=5) for v in (0.25, 0.0, 0.0)]
        self.kind = QComboBox()
        for label, key in self.KINDS:
            self.kind.addItem(label, key)
        self.axis = [_int_spin(v, -9, 9) for v in (0, 0, 1)]
        self.major = _spin(0.0, 15.0, 1.0, 0.1, " μB")
        self.minor = _spin(0.0, 15.0, 1.0, 0.1, " μB")
        self.phase = _spin(-360.0, 360.0, 0.0, 15.0, "°", decimals=1)
        present = list(dict.fromkeys(self.structure.symbols)) if self.structure else []
        self.elements = QLineEdit(" ".join(el for el in present if el in MAGNETIC))
        self.elements.setPlaceholderText("e.g. Fe Mn")
        self.max_repeat = _int_spin(8, 1, 24)
        self.only_magnetic = QCheckBox("Show only the atoms with a moment")
        self.only_magnetic.setChecked(True)
        self.form.addRow("Propagation vector k (r.l.u.)", _row(*self.k))
        self.form.addRow("Plane of the moments", self.kind)
        self.form.addRow("Axis [u v w]", _row(*self.axis))
        self.form.addRow("Moment along the axis", self.major)
        self.form.addRow("Moment across it", self.minor)
        self.form.addRow("Phase", self.phase)
        self.form.addRow("Magnetic elements", self.elements)
        self.form.addRow("Largest repeat of the cell", self.max_repeat)
        self.form.addRow("", self.only_magnetic)
        for w in (*self.k, self.major, self.minor, self.phase):
            w.valueChanged.connect(self._update)
        for w in (*self.axis, self.max_repeat):
            w.valueChanged.connect(self._update)
        self.kind.currentIndexChanged.connect(self._update)
        self.elements.textChanged.connect(self._update)
        self._update()

    def load(self, step: SpinSpiral) -> None:
        """Fill the fields from a step (an example, or a step being edited)."""
        for w, v in zip(self.k, step.k, strict=True):
            w.setValue(float(v))
        self.kind.setCurrentIndex(max(0, self.kind.findData(step.kind)))
        for w, v in zip(self.axis, step.axis, strict=True):
            w.setValue(int(v))
        self.major.setValue(step.major)
        self.minor.setValue(step.major if step.minor is None else step.minor)
        self.phase.setValue(step.phase)
        if step.elements:
            self.elements.setText(" ".join(step.elements))
        self.max_repeat.setValue(step.max_repeat)

    def step(self) -> Step:
        major = round(self.major.value(), 4)
        minor = round(self.minor.value(), 4)
        return SpinSpiral(tuple(round(w.value(), 5) for w in self.k), self.kind.currentData(),
                          tuple(w.value() for w in self.axis), major,
                          None if minor == major else minor, round(self.phase.value(), 2),
                          tuple(self.elements.text().replace(",", " ").split()),
                          self.max_repeat.value())  # fmt: skip

    def preview(self, step: Step) -> str:
        return step.build(self.main.data).describe()


class FillDialog(_StepDialog):
    """Fill a region of the cell with atoms or molecules (B37)."""

    REGIONS = (("The whole cell", "cell"), ("The vacuum above the atoms (along c)", "above"),
               ("A range you choose", "range"))  # fmt: skip

    def __init__(self, main):
        from PySide6.QtWidgets import QLineEdit

        super().__init__(main, "Fill a Region")
        from lumacryst.builders.fill import SALT_IMPURITIES, SALT_MIXTURES

        self.preset = QComboBox()
        self.preset.addItem("One species", None)
        for name in SALT_MIXTURES:
            self.preset.addItem(f"Molten salt: {name}", name)
        self.preset.setToolTip(
            "A molten salt is placed as its formula units in the right proportion, at "
            "a density near 700 °C. Set the density for your own temperature and "
            "composition: the starting values for FLiBe and FLiNaK are from published "
            "correlations, the others are rough. The result is a starting point for "
            "molecular dynamics, where the units come apart into ions."
        )
        self.species = QLineEdit("H2O")
        self.species.setToolTip(
            "An element (Ar, Li) or a molecule from the library (H2O, CO2, NH3)"
        )
        self.impurities = QLineEdit()
        self.impurities.setPlaceholderText("e.g. CrF2: 2, HF: 1, Te: 1")
        self.impurities.setToolTip(
            "Added to the salt, as Name: count. Known for corrosion studies:\n"
            + "\n".join(f"  {name}: {what}" for name, what in SALT_IMPURITIES.items())
        )
        self.add_impurity = QComboBox()
        self.add_impurity.addItem("Add an impurity…", None)
        for name, what in SALT_IMPURITIES.items():
            self.add_impurity.addItem(f"{name}  ({what})", name)
        self.add_impurity.activated.connect(self._add_impurity)
        self.region = QComboBox()
        for label, key in self.REGIONS:
            self.region.addItem(label, key)
        self.lo = [_spin(0.0, 1.0, 0.0, 0.05) for _ in range(3)]
        self.hi = [_spin(0.0, 1.0, 1.0, 0.05) for _ in range(3)]
        self.by = QComboBox()
        self.by.addItem("A number of copies", "count")
        self.by.addItem("A density (g/cm³)", "density")
        self.count = _int_spin(10, 1, 20000)
        self.density = _spin(0.001, 30.0, 1.0, 0.05, " g/cm³")
        self.distance = _spin(0.3, 20.0, 2.0, 0.1, " Å")
        self.distance.setToolTip("No new atom is put closer than this to any other atom")
        self.seed = _int_spin(0, 0, 10**6)
        self.form.addRow("What", self.preset)
        self.form.addRow("Fill with", self.species)
        self.form.addRow("Impurities", self.impurities)
        self.form.addRow("", self.add_impurity)
        self.form.addRow("Region", self.region)
        self.form.addRow("From (a b c)", _row(*self.lo))
        self.form.addRow("To (a b c)", _row(*self.hi))
        self.form.addRow("How much", self.by)
        self.form.addRow("Copies", self.count)
        self.form.addRow("Density", self.density)
        self.form.addRow("Closest approach", self.distance)
        self.form.addRow("Seed", self.seed)
        self.species.textChanged.connect(self._update)
        self.impurities.textChanged.connect(self._update)
        self.preset.currentIndexChanged.connect(self._preset_changed)
        self.region.currentIndexChanged.connect(self._region_changed)
        self.by.currentIndexChanged.connect(self._by_changed)
        for w in (*self.lo, *self.hi, self.density, self.distance):
            w.valueChanged.connect(self._update)
        for w in (self.count, self.seed):
            w.valueChanged.connect(self._update)
        self._preset_changed()
        self._region_changed()

    def _preset_changed(self, *_):
        from lumacryst.builders.fill import SALT_MIXTURES

        salt = self.preset.currentData()
        self.species.setEnabled(salt is None)
        for w in (self.impurities, self.add_impurity):
            w.setEnabled(salt is not None)
        if salt is not None:  # a melt is specified by its density
            self.by.setCurrentIndex(self.by.findData("density"))
            self.density.setValue(SALT_MIXTURES[salt][1])
        self.by.setEnabled(salt is None)
        self._by_changed()

    def _add_impurity(self, index: int) -> None:
        name = self.add_impurity.itemData(index)
        self.add_impurity.setCurrentIndex(0)
        if name:
            have = self.impurities.text().strip().rstrip(",")
            self.impurities.setText(f"{have}, {name}: 1" if have else f"{name}: 1")

    def _by_changed(self, *_):
        by_count = self.by.currentData() == "count"
        self.count.setEnabled(by_count)
        self.density.setEnabled(not by_count)
        self._update()

    def _region_changed(self, *_):
        key = self.region.currentData()
        s = self.structure
        lo, hi = [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]
        if key == "above" and s is not None and len(s):
            # from just above the highest atom to the top of the cell
            top = float((s.to_ase().get_scaled_positions(wrap=True)[:, 2]).max())
            height = float(np.linalg.norm(np.cross(s.cell[0], s.cell[1]) @ s.cell[2])
                           / np.linalg.norm(np.cross(s.cell[0], s.cell[1])))  # fmt: skip
            lo[2] = min(0.99, top + self.distance.value() / max(height, 1e-9))
        for boxes, values in ((self.lo, lo), (self.hi, hi)):
            for box, value in zip(boxes, values, strict=True):
                box.blockSignals(True)
                if key != "range":
                    box.setValue(value)
                box.setEnabled(key == "range")
                box.blockSignals(False)
        self._update()

    def step(self) -> Step:
        from lumacryst.builders.fill import FillError, count_for_density
        from lumacryst.pipeline.steps import FillRegion

        lo = tuple(round(b.value(), 4) for b in self.lo)
        hi = tuple(round(b.value(), 4) for b in self.hi)
        salt = self.preset.currentData()
        if salt is not None:
            from lumacryst.builders.fill import SALT_MIXTURES, mixture_counts, parse_components

            try:
                counts = mixture_counts(SALT_MIXTURES[salt][0], self.structure.cell, lo, hi,
                                        self.density.value())  # fmt: skip
                extra = parse_components(self.impurities.text())
            except FillError as error:
                raise ValueError(str(error)) from error
            if not counts:
                raise ValueError("the region is too small for one formula unit at that density")
            label = salt.split(" (")[0] + (" with impurities" if extra else "")
            return FillRegion(label, sum(counts.values()), lo, hi,
                              round(self.distance.value(), 3), self.seed.value(),
                              (*counts.items(), *extra))  # fmt: skip
        species = self.species.text().strip()
        count = self.count.value()
        if self.by.currentData() == "density":
            try:
                count = count_for_density(species, self.structure.cell, lo, hi,
                                          self.density.value())  # fmt: skip
            except FillError as error:
                raise ValueError(str(error)) from error
            if count < 1:
                raise ValueError("that density is less than one copy in this region")
        return FillRegion(species, int(count), lo, hi, round(self.distance.value(), 3),
                          self.seed.value())  # fmt: skip

    def preview(self, step: Step) -> str:
        if step.mixture and sum(n for _s, n in step.mixture) > 600:
            parts = ", ".join(f"{n} {name}" for name, n in step.mixture)
            return f"Would place {parts}. Large fills take a while."
        if len(self.structure) + step.count > 60000:
            return f"Would try to place {step.count} {step.species}."
        return step.apply(self.main.data).metadata.get("fill", step.describe())


class ConstraintDialog(_StepDialog):
    """Fixed line, fixed plane and spring constraints on the selected atoms (B13)."""

    def __init__(self, main):
        super().__init__(main, "Constraints")
        self.kind = QComboBox()
        self.kind.addItem("Move only along a line", "line")
        self.kind.addItem("Move only in a plane", "plane")
        self.kind.addItem("Spring between two atoms", "spring")
        self.kind.addItem("Remove these constraints", "clear")
        self.axis = QComboBox()
        for key in ("x", "y", "z", "a", "b", "c", "custom"):
            self.axis.addItem(key, key)
        self.axis.setCurrentIndex(2)
        self.vector = [_spin(-100.0, 100.0, v, 0.1) for v in (0.0, 0.0, 1.0)]
        self.spring = _spin(0.01, 1000.0, 5.0, 0.5, " eV/Å²")
        self.length = _spin(0.0, 100.0, 0.0, 0.1, " Å")
        self.length.setSpecialValueText("Their present distance")
        self.form.addRow("Constraint", self.kind)
        self.form.addRow("Direction", self.axis)
        self.form.addRow("", _row(*self.vector))
        self.form.addRow("Spring constant", self.spring)
        self.form.addRow("Acts beyond", self.length)
        self.kind.currentIndexChanged.connect(self._changed)
        self.axis.currentIndexChanged.connect(self._changed)
        for w in (*self.vector, self.spring, self.length):
            w.valueChanged.connect(self._update)
        self._changed()

    def _changed(self, *_):
        kind = self.kind.currentData()
        directed = kind in ("line", "plane")
        self.axis.setEnabled(directed)
        for w in self.vector:
            w.setEnabled(directed and self.axis.currentData() == "custom")
        for w in (self.spring, self.length):
            w.setEnabled(kind == "spring")
        self._update()

    def _direction(self) -> tuple[float, float, float]:
        key = self.axis.currentData()
        if key == "custom":
            return tuple(round(w.value(), 6) for w in self.vector)
        if key in "abc" and self.structure is not None and self.structure.has_cell:
            v = np.array(self.structure.cell, float)["abc".index(key)]
            return tuple(round(float(x), 6) for x in v / np.linalg.norm(v))
        return tuple(float(k == key) for k in "xyz") if key in "xyz" else (0.0, 0.0, 1.0)

    def step(self) -> Step:
        from lumacryst.pipeline.steps import Constrain

        indices = tuple(sorted(getattr(self.main, "selection", ()) or ()))
        kind = self.kind.currentData()
        if kind != "clear" and not indices:
            raise ValueError("Select the atoms to constrain first.")
        return Constrain(kind, indices, self._direction(), round(self.spring.value(), 4),
                         round(self.length.value(), 4))  # fmt: skip

    def preview(self, step: Step) -> str:
        step.apply(self.main.data)  # raises with the reason when it cannot be done
        note = step.describe() + "."
        if step.kind == "plane":
            note += " The direction is the plane's normal."
        return note + " Shown as blue guides in the view; a relaxation here honours them."


class VacuumDialog(QDialog):
    """The vacuum gap along c and where the slab sits in it (B14)."""

    def __init__(self, vacuum: float = 15.0, position: str = "centre", parent=None):
        super().__init__(parent)
        self.setWindowTitle("Vacuum")
        self.vacuum = QDoubleSpinBox()
        self.vacuum.setRange(0.0, 200.0)
        self.vacuum.setDecimals(2)
        self.vacuum.setSuffix(" Å")
        self.vacuum.setValue(round(float(vacuum), 2))
        self.position = QComboBox()
        self.position.addItem("Centre of the cell", "centre")
        self.position.addItem("Bottom of the cell", "bottom")
        self.position.setCurrentIndex(max(self.position.findData(position), 0))
        self.position.setToolTip(
            "Centre: the vacuum is split above and below. Bottom: the lowest atom is at "
            "height 0 and all the vacuum is above, as many DFT set-ups expect."
        )
        form = QFormLayout()
        form.addRow("Vacuum gap between periodic images", self.vacuum)
        form.addRow("Put the slab at the", self.position)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(buttons)

    def params(self) -> dict:
        return {"vacuum": float(self.vacuum.value()), "position": self.position.currentData()}
