"""Export dialogs: inputs for other codes (I05) and 3D models (G17)."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QLabel,
    QSpinBox,
)

from lumacryst.gui.builder_dialogs import _BuilderDialog, _spin
from lumacryst.io.codes import CODES, codes_for, default_name
from lumacryst.render.export.mesh3d import DETAIL, TUBE_SIDES

#: What each 3D format is for, in a line.
PURPOSE = {
    ".obj": "OBJ — widely readable; colours in a .mtl beside it (Blender, MeshLab)",
    ".stl": "STL — for a 3D printer; triangles only, no colour",
    ".glb": "GLB — one self-contained file for the web and AR",
    ".gltf": "glTF — same as GLB but as JSON, with the geometry in a .bin",
    ".pov": "POV-Ray — a scene to ray-trace; spheres stay perfect spheres",
}


class CodeExportDialog(_BuilderDialog):
    """Write the structure as an input for another simulation code (I05).

    Each code's entry says what the file will not contain, because none of these
    formats carries a calculation: the geometry is the part we can write, and
    pretending otherwise would waste someone's afternoon.
    """

    def __init__(self, structure, parent=None, source: str | Path | None = None):
        super().__init__("Inputs for Other Codes", parent)
        self.structure = structure
        self.source = source
        self.code = QComboBox()
        for entry in codes_for(structure):
            self.code.addItem(entry.name, entry.key)
        self.kpoints = QSpinBox()
        self.kpoints.setRange(0, 32)
        self.kpoints.setValue(0)
        self.kpoints.setSpecialValueText("none")
        self.atom_style = QComboBox()
        for style in ("atomic", "charge", "full", "molecular"):
            self.atom_style.addItem(style, style)
        self.velocities = QCheckBox("Write the velocities too")
        self.velocities.setChecked(bool(self._has_velocities()))
        self.missing = QLabel()
        self.missing.setWordWrap(True)
        self.form.addRow("Code", self.code)
        self.form.addRow("k-point grid", self.kpoints)
        self.form.addRow("LAMMPS atom style", self.atom_style)
        self.form.addRow("", self.velocities)
        self.form.addRow("", self.missing)
        self.code.currentIndexChanged.connect(self._retune)
        self.kpoints.valueChanged.connect(self._update)
        self.atom_style.currentIndexChanged.connect(self._update)
        self.velocities.toggled.connect(self._update)
        self._retune()

    def _has_velocities(self) -> bool:
        atoms = self.structure.to_ase() if hasattr(self.structure, "to_ase") else self.structure
        return bool(atoms.has("momenta"))

    def _retune(self, *_) -> None:
        key = self.code.currentData()
        self.kpoints.setEnabled(key == "espresso")
        self.atom_style.setEnabled(key == "lammps")
        self.velocities.setEnabled(key == "lammps" and self._has_velocities())
        self._update()

    def params(self) -> dict:
        key = self.code.currentData()
        grid = int(self.kpoints.value())
        return {
            "code": key,
            "kpoints": (grid, grid, grid) if grid and key == "espresso" else None,
            "atom_style": self.atom_style.currentData(),
            "velocities": self.velocities.isChecked() if key == "lammps" else None,
        }

    def suggested_name(self) -> str:
        return default_name(self.code.currentData(), self.source)

    def _update(self, *_) -> None:
        entry = CODES[self.code.currentData()]
        lines = [f"Writes {self.suggested_name()}."]
        if entry.missing:
            lines.append("You will still need: " + ", ".join(entry.missing) + ".")
        if entry.note:
            lines.append(entry.note)
        self.missing.setText(" ".join(lines))
        self._show(True, entry.describe())


class ModelExportDialog(_BuilderDialog):
    """Export the scene as a 3D model (G17).

    The triangle count is shown before anything is written, because the difference
    between a model a phone can rotate and one that locks a browser is a choice made
    here, not something to discover afterwards.
    """

    def __init__(self, scene, parent=None):
        super().__init__("Export 3D Model", parent)
        self.scene = scene
        self.format = QComboBox()
        for suffix in (".glb", ".obj", ".stl", ".gltf", ".pov"):
            self.format.addItem(PURPOSE[suffix], suffix)
        self.detail = QSpinBox()
        self.detail.setRange(0, 3)
        self.detail.setValue(2)
        self.scale = _spin(0.1, 100.0, 1.0, 0.5, "×", 2)
        self.estimate = QLabel()
        self.estimate.setWordWrap(True)
        self.form.addRow("Format", self.format)
        self.form.addRow("Sphere detail", self.detail)
        self.form.addRow("Scale", self.scale)
        self.form.addRow("", self.estimate)
        self.format.currentIndexChanged.connect(self._update)
        self.detail.valueChanged.connect(self._update)
        self.scale.valueChanged.connect(self._update)
        self._update()

    def params(self) -> dict:
        return {
            "detail": int(self.detail.value()),
            "scale": round(float(self.scale.value()), 4),
        }

    def suffix(self) -> str:
        return self.format.currentData()

    def _update(self, *_) -> None:
        suffix = self.suffix()
        if suffix == ".pov":
            self.detail.setEnabled(False)
            self.estimate.setText(
                "A POV-Ray scene keeps spheres and cylinders as shapes, so there is "
                "nothing to tessellate and no detail to choose."
            )
            self._show(True, PURPOSE[suffix])
            return
        self.detail.setEnabled(True)
        atoms = sum(
            len(b) for b in getattr(self.scene, "spheres", []) if getattr(b, "role", "") == "atom"
        )
        bonds = sum(len(b) for b in getattr(self.scene, "cylinders", []))
        level = int(self.detail.value())
        triangles = atoms * DETAIL[level] + bonds * 2 * 4 * TUBE_SIDES[level]
        self.estimate.setText(
            f"{atoms} atoms and {bonds} bonds at detail {level} come to roughly "
            f"{triangles:,} triangles."
            + (
                "  That is a lot for a web page; detail 1 is usually enough."
                if triangles > 400_000
                else ""
            )
        )
        self._show(True, PURPOSE[suffix])


def ask_for_model_path(parent, suffix: str, stem: str = "structure") -> str:
    """The save dialog for a 3D model, filtered to the chosen format."""
    names = {".obj": "OBJ model (*.obj)", ".stl": "STL mesh (*.stl)",
             ".glb": "glTF binary (*.glb)", ".gltf": "glTF JSON (*.gltf)",
             ".pov": "POV-Ray scene (*.pov)"}  # fmt: skip
    path, _ = QFileDialog.getSaveFileName(parent, "Export 3D Model", f"{stem}{suffix}",
                                          names.get(suffix, "3D model (*)"))  # fmt: skip
    return path
