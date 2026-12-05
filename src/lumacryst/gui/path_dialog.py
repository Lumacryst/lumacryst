"""Interpolating a reaction path between two structures (B16, A11)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QLabel,
    QPushButton,
    QSpinBox,
)

from lumacryst.builders.path import (
    DEFAULT_IMAGES,
    METHODS,
    PathError,
    interpolate,
    match_atoms,
    reorder,
)
from lumacryst.gui.builder_dialogs import _BuilderDialog


class PathDialog(_BuilderDialog):
    """Interpolate images between the open structure and another one (B16).

    The open structure is the first end point; the second comes from a file. The
    images can be opened as a trajectory to scrub through, or written as the numbered
    folders an NEB calculation expects.
    """

    def __init__(self, structure, parent=None):
        super().__init__("Interpolate a Path", parent)
        self.start = structure
        self.end = None
        self.end_name = ""
        self.chain: list = []
        self.report = None

        pick = QPushButton("Choose the other end point…")
        pick.clicked.connect(self._pick_end)
        self.end_label = QLabel("No second structure chosen")
        self.end_label.setWordWrap(True)
        self.method = QComboBox()
        for key, label in METHODS.items():
            self.method.addItem(label, key)
        self.images = QSpinBox()
        self.images.setRange(1, 100)
        self.images.setValue(DEFAULT_IMAGES)
        self.match = QCheckBox("Match the atoms first (if the two files list them differently)")
        self.mic = QCheckBox("Take the shortest path across the periodic boundary")
        self.mic.setChecked(True)
        self.figure = Figure(figsize=(4.4, 2.0), dpi=100)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.open_button = QPushButton("Open the path as a trajectory")
        self.open_button.clicked.connect(self.open_path)
        self.write_button = QPushButton("Write NEB folders…")
        self.write_button.clicked.connect(self.write_folders)
        for button in (self.open_button, self.write_button):
            button.setEnabled(False)

        self.form.addRow("Other end", pick)
        self.form.addRow("", self.end_label)
        self.form.addRow("Method", self.method)
        self.form.addRow("Images between", self.images)
        self.form.addRow("", self.match)
        self.form.addRow("", self.mic)
        self.form.addRow("", self.canvas)
        self.form.addRow("", self.open_button)
        self.form.addRow("", self.write_button)
        self.method.currentIndexChanged.connect(self.recompute)
        self.images.valueChanged.connect(self.recompute)
        for box in (self.match, self.mic):
            box.toggled.connect(self.recompute)
        self._show(False, "Choose the structure at the other end of the path.")

    # ------------------------------------------------------------------ the ends
    def _pick_end(self) -> None:
        from lumacryst.io.readers import FILE_FILTER, ReadError, read_structure

        path, _ = QFileDialog.getOpenFileName(self, "Open the other end point", "", FILE_FILTER)
        if not path:
            return
        try:
            data = read_structure(path)
        except ReadError as error:
            self._show(False, str(error))
            return
        self.end = data.structure if hasattr(data, "structure") else data
        self.end_name = Path(path).name
        self.end_label.setText(f"{self.end.formula} from {self.end_name}")
        self.recompute()

    def set_end(self, structure, name: str = "the second structure") -> None:
        """Set the far end point directly, which is what the tests use."""
        self.end = structure
        self.end_name = name
        self.end_label.setText(f"{structure.formula} from {name}")
        self.recompute()

    # ------------------------------------------------------------------ the path
    def recompute(self, *_) -> None:
        self.chain, self.report = [], None
        for button in (self.open_button, self.write_button):
            button.setEnabled(False)
        if self.end is None:
            self._show(False, "Choose the structure at the other end of the path.")
            return
        far = self.end
        note = ""
        if self.match.isChecked():
            try:
                found = match_atoms(self.start, far)
                far = reorder(far, found)
                note = f"  {found.describe()}."
            except PathError as error:
                self._show(False, f"The atoms could not be matched: {error}")
                return
        try:
            self.chain, self.report = interpolate(
                self.start, far, images=int(self.images.value()),
                method=self.method.currentData(), mic=self.mic.isChecked(),
            )  # fmt: skip
        except PathError as error:
            self._show(False, str(error))
            self.figure.clear()
            self.canvas.draw_idle()
            return
        text = self.report.summary() + note
        if self.report.warnings:
            text += "  " + self.report.warnings[0]
        self._show(True, text)
        for button in (self.open_button, self.write_button):
            button.setEnabled(True)
        self._draw()

    def _draw(self) -> None:
        self.figure.clear()
        if not self.chain:
            self.canvas.draw_idle()
            return
        axes = self.figure.add_subplot(111)
        first = self.chain[0].get_positions()
        travelled = [
            float(np.linalg.norm(image.get_positions() - first, axis=1).max())
            for image in self.chain
        ]
        axes.plot(range(len(self.chain)), travelled, marker="o", ms=4, lw=1.3, color="#1f77b4")
        axes.set_xlabel("Image")
        axes.set_ylabel("Furthest atom (Å)")
        axes.grid(alpha=0.3)
        self.figure.tight_layout()
        self.canvas.draw_idle()

    # ---------------------------------------------------------------- the output
    def open_path(self) -> bool:
        """Write the images to a scratch trajectory and open it, to scrub through."""
        if not self.chain or self.main is None:
            return False
        from ase.io import write

        from lumacryst.core.paths import cache_dir

        folder = cache_dir() / "paths"
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / f"path_{self.method.currentData()}_{len(self.chain)}.extxyz"
        write(str(target), self.chain, format="extxyz")
        self.main.note_use("idpp" if self.method.currentData() == "idpp" else "molecule")
        return bool(self.main.open_file(target))

    def write_folders(self) -> str | None:
        """Write 00/POSCAR, 01/POSCAR, … as an NEB calculation expects."""
        folder = QFileDialog.getExistingDirectory(self, "Choose a folder for the images")
        return self.write_to(folder) if folder else None

    def write_to(self, folder) -> str:
        """Write the numbered image folders into ``folder``. Returns where."""
        from ase.io import write

        if not self.chain:
            raise PathError("there is no path to write")
        root = Path(folder)
        for index, image in enumerate(self.chain):
            where = root / f"{index:02d}"
            where.mkdir(parents=True, exist_ok=True)
            write(str(where / "POSCAR"), image, format="vasp")
        if self.main is not None:
            self.main.statusBar().showMessage(
                f"Wrote {len(self.chain)} images to {root.name}/00…{len(self.chain) - 1:02d}",
                8000,
            )
        return str(root)
