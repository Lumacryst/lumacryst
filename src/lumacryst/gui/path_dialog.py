"""Interpolating a reaction path between two structures (B16, A11)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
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
    moved_copy,
    reorder,
)
from lumacryst.core.cancel import tracked
from lumacryst.gui.background import Stopped, run_files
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
        self.middle = None
        self.middle_name = ""
        self.chain: list = []
        self.report = None

        pick = QPushButton("Choose the other end point…")
        pick.clicked.connect(self._pick_end)
        self.end_label = QLabel("No second structure chosen")
        self.end_label.setWordWrap(True)
        # A structure the path must pass through: a known saddle point, or a guess.
        pick_middle = QPushButton("Choose a middle point…")
        pick_middle.setToolTip(
            "A structure the path must pass through, such as a saddle point you know or "
            "have guessed. The path is interpolated from the start to it and from it to "
            "the end, and it becomes one of the images (the one to climb in a "
            "climbing-image NEB)."
        )
        pick_middle.clicked.connect(self._pick_middle)
        self.clear_middle = QPushButton("No Middle Point")
        self.clear_middle.clicked.connect(lambda: self.set_middle(None))
        self.clear_middle.setEnabled(False)
        middle_row = QHBoxLayout()
        middle_row.addWidget(pick_middle, 1)
        middle_row.addWidget(self.clear_middle)
        self.middle_label = QLabel("The path runs straight from one end to the other.")
        self.middle_label.setWordWrap(True)
        self.before = QSpinBox()
        self.before.setRange(0, 99)
        self.before.setToolTip("How many of the images come before the middle point")
        self.before.setEnabled(False)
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
        # The other way to give the far end: the selected atoms, moved.
        self.move_axis = QComboBox()
        for key, label in (("a", "along a"), ("b", "along b"), ("c", "along c"),
                           ("x", "along x"), ("y", "along y"), ("z", "along z")):  # fmt: skip
            self.move_axis.addItem(label, key)
        self.move_axis.setCurrentIndex(2)
        self.move_distance = QDoubleSpinBox()
        self.move_distance.setRange(-500.0, 500.0)
        self.move_distance.setDecimals(3)
        self.move_distance.setSuffix(" Å")
        self.move_button = QPushButton("Move the selected atoms")
        self.move_button.setToolTip(
            "Use this structure with the selected atoms moved as the other end: an "
            "adsorbate hopping to the next site, or a particle travelling down a "
            "nanotube. The distance starts as one cell length along the axis."
        )
        self.move_button.clicked.connect(self.use_moved_selection)
        self.move_axis.currentIndexChanged.connect(self._default_distance)
        self._default_distance()
        move_row = QHBoxLayout()
        move_row.addWidget(self.move_button, 1)
        move_row.addWidget(self.move_axis)
        move_row.addWidget(self.move_distance)
        self.animate_button = QPushButton("Play the path")
        self.animate_button.setToolTip(
            "Open the images in a new tab and play them from the first to the last and back again."
        )
        self.animate_button.clicked.connect(self.animate)
        self.open_button = QPushButton("Open the path as a trajectory")
        self.open_button.clicked.connect(self.open_path)
        self.write_button = QPushButton("Write NEB folders…")
        self.write_button.clicked.connect(self.write_folders)
        for button in self._outputs():
            button.setEnabled(False)

        self.form.addRow("Other end", pick)
        self.form.addRow("or", move_row)
        self.form.addRow("", self.end_label)
        self.form.addRow("Through", middle_row)
        self.form.addRow("", self.middle_label)
        self.form.addRow("Method", self.method)
        self.form.addRow("Images between", self.images)
        self.form.addRow("Images before the middle", self.before)
        self.form.addRow("", self.match)
        self.form.addRow("", self.mic)
        self.form.addRow("", self.canvas)
        self.form.addRow("", self.animate_button)
        self.form.addRow("", self.open_button)
        self.form.addRow("", self.write_button)
        self.method.currentIndexChanged.connect(self.recompute)
        self.images.valueChanged.connect(self._images_changed)
        self.before.valueChanged.connect(self.recompute)
        for box in (self.match, self.mic):
            box.toggled.connect(self.recompute)
        self._show(False, "Choose the structure at the other end of the path.")

    def _outputs(self):
        return (self.animate_button, self.open_button, self.write_button)

    # ------------------------------------------------------------------ the ends
    def _axis_vector(self) -> np.ndarray:
        """Unit vector of the chosen axis (a lattice vector's direction, or x/y/z)."""
        key = self.move_axis.currentData()
        if key in "abc" and self.start.has_cell:
            v = np.array(self.start.cell, float)["abc".index(key)]
            return v / (np.linalg.norm(v) or 1.0)
        return np.eye(3)["xyz".index(key) if key in "xyz" else "abc".index(key)]

    def _default_distance(self, *_) -> None:
        """One cell length along a lattice axis: the atoms arrive where they began,
        one cell on, which is a full pass through a tube or a channel."""
        key = self.move_axis.currentData()
        if key in "abc" and self.start.has_cell:
            length = float(np.linalg.norm(np.array(self.start.cell, float)["abc".index(key)]))
            self.move_distance.setValue(round(length, 3))
        elif self.move_distance.value() == 0:
            self.move_distance.setValue(2.5)

    def use_moved_selection(self) -> bool:
        """Make the far end from this structure with the selected atoms moved."""
        from lumacryst.core.data import Structure

        selection = sorted(getattr(self.main, "selection", ()) or ())
        try:
            moved = moved_copy(self.start, selection,
                               self._axis_vector() * self.move_distance.value())  # fmt: skip
        except PathError as error:
            self._show(False, str(error).capitalize() + ".")
            return False
        # The atoms are meant to go the long way: across the boundary is the point.
        for box, on in ((self.mic, False), (self.match, False)):
            box.blockSignals(True)
            box.setChecked(on)
            box.blockSignals(False)
        self.method.blockSignals(True)
        self.method.setCurrentIndex(max(0, self.method.findData("linear")))
        self.method.blockSignals(False)
        n = len(selection)
        what = f"{n} selected atom{'s' if n != 1 else ''} moved"
        how = f"{self.move_distance.value():g} Å {self.move_axis.currentText()}"
        self.set_end(Structure.from_ase(moved), f"{what} {how}")
        return bool(self.chain)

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

    def _pick_middle(self) -> None:
        from lumacryst.io.readers import FILE_FILTER, ReadError, read_structure

        path, _ = QFileDialog.getOpenFileName(self, "Open the middle point", "", FILE_FILTER)
        if not path:
            return
        try:
            data = read_structure(path)
        except ReadError as error:
            self._show(False, str(error))
            return
        self.set_middle(data.structure if hasattr(data, "structure") else data, Path(path).name)

    def set_middle(self, structure, name: str = "the middle structure") -> None:
        """A structure the path must pass through, or None for a straight path."""
        self.middle = structure
        self.middle_name = name if structure is not None else ""
        self.clear_middle.setEnabled(structure is not None)
        self.before.setEnabled(structure is not None)
        if structure is None:
            self.middle_label.setText("The path runs straight from one end to the other.")
        else:
            self.middle_label.setText(f"Through {structure.formula} from {name}")
            self.before.blockSignals(True)
            self.before.setValue((int(self.images.value()) - 1) // 2)
            self.before.blockSignals(False)
        self._images_changed()

    def _images_changed(self, *_) -> None:
        # the middle is one of the images; the rest are shared before and after it
        rest = max(int(self.images.value()) - 1, 0)
        self.before.blockSignals(True)
        self.before.setMaximum(rest)
        if self.middle is not None and self.before.value() > rest:
            self.before.setValue(rest // 2)
        self.before.blockSignals(False)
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
        for button in self._outputs():
            button.setEnabled(False)
        if self.end is None:
            self._show(False, "Choose the structure at the other end of the path.")
            return
        far, middle = self.end, self.middle
        note = ""
        if self.match.isChecked():
            try:
                found = match_atoms(self.start, far)
                far = reorder(far, found)
                note = f"  {found.describe()}."
                if middle is not None:
                    middle = reorder(middle, match_atoms(self.start, middle))
            except PathError as error:
                self._show(False, f"The atoms could not be matched: {error}")
                return
        try:
            self.chain, self.report = interpolate(
                self.start, far, images=int(self.images.value()),
                method=self.method.currentData(), mic=self.mic.isChecked(),
                middle=middle, before=int(self.before.value()) if middle is not None else None,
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
        for button in self._outputs():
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
        if self.report is not None and self.report.middle is not None:
            k = self.report.middle
            axes.plot([k], [travelled[k]], marker="*", ms=12, color="#d62728", ls="none",
                      label=f"middle point (image {k:02d})")  # fmt: skip
            axes.legend(fontsize=7, loc="upper left")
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

    def animate(self) -> bool:
        """Open the path and play it there and back, then get out of the way."""
        if not self.open_path():
            return False
        timeline = self.main.timeline
        timeline.loop.setChecked(True)
        timeline.bounce.setChecked(True)
        timeline.set_frame(0)
        timeline.set_playing(True)
        self.accept()  # the animation is in the main view, behind this dialog
        return True

    def write_folders(self) -> str | None:
        """Write 00/POSCAR, 01/POSCAR, … as an NEB calculation expects."""
        folder = QFileDialog.getExistingDirectory(self, "Choose a folder for the images")
        if not folder:
            return None
        try:
            return self.write_to(folder)
        except (PathError, OSError) as error:
            self.middle_label.setText(str(error))
            return None

    def write_to(self, folder) -> str:
        """Write the numbered image folders into ``folder``. Returns where."""
        from ase.io import write

        if not self.chain:
            raise PathError("there is no path to write")
        root = Path(folder)
        images = list(enumerate(self.chain))

        def work() -> None:
            for index, image in tracked(images, lambda item: f"{item[0]:02d}"):
                where = root / f"{index:02d}"
                where.mkdir(parents=True, exist_ok=True)
                write(str(where / "POSCAR"), image, format="vasp")

        try:
            run_files(self, "Writing the images", work)
        except Stopped as error:
            raise PathError(str(error)) from None
        if self.main is not None:
            text = f"Wrote {len(self.chain)} images to {root.name}/00…{len(self.chain) - 1:02d}"
            if self.report is not None and self.report.middle is not None:
                text += f"; the middle point is {self.report.middle:02d}"
            self.main.statusBar().showMessage(text, 8000)
        return str(root)
