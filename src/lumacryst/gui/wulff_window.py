"""The Wulff habit, and the nanocrystal or polycrystal it implies (D14, B21, B26)."""

from __future__ import annotations

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLineEdit,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from lumacryst.builders.polycrystal import PolycrystalError, polycrystal
from lumacryst.builders.wulff import COMMON_FACETS, WulffError, habit
from lumacryst.gui.plot_toolbar import PlotToolbar

#: Colours for the facet families, in the order they are listed.
FAMILY_COLOURS = ("#4c78a8", "#f58518", "#54a24b", "#e45756", "#72b7b2", "#b279a2")


class _Build(QThread):
    """Builds the nanocrystal or polycrystal away from the window, so it stays
    responsive and can show progress; the step is then applied on the main thread,
    where the polycrystal is found already built (builders.polycrystal keeps it)."""

    progressed = Signal(int, int)
    done = Signal(str)  # "" when it worked, the reason when it did not

    def __init__(self, work, parent=None):
        super().__init__(parent)
        self.work = work

    def run(self) -> None:
        try:
            self.work(lambda done, total: self.progressed.emit(int(done), int(total)))
        except (PolycrystalError, WulffError) as error:
            self.done.emit(str(error) or "the structure could not be built")
            return
        except Exception as error:
            self.done.emit(f"{type(error).__name__}: {error}")
            return
        self.done.emit("")


class WulffWindow(QWidget):
    """The equilibrium habit from surface energies, and the atoms it implies.

    The shape is the point of the window: changing one surface energy changes which
    facets survive, and that is far easier to see than to work out. The numbers beside
    it — the area each family takes, the anisotropy — are what the shape is judged by,
    and the buttons turn the shape into atoms.
    """

    def __init__(self, structure, parent=None):
        super().__init__(parent, Qt.WindowType.Window)
        self.setWindowTitle("Wulff Shape")
        self.resize(1000, 640)
        self.main = parent
        self.structure = structure
        self.habit = None

        self.table = QTableWidget(len(COMMON_FACETS), 3)
        self.table.setHorizontalHeaderLabels(["Facet", "Surface energy", "Area"])
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        for row, facet in enumerate(COMMON_FACETS):
            label = QTableWidgetItem("(" + " ".join(str(v) for v in facet) + ")")
            label.setFlags(Qt.ItemFlag.ItemIsEnabled)
            label.setData(Qt.ItemDataRole.UserRole, facet)
            self.table.setItem(row, 0, label)
            energy = QDoubleSpinBox()
            energy.setRange(0.0, 20.0)
            energy.setDecimals(3)
            energy.setSingleStep(0.05)
            energy.setSpecialValueText("not used")
            energy.setValue(1.0 if row < 3 else 0.0)
            energy.valueChanged.connect(self.recompute)
            self.table.setCellWidget(row, 1, energy)
            area = QTableWidgetItem("")
            area.setFlags(Qt.ItemFlag.ItemIsEnabled)
            self.table.setItem(row, 2, area)

        self.size = _spin(4.0, 200.0, 24.0, 2.0, " Å", 1)
        self.stoichiometric = QCheckBox("Trim to a whole number of formula units")
        self.grains = QSpinBox()
        self.grains.setRange(1, 200)
        self.grains.setValue(8)
        self.box = _spin(10.0, 400.0, 40.0, 5.0, " Å", 1)
        self.seed = QSpinBox()
        self.seed.setRange(0, 1_000_000)
        # a second phase (R55)
        self.two_phases = QCheckBox("Two phases")
        self.two_phases.setToolTip("Share the grains between the open crystal and a second "
                                   "crystal, by volume")  # fmt: skip
        self.phase_name = QLineEdit("Fe")
        self.phase_structure = QComboBox()
        for name in ("bcc", "fcc", "hcp", "diamond", "sc", "rocksalt", "cesiumchloride"):
            self.phase_structure.addItem(name, name)
        self.phase_a = _spin(1.0, 20.0, 2.866, 0.01, " Å", 3)
        self.phase_fraction = _spin(1.0, 99.0, 40.0, 5.0, " %", 0)
        self.phase_fraction.setToolTip("The volume the second phase fills; the open crystal "
                                       "fills the rest")  # fmt: skip
        self.relationship = QComboBox()
        from lumacryst.builders.polycrystal import RELATIONSHIP_NAMES

        for key, label in RELATIONSHIP_NAMES.items():
            self.relationship.addItem(label, key)
        self.relationship.setToolTip(
            "Random orientations, or each bcc grain at the Kurdjumov–Sachs or "
            "Nishiyama–Wassermann relationship to its nearest fcc grain (one phase fcc, "
            "the other bcc)")  # fmt: skip
        self.two_phases.toggled.connect(self._sync_phases)
        carve = QPushButton("Carve the nanocrystal")
        carve.clicked.connect(lambda: self.carve())
        grow = QPushButton("Build a polycrystal")
        grow.clicked.connect(lambda: self.grow())
        self.buttons = (carve, grow)
        self.progress = QProgressBar()
        self.progress.setTextVisible(True)
        self.progress.hide()
        self._job: _Build | None = None
        self._pending = None  # the step to apply once the job has built the atoms

        form = QFormLayout()
        form.addRow("Nanocrystal size", self.size)
        form.addRow("", self.stoichiometric)
        form.addRow("Polycrystal grains", self.grains)
        form.addRow("Polycrystal box", self.box)
        form.addRow("Random seed", self.seed)
        form.addRow("", self.two_phases)
        form.addRow("Second phase", self.phase_name)
        form.addRow("Its crystal", self.phase_structure)
        form.addRow("Its a", self.phase_a)
        form.addRow("Its volume", self.phase_fraction)
        form.addRow("Orientations", self.relationship)
        self._sync_phases()

        self.figure = Figure(figsize=(4.6, 4.6), dpi=100)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.toolbar = PlotToolbar(self.canvas, self)
        self.note = QPlainTextEdit()
        self.note.setReadOnly(True)
        self.note.setMaximumHeight(120)

        side = QVBoxLayout()
        side.addWidget(self.table, 1)
        side.addLayout(form)
        buttons = QHBoxLayout()
        buttons.addWidget(carve)
        buttons.addWidget(grow)
        side.addLayout(buttons)
        side.addWidget(self.progress)
        right = QVBoxLayout()
        right.addWidget(self.toolbar)
        right.addWidget(self.canvas, 1)
        body = QHBoxLayout()
        body.addLayout(side, 0)
        body.addLayout(right, 1)
        outer = QVBoxLayout(self)
        outer.addLayout(body, 1)
        outer.addWidget(self.note)
        self.recompute()

    # ------------------------------------------------------------------ inputs
    def chosen(self) -> tuple[list[tuple[int, int, int]], list[float]]:
        facets, energies = [], []
        for row in range(self.table.rowCount()):
            widget = self.table.cellWidget(row, 1)
            value = float(widget.value())
            if value <= 0:
                continue
            facets.append(self.table.item(row, 0).data(Qt.ItemDataRole.UserRole))
            energies.append(value)
        return facets, energies

    def recompute(self, *_) -> None:
        facets, energies = self.chosen()
        for row in range(self.table.rowCount()):
            self.table.item(row, 2).setText("")
        if not facets:
            self.habit = None
            self.note.setPlainText("Give at least one facet a surface energy above zero.")
            self.figure.clear()
            self.canvas.draw_idle()
            return
        try:
            self.habit = habit(self.structure, facets, energies)
        except WulffError as error:
            self.habit = None
            self.note.setPlainText(str(error))
            self.figure.clear()
            self.canvas.draw_idle()
            return
        for row in range(self.table.rowCount()):
            facet = self.table.item(row, 0).data(Qt.ItemDataRole.UserRole)
            fraction = self.habit.area_fraction.get(tuple(facet))
            self.table.item(row, 2).setText("" if fraction is None else f"{100 * fraction:.1f}%")
        self.note.setPlainText("\n".join([self.habit.describe(), *self.habit.warnings]))
        self.redraw()

    def redraw(self) -> None:
        self.figure.clear()
        if self.habit is None:
            self.canvas.draw_idle()
            return
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection

        axes = self.figure.add_subplot(111, projection="3d")
        families = self.habit.families
        colour_of = {
            hkl: FAMILY_COLOURS[index % len(FAMILY_COLOURS)] for index, hkl in enumerate(families)
        }
        triangles = self.habit.vertices[self.habit.faces]
        colours = [colour_of.get(hkl, "#999999") for hkl in self.habit.face_miller]
        collection = Poly3DCollection(triangles, facecolors=colours, edgecolors="none", alpha=0.95)
        axes.add_collection3d(collection)
        reach = float(np.abs(self.habit.vertices).max()) * 1.05
        axes.set_xlim(-reach, reach)
        axes.set_ylim(-reach, reach)
        axes.set_zlim(-reach, reach)
        axes.set_box_aspect((1, 1, 1))
        axes.set_axis_off()
        handles = [
            f"({' '.join(str(v) for v in hkl)}) {100 * self.habit.area_fraction[hkl]:.0f}%"
            for hkl in families
        ]
        axes.set_title("  ".join(handles), fontsize=8)
        self.figure.tight_layout()
        self.canvas.draw_idle()

    # ----------------------------------------------------------------- actions
    def carve_params(self) -> dict:
        facets, energies = self.chosen()
        return {
            "facets": tuple(facets),
            "energies": tuple(energies),
            "size": round(float(self.size.value()), 3),
            "stoichiometric": self.stoichiometric.isChecked(),
        }

    def carve(self) -> bool:
        """Build the nanocrystal in the background, then apply it as a step on the
        open structure (B21). Returns whether the build was started."""
        from lumacryst.builders.wulff import nanocrystal
        from lumacryst.pipeline.steps import CarveNanocrystal

        if self.main is None or not self.chosen()[0] or self.busy:
            return False
        params = self.carve_params()
        structure = self.structure

        def work(report):
            report(0, 1)
            nanocrystal(structure, facets=params["facets"], energies=params["energies"],
                        size=params["size"], stoichiometric=params["stoichiometric"])  # fmt: skip
            report(1, 1)

        return self._start(work, CarveNanocrystal(**params), "Carving the nanocrystal")

    def _sync_phases(self, *_) -> None:
        on = self.two_phases.isChecked()
        for widget in (self.phase_name, self.phase_structure, self.phase_a,
                       self.phase_fraction, self.relationship):  # fmt: skip
            widget.setEnabled(on)

    def polycrystal_params(self) -> dict:
        params = {
            "size": round(float(self.box.value()), 3),
            "grains": int(self.grains.value()),
            "seed": int(self.seed.value()),
        }
        if self.two_phases.isChecked():
            params["phases"] = ((self.phase_name.text().strip() or "Fe",
                                 self.phase_structure.currentData(),
                                 round(float(self.phase_a.value()), 4),
                                 round(float(self.phase_fraction.value()) / 100, 4)),)  # fmt: skip
            params["relationship"] = self.relationship.currentData()
        return params

    def grow(self) -> bool:
        """Build the polycrystal in the background, grain by grain with a progress
        bar, then apply it as a step on the open structure (B26). Returns whether the
        build was started."""
        from lumacryst.pipeline.steps import BuildPolycrystal

        if self.main is None or self.busy:
            return False
        params = self.polycrystal_params()
        structure = self.structure

        def work(report):
            if params.get("phases"):
                from lumacryst.builders.polycrystal import phase_polycrystal

                phase_polycrystal(structure, phases=[((n, k, a), f) for n, k, a, f in
                                                     params["phases"]],
                                  size=params["size"], grains=params["grains"],
                                  seed=params["seed"], relationship=params["relationship"],
                                  progress=report)  # fmt: skip
            else:
                polycrystal(structure, progress=report, **params)

        return self._start(work, BuildPolycrystal(**params), "Building the polycrystal")

    # --------------------------------------------------------------- the job
    @property
    def busy(self) -> bool:
        return self._job is not None

    def _start(self, work, step, text: str) -> bool:
        for button in self.buttons:
            button.setEnabled(False)  # pressing again would only build it twice
        self.progress.setFormat(f"{text}… %p%")
        self.progress.setRange(0, 0)  # busy until the first count arrives
        self.progress.show()
        self.note.setPlainText(f"{text}…")
        self._pending = step
        self._job = _Build(work, self)
        self._job.progressed.connect(self._progressed)
        self._job.done.connect(self._finished)
        self._job.start()
        return True

    def _progressed(self, done: int, total: int) -> None:
        self.progress.setRange(0, max(total, 1))
        self.progress.setValue(done)

    def _finished(self, error: str) -> None:
        job, step = self._job, self._pending
        self._job, self._pending = None, None
        if job is not None:
            job.wait()
        if not error and self.main is not None and step is not None:
            self.progress.setRange(0, 0)
            self.progress.setFormat("Drawing…")
            QApplication.processEvents()
            if not self.main.apply_step(step):
                error = getattr(self.main, "last_step_error", None) or "the step failed"
        self.progress.hide()
        for button in self.buttons:
            button.setEnabled(True)
        if error:
            self.note.setPlainText(str(error))
            return
        self.close()  # done: the result is on the canvas

    def wait(self, ms: int = 60000) -> bool:
        """Wait for a build started by carve() or grow() to finish and be applied (for
        scripts and tests)."""
        job = self._job
        if job is None:
            return True
        if not job.wait(ms):
            return False
        QApplication.processEvents()
        if self._job is job:  # the finished signal has not been delivered yet
            self._finished("")
        return True

    def closeEvent(self, event) -> None:
        if self._job is not None:
            self._job.wait()  # a thread must not outlive its window
        super().closeEvent(event)


def _spin(low, high, value, step=1.0, suffix="", decimals=2) -> QDoubleSpinBox:
    box = QDoubleSpinBox()
    box.setRange(low, high)
    box.setDecimals(decimals)  # before the value, or the value is rounded to two places
    box.setValue(value)
    box.setSingleStep(step)
    if suffix:
        box.setSuffix(suffix)
    return box
