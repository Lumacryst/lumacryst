"""Equation of State window (K04): fit E(V) from runs, frames or a table, and write the
strained VASP inputs that produce the points."""

from __future__ import annotations

from pathlib import Path

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from lumacryst.analysis.eos import FORMS, EosFit, EosPoint, fit
from lumacryst.core.cancel import tracked
from lumacryst.core.data import DataCollection
from lumacryst.gui.background import run_files
from lumacryst.gui.plot_toolbar import PlotToolbar
from lumacryst.io.eos import EosReadError, read_path, write_strained_inputs
from lumacryst.visual import eos as plots

FIGURE_FILTER = "PNG image (*.png);;PDF (*.pdf);;SVG (*.svg)"
POINT_FILTER = ("VASP output, frames or tables (vasprun*.xml* OUTCAR* *.extxyz *.xyz *.traj "
                "*.csv *.txt *.dat);;All files (*)")  # fmt: skip


class EosWindow(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent, Qt.WindowType.Window)
        self.setWindowTitle("Equation of State")
        self.resize(1100, 640)
        self.data: DataCollection | None = None
        self.points: list[EosPoint] = []
        self.result: EosFit | None = None

        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Run", "Atoms", "V (Å³)", "E (eV)"])
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.verticalHeader().setVisible(False)
        self.table.itemChanged.connect(lambda _i: self.refit())
        add_runs = QPushButton("Add Run Folders…")
        add_runs.clicked.connect(self.add_folders_dialog)
        add_files = QPushButton("Add Files…")
        add_files.clicked.connect(self.add_files_dialog)
        remove = QPushButton("Remove")
        remove.clicked.connect(self.remove_selected)
        buttons = QHBoxLayout()
        for b in (add_runs, add_files, remove):
            buttons.addWidget(b)

        self.form = QComboBox()
        for key, label in FORMS.items():
            self.form.addItem(label, key)
        self.per = QComboBox()
        self.per.addItem("per atom", "atom")
        self.per.addItem("per cell", "cell")
        self.use_reference = QCheckBox("Scale the current structure to V0")
        self.use_reference.setChecked(True)
        for w in (self.form, self.per):
            w.currentIndexChanged.connect(self.refit)
        self.use_reference.toggled.connect(self.refit)
        form = QFormLayout()
        form.addRow("Form", self.form)
        form.addRow("Normalise", self.per)
        form.addRow("", self.use_reference)
        self.summary = QLabel("Add the finished runs (one per volume).")
        self.summary.setWordWrap(True)
        self.summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)

        # strained inputs
        self.n_points = QSpinBox()
        self.n_points.setRange(4, 21)
        self.n_points.setValue(7)
        self.span = QDoubleSpinBox()
        self.span.setRange(1.0, 20.0)
        self.span.setValue(6.0)
        self.span.setSuffix(" %")
        self.task = QComboBox()
        self.task.addItem("static (fixed cell shape and atoms)", "static")
        self.task.addItem("relax the atoms in each cell", "relax_ions")
        write = QPushButton("Write Strained Inputs…")
        write.clicked.connect(self.write_inputs_dialog)
        strained = QFormLayout()
        strained.addRow("Volumes", self.n_points)
        strained.addRow("Range ±", self.span)
        strained.addRow("Task", self.task)
        strained.addRow("", write)

        save_fig = QPushButton("Save Figure…")
        save_fig.clicked.connect(self.figure_dialog)
        save_csv = QPushButton("Export Data…")
        save_csv.clicked.connect(self.csv_dialog)
        exports = QHBoxLayout()
        exports.addWidget(save_fig)
        exports.addWidget(save_csv)

        left = QVBoxLayout()
        left.addWidget(QLabel("<b>Points</b>"))
        left.addWidget(self.table, 1)
        left.addLayout(buttons)
        left.addLayout(form)
        left.addWidget(self.summary)
        left.addWidget(QLabel("<b>Make the points</b> (VASP inputs for the current crystal)"))
        left.addLayout(strained)
        left.addLayout(exports)
        panel = QWidget()
        panel.setLayout(left)
        panel.setFixedWidth(440)

        self.figure = Figure(figsize=(6, 4.6), dpi=100, layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.toolbar = PlotToolbar(self.canvas, self)
        right = QVBoxLayout()
        right.addWidget(self.toolbar)
        right.addWidget(self.canvas, 1)
        layout = QHBoxLayout(self)
        layout.addWidget(panel)
        layout.addLayout(right, 1)

    def set_data(self, data: DataCollection | None) -> None:
        self.data = data
        self.refit()

    # ------------------------------------------------------------------ points
    def add_folders_dialog(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Folder with the runs (V_0.940, ...) "
                                                  "or one run")  # fmt: skip
        if folder:
            self.add_folder(folder)

    def add_folder(self, folder) -> None:
        """One run, or a folder whose subfolders are runs."""
        self.add_paths([folder], inside=True)

    def add_files_dialog(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(self, "Runs, frames or a table", "", POINT_FILTER)
        self.add_paths(paths)

    def add_paths(self, paths, inside: bool = False) -> None:
        """Read the points; with ``inside``, a folder may also hold a folder per run."""

        def read():
            points, errors = [], []
            found = [q for p in paths for q in _runs_in(Path(p))] if inside else list(paths)
            for p in tracked(found, lambda p: Path(p).name):
                try:
                    points.extend(read_path(p))
                except EosReadError as e:
                    errors.append(str(e))
            return points, errors

        try:
            points, errors = run_files(self, "Reading the runs", read)
        except (ValueError, OSError) as e:
            points, errors = [], [str(e)]
        self.points.extend(points)
        self._fill()
        self.refit()
        if errors:
            skipped = "\n".join(f"Skipped: {e}" for e in errors)
            self.summary.setText(f"{self.summary.text()}\n{skipped}")

    def remove_selected(self) -> None:
        rows = sorted({i.row() for i in self.table.selectedIndexes()}, reverse=True)
        for r in rows:
            del self.points[r]
        self._fill()
        self.refit()

    def _fill(self) -> None:
        self.table.blockSignals(True)
        try:
            self.table.setRowCount(len(self.points))
            for r, p in enumerate(self.points):
                run = QTableWidgetItem(p.source)
                run.setFlags(run.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                run.setCheckState(Qt.CheckState.Checked)
                values = (str(p.n_atoms), f"{p.volume:.4f}", f"{p.energy:.6f}")
                cells = [run, *(QTableWidgetItem(v) for v in values)]
                for c, item in enumerate(cells):
                    self.table.setItem(r, c, item)
            self.table.resizeColumnsToContents()
        finally:
            self.table.blockSignals(False)

    def used_points(self) -> list[EosPoint]:
        return [p for r, p in enumerate(self.points)
                if self.table.item(r, 0) is None
                or self.table.item(r, 0).checkState() == Qt.CheckState.Checked]  # fmt: skip

    # ------------------------------------------------------------------ fit
    def refit(self) -> None:
        self.figure.clear()
        self.result = None
        points = self.used_points()
        if len(points) == 0:
            self.canvas.draw_idle()
            return
        structure = self.data.structure if self.data is not None else None
        reference = structure if (self.use_reference.isChecked() and structure is not None
                                  and structure.has_cell) else None  # fmt: skip
        try:
            self.result = fit(points, self.form.currentData(), self.per.currentData(), reference)
        except ValueError as e:
            self.summary.setText(str(e))
            self.canvas.draw_idle()
            return
        self.summary.setText(self.result.text)
        plots.draw(self.figure, self.result)
        self.canvas.draw_idle()

    # ------------------------------------------------------------------ inputs
    def write_inputs_dialog(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Folder for the strained inputs")
        if folder:
            self.write_inputs(folder)

    def write_inputs(self, folder) -> list[Path]:
        from lumacryst.io import potcar as pot
        from lumacryst.io.vasp_inputs import VaspSettings

        if self.data is None or self.data.structure is None:
            self.summary.setText("Open or build the crystal first.")
            return []
        structure = self.data.structure
        settings = VaspSettings(task=self.task.currentData())
        points, span = self.n_points.value(), self.span.value() / 100
        try:
            written = run_files(self, "Writing the inputs", lambda: write_strained_inputs(
                structure, folder, settings, pot.configured_library(), points, span))  # fmt: skip
        except (ValueError, OSError) as e:
            self.summary.setText(str(e))
            return []
        self.summary.setText(f"Wrote {len(written)} folders in {Path(folder).name}. Run them, "
                             "then Add Run Folders… with this folder.")  # fmt: skip
        return written

    # ------------------------------------------------------------------ export
    def figure_dialog(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Save Figure", "eos.png", FIGURE_FILTER)
        if path:
            self.export_figure(path)

    def export_figure(self, path, dpi: int = 300) -> Path:
        self.figure.savefig(path, dpi=dpi, bbox_inches="tight")
        return Path(path)

    def csv_dialog(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Export Data", "eos.csv", "CSV (*.csv)")
        if path:
            self.export_csv(path)

    def export_csv(self, path) -> Path | None:
        return None if self.result is None else plots.export_csv(self.result, path)


def _runs_in(folder: Path) -> list[Path]:
    subs = sorted(p for p in folder.iterdir() if p.is_dir())
    return [folder] if not subs or _has_run(folder) else [p for p in subs if _has_run(p)]


def _has_run(folder: Path) -> bool:
    return any((folder / n).is_file() for n in ("vasprun.xml", "vasprun.xml.gz", "OUTCAR",
                                                 "OUTCAR.gz"))  # fmt: skip
