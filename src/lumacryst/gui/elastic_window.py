"""Elastic Constants window (K01, K02): fit Cij to the stresses of strained runs, show the
moduli and Born stability, and write the strained VASP inputs."""

from __future__ import annotations

from pathlib import Path

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from lumacryst.analysis.elastic import ElasticResult, fit
from lumacryst.core.cancel import tracked
from lumacryst.core.data import DataCollection
from lumacryst.gui.background import run_files
from lumacryst.gui.plot_toolbar import PlotToolbar
from lumacryst.io.elastic import (
    ElasticReadError,
    Run,
    pairs_from_runs,
    read_run,
    run_folders,
    write_deformed_inputs,
)
from lumacryst.visual import elastic as plots

FIGURE_FILTER = "PNG image (*.png);;PDF (*.pdf);;SVG (*.svg)"
RUN_FILTER = ("VASP output or frames with stresses (vasprun*.xml* OUTCAR* *.extxyz *.xyz "
              "*.traj);;All files (*)")  # fmt: skip


class ElasticWindow(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent, Qt.WindowType.Window)
        self.setWindowTitle("Elastic Constants")
        self.resize(1200, 680)
        self.data: DataCollection | None = None
        self.runs: list[Run] = []
        self.result: ElasticResult | None = None

        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Run", "Largest strain", "Stress (GPa)"])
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

        self.plane = QComboBox()
        for p in ("xy", "xz", "yz"):
            self.plane.addItem(f"{p} plane", p)
        self.plane.currentIndexChanged.connect(self.redraw)
        self.note = QLabel("The open structure is the undeformed reference; its run, if "
                           "added, gives the residual stress.")  # fmt: skip
        self.note.setWordWrap(True)
        self.summary = QPlainTextEdit()
        self.summary.setReadOnly(True)
        self.summary.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self.summary.setPlainText("Open the relaxed crystal, then add the strained runs.")

        self.strain = QDoubleSpinBox()
        self.strain.setRange(0.1, 3.0)
        self.strain.setSingleStep(0.1)
        self.strain.setValue(1.0)
        self.strain.setSuffix(" %")
        self.task = QComboBox()
        self.task.addItem("relax the atoms in each cell", "relax_ions")
        self.task.addItem("static (clamped ions)", "static")
        write = QPushButton("Write Strained Inputs…")
        write.clicked.connect(self.write_inputs_dialog)
        strained = QFormLayout()
        self.route = QComboBox()
        self.route.addItem("stresses (24 strained cells)", "stress")
        self.route.addItem("energies (84 strained cells)", "energy")
        self.route.setToolTip(
            "Stresses give six numbers a run, so 24 cells are enough and the result is "
            "less noisy. Energies give one, so every pair of strain components has to be "
            "strained together: 84 cells. Use energies when the code's stress cannot be "
            "trusted or is not available."
        )
        self.route.currentIndexChanged.connect(lambda _i: self.refit())
        strained.addRow("Fit to the", self.route)
        strained.addRow("Largest strain ±", self.strain)
        strained.addRow("Task", self.task)
        strained.addRow("", write)

        save_fig = QPushButton("Save Figure…")
        save_fig.clicked.connect(self.figure_dialog)
        save_data = QPushButton("Export Data…")
        save_data.clicked.connect(self.data_dialog)
        exports = QHBoxLayout()
        exports.addWidget(save_fig)
        exports.addWidget(save_data)

        left = QVBoxLayout()
        left.addWidget(QLabel("<b>Strained runs</b>"))
        left.addWidget(self.table, 1)
        left.addLayout(buttons)
        left.addWidget(self.note)
        form = QFormLayout()
        form.addRow("Young's modulus in", self.plane)
        left.addLayout(form)
        left.addWidget(self.summary, 1)
        left.addWidget(QLabel("<b>Make the runs</b> (VASP inputs for the current crystal)"))
        left.addLayout(strained)
        left.addLayout(exports)
        panel = QWidget()
        panel.setLayout(left)
        panel.setFixedWidth(470)

        self.figure = Figure(figsize=(8, 4.4), dpi=100, layout="constrained")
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

    @property
    def reference(self):
        s = self.data.structure if self.data is not None else None
        return s if s is not None and s.has_cell else None

    # ------------------------------------------------------------------ runs
    def add_folders_dialog(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Folder with the strained runs, or one run")
        if folder:
            self.add_folder(folder)

    def add_folder(self, folder) -> None:
        self.add_paths([folder], inside=True)

    def add_files_dialog(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(self, "Runs or frames", "", RUN_FILTER)
        self.add_paths(paths)

    def add_paths(self, paths, inside: bool = False) -> None:
        """Read the runs; with ``inside``, a folder may also hold a folder per run."""

        def read():
            runs, errors, found = [], [], list(paths)
            if inside:
                found = [q for p in map(Path, paths)
                         for q in ((run_folders(p) if p.is_dir() else []) or [p])]  # fmt: skip
            for p in tracked(found, lambda p: Path(p).name):
                try:
                    runs.extend(read_run(p))
                except ElasticReadError as e:
                    errors.append(str(e))
            return runs, errors

        try:
            runs, errors = run_files(self, "Reading the runs", read)
        except (ValueError, OSError) as e:
            runs, errors = [], [str(e)]
        self.runs.extend(runs)
        self._fill()
        self.refit()
        if errors:
            self.summary.appendPlainText("\n" + "\n".join(f"Skipped: {e}" for e in errors))

    def remove_selected(self) -> None:
        for r in sorted({i.row() for i in self.table.selectedIndexes()}, reverse=True):
            del self.runs[r]
        self._fill()
        self.refit()

    def _fill(self) -> None:
        from lumacryst.analysis.elastic import green_lagrange

        ref = self.reference
        self.table.blockSignals(True)
        try:
            self.table.setRowCount(len(self.runs))
            for r, run in enumerate(self.runs):
                item = QTableWidgetItem(run.source)
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                item.setCheckState(Qt.CheckState.Checked)
                strain = "?" if ref is None else (
                    f"{100 * abs(green_lagrange(ref.cell, run.cell)).max():.2f} %")  # fmt: skip
                stress = f"{abs(run.stress).max():.2f}"
                for c, it in enumerate((item, QTableWidgetItem(strain), QTableWidgetItem(stress))):
                    self.table.setItem(r, c, it)
            self.table.resizeColumnsToContents()
        finally:
            self.table.blockSignals(False)

    def used_runs(self) -> list[Run]:
        return [run for r, run in enumerate(self.runs)
                if self.table.item(r, 0) is None
                or self.table.item(r, 0).checkState() == Qt.CheckState.Checked]  # fmt: skip

    # ------------------------------------------------------------------ fit
    def refit(self) -> None:
        self.result = None
        runs = self.used_runs()
        ref = self.reference
        if self.table.rowCount() != len(self.runs):
            self._fill()
        if not runs:
            self.redraw()
            return
        if ref is None:
            self.summary.setPlainText("Open the undeformed crystal: the strains are measured "
                                      "from its cell.")  # fmt: skip
            self.redraw()
            return
        try:
            if self.route.currentData() == "energy":
                from lumacryst.io.elastic import fit_energies

                self.result, eq = fit_energies(runs, ref), True
            else:
                pairs, eq = pairs_from_runs(runs, ref.cell)
                self.result = fit(pairs, ref, eq)
        except (ElasticReadError, ValueError) as e:
            self.summary.setPlainText(str(e))
            self.redraw()
            return
        text = self.result.text
        if eq is None:
            text += ("\n\nNo run of the undeformed cell: its residual stress is assumed to be "
                     "zero.")  # fmt: skip
        self.summary.setPlainText(text)
        self.redraw()

    def redraw(self) -> None:
        self.figure.clear()
        if self.result is not None:
            plots.draw(self.figure, self.result, self.plane.currentData())
        self.canvas.draw_idle()

    # ------------------------------------------------------------------ inputs
    def write_inputs_dialog(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Folder for the strained inputs")
        if folder:
            self.write_inputs(folder)

    def write_inputs(self, folder) -> list[Path]:
        from lumacryst.io import potcar as pot
        from lumacryst.io.vasp_inputs import VaspSettings

        if self.reference is None:
            self.summary.setPlainText("Open or build the relaxed crystal first.")
            return []
        e = self.strain.value() / 100
        strains = (-e, -e / 2, e / 2, e)
        reference, route = self.reference, self.route.currentData()
        settings = VaspSettings(task=self.task.currentData())
        try:
            written = run_files(self, "Writing the inputs", lambda: write_deformed_inputs(
                reference, folder, settings, pot.configured_library(), strains, strains,
                route=route))  # fmt: skip
        except (ValueError, OSError) as err:
            self.summary.setPlainText(str(err))
            return []
        self.summary.setPlainText(
            f"Wrote {len(written)} folders in {Path(folder).name} (reference/ and the "
            "strained cells). Run them (the stress needs a converged ENCUT), then Add Run "
            "Folders… with this folder."
        )
        return written

    # ------------------------------------------------------------------ export
    def figure_dialog(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Save Figure", "elastic.png", FIGURE_FILTER)
        if path:
            self.export_figure(path)

    def export_figure(self, path, dpi: int = 300) -> Path:
        self.figure.savefig(path, dpi=dpi, bbox_inches="tight")
        return Path(path)

    def data_dialog(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Export Data", "elastic.json",
                                              "JSON (*.json);;CSV (*.csv)")  # fmt: skip
        if path:
            self.export_data(path)

    def export_data(self, path) -> Path | None:
        return None if self.result is None else plots.export(self.result, path)
