"""Distributions of per-atom data, and what a run printed (M08, M12)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from lumacryst.analysis.property_plots import (
    DEFAULT_BINS,
    REDUCTIONS,
    DistributionError,
    correlation,
    histogram,
    profile,
)
from lumacryst.gui.plot_toolbar import PlotToolbar
from lumacryst.io.runlog import RunLogError, from_trajectory, read

#: Properties every structure has, whatever else it carries.
BUILT_IN = {
    "x": "x (Å)",
    "y": "y (Å)",
    "z": "z (Å)",
    "number": "Atomic number",
    "mass": "Mass (u)",
    "coordination": "Coordination number",
    "displacement": "Displacement from frame 0 (Å)",
}


class PlotsWindow(QWidget):
    """Histogram, scatter, spatial profile and run log, in one window.

    Everything is drawn from arrays the structure already carries — the coordinates,
    the elements, the per-atom properties a file brought with it (charges, forces,
    magnetic moments) — plus a coordination number and a displacement worked out here.
    """

    def __init__(self, parent=None):
        super().__init__(parent, Qt.WindowType.Window)
        self.setWindowTitle("Distributions and Run Log")
        self.resize(1020, 660)
        self.main = parent
        self.data = None
        self.runlog = None
        #: True when the log is the open trajectory's own frames: then row k of the
        #: log is frame k, and the plot can follow playback and be clicked.
        self.log_follows = False
        self._marker = None
        self._marker_x = None

        self.tabs = QTabWidget()
        self.tabs.addTab(self._histogram_tab(), "Histogram")
        self.tabs.addTab(self._scatter_tab(), "Scatter")
        self.tabs.addTab(self._profile_tab(), "Profile")
        self.tabs.addTab(self._runlog_tab(), "Run log")
        self.tabs.currentChanged.connect(self.redraw)
        outer = QVBoxLayout(self)
        outer.addWidget(self.tabs)

    # ------------------------------------------------------------------- tabs
    def _figure(self, width=6.0, height=3.6):
        figure = Figure(figsize=(width, height), dpi=100)
        canvas = FigureCanvasQTAgg(figure)
        toolbar = PlotToolbar(canvas, self)
        return figure, canvas, toolbar

    def _histogram_tab(self) -> QWidget:
        self.hist_property = QComboBox()
        self.hist_bins = QSpinBox()
        self.hist_bins.setRange(2, 500)
        self.hist_bins.setValue(DEFAULT_BINS)
        self.hist_figure, self.hist_canvas, self.hist_toolbar = self._figure()
        self.hist_note = QPlainTextEdit()
        self.hist_note.setReadOnly(True)
        self.hist_note.setMaximumHeight(70)
        form = QFormLayout()
        form.addRow("Property", self.hist_property)
        form.addRow("Bins", self.hist_bins)
        self.hist_property.currentIndexChanged.connect(self.redraw)
        self.hist_bins.valueChanged.connect(self.redraw)
        return self._lay_out(form, self.hist_toolbar, self.hist_canvas, self.hist_note)

    def _scatter_tab(self) -> QWidget:
        self.scatter_x = QComboBox()
        self.scatter_y = QComboBox()
        self.scatter_figure, self.scatter_canvas, self.scatter_toolbar = self._figure()
        self.scatter_note = QLabel()
        self.scatter_note.setWordWrap(True)
        form = QFormLayout()
        form.addRow("Across", self.scatter_x)
        form.addRow("Up", self.scatter_y)
        for box in (self.scatter_x, self.scatter_y):
            box.currentIndexChanged.connect(self.redraw)
        return self._lay_out(form, self.scatter_toolbar, self.scatter_canvas, self.scatter_note)

    def _profile_tab(self) -> QWidget:
        self.profile_property = QComboBox()
        self.profile_axis = QComboBox()
        for index, name in enumerate(("a", "b", "c")):
            self.profile_axis.addItem(name, index)
        self.profile_axis.setCurrentIndex(2)
        self.profile_reduction = QComboBox()
        for key, label in REDUCTIONS.items():
            self.profile_reduction.addItem(label, key)
        self.profile_reduction.setCurrentIndex(list(REDUCTIONS).index("density"))
        self.profile_bins = QSpinBox()
        self.profile_bins.setRange(2, 500)
        self.profile_bins.setValue(DEFAULT_BINS)
        self.profile_figure, self.profile_canvas, self.profile_toolbar = self._figure()
        self.profile_note = QLabel()
        self.profile_note.setWordWrap(True)
        form = QFormLayout()
        form.addRow("Along", self.profile_axis)
        form.addRow("Show", self.profile_reduction)
        form.addRow("Of", self.profile_property)
        form.addRow("Bins", self.profile_bins)
        for box in (self.profile_axis, self.profile_reduction, self.profile_property):
            box.currentIndexChanged.connect(self.redraw)
        self.profile_bins.valueChanged.connect(self.redraw)
        return self._lay_out(form, self.profile_toolbar, self.profile_canvas, self.profile_note)

    def _runlog_tab(self) -> QWidget:
        self.log_series = QComboBox()
        self.log_against = QComboBox()
        self.log_smooth = QSpinBox()
        self.log_smooth.setRange(1, 999)
        self.log_smooth.setValue(1)
        self.log_smooth.setSpecialValueText("none")
        open_button = QPushButton("Open a log file…")
        open_button.clicked.connect(self.open_log)
        from_frames = QPushButton("Read the open trajectory")
        from_frames.clicked.connect(self.log_from_trajectory)
        self.log_figure, self.log_canvas, self.log_toolbar = self._figure()
        self.log_canvas.mpl_connect("button_press_event", self._log_clicked)
        self.log_note = QPlainTextEdit()
        self.log_note.setReadOnly(True)
        self.log_note.setMaximumHeight(96)
        form = QFormLayout()
        form.addRow("Log", open_button)
        form.addRow("", from_frames)
        form.addRow("Series", self.log_series)
        form.addRow("Against", self.log_against)
        form.addRow("Running mean", self.log_smooth)
        for box in (self.log_series, self.log_against):
            box.currentIndexChanged.connect(self.redraw)
        self.log_smooth.valueChanged.connect(self.redraw)
        return self._lay_out(form, self.log_toolbar, self.log_canvas, self.log_note)

    def _lay_out(self, form, toolbar, canvas, note) -> QWidget:
        tab = QWidget()
        outer = QVBoxLayout(tab)
        body = QHBoxLayout()
        side = QVBoxLayout()
        side.addLayout(form)
        side.addStretch(1)
        save = QPushButton("Save the numbers…")
        save.clicked.connect(self.save_csv)
        side.addWidget(save)
        body.addLayout(side, 0)
        right = QVBoxLayout()
        right.addWidget(toolbar)
        right.addWidget(canvas, 1)
        body.addLayout(right, 1)
        outer.addLayout(body, 1)
        outer.addWidget(note)
        return tab

    # -------------------------------------------------------------- properties
    def set_data(self, data) -> None:
        self.data = data
        names = list(self.properties())
        for box in (self.hist_property, self.scatter_x, self.scatter_y, self.profile_property):
            current = box.currentData()
            box.blockSignals(True)
            box.clear()
            for key in names:
                box.addItem(self._label(key), key)
            if current in names:
                box.setCurrentIndex(names.index(current))
            box.blockSignals(False)
        if self.scatter_y.count() > 1:
            self.scatter_y.setCurrentIndex(1)
        self.redraw()

    def properties(self) -> dict[str, np.ndarray]:
        """Every per-atom column we can plot, by key."""
        if self.data is None or self.data.structure is None:
            return {}
        structure = self.data.structure
        atoms = structure.to_ase()
        out: dict[str, np.ndarray] = {}
        positions = atoms.get_positions()
        out["x"], out["y"], out["z"] = positions[:, 0], positions[:, 1], positions[:, 2]
        out["number"] = atoms.get_atomic_numbers().astype(float)
        out["mass"] = atoms.get_masses()
        bonds = self.data.bonds
        if bonds is not None and len(getattr(bonds, "pairs", ())):
            pairs = np.asarray(bonds.pairs, int).reshape(-1, 2)
            counts = np.bincount(pairs.reshape(-1), minlength=len(atoms)).astype(float)
            out["coordination"] = counts
        for name in structure.property_names:
            values = structure.get_property(name)
            if values is None:
                continue
            values = np.asarray(values, float)
            if values.ndim == 1 and len(values) == len(atoms):
                out[name] = values
            elif values.ndim == 2 and values.shape == (len(atoms), 3):
                for index, axis in enumerate("xyz"):
                    out[f"{name}.{axis}"] = values[:, index]
                out[f"|{name}|"] = np.linalg.norm(values, axis=1)
        for key in ("momenta",):
            if atoms.has(key):
                out["speed"] = np.linalg.norm(atoms.get_velocities(), axis=1)
        return out

    def _label(self, key: str) -> str:
        return BUILT_IN.get(key, key)

    # ------------------------------------------------------------------ the log
    def open_log(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Open a run log", "",
            "Run logs (OSZICAR* log* *.log *.out);;All files (*)",
        )  # fmt: skip
        if path:
            self.load_log(path)

    def load_log(self, path) -> bool:
        self.log_follows = False
        try:
            self.runlog = read(path)
        except RunLogError as error:
            self.log_note.setPlainText(str(error))
            self.runlog = None
            self.redraw()
            return False
        self._fill_log_boxes()
        return True

    def log_from_trajectory(self) -> bool:
        reader = self.data.trajectory if self.data is not None else None
        if reader is None:
            self.log_note.setPlainText(
                "Open a multi-frame file first: this reads the energies the frames carry."
            )
            return False
        self.log_follows = False
        try:
            self.runlog = from_trajectory(reader)
        except RunLogError as error:
            self.log_note.setPlainText(str(error))
            self.runlog = None
            self.redraw()
            return False
        self.log_follows = True
        self._fill_log_boxes()
        self.log_note.appendPlainText(
            "The line marks the frame in the view and follows playback. Click the "
            "plot to go to a frame."
        )
        return True

    # ---------------------------------------------------------------- following
    def _current_frame(self) -> int:
        document = getattr(self.main, "document", None)
        return int(getattr(document, "frame", 0) or 0) if document is not None else 0

    def set_frame(self, frame: int) -> None:
        """Move the marker to ``frame``. Cheap: only the line moves, nothing is replotted."""
        if not self.log_follows or self._marker is None or self._marker_x is None:
            return
        if not 0 <= frame < len(self._marker_x):
            return
        x = float(self._marker_x[frame])
        self._marker.set_xdata([x, x])
        self.log_canvas.draw_idle()

    def frame_at(self, x: float) -> int | None:
        """The frame whose position on the x axis is nearest ``x``."""
        if not self.log_follows or self._marker_x is None or not len(self._marker_x):
            return None
        values = np.asarray(self._marker_x, float)
        return int(np.nanargmin(np.abs(values - float(x))))

    def _log_clicked(self, event) -> None:
        if event.inaxes is None or event.xdata is None or self.log_toolbar.mode:
            return  # outside the plot, or the toolbar's zoom or pan is in use
        frame = self.frame_at(event.xdata)
        timeline = getattr(self.main, "timeline", None)
        if frame is not None and timeline is not None:
            timeline.set_frame(frame)

    def _fill_log_boxes(self) -> None:
        names = self.runlog.names
        for box, default in ((self.log_series, 1), (self.log_against, 0)):
            box.blockSignals(True)
            box.clear()
            for name in names:
                box.addItem(self.runlog.series[name].label(), name)
            box.setCurrentIndex(min(default, len(names) - 1))
            box.blockSignals(False)
        described = [s.describe() for s in self.runlog.series.values()][:6]
        self.log_note.setPlainText(
            "\n".join([self.runlog.describe(), *described, *self.runlog.warnings])
        )
        self.redraw()

    # ---------------------------------------------------------------- drawing
    def redraw(self, *_) -> None:
        index = self.tabs.currentIndex()
        if index == 0:
            self._draw_histogram()
        elif index == 1:
            self._draw_scatter()
        elif index == 2:
            self._draw_profile()
        else:
            self._draw_log()

    def _draw_histogram(self) -> None:
        self.hist_figure.clear()
        values = self.properties().get(self.hist_property.currentData())
        if values is None:
            self.hist_note.setPlainText("Open a structure first.")
            self.hist_canvas.draw_idle()
            return
        try:
            result = histogram(values, bins=int(self.hist_bins.value()),
                               name=self._label(self.hist_property.currentData()))  # fmt: skip
        except DistributionError as error:
            self.hist_note.setPlainText(str(error))
            self.hist_canvas.draw_idle()
            return
        axes = self.hist_figure.add_subplot(111)
        width = result.edges[1] - result.edges[0]
        axes.bar(result.centres, result.counts, width=width * 0.95, color="#1f77b4")
        axes.set_xlabel(result.name)
        axes.set_ylabel("Atoms")
        self.hist_figure.tight_layout()
        self.hist_canvas.draw_idle()
        self.hist_note.setPlainText(result.describe())
        self._last = (result.centres, result.counts, ("value", "atoms"))

    def _draw_scatter(self) -> None:
        self.scatter_figure.clear()
        found = self.properties()
        first = found.get(self.scatter_x.currentData())
        second = found.get(self.scatter_y.currentData())
        if first is None or second is None:
            self.scatter_note.setText("Open a structure with at least two properties.")
            self.scatter_canvas.draw_idle()
            return
        axes = self.scatter_figure.add_subplot(111)
        axes.scatter(first, second, s=14, alpha=0.75, color="#d62728")
        axes.set_xlabel(self._label(self.scatter_x.currentData()))
        axes.set_ylabel(self._label(self.scatter_y.currentData()))
        self.scatter_figure.tight_layout()
        self.scatter_canvas.draw_idle()
        r = correlation(first, second)
        self.scatter_note.setText(
            f"{len(first)} atoms."
            + ("" if np.isnan(r) else f"  Pearson's r = {r:+.3f} (a straight-line fit only).")
        )
        self._last = (first, second, (self.scatter_x.currentData(), self.scatter_y.currentData()))

    def _draw_profile(self) -> None:
        self.profile_figure.clear()
        found = self.properties()
        if not found or self.data.structure is None:
            self.profile_note.setText("Open a structure first.")
            self.profile_canvas.draw_idle()
            return
        structure = self.data.structure
        reduction = self.profile_reduction.currentData()
        values = found.get(self.profile_property.currentData())
        try:
            result = profile(
                structure.positions,
                None if reduction in ("count", "density") else values,
                axis=int(self.profile_axis.currentData()),
                bins=int(self.profile_bins.value()),
                reduction=reduction,
                cell=structure.cell if structure.has_cell else None,
                name=self._label(self.profile_property.currentData()),
            )
        except DistributionError as error:
            self.profile_note.setText(str(error))
            self.profile_canvas.draw_idle()
            return
        axes = self.profile_figure.add_subplot(111)
        axes.plot(result.positions, result.values, lw=1.4, color="#2ca02c", marker="o", ms=3)
        axes.set_xlabel(f"{'abc'[result.axis]} (Å)")
        axes.set_ylabel(result.units or result.name)
        self.profile_figure.tight_layout()
        self.profile_canvas.draw_idle()
        self.profile_note.setText(
            result.describe() + ("  " + result.warnings[0] if result.warnings else "")
        )
        self._last = (result.positions, result.values, ("position", result.name or "value"))

    def _draw_log(self) -> None:
        self.log_figure.clear()
        if self.runlog is None or not self.runlog.series:
            self.log_canvas.draw_idle()
            if not self.log_note.toPlainText():
                self.log_note.setPlainText(
                    "Open a VASP OSZICAR or a LAMMPS log, or read the energies out of "
                    "the open trajectory."
                )
            return
        name = self.log_series.currentData()
        against = self.log_against.currentData()
        if name not in self.runlog.series:
            return
        series = self.runlog.series[name]
        if against in self.runlog.series:
            x = self.runlog.series[against].values
        else:
            x = self.runlog.steps
        y = np.asarray(series.values, float)
        axes = self.log_figure.add_subplot(111)
        axes.plot(x, y, lw=1.0, color="#1f77b4", alpha=0.55 if self.log_smooth.value() > 1 else 1.0)
        window = int(self.log_smooth.value())
        if window > 1 and len(y) >= window:
            kernel = np.ones(window) / window
            smoothed = np.convolve(y, kernel, mode="valid")
            offset = (len(y) - len(smoothed)) // 2
            axes.plot(x[offset : offset + len(smoothed)], smoothed, lw=1.8, color="#d62728",
                      label=f"running mean over {window}")  # fmt: skip
            axes.legend(fontsize=8)
        axes.set_xlabel(
            self.runlog.series[against].label() if against in self.runlog.series else "Step"
        )
        axes.set_ylabel(series.label())
        self._marker = self._marker_x = None
        if self.log_follows and len(x):
            self._marker_x = np.asarray(x, float)
            at = float(self._marker_x[min(self._current_frame(), len(x) - 1)])
            self._marker = axes.axvline(at, color="#d55e00", lw=1.4, zorder=5)
        self.log_figure.tight_layout()
        self.log_canvas.draw_idle()
        self._last = (np.asarray(x, float), y, (against or "step", name))

    # ----------------------------------------------------------------- output
    def save_csv(self) -> None:
        last = getattr(self, "_last", None)
        if last is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save the numbers", "plot.csv",
                                              "CSV file (*.csv)")  # fmt: skip
        if path:
            self.write_csv(path)

    def write_csv(self, path) -> str:
        """Write the plotted numbers as two columns. Returns the path."""
        first, second, names = self._last
        lines = [f"{names[0]},{names[1]}"]
        lines += [f"{a:.8g},{b:.8g}" for a, b in zip(first, second, strict=True)]
        Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
        if self.main is not None:
            self.main.statusBar().showMessage(f"Saved {Path(path).name}", 4000)
        return str(path)
