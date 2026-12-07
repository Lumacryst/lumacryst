"""Trajectory playback (M01) and the RDF (M02) and MSD (M03) windows."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPlainTextEdit,
    QPushButton,
    QSlider,
    QSpinBox,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from lumacryst.analysis.md import DIMS, msd, rdf, unwrap
from lumacryst.core.data import DataCollection
from lumacryst.gui import iconset
from lumacryst.visual import md as plots

FIGURE_FILTER = "PNG image (*.png);;PDF (*.pdf);;SVG (*.svg)"


class Timeline(QWidget):
    """Frame slider with play/pause, shown under the view for trajectories."""

    frame_changed = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.play_button = QToolButton()
        self.play_button.setIcon(iconset.icon("play"))
        self.play_button.setCheckable(True)
        self.play_button.setToolTip("Play / pause")
        self.play_button.toggled.connect(self.set_playing)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.valueChanged.connect(self._moved)
        self.spin = QSpinBox()
        self.spin.valueChanged.connect(self._moved)
        self.total = QLabel()
        self.fps = QSpinBox()
        self.fps.setRange(1, 60)
        self.fps.setValue(10)
        self.fps.setSuffix(" fps")
        self.fps.valueChanged.connect(lambda v: self.timer.setInterval(int(1000 / v)))
        self.step = QSpinBox()
        self.step.setRange(1, 10000)
        self.step.setPrefix("every ")
        self.loop = QToolButton()
        self.loop.setText("Loop")
        self.loop.setCheckable(True)
        self.loop.setChecked(True)
        self.bounce = QToolButton()
        self.bounce.setText("Back && forth")
        self.bounce.setCheckable(True)
        self.bounce.setToolTip(
            "Play to the last frame and then backwards to the first, instead of "
            "jumping back to the start. Right for a reaction path."
        )
        self._direction = 1
        self.timer = QTimer(self)
        self.timer.setInterval(100)
        self.timer.timeout.connect(self.advance)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(6, 2, 6, 2)
        for w in (self.play_button, self.slider, self.spin, self.total, self.step, self.fps,
                  self.loop, self.bounce):  # fmt: skip
            lay.addWidget(w, 1 if w is self.slider else 0)

    def set_range(self, n_frames: int, frame: int = 0) -> None:
        for w in (self.slider, self.spin):
            w.blockSignals(True)
            w.setRange(0, max(0, n_frames - 1))
            w.setValue(frame)
            w.blockSignals(False)
        self.total.setText(f"/ {n_frames - 1}")
        self.setVisible(n_frames > 1)
        if n_frames <= 1:
            self.set_playing(False)

    @property
    def frame(self) -> int:
        return self.slider.value()

    def set_frame(self, k: int) -> None:
        self.slider.setValue(k)

    def _moved(self, k: int) -> None:
        for w in (self.slider, self.spin):
            if w.value() != k:
                w.blockSignals(True)
                w.setValue(k)
                w.blockSignals(False)
        self.frame_changed.emit(k)

    def set_playing(self, on: bool) -> None:
        if self.play_button.isChecked() != on:
            self.play_button.setChecked(on)
            return
        self.play_button.setIcon(iconset.icon("pause" if on else "play"))
        if on:
            self.timer.start()
        else:
            self.timer.stop()

    def advance(self) -> bool:
        """Next frame; at the end loop or stop. Returns False when it stopped."""
        last = self.slider.maximum()
        if self.bounce.isChecked() and last > 0:
            k = self.frame + self._direction * self.step.value()
            if k >= last or k <= 0:  # turn round at either end, landing on it
                k = min(max(k, 0), last)
                if k == 0 and self._direction < 0 and not self.loop.isChecked():
                    self._direction = 1
                    self.set_frame(0)
                    self.set_playing(False)  # one trip there and back
                    return False
                self._direction = -1 if k == last else 1
            self.set_frame(k)
            return True
        self._direction = 1
        k = self.frame + self.step.value()
        if k > last:
            if not self.loop.isChecked():
                self.set_playing(False)
                return False
            k = 0
        self.set_frame(k)
        return True


class _AnalysisWindow(QWidget):
    """Shared frame range, figure and export buttons."""

    title = ""

    def __init__(self, parent=None):
        super().__init__(parent, Qt.WindowType.Window)
        self.setWindowTitle(self.title)
        self.resize(1000, 600)
        self.data: DataCollection | None = None
        self.result = None
        self.first = QSpinBox()
        self.last = QSpinBox()
        self.stride = QSpinBox()
        self.stride.setRange(1, 100000)
        self.frames_note = QLabel()
        self.summary = QPlainTextEdit()
        self.summary.setReadOnly(True)
        self.summary.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self.compute_button = QPushButton("Compute")
        self.compute_button.clicked.connect(self.compute)
        save_fig = QPushButton("Save Figure…")
        save_fig.clicked.connect(self.figure_dialog)
        save_data = QPushButton("Export Data…")
        save_data.clicked.connect(self.data_dialog)
        self.exports = QHBoxLayout()
        self.exports.addWidget(save_fig)
        self.exports.addWidget(save_data)
        self.form = QFormLayout()
        frames = QHBoxLayout()
        for w in (self.first, QLabel("to"), self.last, QLabel("every"), self.stride):
            frames.addWidget(w)
        self.form.addRow("Frames", frames)
        self.figure = Figure(figsize=(6, 4.6), dpi=100, layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.figure)

    def _layout(self) -> None:
        left = QVBoxLayout()
        left.addLayout(self.form)
        left.addWidget(self.frames_note)
        left.addWidget(self.compute_button)
        left.addWidget(self.summary, 1)
        left.addLayout(self.exports)
        panel = QWidget()
        panel.setLayout(left)
        panel.setFixedWidth(380)
        right = QVBoxLayout()
        right.addWidget(NavigationToolbar2QT(self.canvas, self))
        right.addWidget(self.canvas, 1)
        lay = QHBoxLayout(self)
        lay.addWidget(panel)
        lay.addLayout(right, 1)

    def set_data(self, data: DataCollection | None) -> None:
        self.data = data
        n = self.n_frames
        for w in (self.first, self.last):
            w.setRange(0, max(0, n - 1))
        self.first.setValue(0)
        self.last.setValue(max(0, n - 1))
        self.stride.setValue(max(1, n // self.default_frames))
        if self.data is None:
            self.frames_note.setText("Open a structure.")
        elif self.data.trajectory is None:
            self.frames_note.setText("One structure (no trajectory).")
        else:
            self.frames_note.setText(f"{n} frames. The analysis uses the frames as they are in "
                                     "the file, without the editing steps.")  # fmt: skip
        self.frames_note.setWordWrap(True)

    default_frames = 200

    @property
    def n_frames(self) -> int:
        if self.data is None:
            return 0
        return len(self.data.trajectory) if self.data.trajectory is not None else 1

    def frame_range(self) -> range:
        return range(self.first.value(), self.last.value() + 1, self.stride.value())

    def reference(self):
        """ASE Atoms the groups and pairs refer to: the file's first frame for
        trajectories, else the current structure."""
        if self.data.trajectory is not None:
            return self.data.trajectory[0]
        return self.data.structure.to_ase()

    def frames(self):
        """ASE Atoms of the chosen frames (the current structure without a trajectory)."""
        if self.data.trajectory is None:
            return [self.data.structure.to_ase()]
        return [self.data.trajectory[k] for k in self.frame_range()]

    def compute(self) -> bool:
        if self.data is None or self.data.structure is None:
            return False
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            self.result = self._compute()
        except Exception as e:  # numerical or input problems: show them, keep the window
            self.result = None
            self.summary.setPlainText(str(e))
        finally:
            QApplication.restoreOverrideCursor()
        self.redraw()
        return self.result is not None

    def redraw(self) -> None:
        self.figure.clear()
        if self.result is not None:
            self._draw()
        self.canvas.draw_idle()

    def figure_dialog(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Save Figure", f"{self.stem}.png",
                                              FIGURE_FILTER)  # fmt: skip
        if path:
            self.export_figure(path)

    def export_figure(self, path, dpi: int = 300) -> Path:
        self.figure.savefig(path, dpi=dpi, bbox_inches="tight")
        return Path(path)

    def data_dialog(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Export Data", f"{self.stem}.csv",
                                              "CSV (*.csv)")  # fmt: skip
        if path:
            self.export_data(path)


class RDFWindow(_AnalysisWindow):
    title = "Radial Distribution Function"
    stem = "rdf"
    default_frames = 100

    def __init__(self, parent=None):
        super().__init__(parent)
        self.rmax = QDoubleSpinBox()
        self.rmax.setRange(1.0, 50.0)
        self.rmax.setValue(8.0)
        self.rmax.setSuffix(" Å")
        self.bins = QSpinBox()
        self.bins.setRange(10, 5000)
        self.bins.setValue(200)
        self.pairs = QListWidget()
        self.pairs.setMaximumHeight(120)
        self.form.addRow("r max", self.rmax)
        self.form.addRow("Bins", self.bins)
        self.form.addRow("Pairs", self.pairs)
        self._layout()

    def set_data(self, data):
        super().set_data(data)
        self.pairs.clear()
        if data is None or data.structure is None:
            return
        symbols = self.reference().get_chemical_symbols()
        elements = sorted(set(symbols), key=symbols.index)
        for k, a in enumerate(elements):
            for b in elements[k:]:
                item = QListWidgetItem(f"{a}-{b}")
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                item.setCheckState(Qt.CheckState.Checked)
                self.pairs.addItem(item)

    def chosen_pairs(self):
        return [tuple(self.pairs.item(k).text().split("-")) for k in range(self.pairs.count())
                if self.pairs.item(k).checkState() == Qt.CheckState.Checked]  # fmt: skip

    def _compute(self):
        res = rdf(self.frames(), self.rmax.value(), self.bins.value(), self.chosen_pairs())
        lines = [f"{res.n_frames} frame(s), r max {res.rmax:g} Å", "",
                 "Pair      First peak (Å)   g(peak)   n(r) at first minimum"]  # fmt: skip
        for key in res.g:
            rp, gp, rm, nm = res.first_shell(key)
            lines.append(f"{key:<9} {rp:<16.3f} {gp:<9.3f} {nm:.2f} (r = {rm:.2f} Å)")
        self.summary.setPlainText("\n".join(lines))
        return res

    def _draw(self):
        plots.draw_rdf(self.figure, self.result)

    def export_data(self, path):
        return None if self.result is None else plots.export_rdf(self.result, path)


class MSDWindow(_AnalysisWindow):
    title = "Mean Squared Displacement"
    stem = "msd"
    default_frames = 2000

    def __init__(self, parent=None):
        super().__init__(parent)
        self.dt = QDoubleSpinBox()
        self.dt.setRange(1e-3, 1e6)
        self.dt.setDecimals(3)
        self.dt.setValue(1.0)
        self.dt.setSuffix(" fs")
        self.dt_note = QLabel()
        self.dt_note.setWordWrap(True)
        self.dims = QComboBox()
        for d in DIMS:
            self.dims.addItem(d, d)
        self.groups = QListWidget()
        self.groups.setMaximumHeight(110)
        self.fit_lo = QDoubleSpinBox()
        self.fit_hi = QDoubleSpinBox()
        for w, v in ((self.fit_lo, 10.0), (self.fit_hi, 50.0)):
            w.setRange(0.0, 100.0)
            w.setValue(v)
            w.setSuffix(" %")
        fit = QHBoxLayout()
        fit.addWidget(self.fit_lo)
        fit.addWidget(QLabel("to"))
        fit.addWidget(self.fit_hi)
        self.form.addRow("Time between frames", self.dt)
        self.form.addRow("", self.dt_note)
        self.form.addRow("Directions", self.dims)
        self.form.addRow("Atoms", self.groups)
        self.form.addRow("Fit D over lags", fit)
        self._layout()

    def set_data(self, data):
        super().set_data(data)
        self.groups.clear()
        if data is None or data.structure is None:
            return
        step = data.metadata.get("timestep_fs")
        if step:
            self.dt.setValue(step)
            self.dt_note.setText("From the file; multiply by the stride for skipped frames "
                                 "(done for you).")  # fmt: skip
        else:
            self.dt_note.setText("The file does not say: use your MD timestep × output "
                                 "interval (e.g. POTIM × NBLOCK for VASP).")  # fmt: skip
        symbols = self.reference().get_chemical_symbols()
        for name in ["all", *sorted(set(symbols), key=symbols.index)]:
            item = QListWidgetItem(name)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked)
            self.groups.addItem(item)

    def _compute(self):
        if self.data.trajectory is None:
            raise ValueError("an MSD needs a trajectory")
        rng = self.frame_range()
        pos, cells, _ = self.data.trajectory.positions(rng.start, rng.stop, rng.step)
        ref = self.reference()
        u = unwrap(pos, cells, ref.pbc)
        symbols = np.array(ref.get_chemical_symbols())
        groups = {}
        for k in range(self.groups.count()):
            item = self.groups.item(k)
            if item.checkState() != Qt.CheckState.Checked:
                continue
            name = item.text()
            groups[name] = (
                np.arange(len(symbols)) if name == "all" else np.flatnonzero(symbols == name)
            )
        if not groups:
            raise ValueError("choose at least one group of atoms")
        masses = ref.get_masses()
        res = msd(u, self.dt.value() * rng.step, groups, self.dims.currentData(), masses,
                  fit=(self.fit_lo.value() / 100, self.fit_hi.value() / 100))  # fmt: skip
        self.summary.setPlainText(res.text)
        return res

    def _draw(self):
        plots.draw_msd(self.figure, self.result)

    def export_data(self, path):
        return None if self.result is None else plots.export_msd(self.result, path)


#: How many element groups a fresh distribution draws before the user chooses.
SHOWN_GROUPS = 6


class DistributionWindow(_AnalysisWindow):
    """Bond lengths and bond angles, over a frame or a range of frames (M06)."""

    title = "Bond Distributions"
    stem = "bond_distributions"
    default_frames = 100

    def __init__(self, parent=None):
        super().__init__(parent)
        self.kind = QComboBox()
        self.kind.addItem("Bond lengths", "length")
        self.kind.addItem("Bond angles", "angle")
        self.kind.currentIndexChanged.connect(self._kind_changed)
        self.bins = QSpinBox()
        self.bins.setRange(10, 2000)
        self.bins.setValue(120)
        self.minimum = QSpinBox()
        self.minimum.setRange(1, 100000)
        self.minimum.setValue(1)
        self.minimum.setToolTip("Element groups with fewer than this many are left out.")
        self.groups = QListWidget()
        self.groups.setMaximumHeight(140)
        self.groups.itemChanged.connect(self._groups_changed)
        self.form.addRow("Measure", self.kind)
        self.form.addRow("Bins", self.bins)
        self.form.addRow("Smallest group", self.minimum)
        self.form.addRow("Show", self.groups)
        self._layout()

    def _kind_changed(self) -> None:
        self.bins.setValue(120)
        self.result = None
        self.groups.clear()
        self.summary.setPlainText("")
        self.redraw()

    def _groups_changed(self) -> None:
        if self.result is not None:
            self.redraw()

    def chosen_groups(self) -> list[str]:
        return [self.groups.item(k).text() for k in range(self.groups.count())
                if self.groups.item(k).checkState() == Qt.CheckState.Checked]  # fmt: skip

    def structures(self):
        """The frames to measure, as Structures (bonds are found again per frame)."""
        from lumacryst.core.data import Structure

        if self.data.trajectory is None:
            return [self.data.structure]
        return [Structure.from_ase(self.data.trajectory[k]) for k in self.frame_range()]

    def _compute(self):
        from lumacryst.analysis.distributions import angles, lengths

        frames = self.structures()
        one = self.data.bonds if len(frames) == 1 else None
        work = lengths if self.kind.currentData() == "length" else angles
        result = work(frames, one, bins=self.bins.value(), minimum=self.minimum.value())
        self._fill_groups(result)
        lines = [result.text(), "", f"{'Group':<14}{'Count':>7}{'Mean':>10}{'Std':>9}"
                 f"{'Min':>9}{'Max':>9}{'Peak':>9}"]  # fmt: skip
        for label, count, mean, std, low, high, peak in result.table():
            lines.append(f"{label:<14}{count:>7}{mean:>10.3f}{std:>9.3f}"
                         f"{low:>9.3f}{high:>9.3f}{peak:>9.3f}")  # fmt: skip
        self.summary.setPlainText("\n".join(lines))
        return result

    def _fill_groups(self, result) -> None:
        wanted = set(self.chosen_groups())
        self.groups.blockSignals(True)
        self.groups.clear()
        for rank, series in enumerate(sorted(result.series, key=lambda s: -s.n)):
            item = QListWidgetItem(series.label)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            on = series.label in wanted if wanted else rank < SHOWN_GROUPS
            item.setCheckState(Qt.CheckState.Checked if on else Qt.CheckState.Unchecked)
            self.groups.addItem(item)
        self.groups.blockSignals(False)

    def _draw(self):
        plots.draw_distribution(self.figure, self.result, self.chosen_groups())

    def export_data(self, path):
        return None if self.result is None else plots.export_distribution(self.result, path)
