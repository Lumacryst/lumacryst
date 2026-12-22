"""Slices window (F02): 2D sections of volumetric data through any (hkl) plane."""

from __future__ import annotations

from pathlib import Path

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from lumacryst.analysis.slices import Slice, SlicePlane, compute_slice
from lumacryst.core.data import DataCollection
from lumacryst.gui import theme
from lumacryst.gui.plot_toolbar import PlotToolbar
from lumacryst.visual import slices as slice_plots
from lumacryst.visual.slices import DIVERGING, SEQUENTIAL, SliceStyle

FIGURE_FILTER = "PDF (*.pdf);;PNG image (*.png);;SVG drawing (*.svg)"
#: Picture sizes offered, as multiples of the plot's size on screen.
SCALES = (1, 2, 4)
STEPS = 1000


class SlicesWindow(QWidget):
    plane_changed = Signal()  # the main window redraws the plane in the 3D view

    def __init__(self, parent=None):
        super().__init__(parent, Qt.WindowType.Window)
        self.setWindowTitle("Slices")
        self.resize(1100, 700)
        self.data: DataCollection | None = None
        self.slice: Slice | None = None
        self._syncing = False
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(80)
        self._timer.timeout.connect(self.recompute)

        self.channel = QComboBox()
        self.h, self.k, self.l = (QSpinBox() for _ in range(3))
        for box, value in ((self.h, 0), (self.k, 0), (self.l, 1)):
            box.setRange(-9, 9)
            box.setValue(value)
        hkl = QHBoxLayout()
        for name, box in (("h", self.h), ("k", self.k), ("l", self.l)):
            hkl.addWidget(QLabel(name))
            hkl.addWidget(box)
        self.position_slider = QSlider(Qt.Orientation.Horizontal)
        self.position_slider.setRange(0, STEPS - 1)
        self.position = QDoubleSpinBox()
        self.position.setRange(0.0, 0.999)
        self.position.setDecimals(3)
        self.position.setSingleStep(0.01)
        self.position.setSuffix(" d")
        self.distance = QLabel("")
        pos = QVBoxLayout()
        pos.addWidget(self.position_slider)
        row = QHBoxLayout()
        row.addWidget(self.position)
        row.addWidget(self.distance, 1)
        pos.addLayout(row)
        self.repeat_u, self.repeat_v = QSpinBox(), QSpinBox()
        rep = QHBoxLayout()
        for box in (self.repeat_u, self.repeat_v):
            box.setRange(1, 6)
            rep.addWidget(box)
        rep.addWidget(QLabel("2D cells"))
        self.colormap = QComboBox()
        self.colormap.addItem("Auto", "auto")
        for name in (*SEQUENTIAL, *DIVERGING):
            self.colormap.addItem(name, name)
        self.log_scale = QCheckBox("Logarithmic colour scale")
        self.auto_range = QCheckBox("Automatic range")
        self.auto_range.setChecked(True)
        self.vmin, self.vmax = QDoubleSpinBox(), QDoubleSpinBox()
        rng = QHBoxLayout()
        for box in (self.vmin, self.vmax):
            box.setRange(-1e9, 1e9)
            box.setDecimals(5)
            box.setEnabled(False)
            rng.addWidget(box)
        self.contours = QSpinBox()
        self.contours.setRange(0, 40)
        self.show_atoms = QCheckBox("Atoms within")
        self.show_atoms.setChecked(True)
        self.tolerance = QDoubleSpinBox()
        self.tolerance.setRange(0.05, 5.0)
        self.tolerance.setValue(0.5)
        self.tolerance.setSuffix(" Å of the plane")
        atoms = QHBoxLayout()
        atoms.addWidget(self.show_atoms)
        atoms.addWidget(self.tolerance)
        self.label_size = QDoubleSpinBox()
        self.label_size.setRange(4.0, 30.0)
        self.label_size.setSingleStep(1.0)
        self.label_size.setDecimals(1)
        self.label_size.setValue(6.5)
        self.label_size.setSuffix(" pt")
        self.label_size.setToolTip("Size of the element symbols on the atoms in the plane")
        self.through_button = QPushButton("Through Selected Atoms")
        self.through_button.setToolTip(
            "Set the plane to the lattice plane that best passes through the atoms "
            "selected in the view (three or more)"
        )
        self.through_note = QLabel("")
        self.through_note.setWordWrap(True)
        self.show_cell = QCheckBox("2D cell outline")
        self.show_cell.setChecked(True)
        self.show_in_3d = QCheckBox("Show the plane in the 3D view")
        self.show_in_3d.setChecked(True)

        form = QFormLayout()
        form.addRow("Data", self.channel)
        form.addRow("Plane (hkl)", hkl)
        form.addRow("", self.through_button)
        form.addRow("", self.through_note)
        form.addRow("Position", pos)
        form.addRow("Repeat", rep)
        form.addRow("Colours", self.colormap)
        form.addRow("", self.log_scale)
        form.addRow("", self.auto_range)
        form.addRow("Range", rng)
        form.addRow("Contour lines", self.contours)
        form.addRow("", atoms)
        form.addRow("Atom labels", self.label_size)
        form.addRow("", self.show_cell)
        form.addRow("", self.show_in_3d)
        self.info = QLabel("")
        self.info.setWordWrap(True)
        self.resolution = QComboBox()
        for factor in SCALES:
            self.resolution.addItem(f"{factor}×", factor)
        self.resolution.setCurrentIndex(len(SCALES) - 1)
        self.resolution.setToolTip(
            "The size of a PNG, as a multiple of the plot on the screen. In a PDF or SVG "
            "the lines and text are drawn at any size; this sets the detail of the map."
        )
        self.export_button = QPushButton("Export Figure…")
        self.csv_button = QPushButton("Export Data (CSV)…")
        left = QVBoxLayout()
        left.addLayout(form)
        left.addWidget(self.info)
        resolution = QHBoxLayout()
        resolution.addWidget(QLabel("Resolution"))
        resolution.addWidget(self.resolution, 1)
        left.addLayout(resolution)
        left.addWidget(self.export_button)
        left.addWidget(self.csv_button)
        left.addStretch(1)
        left_widget = QWidget()
        left_widget.setLayout(left)
        left_widget.setFixedWidth(360)

        self.figure = Figure(figsize=(6, 5), dpi=100, layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.toolbar = PlotToolbar(self.canvas, self)
        self.message = QLabel("")
        right = QVBoxLayout()
        right.addWidget(self.toolbar)
        right.addWidget(self.canvas, 1)
        right.addWidget(self.message)
        outer = QHBoxLayout(self)
        outer.addWidget(left_widget)
        outer.addLayout(right, 1)

        for box in (self.channel, self.colormap):
            box.currentIndexChanged.connect(self._changed)
        for box in (self.h, self.k, self.l, self.repeat_u, self.repeat_v, self.contours):
            box.valueChanged.connect(self._changed)
        for box in (self.vmin, self.vmax, self.tolerance):
            box.valueChanged.connect(self._changed)
        for box in (self.log_scale, self.show_atoms, self.show_cell, self.show_in_3d):
            box.toggled.connect(self._changed)
        self.auto_range.toggled.connect(self._auto_range_toggled)
        self.position_slider.valueChanged.connect(self._slider_moved)
        self.position.valueChanged.connect(self._position_typed)
        self.label_size.valueChanged.connect(self._changed)
        self.through_button.clicked.connect(lambda: self.through_selection())
        self.export_button.clicked.connect(self.export_dialog)
        self.canvas.mpl_connect("resize_event", lambda _event: self._name_resolutions())
        self._name_resolutions()
        self.csv_button.clicked.connect(self.csv_dialog)

    # ------------------------------------------------------------------ state
    def set_data(self, data: DataCollection) -> None:
        self.data = data
        grid = data.volumetric
        self._syncing = True
        try:
            current = self.channel.currentData()
            self.channel.clear()
            for name in grid.names:
                unit = grid.units.get(name, "")
                self.channel.addItem(f"{name} ({unit})" if unit else name, name)
            if current and self.channel.findData(current) >= 0:
                self.channel.setCurrentIndex(self.channel.findData(current))
        finally:
            self._syncing = False
        self.recompute()

    def plane(self) -> SlicePlane:
        return SlicePlane((self.h.value(), self.k.value(), self.l.value()), self.position.value())

    def repeat(self) -> tuple[int, int]:
        return (self.repeat_u.value(), self.repeat_v.value())

    def style(self) -> SliceStyle:
        auto = self.auto_range.isChecked()
        return SliceStyle(
            colormap=self.colormap.currentData() or "auto",
            log_scale=self.log_scale.isChecked(),
            vmin=None if auto else self.vmin.value(),
            vmax=None if auto else self.vmax.value(),
            contours=self.contours.value(),
            show_atoms=self.show_atoms.isChecked(),
            atom_tolerance=self.tolerance.value(),
            show_cell=self.show_cell.isChecked(),
            repeat=self.repeat(),
            label_size=self.label_size.value(),
        )

    def selected_atoms(self) -> list[int]:
        """The atoms selected in the main window this one belongs to."""
        return sorted(getattr(self.parent(), "selection", ()) or ())

    def through_selection(self, indices=None) -> bool:
        """Set (h k l) and the position to the plane through the selected atoms."""
        from lumacryst.analysis.slices import plane_through

        data = self.data
        if data is None or data.structure is None:
            return False
        chosen = self.selected_atoms() if indices is None else list(indices)
        try:
            found = plane_through(data.structure, chosen)
        except ValueError as e:
            self.through_note.setText(theme.span(str(e).capitalize() + ".", "error"))
            return False
        boxes = (self.h, self.k, self.l, self.position)
        for box in boxes:
            box.blockSignals(True)
        for box, value in zip((self.h, self.k, self.l), found.plane.hkl, strict=True):
            box.setValue(int(value))
        self.position.setValue(min(float(found.plane.position), 0.999))
        for box in boxes:
            box.blockSignals(False)
        self._position_typed(self.position.value())
        self.through_note.setText(theme.span(found.text))
        return True

    def plane_for_3d(self):
        """(plane, repeat) to draw in the viewport, or None."""
        if self.isVisible() and self.show_in_3d.isChecked() and self.slice is not None:
            return self.plane(), self.repeat()
        return None

    # ------------------------------------------------------------------ handlers
    def _changed(self, *_args) -> None:
        if not self._syncing:
            self._timer.start()

    def _auto_range_toggled(self, on: bool) -> None:
        self.vmin.setEnabled(not on)
        self.vmax.setEnabled(not on)
        if not on and self.slice is not None:
            lo, hi, _ = slice_plots.color_range(self.slice.values, SliceStyle())
            self._syncing = True
            self.vmin.setValue(lo)
            self.vmax.setValue(hi)
            self._syncing = False
        self._changed()

    def _slider_moved(self, value: int) -> None:
        if self._syncing:
            return
        self._syncing = True
        self.position.setValue(value / STEPS)
        self._syncing = False
        self._changed()

    def _position_typed(self, value: float) -> None:
        if self._syncing:
            return
        self._syncing = True
        self.position_slider.setValue(round(value * STEPS))
        self._syncing = False
        self._changed()

    def recompute(self) -> None:
        if self.data is None or self.data.volumetric is None:
            return
        if self.plane().hkl == (0, 0, 0):
            self.message.setText("(0 0 0) is not a plane.")
            return
        try:
            self.slice = compute_slice(self.data.volumetric, self.channel.currentData(),
                                       self.plane(), repeat=self.repeat())  # fmt: skip
        except ValueError as e:
            self.message.setText(str(e))
            return
        self.message.setText("")
        d = self.slice.d_spacing
        self.distance.setText(f"= {self.position.value() * d:.3f} Å   (d = {d:.4f} Å)")
        v = self.slice.values
        unit = self.slice.unit
        self.info.setText(f"Slice: {v.shape[1]} × {v.shape[0]} points, values "
                          f"{v.min():.4g} … {v.max():.4g} {unit}".rstrip())  # fmt: skip
        slice_plots.draw(self.figure, self.slice, self.data.structure, self.style())
        self.canvas.draw_idle()
        self.plane_changed.emit()

    def hideEvent(self, event) -> None:
        super().hideEvent(event)
        self.plane_changed.emit()  # take the plane out of the 3D view

    # ------------------------------------------------------------------ export
    def picture_size(self, factor: int) -> tuple[int, int]:
        """Pixels of a picture ``factor`` times the plot on screen."""
        return (round(self.canvas.width() * factor), round(self.canvas.height() * factor))

    def _name_resolutions(self) -> None:
        for k, factor in enumerate(SCALES):
            w, h = self.picture_size(factor)
            self.resolution.setItemText(k, f"{factor}× ({w} × {h} px)")

    def export_dialog(self) -> None:
        from lumacryst.io.images import suffix_for_filter

        path, chosen = QFileDialog.getSaveFileName(self, "Export Figure", "slice.pdf",
                                                   FIGURE_FILTER)  # fmt: skip
        if path:
            self.export_figure(suffix_for_filter(path, chosen, FIGURE_FILTER))

    def export_figure(self, path, dpi: float | None = None) -> Path:
        """Save the plot; ``dpi`` defaults to the chosen resolution."""
        if dpi is None:
            factor = self.resolution.currentData() or SCALES[-1]
            dpi = factor * self.canvas.width() / max(self.figure.get_size_inches()[0], 1e-6)
        self.figure.savefig(path, dpi=dpi)
        return Path(path)

    def csv_dialog(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Export Data", "slice.csv", "CSV (*.csv)")
        if path:
            self.export_csv(path)

    def export_csv(self, path) -> Path:
        slice_plots.export_csv(self.slice, path)
        return Path(path)
