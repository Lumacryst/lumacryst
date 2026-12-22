"""Work Function window (F05, D17): planar and macroscopic averages of volumetric data,
and for a slab's electrostatic potential the vacuum level(s) and work function."""

from __future__ import annotations

from pathlib import Path

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from lumacryst.analysis.potential import (
    PlanarAverage,
    WorkFunction,
    layer_spacing,
    macroscopic_average,
    planar_average,
    vacuum_gap,
    work_function,
)
from lumacryst.core.data import DataCollection
from lumacryst.gui import theme
from lumacryst.gui.plot_toolbar import PlotToolbar
from lumacryst.io.volumetric import fermi_level_near
from lumacryst.visual import potential as plots

FIGURE_FILTER = "PNG image (*.png);;PDF (*.pdf);;SVG (*.svg)"


class PotentialWindow(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent, Qt.WindowType.Window)
        self.setWindowTitle("Planar Average and Work Function")
        self.resize(1000, 620)
        self.data: DataCollection | None = None
        self.avg: PlanarAverage | None = None
        self.macro = None
        self.wf: WorkFunction | None = None
        self.cd = None
        self._syncing = False
        self._found_fermi = None

        self.channel = QComboBox()
        self.axis = QComboBox()
        for k, name in enumerate("abc"):
            self.axis.addItem(f"along {name} (planes ∥ the other two)", k)
        self.window_ = _spin(0.0, 20.0, " Å", "off")
        self.window_.setToolTip("Macroscopic average: box as wide as the period of the bulk "
                                "layers (default: the commonest layer spacing)")  # fmt: skip
        self.window2 = _spin(0.0, 20.0, " Å", "off")
        self.window2.setToolTip("Second box, for interfaces of two materials with different "
                                "layer spacings")  # fmt: skip
        self.displacement = QCheckBox("Charge displacement Δq(z) (for density differences)")
        self.displacement.setToolTip("Integral of the planar-integrated density up to each "
                                     "plane: the charge moved across it")  # fmt: skip
        self.displacement.toggled.connect(self.recompute)
        self.auto_fermi = QCheckBox("from the run")
        self.auto_fermi.setChecked(True)
        self.fermi = _spin(-50.0, 50.0, " eV", "unknown", decimals=4)
        self.fermi_source = QLabel()
        self.fermi_source.setStyleSheet(theme.style("muted"))
        fermi = QHBoxLayout()
        fermi.addWidget(self.fermi)
        fermi.addWidget(self.auto_fermi)

        form = QFormLayout()
        form.addRow("Data", self.channel)
        form.addRow("Average", self.axis)
        form.addRow("", self.displacement)
        form.addRow("Macroscopic window", self.window_)
        form.addRow("Second window", self.window2)
        form.addRow("Fermi level", fermi)
        form.addRow("", self.fermi_source)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        self.summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        save_fig = QPushButton("Save Figure…")
        save_fig.clicked.connect(self.figure_dialog)
        save_csv = QPushButton("Export Data…")
        save_csv.clicked.connect(self.csv_dialog)
        left = QVBoxLayout()
        left.addLayout(form)
        left.addWidget(self.summary)
        left.addStretch(1)
        buttons = QHBoxLayout()
        buttons.addWidget(save_fig)
        buttons.addWidget(save_csv)
        left.addLayout(buttons)

        self.figure = Figure(figsize=(6, 4), dpi=100, layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.toolbar = PlotToolbar(self.canvas, self)
        right = QVBoxLayout()
        right.addWidget(self.toolbar)
        right.addWidget(self.canvas, 1)
        layout = QHBoxLayout(self)
        panel = QWidget()
        panel.setLayout(left)
        panel.setFixedWidth(340)
        layout.addWidget(panel)
        layout.addLayout(right, 1)

        for box in (self.channel, self.axis):
            box.currentIndexChanged.connect(self._axis_changed)
        for spin in (self.window_, self.window2, self.fermi):
            spin.valueChanged.connect(self.recompute)
        self.auto_fermi.toggled.connect(self._fermi_mode)

    # ------------------------------------------------------------------ data
    def set_data(self, data: DataCollection | None) -> None:
        self.data = data
        grid = data.volumetric if data is not None else None
        self._syncing = True
        try:
            self.channel.clear()
            if grid is not None:
                for name in grid.names:
                    self.channel.addItem(name, name)
                self.axis.setCurrentIndex(self._default_axis())
            found = fermi_level_near(data.source) if data is not None and data.source else None
            self._found_fermi = found
            if found is not None:
                self.fermi.setValue(found[0])
                self.fermi_source.setText(f"E_F from {found[1]}")
            else:
                self.fermi.setValue(self.fermi.minimum())  # "unknown"
                self.fermi_source.setText("No OUTCAR or vasprun.xml next to the file: "
                                          "enter E_F by hand")  # fmt: skip
            self.auto_fermi.setChecked(found is not None)
            self.auto_fermi.setEnabled(found is not None)
            self.fermi.setEnabled(found is None)
            self._set_window()
        finally:
            self._syncing = False
        self.recompute()

    def _default_axis(self) -> int:
        """The axis with the widest vacuum (a slab's normal), else c."""
        s = self.data.structure
        best, width = 2, 0.0
        for axis in range(3):
            gap = vacuum_gap(s, axis) if s is not None and s.has_cell else None
            if gap and gap[1] - gap[0] > width:
                best, width = axis, gap[1] - gap[0]
        return best

    def _set_window(self) -> None:
        s = self.data.structure if self.data is not None else None
        lam = layer_spacing(s, self.axis.currentData()) if s is not None and len(s) else None
        self.window_.setValue(lam or 0.0)

    def _axis_changed(self) -> None:
        if self._syncing:
            return
        self._syncing = True
        try:
            self._set_window()
        finally:
            self._syncing = False
        self.recompute()

    def _fermi_mode(self, auto: bool) -> None:
        self.fermi.setEnabled(not auto)
        if auto and self._found_fermi is not None:
            self.fermi.setValue(self._found_fermi[0])
        self.recompute()

    # ------------------------------------------------------------------ compute
    def recompute(self) -> None:
        if self._syncing or self.data is None or self.data.volumetric is None:
            return
        grid = self.data.volumetric
        self.figure.clear()
        ax = self.figure.add_subplot()
        try:
            self.avg = planar_average(grid, self.channel.currentData(), self.axis.currentData())
        except ValueError as e:
            self.avg = self.macro = self.wf = None
            self.summary.setText(str(e))
            self.canvas.draw_idle()
            return
        self.displacement.setEnabled(grid.kind == "charge")
        if grid.kind == "charge" and self.displacement.isChecked():
            from lumacryst.analysis.difference import charge_displacement

            self.cd = charge_displacement(grid, self.channel.currentData(), self.axis.currentData())
            self.macro = self.wf = None
            total = float(self.cd.dq[-1])
            self.summary.setText(f"Charge displacement along {'abc'[self.cd.axis]}; "
                                 f"net charge {total:+.4f} e")  # fmt: skip
            plots.draw_displacement(ax, self.cd)
            self.canvas.draw_idle()
            return
        self.cd = None
        w1, w2 = self.window_.value(), self.window2.value()
        self.macro = macroscopic_average(self.avg, w1, w2 or None) if w1 > 0 else None
        self.wf = None
        lines = []
        if grid.kind == "potential":
            known = self.fermi.value() > self.fermi.minimum()
            efermi = self.fermi.value() if known else None
            try:
                self.wf = work_function(self.avg, self.data.structure, efermi)
                lines.append(self.wf.text)
            except ValueError as e:
                lines.append(str(e))
        if self.macro is not None:
            both = f" and {w2:.3f} Å" if w2 else ""
            lines.append(f"Macroscopic average over {w1:.3f} Å{both}")
        self.summary.setText("\n".join(lines))
        plots.draw(ax, self.avg, self.macro, self.wf)
        self.canvas.draw_idle()

    # ------------------------------------------------------------------ export
    def figure_dialog(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Save Figure", "potential.png", FIGURE_FILTER)
        if path:
            self.export_figure(path)

    def export_figure(self, path, dpi: int = 300) -> Path:
        self.figure.savefig(path, dpi=dpi, bbox_inches="tight")
        return Path(path)

    def csv_dialog(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Export Data", "planar_average.csv",
                                              "CSV (*.csv)")  # fmt: skip
        if path:
            self.export_csv(path)

    def export_csv(self, path) -> Path | None:
        if self.cd is not None:
            path = Path(path)
            rows = "\n".join(f"{z:.5f},{q:.6f}" for z, q in zip(self.cd.z, self.cd.dq, strict=True))
            path.write_text("z (Å),Δq (e)\n" + rows + "\n", encoding="utf-8")
            return path
        return None if self.avg is None else plots.export_csv(self.avg, self.macro, path)


def _spin(lo, hi, suffix, special, decimals=3) -> QDoubleSpinBox:
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(decimals)
    s.setSingleStep(0.1)
    s.setSuffix(suffix)
    if special:
        s.setSpecialValueText(special)
    return s
