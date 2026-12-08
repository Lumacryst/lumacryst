"""The Transport window. GPL-3.0-or-later."""

from __future__ import annotations

from pathlib import Path

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from lumacryst_boltztrap.transport import TransportError, compute


class TransportWindow(QWidget):
    def __init__(self, main=None):
        super().__init__(main, Qt.WindowType.Window)
        self.main = main
        self.result = None
        self.path = ""
        self.setWindowTitle("Transport")
        self.resize(1000, 640)
        self.file = QLabel("No run yet")
        self.file.setWordWrap(True)
        self.temperature = QDoubleSpinBox()
        self.temperature.setRange(1, 3000)
        self.temperature.setValue(300)
        self.temperature.setSuffix(" K")
        self.multiplier = QSpinBox()
        self.multiplier.setRange(1, 50)
        self.multiplier.setValue(5)
        self.window_ev = QDoubleSpinBox()
        self.window_ev.setRange(0.05, 10)
        self.window_ev.setSingleStep(0.1)
        self.window_ev.setValue(1.0)
        self.window_ev.setSuffix(" eV")
        form = QFormLayout()
        form.addRow("Run", self.file)
        form.addRow("Temperature", self.temperature)
        form.addRow("Interpolation ×", self.multiplier)
        form.addRow("Either side of E_F", self.window_ev)
        choose = QPushButton("Open a VASP Run…")
        choose.clicked.connect(self.open_dialog)
        again = QPushButton("Compute")
        again.clicked.connect(lambda: self.compute())
        save = QPushButton("Save Figure…")
        save.clicked.connect(self.save_dialog)
        buttons = QHBoxLayout()
        for b in (choose, again, save):
            buttons.addWidget(b)
        self.summary = QPlainTextEdit()
        self.summary.setReadOnly(True)
        note = QLabel("From a VASP run on a uniform k-mesh (vasprun.xml). Constant "
                      "relaxation time: σ and κ are given divided by τ. Interpolation and "
                      "integration by BoltzTraP2; this plugin is GPL-3.0, separate from "
                      "LumaCryst.")  # fmt: skip
        note.setWordWrap(True)
        left = QVBoxLayout()
        left.addLayout(form)
        left.addLayout(buttons)
        left.addWidget(self.summary, 1)
        left.addWidget(note)
        panel = QWidget()
        panel.setLayout(left)
        panel.setFixedWidth(400)
        self.figure = Figure(figsize=(6, 6), dpi=100, layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.figure)
        lay = QHBoxLayout(self)
        lay.addWidget(panel)
        lay.addWidget(self.canvas, 1)

    def open_dialog(self):
        folder = QFileDialog.getExistingDirectory(self, "Folder of the VASP run")
        return self.open(folder) if folder else None

    def open(self, path):
        self.path = str(path)
        self.file.setText(Path(self.path).name)
        return self.compute()

    def compute(self):
        self.result = None
        try:
            if not self.path:
                raise TransportError("Open a VASP run first.")
            self.result = compute(self.path, self.temperature.value(), self.multiplier.value(),
                                  self.window_ev.value())  # fmt: skip
        except TransportError as error:
            self.summary.setPlainText(str(error))
            self.figure.clear()
            self.canvas.draw_idle()
            return None
        self.summary.setPlainText(self.result.summary())
        self.draw()
        return self.result

    def draw(self) -> None:
        r = self.result
        self.figure.clear()
        top, middle, bottom = self.figure.subplots(3, 1, sharex=True)
        top.plot(r.mu, 1e6 * r.trace(r.seebeck), color="#0072b2", lw=1.6)
        top.axhline(0, color="0.6", lw=0.7)
        top.set_ylabel("S (µV/K)")
        middle.plot(r.mu, r.trace(r.sigma), color="#d55e00", lw=1.6)
        middle.set_ylabel("σ/τ (S m⁻¹ s⁻¹)")
        bottom.plot(r.mu, r.power_factor, color="#009e73", lw=1.6)
        bottom.set_ylabel("S²σ/τ (W m⁻¹ K⁻² s⁻¹)")
        bottom.set_xlabel("Chemical potential − E_F (eV)")
        for ax in (top, middle, bottom):
            ax.axvline(0, color="0.6", lw=0.7, ls=":")
            if r.gap is not None:
                ax.axvspan(r.gap[0], r.gap[1], color="0.92", zorder=0)
        self.canvas.draw_idle()

    def save_dialog(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save Figure", "transport.png",
                                              "Images (*.png *.pdf *.svg)")  # fmt: skip
        if path:
            self.figure.savefig(path, dpi=300)
