"""Unfold Bands window (J05): an effective band structure from a supercell WAVECAR."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from lumacryst.analysis import unfolding as uf
from lumacryst.gui import theme


class UnfoldWindow(QWidget):
    def __init__(self, main=None):
        super().__init__(main, Qt.WindowType.Window)
        self.main = main
        self.setWindowTitle("Unfold Bands")
        self.resize(980, 620)
        self.structure = None
        self.result = None
        self.points = None

        grid = QGridLayout()
        self.matrix = []
        for i in range(3):
            row = []
            for j in range(3):
                s = QSpinBox()
                s.setRange(-20, 20)
                s.setValue(1 if i == j else 0)
                grid.addWidget(s, i, j)
                row.append(s)
            self.matrix.append(row)
        matrix_widget = QWidget()
        matrix_widget.setLayout(grid)
        self.per_segment = QSpinBox()
        self.per_segment.setRange(5, 200)
        self.per_segment.setValue(30)
        self.sigma = QDoubleSpinBox()
        self.sigma.setRange(0.005, 1.0)
        self.sigma.setDecimals(3)
        self.sigma.setValue(0.05)
        self.sigma.setSuffix(" eV")
        self.window_lo = QDoubleSpinBox()
        self.window_hi = QDoubleSpinBox()
        for box, v in ((self.window_lo, -4.0), (self.window_hi, 4.0)):
            box.setRange(-30, 30)
            box.setValue(v)
            box.setSuffix(" eV")
        form = QFormLayout()
        form.addRow("Supercell matrix M", matrix_widget)
        form.addRow("Points per segment", self.per_segment)
        form.addRow("Broadening", self.sigma)
        form.addRow("From E − E_F", self.window_lo)
        form.addRow("To E − E_F", self.window_hi)
        write = QPushButton("Write KPOINTS…")
        write.clicked.connect(lambda: self.write_kpoints())
        read = QPushButton("Read WAVECAR…")
        read.clicked.connect(lambda: self.read_wavecar())
        export = QPushButton("Export Figure…")
        export.clicked.connect(self.export)
        self.summary = QLabel("")
        self.summary.setWordWrap(True)
        note = QLabel(
            theme.span(
                "A_super = M A_prim. Write the K-points the primitive path folds onto, run a "
                "non-self-consistent calculation there (ICHARG = 11, LWAVE = .TRUE., vasp_std), "
                "then read the WAVECAR. Weights after Popescu and Zunger."
            )
        )
        note.setWordWrap(True)
        left = QVBoxLayout()
        left.addLayout(form)
        left.addWidget(write)
        left.addWidget(read)
        left.addWidget(self.summary, 1)
        left.addWidget(note)
        left.addWidget(export)
        left_widget = QWidget()
        left_widget.setLayout(left)
        left_widget.setFixedWidth(320)
        self.figure = Figure(figsize=(6, 5), dpi=100)
        self.canvas = FigureCanvasQTAgg(self.figure)
        lay = QHBoxLayout(self)
        lay.addWidget(left_widget)
        lay.addWidget(self.canvas, 1)

    def set_data(self, data) -> None:
        self.structure = data.structure if data is not None else None
        self.result = None
        if self.structure is None or not self.structure.has_cell:
            return
        try:
            lattice, _pos, _num = uf.guess_primitive(self.structure)
            m = uf.supercell_matrix(self.structure.cell, lattice)
        except uf.UnfoldError:
            m = np.eye(3, dtype=int)
        self.set_matrix(m)

    def set_matrix(self, m) -> None:
        for i in range(3):
            for j in range(3):
                self.matrix[i][j].setValue(int(m[i][j]))

    def matrix_value(self) -> np.ndarray:
        return np.array([[b.value() for b in row] for row in self.matrix], int)

    def _points(self):
        from ase import Atoms

        from lumacryst.analysis.kpath import standard_kpath
        from lumacryst.core.data import Structure

        m = self.matrix_value()
        if abs(np.linalg.det(m)) < 0.5:
            raise uf.UnfoldError("the supercell matrix is singular")
        prim_cell = np.linalg.inv(m) @ np.asarray(self.structure.cell, float)
        lattice_only = Structure.from_ase(Atoms("H", cell=prim_cell, pbc=True))
        kp = standard_kpath(lattice_only, "setyawan_curtarolo")
        return uf.path_points(kp, self.structure.cell, self.per_segment.value())

    def write_kpoints(self, folder: str | None = None):
        try:
            self.points = self._points()
        except (uf.UnfoldError, ValueError) as e:
            self.summary.setText(theme.span(str(e), "error"))
            return None
        folder = folder or QFileDialog.getExistingDirectory(self, "Folder for KPOINTS")
        if not folder:
            return None
        path = uf.kpoints_for_path(self.points, Path(folder) / "KPOINTS")
        n = len(path.read_text().splitlines()) - 3
        self.summary.setText(f"KPOINTS with {n} supercell K-points written to "
                             f"{Path(folder).name}.")  # fmt: skip
        return path

    def read_wavecar(self, path: str | None = None):
        if self.structure is None:
            return None
        path = path or QFileDialog.getOpenFileName(self, "WAVECAR of the Path")[0]
        if not path:
            return None
        try:
            self.points = self._points()
            efermi = None
            es = getattr(self.main.data, "electronic", None) if self.main else None
            if es is not None:
                efermi = es.efermi
            self.result = uf.unfold_wavecar(path, self.points, self.matrix_value(), efermi)
        except uf.UnfoldError as e:
            self.summary.setText(theme.span(str(e), "error"))
            return None
        self.draw()
        if self.main is not None:
            self.main.note_use("unfolding")
        return self.result

    def draw(self) -> None:
        r = self.result
        grid = np.linspace(self.window_lo.value(), self.window_hi.value(), 400) + r.efermi
        a = r.spectral(grid, self.sigma.value())
        f = self.figure
        f.clear()
        ax = f.add_subplot(111)
        extent = (r.distances[0], r.distances[-1], grid[0] - r.efermi, grid[-1] - r.efermi)
        ax.imshow(a.T, origin="lower", aspect="auto", extent=extent, cmap="Greys",
                  vmax=np.percentile(a, 99.5) or None)  # fmt: skip
        for x, _ in r.labels:
            ax.axvline(x, color="0.6", lw=0.6)
        ax.axhline(0, color="#c0392b", lw=0.8, ls="--")
        ax.set_xticks([x for x, _ in r.labels], [label for _, label in r.labels])
        ax.set_ylabel("E − E_F (eV)")
        self.canvas.draw_idle()
        self.summary.setText(f"{len(r.distances)} path points, "
                             f"{r.energies.shape[-1]} bands, E_F = {r.efermi:.3f} eV")  # fmt: skip

    def export(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Export Figure", "unfolded.png",
                                              "PNG (*.png);;PDF (*.pdf);;SVG (*.svg)")  # fmt: skip
        if path:
            self.figure.savefig(path, dpi=300, bbox_inches="tight")
