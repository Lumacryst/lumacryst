"""Windows for Berry curvature and spin texture (J09)."""

from __future__ import annotations

import numpy as np
from PySide6.QtWidgets import QComboBox, QFileDialog, QLabel, QSpinBox

from lumacryst.gui.dft_post_windows import _FigureWindow, _spin

PLANES = (("third axis (the a*–b* plane)", 2), ("first axis (b*–c*)", 0),
          ("second axis (c*–a*)", 1))  # fmt: skip
ORDERS = (("all up, then all down", "blocks"), ("up and down alternating", "interleaved"))


def _count(value: int, low: int, high: int) -> QSpinBox:
    box = QSpinBox()
    box.setRange(low, high)
    box.setValue(value)
    return box


class _ModelWindow(_FigureWindow):
    """Shared: a Wannier90 model read from a file, and the open structure's cell."""

    def __init__(self, main=None):
        super().__init__(main)
        self.model = None
        self.lattice = None
        self.file = QLabel("No file yet")
        self.file.setWordWrap(True)
        self.form.addRow("File", self.file)

    def set_data(self, data) -> None:
        s = getattr(data, "structure", None) if data is not None else None
        self.lattice = np.asarray(s.cell, float) if s is not None and s.has_cell else None

    def compute(self):
        path, _ = QFileDialog.getOpenFileName(self, self.button.rstrip("…"), "", self.filter)
        return self.open(path) if path else None

    def _redraw(self, *_):
        if self.model is not None or getattr(self, "procar", None) is not None:
            _FigureWindow.compute(self)


class BerryWindow(_ModelWindow):
    title = "Berry Curvature"
    button = "Open a Wannier90 hr File…"
    filter = "Wannier90 Hamiltonian (*_hr.dat *.dat);;All files (*)"
    note = (
        "From seedname_hr.dat, written by Wannier90 with write_hr = true. The "
        "curvature of the filled bands is drawn over a plane of the zone; its integral "
        "over the plane is 2π times the Chern number. With a structure open, the "
        "curvature is in Å² and the anomalous Hall conductivity is estimated. The "
        "positions of the Wannier centres are not used: the Chern number and the "
        "conductivity do not depend on them, the curvature at a single point does."
    )

    def __init__(self, main=None):
        super().__init__(main)
        self.occupied = _count(1, 1, 9999)
        self.mesh = _count(60, 8, 400)
        self.plane = QComboBox()
        for label, key in PLANES:
            self.plane.addItem(label, key)
        self.level = _spin(-0.5, 0.5, 0.0, 0.05, "", 3)
        self.form.addRow("Filled bands", self.occupied)
        self.form.addRow("k-points each way", self.mesh)
        self.form.addRow("Plane normal to the", self.plane)
        self.form.addRow("At (reduced coordinate)", self.level)
        for w in (self.occupied, self.mesh):
            w.valueChanged.connect(self._redraw)
        self.level.valueChanged.connect(self._redraw)
        self.plane.currentIndexChanged.connect(self._redraw)

    def open(self, path):
        from lumacryst.analysis import berry

        try:
            self.model = berry.read_hr(path)
        except berry.BerryError as e:
            self.model = None
            self.summary.setPlainText(str(e))
            return None
        self.file.setText(f"{self.model.name}: {self.model.size} Wannier functions, "
                          f"{len(self.model.vectors)} lattice vectors")  # fmt: skip
        self.occupied.setMaximum(self.model.size)
        self.occupied.setValue(max(1, self.model.size // 2))
        return _FigureWindow.compute(self)

    def _compute(self):
        from lumacryst.analysis import berry

        if self.model is None:
            raise ValueError("Open a Wannier90 hr file first.")
        return berry.curvature_map(self.model, self.occupied.value(), self.mesh.value(),
                                   self.plane.currentData(), self.level.value(),
                                   self.lattice)  # fmt: skip

    def _draw(self) -> None:
        r = self.result
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        first, second = [i for i in range(3) if i != r.normal]
        x, y = r.k[:, :, first], r.k[:, :, second]
        top = float(np.abs(r.curvature).max()) or 1.0
        image = ax.pcolormesh(x, y, r.curvature, cmap="RdBu_r", vmin=-top, vmax=top,
                              shading="nearest")  # fmt: skip
        self.figure.colorbar(image, ax=ax, label=f"Berry curvature {r.unit}")
        ax.set_xlabel(f"k{first + 1} (reduced)")
        ax.set_ylabel(f"k{second + 1} (reduced)")
        ax.set_aspect("equal")
        if r.chern is not None:
            ax.set_title(f"Chern number {r.chern:+.0f}")


class SpinTextureWindow(_ModelWindow):
    title = "Spin Texture"
    button = "Open a PROCAR or hr File…"
    filter = "PROCAR or Wannier90 Hamiltonian (PROCAR* *_hr.dat *.dat);;All files (*)"
    note = ("From the PROCAR of a VASP run with LSORBIT = .TRUE. and LORBIT = 11 (k-points "
            "on a plane of the zone give a map, on a path give curves), or from a "
            "Wannier90 model with spinors, sampled on a plane. Arrows are the spin in the "
            "plane; the colour is the component out of it. In a PROCAR the spin is what "
            "lies inside the atoms' spheres, so it is shorter than 1.")  # fmt: skip

    def __init__(self, main=None):
        super().__init__(main)
        self.procar = None
        self.band = _count(1, 1, 99999)
        self.mesh = _count(21, 5, 121)
        self.order = QComboBox()
        for label, key in ORDERS:
            self.order.addItem(label, key)
        self.form.addRow("Band", self.band)
        self.form.addRow("k-points each way (model)", self.mesh)
        self.form.addRow("Spinors in the model", self.order)
        self.band.valueChanged.connect(self._redraw)
        self.mesh.valueChanged.connect(self._redraw)
        self.order.currentIndexChanged.connect(self._redraw)

    def open(self, path):
        from pathlib import Path

        from lumacryst.analysis import berry

        self.model = self.procar = None
        name = Path(path).name
        try:
            if name.upper().startswith("PROCAR"):
                self.procar = berry.read_procar_spin(path)
                bands = self.procar.energies.shape[1]
                self.file.setText(f"{name}: {len(self.procar.kpoints)} k-points, {bands} bands")
                self.band.setMaximum(bands)
                self.band.setValue(max(1, self.procar.highest_filled()))
            else:
                self.model = berry.read_hr(path)
                self.file.setText(f"{name}: {self.model.size} Wannier functions")
                self.band.setMaximum(self.model.size)
                self.band.setValue(max(1, self.model.size // 2))
        except berry.BerryError as e:
            self.summary.setPlainText(str(e))
            return None
        return _FigureWindow.compute(self)

    def _compute(self):
        from lumacryst.analysis import berry

        if self.procar is not None:
            return self.procar.texture(self.band.value())
        if self.model is None:
            raise ValueError("Open a PROCAR or a Wannier90 hr file first.")
        k = berry.plane_mesh(self.mesh.value(), 2, 0.0) - np.array([0.5, 0.5, 0.0])
        return berry.model_texture(self.model, self.band.value(), k,
                                   self.order.currentData())  # fmt: skip

    def _draw(self) -> None:
        from lumacryst.analysis import berry

        r = self.result
        self.figure.clear()
        normal = berry.plane_of(r.k)
        if normal is None:  # a path: the three components along it
            ax = self.figure.add_subplot(111)
            step = np.linalg.norm(np.diff(r.k, axis=0), axis=1)
            x = np.concatenate([[0.0], np.cumsum(step)])
            for name, column in zip("xyz", r.spin.T, strict=True):
                ax.plot(x, column, label=f"s{name}", lw=1.5)
            ax.axhline(0, color="0.6", lw=0.8)
            ax.set_xlabel("Along the path (reduced units)")
            ax.set_ylabel("Spin")
            ax.legend(frameon=False)
            return
        ax = self.figure.add_subplot(111)
        first, second = [i for i in range(3) if i != normal]
        out = r.spin[:, normal]
        top = float(np.abs(out).max()) or 1.0
        arrows = ax.quiver(r.k[:, first], r.k[:, second], r.spin[:, first], r.spin[:, second],
                           out, cmap="coolwarm", clim=(-top, top), pivot="mid")  # fmt: skip
        self.figure.colorbar(arrows, ax=ax, label="Spin out of the plane")
        ax.set_xlabel(f"k{first + 1} (reduced)")
        ax.set_ylabel(f"k{second + 1} (reduced)")
        ax.set_aspect("equal")
        ax.set_title(f"Band {r.band}")
