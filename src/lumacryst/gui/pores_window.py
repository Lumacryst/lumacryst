"""Pores and voids window (N14, N15, N16): one calculation, three ways to look at it."""

from __future__ import annotations

import numpy as np
from PySide6.QtWidgets import QComboBox, QLineEdit, QPushButton

from lumacryst.gui.background import heavy
from lumacryst.gui.dft_post_windows import _FigureWindow, _spin

VIEWS = (
    ("sizes", "Pore sizes: how much room there is"),
    ("access", "Accessible space against the size of the probe"),
    ("channels", "Channels against the size of the probe"),
)
PROBES = (
    ("Helium", 1.30),
    ("H2", 1.45),
    ("CO2", 1.65),
    ("N2", 1.82),
    ("CH4", 1.90),
    ("A point", 0.0),
)


class PoresWindow(_FigureWindow):
    title = "Pores and Voids"
    button = "Measure"
    note = (
        "Atoms are hard spheres. The largest cavity, the largest sphere that can pass "
        "through, where a probe of a chosen size fits, the directions it can travel and "
        "the surface it can touch. A quick answer inside the app; for a paper use "
        "Zeo++, which works from a Voronoi network."
    )

    def __init__(self, main=None):
        super().__init__(main)
        self.scan = None
        self.profile = None
        self.radii = QComboBox()
        self.radii.addItem("Van der Waals radii", "vdw")
        self.radii.addItem("Covalent radii", "covalent")
        self.scale = _spin(0.3, 2.0, 1.0, 0.05, " ×", 2)
        self.custom = QLineEdit("")
        self.custom.setPlaceholderText("optional, e.g.  O 1.35  Si 1.0")
        self.custom.setToolTip("Radii in Å for chosen elements, instead of the table's")
        self.probe_kind = QComboBox()
        for name, radius in PROBES:
            self.probe_kind.addItem(f"{name} ({radius:.2f} Å)" if radius else name, radius)
        self.probe_kind.addItem("Another size", -1.0)
        self.probe = _spin(0.0, 10.0, 1.30, 0.05, " Å", 2)
        self.spacing = _spin(0.08, 0.6, 0.15, 0.01, " Å", 2)
        self.view = QComboBox()
        for key, label in VIEWS:
            self.view.addItem(label, key)
        select = QPushButton("Select Cavity Atoms")
        select.setToolTip("Select the atoms that line the largest cavity")
        select.clicked.connect(lambda: self.select())
        self.buttons.addWidget(select)
        self.form.addRow("Atoms as", self.radii)
        self.form.addRow("Radii scaled by", self.scale)
        self.form.addRow("Radii of my own", self.custom)
        self.form.addRow("Probe", self.probe_kind)
        self.form.addRow("Probe radius", self.probe)
        self.form.addRow("Grid spacing", self.spacing)
        self.form.addRow("Show", self.view)
        self.probe_kind.currentIndexChanged.connect(self._pick_probe)
        self.view.currentIndexChanged.connect(lambda _i: self._redraw())

    def show_view(self, name: str) -> None:
        self.view.setCurrentIndex(max(0, self.view.findData(name)))

    def set_data(self, data) -> None:
        self.result = self.scan = self.profile = None

    def _pick_probe(self, _index: int) -> None:
        radius = self.probe_kind.currentData()
        if radius >= 0:
            self.probe.setValue(radius)

    def custom_radii(self) -> dict[str, float]:
        parts = self.custom.text().replace(",", " ").replace("=", " ").split()
        if len(parts) % 2:
            raise ValueError("Radii of your own are pairs: an element and a radius in Å.")
        out = {}
        for symbol, value in zip(parts[0::2], parts[1::2], strict=True):
            try:
                out[symbol] = float(value)
            except ValueError:
                raise ValueError(f"The radius of {symbol} is not a number: {value!r}") from None
            if out[symbol] <= 0:
                raise ValueError(f"The radius of {symbol} must be positive.")
        return out

    def _compute(self):
        from lumacryst.analysis import pores

        data = getattr(self.main, "data", None)
        if data is None or data.structure is None:
            raise ValueError("Open a structure first.")
        atoms = data.structure.to_ase()
        custom = self.custom_radii()
        common = {"radii": self.radii.currentData(), "scale": self.scale.value()}
        probe, spacing = self.probe.value(), self.spacing.value()

        def work():
            measured = pores.analyse(atoms, probe, spacing=spacing, custom=custom, **common)
            return measured, pores.scan(atoms, spacing=max(spacing, 0.2), custom=custom, **common)

        result, self.scan = heavy(self, "Pores", work, len(atoms))
        self.profile = (self.scan.diameters, self.scan.accessible + self.scan.pockets)
        return result

    def select(self) -> list[int]:
        if self.result is None and self.compute() is None:
            return []
        atoms = [int(k) for k in self.result.lining]
        self.main.set_selection(atoms)
        return atoms

    def _redraw(self) -> None:
        if self.result is not None:
            self._draw()
            self.canvas.draw_idle()

    def _draw(self) -> None:
        from lumacryst.visual.energetics import COLORS

        self.figure.clear()
        ax = self.figure.add_subplot(111)
        scan, r = self.scan, self.result
        view = self.view.currentData()
        if view == "channels":
            ax.step(scan.diameters, scan.dimensionality, where="post", color=COLORS[0], lw=2)
            ax.set_yticks([0, 1, 2, 3])
            ax.set_yticklabels(["none", "1 (tubes)", "2 (layers)", "3"])
            ax.set_ylim(-0.2, 3.3)
            ax.set_ylabel("Directions the probe can travel")
        else:
            reach = scan.accessible * 100
            if view == "sizes":
                ax.fill_between(
                    scan.diameters,
                    self.profile[1] * 100,
                    color=COLORS[5],
                    alpha=0.5,
                    label="room for a sphere of this size",
                )
            ax.plot(scan.diameters, reach, color=COLORS[0], lw=2, label="on paths through")
            if scan.pockets.max() > 5e-4:
                ax.plot(
                    scan.diameters,
                    scan.pockets * 100,
                    color=COLORS[1],
                    ls="--",
                    label="closed pockets",
                )
            ax.set_ylabel("Share of the cell where its centre fits (%)")
            ax.legend(frameon=False, fontsize=8)
        for at, text in ((r.largest_free, "passes"), (r.largest_included, "largest cavity")):
            if at > 0:
                ax.axvline(at, color="0.5", lw=0.8, ls=":")
                ax.annotate(
                    f"{text}\n{at:.2f} Å",
                    (at, ax.get_ylim()[1]),
                    fontsize=8,
                    ha="right",
                    va="top",
                    xytext=(-3, -3),
                    textcoords="offset points",
                )
        ax.axvline(2 * r.probe, color=COLORS[1], lw=1.0)
        ax.set_xlabel("Diameter of the probe (Å)")
        ax.set_xlim(0, max(float(np.max(scan.diameters)), 1e-3) * 1.02)
