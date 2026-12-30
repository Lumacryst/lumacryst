"""Windows for surface electrochemistry (D25-D27) and spectra (H12-H14)."""

from __future__ import annotations

import numpy as np
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QLineEdit,
    QPushButton,
)

from lumacryst.gui.background import heavy
from lumacryst.gui.dft_post_windows import _FigureWindow, _spin
from lumacryst.gui.energetics_windows import _number, _text_box
from lumacryst.visual.energetics import COLORS

ADSORBATE_EXAMPLE = """# label  energy of slab + adsorbate (eV)  O  H  [ZPE − TS, eV]
OH    -110.652   1  1   0.35
O     -105.871   1  0   0.05
OOH   -115.123   2  1   0.40
H     -103.598   0  1   0.24
"""
MAX_FRAMES = 100


# ======================================================================== D25, D26
class _HydrogenElectrodeForm(_FigureWindow):
    """The inputs the hydrogen electrode and the surface Pourbaix diagram share."""

    def __init__(self, main=None):
        super().__init__(main)
        self.text = _text_box(ADSORBATE_EXAMPLE)
        self.slab = QLineEdit("-100.000")
        self.water = QLineEdit("-14.220")
        self.water.setToolTip("G of H2O: its energy + ZPE − TS at 0.035 bar (about E + 0.00 eV "
                              "with common settings; use Free-Energy Corrections)")  # fmt: skip
        self.hydrogen = QLineEdit("-6.800")
        self.hydrogen.setToolTip("G of H2: its energy + ZPE − TS at 1 bar")
        self.form.addRow("Adsorbates", self.text)
        self.form.addRow("Clean slab energy (eV)", self.slab)
        self.form.addRow("G of H2O (eV)", self.water)
        self.form.addRow("G of H2 (eV)", self.hydrogen)

    def electrode(self, potential: float = 0.0):
        from lumacryst.analysis import electrochemistry as ec

        return ec.hydrogen_electrode(
            ec.parse_adsorbates(self.text.toPlainText()),
            _number(self.slab, "the clean slab's energy"),
            _number(self.water, "the free energy of water"),
            _number(self.hydrogen, "the free energy of hydrogen"),
            potential,
        )


class HydrogenElectrodeWindow(_HydrogenElectrodeForm):
    title = "Hydrogen Electrode"
    button = "Calculate"
    note = ("Free energies of adsorbates formed from water, with (H⁺ + e⁻) counted as half "
            "an H2 at 0 V RHE (Nørskov 2004). With *OH, *O and *OOH the four oxygen steps "
            "and overpotentials follow; with *H, the hydrogen adsorption free energy.")  # fmt: skip

    def __init__(self, main=None):
        super().__init__(main)
        self.potential = _spin(-3.0, 3.0, 0.0, 0.05, " V (RHE)", 2)
        self.form.addRow("Potential", self.potential)

    def _compute(self):
        return self.electrode(self.potential.value())

    def _draw(self) -> None:
        from lumacryst.analysis import electrochemistry as ec

        self.figure.clear()
        ax = self.figure.add_subplot(111)
        r = self.result
        if r.oxygen:
            levels = np.concatenate([[0.0], np.cumsum(r.oxygen["steps"])])
            names = ["H2O", "*OH", "*O", "*OOH", "O2"]
            for k, (u, label) in enumerate(((0.0, "U = 0"),
                                            (r.oxygen["orr_limiting"], "limiting potential"),
                                            (ec.EQUILIBRIUM, "U = 1.23 V"))):  # fmt: skip
                shifted = levels - np.arange(5) * u
                x = np.repeat(np.arange(6), 2)[1:-1]
                ax.plot(x, np.repeat(shifted, 2), color=COLORS[k], lw=2,
                        label=f"{label} ({u:.2f} V)")  # fmt: skip
            ax.set_xticks(np.arange(5) + 0.5)
            ax.set_xticklabels(names)
            ax.set_ylabel("Free energy (eV)")
            ax.legend(frameon=False, fontsize=8)
        else:
            x = np.arange(len(r.rows))
            ax.bar(x - 0.2, [row.at_zero for row in r.rows], 0.4, color=COLORS[0], label="U = 0")
            ax.bar(x + 0.2, [row.at_potential for row in r.rows], 0.4, color=COLORS[1],
                   label=f"U = {r.potential:+.2f} V")  # fmt: skip
            ax.set_xticks(x)
            ax.set_xticklabels([row.label for row in r.rows])
            ax.axhline(0, color="0.4", lw=0.8)
            ax.set_ylabel("ΔG of formation (eV)")
            ax.legend(frameon=False, fontsize=8)


class SurfacePourbaixWindow(_HydrogenElectrodeForm):
    title = "Surface Pourbaix Diagram"
    button = "Draw"
    note = ("Which surface is stable against potential and pH: each adsorbate in the table "
            "is one covered surface of the same cell. Every boundary falls by 59 mV per pH "
            "at 25 °C, because only proton-coupled steps are counted. The dashed lines are "
            "where water gives hydrogen (below) and oxygen (above).")  # fmt: skip

    def __init__(self, main=None):
        super().__init__(main)
        self.temperature = _spin(250.0, 500.0, 298.15, 5.0, " K", 2)
        self.form.addRow("Temperature", self.temperature)

    def _compute(self):
        from lumacryst.analysis import electrochemistry as ec

        return ec.surface_pourbaix(ec.pourbaix_rows(self.electrode()), self.temperature.value())

    def _draw(self) -> None:
        from matplotlib.colors import BoundaryNorm, ListedColormap
        from matplotlib.patches import Patch

        from lumacryst.analysis import electrochemistry as ec

        self.figure.clear()
        ax = self.figure.add_subplot(111)
        r = self.result
        ph, u = np.linspace(0, 14, 141), np.linspace(-1.5, 2.5, 321)
        grid = r.stable_at(
            *np.meshgrid(u, ph, indexing="ij")[:1], np.meshgrid(u, ph, indexing="ij")[1]
        )
        n = len(r.labels)
        ax.pcolormesh(
            ph,
            u,
            grid,
            cmap=ListedColormap([COLORS[k % len(COLORS)] for k in range(n)]),
            norm=BoundaryNorm(np.arange(n + 1) - 0.5, n),
            shading="nearest",
            alpha=0.8,
        )
        for level in (0.0, ec.EQUILIBRIUM):
            ax.plot(ph, level - r.slope * ph, color="k", ls="--", lw=0.9)
        present = sorted(set(np.unique(grid).tolist()))
        ax.legend(handles=[Patch(color=COLORS[k % len(COLORS)], label=r.labels[k])
                           for k in present], fontsize=8, loc="upper right")  # fmt: skip
        ax.set_xlabel("pH")
        ax.set_ylabel("Potential (V, standard hydrogen electrode)")
        ax.set_xlim(0, 14)
        ax.set_ylim(u[0], u[-1])


# ======================================================================== D27
VOLCANO_EXAMPLES = {
    "orr": """# label  ΔG_OH  [ΔG_O  ΔG_OOH]   (eV)
Pt   0.80  1.57  4.00
Au   1.50  2.70  4.60
Ni   0.20  0.50  3.30
Pd   0.75
""",
    "oer": """# label  ΔG_OH  ΔG_O  [ΔG_OOH]   (eV)
RuO2   0.85  2.40  3.90
IrO2   0.60  2.10  3.70
TiO2   1.90  4.20  5.10
""",
    "her": """# label  ΔG_H (eV)
Pt  -0.09
Ni  -0.27
Au   0.45
MoS2-edge  0.08
""",
}


class VolcanoWindow(_FigureWindow):
    title = "Volcano Plot"
    button = "Draw"
    note = ("The activity the scaling relations allow, against one descriptor, with your "
            "catalysts placed on it. The example numbers are placeholders: replace them "
            "with your own free energies.")  # fmt: skip

    def __init__(self, main=None):
        from lumacryst.analysis import electrochemistry as ec

        super().__init__(main)
        self.reaction = QComboBox()
        for key, (name, _axis, _measure) in ec.REACTIONS.items():
            self.reaction.addItem(name, key)
        self.text = _text_box(VOLCANO_EXAMPLES["orr"])
        self.scaling = _spin(2.0, 4.5, ec.SCALING_OOH, 0.05, " eV", 2)
        self.scaling.setToolTip("ΔG_OOH − ΔG_OH, the scaling the volcano line is drawn with")
        self.form.addRow("Reaction", self.reaction)
        self.form.addRow("Catalysts", self.text)
        self.form.addRow("OOH–OH scaling", self.scaling)
        self.reaction.currentIndexChanged.connect(self._example)

    def _example(self, _index: int) -> None:
        if self.text.toPlainText() in VOLCANO_EXAMPLES.values():
            self.text.setPlainText(VOLCANO_EXAMPLES[self.reaction.currentData()])

    def _compute(self):
        from lumacryst.analysis import electrochemistry as ec

        return ec.volcano(self.reaction.currentData(), ec.parse_catalysts(self.text.toPlainText()),
                          self.scaling.value())  # fmt: skip

    def _draw(self) -> None:
        from lumacryst.analysis import electrochemistry as ec

        self.figure.clear()
        ax = self.figure.add_subplot(111)
        r = self.result
        values = [p.descriptor for p in r.points] + [r.top[0]]
        lo, hi = min(values) - 0.6, max(values) + 0.6
        x = np.linspace(lo, hi, 400)
        ax.plot(x, ec.volcano_line(r.reaction, x, r.scaling), color="0.3", lw=1.6)
        for k, p in enumerate(r.points):
            y = p.own if p.own is not None else p.on_line
            ax.plot(p.descriptor, y, "o", color=COLORS[k % len(COLORS)], ms=8)
            ax.annotate(p.label, (p.descriptor, y), textcoords="offset points", xytext=(6, 6),
                        fontsize=9)  # fmt: skip
        _name, axis, measure = ec.REACTIONS[r.reaction]
        ax.set_xlabel(axis)
        ax.set_ylabel(measure)
        if r.reaction == "oer":
            ax.invert_yaxis()  # better upwards, like the others


# ======================================================================== spectra
class _RunWindow(_FigureWindow):
    """One that works on the open structure, or on the frames of the open run."""

    def __init__(self, main=None):
        super().__init__(main)
        self.whole_run = QCheckBox("Average over the run")
        self.whole_run.setToolTip(f"Up to {MAX_FRAMES} frames, evenly spaced")

    def set_data(self, data) -> None:
        self.result = None
        many = data is not None and data.trajectory is not None
        self.whole_run.setEnabled(bool(many))
        if not many:
            self.whole_run.setChecked(False)

    def frames(self):
        data = getattr(self.main, "data", None)
        if data is None or data.structure is None:
            raise ValueError("Open a structure first.")
        document = getattr(self.main, "document", None)
        count = getattr(document, "n_frames", 1) if document is not None else 1
        if not self.whole_run.isChecked() or count < 2:
            return [data.structure.to_ase()]
        chosen = np.unique(np.linspace(0, count - 1, min(count, MAX_FRAMES)).astype(int))
        return [document.frame_data(int(k)).structure.to_ase() for k in chosen]


class PairDistributionWindow(_RunWindow):
    title = "Pair Distribution Function"
    button = "Calculate"
    note = ("G(r) = 4πr·n₀·[g(r) − 1], what total scattering gives, with each pair weighted by "
            "how strongly it scatters. Load a measured G(r) to lay it over the calculated "
            "one: the scale is fitted and the residual R_w given.")  # fmt: skip

    def __init__(self, main=None):
        super().__init__(main)
        self.measured = None
        self.weighting = QComboBox()
        self.weighting.addItem("X-rays (weights from atomic numbers)", "xray")
        self.weighting.addItem("Neutrons (scattering lengths)", "neutron")
        self.weighting.addItem("Every atom the same", "number")
        self.rmax = _spin(2.0, 60.0, 10.0, 1.0, " Å", 1)
        self.width = _spin(0.0, 0.5, 0.08, 0.01, " Å", 3)
        self.show_what = QComboBox()
        self.show_what.addItem("G(r), the reduced PDF", "reduced")
        self.show_what.addItem("R(r), whose peak areas count neighbours", "radial")
        self.show_what.addItem("g(r)", "g")
        self.show_what.addItem("G(r) with the share of each pair", "partials")
        load = QPushButton("Measured…")
        load.clicked.connect(lambda: self.load_dialog())
        self.buttons.addWidget(load)
        self.form.addRow("Radiation", self.weighting)
        self.form.addRow("Out to", self.rmax)
        self.form.addRow("Peak broadening", self.width)
        self.form.addRow("", self.whole_run)
        self.form.addRow("Show", self.show_what)
        self.show_what.currentIndexChanged.connect(lambda _i: self._redraw())

    def load_dialog(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Measured G(r)", "", "Data (*.gr *.dat *.txt *.csv *.xy);;All files (*)"
        )
        return self.load(path) if path else None

    def load(self, path):
        from lumacryst.analysis import spectra

        try:
            self.measured = spectra.read_curve(path)
        except spectra.SpectraError as e:
            self.summary.setPlainText(str(e))
            return None
        if self.result is None:
            return self.compute()
        self.summary.setPlainText(self._text())
        self._redraw()
        return self.result

    def _compute(self):
        from lumacryst.analysis import spectra

        frames, rmax = list(self.frames()), self.rmax.value()
        width, weighting = self.width.value(), self.weighting.currentData()
        return heavy(self, "Pairs of atoms", lambda: spectra.pair_distribution(
            frames, rmax, 0.02, width, weighting), sum(map(len, frames)))  # fmt: skip

    def fit(self):
        from lumacryst.analysis import spectra

        return spectra.compare(self.result, *self.measured) if self.measured else None

    def _text(self) -> str:
        from lumacryst.analysis import spectra

        text = self.result.summary()
        if self.measured:
            try:
                scale, rw = self.fit()
                text += f"\nAgainst the measured curve: scale {scale:.3f}, R_w = {100 * rw:.1f} %."
            except spectra.SpectraError as e:
                text += f"\n{e}"
        return text

    def _redraw(self) -> None:
        if self.result is not None:
            self._draw()
            self.canvas.draw_idle()

    def _draw(self) -> None:
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        r, what = self.result, self.show_what.currentData()
        if what == "partials":
            for k, (name, part) in enumerate(r.partials.items()):
                ax.plot(r.r, 4 * np.pi * r.r * r.density * part, color=COLORS[(k + 1) % 7],
                        lw=1.0, label=name)  # fmt: skip
            what = "reduced"
        curve = {"reduced": r.reduced, "radial": r.radial, "g": r.g}[what]
        ax.plot(r.r, curve, color=COLORS[0], lw=1.6, label="calculated")
        if self.measured and what == "reduced":
            try:
                scale, _rw = self.fit()
                ax.plot(self.measured[0], self.measured[1] / scale, color="k", lw=0.9, ls="--",
                        label="measured (scaled)")  # fmt: skip
            except ValueError:
                pass
        ax.axhline(0 if what == "reduced" else (1 if what == "g" else 0), color="0.7", lw=0.6)
        ax.set_xlabel("r (Å)")
        ax.set_ylabel({"reduced": "G(r) (Å⁻²)", "radial": "R(r) (Å⁻¹)", "g": "g(r)"}[what])
        ax.set_xlim(0, r.r[-1])
        ax.legend(frameon=False, fontsize=8)


class ExafsWindow(_RunWindow):
    title = "EXAFS Shells"
    button = "List Shells"
    note = ("The numbers an EXAFS fit reports for one absorbing element: neighbours N, "
            "distance R and spread σ² per shell. The spectrum itself needs a "
            "multiple-scattering code, so none is made up here: Write FEFF Input gives "
            "the file to run FEFF on the selected atom.")  # fmt: skip

    def __init__(self, main=None):
        super().__init__(main)
        self.absorber = QComboBox()
        self.reach = _spin(2.0, 12.0, 6.0, 0.5, " Å", 1)
        self.edge = QComboBox()
        for name in ("K", "L3", "L2", "L1"):
            self.edge.addItem(name, name)
        feff = QPushButton("Write FEFF Input…")
        feff.clicked.connect(lambda: self.feff_dialog())
        self.buttons.addWidget(feff)
        self.form.addRow("Absorbing element", self.absorber)
        self.form.addRow("Out to", self.reach)
        self.form.addRow("", self.whole_run)
        self.form.addRow("Edge (for FEFF)", self.edge)

    def set_data(self, data) -> None:
        super().set_data(data)
        current = self.absorber.currentData()
        self.absorber.clear()
        s = getattr(data, "structure", None)
        if s is not None:
            for el in dict.fromkeys(s.symbols):
                self.absorber.addItem(el, el)
            self.absorber.setCurrentIndex(max(0, self.absorber.findData(current)))

    def _compute(self):
        from lumacryst.analysis import spectra

        if self.absorber.count() == 0:
            raise ValueError("Open a structure first.")
        return spectra.exafs_shells(self.frames(), self.absorber.currentData(), self.reach.value())

    def absorbing_atom(self) -> int:
        """The selected atom if it is of the absorbing element, else the first such."""
        symbols = list(self.main.data.structure.symbols)
        wanted = self.absorber.currentData()
        for k in sorted(getattr(self.main, "selection", ()) or ()):
            if symbols[k] == wanted:
                return int(k)
        return symbols.index(wanted)

    def feff_text(self) -> str:
        from lumacryst.analysis import spectra

        atoms = self.main.data.structure.to_ase()
        return spectra.feff_input(atoms, self.absorbing_atom(), self.reach.value(),
                                  self.edge.currentData())  # fmt: skip

    def feff_dialog(self):
        path, _ = QFileDialog.getSaveFileName(self, "FEFF input", "feff.inp", "FEFF (*.inp)")
        return self.write_feff(path) if path else None

    def write_feff(self, path):
        try:
            text = self.feff_text()
        except Exception as e:
            self.summary.setPlainText(str(e))
            return None
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(text)
        self.summary.appendPlainText(f"\nWrote {path} for atom {self.absorbing_atom() + 1}.")
        return path

    def _draw(self) -> None:
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        elements = list(dict.fromkeys(s.element for s in self.result.shells))
        for s in self.result.shells:
            k = elements.index(s.element)
            ax.bar(s.distance, s.count, width=max(0.04, 2 * np.sqrt(s.spread)),
                   color=COLORS[k % len(COLORS)], alpha=0.85)  # fmt: skip
        for k, el in enumerate(elements):
            ax.bar([np.nan], [0], color=COLORS[k % len(COLORS)], label=el)
        ax.set_xlabel(f"Distance from {self.result.absorber} (Å)")
        ax.set_ylabel("Neighbours in the shell, N")
        ax.set_xlim(0, self.result.reach)
        ax.legend(frameon=False, fontsize=8)


class InfraredWindow(_FigureWindow):
    title = "Infrared Spectrum"
    button = "Open a VASP Run…"
    note = ("From a VASP run with IBRION = 7 or 8 and LEPSILON = .TRUE.: the modes from "
            "vasprun.xml and the Born effective charges from the OUTCAR beside it. "
            "Intensity of a mode = |Σ Z*·u|². Raman is not done: it needs the "
            "polarizability along each mode.")  # fmt: skip

    def __init__(self, main=None):
        super().__init__(main)
        self.path = ""
        self.width = _spin(0.5, 200.0, 10.0, 1.0, " cm⁻¹", 1)
        self.form.addRow("Line width", self.width)
        self.width.valueChanged.connect(lambda _v: self._redraw())

    def compute(self):
        path = QFileDialog.getExistingDirectory(self, "Folder of the VASP run")
        return self.open(path) if path else None

    def open(self, path):
        self.path = str(path)
        return super().compute()

    def _compute(self):
        from lumacryst.analysis import spectra

        return spectra.infrared(*spectra.read_vasp_modes(self.path))

    def _redraw(self) -> None:
        if self.result is not None:
            self._draw()
            self.canvas.draw_idle()

    def _draw(self) -> None:
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        x, y = self.result.curve(self.width.value())
        ax.plot(x, y, color=COLORS[0], lw=1.5)
        top = float(y.max()) or 1.0
        strongest = float(self.result.intensities.max()) or 1.0
        for k in self.result.active():
            w = self.result.wavenumbers[k]
            if w > 0:
                ax.vlines(w, 0, 0.25 * top * self.result.intensities[k] / strongest,
                          color=COLORS[1], lw=1.2)  # fmt: skip
        ax.set_xlabel("Wavenumber (cm⁻¹)")
        ax.set_ylabel("Absorption (arbitrary units)")
        ax.set_xlim(0, x[-1])
        ax.set_ylim(bottom=0)
