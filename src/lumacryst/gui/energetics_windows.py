"""Windows for surface energetics (D19-D21) and local order (N11-N13): a form, what
was found in words, and a figure to save."""

from __future__ import annotations

import itertools

import numpy as np
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
)

from lumacryst.gui import theme
from lumacryst.gui.background import heavy, run_files
from lumacryst.gui.dft_post_windows import _FigureWindow, _spin, _whole
from lumacryst.visual import energetics as plots


def _number(field: QLineEdit, what: str, optional: bool = False) -> float | None:
    text = field.text().strip().replace(",", ".")
    if not text:
        if optional:
            return None
        raise ValueError(f"Give {what}.")
    try:
        return float(text)
    except ValueError:
        raise ValueError(f"{what.capitalize()} is not a number: {text!r}") from None


def _text_box(example: str, height: int = 150) -> QPlainTextEdit:
    box = QPlainTextEdit(example)
    box.setFixedHeight(height)
    return box


class _CellWindow(_FigureWindow):
    """One that takes the area of the face from the open slab."""

    def __init__(self, main=None):
        super().__init__(main)
        self.area = _spin(0.01, 1e6, 10.0, 1.0, " Å²", 4)
        self.area.setToolTip("Area of one face of the slab's cell")
        self.cell_note = QLabel("")
        self.cell_note.setWordWrap(True)

    def set_data(self, data) -> None:
        from lumacryst.analysis.surface_energetics import face_area

        s = getattr(data, "structure", None)
        if s is None or not s.has_cell:
            self.cell_note.setText("")
            return
        area = face_area(s.cell)
        self.area.setValue(area)
        self.cell_note.setText(
            theme.span(f"From the open structure: {len(s)} atoms, a×b face {area:.3f} Å².")
        )


# ======================================================================== D19
SLAB_EXAMPLE = """# bulk units in the slab   energy (eV)
5    -18.2931
7    -25.7463
9    -33.1994
11   -40.6527
"""


class SurfaceEnergyWindow(_CellWindow):
    title = "Surface Energy"
    button = "Calculate"
    note = (
        "Surface energy = (E_slab − N·E_bulk) / 2A for a slab with two equal faces. With three or "
        "more thicknesses the bulk energy is taken from the slabs themselves, which "
        "does not drift with thickness."
    )

    def __init__(self, main=None):
        super().__init__(main)
        self.text = _text_box(SLAB_EXAMPLE)
        self.bulk = QLineEdit("-3.7266")
        self.bulk.setPlaceholderText("leave empty to take it from the slabs")
        self.form.addRow("Slabs", self.text)
        self.form.addRow("Bulk energy per unit (eV)", self.bulk)
        self.form.addRow("Area of one face", self.area)
        self.form.addRow(self.cell_note)

    def _compute(self):
        from lumacryst.analysis import surface_energetics as se

        units, energies = se.parse_slabs(self.text.toPlainText())
        return se.surface_energy(
            units, energies, self.area.value(), _number(self.bulk, "the bulk energy", optional=True)
        )

    def _draw(self) -> None:
        plots.draw_surface_energy(self.figure, self.result)


BOUNDARY_EXAMPLE = """# label   atoms in the cell   total energy (eV)
shift 0.0   640   -2238.412
shift 0.5   640   -2240.905
shift 1.0   640   -2239.731
"""


class BoundaryEnergyWindow(_CellWindow):
    """Grain-boundary energy from the energies of bicrystal cells (D19)."""

    title = "Grain-Boundary Energy"
    button = "Calculate"
    note = (
        "Boundary energy = (E − N·E_bulk) / (n·A), with n boundaries of area A in the cell. "
        "One line per cell: several shifts of one boundary, or several boundaries of one area."
    )

    def __init__(self, main=None):
        super().__init__(main)
        self.text = _text_box(BOUNDARY_EXAMPLE, 130)
        self.bulk = QLineEdit("-3.5000")
        self.across = QComboBox()
        for label, key in (("a", 0), ("b", 1), ("c", 2)):
            self.across.addItem(label, key)
        self.across.currentIndexChanged.connect(self._face)
        self.count = QComboBox()
        self.count.addItem("Two: the cell is periodic across the boundary", 2)
        self.count.addItem("One: there is vacuum across the boundary", 1)
        self.area.setToolTip("Area of one boundary")
        read = QPushButton("Read Runs…")
        read.setToolTip("Fill the table from a folder of finished runs, one sub-folder per "
                        "cell (vasprun.xml, OUTCAR, OSZICAR or log.lammps)")  # fmt: skip
        read.clicked.connect(lambda: self.read_dialog())
        self.form.addRow("Cells", self.text)
        self.form.addRow("", read)
        self.form.addRow("Bulk energy per atom (eV)", self.bulk)
        self.form.addRow("Boundary across cell vector", self.across)
        self.form.addRow("Area of one boundary", self.area)
        self.form.addRow("Boundaries in the cell", self.count)
        self.form.addRow(self.cell_note)
        self._structure = None

    def set_data(self, data) -> None:
        s = getattr(data, "structure", None)
        self._structure = s if s is not None and s.has_cell else None
        if self._structure is None:
            self.cell_note.setText("")
            return
        # the boundary is across the longest cell vector, as the builders leave it
        lengths = np.linalg.norm(np.asarray(self._structure.cell, float).reshape(3, 3), axis=1)
        self.across.blockSignals(True)
        self.across.setCurrentIndex(int(np.argmax(lengths)))
        self.across.blockSignals(False)
        self._face()

    def _face(self, *_) -> None:
        from lumacryst.analysis.surface_energetics import face_area

        s = self._structure
        if s is None:
            return
        axis = int(self.across.currentData())
        area = face_area(s.cell, axis)
        self.area.setValue(area)
        self.cell_note.setText(
            theme.span(
                f"From the open structure: {len(s)} atoms; the face across "
                f"{'abc'[axis]} is {area:.3f} Å²."
            )
        )

    def read_runs(self, folder):
        """Fill the table from the finished runs in ``folder`` (R36), one per sub-folder,
        and calculate. Folders that hold no finished run are listed, not guessed at."""
        from lumacryst.io.run_energy import read_folders

        try:
            runs, notes = run_files(self, "Reading the runs", lambda: read_folders(folder))
        except (ValueError, OSError) as error:
            self.summary.setPlainText(str(error))
            return None
        if not runs:
            self.summary.setPlainText("No finished runs in that folder.\n" + "\n".join(notes))
            return None
        lines = ["# run   atoms in the cell   total energy (eV)"]
        lines += [f"{name}   {run.atoms}   {run.energy:.6f}" for name, run in runs.items()]
        self.text.setPlainText("\n".join(lines))
        first = next((r.structure for r in runs.values() if r.structure is not None), None)
        if first is not None:  # the area from the runs' own cell
            from types import SimpleNamespace

            from lumacryst.core.data import Structure

            self.set_data(SimpleNamespace(structure=Structure.from_ase(first)))
        result = self.compute()
        if notes and result is not None:
            self.summary.appendPlainText("\nNot read:\n" + "\n".join(notes))
        return result

    def read_dialog(self):
        from PySide6.QtWidgets import QFileDialog

        folder = QFileDialog.getExistingDirectory(self, "Folder of the bicrystal runs")
        return self.read_runs(folder) if folder else None

    def _compute(self):
        from lumacryst.analysis import surface_energetics as se

        labels, units, energies = se.parse_boundaries(self.text.toPlainText())
        return se.boundary_energy(
            units, energies, self.area.value(), _number(self.bulk, "the bulk energy per atom"),
            int(self.count.currentData()), labels,
        )  # fmt: skip

    def _draw(self) -> None:
        plots.draw_boundary_energy(self.figure, self.result)


# ======================================================================== D20
ADSORPTION_EXAMPLE = """# label   adsorbates in the cell   total energy (eV)
0.25 ML   1   -106.530
0.50 ML   2   -112.760
0.75 ML   3   -118.390
1.00 ML   4   -123.120
"""


class AdsorptionEnergyWindow(_FigureWindow):
    title = "Adsorption Energy"
    button = "Calculate"
    note = (
        "E_ads = (E − E_clean − n·E_ref) / n. The reference is the energy of one "
        "adsorbate where it comes from: half of E(O₂) for an O atom. Negative binds."
    )

    def __init__(self, main=None):
        super().__init__(main)
        self.text = _text_box(ADSORPTION_EXAMPLE)
        self.clean = QLineEdit("-100.000")
        self.reference = QLineEdit("-4.930")
        self.sites = QLineEdit("4")
        self.sites.setPlaceholderText("optional: gives the coverage")
        self.correction = _spin(-5.0, 5.0, 0.0, 0.01, " eV", 3)
        self.correction.setToolTip(
            "Added per adsorbate: a free-energy correction from "
            "Surface → Free-Energy Corrections, for ΔG instead of ΔE"
        )
        self.form.addRow("Covered slabs", self.text)
        self.form.addRow("Clean slab energy (eV)", self.clean)
        self.form.addRow("Reference per adsorbate (eV)", self.reference)
        self.form.addRow("Sites in the cell", self.sites)
        self.form.addRow("Correction per adsorbate", self.correction)

    def _compute(self):
        from lumacryst.analysis import surface_energetics as se

        return se.adsorption(
            se.parse_adsorption(self.text.toPlainText()),
            _number(self.clean, "the clean slab's energy"),
            _number(self.reference, "the reference energy"),
            _number(self.sites, "the number of sites", optional=True),
            self.correction.value(),
        )

    def _draw(self) -> None:
        plots.draw_adsorption(self.figure, self.result)


# ======================================================================== D21
class SurfacePhaseWindow(_CellWindow):
    title = "Surface Phase Diagram"
    button = "Draw"
    note = (
        "Ab initio thermodynamics (Reuter & Scheffler 2001): the phase with the lowest "
        "surface free energy (E − E_clean − n·E_ref − n·Δμ) / A is stable. Δμ comes from "
        "the gas as "
        "an ideal gas; vibrations of the surface are left out. For a slab covered on "
        "both faces give twice the area."
    )

    def __init__(self, main=None):
        super().__init__(main)
        from lumacryst.analysis.surface_energetics import GASES

        self.text = _text_box(ADSORPTION_EXAMPLE)
        self.clean = QLineEdit("-100.000")
        self.reference = QLineEdit("-4.930")
        self.gas = QComboBox()
        for name, gas in GASES.items():
            self.gas.addItem(f"{name}  (supplies {gas.adsorbate})", name)
        self.temperature = _spin(1.0, 3000.0, 600.0, 50.0, " K", 0)
        self.view = QComboBox()
        self.view.addItem("Surface free energy against the chemical potential", "lines")
        self.view.addItem("Stable phase against temperature and pressure", "map")
        self.form.addRow("Phases", self.text)
        self.form.addRow("Clean slab energy (eV)", self.clean)
        self.form.addRow("Reference per adsorbate (eV)", self.reference)
        self.form.addRow("Area", self.area)
        self.form.addRow(self.cell_note)
        self.form.addRow("Gas", self.gas)
        self.form.addRow("Pressure axis at", self.temperature)
        self.form.addRow("Show", self.view)
        self.view.currentIndexChanged.connect(lambda _i: self._redraw())
        self.temperature.valueChanged.connect(lambda _v: self._redraw())

    def _compute(self):
        from lumacryst.analysis import surface_energetics as se

        return se.surface_phases(
            se.parse_adsorption(self.text.toPlainText()),
            _number(self.clean, "the clean slab's energy"),
            _number(self.reference, "the reference energy"),
            self.area.value(),
        )

    def _text(self) -> str:
        from lumacryst.analysis import surface_energetics as se

        gas, t = self.gas.currentData(), self.temperature.value()
        lines = [
            self.result.summary(),
            "",
            f"At {t:.0f} K, Δμ = {float(se.delta_mu(gas, t)):+.3f} eV at 1 bar of {gas}.",
        ]
        for at, before, after in self.result.transitions:
            lines.append(
                f"  {self.result.phases[before].label} → "
                f"{self.result.phases[after].label}: Δμ = {at:+.3f} eV, "
                f"p = {se.pressure_at(gas, at, t):.2e} bar"
            )
        return "\n".join(lines)

    def _redraw(self) -> None:
        if self.result is not None:
            self.summary.setPlainText(self._text())
            self._draw()
            self.canvas.draw_idle()

    def _draw(self) -> None:
        gas = self.gas.currentData()
        if self.view.currentData() == "map":
            plots.draw_phase_map(
                self.figure, self.result, gas, np.linspace(200, 1400, 121), np.logspace(-15, 3, 91)
            )
        else:
            plots.draw_surface_phases(
                self.figure, self.result, gas=gas, temperature=self.temperature.value()
            )


# ======================================================================== local order
class _AtomsWindow(_FigureWindow):
    """One that works on the open structure and can colour or select by its result."""

    property_name = ""

    def __init__(self, main=None):
        super().__init__(main)
        self.colour_button = QPushButton("Colour Atoms")
        self.colour_button.clicked.connect(lambda: self.colour())
        self.buttons.addWidget(self.colour_button)

    def atoms(self):
        data = getattr(self.main, "data", None)
        if data is None or data.structure is None:
            raise ValueError("Open a structure first.")
        return data.structure.to_ase()

    def per_atom(self) -> np.ndarray:
        raise NotImplementedError

    def colour(self) -> bool:
        from lumacryst.gui.strain_cluster_windows import _store

        if self.result is None and self.compute() is None:
            return False
        return _store(self.main, self.property_name, self.per_atom())

    def set_data(self, data) -> None:
        self.result = None


class ShortRangeOrderWindow(_AtomsWindow):
    title = "Short-Range Order"
    button = "Calculate"
    property_name = "short_range_order"
    note = (
        "Warren–Cowley parameter 1 − P(j | i) / c_j per neighbour shell: 0 for a random "
        "alloy, negative when the pair is found more often than chance. Colour Atoms "
        "shows, for the first shell, each atom's share of unlike neighbours minus the "
        "random share."
    )

    def __init__(self, main=None):
        super().__init__(main)
        self.count = _whole(1, 6, 2)
        self.radii = QLineEdit("")
        self.radii.setPlaceholderText("found from the distances; or e.g. 2.9 3.6 4.4")
        self.radii.setToolTip(
            "Outer radius of each shell in Å, for a liquid or a glass "
            "where the shells are not separated by gaps"
        )
        self.form.addRow("Neighbour shells", self.count)
        self.form.addRow("Shell radii (Å)", self.radii)

    def _compute(self):
        from lumacryst.analysis import local_order as lo

        shells = None
        text = self.radii.text().replace(",", " ").split()
        if text:
            try:
                edges = [0.0, *[float(x) for x in text]]
            except ValueError:
                raise ValueError("The shell radii are numbers in Å, such as: 2.9 3.6") from None
            shells = list(itertools.pairwise(edges))
        atoms, count = self.atoms(), self.count.value()
        return heavy(self, "Short-range order",
                     lambda: lo.short_range_order(atoms, shells, count), len(atoms))  # fmt: skip

    def per_atom(self) -> np.ndarray:
        return self.result.per_atom[0]

    def _draw(self) -> None:
        plots.draw_short_range_order(self.figure, self.result)


class SimilarityWindow(_AtomsWindow):
    title = "Environment Similarity"
    button = "Compare"
    property_name = "similarity"
    note = (
        "Select one atom (or a few of one kind) and compare: every atom gets a number "
        "from 0 to 1 for how alike its surroundings are, whatever the orientation. "
        "One missing nearest neighbour lowers it by about 0.06."
    )

    def __init__(self, main=None):
        super().__init__(main)
        self.cutoff = _spin(1.5, 12.0, 5.0, 0.5, " Å", 1)
        self.by_element = QCheckBox("Tell neighbours of different elements apart")
        self.threshold = _spin(0.5, 1.0, 0.98, 0.01, "", 3)
        select = QPushButton("Select Alike")
        select.clicked.connect(lambda: self.select())
        self.buttons.addWidget(select)
        self.form.addRow("Look as far as", self.cutoff)
        self.form.addRow("", self.by_element)
        self.form.addRow("Alike means at least", self.threshold)

    def _compute(self):
        from lumacryst.analysis import local_order as lo

        chosen = sorted(getattr(self.main, "selection", ()) or ())
        if not chosen:
            raise ValueError(
                "Select the atom whose surroundings to compare with, then press Compare."
            )
        settings = lo.FingerprintSettings(
            cutoff=self.cutoff.value(), by_element=self.by_element.isChecked()
        )
        atoms = self.atoms()
        return heavy(self, "Similarity", lambda: lo.similarity(atoms, chosen, settings),
                     len(atoms))  # fmt: skip

    def per_atom(self) -> np.ndarray:
        return self.result.values

    def select(self) -> list[int]:
        if self.result is None and self.compute() is None:
            return []
        atoms = [int(k) for k in self.result.alike(self.threshold.value())]
        self.main.set_selection(atoms)
        return atoms

    def _draw(self) -> None:
        plots.draw_distribution(
            self.figure, self.result.values, "Similarity", self.threshold.value()
        )


class AngularOrderWindow(_AtomsWindow):
    title = "Angular Order"
    button = "Calculate"
    property_name = "angular_order"
    note = (
        "Tetrahedral order q from the four nearest neighbours: 1 for diamond or ice, "
        "0 on average for random directions. Planar order |ψₙ| over the neighbours in "
        "an atom's own layer (perpendicular to c): 1 for a perfect n-fold arrangement."
    )

    def __init__(self, main=None):
        super().__init__(main)
        self.kind = QComboBox()
        self.kind.addItem("Tetrahedral order q", "tetrahedral")
        self.kind.addItem("Planar 6-fold |ψ6| (close-packed layer)", "psi6")
        self.kind.addItem("Planar 4-fold |ψ4| (square layer)", "psi4")
        self.kind.addItem("Planar 3-fold |ψ3| (honeycomb)", "psi3")
        self.threshold = _spin(0.0, 1.0, 0.85, 0.05, "", 2)
        self.below = QCheckBox("Select the atoms below it instead (the disordered ones)")
        select = QPushButton("Select")
        select.clicked.connect(lambda: self.select())
        self.buttons.addWidget(select)
        self.form.addRow("Measure", self.kind)
        self.form.addRow("Threshold", self.threshold)
        self.form.addRow("", self.below)

    def _compute(self):
        from lumacryst.analysis import local_order as lo

        atoms = self.atoms()
        kind = self.kind.currentData()
        if kind == "tetrahedral":
            return lo.angular_order(atoms, kind)
        normal = atoms.cell[2] if atoms.cell.rank == 3 else (0, 0, 1)
        return lo.angular_order(
            atoms,
            kind,
            normal=np.cross(atoms.cell[0], atoms.cell[1]) if atoms.cell.rank == 3 else normal,
        )

    def per_atom(self) -> np.ndarray:
        return self.result.values

    def select(self) -> list[int]:
        if self.result is None and self.compute() is None:
            return []
        v = np.nan_to_num(self.result.values, nan=-1.0)
        at = self.threshold.value()
        chosen = np.nonzero((v < at) if self.below.isChecked() else (v >= at))[0]
        atoms = [int(k) for k in chosen]
        self.main.set_selection(atoms)
        return atoms

    def _draw(self) -> None:
        plots.draw_distribution(
            self.figure,
            self.result.values,
            self.result.label,
            self.threshold.value(),
            span=(-3.0 if self.result.kind == "tetrahedral" else 0.0, 1.0),
        )
