"""Near-surface alloys (R23), cleavage and adhesion (R24), stacking faults (R33) and
step-edge paths (R25)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
)

from lumacryst.core.cancel import tracked
from lumacryst.gui import theme
from lumacryst.gui.background import Stopped, run_files
from lumacryst.gui.builder_dialogs import _BuilderDialog, _ispin, _spin
from lumacryst.gui.energetics_windows import _CellWindow, _number, _text_box


def _calculators() -> QComboBox:
    from lumacryst.analysis.calculators import available
    from lumacryst.gui.model_choice import offer_models

    box = QComboBox()
    for calc in available():
        box.addItem(calc.name, calc.key)
    return offer_models(box)


def _energy(atoms, key: str) -> float:
    from lumacryst.analysis.calculators import make, plain_info
    from lumacryst.core.data import Structure

    atoms = atoms.copy()
    plain_info(atoms)
    atoms.calc = make(key, Structure.from_ase(atoms))
    return float(atoms.get_potential_energy())


def _open_in_tab(main, atoms, title: str) -> None:
    from lumacryst.core.data import DataCollection, Structure
    from lumacryst.pipeline.document import Document

    data = DataCollection(structure=Structure.from_ase(atoms), source=title)
    main.activate(Document.from_data(data, title), title)


# ==================================================================== R23
class NearSurfaceDialog(_BuilderDialog):
    """A solute in chosen layers below the surface (R23)."""

    def __init__(self, structure, parent=None):
        super().__init__("Near-Surface Alloy", parent, picture=True)
        from lumacryst.builders.near_surface import substrate_layers

        self.structure = structure
        self.atoms = structure.to_ase()
        try:
            self.count = int(substrate_layers(self.atoms)[0].max())
        except Exception:  # not a slab: the preview says why
            self.count = 0
        self.element = QLineEdit("Cu")
        self.element.setMaxLength(2)
        self.layers = QLineEdit("2")
        self.layers.setToolTip("Layer numbers counted from the surface, 1 being the surface "
                               "layer itself: 2, or 2 3, or 2-4")  # fmt: skip
        self.fraction = _spin(0.01, 1.0, 1.0, 0.05, "", 2)
        self.side = QComboBox()
        for label, key in (("Top", "top"), ("Bottom", "bottom"), ("Both faces", "both")):
            self.side.addItem(label, key)
        self.host = QLineEdit()
        self.host.setPlaceholderText("the commonest element in those layers")
        self.seed = _ispin(0, 999999, 0)
        self.form.addRow("Solute", self.element)
        self.form.addRow("Layers below the surface", self.layers)
        self.form.addRow("Fraction of each layer", self.fraction)
        self.form.addRow("Face", self.side)
        self.form.addRow("Replace", self.host)
        self.form.addRow("Random seed", self.seed)
        for line in (self.element, self.layers, self.host):
            line.textChanged.connect(self._update)
        self.fraction.valueChanged.connect(self._update)
        self.seed.valueChanged.connect(self._update)
        self.side.currentIndexChanged.connect(self._update)
        self._update()

    def layer_numbers(self) -> tuple[int, ...]:
        out: set[int] = set()
        for part in self.layers.text().replace(",", " ").split():
            if "-" in part:
                lo, hi = part.split("-", 1)
                out.update(range(int(lo), int(hi) + 1))
            else:
                out.add(int(part))
        return tuple(sorted(out))

    def params(self) -> dict:
        return {
            "element": self.element.text().strip().capitalize(),
            "layers": self.layer_numbers(),
            "fraction": float(self.fraction.value()),
            "side": self.side.currentData(),
            "host": self.host.text().strip().capitalize(),
            "seed": int(self.seed.value()),
        }

    def _update(self, *_) -> None:
        from lumacryst.builders.near_surface import NearSurfaceError, near_surface_alloy

        try:
            p = self.params()
            atoms, report = near_surface_alloy(
                self.atoms, p["element"], p["layers"], p["fraction"], p["side"],
                p["host"] or None, p["seed"],
            )  # fmt: skip
        except ValueError as error:  # NearSurfaceError, and a bad layer number
            text = str(error) if isinstance(error, NearSurfaceError) else "Layers: e.g. 2 3"
            self._show(False, text)
            return
        self._show(True, f"{report.summary()}<br>{self.count} layers found".replace("\n", "<br>"))
        self.show_structure(atoms)


# ==================================================================== R24
OPENING_EXAMPLE = """# opening (Å)   total energy (eV)
0.0    -42.031
15.0   -40.565
"""


class CleavageWindow(_CellWindow):
    """Work of separation, toughness and the binding-energy curve of a cut (R24)."""

    title = "Cleavage and Adhesion"
    button = "Calculate"
    note = (
        "W_sep = (E_open − E_joined) / A: the energy to make the two new faces. A cut "
        "through one crystal gives twice its surface energy; a cut along an interface, "
        "its work of adhesion. With four or more openings the universal binding-energy "
        "curve is fitted as well. K_Ic = √(E' W_sep), E' = E / (1 − ν²): Griffith, for "
        "a perfectly brittle cut."
    )

    def __init__(self, main=None):
        super().__init__(main)
        self.plane = QComboBox()
        self.plane.setToolTip("Heights half way between layers, along the normal of the a-b face")
        self.gap = _spin(0.1, 100.0, 15.0, 1.0, " Å", 2)
        opening = QHBoxLayout()
        cut = QPushButton("Open in the View")
        cut.clicked.connect(lambda: self.apply())
        opening.addWidget(self.gap)
        opening.addWidget(cut)
        self.steps = _ispin(4, 60, 13)
        self.largest = _spin(0.5, 50.0, 6.0, 0.5, " Å", 2)
        series = QHBoxLayout()
        write = QPushButton("Write Inputs…")
        write.clicked.connect(lambda: self.write_dialog())
        read = QPushButton("Read Runs…")
        read.clicked.connect(lambda: self.read_dialog())
        for w in (self.steps, QLabel("up to"), self.largest):
            series.addWidget(w)
        files = QHBoxLayout()  # on a row of their own: five widgets did not fit
        files.addWidget(write)
        files.addWidget(read)
        self.calculator = _calculators()
        now = QPushButton("Compute Now")
        now.clicked.connect(lambda: self.compute_now())
        quick = QHBoxLayout()
        quick.addWidget(self.calculator, 1)
        quick.addWidget(now)
        self.text = _text_box(OPENING_EXAMPLE, 110)
        self.youngs = QLineEdit()
        self.youngs.setPlaceholderText("GPa, for the toughness (optional)")
        self.poisson = _spin(-0.99, 0.49, 0.3, 0.01, "", 3)
        self.form.addRow("Plane at", self.plane)
        self.form.addRow("Opening", opening)
        self.form.addRow("Openings", series)
        self.form.addRow("", files)
        self.form.addRow("Calculator", quick)
        self.form.addRow("Energies", self.text)
        self.form.addRow("Area of the face", self.area)
        self.form.addRow("Young's modulus", self.youngs)
        self.form.addRow("Poisson's ratio", self.poisson)
        self.form.addRow(self.cell_note)
        self._atoms = None
        self._gaps = None

    def set_data(self, data) -> None:
        from lumacryst.builders.cleave import cleavage_planes

        super().set_data(data)
        s = getattr(data, "structure", None)
        self.plane.clear()
        self._atoms = s.to_ase() if s is not None and s.has_cell else None
        if self._atoms is None:
            return
        planes = cleavage_planes(self._atoms)
        for h in planes:
            self.plane.addItem(f"{h:.3f} Å", h)
        if planes:
            self.plane.setCurrentIndex(len(planes) // 2)

    def height(self) -> float:
        h = self.plane.currentData()
        if h is None:
            raise ValueError("Open a structure with layers to cut between.")
        return float(h)

    def openings(self) -> np.ndarray:
        return np.linspace(0.0, self.largest.value(), int(self.steps.value()))

    def apply(self):
        from lumacryst.pipeline.steps import CleaveStack

        if self.main is None or self._atoms is None:
            return None
        self.main.apply_step(CleaveStack(self.height(), float(self.gap.value())))
        return self.main.data

    def write_inputs(self, folder, fmt: str = "vasp") -> list[Path]:
        from ase.io import write

        from lumacryst.builders.cleave import opening_series

        folder = Path(folder)
        paths = []
        gaps = self.openings()
        series = opening_series(self._atoms, self.height(), gaps)

        def work() -> None:
            folder.mkdir(parents=True, exist_ok=True)
            for d, atoms in tracked(list(zip(gaps, series, strict=True)),
                                    lambda item: f"gap_{item[0]:.3f}"):  # fmt: skip
                run = folder / f"gap_{d:.3f}"
                run.mkdir(exist_ok=True)
                write(run / "POSCAR", atoms, format="vasp", direct=True, sort=True)
                paths.append(run)

        try:
            run_files(self, "Writing the openings", work)
        except (Stopped, OSError) as error:
            self.summary.setPlainText(str(error))
            return paths
        self.summary.setPlainText(f"Wrote {len(paths)} openings to {folder}: run each with the "
                                  "atoms held fixed, then Read Runs.")  # fmt: skip
        return paths

    def write_dialog(self):
        folder = QFileDialog.getExistingDirectory(self, "Folder for the openings")
        return self.write_inputs(folder) if folder and self._atoms is not None else None

    def read_runs(self, folder):
        from lumacryst.io.run_energy import read_folders

        try:
            runs, notes = run_files(self, "Reading the runs", lambda: read_folders(folder))
        except (ValueError, OSError) as error:
            self.summary.setPlainText(str(error))
            return None
        rows = []
        for name, run in runs.items():
            if name.startswith("gap_"):
                rows.append((float(name[4:]), run.energy))
        rows.sort()
        self.text.setPlainText("\n".join(f"{d:.3f}   {e:.6f}" for d, e in rows))
        result = self.compute()
        if notes and result is not None:
            self.summary.appendPlainText("\n" + "\n".join(notes))
        return result

    def read_dialog(self):
        folder = QFileDialog.getExistingDirectory(self, "Folder of the opening runs")
        return self.read_runs(folder) if folder else None

    def compute_now(self):
        from lumacryst.analysis.calculators import CalculatorError
        from lumacryst.builders.cleave import opening_series

        if self._atoms is None:
            self.summary.setPlainText("Open a structure first.")
            return None
        key = self.calculator.currentData()
        try:
            gaps = self.openings()
            energies = [_energy(a, key) for a in opening_series(self._atoms, self.height(), gaps)]
        except (CalculatorError, ValueError) as error:
            self.summary.setPlainText(str(error))
            return None
        pairs = zip(gaps, energies, strict=True)
        self.text.setPlainText("\n".join(f"{d:.3f}   {e:.6f}" for d, e in pairs))
        result = self.compute()
        if result is not None:
            self.summary.appendPlainText(f"\nComputed with {self.calculator.currentText()}, atoms "
                                         "held where they were (unrelaxed).")  # fmt: skip
        return result

    def _compute(self):
        from lumacryst.builders import cleave as cl

        rows = []
        for line in self.text.toPlainText().splitlines():
            line = line.split("#", 1)[0].strip()
            if line:
                d, e = (float(x) for x in line.replace(",", " ").split()[:2])
                rows.append((d, e))
        if len(rows) < 2:
            raise ValueError("Give the energy at two openings at least: joined (0) and open.")
        rows.sort()
        gaps, energies = (np.array(x) for x in zip(*rows, strict=True))
        area = self.area.value()
        if len(rows) >= 4:
            result = cl.binding_curve(gaps, energies, area)
        else:
            result = cl.Separation(cl.work_of_separation(energies[0], energies[-1], area), area)
        youngs = _number(self.youngs, "Young's modulus", optional=True)
        if youngs is not None:
            result.toughness = cl.toughness(result.work, youngs, self.poisson.value())
        self._gaps = (gaps, energies)
        return result

    def _draw(self) -> None:
        from lumacryst.builders.cleave import EV_A2_TO_J_M2

        gaps, energies = self._gaps
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        per_area = (energies - energies[0]) / self.area.value() * EV_A2_TO_J_M2
        ax.plot(gaps, per_area, "o", label="energies")
        r = self.result
        if r.length:
            d = np.linspace(0, gaps.max(), 200)
            w = r.work
            ax.plot(d, w - w * (1 + d / r.length) * np.exp(-d / r.length), "-", label="fit")
        ax.axhline(r.work, ls=":", c="0.5")
        ax.set_xlabel("Opening (Å)")
        ax.set_ylabel("Energy above the joined stack (J/m²)")
        ax.legend(frameon=False)


# ==================================================================== R33
class StackingFaultWindow(_CellWindow):
    """Generalised stacking-fault energies of a slip plane (R33)."""

    title = "Stacking Faults"
    button = "Calculate"
    note = (
        "γ = (E(u, v) − E(0, 0)) / A, with the crystal above the slip plane displaced by "  # noqa: RUF001
        "u a + v b (a tilted cell: one fault per cell, no surface). Along a line the "
        "stable fault is the minimum reached over the lowest barrier, and that barrier "
        "is the unstable fault energy."
    )

    LINES = (("Along a + b", (1, 1)), ("Along a", (1, 0)), ("Along b", (0, 1)),
             ("Along a − b", (1, -1)), ("Whole cell (grid)", None))  # fmt: skip

    def __init__(self, main=None):
        super().__init__(main)
        self.hkl = QLineEdit("1 1 1")
        self.layers = _ispin(2, 60, 12)
        build = QPushButton("Build the Cell")
        build.clicked.connect(lambda: self.build())
        plane = QHBoxLayout()
        for w in (self.hkl, QLabel("layers"), self.layers, build):
            plane.addWidget(w)
        self.line = QComboBox()
        for label, key in self.LINES:
            self.line.addItem(label, key)
        self.points = _ispin(3, 30, 13)
        self.calculator = _calculators()
        now = QPushButton("Compute Now")
        now.clicked.connect(lambda: self.compute_now())
        write = QPushButton("Write Inputs…")
        write.clicked.connect(lambda: self.write_dialog())
        read = QPushButton("Read Runs…")
        read.clicked.connect(lambda: self.read_dialog())
        quick = QHBoxLayout()  # two rows: four buttons in one did not fit their labels
        quick.addWidget(self.calculator, 1)
        quick.addWidget(now)
        runs = QHBoxLayout()
        for w in (write, read):
            runs.addWidget(w)
        self.text = _text_box("# u   v   total energy (eV)\n", 120)
        self.form.addRow("Slip plane (h k l)", plane)
        self.form.addRow("Displacements", self.line)
        self.form.addRow("Points (each way)", self.points)
        self.form.addRow("Calculator", quick)
        self.form.addRow("", runs)
        self.form.addRow("Energies", self.text)
        self.form.addRow("Area of the plane", self.area)
        self.form.addRow(self.cell_note)
        self.cell = None  # the fault cell, ase.Atoms

    def set_data(self, data) -> None:
        super().set_data(data)
        self._crystal = getattr(data, "structure", None)

    def plane(self) -> tuple[int, int, int]:
        try:
            values = tuple(int(v) for v in self.hkl.text().replace(",", " ").split())
        except ValueError:
            values = ()
        if len(values) != 3:
            raise ValueError("The slip plane is three whole numbers, e.g. 1 1 1.")
        return values

    def make_cell(self):
        from lumacryst.builders.stacking_fault import fault_cell

        if self._crystal is None or not self._crystal.has_cell:
            raise ValueError("Open the bulk crystal first.")
        self.cell = fault_cell(self._crystal.to_ase(), self.plane(), int(self.layers.value()))
        area = float(np.linalg.norm(np.cross(self.cell.cell[0], self.cell.cell[1])))
        self.area.setValue(area)
        self.cell_note.setText(theme.span(f"Fault cell: {len(self.cell)} atoms, plane "
                                          f"{area:.3f} Å²."))  # fmt: skip
        return self.cell

    def build(self):
        try:
            cell = self.make_cell()
        except ValueError as error:
            self.summary.setPlainText(str(error))
            return None
        if self.main is not None:
            _open_in_tab(self.main, cell, "stacking-fault cell")
        return cell

    def displacements(self):
        from lumacryst.builders import stacking_fault as sf

        cell = self.cell if self.cell is not None else self.make_cell()
        key = self.line.currentData()
        n = int(self.points.value())
        if key is None:
            return sf.grid((n, n))
        a, b = cell.cell[0], cell.cell[1]
        return sf.line(key[0] * a + key[1] * b, cell.cell, n)

    def write_inputs(self, folder, fmt: str = "vasp"):
        from lumacryst.builders import stacking_fault as sf

        if self.cell is None:
            self.make_cell()
        cell, points = self.cell, self.displacements()
        made = run_files(self, "Writing the faults",
                         lambda: sf.write_inputs(cell, points, folder, fmt))  # fmt: skip
        self.summary.setPlainText(f"Wrote {len(made.names)} faults to {made.folder}.\n"
                                  + "\n".join(made.notes))  # fmt: skip
        return made

    def write_dialog(self):
        folder = QFileDialog.getExistingDirectory(self, "Folder for the faults")
        if not folder:
            return None
        try:
            return self.write_inputs(folder)
        except (ValueError, OSError) as error:
            self.summary.setPlainText(str(error))
            return None

    def read_runs(self, folder):
        from lumacryst.builders import stacking_fault as sf

        try:
            surface, notes = run_files(self, "Reading the runs", lambda: sf.from_runs(folder))
        except (ValueError, OSError) as error:
            self.summary.setPlainText(str(error))
            return None
        self.area.setValue(surface.area)
        self.result = surface
        self.summary.setPlainText(surface.summary() + ("\n" + "\n".join(notes) if notes else ""))
        self.figure.clear()
        self._draw()
        self.canvas.draw_idle()
        return surface

    def read_dialog(self):
        folder = QFileDialog.getExistingDirectory(self, "Folder of the fault runs")
        return self.read_runs(folder) if folder else None

    def compute_now(self):
        from lumacryst.analysis.calculators import CalculatorError
        from lumacryst.builders import stacking_fault as sf

        key = self.calculator.currentData()
        try:
            if self.cell is None:
                self.make_cell()
            rows = [(u, v, _energy(sf.faulted(self.cell, u, v), key))
                    for u, v in self.displacements()]  # fmt: skip
        except (CalculatorError, ValueError) as error:
            self.summary.setPlainText(str(error))
            return None
        self.text.setPlainText("\n".join(f"{u:.5f} {v:.5f} {e:.6f}" for u, v, e in rows))
        result = self.compute()
        if result is not None:
            self.summary.appendPlainText(f"\nComputed with {self.calculator.currentText()}, "
                                         "unrelaxed: relaxing normal to the plane lowers "
                                         "both energies.")  # fmt: skip
        return result

    def _compute(self):
        from lumacryst.builders.stacking_fault import gamma_surface

        rows = []
        for line in self.text.toPlainText().splitlines():
            line = line.split("#", 1)[0].strip()
            if line:
                rows.append(tuple(float(x) for x in line.replace(",", " ").split()[:3]))
        if len(rows) < 2:
            raise ValueError("Give u, v and the energy for two displacements at least.")
        uv = [(u, v) for u, v, _e in rows]
        return gamma_surface(uv, [e for _u, _v, e in rows], self.area.value())

    def _draw(self) -> None:
        r = self.result
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        grid = len(np.unique(np.round(r.u, 6))) > 1 and len(np.unique(np.round(r.v, 6))) > 1
        grid = grid and len(r.gamma) >= 9 and not np.allclose(r.u, r.v)
        if grid:
            shown = ax.tricontourf(r.u, r.v, r.gamma, levels=20, cmap="viridis")
            self.figure.colorbar(shown, ax=ax, label="γ (J/m²)")  # noqa: RUF001
            ax.set_xlabel("u (fraction of a)")
            ax.set_ylabel("v (fraction of b)")
            return
        ax.plot(r.along(), r.gamma, "o-")
        ax.set_xlabel("Displacement (fraction of the lattice translation)")
        ax.set_ylabel("γ (J/m²)")  # noqa: RUF001
        for value, label in ((r.unstable(), "unstable"), (r.intrinsic(), "stable")):
            if value is not None:
                ax.axhline(value, ls=":", c="0.5")
                ax.annotate(f"{label} {value:.3g}", (0.02, value), xycoords=("axes fraction",
                                                                            "data"))  # fmt: skip


# ==================================================================== R25
class StepPathsWindow(_CellWindow):
    """Adatom paths over a step edge, and the Ehrlich-Schwoebel barrier (R25)."""

    title = "Step-Edge Paths"
    button = "Estimate Now"
    note = (
        "Three nudged-elastic-band paths: a hop on the terrace, a descent over the step "
        "edge, and a descent by exchange with an edge atom. The Ehrlich-Schwoebel "
        "barrier is the easier descent's barrier minus the terrace hop's. Relax both end "
        "points of each path, bottom of the slab fixed, before running the band. "
        "Estimate Now does that with the chosen calculator for a first look."
    )

    def __init__(self, main=None):
        super().__init__(main)
        self.run.setToolTip("Relax the end points and run a climbing-image band for each "
                            "path with the calculator: seconds with EMT")  # fmt: skip
        self.element = QLineEdit()
        self.element.setPlaceholderText("the slab's own element")
        self.element.setMaxLength(2)
        self.images = _ispin(1, 15, 5)
        self.fixed = _spin(0.0, 0.9, 0.5, 0.1, "", 2)
        self.fixed.setToolTip("The share of the slab's height, from the bottom, held fixed")
        build = QPushButton("Set Up the Paths")
        build.clicked.connect(lambda: self.build())
        write = QPushButton("Write Inputs…")
        write.clicked.connect(lambda: self.write_dialog())
        read = QPushButton("Read Runs…")
        read.clicked.connect(lambda: self.read_dialog())
        actions = QHBoxLayout()  # three buttons in one row cut their labels short
        for w in (write, read):
            actions.addWidget(w)
        self.calculator = _calculators()
        self.form.addRow("Adatom", self.element)
        self.form.addRow("Images between", self.images)
        self.form.addRow("Fixed part of the slab", self.fixed)
        self.form.addRow("", build)
        self.form.addRow("", actions)
        self.form.addRow("Calculator", self.calculator)
        self.paths = None
        self._slab = None
        self._estimated = False

    def set_data(self, data) -> None:
        super().set_data(data)
        s = getattr(data, "structure", None)
        self._slab = s.to_ase() if s is not None and s.has_cell else None
        self.paths = None

    def build(self):
        from lumacryst.builders import step_paths as sp

        if self._slab is None:
            self.summary.setPlainText("Open a stepped slab first (Surface → Stepped Surface).")
            return None
        try:
            self.paths = sp.build_paths(self._slab, self.element.text().strip() or None,
                                        int(self.images.value()))  # fmt: skip
        except sp.StepPathError as error:
            self.paths = None
            self.summary.setPlainText(str(error))
            return None
        self.summary.setPlainText(self.paths.summary())
        return self.paths

    def _cut(self) -> float:
        normal = np.cross(self._slab.cell[0], self._slab.cell[1])
        h = self._slab.positions @ (normal / np.linalg.norm(normal))
        return float(h.min() + self.fixed.value() * (h.max() - h.min()))

    def write_inputs(self, folder):
        from lumacryst.builders import step_paths as sp

        if self.paths is None and self.build() is None:
            return None
        paths, cut = self.paths, self._cut()
        try:
            written = run_files(self, "Writing the paths",
                                lambda: sp.write_paths(paths, folder, fixed_below=cut))  # fmt: skip
        except (ValueError, OSError) as error:
            self.summary.setPlainText(str(error))
            return None
        self.summary.setPlainText(
            f"Wrote {len(written)} paths to {folder}, each with image folders 00, 01, … "
            "and path.extxyz. Relax the first and last image, copy their OUTCARs into "
            "00 and the last folder, run the band, then Read Runs."
        )
        return written

    def write_dialog(self):
        folder = QFileDialog.getExistingDirectory(self, "Folder for the paths")
        return self.write_inputs(folder) if folder else None

    def _show(self, result):
        self._estimated = False
        self.result = result
        self.summary.setPlainText(self._text())
        self._draw()
        self.canvas.draw_idle()
        return result

    def read_runs(self, folder):
        from lumacryst.builders import step_paths as sp

        try:
            return self._show(run_files(self, "Reading the runs", lambda: sp.read_runs(folder)))
        except (ValueError, OSError) as error:
            self.summary.setPlainText(str(error))
            return None

    def read_dialog(self):
        folder = QFileDialog.getExistingDirectory(self, "Folder of the band runs")
        return self.read_runs(folder) if folder else None

    def _compute(self):
        from lumacryst.builders import step_paths as sp

        if self.paths is None and self.build() is None:
            raise ValueError(self.summary.toPlainText())
        self._estimated = True
        return sp.estimate(self.paths, self.calculator.currentData(), self.fixed.value())

    def _text(self) -> str:
        text = self.result.summary()
        if self._estimated:
            text += (f"\n\nEstimated with {self.calculator.currentText()}: a first look; "
                     "report the barriers from the real runs.")  # fmt: skip
        return text

    def _draw(self) -> None:
        from lumacryst.builders.step_paths import LABELS

        self.figure.clear()
        ax = self.figure.add_subplot(111)
        for name, profile in self.result.profiles.items():
            ax.plot(np.linspace(0, 1, len(profile)), profile, "o-", label=LABELS[name])
        ax.set_xlabel("Reaction coordinate (image / last image)")
        ax.set_ylabel("Energy above the start (eV)")
        ax.legend(frameon=False)
