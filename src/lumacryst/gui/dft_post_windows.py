"""Windows for reaction diagrams (D18), elastic surfaces (K03), band surfaces (J07),
COHP (J08), phase and Pourbaix diagrams (K07), LEED (H10) and the genetic search (D12).

Each is a form on the left, what was found in words under it, and a figure on the
right that can be saved.
"""

from __future__ import annotations

import csv

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from lumacryst.gui import theme
from lumacryst.gui.plot_toolbar import PlotToolbar
from lumacryst.visual import dft_post as plots

FIGURE_FILTER = "PNG image (*.png);;PDF (*.pdf);;SVG (*.svg)"


def _spin(lo, hi, value, step=0.1, suffix="", decimals=2) -> QDoubleSpinBox:
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(decimals)
    s.setSingleStep(step)
    s.setValue(value)
    s.setSuffix(suffix)
    return s


def _whole(lo, hi, value) -> QSpinBox:
    s = QSpinBox()
    s.setRange(lo, hi)
    s.setValue(value)
    return s


class _FigureWindow(QWidget):
    """Form, summary and figure. Subclasses fill ``self.form`` and implement
    ``_compute`` (returns the result or raises ValueError) and ``_draw``."""

    title = ""
    note = ""
    button = "Draw"

    def __init__(self, main=None):
        super().__init__(main, Qt.WindowType.Window)
        self.main = main
        self.setWindowTitle(self.title)
        self.resize(1040, 640)
        self.result = None
        self.form = QFormLayout()
        self.summary = QPlainTextEdit()
        self.summary.setReadOnly(True)
        self.summary.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self.run = QPushButton(self.button)
        self.run.clicked.connect(lambda: self.compute())
        save = QPushButton("Save Figure…")
        save.clicked.connect(self.figure_dialog)
        self.buttons = QHBoxLayout()
        self.buttons.addWidget(self.run)
        self.buttons.addWidget(save)
        self.figure = Figure(figsize=(6, 4.8), dpi=100, layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.left = QVBoxLayout()
        self.left.addLayout(self.form)
        self.left.addLayout(self.buttons)
        self.left.addWidget(self.summary, 1)
        if self.note:
            label = QLabel(theme.span(self.note))
            label.setWordWrap(True)
            self.left.addWidget(label)
        panel = QWidget()
        panel.setLayout(self.left)
        panel.setFixedWidth(self.PANEL)
        self._panel = panel
        right = QVBoxLayout()
        right.addWidget(PlotToolbar(self.canvas, self))
        right.addWidget(self.canvas, 1)
        lay = QHBoxLayout(self)
        lay.addWidget(panel)
        lay.addLayout(right, 1)

    PANEL = 400

    def showEvent(self, event) -> None:
        # The form is filled after the panel is made, and a wider system font (Windows)
        # needs more than 400 px for a row of buttons: widen to what the rows need.
        need = self._panel.layout().minimumSize().width()
        if need > self._panel.width():
            self._panel.setFixedWidth(need)
        super().showEvent(event)

    def set_data(self, data) -> None:
        """Called when the open structure changes; most of these take typed input."""

    def compute(self):
        self.result = None
        try:
            self.result = self._compute()
        except Exception as e:  # shown in the window, not raised at the user
            self.summary.setPlainText(str(e))
            self.figure.clear()
            self.canvas.draw_idle()
            return None
        if self.result is None:
            return None
        self.summary.setPlainText(self._text())
        self._draw()
        self.canvas.draw_idle()
        return self.result

    def _text(self) -> str:
        return self.result.summary()

    def _compute(self):
        raise NotImplementedError

    def _draw(self) -> None:
        raise NotImplementedError

    def figure_dialog(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save Figure", "", FIGURE_FILTER)
        return self.save_figure(path) if path else None

    def save_figure(self, path):
        self.figure.savefig(path, dpi=300)
        return path


# ======================================================================== D18
EXAMPLE_PATH = """# label   energy (eV)   [ts]   [1e = one electron transferred]
* + O2 + 4(H+ + e-)    4.92
OOH*                   3.94   1e
O* + H2O               2.20   1e
OH* + H2O              0.80   1e
* + 2 H2O              0.00   1e
"""


class ReactionWindow(_FigureWindow):
    title = "Reaction Diagram"
    note = ("One state a line: a label and its (free) energy in eV. End a line with ts for "
            "a transition state, and with 1e for a step that transfers an electron. A line "
            "of dashes (---) starts another pathway to compare.")  # fmt: skip

    def __init__(self, main=None):
        super().__init__(main)
        self.text = QPlainTextEdit(EXAMPLE_PATH)
        self.text.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self.text.setMinimumHeight(170)
        self.potential = _spin(-5.0, 5.0, 0.0, 0.05, " V vs RHE")
        self.equilibrium = _spin(-5.0, 5.0, 1.23, 0.01, " V")
        self.equilibrium.setToolTip("The reaction's equilibrium potential, for the "
                                    "overpotential (1.23 V for oxygen reduction)")  # fmt: skip
        self.labels = QCheckBox("Label the states")
        self.labels.setChecked(True)
        self.form.addRow(self.text)
        self.form.addRow("Potential", self.potential)
        self.form.addRow("Equilibrium", self.equilibrium)
        self.form.addRow("", self.labels)

    def _compute(self):
        from lumacryst.analysis import reaction

        blocks, current = [], []
        for line in self.text.toPlainText().splitlines():
            if line.strip().startswith("---"):
                blocks.append("\n".join(current))
                current = []
            else:
                current.append(line)
        blocks.append("\n".join(current))
        paths = [reaction.parse(block, f"pathway {k}", self.potential.value())
                 for k, block in enumerate((b for b in blocks if b.strip()), 1)]  # fmt: skip
        if not paths:
            raise reaction.ReactionError("type the states of a pathway first")
        if len(paths) == 1:
            paths[0].name = "pathway"
        return paths

    def _text(self) -> str:
        electro = any(s.electrons for p in self.result for s in p.states)
        eq = self.equilibrium.value() if electro else None
        return "\n\n".join(p.summary(eq) for p in self.result)

    def _draw(self) -> None:
        plots.draw_reaction(self.figure, self.result, labels=self.labels.isChecked())


# ======================================================================== K03
COPPER = """168.4 121.4 121.4   0     0     0
121.4 168.4 121.4   0     0     0
121.4 121.4 168.4   0     0     0
  0     0     0    75.4   0     0
  0     0     0     0    75.4   0
  0     0     0     0     0    75.4
"""


class ElasticSurfaceWindow(_FigureWindow):
    title = "Elastic Anisotropy"
    note = ("The stiffness matrix Cij in GPa, in Voigt order (xx yy zz yz xz xy): six rows "
            "of six numbers, or its upper triangle. Use the Fit puts in the tensor fitted "
            "in the Elastic Constants window. The surface is the modulus along each "
            "direction; a sphere is an isotropic crystal.")  # fmt: skip

    def __init__(self, main=None):
        super().__init__(main)
        self.text = QPlainTextEdit(COPPER)
        self.text.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self.text.setMinimumHeight(140)
        self.what = QComboBox()
        for key, label in plots.SURFACE_TITLES.items():
            self.what.addItem(label, key)
        self.what.currentIndexChanged.connect(lambda _i: self._redraw())
        fit = QPushButton("Use the Fit")
        fit.clicked.connect(self.use_fit)
        self.form.addRow(self.text)
        self.form.addRow("Show", self.what)
        self.buttons.addWidget(fit)

    def use_fit(self) -> bool:
        window = getattr(self.main, "elastic_window", None)
        result = getattr(window, "result", None) if window is not None else None
        if result is None:
            self.summary.setPlainText("There is no fit yet: fit the elastic constants in "
                                      "Electronic → Elastic Constants first.")  # fmt: skip
            return False
        self.set_matrix(result.matrix)
        return True

    def set_matrix(self, c) -> None:
        self.text.setPlainText("\n".join(" ".join(f"{v:9.3f}" for v in row)
                                         for row in np.asarray(c, float)))  # fmt: skip
        self.compute()

    def _compute(self):
        from lumacryst.analysis import elastic_surface as es

        return es.analyse(es.parse_matrix(self.text.toPlainText()))

    def _redraw(self) -> None:
        if self.result is not None:
            self._draw()
            self.canvas.draw_idle()

    def _draw(self) -> None:
        plots.draw_elastic_surface(self.figure, self.result, self.what.currentData())


# ======================================================================== J07
class BandSurfaceWindow(_FigureWindow):
    title = "3D Bands"
    note = ("Bands over a plane of the Brillouin zone, from a run on a uniform k-mesh "
            "(a static run of a 2D material with a dense in-plane mesh and one k-point "
            "across). Energies are from the Fermi level.")  # fmt: skip

    def __init__(self, main=None):
        super().__init__(main)
        self.data = None
        self.around = _whole(1, 6, 1)
        self.around.setToolTip("How many bands below and above the Fermi level")
        self.bands = QLineEdit()
        self.bands.setPlaceholderText("or band numbers: 4 5")
        self.axis = QComboBox()
        for k, name in enumerate(("b2–b3 (across b1)", "b1–b3 (across b2)",
                                  "b1–b2 (across b3)")):  # fmt: skip
            self.axis.addItem(name, k)
        self.axis.setCurrentIndex(2)
        self.form.addRow("Bands each side of E_F", self.around)
        self.form.addRow("", self.bands)
        self.form.addRow("Plane", self.axis)

    def set_data(self, data) -> None:
        self.data = data
        es = getattr(data, "electronic", None) if data is not None else None
        if es is None or es.bands is None:
            self.summary.setPlainText("Open the vasprun.xml of a run on a uniform k-mesh "
                                      "first.")  # fmt: skip
        elif es.bands.path:
            self.summary.setPlainText("These bands are along a path. Surfaces need a run on "
                                      "a uniform mesh.")  # fmt: skip

    def _compute(self):
        from lumacryst.analysis.bands3d import BandSurfaceError, band_surfaces

        es = getattr(self.data, "electronic", None) if self.data is not None else None
        if es is None or es.bands is None or es.bands.path:
            raise BandSurfaceError("Open the vasprun.xml of a run on a uniform k-mesh first.")
        typed = self.bands.text().replace(",", " ").split()
        try:
            chosen = tuple(int(x) for x in typed) or None
        except ValueError as e:
            raise BandSurfaceError("band numbers are whole numbers: 4 5") from e
        return band_surfaces(self.data.structure, es.bands.kpoints, es.bands.eigenvalues,
                             es.efermi, bands=chosen, around=self.around.value(),
                             axis=self.axis.currentData())  # fmt: skip

    def _draw(self) -> None:
        plots.draw_band_surfaces(self.figure, self.result)


# ======================================================================== J08
class CohpWindow(_FigureWindow):
    title = "COHP / COOP"
    button = "Open File…"
    note = ("COHPCAR.lobster, COOPCAR.lobster or COBICAR.lobster from LOBSTER. Select "
            "bonds in the list to draw them; ICOHP is the integral up to E_F. Equivalent "
            "bonds are shown as one row with the value per bond; By shell splits a bond "
            "into its orbital pairs.")  # fmt: skip

    def __init__(self, main=None):
        super().__init__(main)
        self.path = ""
        self.list = QListWidget()
        self.list.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        self.list.itemSelectionChanged.connect(self._redraw)
        self.emin = _spin(-60.0, 0.0, -10.0, 1.0, " eV")
        self.emax = _spin(0.0, 60.0, 5.0, 1.0, " eV")
        self.total = QCheckBox("Sum the selected bonds")
        self.grouped = QCheckBox("Group equivalent bonds")
        self.grouped.setChecked(True)
        self.grouped.setToolTip("The same two elements at the same length are one row, "
                                "with the average curve and the ICOHP per bond")  # fmt: skip
        self.grouped.toggled.connect(lambda _on: self._fill())
        self.split = QComboBox()
        self.split.addItem("Whole bonds", "bond")
        self.split.addItem("By shell (3s–2p …)", "shell")
        self.split.addItem("By orbital (3s–2p_x …)", "orbital")
        self.split.setToolTip("What the first selected bond is made of, when the file has "
                              "orbital-resolved entries")  # fmt: skip
        self.split.currentIndexChanged.connect(lambda _i: self._redraw())
        for w in (self.emin, self.emax):
            w.valueChanged.connect(lambda _v: self._redraw())
        self.total.toggled.connect(lambda _on: self._redraw())
        self.form.addRow("Bonds", self.list)
        self.form.addRow("", self.grouped)
        self.form.addRow("Show", self.split)
        self.form.addRow("From", self.emin)
        self.form.addRow("To", self.emax)
        self.form.addRow("", self.total)

    def compute(self):
        path, _ = QFileDialog.getOpenFileName(self, "LOBSTER file", "",
                                              "LOBSTER (*.lobster *COHPCAR* *COOPCAR* "
                                              "*COBICAR*);;All files (*)")  # fmt: skip
        return self.open(path) if path else None

    def open(self, path):
        self.path = str(path)
        return super().compute()

    def _compute(self):
        from lumacryst.analysis import cohp

        result = cohp.read(self.path)
        self._fill(result)
        return result

    def rows(self, result=None):
        """The rows of the list: groups of equivalent bonds, or every bond."""
        result = result or self.result
        groups = result.groups() if self.grouped.isChecked() else result.bonds
        return [bond for bond, _v, _a in result.table(groups)]

    def _fill(self, result=None) -> None:
        result = result or self.result
        if result is None:
            return
        self._order = self.rows(result)
        self.list.blockSignals(True)
        self.list.clear()
        for bond in self._order:
            label = "" if bond.count > 1 else f"{bond.label}: "
            self.list.addItem(f"{label}{bond.name}  {bond.length:.3f} Å  "
                              f"({result.at_fermi(bond):+.3f})")  # fmt: skip
        for row in range(min(3, self.list.count())):
            self.list.item(row).setSelected(True)
        self.list.blockSignals(False)
        if self.result is not None:
            self.summary.setPlainText(self._text())
            self._redraw()

    def _text(self) -> str:
        text = self.result.summary()
        if self.grouped.isChecked() and len(self._order) < len(self.result.bonds):
            lines = [f"{len(self.result.bonds)} bonds in {len(self._order)} groups of "
                     "equivalent ones (value per bond):"]  # fmt: skip
            for group in self._order[:12]:
                lines.append(f"  {group.name:<14} {group.length:6.3f} Å   "
                             f"{self.result.at_fermi(group):+.4f}")  # fmt: skip
            text = "\n".join(lines) + "\n\n" + text
        parts = self.parts()
        if parts:
            how = "shell" if self.split.currentData() == "shell" else "orbital"
            lines = [f"{parts[0].name.rsplit(' ', 1)[0]} by {how}:"]
            for part in sorted(parts, key=lambda p: -abs(self.result.at_fermi(p))):
                lines.append(f"  {part.orbitals:<12} {self.result.at_fermi(part):+.4f}")
            text = "\n".join(lines) + "\n\n" + text
        return text

    def chosen(self):
        rows = sorted({i.row() for i in self.list.selectedIndexes()})
        return [self._order[r] for r in rows] or self._order[:3]

    def parts(self):
        """The orbital pairs of the first selected bond, when that is what is shown."""
        how = self.split.currentData()
        if how == "bond" or self.result is None or not self._order:
            return []
        bond = self.chosen()[0]
        if how == "shell" or bond.count > 1:  # a group has no common p_x
            return bond.by_shell() if bond.count == 1 else list(bond.parts)
        return list(bond.parts)

    def _redraw(self) -> None:
        if self.result is not None:
            self.summary.setPlainText(self._text())
            self._draw()
            self.canvas.draw_idle()

    def _draw(self) -> None:
        parts = self.parts()
        plots.draw_cohp(self.figure, self.result, parts or self.chosen(), self.emin.value(),
                        self.emax.value(), self.total.isChecked() and not parts,
                        limit=12 if parts else 6)  # fmt: skip

    def export_data(self, path):
        """Energy and each chosen bond's curve and running integral, as CSV."""
        if self.result is None:
            return None
        bonds = self.chosen()
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["E-EF_eV", *[f"{b.name}_{s}" for b in bonds
                                     for s in range(self.result.nspin)]])  # fmt: skip
            for k, e in enumerate(self.result.energies):
                w.writerow([e, *[b.values[s][k] for b in bonds
                                 for s in range(self.result.nspin)]])  # fmt: skip
        return path


# ======================================================================== K07
EXAMPLE_PHASES = """# formula   total energy in eV for that formula   (or: per atom, then /atom)
Li      -1.90
Fe      -8.31
O2      -9.86
Li2O    -14.31
FeO     -15.60
Fe2O3   -38.20
LiFeO2  -27.60
"""
EXAMPLE_POURBAIX = """# formula   ΔG°f in eV   solid | ion       (zinc, from tables)
Zn        0.000    solid
ZnO      -3.322    solid
Zn[2+]   -1.525    ion
HZnO2[-] -4.737    ion
ZnO2[2-] -3.982    ion
"""


class PhaseWindow(_FigureWindow):
    title = "Phase Diagram"

    def __init__(self, main=None):
        super().__init__(main)
        self.kind = QComboBox()
        self.kind.addItem("Phase diagram (convex hull)", "phase")
        self.kind.addItem("Pourbaix diagram (potential against pH)", "pourbaix")
        self.kind.currentIndexChanged.connect(self._kind_changed)
        self.text = QPlainTextEdit(EXAMPLE_PHASES)
        self.text.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self.text.setMinimumHeight(200)
        self.concentration = QDoubleSpinBox()
        self.concentration.setDecimals(8)
        self.concentration.setRange(1e-8, 10.0)
        self.concentration.setValue(1e-6)
        self.concentration.setSuffix(" mol/L")
        self.fetch = QPushButton("Fetch from the Materials Project…")
        self.fetch.setToolTip("Asks the Materials Project for the solids and ions of the "
                              "elements you name, with your API key. Nothing is sent until "
                              "you press this.")  # fmt: skip
        self.fetch.clicked.connect(lambda: self.fetch_dialog())
        self.elements = QLineEdit()
        self.elements.setPlaceholderText("elements for the fetch: Fe Cr")
        self.form.addRow("Diagram", self.kind)
        self.form.addRow(self.text)
        self.form.addRow("Ions at", self.concentration)
        self.form.addRow(self.elements)
        self.form.addRow(self.fetch)
        self.hint = QLabel()
        self.hint.setWordWrap(True)
        self.left.addWidget(self.hint)
        self._fetched = None
        self._kind_changed()

    def _kind_changed(self, *_):
        pourbaix = self.kind.currentData() == "pourbaix"
        for w in (self.concentration, self.fetch, self.elements):
            w.setVisible(pourbaix)
        self._fetched = None
        self.text.setPlainText(EXAMPLE_POURBAIX if pourbaix else EXAMPLE_PHASES)
        self.hint.setText(theme.span(
            "Free energies of formation from the elements (ΔG°f, as thermochemical tables "
            "list them) for each solid and ion; ions with their charge, Zn[2+]. Or fetch "
            "the Materials Project's set for some elements." if pourbaix else
            "Every compound with its energy from the same method and settings, and each "
            "element on its own: formation energies are measured from the elements. The "
            "example numbers are made up."))  # fmt: skip

    def fetch_dialog(self):
        from lumacryst.analysis import phase

        wanted = self.elements.text().replace(",", " ").split()
        if not wanted:
            self.summary.setPlainText("Name the elements to fetch, for example: Fe Cr")
            return None
        try:
            self._fetched = phase.pourbaix_from_materials_project(wanted)
        except phase.PhaseError as e:
            self.summary.setPlainText(str(e))
            return None
        self.text.setPlainText(f"# {len(self._fetched)} entries from the Materials Project "
                               f"for {' '.join(wanted)}")  # fmt: skip
        return self.compute()

    def _compute(self):
        from lumacryst.analysis import phase

        if self.kind.currentData() == "phase":
            return phase.phase_diagram(phase.parse_entries(self.text.toPlainText()))
        if self._fetched is not None:
            return phase.pourbaix(self._fetched, self.concentration.value())
        rows = []
        for number, raw in enumerate(self.text.toPlainText().splitlines(), 1):
            words = raw.split("#")[0].split()
            if not words:
                continue
            if len(words) != 3 or words[2].lower() not in ("solid", "ion"):
                raise phase.PhaseError(f"line {number}: expected a formula, an energy and "
                                       f"solid or ion, got {raw!r}")  # fmt: skip
            try:
                rows.append((words[0], float(words[1]), words[2].lower()))
            except ValueError as e:
                raise phase.PhaseError(f"line {number}: {words[1]!r} is not an energy") from e
        return phase.pourbaix(phase.pourbaix_entries(rows), self.concentration.value())

    def _draw(self) -> None:
        if self.kind.currentData() == "phase":
            plots.draw_phase_diagram(self.figure, self.result)
        else:
            plots.draw_pourbaix(self.figure, self.result)


# ======================================================================== H10
class LeedWindow(_FigureWindow):
    title = "LEED Pattern"
    note = ("Where the spots are at normal incidence (kinematic): large spots are the "
            "substrate's, small ones the superstructure's. Brightness is not computed. "
            "The meshes are read off the open slab: its bottom layers give the substrate, "
            "the whole slab the surface.")  # fmt: skip

    def __init__(self, main=None):
        super().__init__(main)
        self.data = None
        self.energy = _spin(5.0, 1000.0, 100.0, 5.0, " eV", 1)
        self.screen = _spin(10.0, 90.0, 60.0, 5.0, "°", 0)
        self.matrix = QLineEdit()
        self.matrix.setPlaceholderText("from the slab; or m11 m12 m21 m22, e.g. 2 0 0 2")
        self.domains = QCheckBox("Superpose the rotated and mirrored domains")
        self.domains.setChecked(True)
        self.labels = QCheckBox("Label the spots")
        self.labels.setChecked(True)
        for w in (self.energy, self.screen):
            w.valueChanged.connect(lambda _v: self._again())
        for w in (self.domains, self.labels):
            w.toggled.connect(lambda _on: self._again())
        self.form.addRow("Beam energy", self.energy)
        self.form.addRow("Screen half-angle", self.screen)
        self.form.addRow("Surface mesh", self.matrix)
        self.form.addRow("", self.domains)
        self.form.addRow("", self.labels)

    def set_data(self, data) -> None:
        self.data = data

    def _again(self) -> None:
        if self.result is not None:
            self.compute()

    def _compute(self):
        from lumacryst.analysis import leed

        if self.data is None or self.data.structure is None:
            raise leed.LeedError("Open or build a slab first.")
        substrate, matrix, order = leed.meshes_of_slab(self.data.structure)
        typed = self.matrix.text().replace(",", " ").split()
        if typed:
            try:
                matrix = np.array([float(x) for x in typed]).reshape(2, 2)
            except ValueError as e:
                raise leed.LeedError("the matrix is four numbers: m11 m12 m21 m22") from e
        on = self.domains.isChecked()
        return leed.pattern(substrate, matrix, self.energy.value(), self.screen.value(),
                            symmetry=order if on else 1, mirror=on)  # fmt: skip

    def _draw(self) -> None:
        plots.draw_leed(self.figure, self.result, self.labels.isChecked())


# ======================================================================== D12
class GeneticWindow(_FigureWindow):
    title = "Genetic Algorithm"
    button = "Search"
    note = ("Searches for the lowest-energy arrangement of the elements over the selected "
            "atoms (all atoms when none are selected), keeping the composition. It finds "
            "low orderings, not provably the lowest. The energies are the calculator's: "
            "EMT is rough; a machine-learned potential is better if you have one.")  # fmt: skip

    def __init__(self, main=None):
        super().__init__(main)
        from lumacryst.analysis import calculators

        self.data = None
        self.calculator = QComboBox()
        for c in calculators.available():
            self.calculator.addItem(c.name, c.key)
        from lumacryst.gui.model_choice import offer_models

        offer_models(self.calculator)
        self.population = _whole(4, 200, 20)
        self.generations = _whole(1, 1000, 30)
        self.mutation = _spin(0.0, 1.0, 0.3, 0.05)
        self.relax = QCheckBox("Relax each candidate briefly (much slower)")
        self.seed = _whole(0, 10**6, 0)
        self.form.addRow("Calculator", self.calculator)
        self.form.addRow("Population", self.population)
        self.form.addRow("Generations", self.generations)
        self.form.addRow("Mutation rate", self.mutation)
        self.form.addRow("", self.relax)
        self.form.addRow("Seed", self.seed)
        self.apply = QPushButton("Apply the Best Ordering")
        self.apply.setEnabled(False)
        self.apply.clicked.connect(lambda: self.apply_best())
        self.buttons.addWidget(self.apply)

    def set_data(self, data) -> None:
        self.data = data
        self.result = None
        self.apply.setEnabled(False)

    def _compute(self):
        from lumacryst.analysis import genetic

        if self.data is None or self.data.structure is None:
            raise genetic.GeneticError("Open or build an alloy first.")
        atoms = self.data.structure.to_ase()
        chosen = sorted(self.main.selection) if self.main is not None else []
        settings = genetic.GeneticSettings(
            population=self.population.value(), generations=self.generations.value(),
            mutation=self.mutation.value(), relax=self.relax.isChecked(),
            calculator=self.calculator.currentData() or "emt", seed=self.seed.value())  # fmt: skip
        indices = chosen or None
        if self.main is None:
            return genetic.search(atoms, indices, settings)
        from lumacryst.gui import loader

        def work(report):
            try:
                return genetic.search(atoms, indices, settings, progress=report)
            except genetic.GeneticCancelled as stopped:
                return stopped.result

        result, error = loader.run_in_background(
            self, work, "Genetic Algorithm", "Searching the orderings…")  # fmt: skip
        if error is not None:
            raise error if isinstance(error, Exception) else ValueError(str(error))
        if result is None:
            raise ValueError("Stopped.")
        self.apply.setEnabled(True)
        return result

    def _draw(self) -> None:
        plots.draw_genetic(self.figure, self.result)

    def apply_best(self) -> bool:
        from lumacryst.pipeline.steps import SetOrdering

        if self.result is None or self.main is None:
            return False
        step = SetOrdering(tuple(self.result.indices), tuple(self.result.best),
                           label="genetic algorithm")  # fmt: skip
        return bool(self.main.apply_step(step))


class AdlayerSearchWindow(_FigureWindow):
    title = "Adlayer Search"
    button = "Search"
    note = ("Searches for the lowest-energy arrangement of a number of adsorbates over "
            "the adsorption sites of the open surface, with a genetic algorithm. It finds "
            "low arrangements, not provably the lowest. Adsorbates sit at a standard "
            "height above their site unless each candidate is relaxed. The energies are "
            "the calculator's: EMT is rough.")  # fmt: skip
    KINDS = (("All sites", ()), ("Hollow sites", ("fcc", "hcp", "3fold", "4fold")),
             ("On-top sites", ("ontop",)), ("Bridge sites", ("bridge",)),
             ("Hollow and bridge sites", ("fcc", "hcp", "3fold", "4fold", "bridge")))  # fmt: skip

    def __init__(self, main=None):
        super().__init__(main)
        from lumacryst.analysis import calculators
        from lumacryst.builders.adsorption import ADSORBATES

        self.data = None
        self.species = QComboBox()
        for name in ADSORBATES:
            self.species.addItem(name, name)
        self.species.setCurrentIndex(max(0, self.species.findData("O")))
        self.count = _whole(1, 500, 2)
        self.kinds = QComboBox()
        for label, kinds in self.KINDS:
            self.kinds.addItem(label, kinds)
        self.kinds.setCurrentIndex(1)
        self.minimum = _spin(0.0, 20.0, 2.0, 0.1, " Å", 2)
        self.calculator = QComboBox()
        for c in calculators.available():
            self.calculator.addItem(c.name, c.key)
        from lumacryst.gui.model_choice import offer_models

        offer_models(self.calculator)
        self.population = _whole(4, 200, 16)
        self.generations = _whole(1, 1000, 25)
        self.relax = QCheckBox("Relax the adsorbates of each candidate (much slower)")
        self.seed = _whole(0, 10**6, 0)
        self.form.addRow("Adsorbate", self.species)
        self.form.addRow("How many", self.count)
        self.form.addRow("On", self.kinds)
        self.form.addRow("At least apart", self.minimum)
        self.form.addRow("Calculator", self.calculator)
        self.form.addRow("Population", self.population)
        self.form.addRow("Generations", self.generations)
        self.form.addRow("", self.relax)
        self.form.addRow("Seed", self.seed)
        self.apply = QPushButton("Place the Best Arrangement")
        self.apply.setEnabled(False)
        self.apply.clicked.connect(lambda: self.apply_best())
        self.buttons.addWidget(self.apply)

    def set_data(self, data) -> None:
        self.data = data
        self.result = None
        self.apply.setEnabled(False)

    def _compute(self):
        from lumacryst.analysis import adlayer_search, genetic

        if self.data is None or self.data.structure is None:
            raise genetic.GeneticError("Open or build a slab or a particle first.")
        structure = self.data.structure
        sites = adlayer_search.candidate_sites(structure, self.kinds.currentData())
        settings = genetic.GeneticSettings(
            population=self.population.value(), generations=self.generations.value(),
            relax=self.relax.isChecked(), calculator=self.calculator.currentData() or "emt",
            seed=self.seed.value())  # fmt: skip
        arguments = (structure.to_ase(), sites, self.species.currentData(), self.count.value(),
                     settings, self.minimum.value())  # fmt: skip
        if self.main is None:
            result = adlayer_search.search(*arguments)
        else:
            from lumacryst.gui import loader

            def work(report):
                try:
                    return adlayer_search.search(*arguments, progress=report)
                except genetic.GeneticCancelled as stopped:
                    return stopped.result

            result, error = loader.run_in_background(
                self, work, "Adlayer Search", "Searching the arrangements…")  # fmt: skip
            if error is not None:
                raise error if isinstance(error, Exception) else ValueError(str(error))
            if result is None:
                raise ValueError("Stopped.")
        self.apply.setEnabled(True)
        return result

    def _draw(self) -> None:
        plots.draw_genetic(self.figure, self.result)

    def apply_best(self) -> bool:
        from lumacryst.pipeline.steps import AddAdlayer

        if self.result is None or self.main is None:
            return False
        placed = self.result.placements()
        step = AddAdlayer(tuple(p[0] for p in placed), tuple(tuple(p[1]) for p in placed),
                          tuple(tuple(p[2]) for p in placed), tuple(p[3] for p in placed),
                          label="genetic algorithm")  # fmt: skip
        done = bool(self.main.apply_step(step))
        if done:
            self.apply.setEnabled(False)
        return done
