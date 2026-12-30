"""Vibrational DOS (M11), structure factor (M10), rings (N10), surface mesh (E16),
grains (N09) and dislocations (N08).

The two spectra reuse the frame range, figure and export of the RDF and MSD windows.
The three structural analyses put their per-atom result on the structure as a
property when asked (A12), so it can be coloured by, selected by and exported.
"""

from __future__ import annotations

import csv

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from lumacryst.gui import theme
from lumacryst.gui.background import heavy
from lumacryst.gui.md_windows import _AnalysisWindow
from lumacryst.gui.strain_cluster_windows import _store

COLORS = ("#1f5fbf", "#d9822b", "#3f9e5a", "#c0392b", "#8e5bb5", "#b8860b", "#444444")


def _spin(lo, hi, value, step, suffix="", decimals=2) -> QDoubleSpinBox:
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(decimals)
    s.setSingleStep(step)
    s.setValue(value)
    s.setSuffix(suffix)
    return s


# ======================================================================== M11
class VdosWindow(_AnalysisWindow):
    title = "Vibrational Density of States"
    stem = "vdos"
    default_frames = 100_000  # every frame: thinning the frames lowers the Nyquist limit

    def __init__(self, parent=None):
        super().__init__(parent)
        self.dt = _spin(1e-3, 1e6, 1.0, 1.0, " fs", 3)
        self.dt_note = QLabel()
        self.dt_note.setWordWrap(True)
        self.fmax = _spin(0.0, 5000.0, 0.0, 5.0, " THz", 1)
        self.fmax.setSpecialValueText("up to the Nyquist limit")
        self.unit = QComboBox()
        for label, factor in (("THz", 1.0), ("cm⁻¹", 33.35641), ("meV", 4.135668)):
            self.unit.addItem(label, factor)
        self.unit.currentIndexChanged.connect(lambda _i: self.redraw())
        self.form.addRow("Time between frames", self.dt)
        self.form.addRow("", self.dt_note)
        self.form.addRow("Show up to", self.fmax)
        self.form.addRow("Frequency in", self.unit)
        self._layout()

    def set_data(self, data):
        super().set_data(data)
        self.stride.setValue(1)
        step = data.metadata.get("timestep_fs") if data is not None else None
        if step:
            self.dt.setValue(float(step))
            self.dt_note.setText("From the file.")
        else:
            self.dt_note.setText("The file does not say: enter the time between saved "
                                 "frames (timestep × dump interval).")  # fmt: skip

    def _compute(self):
        from lumacryst.analysis.vdos import vdos

        if self.data.trajectory is None:
            raise ValueError("A spectrum needs a trajectory: open an MD run.")
        res = vdos(self.frames(), self.dt.value() * self.stride.value(),
                   max_frequency=self.fmax.value() or None)  # fmt: skip
        self.summary.setPlainText(res.summary())
        return res

    def _draw(self):
        r = self.result
        factor, unit = self.unit.currentData(), self.unit.currentText()
        top, bottom = self.figure.subplots(2, 1)
        for k, (name, g) in enumerate(r.spectra.items()):
            top.plot(r.frequencies * factor, g / factor, label=name, color=COLORS[k % 7],
                     lw=1.6 if name == "all" else 1.1)  # fmt: skip
        top.set_xlabel(f"Frequency ({unit})")
        top.set_ylabel("Density of states")
        top.set_xlim(0, r.frequencies[-1] * factor)
        top.set_ylim(bottom=0)
        top.legend(frameon=False)
        for k, (name, c) in enumerate(r.vacf.items()):
            bottom.plot(r.times / 1000.0, c, label=name, color=COLORS[k % 7], lw=1.1)
        bottom.axhline(0, color="0.6", lw=0.6)
        bottom.set_xlabel("Time (ps)")
        bottom.set_ylabel("Velocity autocorrelation")

    def export_data(self, path):
        r = self.result
        if r is None:
            return None
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["frequency_THz", *r.spectra])
            for k, freq in enumerate(r.frequencies):
                w.writerow([f"{freq:.6f}", *(f"{g[k]:.8g}" for g in r.spectra.values())])
        return path


# ======================================================================== M10
class StructureFactorWindow(_AnalysisWindow):
    title = "Structure Factor"
    stem = "structure-factor"
    default_frames = 20

    def __init__(self, parent=None):
        super().__init__(parent)
        self.what = QComboBox()
        self.what.addItem("Structure factor S(q)", "sq")
        self.what.addItem("Spatial correlation of a property", "corr")
        self.qmax = _spin(1.0, 40.0, 12.0, 1.0, " 1/Å", 1)
        self.weighting = QComboBox()
        self.weighting.addItem("Every atom counts the same", "number")
        self.weighting.addItem("Neutron scattering lengths", "neutron")
        self.partials = QCheckBox("Show the partials")
        self.prop = QComboBox()
        self.rmax = _spin(1.0, 60.0, 10.0, 1.0, " Å", 1)
        self.form.addRow("Compute", self.what)
        self.form.addRow("q max", self.qmax)
        self.form.addRow("Total", self.weighting)
        self.form.addRow("", self.partials)
        self.form.addRow("Property", self.prop)
        self.form.addRow("r max", self.rmax)
        self.what.currentIndexChanged.connect(self._sync)
        self.partials.toggled.connect(lambda _on: self.redraw())
        self._layout()
        self._sync()

    def _sync(self, *_):
        sq = self.what.currentData() == "sq"
        for widget, shown in ((self.qmax, sq), (self.weighting, sq), (self.partials, sq),
                              (self.prop, not sq), (self.rmax, not sq)):  # fmt: skip
            widget.setVisible(shown)
            label = self.form.labelForField(widget)
            if label is not None:
                label.setVisible(shown)

    def set_data(self, data):
        from lumacryst.analysis import properties

        super().set_data(data)
        self.prop.clear()
        if data is not None and data.structure is not None:
            for name in properties.names(data):
                self.prop.addItem(name, name)

    def _compute(self):
        from lumacryst.analysis import properties
        from lumacryst.analysis.structure_factor import spatial_correlation, structure_factor

        if self.what.currentData() == "sq":
            frames, q_max = list(self.frames()), self.qmax.value()
            weighting = self.weighting.currentData()
            res = heavy(self, "Structure factor", lambda: structure_factor(
                frames, q_max, weighting=weighting), sum(map(len, frames)))  # fmt: skip
            self.summary.setPlainText(res.summary())
            return res
        name = self.prop.currentData()
        values = properties.values_of(self.data, name)
        if values is None or np.ndim(values) != 1:
            raise ValueError("Choose a property with one number per atom.")
        res = spatial_correlation(self.data.structure.to_ase(), values, self.rmax.value(),
                                  name=name)  # fmt: skip
        length = res.length()
        text = (f"falls below 1/e at {length:.2f} Å" if np.isfinite(length)
                else "does not fall below 1/e within r max")  # fmt: skip
        self.summary.setPlainText(f"Correlation of {name} between atoms a distance r apart, "
                                  f"for the frame in the view.\nIt {text}.")  # fmt: skip
        return res

    def _draw(self):
        r = self.result
        ax = self.figure.subplots()
        if hasattr(r, "correlation"):
            ax.plot(r.r, r.correlation, color=COLORS[0], lw=1.4)
            ax.axhline(0, color="0.6", lw=0.6)
            ax.set_xlabel("r (Å)")
            ax.set_ylabel(f"Correlation of {r.name}")
            return
        ax.plot(r.q, r.total, color="0.15", lw=1.5, label="total")
        if self.partials.isChecked():
            for k, ((a, b), s) in enumerate(r.partials.items()):
                ax.plot(r.q, s, color=COLORS[k % 7], lw=1.0, label=f"{a}-{b}")
            ax.legend(frameon=False)
        ax.axhline(1, color="0.7", lw=0.6)
        ax.set_xlabel("q (1/Å)")
        ax.set_ylabel("S(q)")
        ax.set_xlim(0, r.q[-1])

    def export_data(self, path):
        r = self.result
        if r is None:
            return None
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            if hasattr(r, "correlation"):
                w.writerow(["r_A", "correlation", "pairs"])
                w.writerows(zip(r.r, r.correlation, r.pairs, strict=True))
            else:
                keys = list(r.partials)
                w.writerow(["q_1/A", "S_total", *(f"S_{a}-{b}" for a, b in keys), "vectors"])
                for k in range(len(r.q)):
                    w.writerow([r.q[k], r.total[k], *(r.partials[key][k] for key in keys),
                                int(r.counts[k])])  # fmt: skip
        return path


# ======================================================================== shared
class _ReportWindow(QWidget):
    """A form, a Compute button, a summary and a row of things to do with the result."""

    title = ""

    def __init__(self, main=None):
        super().__init__(main, Qt.WindowType.Window)
        self.main = main
        self.setWindowTitle(self.title)
        self.resize(560, 460)
        self.result = None
        self.form = QFormLayout()
        self.summary = QLabel("")
        self.summary.setWordWrap(True)
        self.summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.summary.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.compute_button = QPushButton("Compute")
        self.compute_button.clicked.connect(lambda: self.compute())
        self.actions = QHBoxLayout()
        self.actions.addWidget(self.compute_button)
        self.after: list[QPushButton] = []
        self.note = QLabel("")
        self.note.setWordWrap(True)
        self.body = QVBoxLayout(self)
        self.body.addLayout(self.form)
        self.body.addLayout(self.actions)
        self.body.addWidget(self.summary, 1)

    def finish(self, note: str) -> None:
        self.actions.addStretch(1)
        self.note.setText(theme.span(note))
        self.body.addWidget(self.note)

    def button(self, text: str, call) -> QPushButton:
        b = QPushButton(text)
        b.clicked.connect(lambda: call())
        b.setEnabled(False)
        self.after.append(b)
        self.actions.addWidget(b)
        return b

    def set_data(self, data) -> None:
        self.result = None
        self.summary.setText("")
        for b in self.after:
            b.setEnabled(False)

    def structure(self):
        data = self.main.data if self.main is not None else None
        return data.structure if data is not None else None

    def compute(self):
        s = self.structure()
        if s is None:
            return None
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            self.result = self._compute(s)
        except Exception as e:  # shown here, not raised at the user
            self.result = None
            self.summary.setText(theme.span(str(e), "error"))
            return None
        finally:
            QApplication.restoreOverrideCursor()
        self.summary.setText(self.result.summary().replace("\n", "<br>"))
        for b in self.after:
            b.setEnabled(True)
        return self.result


# ======================================================================== N10
class RingsWindow(_ReportWindow):
    title = "Ring Statistics"

    def __init__(self, main=None):
        super().__init__(main)
        self.method = QComboBox()
        self.method.addItem("Primitive rings (cannot be split into smaller ones)", "primitive")
        self.method.addItem("King's shortest-path rings", "king")
        self.max_size = QSpinBox()
        self.max_size.setRange(3, 30)
        self.max_size.setValue(10)
        self.bonds = QComboBox()
        self.bonds.addItem("The bonds drawn in the view", "view")
        self.bonds.addItem("A cutoff distance", "cutoff")
        self.cutoff = _spin(0.5, 8.0, 2.0, 0.05, " Å")
        self.elements = QLineEdit()
        self.elements.setPlaceholderText("all elements (or e.g. Si O)")
        self.form.addRow("Rings", self.method)
        self.form.addRow("Largest ring", self.max_size)
        self.form.addRow("Bonds", self.bonds)
        self.form.addRow("Cutoff", self.cutoff)
        self.form.addRow("Network of", self.elements)
        self.button("Colour by Rings per Atom", self.colour)
        self.size_box = QSpinBox()
        self.size_box.setRange(3, 30)
        self.size_box.setValue(6)
        self.actions.addWidget(self.size_box)
        self.button("Select Rings of This Size", self.select)
        self.finish("Counted once each, through the periodic boundaries. In SiO₂ a ring is "
                    "usually counted in Si atoms: halve the sizes, or give the network as Si "
                    "with a Si–Si cutoff.")  # fmt: skip

    def _compute(self, s):
        from lumacryst.analysis.rings import ring_statistics

        elements = tuple(self.elements.text().replace(",", " ").split())
        bonds = None
        cutoff = self.cutoff.value()
        data = self.main.data
        if self.bonds.currentData() == "view":
            if data.bonds is None or len(data.bonds) == 0:
                raise ValueError("No bonds are drawn: use a cutoff, or set Bond Rules.")
            b = data.bonds
            bonds = (b.pairs[:, 0], b.pairs[:, 1], b.offsets)
            cutoff = None
        atoms, largest, method = s.to_ase(), self.max_size.value(), self.method.currentData()
        return heavy(self, "Rings", lambda: ring_statistics(
            atoms, largest, method, cutoff, elements, bonds), len(atoms))  # fmt: skip

    def colour(self) -> bool:
        if self.result is None:
            return False
        counts = self.result.through_atom(len(self.structure())).astype(float)
        return _store(self.main, "rings", counts)

    def select(self) -> list[int]:
        if self.result is None:
            return []
        size = self.size_box.value()
        atoms = sorted({a for ring in self.result.rings if len(ring) == size for a in ring})
        self.main.set_selection(atoms)
        return atoms


# ======================================================================== E16
class SurfaceWindow(_ReportWindow):
    title = "Surface Mesh"

    def __init__(self, main=None):
        super().__init__(main)
        self.probe = _spin(0.5, 20.0, 2.5, 0.1, " Å")
        self.opacity = _spin(0.1, 1.0, 0.45, 0.05)
        self.form.addRow("Probe radius", self.probe)
        self.form.addRow("Opacity", self.opacity)
        self.show_box = QCheckBox("Draw the surface in the view")
        self.show_box.setChecked(True)
        self.show_box.toggled.connect(lambda _on: self.draw())
        self.form.addRow("", self.show_box)
        self.button("Select Surface Atoms", self.select)
        self.finish("Alpha shape: space a probe sphere of this radius cannot enter is solid. "
                    "The surface runs through the centres of the outermost atoms, so the "
                    "solid volume is a little less than atoms × atomic volume.")  # fmt: skip

    def set_data(self, data) -> None:
        from lumacryst.analysis.surface_mesh import default_probe

        super().set_data(data)
        if data is not None and data.structure is not None and len(data.structure) > 1:
            self.probe.setValue(default_probe(data.structure.to_ase()))

    def _compute(self, s):
        from lumacryst.analysis.surface_mesh import surface_mesh

        result = surface_mesh(s.to_ase(), self.probe.value())
        self.result = result
        self.draw()
        return result

    def draw(self) -> None:
        if self.main is None:
            return
        mesh = self.result if self.show_box.isChecked() else None
        self.main.set_surface_overlay(mesh, self.opacity.value())

    def select(self) -> list[int]:
        if self.result is None:
            return []
        atoms = [int(a) for a in self.result.surface_atoms]
        self.main.set_selection(atoms)
        return atoms

    def closeEvent(self, event) -> None:
        if self.main is not None:
            self.main.set_surface_overlay(None)
        super().closeEvent(event)


# ======================================================================== N09
GRAIN_COLUMNS = ("#", "Atoms", "Diameter (Å)", "Structure", "Orientation (x y z w)")


class GrainsWindow(_ReportWindow):
    title = "Grains"

    def __init__(self, main=None):
        super().__init__(main)
        self.resize(640, 560)
        self.threshold = _spin(0.5, 60.0, 4.0, 0.5, "°", 1)
        self.min_size = QSpinBox()
        self.min_size.setRange(1, 10_000_000)
        self.min_size.setValue(50)
        self.adopt = QCheckBox("Give boundary atoms to the neighbouring grain")
        self.adopt.setChecked(True)
        self.form.addRow("Misorientation threshold", self.threshold)
        self.form.addRow("Smallest grain", self.min_size)
        self.form.addRow("", self.adopt)
        self.button("Colour by Grain", self.colour)
        self.table = QTableWidget(0, len(GRAIN_COLUMNS))
        self.table.setHorizontalHeaderLabels(GRAIN_COLUMNS)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.itemSelectionChanged.connect(self._select_rows)
        self.body.addWidget(self.table, 2)
        self.finish("Orientations from polyhedral template matching, joined where "
                    "neighbours differ by less than the threshold (cubic symmetry allowed "
                    "for). A twin is a grain boundary here.")  # fmt: skip

    def _compute(self, s):
        from lumacryst.analysis.grains import find_grains

        atoms = s.to_ase()
        args = {"threshold": self.threshold.value(), "min_size": self.min_size.value(),
                "adopt": self.adopt.isChecked()}  # fmt: skip
        if self.main is not None and len(atoms) > 3000:
            from lumacryst.gui import loader

            def work(progress):
                return find_grains(atoms, progress=lambda done, total, *_: progress(
                    done, total, "Matching templates"), **args)  # fmt: skip

            result, error = loader.run_in_background(
                self.main, work, "Grains", "Finding the orientation of every atom"
            )
            if error is not None:
                raise error if isinstance(error, Exception) else ValueError(str(error))
            if result is None:
                raise ValueError("Stopped.")
        else:
            result = find_grains(atoms, **args)
        self.result = result
        self._fill()
        return result

    def _fill(self) -> None:
        grains = self.result.grains[:5000]
        self.table.setRowCount(len(grains))
        for r, g in enumerate(grains):
            q = " ".join(f"{v:+.3f}" for v in g.orientation)
            diameter = f"{g.diameter:.1f}" if g.volume > 0 else "—"
            for c, value in enumerate((g.index + 1, g.size, diameter, g.structure, q)):
                item = QTableWidgetItem()
                item.setData(Qt.ItemDataRole.DisplayRole, value)
                self.table.setItem(r, c, item)
        self.table.resizeColumnsToContents()

    def _select_rows(self) -> None:
        if self.result is None or self.main is None:
            return
        rows = {i.row() for i in self.table.selectedIndexes()}
        atoms = [int(a) for r in rows for a in self.result.grains[r].atoms]
        if atoms:
            self.main.set_selection(atoms)

    def colour(self) -> bool:
        if self.result is None:
            return False
        ok = _store(self.main, "grain", self.result.labels.astype(float) + 1.0)
        if ok:
            self.main.set_style(color_map="labels")
        return ok


# ======================================================================== N08
LINE_COLUMNS = (
    "#",
    "Burgers vector",
    "Family",
    "Kind",
    "Length (Å)",
    "Character",
    "Angle (°)",
    "Shape",
    "b in space (Å)",
)
FAMILY_COLOURS = {"½<110>": "#2a6fdb", "½<111>": "#2a9d4a", "<100>": "#d6336c",
                  "<110>": "#e8890c", "½<112>": "#8e5bb5", "<111>": "#b8860b",
                  # fcc partials: Shockley, Frank, stair-rod, Hirth
                  "⅙<112>": "#1a9e77", "⅓<111>": "#00a6d6", "⅙<110>": "#d95f9c",
                  "⅓<100>": "#e6ab02",
                  # hcp: a, c, c + a; Shockley, Frank–Shockley, Frank
                  "⅓<11-20>": "#2a6fdb", "<0001>": "#d6336c", "⅓<11-23>": "#e8890c",
                  "⅓<10-10>": "#1a9e77", "⅙<20-23>": "#d95f9c", "½<0001>": "#00a6d6"}  # fmt: skip


def family_colour(name: str) -> tuple[float, float, float, float]:
    """Colour of a Burgers vector family in the view and the table."""
    from PySide6.QtGui import QColor

    c = QColor(FAMILY_COLOURS.get(name, "#c0392b"))
    return (c.redF(), c.greenF(), c.blueF(), 1.0)


class DislocationsWindow(_ReportWindow):
    title = "Dislocations"

    def __init__(self, main=None):
        super().__init__(main)
        self.resize(680, 600)
        self.lattice = QComboBox()
        for label, value in (("Automatic", None), ("fcc", "fcc"), ("bcc", "bcc"),
                             ("hcp", "hcp"), ("diamond", "diamond")):  # fmt: skip
            self.lattice.addItem(label, value)
        self.constant = _spin(0.0, 20.0, 0.0, 0.01, " Å", 3)
        self.constant.setSpecialValueText("Automatic")
        self.threshold = _spin(0.5, 60.0, 4.0, 0.5, "°", 1)
        self.min_faces = QSpinBox()
        self.min_faces.setRange(1, 10_000)
        self.min_faces.setValue(12)
        self.smooth = QSpinBox()
        self.smooth.setRange(0, 200)
        self.smooth.setValue(12)
        self.radius = _spin(0.05, 5.0, 0.6, 0.05, " Å")
        self.radius.valueChanged.connect(lambda _v: self.draw())
        self.form.addRow("Lattice", self.lattice)
        self.form.addRow("Lattice constant", self.constant)
        self.form.addRow("Grain threshold", self.threshold)
        self.form.addRow("Ignore lines shorter than", self.min_faces)
        self.form.addRow("Smoothing passes", self.smooth)
        self.form.addRow("Line radius", self.radius)
        self.min_faces.setSuffix(" triangles")
        self.show_box = QCheckBox("Draw the lines in the view")
        self.show_box.setChecked(True)
        self.show_box.toggled.connect(lambda _on: self.draw())
        self.form.addRow("", self.show_box)
        self.hide_box = QCheckBox("Hide the atoms of the perfect crystal")
        self.hide_box.setToolTip("Leaves the cores, faults, boundaries and surfaces, so the "
                                 "lines inside the crystal can be seen")  # fmt: skip
        self.hide_box.toggled.connect(lambda _on: self.hide_crystal())
        self.form.addRow("", self.hide_box)
        self.partials = QCheckBox("Tell partial dislocations apart")
        self.partials.setChecked(True)
        self.partials.setToolTip("In fcc, hcp and diamond crystals the partials at stacking "
                                 "faults are found as lines of their own. Off: each "
                                 "dissociated dislocation is one perfect dislocation")  # fmt: skip
        self.form.addRow("", self.partials)
        self._hid: set[int] = set()
        self.button("Export Lines…", self.export_dialog)
        self.table = QTableWidget(0, len(LINE_COLUMNS))
        self.table.setHorizontalHeaderLabels(LINE_COLUMNS)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.body.addWidget(self.table, 2)
        self.finish("A Burgers circuit round every triangle of a triangulation of the atoms, "
                    "in fcc, bcc, hcp and diamond crystals. Burgers vectors are in units of "
                    "the lattice constant, in the crystal's axes (hcp: along a1, a2 and c). "
                    "A dissociated dislocation is drawn as its two partials with the "
                    "stacking fault between them. Make the atoms small or translucent to "
                    "see the lines.")  # fmt: skip

    def _compute(self, s):
        from lumacryst.analysis.dislocation_lines import find_dislocations

        atoms = s.to_ase()
        args = {"lattice": self.lattice.currentData(), "a": self.constant.value() or None,
                "threshold": self.threshold.value(), "min_faces": self.min_faces.value(),
                "smooth": self.smooth.value(), "partials": self.partials.isChecked()}  # fmt: skip
        if self.main is not None and len(atoms) > 2000:
            from lumacryst.gui import loader

            def work(progress):
                return find_dislocations(atoms, progress=lambda done, total, *_: progress(
                    done, total, "Matching templates"), **args)  # fmt: skip

            result, error = loader.run_in_background(
                self.main, work, "Dislocations", "Finding the orientation of every atom"
            )
            if error is not None:
                raise error if isinstance(error, Exception) else ValueError(str(error))
            if result is None:
                raise ValueError("Stopped.")
        else:
            result = find_dislocations(atoms, **args)
        self.result = result
        self._fill()
        self.draw()
        self.hide_crystal()
        return result

    def hide_crystal(self) -> set[int]:
        """Hide the atoms that have the lattice's structure, or show again the ones
        this hid. Returns what is hidden by it now."""
        main = self.main
        if main is None or main.data is None:
            return set()
        wanted: set[int] = set()
        mask = self.result.crystalline if self.result is not None else ()
        if self.hide_box.isChecked() and len(mask) == len(main.data.structure):
            wanted = {int(i) for i in np.nonzero(mask)[0]}
        if wanted != self._hid:
            main.hidden = (main.hidden - self._hid) | wanted
            main.selection -= wanted
            self._hid = wanted
            main.refresh()
            main.update_commands()
        return wanted

    def set_data(self, data) -> None:
        self._hid = set()  # another structure: its hidden atoms are not this window's
        super().set_data(data)

    def _fill(self) -> None:
        from PySide6.QtGui import QColor

        lines = self.result.lines[:5000]
        self.table.setRowCount(len(lines))
        shapes = {"open": "open", "loop": "closed loop", "periodic": "through the cell"}
        for r, line in enumerate(lines):
            vector = " ".join(f"{v:+.3g}" for v in line.burgers)
            space = " ".join(f"{v:+.3f}" for v in line.burgers_lab)
            row = (r + 1, f"[{vector}]", line.family, line.name, round(line.length, 2),
                   line.character, round(line.angle, 1), shapes[line.kind], space)  # fmt: skip
            for c, value in enumerate(row):
                item = QTableWidgetItem()
                item.setData(Qt.ItemDataRole.DisplayRole, value)
                if c == 2:
                    item.setForeground(QColor(FAMILY_COLOURS.get(line.family, "#c0392b")))
                self.table.setItem(r, c, item)
        self.table.resizeColumnsToContents()

    def draw(self) -> None:
        if self.main is None:
            return
        result = self.result if self.show_box.isChecked() else None
        self.main.set_dislocation_overlay(result, self.radius.value())

    def export_dialog(self):
        from PySide6.QtWidgets import QFileDialog

        if self.result is None:
            return None
        path, _ = QFileDialog.getSaveFileName(self, "Export Dislocation Lines",
                                              "dislocations.csv", "CSV (*.csv)")  # fmt: skip
        return self.export_data(path) if path else None

    def export_data(self, path):
        """One row per point of every line: line number, its Burgers vector (in crystal
        axes in units of a, and in the axes of the atoms in Å), family, character,
        length, and the point in Å."""
        if self.result is None:
            return None
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["line", "b1", "b2", "b3", "bx_A", "by_A", "bz_A", "family",
                        "character", "length_A", "x_A", "y_A", "z_A"])  # fmt: skip
            for k, line in enumerate(self.result.lines, 1):
                for x, y, z in line.points:
                    point = (f"{x:.4f}", f"{y:.4f}", f"{z:.4f}")
                    w.writerow(
                        [
                            k,
                            *line.burgers,
                            *(f"{v:.4f}" for v in line.burgers_lab),
                            line.family,
                            line.character,
                            f"{line.length:.4f}",
                            *point,
                        ]
                    )
        return path

    def closeEvent(self, event) -> None:
        if self.main is not None:
            self.main.set_dislocation_overlay(None)
            self.hide_box.setChecked(False)  # shows again what this hid
        super().closeEvent(event)
