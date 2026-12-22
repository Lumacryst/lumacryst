"""Radiation damage (R37-R40): the recoil dialog and the cascade window."""

from __future__ import annotations

import contextlib
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from lumacryst.analysis import radiation as rad
from lumacryst.gui import theme
from lumacryst.gui.builder_dialogs import _BuilderDialog, _ispin, _spin
from lumacryst.gui.plot_toolbar import PlotToolbar

FIGURE_FILTER = "PNG image (*.png);;PDF (*.pdf);;SVG (*.svg)"
UNITS = (("eV", 1.0), ("keV", 1.0e3), ("MeV", 1.0e6))


def _energy_row(value: float, unit: str = "keV"):
    """A number and its unit; returns (row layout, spin box, combo box)."""
    number = _spin(0.0, 1.0e6, value, 1.0, "", 4)
    units = QComboBox()
    for name, size in UNITS:
        units.addItem(name, size)
    units.setCurrentIndex(max(0, units.findText(unit)))
    row = QHBoxLayout()
    row.addWidget(number, 1)
    row.addWidget(units)
    return row, number, units


class DumpSpeciesDialog(_BuilderDialog):
    """Which element each atom type of a LAMMPS dump is, when the dump does not say."""

    def __init__(self, name: str, types, guess: dict[int, str] | None = None, parent=None):
        super().__init__("Elements of the Atom Types", parent)
        self.types = [int(t) for t in types]
        guess = guess or {}
        intro = QLabel(theme.span(
            f"{name} gives atom types but no element names. Say which element each type "
            "is; LumaCryst remembers the choice for this file."
            + (" Filled in from the LAMMPS files in the same folder." if guess else "")
        ))  # fmt: skip
        intro.setWordWrap(True)
        self.form.addRow(intro)
        self.boxes: dict[int, QLineEdit] = {}
        for t in self.types:
            box = QLineEdit(guess.get(t, ""))
            box.setPlaceholderText("e.g. Fe")
            box.setMaxLength(2)
            box.textChanged.connect(self._update)
            self.boxes[t] = box
            self.form.addRow(f"Type {t}", box)
        self._update()

    def species(self) -> dict[int, str]:
        return {t: box.text() for t, box in self.boxes.items()}

    def _update(self, *_) -> None:
        from lumacryst.io.trajectory import TrajectoryError, check_species

        try:
            named = check_species(self.species(), self.types)
        except TrajectoryError as error:
            self._show(False, str(error))
            return
        self._show(True, ", ".join(f"type {t} = {s}" for t, s in named.items()))


class CascadeInputsDialog(_BuilderDialog):
    """LAMMPS inputs for the cascade started by Recoil Atom (R41)."""

    STYLES = (("EAM, setfl (eam/alloy)", "eam/alloy"), ("EAM, Finnis-Sinclair (eam/fs)",
              "eam/fs"), ("MEAM", "meam"), ("Tersoff", "tersoff"),
              ("Stillinger-Weber", "sw"), ("Type the lines myself", "custom"))  # fmt: skip

    def __init__(self, structure, parent=None, folder: str | Path | None = None):
        super().__init__("Cascade Inputs", parent)
        from lumacryst.io import cascade_inputs as ci

        self.structure = structure
        self.atoms = structure.to_ase()
        self.style = QComboBox()
        for label, key in self.STYLES:
            self.style.addItem(label, key)
        self.potential = QLineEdit()
        self.potential.setPlaceholderText("e.g. Fe_2.eam.fs, as LAMMPS will find it")
        self.custom = QLineEdit()
        self.custom.setPlaceholderText("pair_style ...; pair_coeff ... (separate lines with ;)")
        self.order = QLineEdit(" ".join(ci.type_order(self.atoms)))
        self.order.setToolTip("The elements in LAMMPS type order, as the potential file "
                              "lists them on the pair_coeff line")  # fmt: skip
        self.zbl = QCheckBox("Add ZBL repulsion at short range")
        self.zbl.setToolTip("Most potentials made for cascades already have a stiffened "
                            "core; this adds pair_style zbl, switched off between the two "
                            "distances, for one that does not")  # fmt: skip
        self.inner = _spin(0.1, 5.0, 1.0, 0.1, " Å", 2)
        self.outer = _spin(0.2, 6.0, 2.0, 0.1, " Å", 2)
        zbl = QHBoxLayout()
        for w in (self.zbl, QLabel("from"), self.inner, QLabel("to"), self.outer):
            zbl.addWidget(w)
        self.temperature = _spin(0.0, 5000.0, 300.0, 10.0, " K", 1)
        self.border = _spin(1.0, 50.0, 5.0, 0.5, " Å", 2)
        self.damping = _spin(0.01, 10.0, 0.1, 0.05, " ps", 3)
        self.run_time = _spin(0.1, 1000.0, 10.0, 1.0, " ps", 2)
        self.dump_every = _spin(0.001, 100.0, 0.1, 0.05, " ps", 3)
        self.max_step = _spin(0.0001, 0.01, 0.002, 0.0005, " ps", 4)
        self.stopping = QLineEdit()
        self.stopping.setPlaceholderText("none")
        self.stopping.setToolTip("A table of electronic stopping power (eV/Å) against energy "
                                 "(eV), one column per atom type, for fix "
                                 "electron/stopping; for example from SRIM")  # fmt: skip
        self.cutoff = _spin(0.0, 1000.0, 10.0, 1.0, " eV", 1)
        self.folder = QLineEdit(str(folder) if folder else str(Path.home() / "cascade"))
        browse = QPushButton("Browse…")
        browse.clicked.connect(lambda: self.choose_folder())
        where = QHBoxLayout()
        where.addWidget(self.folder, 1)
        where.addWidget(browse)
        self.form.addRow("Potential", self.style)
        self.form.addRow("Potential file", self.potential)
        self.form.addRow("Custom lines", self.custom)
        self.form.addRow("Type order", self.order)
        self.form.addRow("", zbl)
        self.form.addRow("Border thermostat", self.temperature)
        self.form.addRow("Border thickness", self.border)
        self.form.addRow("Damping time", self.damping)
        self.form.addRow("Run for", self.run_time)
        self.form.addRow("A frame every", self.dump_every)
        self.form.addRow("Longest time step", self.max_step)
        self.form.addRow("Electronic stopping table", self.stopping)
        self.form.addRow("Stopping below", self.cutoff)
        self.form.addRow("Folder", where)
        for box in (self.inner, self.outer, self.temperature, self.border, self.damping,
                    self.run_time, self.dump_every, self.max_step, self.cutoff):  # fmt: skip
            box.valueChanged.connect(self._update)
        for line in (self.potential, self.custom, self.order, self.stopping, self.folder):
            line.textChanged.connect(self._update)
        self.style.currentIndexChanged.connect(self._update)
        self.zbl.toggled.connect(self._update)
        self._update()

    def choose_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Folder for the cascade inputs",
                                                  self.folder.text())  # fmt: skip
        if folder:
            self.folder.setText(folder)

    def settings(self):
        from lumacryst.io import cascade_inputs as ci

        return ci.CascadeSettings(
            potential=self.potential.text().strip(), pair_style=self.style.currentData(),
            custom_lines="\n".join(x.strip() for x in self.custom.text().split(";")),
            elements=tuple(self.order.text().split()), zbl=self.zbl.isChecked(),
            zbl_inner=self.inner.value(), zbl_outer=self.outer.value(),
            temperature=self.temperature.value(), border=self.border.value(),
            damping=self.damping.value(), run_time=self.run_time.value(),
            dump_every=self.dump_every.value(), max_step=self.max_step.value(),
            stopping_table=self.stopping.text().strip(), stopping_cutoff=self.cutoff.value(),
        )  # fmt: skip

    def _update(self, *_) -> None:
        from lumacryst.io import cascade_inputs as ci

        custom = self.style.currentData() == "custom"
        self.custom.setEnabled(custom)
        self.potential.setEnabled(not custom)
        self.zbl.setEnabled(not custom)
        for w in (self.inner, self.outer):
            w.setEnabled(self.zbl.isChecked() and not custom)
        self.cutoff.setEnabled(bool(self.stopping.text().strip()))
        if not self.folder.text().strip():
            self._show(False, "Choose a folder for the inputs")
            return
        try:
            s = self.settings()
            ci.write_check(self.atoms, s)
            dt = ci.first_step(self.atoms, s)
        except ci.CascadeInputError as error:
            self._show(False, str(error))
            return
        self._show(True, f"First time step {dt * 1000:.3g} fs. Writes {ci.DATA_NAME} and "
                         f"{ci.SCRIPT_NAME}; the frames go to {ci.DUMP_NAME} with element "
                         "names, ready for Cascade Damage.")  # fmt: skip

    def write(self):
        from lumacryst.io import cascade_inputs as ci

        return ci.write(self.atoms, Path(self.folder.text().strip()).expanduser(),
                        self.settings())  # fmt: skip


class RecoilDialog(_BuilderDialog):
    """A primary knock-on atom: which atom, how much energy, which way (R37)."""

    def __init__(self, structure, parent=None, atom: int | None = None):
        super().__init__("Recoil Atom", parent)
        self.structure = structure
        n = len(structure)
        self.atom = _ispin(1, max(1, n), 1)
        self.atom.setValue((self.central_atom() if atom is None else int(atom)) + 1)
        self.atom.setToolTip("The primary knock-on atom. It starts as the selected atom, or "
                             "the atom nearest the middle of the cell.")  # fmt: skip
        energy, self.energy, self.unit = _energy_row(1.0, "keV")
        self.frame = QComboBox()
        self.frame.addItem("Crystal direction [u v w]", True)
        self.frame.addItem("Cartesian x y z", False)
        self.components = [_spin(-1000.0, 1000.0, v, 1.0, "", 4) for v in (1.0, 3.0, 5.0)]
        direction = QHBoxLayout()
        for box in self.components:
            direction.addWidget(box)
        random = QPushButton("Random")
        random.setToolTip("A direction drawn evenly over the sphere")
        random.clicked.connect(lambda: self.random_direction())
        direction.addWidget(random)
        self.keep = QCheckBox("Add to the velocity the atom already has")
        self.keep.setChecked(True)
        self.form.addRow("Atom", self.atom)
        self.form.addRow("Recoil energy", energy)
        self.form.addRow("Direction", self.frame)
        self.form.addRow("", direction)
        self.form.addRow("", self.keep)
        note = QLabel(theme.span(
            "A direction off the close-packed rows, such as [1 3 5], avoids channelling. "
            "Save the structure with its velocities (LAMMPS data or extended XYZ) to run "
            "the cascade."
        ))  # fmt: skip
        note.setWordWrap(True)
        self.form.addRow(note)
        for box in (self.atom, self.energy, *self.components):
            box.valueChanged.connect(self._update)
        self.unit.currentIndexChanged.connect(self._update)
        self.frame.currentIndexChanged.connect(self._update)
        self.keep.toggled.connect(self._update)
        self._update()

    def central_atom(self) -> int:
        s = self.structure
        if not len(s):
            return 0
        positions = np.asarray(s.positions, float)
        middle = (np.asarray(s.cell, float).sum(axis=0) / 2 if s.has_cell
                  else positions.mean(axis=0))  # fmt: skip
        return int(np.argmin(np.linalg.norm(positions - middle, axis=1)))

    def random_direction(self, seed: int | None = None) -> None:
        v = np.random.default_rng(seed).normal(size=3)
        v /= np.linalg.norm(v)
        self.frame.setCurrentIndex(self.frame.findData(False))
        for box, value in zip(self.components, v, strict=True):
            box.setValue(float(value))

    def params(self) -> dict:
        return {
            "atom": int(self.atom.value()) - 1,
            "energy": float(self.energy.value()) * float(self.unit.currentData()),
            "direction": tuple(round(float(b.value()), 6) for b in self.components),
            "crystal": bool(self.frame.currentData()),
            "keep_thermal": self.keep.isChecked(),
        }

    def _update(self, *_) -> None:
        p = self.params()
        try:
            _atoms, report = rad.set_recoil(
                self.structure.to_ase(), p["atom"], p["energy"], p["direction"],
                crystal=p["crystal"], keep_thermal=p["keep_thermal"],
            )  # fmt: skip
        except rad.RadiationError as error:
            self._show(False, str(error))
            return
        self._show(p["energy"] > 0, report.summary().replace("\n", "<br>"))


class CascadeWindow(QWidget):
    """Defects through a cascade (R38), the clusters they form (R39), and
    displacements per atom from the standard formulas (R40)."""

    def __init__(self, main=None):
        super().__init__(main, Qt.WindowType.Window)
        self.main = main
        self.setWindowTitle("Cascade Damage")
        self.resize(1040, 640)
        self.series = None
        self.clusters = None
        self.report = None
        self._stop = False
        self.tabs = QTabWidget()
        self.tabs.addTab(self._defects_tab(), "Defects in the Run")
        self.tabs.addTab(self._dpa_tab(), "Displacements per Atom")
        lay = QVBoxLayout(self)
        lay.addWidget(self.tabs)

    # ---------------------------------------------------------------- defects (R38, R39)
    def _defects_tab(self) -> QWidget:
        self.reference = QComboBox()
        self.reference.addItem("The first frame of the run", "frame")
        self.reference.addItem("A structure file (the perfect crystal)", "file")
        self.path = QLineEdit()
        self.path.setPlaceholderText("the crystal before the cascade")
        browse = QPushButton("Browse…")
        browse.clicked.connect(lambda: self.browse())
        file_row = QHBoxLayout()
        file_row.addWidget(self.path, 1)
        file_row.addWidget(browse)
        self.first, self.last, self.stride = _ispin(1, 1, 1), _ispin(1, 1, 1), _ispin(1, 100000, 1)
        frames = QHBoxLayout()
        for w in (self.first, QLabel("to"), self.last, QLabel("every"), self.stride):
            frames.addWidget(w)
        self.dt = _spin(0.0, 1.0e9, 0.0, 1.0, " fs", 4)
        self.dt.setSpecialValueText("not known")
        self.dt.setToolTip("Time between two frames of the file, for a time axis. With a "
                           "variable time step, leave it: the axis is then the frame.")  # fmt: skip
        self.cutoff = _spin(0.5, 20.0, 3.5, 0.1, " Å", 2)
        self.cutoff.setToolTip(
            "Defects closer than this are one cluster. It starts between the second and "
            "third neighbour shells of the reference."
        )
        self.log_time = QCheckBox("Logarithmic time axis")
        form = QFormLayout()
        form.addRow("Reference", self.reference)
        form.addRow("", file_row)
        form.addRow("Frames", frames)
        form.addRow("Time between frames", self.dt)
        form.addRow("Cluster cutoff", self.cutoff)
        form.addRow("", self.log_time)
        self.run_button = QPushButton("Count Defects")
        self.run_button.clicked.connect(lambda: self.compute())
        self.stop_button = QPushButton("Stop")
        self.stop_button.setEnabled(False)
        self.stop_button.clicked.connect(lambda: self.stop())
        self.select_button = QPushButton("Select Interstitial Atoms")
        self.select_button.setToolTip(
            "Select, in the frame that is shown, the atoms that share a site of the "
            "reference with another atom"
        )
        self.select_button.clicked.connect(lambda: self.select_interstitials())
        run = QHBoxLayout()
        run.addWidget(self.run_button)
        run.addWidget(self.stop_button)
        self.progress = QProgressBar()
        self.progress.setVisible(False)
        self.summary = QLabel("")
        self.summary.setWordWrap(True)
        self.summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        save_fig = QPushButton("Save Figure…")
        save_fig.clicked.connect(lambda: self.figure_dialog())
        save_data = QPushButton("Export Data…")
        save_data.clicked.connect(lambda: self.data_dialog())
        exports = QHBoxLayout()
        exports.addWidget(save_fig)
        exports.addWidget(save_data)
        note = QLabel(theme.span(
            "An atom belongs to the nearest site of the reference crystal. A site with no "
            "atom is a vacancy; each atom beyond the first on a site is an interstitial. "
            "The clusters are those of the last frame analysed."
        ))  # fmt: skip
        note.setWordWrap(True)
        left = QVBoxLayout()
        left.addLayout(form)
        left.addLayout(run)
        left.addWidget(self.progress)
        left.addWidget(self.summary, 1)
        left.addWidget(self.select_button)
        left.addLayout(exports)
        left.addWidget(note)
        panel = QWidget()
        panel.setLayout(left)
        panel.setFixedWidth(390)
        self.figure = Figure(figsize=(6, 5), dpi=100, layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.figure)
        right = QVBoxLayout()
        right.addWidget(PlotToolbar(self.canvas, self))
        right.addWidget(self.canvas, 1)
        page = QWidget()
        lay = QHBoxLayout(page)
        lay.addWidget(panel)
        lay.addLayout(right, 1)
        self.reference.currentIndexChanged.connect(self._sync)
        self.log_time.toggled.connect(lambda *_: self.draw())
        return page

    def _sync(self, *_) -> None:
        self.path.setEnabled(self.reference.currentData() == "file")

    def browse(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Reference Crystal")
        if path:
            self.path.setText(path)
            self.reference.setCurrentIndex(self.reference.findData("file"))

    @property
    def n_frames(self) -> int:
        doc = self.main.document if self.main is not None else None
        return int(doc.n_frames) if doc is not None else 0

    def set_data(self, data) -> None:
        self.series, self.clusters = None, None
        n = max(1, self.n_frames)
        for box in (self.first, self.last):
            box.setRange(1, n)
        self.first.setValue(1)
        self.last.setValue(n)
        self.stride.setValue(max(1, n // 400))
        step = data.metadata.get("timestep_fs") if data is not None else None
        self.dt.setValue(float(step) if step else 0.0)
        self.reference.setCurrentIndex(0 if n > 1 else 1)
        self._sync()
        self.summary.setText("" if n > 1 else "One structure: name the perfect crystal as "
                             "the reference to count its defects.")  # fmt: skip
        self.figure.clear()
        self.canvas.draw_idle()
        if data is not None and data.structure is not None and len(data.structure):
            symbols = data.structure.to_ase().get_chemical_symbols()
            common = max(set(symbols), key=symbols.count)
            self.element.setText(common)
            self._element_changed()
            with contextlib.suppress(Exception):  # no reference yet: it keeps its value
                self.cutoff.setValue(rad.suggested_cluster_cutoff(self._reference()))

    def _reference(self):
        if self.reference.currentData() == "file":
            from lumacryst.io.readers import read_structure

            path = self.path.text().strip()
            if not path:
                raise rad.RadiationError("name the file of the reference crystal")
            if not Path(path).is_file():
                raise rad.RadiationError(f"there is no file {path}")
            return read_structure(path).structure
        if self.main is None or self.main.document is None:
            raise rad.RadiationError("open the run first")
        return self.main.document.frame_data(0).structure

    def stop(self) -> None:
        self._stop = True

    def compute(self):
        if self.main is None or self.main.document is None:
            return None
        doc = self.main.document
        frames = list(range(self.first.value() - 1, self.last.value(), self.stride.value()))
        self._stop = False
        try:
            reference = self._reference()
            lattice = rad.SiteLattice(reference)
            if not frames:
                raise rad.RadiationError("there are no frames in that range")
        except (rad.RadiationError, OSError, ValueError) as error:
            self._fail(error)
            return None
        self.run_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self.progress.setRange(0, len(frames))
        self.progress.setValue(0)
        self.progress.setVisible(True)
        done: list[int] = []
        last = None

        class Stopped(Exception):
            pass

        def structures():
            nonlocal last
            for frame in frames:
                if self._stop:
                    raise Stopped
                last = doc.frame_data(frame).structure
                done.append(frame)
                yield last

        def progress(count: int) -> None:
            self.progress.setValue(count)
            QApplication.processEvents()

        try:
            try:
                self.series = rad.frenkel_pairs(
                    lattice, structures(), timestep=self.dt.value() or None, progress=progress
                )
            except Stopped:
                self.series = None
            if self.series is not None:
                self.series.frames = np.asarray(done, int)
            if last is not None and self.series is not None:
                self.clusters = rad.defect_clusters(lattice, lattice.defects(last),
                                                    self.cutoff.value())  # fmt: skip
        except (rad.RadiationError, ValueError) as error:
            self._fail(error)
            return None
        finally:
            self.run_button.setEnabled(True)
            self.stop_button.setEnabled(False)
            self.progress.setVisible(False)
        if self.series is None:
            self.summary.setText("Stopped.")
            return None
        text = self.series.summary()
        if self.clusters is not None:
            text += "\n\n" + self.clusters.summary()
        self.summary.setText(text.replace("\n", "<br>"))
        self.draw()
        if hasattr(self.main, "note_use"):
            self.main.note_use("cascade")
        return self.series

    def _fail(self, error) -> None:
        self.summary.setText(theme.span(str(error), "error"))

    def draw(self) -> None:
        self.figure.clear()
        if self.series is None:
            self.canvas.draw_idle()
            return
        top, bottom = self.figure.subplots(2, 1, height_ratios=(3, 2))
        times = self.series.times
        x = times if times is not None else self.series.frames + 1
        top.plot(x, self.series.vacancies, color="#2a78d6", lw=1.6, label="vacancies")
        if (self.series.vacancies != self.series.interstitials).any():
            top.plot(x, self.series.interstitials, color="#d6542a", lw=1.2, ls="--",
                     label="interstitials")  # fmt: skip
            top.legend(frameon=False)
        top.set_xlabel("Time (ps)" if times is not None else "Frame")
        top.set_ylabel("Frenkel pairs")
        if self.log_time.isChecked() and len(x) > 1 and float(np.max(x)) > 0:
            top.set_xscale("log")
        top.axhline(self.series.surviving, color="0.5", lw=0.8, ls=":")
        if self.clusters is not None:
            width = 0.38
            for kind, shift, colour in (("vacancies", -width / 2, "#2a78d6"),
                                        ("interstitials", width / 2, "#d6542a")):  # fmt: skip
                sizes, counts = self.clusters.histogram(kind)
                if len(sizes):
                    bottom.bar(sizes + shift, counts, width=width, color=colour, label=kind)
            bottom.set_xlabel("Cluster size (defects)")
            bottom.set_ylabel("Clusters")
            if bottom.has_data():
                bottom.legend(frameon=False)
                bottom.xaxis.get_major_locator().set_params(integer=True)
        self.canvas.draw_idle()

    def select_interstitials(self):
        """Select the atoms of the shown frame that share a reference site."""
        if self.main is None or self.main.data is None:
            return None
        try:
            found = rad.frame_defects(self._reference(), self.main.data.structure)
        except (rad.RadiationError, OSError, ValueError) as error:
            self._fail(error)
            return None
        crowded = np.isin(found.site_of_atom, found.interstitial_sites)
        atoms = [int(i) for i in np.flatnonzero(crowded)]
        self.main.set_selection(atoms)
        self.summary.setText(
            f"Shown frame: {found.n_vacancies} vacancies, {found.n_interstitials} "
            f"interstitials; {len(atoms)} atoms on shared sites selected."
        )
        return atoms

    def figure_dialog(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Save Figure", "cascade.png", FIGURE_FILTER)
        if path:
            self.export_figure(path)

    def export_figure(self, path, dpi: int = 300) -> Path:
        figure = self.figure if self.tabs.currentIndex() == 0 else self.dpa_figure
        figure.savefig(path, dpi=dpi, bbox_inches="tight")
        return Path(path)

    def data_dialog(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Export Data", "frenkel_pairs.csv",
                                              "CSV (*.csv)")  # fmt: skip
        if path:
            self.export_data(path)

    def export_data(self, path) -> Path | None:
        if self.series is None:
            self._fail("Count the defects first.")
            return None
        path = Path(path)
        path.write_text(self.series.table(), encoding="utf-8")
        if self.clusters is not None:
            path.with_name(path.stem + "_clusters.csv").write_text(self.clusters.table(),
                                                                   encoding="utf-8")  # fmt: skip
        return path

    # ------------------------------------------------------------------- dpa (R40)
    def _dpa_tab(self) -> QWidget:
        self.element = QLineEdit("Fe")
        self.element.setMaximumWidth(80)
        energy, self.dpa_energy, self.dpa_unit = _energy_row(10.0, "keV")
        self.is_damage = QCheckBox("This is already the damage energy")
        self.is_damage.setToolTip(
            "Nothing is taken off for electronic losses. An MD cascade run without "
            "electronic stopping is started with the damage energy."
        )
        self.threshold = _spin(1.0, 1000.0, 40.0, 1.0, " eV", 1)
        self.b = _spin(-5.0, 0.0, -0.568, 0.01, "", 3)
        self.c = _spin(0.0, 1.0, 0.286, 0.01, "", 3)
        self.use_arc = QCheckBox("arc-dpa with these constants")
        self.use_arc.setChecked(True)
        form = QFormLayout()
        form.addRow("Element", self.element)
        form.addRow("Recoil energy", energy)
        form.addRow("", self.is_damage)
        form.addRow("Threshold E_d", self.threshold)
        form.addRow("", self.use_arc)
        form.addRow("b", self.b)
        form.addRow("c", self.c)
        self.dpa_summary = QLabel("")
        self.dpa_summary.setWordWrap(True)
        self.dpa_summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        note = QLabel(theme.span(
            "NRT: Norgett, Robinson and Torrens (1975), with Lindhard's energy partition. "
            "arc-dpa: Nordlund et al., Nat. Commun. 9 (2018) 1084; b and c are tabulated "
            "for Fe, Ni, Cu, Pd, W and Pt. E_d differs between sources: check it for your "
            "material."
        ))  # fmt: skip
        note.setWordWrap(True)
        left = QVBoxLayout()
        left.addLayout(form)
        left.addWidget(self.dpa_summary, 1)
        left.addWidget(note)
        panel = QWidget()
        panel.setLayout(left)
        panel.setFixedWidth(390)
        self.dpa_figure = Figure(figsize=(6, 5), dpi=100, layout="constrained")
        self.dpa_canvas = FigureCanvasQTAgg(self.dpa_figure)
        right = QVBoxLayout()
        right.addWidget(PlotToolbar(self.dpa_canvas, self))
        right.addWidget(self.dpa_canvas, 1)
        page = QWidget()
        lay = QHBoxLayout(page)
        lay.addWidget(panel)
        lay.addLayout(right, 1)
        self.element.editingFinished.connect(self._element_changed)
        for box in (self.dpa_energy, self.threshold, self.b, self.c):
            box.valueChanged.connect(lambda *_: self.estimate())
        self.dpa_unit.currentIndexChanged.connect(lambda *_: self.estimate())
        self.is_damage.toggled.connect(lambda *_: self.estimate())
        self.use_arc.toggled.connect(lambda *_: self.estimate())
        self.estimate()
        return page

    def _element_changed(self) -> None:
        """Fill in the tabulated constants of the element, when there are any."""
        symbol = self.element.text().strip().capitalize()
        self.element.setText(symbol)
        known = rad.ARC_DPA.get(symbol)
        for box in (self.threshold, self.b, self.c, self.use_arc):
            box.blockSignals(True)
        if known is not None:
            self.threshold.setValue(known[0])
            self.b.setValue(known[1])
            self.c.setValue(known[2])
        self.use_arc.setChecked(known is not None)
        for box in (self.threshold, self.b, self.c, self.use_arc):
            box.blockSignals(False)
        self.estimate()

    def estimate(self):
        """NRT and arc-dpa displacements for the energy typed, and the curves."""
        arc = self.use_arc.isChecked()
        self.b.setEnabled(arc)
        self.c.setEnabled(arc)
        symbol = self.element.text().strip()
        energy = float(self.dpa_energy.value()) * float(self.dpa_unit.currentData())
        try:
            report = rad.displacements(
                energy, symbol, threshold=self.threshold.value(),
                b=self.b.value() if arc else None, c=self.c.value() if arc else None,
                is_damage_energy=self.is_damage.isChecked(),
            )  # fmt: skip
            if not arc:
                report.arc, report.efficiency = None, None
        except rad.RadiationError as error:
            self.report = None
            self.dpa_summary.setText(theme.span(str(error), "error"))
            return None
        self.report = report
        self.dpa_summary.setText(report.summary().replace("\n", "<br>"))
        self._draw_dpa(report, arc)
        return report

    def _draw_dpa(self, report, arc: bool) -> None:
        self.dpa_figure.clear()
        ax = self.dpa_figure.subplots()
        top = max(report.damage * 10, report.threshold * 100)
        damage = np.logspace(np.log10(report.threshold / 2), np.log10(top), 240)
        ax.plot(damage, [rad.nrt(t, report.threshold) for t in damage], color="#2a78d6",
                lw=1.6, label="NRT")  # fmt: skip
        if arc:
            b, c = self.b.value(), self.c.value()
            curve = [rad.arc_dpa(t, report.threshold, b, c) for t in damage]
            ax.plot(damage, curve, color="#d6542a", lw=1.6, label="arc-dpa")
        if report.damage > 0:
            ax.axvline(report.damage, color="0.5", lw=0.8, ls=":")
        ax.set_xscale("log")
        ax.set_yscale("symlog", linthresh=1.0)
        ax.set_ylim(bottom=0.0)
        ax.set_xlabel("Damage energy (eV)")
        ax.set_ylabel("Displacements")
        ax.legend(frameon=False)
        self.dpa_canvas.draw_idle()
