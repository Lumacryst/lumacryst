"""Salt Interface window (M13, M14, B38): charges, composition profile, dissolved
alloy atoms and coordination over a run, for a molten salt on an alloy."""

from __future__ import annotations

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from lumacryst.analysis.salt import (
    FORMAL_CHARGES,
    SaltError,
    coordination_series,
    dissolved,
    formal_charges,
    species_profile,
)
from lumacryst.gui.plot_toolbar import PlotToolbar

MAX_FRAMES = 400  # of a long run, this many evenly spaced frames are analysed
SALT_ELEMENTS = {"F", "Cl", "O", "H", "Li", "Na", "K", "Rb", "Cs", "Be", "Mg", "Ca", "Te"}
COLOURS = ("#0072b2", "#d55e00", "#009e73", "#cc79a7", "#e69f00", "#56b4e9", "#000000", "#f0e442")


def parse_charges(text: str) -> dict[str, float]:
    """``"Li: 1, Be: 2, F: -1"`` -> {"Li": 1.0, "Be": 2.0, "F": -1.0}."""
    out: dict[str, float] = {}
    for part in text.replace(";", ",").split(","):
        if not part.strip():
            continue
        name, _, value = part.partition(":")
        try:
            out[name.strip()] = float(value)
        except ValueError as error:
            raise SaltError(f"{part.strip()!r}: write a charge as Element: number") from error
    return out


class SaltWindow(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent, Qt.WindowType.Window)
        self.setWindowTitle("Salt Interface")
        self.resize(980, 640)
        self.main = parent
        self.data = None
        self.result = None  # the last analysis, for tests and for selecting atoms
        self.figure = Figure(figsize=(6.0, 3.8), dpi=100)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.toolbar = PlotToolbar(self.canvas, self)
        self.note = QPlainTextEdit()
        self.note.setReadOnly(True)
        self.note.setMaximumHeight(110)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._charges_tab(), "Charges")
        self.tabs.addTab(self._profile_tab(), "Profile")
        self.tabs.addTab(self._dissolved_tab(), "Dissolved")
        self.tabs.addTab(self._coordination_tab(), "Coordination")
        self.tabs.currentChanged.connect(lambda _i: self.run())
        self.tabs.setMaximumWidth(330)
        right = QVBoxLayout()
        right.addWidget(self.toolbar)
        right.addWidget(self.canvas, 1)
        right.addWidget(self.note)
        lay = QHBoxLayout(self)
        lay.addWidget(self.tabs)
        lay.addLayout(right, 1)

    # ------------------------------------------------------------------ tabs
    def _tab(self, form: QFormLayout, button: QPushButton | None = None) -> QWidget:
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.addLayout(form)
        if button is not None:
            lay.addWidget(button)
        lay.addStretch(1)
        return tab

    def _charges_tab(self) -> QWidget:
        self.charge_text = QLineEdit()
        self.charge_text.setToolTip("Element: charge, separated by commas. Edit before assigning.")
        self.only_selected = QCheckBox("Only the selected atoms")
        self.only_selected.setToolTip(
            "Select the salt first (for example with Select by Expression, z above the "
            "slab), so the alloy's own atoms keep a charge of zero."
        )
        assign = QPushButton("Assign these charges")
        assign.clicked.connect(self.assign_charges)
        self.charge_text.textChanged.connect(lambda _t: self.run())
        self.only_selected.toggled.connect(lambda _on: self.run())
        form = QFormLayout()
        form.addRow("Charges", self.charge_text)
        form.addRow("", self.only_selected)
        return self._tab(form, assign)

    def _profile_tab(self) -> QWidget:
        self.axis = QComboBox()
        for k, name in enumerate("abc"):
            self.axis.addItem(f"along {name}", k)
        self.axis.setCurrentIndex(2)
        self.bin = QDoubleSpinBox()
        self.bin.setRange(0.05, 10.0)
        self.bin.setValue(0.5)
        self.bin.setSuffix(" Å")
        self.axis.currentIndexChanged.connect(lambda _i: self.run())
        self.bin.valueChanged.connect(lambda _v: self.run())
        form = QFormLayout()
        form.addRow("Direction", self.axis)
        form.addRow("Bin width", self.bin)
        return self._tab(form)

    def _dissolved_tab(self) -> QWidget:
        self.alloy = QLineEdit()
        self.alloy.setToolTip("The elements of the alloy, separated by commas or spaces")
        self.margin = QDoubleSpinBox()
        self.margin.setRange(0.5, 30.0)
        self.margin.setValue(2.5)
        self.margin.setSuffix(" Å")
        self.margin.setToolTip("How far above the alloy's first-frame surface counts as left")
        select = QPushButton("Select the dissolved atoms")
        select.clicked.connect(self.select_dissolved)
        self.alloy.textChanged.connect(lambda _t: self.run())
        self.margin.valueChanged.connect(lambda _v: self.run())
        form = QFormLayout()
        form.addRow("Alloy elements", self.alloy)
        form.addRow("Beyond", self.margin)
        return self._tab(form, select)

    def _coordination_tab(self) -> QWidget:
        self.centre = QComboBox()
        self.ligand = QComboBox()
        self.cutoff = QDoubleSpinBox()
        self.cutoff.setRange(0.5, 8.0)
        self.cutoff.setSingleStep(0.1)
        self.cutoff.setValue(2.4)
        self.cutoff.setSuffix(" Å")
        for box in (self.centre, self.ligand):
            box.currentIndexChanged.connect(lambda _i: self.run())
        self.cutoff.valueChanged.connect(lambda _v: self.run())
        form = QFormLayout()
        form.addRow("Around", self.centre)
        form.addRow("Count", self.ligand)
        form.addRow("Within", self.cutoff)
        return self._tab(form)

    # ------------------------------------------------------------------ data
    def set_data(self, data) -> None:
        self.data = data
        s = data.structure if data is not None else None
        elements = sorted(set(s.symbols)) if s is not None else []
        known = [el for el in elements if el in FORMAL_CHARGES]
        widgets = (self.charge_text, self.alloy, self.centre, self.ligand, self.only_selected)
        for w in widgets:
            w.blockSignals(True)
        self.charge_text.setText(", ".join(f"{el}: {FORMAL_CHARGES[el]:g}" for el in known))
        self.alloy.setText(", ".join(el for el in elements if el not in SALT_ELEMENTS))
        self.only_selected.setChecked(bool(getattr(self.main, "selection", None)))
        for box, wanted in ((self.centre, ("Cr", "Be", "Li")), (self.ligand, ("F", "Cl", "O"))):
            box.clear()
            box.addItems(elements)
            for name in wanted:
                if name in elements:
                    box.setCurrentText(name)
                    break
        for w in widgets:
            w.blockSignals(False)
        self.run()

    def frames(self) -> list:
        """The frames to analyse: the run's (thinned if long), or the one structure."""
        if self.data is None or self.data.structure is None:
            return []
        reader = self.data.trajectory
        if reader is None or len(reader) < 2:
            return [self.data.structure.to_ase()]
        stride = max(1, -(-len(reader) // MAX_FRAMES))
        return [reader[k] for k in range(0, len(reader), stride)]

    # ------------------------------------------------------------------ actions
    def charge_report(self):
        s = self.data.structure
        chosen = sorted(self.main.selection) if self.only_selected.isChecked() else None
        table = parse_charges(self.charge_text.text())
        blank = {el: table[el] for el in table}
        atoms = s.to_ase()
        # Only what is typed is charged: an element taken out of the box stays at 0.
        keep = [i for i in (chosen if chosen is not None else range(len(atoms)))
                if atoms[i].symbol in blank]  # fmt: skip
        return formal_charges(atoms, keep, blank)

    def assign_charges(self) -> bool:
        from lumacryst.pipeline.steps import SetProperty

        try:
            report = self.charge_report()
        except SaltError as error:
            self.note.setPlainText(str(error))
            return False
        step = SetProperty("initial_charges", tuple(float(q) for q in report.charges), (), "e")
        return bool(self.main.apply_step(step))

    def select_dissolved(self) -> None:
        if getattr(self.result, "atoms", None):
            self.main.set_selection(self.result.atoms)

    def run(self, *_) -> None:
        """Redo the analysis of the tab that is showing."""
        self.figure.clear()
        self.result = None
        if self.data is None or self.data.structure is None:
            self.note.setPlainText("Open a structure or a trajectory first.")
            self.canvas.draw_idle()
            return
        axes = self.figure.add_subplot(111)
        try:
            (self._charges, self._profile, self._dissolved, self._coordination)[
                self.tabs.currentIndex()
            ](axes)
        except SaltError as error:
            self.figure.clear()
            self.note.setPlainText(str(error))
        self.figure.tight_layout()
        self.canvas.draw_idle()

    def _charges(self, axes) -> None:
        report = self.result = self.charge_report()
        names = list(report.per_element)
        totals = [n * q for n, q in report.per_element.values()]
        axes.bar(names, totals, color=["#d55e00" if t > 0 else "#0072b2" for t in totals])
        axes.axhline(0.0, color="0.4", lw=0.8)
        axes.set_ylabel("Charge carried (e)")
        self.note.setPlainText(
            report.summary() + "\nAssigning writes them as a per-atom property; a LAMMPS "
            "data file saved afterwards uses atom_style charge."
        )

    def _profile(self, axes) -> None:
        frames = self.frames()
        profile = self.result = species_profile(frames, self.axis.currentData(), self.bin.value())
        for k, (element, rho) in enumerate(profile.density.items()):
            axes.plot(profile.centres, rho, label=element, color=COLOURS[k % len(COLOURS)], lw=1.4)
        axes.set_xlabel(f"Height along {'abc'[self.axis.currentData()]} (Å)")
        axes.set_ylabel("Atoms per Å³")
        axes.legend(fontsize=8, ncol=2)
        tops = [
            (el, profile.interface(el)) for el in self.alloy_elements() if el in profile.density
        ]
        where = "; ".join(f"{el} ends at {z:.1f} Å" for el, z in tops if z is not None)
        self.note.setPlainText(f"Averaged over {profile.frames} frame(s). {where}")

    def alloy_elements(self) -> list[str]:
        return [x for x in self.alloy.text().replace(",", " ").split() if x]

    def _dissolved(self, axes) -> None:
        frames = self.frames()
        wanted = set(self.alloy_elements())
        symbols = frames[0].get_chemical_symbols()
        alloy = [i for i, el in enumerate(symbols) if el in wanted]
        if not alloy:
            raise SaltError("Name the alloy's elements: none of those typed are in the structure.")
        result = self.result = dissolved(frames, alloy, margin=self.margin.value())
        axes.plot(np.arange(len(result.counts)) + 1, result.counts, color="#d55e00", lw=1.6)
        axes.set_xlabel("Frame analysed")
        axes.set_ylabel("Alloy atoms in the salt")
        self.note.setPlainText(result.summary())

    def _coordination(self, axes) -> None:
        result = self.result = coordination_series(
            self.frames(), self.centre.currentText(), self.ligand.currentText(), self.cutoff.value()
        )
        axes.plot(np.arange(len(result.mean)) + 1, result.mean, color="#0072b2", lw=1.6)
        axes.set_xlabel("Frame analysed")
        axes.set_ylabel(f"{result.ligand} around {result.centre}")
        shares = ", ".join(f"{cn}: {100 * f:.0f}%" for cn, f in result.histogram.items())
        self.note.setPlainText(f"{result.summary()}\nCoordination numbers: {shares}")
