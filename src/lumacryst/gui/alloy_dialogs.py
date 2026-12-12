"""Special quasirandom structures and ordering enumeration (B09, B10).

Both make a structure (or many) from the *lattice* of the open one rather than from
its decoration, so what they need is the parent cell, the elements and how large a
cell they may use. Each says what it produced and how good it is, because an SQS that
is not told how close to random it came is not a result, it is a guess.
"""

from __future__ import annotations

import logging

import numpy as np
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QTableWidgetItem,
)

from lumacryst.builders.alloys import (
    DEFAULT_CUTOFFS,
    DEFAULT_STEPS,
    MAX_CANDIDATE_ATOMS,
    AlloyError,
    find_mcsqs,
    mixing_sites,
    orderings,
    parse_composition,
    whole_counts,
)
from lumacryst.gui.builder_dialogs import _BuilderDialog, _ispin, _spin

log = logging.getLogger(__name__)

MAX_TABS = 12


def _elements_from(text: str) -> list[str]:
    return [p.strip() for p in text.replace(",", " ").split() if p.strip()]


ATAT_SETTING = "atat/folder"


class SqsDialog(_BuilderDialog):
    """What to search for (B09). OK starts the search as a background job of the tab;
    the candidates come back in :class:`SqsResultsWindow`."""

    def __init__(self, structure, parent=None):
        super().__init__("Special Quasirandom Structure", parent)
        from lumacryst.core import settings as stored

        self.structure = structure
        present = list(dict.fromkeys(structure.symbols))
        self.composition = QLineEdit(" ".join(present) if len(present) >= 2 else "")
        self.composition.setPlaceholderText("Co Cr Fe Ni   or   Co 1 Cr 1 Fe 2   or   Ni0.75Al0.25")
        self.composition.setToolTip(
            "The elements to mix, each with its share. Shares are relative: 1 1 2 and "
            "0.25 0.25 0.5 are the same. Without numbers the parts are equal"
        )
        self.sites = QComboBox()
        self.sites.addItem("All sites", "")
        if len(present) > 1:
            for symbol in present:
                self.sites.addItem(f"The {symbol} sites only", symbol)
        self.repeat = [_ispin(1, 12, 2) for _ in range(3)]
        repeat_row = QHBoxLayout()
        for w in self.repeat:
            repeat_row.addWidget(w)
        self.pair_cutoff = _spin(2.0, 15.0, DEFAULT_CUTOFFS[0], 0.5, " Å", 1)
        self.triplet_cutoff = _spin(0.0, 12.0, DEFAULT_CUTOFFS[1], 0.5, " Å", 1)
        self.triplet_cutoff.setSpecialValueText("none")
        self.engine = QComboBox()
        self.engine.addItem("Built in (icet, simulated annealing)", "icet")
        self.engine.addItem("ATAT mcsqs (a separate program)", "mcsqs")
        self.count = _ispin(1, 12, 3)
        self.steps = _ispin(100, 1_000_000, DEFAULT_STEPS)
        self.seed = _ispin(0, 100_000, 0)
        self.minutes = _spin(0.1, 1440.0, 5.0, 1.0, " min", 1)
        self.instances = _ispin(1, 64, 3)
        self.atat = QLineEdit(str(stored.get(ATAT_SETTING, "") or ""))
        self.atat.setPlaceholderText("folder holding mcsqs and str2cif; empty: look on the PATH")
        browse = QPushButton("Choose…")
        browse.clicked.connect(lambda: self._choose_atat())
        atat_row = QHBoxLayout()
        atat_row.addWidget(self.atat, 1)
        atat_row.addWidget(browse)
        self.form.addRow("Composition", self.composition)
        self.form.addRow("On", self.sites)
        self.form.addRow("Supercell (repeats of the open cell)", repeat_row)
        self.form.addRow("Pair cutoff", self.pair_cutoff)
        self.form.addRow("Triplet cutoff", self.triplet_cutoff)
        self.form.addRow("Method", self.engine)
        self.form.addRow("Candidates to keep", self.count)
        self.form.addRow("Anneal steps (built in)", self.steps)
        self.form.addRow("Seed (built in)", self.seed)
        self.form.addRow("Search time (ATAT)", self.minutes)
        self.form.addRow("Runs side by side (ATAT)", self.instances)
        self.form.addRow("ATAT folder", atat_row)
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Run")
        for w in (*self.repeat, self.count, self.instances):
            w.valueChanged.connect(self._update)
        for w in (self.sites, self.engine):
            w.currentIndexChanged.connect(self._update)
        for w in (self.composition, self.atat):
            w.textChanged.connect(self._update)
        self._update()

    def _choose_atat(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Folder with ATAT's mcsqs")
        if folder:
            self.atat.setText(folder)

    def settings(self) -> dict:
        """The search as plain values (raises AlloyError when it cannot be run)."""
        composition = parse_composition(self.composition.text())
        cutoffs = [self.pair_cutoff.value()]
        if self.triplet_cutoff.value() > 0:
            cutoffs.append(self.triplet_cutoff.value())
        return dict(
            composition=composition,
            repeat=[w.value() for w in self.repeat],
            cutoffs=cutoffs,
            engine=self.engine.currentData(),
            count=self.count.value(),
            steps=self.steps.value(),
            seed=self.seed.value(),
            minutes=self.minutes.value(),
            instances=max(self.instances.value(), self.count.value()),
            atat=self.atat.text().strip() or None,
            sublattice=self.sites.currentData() or None,
        )

    def _update(self, *_) -> None:
        mcsqs = self.engine.currentData() == "mcsqs"
        for w in (self.steps, self.seed):
            w.setEnabled(not mcsqs)
        for w in (self.minutes, self.instances, self.atat):
            w.setEnabled(mcsqs)
        try:
            wanted = self.settings()
            sites = mixing_sites(self.structure, wanted["sublattice"])
            cells = int(np.prod(wanted["repeat"]))
            counts = whole_counts(wanted["composition"], len(sites) * cells)
            total = len(self.structure) * cells
            if total > MAX_CANDIDATE_ATOMS:
                raise AlloyError(f"{total} atoms is too many for this: use fewer repeats")
            if mcsqs and find_mcsqs(wanted["atat"]) is None:
                raise AlloyError(
                    "ATAT's mcsqs and str2cif were not found"
                    + (" in that folder" if wanted["atat"] else " on the PATH")
                    + ". ATAT is a separate program you install yourself; give its folder "
                    "here, or use the built-in method."
                )
        except AlloyError as e:
            self._show(False, str(e))
            return
        mixed = sum(counts.values())
        held = ", ".join(f"{k} {v} ({100 * v / mixed:.1f} %)" for k, v in counts.items())
        text = f"{total} atoms; the {mixed} mixing sites hold {held}."
        exact = all(abs(counts[k] / mixed - v) < 1e-9 for k, v in wanted["composition"].items())
        if not exact:
            text += " The shares were rounded to whole atoms."
        text += (
            " The search runs in the background of this tab; its progress and a Stop "
            "button are in the status bar."
        )
        self._show(True, text)

    def accept(self) -> None:
        from lumacryst.core import settings as stored

        if self.engine.currentData() == "mcsqs":
            stored.set(ATAT_SETTING, self.atat.text().strip())
        super().accept()


class SqsResultsWindow(QDialog):
    """The candidates of one search, best first: look at each, open the ones wanted."""

    def __init__(self, main, candidates, title: str = ""):
        super().__init__(main)
        from PySide6.QtCore import Qt
        from PySide6.QtWidgets import QAbstractItemView, QFrame, QTableWidget, QVBoxLayout

        from lumacryst.gui.builder_dialogs import PICTURE_SIZE

        self.main = main
        self.candidates = list(candidates)
        self.last_image = None
        self.setWindowTitle(f"SQS Candidates{': ' + title if title else ''}")
        self.table = QTableWidget(len(self.candidates), 7)
        self.table.setHorizontalHeaderLabels(
            ["Rank", "Formula", "Pairs random to", "Orbits matched", "Mean distance", "Score",
             "From"]
        )  # fmt: skip
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        for row, c in enumerate(self.candidates):
            r = c.report
            n = len(r.deviations)
            cells = [
                str(row + 1), c.atoms.get_chemical_formula(),
                f"{r.pair_range:.2f} Å" if n else "not measured",
                f"{r.matched} of {n}" if n else "", f"{r.mean:.4f}" if n else "",
                f"{r.score:.4f}" if r.score is not None else "", c.source,
            ]  # fmt: skip
            for column, text in enumerate(cells):
                self.table.setItem(row, column, QTableWidgetItem(text))
        self.table.resizeColumnsToContents()
        self.picture = QLabel()
        self.picture.setFixedSize(*PICTURE_SIZE)
        self.picture.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.picture.setFrameShape(QFrame.Shape.StyledPanel)
        self.details = QLabel("")
        self.details.setWordWrap(True)
        self.details.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.open_one = QPushButton("Open in a New Tab")
        self.open_one.clicked.connect(lambda: self.open_selected())
        self.open_all = QPushButton("Open All")
        self.open_all.clicked.connect(lambda: self.open_everything())
        close = QPushButton("Close")
        close.clicked.connect(self.close)
        buttons = QHBoxLayout()
        buttons.addWidget(self.open_one)
        buttons.addWidget(self.open_all)
        buttons.addStretch(1)
        buttons.addWidget(close)
        note = QLabel(
            "Ranked the way an SQS is judged: first by how far out the pair correlations are "
            "exactly those of the random alloy, then by how near the rest are (the score; "
            "lower is better). Click a row to see the structure."
        )
        note.setWordWrap(True)
        left = QVBoxLayout()
        left.addWidget(note)
        left.addWidget(self.table, 1)
        left.addLayout(buttons)
        right = QVBoxLayout()
        right.addWidget(self.picture)
        right.addWidget(self.details, 1)
        lay = QHBoxLayout(self)
        lay.addLayout(left, 3)
        lay.addLayout(right, 2)
        self.table.currentCellChanged.connect(self._row_changed)
        self.resize(980, 520)
        if self.candidates:
            self.table.selectRow(0)
            self._preview(0)

    def _row_changed(self, row: int, *_) -> None:
        self._preview(row)

    def closeEvent(self, event) -> None:
        # A table being torn down reports its current cell changing; drawing a
        # preview then, into a window that is going away, crashed the program on exit.
        self.table.blockSignals(True)
        super().closeEvent(event)

    def selected(self) -> int:
        row = self.table.currentRow()
        return row if 0 <= row < len(self.candidates) else -1

    def _preview(self, row: int) -> None:
        from lumacryst.gui.builder_dialogs import draw_structure

        if not 0 <= row < len(self.candidates):
            return
        candidate = self.candidates[row]
        self.last_image = draw_structure(self.picture, candidate.atoms, self.main)
        text = candidate.report.text().replace("\n", "<br>")
        if candidate.objective is not None:
            value = candidate.objective
            shown = "a perfect match" if value == float("-inf") else f"{value:.6f}"
            text += f"<br>mcsqs objective function: {shown}"
        self.details.setText(text)

    def _open(self, row: int) -> bool:
        candidate = self.candidates[row]
        title = f"{candidate.atoms.get_chemical_formula()} (SQS {row + 1})"
        if self.main is None or not self.main.show_atoms(candidate.atoms, title):
            return False
        self.main.note_use("B09")
        return True

    def open_selected(self) -> bool:
        row = self.selected()
        return row >= 0 and self._open(row)

    def open_everything(self) -> int:
        return sum(1 for row in range(len(self.candidates)) if self._open(row))


class EnumerateDialog(_BuilderDialog):
    """Every distinct ordering of the lattice, cell size by cell size (B10)."""

    def __init__(self, structure, parent=None):
        super().__init__("Enumerate Orderings", parent, picture=True)
        self.structure = structure
        present = sorted(set(structure.symbols))
        self.elements = QLineEdit(" ".join(present[:2]) if len(present) >= 2 else "")
        self.elements.setPlaceholderText("two or more, e.g. Au Pd")
        self.smallest = _ispin(1, 16, 1)
        self.largest = _ispin(1, 16, 4)
        self.low = _spin(0.0, 1.0, 0.0, 0.05, "", 2)
        self.high = _spin(0.0, 1.0, 1.0, 0.05, "", 2)
        self.results: list = []
        self.report = None
        self.choices = QComboBox()
        self.choices.currentIndexChanged.connect(self._selected)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        self.generate = QPushButton("Enumerate")
        self.generate.clicked.connect(self._generate)
        self.tabs_button = QPushButton("Open all as tabs")
        self.tabs_button.clicked.connect(self._open_tabs)
        self.tabs_button.setEnabled(False)
        self.buttons.addButton(self.generate, QDialogButtonBox.ButtonRole.ActionRole)
        self.buttons.addButton(self.tabs_button, QDialogButtonBox.ButtonRole.ActionRole)
        self.form.addRow("Elements", self.elements)
        self.form.addRow("Cells from", self.smallest)
        self.form.addRow("Cells to", self.largest)
        self.form.addRow("First element at least", self.low)
        self.form.addRow("and at most", self.high)
        self.form.addRow("Result", self.choices)
        self.form.addRow("", self.summary)
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(False)
        self._show(True, "Every ordering the lattice's symmetry keeps distinct.")

    def _selected(self, index: int) -> None:
        if 0 <= index < len(self.results):
            self.show_structure(self.results[index])

    def _generate(self) -> None:
        names = _elements_from(self.elements.text())
        low, high = self.low.value(), self.high.value()
        restriction = None
        if names and (low > 0.0 or high < 1.0):
            restriction = {names[0]: (low, high)}
        sizes = tuple(range(self.smallest.value(), self.largest.value() + 1))
        try:
            found, report = orderings(
                self.structure, names, sizes=sizes, concentration_restrictions=restriction
            )
        except (AlloyError, Exception) as e:  # reported in the dialog, not raised
            self.results, self.report = [], None
            self.choices.clear()
            self._show(False, str(e))
            self.tabs_button.setEnabled(False)
            self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(False)
            return
        self.results, self.report = found, report
        self.choices.clear()
        for index, atoms in enumerate(found):
            self.choices.addItem(
                f"{index + 1}. {atoms.get_chemical_formula()} ({len(atoms)} atoms)"
            )
        self.summary.setText(report.text().replace("\n", "<br>"))
        self._show(True, f"{len(found)} orderings")
        self.tabs_button.setEnabled(True)
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(True)
        self.choices.setCurrentIndex(0)

    def selected(self):
        index = max(0, self.choices.currentIndex())
        return self.results[index] if self.results else None

    def _open_tabs(self) -> None:
        window = self.main
        if window is None or not self.results:
            return
        for atoms in self.results[:MAX_TABS]:
            window.show_atoms(atoms, atoms.get_chemical_formula())
        if len(self.results) > MAX_TABS:
            self.summary.setText(
                self.summary.text() + f"<br>Opened the first {MAX_TABS} of {len(self.results)}."
            )
        self.accept()
