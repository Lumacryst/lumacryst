"""Special quasirandom structures and ordering enumeration (B09, B10).

Both make a structure (or many) from the *lattice* of the open one rather than from
its decoration, so what they need is the parent cell, the elements and how large a
cell they may use. Each says what it produced and how good it is, because an SQS that
is not told how close to random it came is not a result, it is a guess.
"""

from __future__ import annotations

import logging

from PySide6.QtWidgets import QComboBox, QDialogButtonBox, QLabel, QLineEdit, QPushButton

from lumacryst.builders.alloys import (
    DEFAULT_CUTOFFS,
    DEFAULT_STEPS,
    AlloyError,
    orderings,
    sqs,
)
from lumacryst.gui.builder_dialogs import _BuilderDialog, _ispin, _spin

log = logging.getLogger(__name__)

MAX_TABS = 12


def _elements_from(text: str) -> list[str]:
    return [p.strip() for p in text.replace(",", " ").split() if p.strip()]


class SqsDialog(_BuilderDialog):
    """A special quasirandom structure on the open lattice (B09)."""

    def __init__(self, structure, parent=None):
        super().__init__("Special Quasirandom Structure", parent, picture=True)
        self.structure = structure
        present = sorted(set(structure.symbols))
        self.elements = QLineEdit(" ".join(present[:2]) if len(present) >= 2 else "")
        self.elements.setPlaceholderText("two or more, e.g. Au Pd")
        self.fraction = _spin(0.01, 0.99, 0.5, 0.05, "", 3)
        self.max_size = _ispin(1, 64, 8)
        self.pair_cutoff = _spin(2.0, 15.0, DEFAULT_CUTOFFS[0], 0.5, " Å", 1)
        self.triplet_cutoff = _spin(0.0, 12.0, DEFAULT_CUTOFFS[1], 0.5, " Å", 1)
        self.steps = _ispin(100, 100_000, DEFAULT_STEPS)
        self.seed = _ispin(0, 10_000, 0)
        self.result = None
        self.report = None
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        self.generate = QPushButton("Generate")
        self.generate.clicked.connect(self._generate)
        self.buttons.addButton(self.generate, QDialogButtonBox.ButtonRole.ActionRole)
        self.form.addRow("Elements", self.elements)
        self.form.addRow("Fraction of the first", self.fraction)
        self.form.addRow("Cells at most", self.max_size)
        self.form.addRow("Pair cutoff", self.pair_cutoff)
        self.form.addRow("Triplet cutoff", self.triplet_cutoff)
        self.form.addRow("Anneal steps", self.steps)
        self.form.addRow("Seed", self.seed)
        self.form.addRow("", self.summary)
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(False)
        self._show(True, "Anneals a supercell towards the random correlations.")

    def _generate(self) -> None:
        names = _elements_from(self.elements.text())
        first = self.fraction.value()
        rest = (1 - first) / max(1, len(names) - 1)
        concentrations = {n: (first if i == 0 else rest) for i, n in enumerate(names)}
        cutoffs = [self.pair_cutoff.value()]
        if self.triplet_cutoff.value() > 0:
            cutoffs.append(self.triplet_cutoff.value())
        try:
            atoms, report = sqs(
                self.structure,
                names,
                concentrations,
                max_size=self.max_size.value(),
                cutoffs=cutoffs,
                steps=self.steps.value(),
                seed=self.seed.value(),
            )
        except (AlloyError, Exception) as e:  # reported in the dialog, not raised
            self.result, self.report = None, None
            self._show(False, str(e))
            self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(False)
            return
        self.result, self.report = atoms, report
        self.summary.setText(report.text().replace("\n", "<br>"))
        self._show(True, f"{atoms.get_chemical_formula()} ready")
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(True)
        self.show_structure(atoms)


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
