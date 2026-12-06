"""Adlayer patterns and chemical orderings (D09, D10, D11), and custom surfaces (D13).

Both dialogs make *several* structures rather than one, which is the whole point of
them: a set of coverages to run, or every distinct arrangement worth comparing. So
each lists what it made, draws the one selected, and then either applies that one to
the current tab as a step or opens them all as tabs of their own.
"""

from __future__ import annotations

import logging
from typing import ClassVar

from PySide6.QtWidgets import (
    QComboBox,
    QDialogButtonBox,
    QLabel,
    QLineEdit,
    QListWidget,
    QPushButton,
)

from lumacryst.builders.adsorption import ADSORBATES
from lumacryst.builders.orderings import (
    DEFAULT_ORDERINGS,
    OrderingError,
    random_orderings,
    symmetric_orderings,
)
from lumacryst.builders.patterns import (
    DEFAULT_PATTERNS,
    MIN_DISTANCE,
    PatternError,
    random_patterns,
    unique_patterns,
)
from lumacryst.gui.builder_dialogs import _BuilderDialog, _ispin, _spin

log = logging.getLogger(__name__)

#: How many of a set may be opened as tabs at once, so a careless 200 does not fill
#: the window with tabs that have to be closed one by one.
MAX_TABS = 12


def _surface_elements(text: str):
    """The elements typed into a "surface is made of" box, or None for the usual rule."""
    names = [part.strip() for part in text.replace(",", " ").split()]
    return [n for n in names if n] or None


class _MultiDialog(_BuilderDialog):
    """Shared shell: a list of what was made, a preview, and the two ways out."""

    def __init__(self, title: str, structure, parent=None):
        super().__init__(title, parent, picture=True)
        self.structure = structure
        self.results: list = []
        self.report = None
        self.choices = QListWidget()
        self.choices.currentRowChanged.connect(self._selected)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        self.generate = QPushButton("Generate")
        self.generate.clicked.connect(self._generate)
        self.tabs_button = QPushButton("Open all as tabs")
        self.tabs_button.clicked.connect(self._open_tabs)
        self.tabs_button.setEnabled(False)
        self.buttons.addButton(self.generate, QDialogButtonBox.ButtonRole.ActionRole)
        self.buttons.addButton(self.tabs_button, QDialogButtonBox.ButtonRole.ActionRole)
        ok = self.buttons.button(QDialogButtonBox.StandardButton.Ok)
        ok.setText("Apply the selected one")
        ok.setEnabled(False)

    def _selected(self, row: int) -> None:
        if 0 <= row < len(self.results):
            self.show_structure(self.results[row])

    def _finish(self, built, report, describe) -> None:
        self.results, self.report = built, report
        self.choices.clear()
        for index, atoms in enumerate(built):
            self.choices.addItem(f"{index + 1}. {describe(index, atoms)}")
        self.summary.setText(report.text().replace("\n", "<br>"))
        enabled = bool(built)
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(enabled)
        self.tabs_button.setEnabled(enabled)
        if enabled:
            self.choices.setCurrentRow(0)

    def _failed(self, error) -> None:
        self.results, self.report = [], None
        self.choices.clear()
        self._show(False, str(error))
        self.tabs_button.setEnabled(False)

    def selected_index(self) -> int:
        return max(0, self.choices.currentRow())

    def _open_tabs(self) -> None:
        window = self.main
        if window is None or not self.results:
            return
        if len(self.results) > MAX_TABS:
            self.summary.setText(
                self.summary.text() + f"<br>Opening the first {MAX_TABS} of {len(self.results)}."
            )
        for index in range(min(len(self.results), MAX_TABS)):
            self._open_one(window, index)
        self.accept()

    def _open_one(self, window, index: int) -> None:
        raise NotImplementedError


class AdlayerDialog(_MultiDialog):
    """Random coverages (D09) and every distinct arrangement (D10) in one window.

    They answer different questions but take the same settings, so the mode is a
    choice rather than two windows that look alike.
    """

    MODES: ClassVar[dict[str, str]] = {
        "random": "Random — a coverage, sampled, keeping the adsorbates apart",
        "unique": "Every distinct one — the arrangements symmetry keeps apart",
    }

    def __init__(self, structure, parent=None):
        super().__init__("Adlayer Patterns", structure, parent)
        self.mode = QComboBox()
        for key, label in self.MODES.items():
            self.mode.addItem(label, key)
        self.species = QComboBox()
        for name in sorted(ADSORBATES):
            self.species.addItem(name)
        self.species.setCurrentText("CO")
        self.count = _ispin(1, 200, 2)
        self.kinds = QComboBox()
        self.kinds.addItem("Any site", "")
        for kind in ("ontop", "bridge", "fcc", "hcp", "3fold", "4fold"):
            self.kinds.addItem(kind, kind)
        self.distance = _spin(0.0, 12.0, MIN_DISTANCE, 0.1, " Å", 2)
        self.patterns = _ispin(1, 200, DEFAULT_PATTERNS)
        self.seed = _ispin(0, 10_000, 0)
        self.surface = QLineEdit()
        self.surface.setPlaceholderText("usually blank; for an oxide, e.g. Ti O")
        self.form.addRow("Mode", self.mode)
        self.form.addRow("Adsorbate", self.species)
        self.form.addRow("How many", self.count)
        self.form.addRow("Site kind", self.kinds)
        self.form.addRow("No closer than", self.distance)
        self.form.addRow("Patterns", self.patterns)
        self.form.addRow("Seed", self.seed)
        self.form.addRow("Surface is made of", self.surface)
        self.form.addRow("", self.choices)
        self.form.addRow("", self.summary)
        self.mode.currentIndexChanged.connect(self._retune)
        self._retune()

    def _retune(self) -> None:
        random = self.mode.currentData() == "random"
        self.patterns.setEnabled(random)
        self.seed.setEnabled(random)
        self._show(
            True,
            "Sampling: as many different arrangements as asked for."
            if random
            else "Complete: every arrangement the surface's symmetry keeps distinct.",
        )

    def _generate(self) -> None:
        kinds = self.kinds.currentData() or None
        substrate = _surface_elements(self.surface.text())
        try:
            if self.mode.currentData() == "random":
                built, report = random_patterns(
                    self.structure,
                    self.species.currentText(),
                    count=self.count.value(),
                    min_distance=self.distance.value(),
                    patterns=self.patterns.value(),
                    kinds=kinds,
                    seed=self.seed.value(),
                    substrate=substrate,
                )
            else:
                built, report = unique_patterns(
                    self.structure,
                    self.species.currentText(),
                    count=self.count.value(),
                    min_distance=self.distance.value(),
                    kinds=kinds,
                    substrate=substrate,
                )
        except (PatternError, Exception) as e:  # reported in the dialog, not raised
            self._failed(e)
            return
        self._finish(
            built,
            report,
            lambda i, atoms: (
                f"{len(report.patterns[i].occupied)} adsorbate(s), {atoms.get_chemical_formula()}"
            ),
        )

    def step_for(self, index: int):
        """The pipeline step that puts pattern ``index`` on the current structure."""
        from lumacryst.builders.adsorption import find_sites
        from lumacryst.builders.patterns import _height_for
        from lumacryst.pipeline.steps import AddAdlayer

        pattern = self.report.patterns[index]
        sites = find_sites(
            self.structure,
            substrate=_surface_elements(self.surface.text()),
        )
        if self.kinds.currentData():
            sites = [s for s in sites if s.kind == self.kinds.currentData()]
        chosen = [sites[i] for i in pattern.occupied]
        return AddAdlayer(
            species=pattern.species,
            positions=tuple(s.position for s in chosen),
            normals=tuple(s.normal for s in chosen),
            heights=tuple(_height_for(n) for n in pattern.species),
            label=f"Adlayer ({len(chosen)} {self.species.currentText()})",
        )

    def _open_one(self, window, index: int) -> None:
        window.apply_step_in_new_tab(
            self.step_for(index), f"{window.tab_title()} + adlayer {index + 1}"
        )


class OrderingDialog(_MultiDialog):
    """Chemical orderings of an alloy (D11)."""

    KINDS: ClassVar[dict[str, str]] = {
        "random": "Random — a composition, drawn at random",
        "shells": "Symmetric — one element per layer (slab) or shell (particle)",
        "orbits": "Symmetric — one element per symmetry orbit",
    }

    def __init__(self, structure, parent=None):
        super().__init__("Chemical Ordering", structure, parent)
        self.kind = QComboBox()
        for key, label in self.KINDS.items():
            self.kind.addItem(label, key)
        present = sorted(set(structure.symbols))
        self.elements = QLineEdit(" ".join(present[:2]) if len(present) >= 2 else "")
        self.elements.setPlaceholderText("two or more, e.g. Pt Ni")
        self.fraction = _spin(0.0, 1.0, 0.5, 0.05, "", 3)
        self.count = _ispin(1, 200, DEFAULT_ORDERINGS)
        self.seed = _ispin(0, 10_000, 0)
        self.form.addRow("Kind", self.kind)
        self.form.addRow("Elements", self.elements)
        self.form.addRow("Fraction of the first", self.fraction)
        self.form.addRow("How many", self.count)
        self.form.addRow("Seed", self.seed)
        self.form.addRow("", self.choices)
        self.form.addRow("", self.summary)
        self.kind.currentIndexChanged.connect(self._retune)
        self._retune()

    def _retune(self) -> None:
        random = self.kind.currentData() == "random"
        self.fraction.setEnabled(random)
        self.seed.setEnabled(random)
        self.count.setEnabled(random)
        self._show(
            True,
            "A composition, drawn at random."
            if random
            else "Every colouring of the groups, which is where core–shell comes from.",
        )

    def _elements(self):
        names = [p.strip() for p in self.elements.text().replace(",", " ").split() if p.strip()]
        return names

    def _generate(self) -> None:
        names = self._elements()
        try:
            if self.kind.currentData() == "random":
                first = self.fraction.value()
                share = [first] + [(1 - first) / max(1, len(names) - 1)] * (len(names) - 1)
                built, report = random_orderings(
                    self.structure,
                    names,
                    fractions=share,
                    count=self.count.value(),
                    seed=self.seed.value(),
                )
            else:
                built, report = symmetric_orderings(
                    self.structure, names, kind=self.kind.currentData()
                )
        except (OrderingError, Exception) as e:  # reported in the dialog, not raised
            self._failed(e)
            return
        self._finish(built, report, lambda i, atoms: atoms.get_chemical_formula())

    def step_for(self, index: int):
        from lumacryst.pipeline.steps import SetOrdering

        atoms = self.results[index]
        symbols = atoms.get_chemical_symbols()
        before = list(self.structure.symbols)
        changed = [i for i, (a, b) in enumerate(zip(before, symbols, strict=True)) if a != b]
        return SetOrdering(
            indices=tuple(changed),
            elements=tuple(symbols[i] for i in changed),
            label=f"Ordering ({atoms.get_chemical_formula()})",
        )

    def _open_one(self, window, index: int) -> None:
        formula = self.results[index].get_chemical_formula()
        window.apply_step_in_new_tab(self.step_for(index), f"{window.tab_title()} + {formula}")
