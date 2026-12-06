"""Bond rules (E04): covalent factor, per-pair distance ranges and hydrogen bonds."""

from __future__ import annotations

from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from lumacryst.analysis.bonding import detect_bonds
from lumacryst.gui import theme
from lumacryst.pipeline.steps import BondRules, StepError

COLUMNS = ("Element", "Element", "Shortest (Å)", "Longest (Å)")


def _spin(lo, hi, value, step=0.05, suffix=" Å", decimals=2) -> QDoubleSpinBox:
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(decimals)
    s.setSingleStep(step)
    s.setValue(value)
    s.setSuffix(suffix)
    return s


def _metal_state(value):
    """The rule's tri-state metal flag as a checkbox state."""
    from PySide6.QtCore import Qt

    if value is None:
        return Qt.CheckState.PartiallyChecked
    return Qt.CheckState.Checked if value else Qt.CheckState.Unchecked


def _metal_choice(state):
    """The checkbox state back as the rule's tri-state flag."""
    from PySide6.QtCore import Qt

    if state == Qt.CheckState.PartiallyChecked:
        return None
    return state == Qt.CheckState.Checked


class BondRulesDialog(QDialog):
    """Edit the rules and show how many bonds they give before applying them."""

    def __init__(self, main):
        super().__init__(main)
        self.main = main
        self.setWindowTitle("Bond Rules")
        self.resize(560, 520)
        current = self._current_step()
        self.factor = _spin(0.5, 3.0, current.factor, 0.05, " × radii", 2)
        self.factor.setToolTip("A bond when the distance is shorter than this times the sum "
                               "of the two covalent radii")  # fmt: skip
        self.shortest = _spin(0.0, 3.0, current.min_distance, 0.05)
        self.metal = QCheckBox("Bonds between two metals")
        # Three states, because the rule has three. Half-checked is the default
        # and means "decide from the structure": off for an oxide, which is
        # VESTA's look, and on for an alloy, which otherwise has no bonds at all
        # and gave a coordination of zero.
        self.metal.setTristate(True)
        self.metal.setCheckState(_metal_state(current.include_metal_metal))
        self.metal.setToolTip(
            "Half-checked: decided from the structure — off where there is a "
            "non-metal to bond to, on where the structure is all metal.\n"
            "Checked: always. Unchecked: never."
        )
        self.hydrogen = QCheckBox("Hydrogen bonds (D–H···A, drawn dashed)")
        self.hydrogen.setChecked(current.hydrogen_bonds)
        self.h_max = _spin(1.0, 5.0, current.hydrogen_max, 0.1)
        self.h_max.setToolTip("Longest H···acceptor distance")
        self.h_angle = _spin(0.0, 180.0, current.hydrogen_angle, 5.0, "°", 0)
        self.h_angle.setToolTip("Smallest donor–H···acceptor angle")

        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().setVisible(False)
        add, remove = QPushButton("Add Pair"), QPushButton("Remove Pair")
        add.clicked.connect(lambda: self.add_pair())
        remove.clicked.connect(self.remove_pair)
        buttons = QWidget()
        h = QHBoxLayout(buttons)
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(add)
        h.addWidget(remove)
        h.addStretch(1)
        hint = QLabel(theme.span("A pair rule replaces the covalent rule for those two "
                                 "elements, metals included."))  # fmt: skip
        hint.setWordWrap(True)
        self.note = QLabel()
        self.note.setWordWrap(True)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                              | QDialogButtonBox.StandardButton.Cancel
                              | QDialogButtonBox.StandardButton.Reset)  # fmt: skip
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        bb.button(QDialogButtonBox.StandardButton.Reset).clicked.connect(self.reset)
        self.ok = bb.button(QDialogButtonBox.StandardButton.Ok)

        form = QFormLayout()
        form.addRow("Covalent radii", self.factor)
        form.addRow("Ignore closer than", self.shortest)
        form.addRow("", self.metal)
        form.addRow("", self.hydrogen)
        form.addRow("H···acceptor at most", self.h_max)
        form.addRow("Angle at least", self.h_angle)
        form.addRow(hint)
        form.addRow(self.table)
        form.addRow(buttons)
        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(self.note)
        lay.addWidget(bb)

        for p in current.pairs:
            self.add_pair(*p)
        for w in (self.factor, self.shortest, self.h_max, self.h_angle):
            w.valueChanged.connect(self._update)
        for c in (self.metal, self.hydrogen):
            c.toggled.connect(self._update)
        self.table.itemChanged.connect(self._update)
        self._update()

    # -- rules
    def _current_step(self) -> BondRules:
        """The rules in force: the last BondRules step of the pipeline, else defaults."""
        doc = self.main.document
        steps = doc.state.steps if doc is not None else ()
        for step in reversed(steps):
            if isinstance(step, BondRules):
                return step
        return BondRules()

    def elements(self) -> list[str]:
        s = self.main.data.structure if self.main.data else None
        return sorted(set(s.symbols)) if s is not None else []

    def add_pair(self, a: str = "", b: str = "", lo: float = 0.0, hi: float = 2.0) -> None:
        els = self.elements()
        a = a or (els[0] if els else "C")
        b = b or (els[-1] if els else "C")
        r = self.table.rowCount()
        self.table.blockSignals(True)
        self.table.insertRow(r)
        for c, v in enumerate((a, b, f"{lo:g}", f"{hi:g}")):
            self.table.setItem(r, c, QTableWidgetItem(str(v)))
        self.table.blockSignals(False)
        self._update()

    def remove_pair(self) -> None:
        rows = sorted({i.row() for i in self.table.selectedIndexes()}, reverse=True)
        if not rows and self.table.rowCount():
            rows = [self.table.rowCount() - 1]
        for r in rows:
            self.table.removeRow(r)
        self._update()

    def reset(self) -> None:
        self.table.setRowCount(0)
        fresh = BondRules()
        self.factor.setValue(fresh.factor)
        self.shortest.setValue(fresh.min_distance)
        self.metal.setCheckState(_metal_state(fresh.include_metal_metal))
        self.hydrogen.setChecked(fresh.hydrogen_bonds)
        self.h_max.setValue(fresh.hydrogen_max)
        self.h_angle.setValue(fresh.hydrogen_angle)
        self._update()

    def step(self) -> BondRules:
        pairs = []
        for r in range(self.table.rowCount()):
            cells = [self.table.item(r, c) for c in range(4)]
            a, b = (
                (cells[0].text().strip() if cells[0] else ""),
                (cells[1].text().strip() if cells[1] else ""),
            )
            try:
                lo = float(cells[2].text()) if cells[2] else 0.0
                hi = float(cells[3].text()) if cells[3] else 0.0
            except ValueError:
                raise StepError(f"row {r + 1}: the distances must be numbers") from None
            if not a or not b:
                raise StepError(f"row {r + 1}: give both elements")
            pairs.append((a, b, lo, hi))
        return BondRules(
            factor=round(self.factor.value(), 4), min_distance=round(self.shortest.value(), 4),
            include_metal_metal=_metal_choice(self.metal.checkState()),
            pairs=tuple(pairs),
            hydrogen_bonds=self.hydrogen.isChecked(),
            hydrogen_max=round(self.h_max.value(), 4),
            hydrogen_angle=round(self.h_angle.value(), 4),
        )  # fmt: skip

    def _update(self, *_):
        for w in (self.h_max, self.h_angle):
            w.setEnabled(self.hydrogen.isChecked())
        s = self.main.data.structure if self.main.data else None
        try:
            rule = self.step().rule()
        except StepError as e:
            self.ok.setEnabled(False)
            self.note.setText(theme.span(str(e), "error"))
            return
        self.ok.setEnabled(True)
        if s is None:
            self.note.setText("")
            return
        from lumacryst.analysis.bonding import too_many_for_bonds

        if too_many_for_bonds(s):
            # finding neighbours for a very large structure takes seconds; say so and
            # let the user decide, rather than freezing the dialog on every keystroke
            self.note.setText(theme.span(
                f"{len(s)} atoms: bonds are not previewed above the automatic limit. "
                "Press OK to work them out — a few seconds per 100,000 atoms."))  # fmt: skip
            return
        bonds = detect_bonds(s, rule)
        n_h = int((bonds.kind == 1).sum())
        text = f"{len(bonds)} bonds"
        if n_h:
            text += f", {n_h} of them hydrogen bonds"
        self.note.setText(text + " in this structure.")
