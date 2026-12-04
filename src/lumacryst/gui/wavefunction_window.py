"""Wavefunction analysis (F12): state character, localisation and PARCHG inputs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from lumacryst.analysis.wavefunction import (
    WavefunctionError,
    character,
    localisation,
    request_for,
)
from lumacryst.core.data import DataCollection
from lumacryst.gui import theme

COLUMNS = ("Spin", "k", "Band", "E − E_F (eV)", "Occupation", "IPR", "Lives on (atoms)",
           "Character")  # fmt: skip


class WavefunctionWindow(QWidget):
    """The states of a run, ranked by how localised they are (F12)."""

    def __init__(self, main=None):
        super().__init__(main, Qt.WindowType.Window)
        self.main = main
        self.setWindowTitle("Wavefunction Analysis")
        self.resize(820, 560)
        self.data: DataCollection | None = None
        self.states: list = []

        self.summary = QLabel()
        self.summary.setWordWrap(True)
        self.which = QComboBox()
        self.which.addItem("Most localised states", "localised")
        self.which.addItem("States near the Fermi level", "fermi")
        self.which.currentIndexChanged.connect(self.recompute)
        self.window = QDoubleSpinBox()
        self.window.setRange(0.05, 20.0)
        self.window.setValue(1.0)
        self.window.setSuffix(" eV")
        self.window.valueChanged.connect(self.recompute)
        self.count = QDoubleSpinBox()
        self.count.setRange(1, 500)
        self.count.setDecimals(0)
        self.count.setValue(25)
        self.count.setPrefix("show ")
        self.count.valueChanged.connect(self.recompute)
        row = QHBoxLayout()
        row.addWidget(self.which, 1)
        row.addWidget(self.window)
        row.addWidget(self.count)

        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.itemSelectionChanged.connect(self._select_atoms)

        self.separate_bands = QCheckBox("One PARCHG file per band")
        self.separate_bands.setChecked(True)
        self.separate_kpoints = QCheckBox("One per k-point")
        copy = QPushButton("Copy Table")
        copy.clicked.connect(self.copy)
        parchg = QPushButton("PARCHG Settings…")
        parchg.clicked.connect(self.parchg_dialog)
        buttons = QHBoxLayout()
        buttons.addWidget(self.separate_bands)
        buttons.addWidget(self.separate_kpoints)
        buttons.addStretch(1)
        buttons.addWidget(copy)
        buttons.addWidget(parchg)
        note = QLabel(theme.span(
            "The inverse participation ratio measures how localised a state is: 1/IPR "
            "is roughly how many atoms it lives on. Needs per-atom projections "
            "(LORBIT = 11). Select rows and save PARCHG settings to have VASP write "
            "those states out as densities."))  # fmt: skip
        note.setWordWrap(True)
        lay = QVBoxLayout(self)
        lay.addWidget(self.summary)
        lay.addLayout(row)
        lay.addWidget(self.table, 1)
        lay.addWidget(note)
        lay.addLayout(buttons)

    # -- data
    def set_data(self, data: DataCollection | None) -> None:
        self.data = data
        self.recompute()

    @property
    def electronic(self):
        return self.data.electronic if self.data is not None else None

    def recompute(self) -> bool:
        self.table.setRowCount(0)
        self.states = []
        es = self.electronic
        if es is None or getattr(es, "bands", None) is None:
            self.summary.setText(theme.span("Open a DFT run with bands first."))
            return False
        try:
            loc = localisation(es)
        except WavefunctionError as e:
            self.summary.setText(theme.span(str(e)))
            return False
        n = int(self.count.value())
        if self.which.currentData() == "fermi":
            picks = self._near_fermi(es, loc, n)
        else:
            picks = [(s, k, b) for s, k, b, _e, _v in loc.most_localised(n)]
        self.states = [character(es, *pick) for pick in picks]
        efermi = float(getattr(es, "efermi", 0.0))
        reliable = int(loc.reliable().sum())
        self.summary.setText(
            f"{loc.values.size} states, {reliable} with enough projected weight to judge · "
            f"E_F = {efermi:.3f} eV"
        )
        self.table.setRowCount(len(self.states))
        for r, state in enumerate(self.states):
            occupation = "—" if state.occupation is None else f"{state.occupation:.3f}"
            cells = (state.spin, state.kpoint, state.band + 1,
                     round(state.energy - efermi, 3), occupation, round(state.ipr, 4),
                     round(state.participation, 2), state.main_character() or "—")  # fmt: skip
            for c, value in enumerate(cells):
                item = QTableWidgetItem()
                item.setData(Qt.ItemDataRole.DisplayRole, value)
                self.table.setItem(r, c, item)
        self.table.resizeColumnsToContents()
        return True

    def _near_fermi(self, es, loc, n: int) -> list[tuple[int, int, int]]:
        efermi = float(getattr(es, "efermi", 0.0))
        window = float(self.window.value())
        energies = np.asarray(loc.energies, float)
        mask = (np.abs(energies - efermi) <= window) & loc.reliable()
        picks = np.argwhere(mask)
        order = np.argsort([-loc.values[tuple(p)] for p in picks])
        return [tuple(int(x) for x in picks[i]) for i in order[:n]]

    def _select_atoms(self) -> None:
        if not self.states or self.main is None:
            return
        rows = {i.row() for i in self.table.selectedIndexes()}
        atoms: list[int] = []
        for r in rows:
            if r < len(self.states):
                atoms += [k for k, _w in self.states[r].top_atoms(4)]
        if atoms:
            self.main.set_selection(atoms)

    # -- output
    def selected_states(self) -> list:
        rows = sorted({i.row() for i in self.table.selectedIndexes()})
        return [self.states[r] for r in rows if r < len(self.states)] or self.states[:1]

    def request(self):
        return request_for(self.selected_states(),
                           separate_bands=self.separate_bands.isChecked(),
                           separate_kpoints=self.separate_kpoints.isChecked())  # fmt: skip

    def parchg_dialog(self) -> str:
        path, _ = QFileDialog.getSaveFileName(self, "Save PARCHG settings", "INCAR.parchg",
                                              "INCAR (INCAR*);;All files (*)")  # fmt: skip
        return str(self.write_parchg(path)) if path else ""

    def write_parchg(self, path) -> Path:
        """An INCAR fragment that makes VASP write these states out (F12)."""
        request = self.request()
        lines = ["# Partial charge for the chosen states (LumaCryst, F12)",
                 f"# {request.text}"]  # fmt: skip
        for tag, value, comment in request.incar_lines():
            if isinstance(value, bool):
                value = ".TRUE." if value else ".FALSE."
            line = f"{tag} = {value}"
            lines.append(f"{line:<28}! {comment}" if comment else line)
        lines.append("# Run this in the folder of the finished run, with its WAVECAR in place.")
        path = Path(path)
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        if self.main is not None:
            self.main.statusBar().showMessage(f"Saved {path.name}", 5000)
        return path

    def copy(self) -> str:
        head = ",".join(COLUMNS)
        efermi = float(getattr(self.electronic, "efermi", 0.0))
        rows = [f"{s.spin},{s.kpoint},{s.band + 1},{s.energy - efermi:.4f},"
                f"{'' if s.occupation is None else f'{s.occupation:.4f}'},{s.ipr:.5f},"
                f"{s.participation:.3f},{s.main_character()}" for s in self.states]  # fmt: skip
        text = "\n".join([head, *rows])
        QApplication.clipboard().setText(text)
        return text
