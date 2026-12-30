"""Exchange constants from the energies of magnetic arrangements (L04)."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import (
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from lumacryst.gui import theme
from lumacryst.gui.background import run_files

RUN_FILES = ("OUTCAR", "OUTCAR.gz", "vasprun.xml", "vasprun.xml.gz")


class ExchangeWindow(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent, Qt.WindowType.Window)
        self.setWindowTitle("Exchange Constants")
        self.resize(720, 600)
        self.result = None
        self.folders = QListWidget()
        add = QPushButton("Add Run Folders…")
        add.clicked.connect(self.add_dialog)
        remove = QPushButton("Remove")
        remove.clicked.connect(self.remove_selected)
        row = QHBoxLayout()
        row.addWidget(add)
        row.addWidget(remove)
        row.addStretch(1)
        self.shells = QSpinBox()
        self.shells.setRange(1, 8)
        self.shells.setValue(1)
        self.spin = QDoubleSpinBox()
        self.spin.setRange(0.0, 10.0)
        self.spin.setSingleStep(0.5)
        self.spin.setToolTip("With a spin S the constants of H = −Σ J S·S are also given "
                             "(J/S²). 0: only the energy scale J, as for unit moments")  # fmt: skip
        form = QFormLayout()
        form.addRow("Shells of neighbours", self.shells)
        form.addRow("Spin S (0: leave out)", self.spin)
        self.shells.valueChanged.connect(lambda _v: self.refresh())
        self.spin.valueChanged.connect(lambda _v: self.refresh())
        self.summary = QPlainTextEdit()
        self.summary.setReadOnly(True)
        self.summary.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        note = QLabel(theme.span(
            "One VASP run per magnetic arrangement of the same crystal (ferromagnetic and "
            "antiferromagnetic orders, each in its own cell if need be), with ISPIN = 2 and "
            "LORBIT = 10 or 11, at the same lattice constants and settings. The energies "
            "are fitted to E = N·E0 − Σ J e·e over pairs of moments; a positive J favours "
            "parallel moments. Electronic → VASP Inputs → Magnetic order writes the "
            "arrangements."))  # fmt: skip
        note.setWordWrap(True)
        lay = QVBoxLayout(self)
        lay.addLayout(row)
        lay.addWidget(self.folders, 1)
        lay.addLayout(form)
        lay.addWidget(self.summary, 3)
        lay.addWidget(note)

    def set_data(self, _data) -> None:
        """The runs are chosen here, not taken from the open structure."""

    def add_dialog(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "A run folder, or a folder of them")
        if folder:
            self.add(folder)

    def add(self, folder) -> None:
        """Add a run folder, or every run folder inside one."""
        folder = Path(folder)

        def is_run(p: Path) -> bool:
            return any((p / name).is_file() for name in RUN_FILES)

        runs = [folder] if is_run(folder) else sorted(
            p for p in folder.iterdir() if p.is_dir() and is_run(p))  # fmt: skip
        known = {self.folders.item(k).text() for k in range(self.folders.count())}
        for run in runs:
            if str(run) not in known:
                self.folders.addItem(str(run))
        self.shells.setValue(min(self.shells.value(), max(1, self.folders.count() - 1)))
        self.refresh()

    def remove_selected(self) -> None:
        for item in self.folders.selectedItems():
            self.folders.takeItem(self.folders.row(item))
        self.refresh()

    def refresh(self):
        from lumacryst.analysis import exchange

        self.result = None
        paths = [self.folders.item(k).text() for k in range(self.folders.count())]
        if len(paths) < 2:
            self.summary.setPlainText("Add the runs: at least two magnetic arrangements.")
            return None
        try:
            runs = run_files(self, "Reading the runs", lambda: exchange.read_runs(paths))
            self.result = exchange.fit(runs, self.shells.value(), self.spin.value())
        except (ValueError, OSError) as e:
            self.summary.setPlainText(str(e))
            return None
        self.summary.setPlainText(self.result.summary())
        return self.result
