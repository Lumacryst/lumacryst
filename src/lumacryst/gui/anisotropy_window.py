"""Magnetic anisotropy energy from spin-orbit runs (L04)."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from lumacryst.gui import theme


class AnisotropyWindow(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent, Qt.WindowType.Window)
        self.setWindowTitle("Magnetic Anisotropy")
        self.resize(620, 520)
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
        self.summary = QPlainTextEdit()
        self.summary.setReadOnly(True)
        note = QLabel(theme.span(
            "One VASP run per spin direction (LSORBIT = .TRUE., SAXIS in the INCAR), all "
            "from the same charge density and with the same settings. The differences are "
            "micro-electronvolts: they need a dense k-mesh and a tight EDIFF to mean "
            "anything."))  # fmt: skip
        note.setWordWrap(True)
        lay = QVBoxLayout(self)
        lay.addLayout(row)
        lay.addWidget(self.folders, 1)
        lay.addWidget(self.summary, 2)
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
        runs = [folder] if (folder / "INCAR").is_file() else sorted(
            p for p in folder.iterdir() if p.is_dir() and (p / "INCAR").is_file())  # fmt: skip
        known = {self.folders.item(k).text() for k in range(self.folders.count())}
        for run in runs:
            if str(run) not in known:
                self.folders.addItem(str(run))
        self.refresh()

    def remove_selected(self) -> None:
        for item in self.folders.selectedItems():
            self.folders.takeItem(self.folders.row(item))
        self.refresh()

    def refresh(self):
        from lumacryst.analysis.anisotropy import AnisotropyError, read_folders

        self.result = None
        paths = [self.folders.item(k).text() for k in range(self.folders.count())]
        if len(paths) < 2:
            self.summary.setPlainText("Add the runs: at least two spin directions.")
            return None
        try:
            self.result = read_folders(paths)
        except AnisotropyError as e:
            self.summary.setPlainText(str(e))
            return None
        self.summary.setPlainText(self.result.summary())
        return self.result
