"""Batch format conversion (A06): pick files, pick a format, convert the lot."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
)

from lumacryst.gui import theme
from lumacryst.io.readers import file_filter
from lumacryst.io.writers import convert_files, summary

#: Our own names for the formats people reach for; the rest come from ASE (A01).
FORMAT_LABELS = {
    "vasp": "VASP POSCAR", "cif": "CIF", "extxyz": "Extended XYZ",
    "proteindatabank": "PDB", "xsf": "XCrySDen (XSF)", "lammps-data": "LAMMPS data",
    "traj": "ASE trajectory", "gen": "DFTB+ (gen)", "json": "ASE JSON",
    "espresso-in": "Quantum ESPRESSO input", "castep-cell": "CASTEP cell",
    "gaussian-in": "Gaussian input", "aims": "FHI-aims geometry",
}  # fmt: skip


def output_formats() -> list[tuple[str, str]]:
    """(label, format) for every format the installed ASE can write, common ones first."""
    from lumacryst.io import formats

    chosen = formats.in_order(formats.writable())
    return [(FORMAT_LABELS.get(f.name, f.label), f.name) for f in chosen]


class ConvertDialog(QDialog):
    """Convert many structure files to one format (A06)."""

    def __init__(self, main=None):
        super().__init__(main)
        self.main = main
        self.setWindowTitle("Batch Convert")
        self.resize(620, 480)
        self.results = []

        self.files = QListWidget()
        self.files.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        add = QPushButton("Add Files…")
        remove = QPushButton("Remove")
        add.clicked.connect(self.add_dialog)
        remove.clicked.connect(self.remove_selected)
        top = QHBoxLayout()
        top.addWidget(add)
        top.addWidget(remove)
        top.addStretch(1)

        self.format = QComboBox()
        for label, fmt in output_formats():
            self.format.addItem(label, fmt)
        self.directory = QLineEdit()
        self.directory.setPlaceholderText("Next to each input file")
        browse = QPushButton("Browse…")
        browse.clicked.connect(self.browse_directory)
        where = QHBoxLayout()
        where.addWidget(self.directory, 1)
        where.addWidget(browse)
        self.suffix = QLineEdit()
        self.suffix.setPlaceholderText("Added to each name, e.g. _conv")
        self.overwrite = QCheckBox("Overwrite files that are already there")
        self.overwrite.setChecked(True)
        self.progress = QProgressBar()
        self.progress.setVisible(False)
        self.status = QLabel()
        self.status.setWordWrap(True)

        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        self.run = QPushButton("Convert")
        self.run.clicked.connect(self.convert)
        self.buttons.addButton(self.run, QDialogButtonBox.ButtonRole.ActionRole)
        self.buttons.rejected.connect(self.reject)

        lay = QVBoxLayout(self)
        lay.addWidget(QLabel("<b>Files</b>"))
        lay.addLayout(top)
        lay.addWidget(self.files, 1)
        lay.addWidget(QLabel("Convert to"))
        lay.addWidget(self.format)
        lay.addWidget(QLabel("Where to put them"))
        lay.addLayout(where)
        lay.addWidget(QLabel("Name suffix"))
        lay.addWidget(self.suffix)
        lay.addWidget(self.overwrite)
        lay.addWidget(self.progress)
        lay.addWidget(self.status)
        lay.addWidget(self.buttons)
        self._update()

    # -- files
    def add(self, paths) -> None:
        current = set(self.paths())
        for path in paths:
            if Path(path) not in current:
                current.add(Path(path))
                self.files.addItem(str(path))
        self._update()

    def add_dialog(self) -> list[str]:
        paths, _ = QFileDialog.getOpenFileNames(self, "Add Files", "", file_filter())
        self.add(paths)
        return list(paths)

    def remove_selected(self) -> None:
        for item in self.files.selectedItems():
            self.files.takeItem(self.files.row(item))
        self._update()

    def paths(self) -> list[Path]:
        return [Path(self.files.item(i).text()) for i in range(self.files.count())]

    def browse_directory(self) -> str:
        folder = QFileDialog.getExistingDirectory(self, "Where to put them")
        if folder:
            self.directory.setText(folder)
        return folder

    def _update(self) -> None:
        n = self.files.count()
        self.run.setEnabled(n > 0)
        self.status.setText(theme.span(f"{n} file{'' if n == 1 else 's'} to convert"
                                       if n else "Add the files you want to convert."))  # fmt: skip

    # -- the work
    def convert(self) -> list:
        paths = self.paths()
        if not paths:
            return []
        self.progress.setVisible(True)
        self.progress.setRange(0, len(paths))
        self.run.setEnabled(False)

        def tick(index, total, source):
            self.progress.setValue(index)
            self.progress.setFormat(f"{Path(source).name} ({index + 1}/{total})")
            from PySide6.QtWidgets import QApplication

            QApplication.processEvents()

        self.results = convert_files(
            paths, self.format.currentData(), self.directory.text().strip() or None,
            self.suffix.text().strip(), overwrite=self.overwrite.isChecked(), progress=tick,
        )  # fmt: skip
        self.progress.setValue(len(paths))
        self.progress.setVisible(False)
        self.run.setEnabled(True)
        failed = [r for r in self.results if not r.ok]
        text = summary(self.results)
        if failed:
            lines = "<br>".join(f"{r.source.name}: {r.error}" for r in failed[:6])
            self.status.setText(f"{text}<br>{theme.span(lines, 'error')}")
        else:
            self.status.setText(text)
        if self.main is not None:
            self.main.statusBar().showMessage(text, 6000)
        return self.results
