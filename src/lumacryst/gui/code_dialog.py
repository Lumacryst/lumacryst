"""Python script from the pipeline (O03): see it, copy it, save it."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QVBoxLayout,
)

from lumacryst.gui import theme
from lumacryst.pipeline.codegen import script


class CodeDialog(QDialog):
    def __init__(self, main):
        super().__init__(main)
        self.main = main
        self.setWindowTitle("Python Script")
        self.resize(760, 560)
        self.flavour = QComboBox()
        self.flavour.addItem("ASE where it can, LumaCryst for the rest", "ase")
        self.flavour.addItem("The LumaCryst pipeline, as the app ran it", "lumacryst")
        self.write = QCheckBox("Write the result to")
        self.write.setChecked(True)
        self.output = QLineEdit("structure.cif")
        self.text = QPlainTextEdit()
        self.text.setReadOnly(True)
        self.text.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self.text.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.note = QLabel(theme.span("The script runs on its own, without the app."))
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        copy = buttons.addButton("Copy", QDialogButtonBox.ButtonRole.ActionRole)
        save = buttons.addButton("Save…", QDialogButtonBox.ButtonRole.ActionRole)
        copy.clicked.connect(self.copy)
        save.clicked.connect(self.save_dialog)
        buttons.rejected.connect(self.reject)
        row = QHBoxLayout()
        row.addWidget(self.write)
        row.addWidget(self.output, 1)
        lay = QVBoxLayout(self)
        lay.addWidget(self.flavour)
        lay.addLayout(row)
        lay.addWidget(self.text, 1)
        lay.addWidget(self.note)
        lay.addWidget(buttons)
        self.flavour.currentIndexChanged.connect(self.refresh)
        self.write.toggled.connect(self.refresh)
        self.output.textChanged.connect(self.refresh)
        self.refresh()

    def code(self) -> str:
        document = self.main.document
        if document is None:
            return ""
        output = self.output.text().strip() if self.write.isChecked() else None
        return script(document.state, output=output or None, frame=document.frame,
                      flavour=self.flavour.currentData())  # fmt: skip

    def refresh(self, *_) -> None:
        self.output.setEnabled(self.write.isChecked())
        self.text.setPlainText(self.code())

    def copy(self) -> str:
        text = self.code()
        QApplication.clipboard().setText(text)
        self.main.statusBar().showMessage("The script is on the clipboard", 4000)
        return text

    def save_dialog(self) -> str:
        name = Path(self.main._title or "structure").stem + ".py"
        path, _ = QFileDialog.getSaveFileName(self, "Save Script", name, "Python (*.py)")
        return str(self.save(path)) if path else ""

    def save(self, path) -> Path:
        path = Path(path)
        path.write_text(self.code(), encoding="utf-8")
        self.main.statusBar().showMessage(f"Saved {path.name}", 4000)
        return path
