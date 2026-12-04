""" "Cite what you used": BibTeX and a draft Methods paragraph (O08)."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
)

from lumacryst.gui import theme


class CiteDialog(QDialog):
    """What this session used, ready to paste into a manuscript."""

    def __init__(self, main):
        super().__init__(main)
        self.main = main
        self.setWindowTitle("Cite What I Used")
        self.resize(640, 520)
        self.citations = main.citations()

        self.methods = QPlainTextEdit(self.citations.methods())
        self.bibtex = QPlainTextEdit(self.citations.bibtex())
        for box in (self.methods, self.bibtex):
            box.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
        self.bibtex.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        tabs = QTabWidget()
        tabs.addTab(self.methods, "Methods draft")
        tabs.addTab(self.bibtex, "BibTeX")

        names = ", ".join(r.title for r in self.citations.references)
        head = QLabel(theme.span(f"This tab used: {names}."))
        head.setWordWrap(True)
        copy_methods = QPushButton("Copy Methods")
        copy_bibtex = QPushButton("Copy BibTeX")
        save = QPushButton("Save .bib…")
        copy_methods.clicked.connect(lambda: self.copy(self.methods))
        copy_bibtex.clicked.connect(lambda: self.copy(self.bibtex))
        save.clicked.connect(self.save_dialog)
        row = QHBoxLayout()
        row.addWidget(copy_methods)
        row.addWidget(copy_bibtex)
        row.addWidget(save)
        row.addStretch(1)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        note = QLabel(theme.span("These are the libraries and published methods behind "
                                 "what you did here. The code that produced your data "
                                 "needs citing too."))  # fmt: skip
        note.setWordWrap(True)
        lay = QVBoxLayout(self)
        lay.addWidget(head)
        lay.addWidget(tabs, 1)
        lay.addWidget(note)
        lay.addLayout(row)
        lay.addWidget(buttons)

    def copy(self, box: QPlainTextEdit) -> str:
        from PySide6.QtWidgets import QApplication

        text = box.toPlainText()
        clipboard = QApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(text)
        self.main.statusBar().showMessage("Copied to the clipboard", 4000)
        return text

    def save_dialog(self) -> str:
        path, _ = QFileDialog.getSaveFileName(self, "Save BibTeX", "lumacryst.bib",
                                              "BibTeX (*.bib);;All files (*)")  # fmt: skip
        return str(self.save(path)) if path else ""

    def save(self, path) -> Path:
        path = Path(path)
        path.write_text(self.bibtex.toPlainText(), encoding="utf-8")
        self.main.statusBar().showMessage(f"Saved {path.name}", 4000)
        return path
