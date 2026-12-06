"""Choosing a structure to draw behind this one (E13)."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
)

from lumacryst.visual.overlay import MODES


class OverlayDialog(QDialog):
    """Pick another open tab, or a file, to compare the current structure against.

    Another *tab* first, because the usual comparison is against something already
    open — the structure before a relaxation, or the perfect cell beside the defect
    one — and making the user find it on disk again would be silly.
    """

    def __init__(self, parent=None, current=None):
        super().__init__(parent)
        self.setWindowTitle("Compare With")
        self.main = parent
        self._loaded = None
        self._loaded_name = ""

        self.source = QComboBox()
        self.source.addItem("Nothing — clear the reference", None)
        for index, session in enumerate(getattr(parent, "sessions", []) or []):
            if session is getattr(parent, "_session", None):
                continue
            structure = _structure_of(session)
            if structure is not None:
                self.source.addItem(f"Tab: {session.title}", ("session", index))
        self.source.addItem("A file…", ("file", None))

        self.mode = QComboBox()
        for key, label in MODES.items():
            self.mode.addItem(label, key)
        self.align = QCheckBox("Line the two up by their centres first")
        self.note = QLabel(
            "The reference is drawn smaller and faded, so which is which stays "
            "obvious. It cannot be clicked: a click always lands on the structure "
            "you have open."
        )
        self.note.setWordWrap(True)
        self.browse = QPushButton("Choose a file…")
        self.browse.clicked.connect(self._browse)
        self.browse.setVisible(False)

        form = QFormLayout()
        form.addRow("Compare with", self.source)
        form.addRow("", self.browse)
        form.addRow("Show", self.mode)
        form.addRow("", self.align)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(self.note)
        layout.addWidget(buttons)

        self.source.currentIndexChanged.connect(self._retune)
        if current:
            index = self.mode.findData(current[1])
            if index >= 0:
                self.mode.setCurrentIndex(index)
            self.align.setChecked(bool(current[2]))
        self._retune()

    def _retune(self) -> None:
        data = self.source.currentData()
        wants_file = bool(data) and data[0] == "file"
        self.browse.setVisible(wants_file)
        enabled = self.source.currentData() is not None
        self.mode.setEnabled(enabled)
        self.align.setEnabled(enabled)

    def _browse(self) -> None:
        chosen, _ = QFileDialog.getOpenFileName(self, "Structure to compare with")
        if not chosen:
            return
        from lumacryst.io.readers import read_structure

        try:
            data = read_structure(chosen, bonds=False)
        except Exception as e:  # shown here rather than raised at the user
            self.note.setText(f"{Path(chosen).name} could not be read: {e}")
            return
        self._loaded = data.structure
        self._loaded_name = Path(chosen).name
        self.browse.setText(self._loaded_name)

    def reference(self):
        """``(structure, mode, align)``, or None to clear."""
        data = self.source.currentData()
        if data is None:
            return None
        if data[0] == "file":
            if self._loaded is None:
                return None
            structure = self._loaded
        else:
            sessions = getattr(self.main, "sessions", []) or []
            structure = _structure_of(sessions[data[1]])
        if structure is None:
            return None
        return (structure, self.mode.currentData(), self.align.isChecked())

    def summary(self) -> str:
        data = self.source.currentData()
        if data is None:
            return "Reference cleared"
        where = self._loaded_name if data[0] == "file" else self.source.currentText()
        return f"Comparing with {where} ({self.mode.currentData()})"


def _structure_of(session):
    document = getattr(session, "document", None)
    data = getattr(document, "data", None)
    return getattr(data, "structure", None)
