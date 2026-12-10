"""The pipeline editor and history (O02, H05).

Every edit in LumaCryst is a step in a list, and this dock is that list made visible:
each step can be switched off, moved, edited or taken out, and the structure is
rebuilt from whatever is left. Nothing here is a new kind of edit — the operations are
the document's, so each one is itself undoable.

Steps do not commute. A supercell after deleting an atom is a cell with a hole in
every copy; before it, one hole in a larger cell. Being able to drag the delete above
the supercell is the point of the editor, not a convenience.

**Editing a step's parameters** uses a form built from the step's own fields rather
than reopening the dialog that created it. A generated form is plainer than a purpose-
built dialog, but it works for every step, including ones whose dialog does more than
collect parameters (previews, searches), and it cannot drift out of step with the
fields as a hand-written mapping would. Fields holding per-atom data — the positions
in a console edit, a property's values — are shown but not editable: they are data,
not settings.

**The history** (H05) lists what undo would walk back through, with the current state
marked. Clicking an entry walks there, which is the same as pressing undo or redo that
many times.
"""

from __future__ import annotations

import logging
from dataclasses import fields as dataclass_fields

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QDockWidget,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from lumacryst.gui.dialogs import exec_modal

log = logging.getLogger(__name__)

#: A field holding more values than this is data rather than a setting, so the form
#: shows it and does not offer to edit it.
MANY_VALUES = 12
#: Spin-box bounds for whole numbers and for lengths in Å.
INT_RANGE = (-1_000_000, 1_000_000)
FLOAT_RANGE = (-1e6, 1e6)


def editable_fields(step) -> list[tuple[str, object]]:
    """(name, value) for the parameters of ``step`` worth showing in a form."""
    found = []
    for field in dataclass_fields(step):
        if field.name.startswith("_"):
            continue
        found.append((field.name, getattr(step, field.name)))
    return found


def _is_data(value) -> bool:
    """Whether a value is per-atom data rather than a setting."""
    if isinstance(value, tuple | list):
        if len(value) > MANY_VALUES:
            return True
        return any(isinstance(v, tuple | list) and len(v) > MANY_VALUES for v in value)
    return False


class StepParameters(QDialog):
    """A form over one step's fields, built from the step itself (O02)."""

    def __init__(self, step, parent=None):
        super().__init__(parent)
        self.setWindowTitle(step.describe())
        self.step = step
        self._editors: dict[str, object] = {}

        form = QFormLayout(self)
        note = QLabel(step.__doc__.strip().splitlines()[0] if step.__doc__ else "")
        note.setWordWrap(True)
        form.addRow(note)
        for name, value in editable_fields(step):
            label = name.replace("_", " ")
            if _is_data(value):
                shown = QLabel(f"{len(value)} values")
                form.addRow(label, shown)
                continue
            editor = self._editor_for(value)
            if editor is None:
                form.addRow(label, QLabel(str(value)))
                continue
            self._editors[name] = editor
            form.addRow(label, editor)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

    def _editor_for(self, value):
        """A widget for one value, or None when its kind is not editable in a form."""
        if isinstance(value, bool):
            box = QCheckBox()
            box.setChecked(value)
            return box
        if isinstance(value, int):
            box = QSpinBox()
            box.setRange(*INT_RANGE)
            box.setValue(int(value))
            return box
        if isinstance(value, float):
            box = QDoubleSpinBox()
            box.setRange(*FLOAT_RANGE)
            box.setDecimals(4)
            box.setValue(float(value))
            return box
        if isinstance(value, str):
            line = QLineEdit(value)
            return line
        if (
            isinstance(value, tuple | list)
            and value
            and all(isinstance(v, int | float) and not isinstance(v, bool) for v in value)
        ):
            line = QLineEdit(" ".join(_number(v) for v in value))
            line.setProperty("kind", "numbers")
            line.setProperty("integers", all(isinstance(v, int) for v in value))
            return line
        if isinstance(value, tuple | list) and all(isinstance(v, str) for v in value):
            line = QLineEdit(" ".join(str(v) for v in value))
            line.setProperty("kind", "words")
            return line
        return None

    def values(self) -> dict:
        """What the form holds now, in the fields' own kinds."""
        out = {}
        for name, editor in self._editors.items():
            if isinstance(editor, QCheckBox):
                out[name] = editor.isChecked()
            elif isinstance(editor, QSpinBox):
                out[name] = int(editor.value())
            elif isinstance(editor, QDoubleSpinBox):
                out[name] = float(editor.value())
            elif isinstance(editor, QLineEdit):
                kind = editor.property("kind")
                text = editor.text().replace(",", " ").split()
                if kind == "numbers":
                    numbers = [int(t) if editor.property("integers") else float(t) for t in text]
                    out[name] = tuple(numbers)
                elif kind == "words":
                    out[name] = tuple(text)
                else:
                    out[name] = editor.text()
        return out

    def edited(self):
        """The step with the form's values, or the original when nothing changed."""
        import dataclasses

        changes = {k: v for k, v in self.values().items() if v != getattr(self.step, k)}
        return dataclasses.replace(self.step, **changes) if changes else self.step


def _number(value) -> str:
    return str(int(value)) if isinstance(value, int) else f"{float(value):g}"


class PipelinePanel(QDockWidget):
    """Dock listing the steps and the history (O02, H05)."""

    def __init__(self, window):
        super().__init__("Pipeline", window)
        self.setObjectName("pipeline")
        self.window = window

        self.steps = QListWidget()
        self.steps.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.steps.itemChanged.connect(self._toggled)
        self.steps.itemDoubleClicked.connect(lambda _: self.edit_selected())

        self.up = QPushButton("Up")
        self.down = QPushButton("Down")
        self.edit = QPushButton("Edit…")
        self.remove = QPushButton("Remove")
        self.up.clicked.connect(lambda: self.move_selected(-1))
        self.down.clicked.connect(lambda: self.move_selected(1))
        self.edit.clicked.connect(self.edit_selected)
        self.remove.clicked.connect(self.remove_selected)

        buttons = QHBoxLayout()
        for button in (self.up, self.down, self.edit, self.remove):
            buttons.addWidget(button)

        self.history = QListWidget()
        self.history.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.history.itemActivated.connect(self._history_chosen)
        self.history.itemClicked.connect(self._history_chosen)

        top = QWidget()
        top_layout = QVBoxLayout(top)
        top_layout.setContentsMargins(0, 0, 0, 0)
        top_layout.addWidget(QLabel("Steps"))
        top_layout.addWidget(self.steps)
        top_layout.addLayout(buttons)

        bottom = QWidget()
        bottom_layout = QVBoxLayout(bottom)
        bottom_layout.setContentsMargins(0, 0, 0, 0)
        bottom_layout.addWidget(QLabel("History"))
        bottom_layout.addWidget(self.history)

        split = QSplitter(Qt.Orientation.Vertical)
        split.addWidget(top)
        split.addWidget(bottom)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        self.setWidget(split)

        self._filling = False
        self.refresh()

    # ------------------------------------------------------------------ filling in
    def refresh(self) -> None:
        """Rebuild both lists from the document."""
        document = self.window.document
        self._filling = True
        try:
            self.steps.clear()
            self.history.clear()
            if document is None:
                self.steps.addItem(QListWidgetItem("Nothing open"))
                self._enable_buttons(False)
                return
            for k, (step, on) in enumerate(
                zip(document.state.steps, document.state.enabled, strict=True)
            ):
                item = QListWidgetItem(f"{k + 1}. {step.describe()}")
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                item.setCheckState(Qt.CheckState.Checked if on else Qt.CheckState.Unchecked)
                item.setData(Qt.ItemDataRole.UserRole, k)
                if not on:
                    item.setToolTip("Switched off: its parameters are kept")
                self.steps.addItem(item)
            if not document.state.steps:
                self.steps.addItem(QListWidgetItem("No steps yet"))
            for k, (label, current) in enumerate(document.history):
                item = QListWidgetItem(("▸ " if current else "   ") + label)
                item.setData(Qt.ItemDataRole.UserRole, k)
                self.history.addItem(item)
                if current:
                    self.history.setCurrentItem(item)
            self._enable_buttons(bool(document.state.steps))
        finally:
            self._filling = False

    def _enable_buttons(self, on: bool) -> None:
        for button in (self.up, self.down, self.edit, self.remove):
            button.setEnabled(on)

    def _index(self) -> int | None:
        item = self.steps.currentItem()
        if item is None:
            return None
        index = item.data(Qt.ItemDataRole.UserRole)
        return None if index is None else int(index)

    # ------------------------------------------------------------------ the actions
    def _toggled(self, item: QListWidgetItem) -> None:
        if self._filling or self.window.document is None:
            return
        index = item.data(Qt.ItemDataRole.UserRole)
        if index is None:
            return
        on = item.checkState() == Qt.CheckState.Checked
        self.window.enable_step(int(index), on)

    def move_selected(self, by: int) -> None:
        index = self._index()
        if index is None:
            return
        self.window.move_step(index, index + by)
        self.steps.setCurrentRow(max(0, min(index + by, self.steps.count() - 1)))

    def remove_selected(self) -> None:
        index = self._index()
        if index is not None:
            self.window.remove_step(index)

    def edit_selected(self) -> None:
        index = self._index()
        document = self.window.document
        if index is None or document is None:
            return
        step = document.state.steps[index]
        dialog = StepParameters(step, self)
        if not exec_modal(dialog):
            return
        try:
            edited = dialog.edited()
        except ValueError as error:  # a number that will not parse
            self.window.statusBar().showMessage(f"Could not read that: {error}", 6000)
            return
        if edited != step:
            self.window.replace_step(index, edited)

    def _history_chosen(self, item: QListWidgetItem) -> None:
        if self._filling:
            return
        where = item.data(Qt.ItemDataRole.UserRole)
        if where is not None:
            self.window.walk_history(int(where))
