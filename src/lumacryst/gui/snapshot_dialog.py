"""Named snapshots of a structure, and what changed between them (O09)."""

from __future__ import annotations

from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
)

from lumacryst.pipeline.snapshots import SnapshotError, compare


class SnapshotDialog(QDialog):
    """Take a snapshot, go back to one, or compare two.

    The list is of *states*, not of structures: going back to one rebuilds it from
    the pipeline, so it is the same structure it was and not a copy that has drifted.
    """

    def __init__(self, window, snapshots):
        super().__init__(window)
        self.setWindowTitle("Snapshots")
        self.main = window
        self.snapshots = snapshots

        self.list = QListWidget()
        self.list.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        self.list.currentRowChanged.connect(lambda _r: self._describe())
        self.output = QPlainTextEdit()
        self.output.setReadOnly(True)
        self.output.setMinimumHeight(140)
        self.note = QLabel(
            "A snapshot remembers the steps, not the atoms, so going back to one "
            "rebuilds it exactly and costs almost nothing to keep."
        )
        self.note.setWordWrap(True)

        take = QPushButton("Take one now")
        take.clicked.connect(self._take)
        back = QPushButton("Go back to it")
        back.clicked.connect(self._restore)
        against = QPushButton("Compare the two selected")
        against.clicked.connect(self._compare)
        drop = QPushButton("Forget it")
        drop.clicked.connect(self._forget)
        row = QHBoxLayout()
        for button in (take, back, against, drop):
            row.addWidget(button)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addWidget(self.list)
        layout.addLayout(row)
        layout.addWidget(self.output)
        layout.addWidget(self.note)
        layout.addWidget(buttons)
        self._refill()

    def _refill(self) -> None:
        self.list.clear()
        for snapshot in self.snapshots:
            self.list.addItem(snapshot.describe())
        if len(self.snapshots):
            self.list.setCurrentRow(self.list.count() - 1)

    def _current(self):
        row = self.list.currentRow()
        items = list(self.snapshots)
        return items[row] if 0 <= row < len(items) else None

    def _describe(self) -> None:
        snapshot = self._current()
        if snapshot is None:
            self.output.setPlainText("")
            return
        document = self.main.document
        if document is None:
            return
        try:
            difference = compare(snapshot.state, document.state, document.evaluator)
        except Exception as e:
            self.output.setPlainText(str(e))
            return
        self.output.setPlainText(f"Since “{snapshot.name}”:\n{difference.text()}")

    def _take(self) -> None:
        document = self.main.document
        if document is None:
            return
        name, ok = QInputDialog.getText(self, "Snapshot", "Call it:")
        if not ok or not name.strip():
            return
        self.snapshots.take(name.strip(), document.state)
        self._refill()

    def _restore(self) -> None:
        snapshot = self._current()
        if snapshot is None or self.main.document is None:
            return
        if self.main.go_to_state(snapshot.state, f"Back to “{snapshot.name}”"):
            self._describe()

    def _forget(self) -> None:
        snapshot = self._current()
        if snapshot is None:
            return
        try:
            self.snapshots.remove(snapshot.name)
        except SnapshotError as e:
            self.output.setPlainText(str(e))
            return
        self._refill()

    def _compare(self) -> None:
        rows = sorted(i.row() for i in self.list.selectedIndexes())
        items = list(self.snapshots)
        if len(rows) != 2:
            self.output.setPlainText("Select two snapshots to compare them.")
            return
        first, second = items[rows[0]], items[rows[1]]
        document = self.main.document
        evaluator = document.evaluator if document is not None else None
        difference = compare(first.state, second.state, evaluator)
        self.output.setPlainText(f"From “{first.name}” to “{second.name}”:\n{difference.text()}")
