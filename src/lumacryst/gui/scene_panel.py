"""Scene panel (E18): what is in the view, with a tick box each.

One row for the unit cell, one for the bonds, and one per element with its atom
count. Unticking a row hides it; double-clicking an element selects its atoms.
Hiding here is the same view state as View → Hide Selected: it is not an edit,
is not saved, and Show All brings everything back.
"""

from __future__ import annotations

from collections import Counter

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QDockWidget,
    QLabel,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from lumacryst.gui import theme

CELL, BONDS = "cell", "bonds"


class ScenePanel(QDockWidget):
    def __init__(self, window):
        super().__init__("Scene", window)
        self.setObjectName("ScenePanel")
        self.window_ = window
        self._shown = None  # what the tree was last built from
        self._toggling = False  # inside a row's itemChanged: its item must not be deleted
        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.setRootIsDecorated(False)
        self.tree.itemChanged.connect(self._toggled)
        self.tree.itemDoubleClicked.connect(self._picked)
        hint = QLabel(theme.span("Untick to hide. Double-click an element to select its atoms."))
        hint.setWordWrap(True)
        body = QWidget()
        lay = QVBoxLayout(body)
        lay.addWidget(self.tree, 1)
        lay.addWidget(hint)
        self.setWidget(body)
        self.setMinimumWidth(200)

    # ------------------------------------------------------------------ contents
    def _state(self):
        w = self.window_
        s = w.data.structure if w.data is not None else None
        if s is None:
            return None
        symbols = list(s.symbols)
        hidden = Counter(symbols[i] for i in w.hidden if i < len(symbols))
        counts = Counter(symbols)
        return (bool(w.style_.show_cell), bool(w.style_.show_bonds), s.has_cell,
                tuple((el, counts[el], hidden.get(el, 0)) for el in sorted(counts)))  # fmt: skip

    def sync(self) -> None:
        """Bring the rows up to date. Called on every redraw, so it does nothing
        unless what is in the view changed."""
        state = self._state()
        if state == self._shown:
            return
        rows = self._rows(state)
        keys = [self.tree.topLevelItem(i).data(0, Qt.ItemDataRole.UserRole)
                for i in range(self.tree.topLevelItemCount())]  # fmt: skip
        if keys != [key for _, key, _ in rows] and self._toggling:
            # Ticking a row redraws the view, which comes back here while Qt is still
            # inside that row's setData. Deleting the row now is a use after free
            # (it crashed on Windows); rebuild once Qt has let go of it.
            QTimer.singleShot(0, self.sync)
            return
        self._shown = state
        self.tree.blockSignals(True)
        if keys == [key for _, key, _ in rows]:
            # the same rows: change them where they are, so no item is ever deleted
            # from under a click on it
            for i, (text, _, check) in enumerate(rows):
                item = self.tree.topLevelItem(i)
                item.setText(0, text)
                item.setCheckState(0, check)
        else:
            self.tree.clear()
            for text, key, check in rows:
                self._row(text, key, check)
        self.tree.blockSignals(False)

    @staticmethod
    def _rows(state) -> list[tuple[str, str, Qt.CheckState]]:
        if state is None:
            return []
        cell, bonds, has_cell, elements = state
        on, off, part = (Qt.CheckState.Checked, Qt.CheckState.Unchecked,
                         Qt.CheckState.PartiallyChecked)  # fmt: skip
        rows = [("Unit cell", CELL, on if cell else off)] if has_cell else []
        rows.append(("Bonds", BONDS, on if bonds else off))
        for element, n, gone in elements:
            check = on if gone == 0 else off if gone == n else part
            text = f"{element}   ({n} atom{'s' if n != 1 else ''}"
            rows.append((text + (f", {gone} hidden)" if gone else ")"), f"el:{element}", check))
        return rows

    def _row(self, text: str, key: str, check) -> None:
        item = QTreeWidgetItem([text])
        item.setData(0, Qt.ItemDataRole.UserRole, key)
        item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
        item.setCheckState(0, check)
        self.tree.addTopLevelItem(item)

    def row(self, key: str) -> QTreeWidgetItem | None:
        for i in range(self.tree.topLevelItemCount()):
            item = self.tree.topLevelItem(i)
            if item.data(0, Qt.ItemDataRole.UserRole) == key:
                return item
        return None

    def _atoms_of(self, element: str) -> set[int]:
        s = self.window_.data.structure
        return {i for i, symbol in enumerate(s.symbols) if symbol == element}

    # ------------------------------------------------------------------ actions
    def _toggled(self, item, _column=0) -> None:
        self._toggling = True
        try:
            self._apply(item)
        finally:
            self._toggling = False

    def _apply(self, item) -> None:
        w = self.window_
        key = item.data(0, Qt.ItemDataRole.UserRole)
        on = item.checkState(0) != Qt.CheckState.Unchecked
        if key == CELL:
            w.set_style(show_cell=on)
        elif key == BONDS:
            w.set_style(show_bonds=on)
        elif key.startswith("el:") and w.data is not None:
            atoms = self._atoms_of(key[3:])
            w.hidden = (w.hidden - atoms) if on else (w.hidden | atoms)
            if not on:
                w.selection -= atoms  # a hidden atom cannot stay selected
            w.refresh()
            w.update_commands()

    def _picked(self, item, _column=0) -> None:
        key = item.data(0, Qt.ItemDataRole.UserRole)
        if key.startswith("el:") and self.window_.data is not None:
            self.window_.set_selection(sorted(self._atoms_of(key[3:]) - self.window_.hidden))
