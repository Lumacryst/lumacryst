"""Command palette (O07): find any tool by name, see why one is unavailable, run it.

Everything the ribbon and the menus offer comes from the same command registry, so
the palette lists all of it — including the tools that are greyed out, with the
reason, which is often what a user is looking for.
"""

from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QVBoxLayout,
)

from lumacryst.core.i18n import tr
from lumacryst.gui import iconset, theme

MAX_SHOWN = 40


@dataclass(frozen=True)
class Match:
    command: object
    score: float
    available: bool
    reason: str

    @property
    def where(self) -> str:
        group = self.command.group.replace("&&", "&")
        return f"{self.command.tab} > {group}"


def score(query: str, command) -> float:
    """How well a command answers the query; 0 means it does not."""
    q = query.strip().lower()
    title = command.title.replace("&&", "&").lower()
    if not q:
        return 0.5
    shown = tr(command.title).replace("&&", "&").lower()
    if shown != title:  # in another language, a tool answers to both its names
        if shown == q:
            return 10.0
        if shown.startswith(q):
            return 8.0 - 0.001 * len(shown)
        if q in shown:
            return 6.0 - 0.001 * len(shown)
    if title == q:
        return 10.0
    if title.startswith(q):
        return 8.0 - 0.001 * len(title)
    if q in title:
        return 6.0 - 0.001 * len(title)
    haystack = f"{command.tab} {command.group} {command.tooltip} {command.id}".lower()
    if q in haystack:
        return 3.0
    return 2.0 if _subsequence(q, title) else 0.0


def _subsequence(q: str, title: str) -> bool:
    """The letters of ``q`` in order, so "stdcl" finds "Standard Cell"."""
    it = iter(title)
    return all(c in it for c in q if not c.isspace())


class CommandPalette(QDialog):
    """Type to search, Enter to run, Esc to close."""

    def __init__(self, main):
        super().__init__(main)
        self.main = main
        self.setWindowTitle("Find Tool")
        self.resize(600, 440)
        self.chosen: str | None = None
        self.query = QLineEdit()
        self.query.setPlaceholderText("Search every tool…")
        self.query.setClearButtonEnabled(True)
        self.list = QListWidget()
        self.list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.list.setAlternatingRowColors(True)
        self.list.itemActivated.connect(self.run)
        self.list.itemClicked.connect(self.run)
        self.hint = QLabel(theme.span("Enter runs the tool · unavailable tools say why"))
        lay = QVBoxLayout(self)
        lay.addWidget(self.query)
        lay.addWidget(self.list, 1)
        lay.addWidget(self.hint)
        self.query.textChanged.connect(self.search)
        self.query.installEventFilter(self)
        self.search("")

    # -- searching
    def matches(self, query: str) -> list[Match]:
        registry = self.main.registry
        context = registry.availability(self._context())
        out = []
        for command in registry:
            s = score(query, command)
            if s <= 0:
                continue
            available, reason = context.get(command.id, (True, ""))
            if command.handler is None and command.planned:
                available = False
                reason = f"Coming in a future version (feature {command.planned})"
            out.append(Match(command, s + (0.5 if available else 0.0), available, reason))
        out.sort(key=lambda m: (-m.score, m.command.title))
        return out[:MAX_SHOWN]

    def _context(self):
        from lumacryst.commands.context import context_for

        return context_for(self.main.data, n_selected=len(self.main.selection))

    def search(self, query: str) -> list[Match]:
        found = self.matches(query)
        self.list.clear()
        for m in found:
            command = m.command
            keys = QKeySequence(command.shortcut).toString() if command.shortcut else ""
            title = tr(command.title).replace("&&", "&") + (f"   {keys}" if keys else "")
            item = QListWidgetItem(iconset.icon(command.icon), title)
            item.setToolTip(f"{m.where} — {command.tooltip if m.available else m.reason}")
            item.setData(Qt.ItemDataRole.UserRole, command.id)
            if not m.available:
                item.setForeground(Qt.GlobalColor.gray)
                item.setText(f"{title}   —   {m.reason}")
            self.list.addItem(item)
        if self.list.count():
            self.list.setCurrentRow(0)
        return found

    # -- running
    def run(self, item: QListWidgetItem | None = None) -> str | None:
        item = item or self.list.currentItem()
        if item is None:
            return None
        command_id = item.data(Qt.ItemDataRole.UserRole)
        action = self.main.actions.get(command_id)
        if action is None or not action.isEnabled():
            return None
        self.chosen = command_id
        self.accept()
        action.trigger()
        return command_id

    def eventFilter(self, obj, event):
        """Up and down in the text box move through the list; Enter runs."""
        if obj is self.query and event.type() == event.Type.KeyPress:
            if event.key() in (Qt.Key.Key_Up, Qt.Key.Key_Down, Qt.Key.Key_PageUp,
                               Qt.Key.Key_PageDown):  # fmt: skip
                self.list.keyPressEvent(event)
                return True
            if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                self.run()
                return True
        return super().eventFilter(obj, event)
