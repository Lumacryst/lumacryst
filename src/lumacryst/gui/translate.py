"""Putting the translations onto widgets (O11).

The catalogue (``lumacryst.core.i18n``) is keyed by the English text, so the texts do
not have to be marked in the source: when a window is about to be shown, this walks
it and replaces every fixed text it finds in the catalogue: labels, buttons, tick
boxes, group titles, window titles, tooltips, placeholders, the entries of drop-down
lists, table headers, menus. A text that is not in the catalogue is left alone,
which is what makes this safe on labels that show data (a file name, a formula).

What it does not reach: texts made at run time from numbers (a summary, a status
message), and texts changed after a window is shown. Those stay in English until
they are translated where they are made, with :func:`lumacryst.core.i18n.tr`.

In English nothing is installed and nothing is walked.
"""

from __future__ import annotations

from PySide6.QtCore import QEvent, QObject
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QAbstractButton,
    QApplication,
    QComboBox,
    QGroupBox,
    QLabel,
    QLineEdit,
    QMenu,
    QPlainTextEdit,
    QTabBar,
    QTableWidget,
    QTextEdit,
    QTreeWidget,
    QWidget,
)

from lumacryst.core import i18n

#: Remembers, per widget and property, the English text and what was shown for it,
#: so a widget is not translated twice and a text the code has since changed is seen
#: as new.
_MARK = "_lumacryst_i18n"


def _swap(owner: QObject, key: str, now: str, put) -> None:
    if not now:
        return
    marks = owner.property(_MARK) or {}
    source, shown = marks.get(key, (None, None))
    if shown != now:  # never translated, or changed by the code since
        source = now
    new = i18n.tr(source)
    if new != now:
        put(new)
    if new != source:
        marks[key] = (source, new)
        owner.setProperty(_MARK, marks)


def translate_action(action: QAction) -> None:
    _swap(action, "text", action.text(), action.setText)
    # an action's tooltip defaults to its text: translate it only if it was set apart
    if action.toolTip() and "<" not in action.toolTip():
        _swap(action, "tip", action.toolTip(), action.setToolTip)
    if action.statusTip():
        _swap(action, "status", action.statusTip(), action.setStatusTip)


def translate_widget(widget: QWidget) -> None:
    """Translate one widget's own texts (not its children's)."""
    if widget.isWindow() and widget.windowTitle():
        _swap(widget, "window", widget.windowTitle(), widget.setWindowTitle)
    if widget.toolTip() and not widget.toolTip().startswith("<"):
        _swap(widget, "tip", widget.toolTip(), widget.setToolTip)
    if isinstance(widget, QLabel | QAbstractButton):
        # a tool button showing an action takes its text from the action
        if not (hasattr(widget, "defaultAction") and widget.defaultAction() is not None):
            _swap(widget, "text", widget.text(), widget.setText)
    elif isinstance(widget, QGroupBox | QMenu):
        _swap(widget, "title", widget.title(), widget.setTitle)
    elif isinstance(widget, QLineEdit | QPlainTextEdit | QTextEdit):
        # what the user types is theirs; only the greyed hint is ours
        _swap(widget, "hint", widget.placeholderText(), widget.setPlaceholderText)
    elif isinstance(widget, QComboBox):
        for k in range(widget.count()):
            # an entry with no data behind it is read back by its text: leave it
            if widget.itemData(k) is not None:
                _swap(widget, f"item{k}", widget.itemText(k),
                      lambda new, k=k: widget.setItemText(k, new))  # fmt: skip
    elif isinstance(widget, QTableWidget):
        for k in range(widget.columnCount()):
            item = widget.horizontalHeaderItem(k)
            if item is not None:
                _swap(widget, f"column{k}", item.text(), item.setText)
    elif isinstance(widget, QTreeWidget):
        header = widget.headerItem()
        for k in range(widget.columnCount()):
            _swap(widget, f"column{k}", header.text(k),
                  lambda new, k=k: header.setText(k, new))  # fmt: skip
    for action in QWidget.actions(widget):  # (a window may have an attribute of that name)
        translate_action(action)


def translate_tree(window: QWidget) -> None:
    """Translate a window and everything in it. Tab bars are left alone: their texts
    are file names, or names the code looks tabs up by (the ribbon translates its
    own)."""
    if not i18n.active():
        return
    translate_widget(window)
    for child in window.findChildren(QWidget):
        if isinstance(child, QTabBar):
            continue
        translate_widget(child)
    for action in window.findChildren(QAction):
        translate_action(action)


class _Watcher(QObject):
    """Translates each window as it is about to appear."""

    busy = False

    def eventFilter(self, watched, event):
        if (not self.busy and event.type() == QEvent.Type.Show and isinstance(watched, QWidget)
                and (watched.isWindow() or watched.inherits("QDockWidget"))):  # fmt: skip
            self.busy = True  # setting a text can show something in turn
            try:
                translate_tree(watched)
            finally:
                self.busy = False
        return False


_watcher: _Watcher | None = None


def install(language: str | None = None) -> str:
    """Load the catalogue for ``language`` (default: the user's choice) and start
    translating windows as they open. Returns the language in use."""
    global _watcher
    from lumacryst.gui import language as chosen

    used = i18n.load(language or chosen.locale_name())
    app = QApplication.instance()
    if app is None:
        return used
    if i18n.active() and _watcher is None:
        _watcher = _Watcher(app)
        app.installEventFilter(_watcher)
    elif not i18n.active() and _watcher is not None:
        app.removeEventFilter(_watcher)
        _watcher = None
    for window in app.topLevelWidgets():
        if window.isVisible():
            translate_tree(window)
    return used
