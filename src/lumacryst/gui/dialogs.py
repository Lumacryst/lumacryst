"""Running dialogs modally against the window they belong to.

``QDialog.exec()`` on its own blocks *every* window of the application, and a
dialog created without a parent can end up behind the window it belongs to.
``exec_modal`` gives a dialog its parent window and blocks that window only: the
window underneath takes no input (and keeps the dialog on top of it) while other
tool windows, such as the Electronic Structure window, stay usable. The dialog
itself stays movable: see :func:`movable`.
"""

from __future__ import annotations

import contextlib
import os

from PySide6.QtCore import QEvent, QEventLoop, QObject, Qt
from PySide6.QtWidgets import QApplication, QDialog, QWidget


def window_modal(dialog: QDialog, parent: QWidget | None = None) -> QDialog:
    """Make ``dialog`` block its parent window (and nothing else)."""
    if dialog.parent() is None:
        parent = parent or _active_window(dialog)
        if parent is not None:
            dialog.setParent(parent, dialog.windowFlags() | Qt.WindowType.Dialog)
    if hasattr(dialog, "setModal"):  # QDialog; a plain window gets the modality only
        dialog.setModal(True)
    dialog.setWindowModality(Qt.WindowModality.WindowModal)
    return dialog


#: "movable" or "modal" forces how dialogs are run (the tests use it).
MODE_ENV = "LUMACRYST_DIALOGS"


def movable() -> bool:
    """Whether dialogs are run so that they can be moved off their window.

    A dialog that is modal *to the window manager* is, on GNOME and as a macOS
    sheet, attached to its window: it cannot be dragged aside, although most of
    ours change the picture behind them as their settings change. So the dialog is
    shown as an ordinary window and the blocking is done here (see
    :func:`exec_modal`). On the offscreen platform (tests, headless runs) there is
    no window manager and the plain modal run is kept.
    """
    forced = os.environ.get(MODE_ENV, "").strip().lower()
    if forced in ("movable", "modal"):
        return forced == "movable"
    app = QApplication.instance()
    return app is not None and app.platformName() not in ("offscreen", "minimal")


def exec_modal(dialog: QDialog, parent: QWidget | None = None) -> bool:
    """Show ``dialog`` blocking its parent window; True if it was accepted.

    The window underneath takes no clicks or keys until the dialog is closed, and a
    click on it brings the dialog back to the front, but the dialog itself can be
    moved anywhere.
    """
    if not movable() or not isinstance(dialog, QDialog):
        window_modal(dialog, parent)
        return dialog.exec() == QDialog.DialogCode.Accepted
    if dialog.parent() is None:
        parent = parent or _active_window(dialog)
        if parent is not None:
            dialog.setParent(parent, dialog.windowFlags() | Qt.WindowType.Dialog)
    owner = dialog.parentWidget().window() if dialog.parentWidget() is not None else None
    dialog.setModal(False)
    dialog.setWindowModality(Qt.WindowModality.NonModal)
    app = QApplication.instance()
    block = _Block(owner, dialog) if owner is not None else None
    if block is not None:
        app.installEventFilter(block)
    loop = QEventLoop()
    dialog.finished.connect(loop.quit)
    try:
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()
        loop.exec()
    finally:
        if block is not None:
            app.removeEventFilter(block)
        with contextlib.suppress(RuntimeError, TypeError):
            dialog.finished.disconnect(loop.quit)
    # QDialog's own result: several dialogs keep what they made in an attribute
    # called ``result``, which hides the method (the SQS dialog raised here)
    return QDialog.result(dialog) == QDialog.DialogCode.Accepted


_BLOCKED = frozenset(
    {
        QEvent.Type.MouseButtonPress,
        QEvent.Type.MouseButtonRelease,
        QEvent.Type.MouseButtonDblClick,
        QEvent.Type.Wheel,
        QEvent.Type.KeyPress,
        QEvent.Type.KeyRelease,
        QEvent.Type.Shortcut,
        QEvent.Type.ShortcutOverride,
        QEvent.Type.ContextMenu,
        QEvent.Type.DragEnter,
        QEvent.Type.Drop,
        QEvent.Type.TouchBegin,
        QEvent.Type.TabletPress,
        QEvent.Type.Close,
    }
)


class _Block(QObject):
    """Keeps a window from being used while a dialog of it is open.

    Input meant for the window (or any widget in it) is dropped, and a click on it
    brings the dialog forward, which is what a modal dialog does. Other windows of
    the application (tool windows, the dialog's own pop-ups) are left alone.
    """

    def __init__(self, owner: QWidget, dialog: QDialog):
        super().__init__(dialog)
        self.owner, self.dialog = owner, dialog

    def _of_owner(self, obj) -> bool:
        if isinstance(obj, QWidget):
            return obj.window() is self.owner
        return obj is self.owner.windowHandle()

    def eventFilter(self, obj, event) -> bool:
        kind = event.type()
        if kind not in _BLOCKED or not self._of_owner(obj):
            return False
        if kind == QEvent.Type.Close:
            event.ignore()
        if kind in (QEvent.Type.MouseButtonPress, QEvent.Type.Close):
            self.dialog.raise_()
            self.dialog.activateWindow()
        return True


def _active_window(dialog: QDialog) -> QWidget | None:
    app = QApplication.instance()
    if app is None:
        return None
    window = app.activeWindow()
    if window is not None and window is not dialog:
        return window
    for w in app.topLevelWidgets():
        if w is not dialog and w.isVisible() and w.inherits("QMainWindow"):
            return w
    return None
