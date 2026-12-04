"""Running dialogs modally against the window they belong to.

``QDialog.exec()`` on its own blocks *every* window of the application, and a
dialog created without a parent can end up behind the window it belongs to.
``exec_modal`` gives a dialog its parent window and makes it window-modal: the
window underneath is blocked (and keeps the dialog on top of it) while other
tool windows, such as the Electronic Structure window, stay usable.
"""

from __future__ import annotations

from PySide6.QtCore import Qt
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


def exec_modal(dialog: QDialog, parent: QWidget | None = None) -> bool:
    """Show ``dialog`` blocking its parent window; True if it was accepted."""
    window_modal(dialog, parent)
    return dialog.exec() == QDialog.DialogCode.Accepted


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
