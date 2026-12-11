"""Help → Check for Updates (O12).

The dialog opens having asked nothing. Pressing the button is the explicit action
that allows one request to GitHub's public releases API; the alternative button opens
the releases page in a browser, which asks nothing of the app at all. Nothing is ever
downloaded or installed: how LumaCryst was installed decides how it is updated, and
the dialog says so rather than guessing.
"""

from __future__ import annotations

from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
)

from lumacryst.gui import theme
from lumacryst.support import updates


class _Check(QThread):
    """One request, off the GUI thread so the window keeps painting."""

    done = Signal(object)

    def run(self) -> None:  # pragma: no cover - needs the network
        self.done.emit(updates.check())


class UpdateDialog(QDialog):
    """Ask once, when told to."""

    def __init__(self, main):
        super().__init__(main)
        self.main = main
        self.setWindowTitle("Check for Updates")
        self.setMinimumWidth(460)
        self._thread: _Check | None = None

        self.message = QLabel(
            f"You are running LumaCryst {updates.current_version()}.<br><br>"
            + theme.span(
                "Nothing has been sent yet. Checking asks GitHub for the latest "
                "release number — nothing about your machine, your structure or "
                "this session is included — and nothing is ever installed."
            )
        )
        self.message.setWordWrap(True)

        self.check = QPushButton("Check Now")
        self.check.clicked.connect(self.run_check)
        self.page = QPushButton("Open Releases Page")
        self.page.clicked.connect(self.open_page)
        # While thinking about the next version: say what it should have.
        self.propose = QPushButton("Propose a Feature")
        self.propose.setToolTip(
            "Describe something you would like LumaCryst to do; it opens as a request "
            "you review and send yourself"
        )
        self.propose.clicked.connect(self.propose_feature)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)

        row = QHBoxLayout()
        row.addWidget(self.check)
        row.addWidget(self.page)
        row.addWidget(self.propose)
        row.addStretch(1)
        row.addWidget(buttons)

        layout = QVBoxLayout(self)
        layout.addWidget(self.message)
        layout.addLayout(row)

    # ------------------------------------------------------------------ the check
    def run_check(self) -> None:
        """The explicit action that allows the request."""
        self.check.setEnabled(False)
        self.message.setText("Asking GitHub…")
        self._thread = _Check(self)
        self._thread.done.connect(self.show_result)
        self._thread.finished.connect(lambda: self.check.setEnabled(True))
        self._thread.start()

    def show_result(self, found) -> None:
        """Say what came back, and offer the page when there is something newer."""
        text = updates.describe(found)
        if found.ok and updates.newer(found.version, updates.current_version()):
            text += "<br><br>" + theme.span(
                "Update the way you installed it — pip, conda or your package "
                "manager. The release page has the notes and the files."
            )
            self.page.setText(f"Open {found.version} on GitHub")
            self._url = found.url
        self.message.setText(text)

    def propose_feature(self):
        """The feature request window (Home → Feedback), from here."""
        from lumacryst.gui.dialogs import exec_modal
        from lumacryst.gui.feedback_dialog import FeedbackDialog

        dialog = FeedbackDialog(self)
        exec_modal(dialog)
        return dialog

    def open_page(self) -> None:
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices

        QDesktopServices.openUrl(QUrl(getattr(self, "_url", updates.RELEASES_PAGE)))

    def closeEvent(self, event):
        thread = self._thread
        if thread is not None and thread.isRunning():
            thread.wait(2000)
        super().closeEvent(event)
