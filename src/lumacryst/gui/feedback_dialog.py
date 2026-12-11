"""Help → Feedback (Q05): ask for a feature, or say what is in the way.

The same arrangement as the bug report: the text is written here, opened in the
browser pre-filled, and sent only when the user submits it there. Nothing about the
machine is attached — a feature request is about the work, not the setup.
"""

from __future__ import annotations

from PySide6.QtCore import QUrl
from PySide6.QtGui import QDesktopServices, QGuiApplication
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QVBoxLayout,
)

from lumacryst.support.bug_report import build_feature_request

TITLE_PREFIX = "[Feature]: "


class FeedbackDialog(QDialog):
    """What the user wants to be able to do, on its way to the issue form."""

    def __init__(self, parent=None, problem: str = ""):
        super().__init__(parent)
        self.setWindowTitle("Feedback")
        self.resize(620, 520)
        self.last_url: str | None = None

        intro = QLabel(
            "Tell us what you would like LumaCryst to do. This opens a pre-filled "
            "request on GitHub in your browser; nothing is sent until you review it "
            "there and click <b>Submit</b>. Nothing about your machine is attached. "
            "The request is a public page: leave Contact empty unless you are happy "
            "for it to be seen there."
        )
        intro.setWordWrap(True)

        self.title = QLineEdit()
        self.title.setPlaceholderText("Short summary, e.g. 'Nanowire builder'")
        self.problem = QPlainTextEdit(problem)
        self.problem.setPlaceholderText(
            "The task or workflow you are trying to get through, not only the "
            "feature — what are you building, and where does it stall?"
        )
        self.proposal = QPlainTextEdit()
        self.proposal.setPlaceholderText("How you imagine it working. Optional.")
        self.proposal.setMaximumHeight(110)
        self.references = QPlainTextEdit()
        self.references.setPlaceholderText(
            "Papers, or software that already does this (VESTA, OVITO, VASPKIT…). Optional."
        )
        self.references.setMaximumHeight(80)
        self.contact = QLineEdit()
        self.contact.setPlaceholderText(
            "Optional: a name or e-mail, to be told or credited when it is built"
        )

        form = QFormLayout()
        form.addRow("Title", self.title)
        form.addRow("What would you like to do?", self.problem)
        form.addRow("How might it work?", self.proposal)
        form.addRow("References", self.references)
        form.addRow("Contact", self.contact)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        self.open_button = buttons.addButton(
            "Open Request in Browser", QDialogButtonBox.ButtonRole.AcceptRole
        )
        buttons.accepted.connect(self.open_request)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addWidget(intro)
        layout.addLayout(form)
        layout.addWidget(buttons)

    def build(self):
        title = self.title.text().strip()
        if title and not title.startswith(TITLE_PREFIX):
            title = TITLE_PREFIX + title
        return build_feature_request(
            title=title,
            problem=self.problem.toPlainText().strip(),
            proposal=self.proposal.toPlainText().strip(),
            references=self.references.toPlainText().strip(),
            contact=self.contact.text().strip(),
        )

    def open_request(self) -> None:
        request = self.build()
        self.last_url = request.url
        if request.overflow:
            QGuiApplication.clipboard().setText(request.overflow)
            QMessageBox.information(
                self,
                "Feedback",
                "Some of what you wrote was too long for the link and has been copied "
                "to your clipboard. Please paste it into the request before submitting.",
            )
        QDesktopServices.openUrl(QUrl(request.url))
        self.accept()
