"""Help → Report a Bug (Q01). Shows exactly what will be shared before anything leaves."""

from __future__ import annotations

from PySide6.QtCore import QUrl
from PySide6.QtGui import QDesktopServices, QGuiApplication
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QVBoxLayout,
)

from lumacryst.core.diagnostics import collect, format_markdown
from lumacryst.core.logging import recent_log_lines
from lumacryst.core.paths import redact_home
from lumacryst.support.bug_report import build_bug_report

LOG_LINES = 200


class BugReportDialog(QDialog):
    def __init__(self, parent=None, description: str = "", logs: str | None = None):
        super().__init__(parent)
        self.setWindowTitle("Report a Bug")
        self.resize(640, 640)
        self.last_url: str | None = None

        intro = QLabel(
            "This opens a pre-filled report on GitHub in your browser. Nothing is sent "
            "until you review it there and click <b>Submit</b>. Your home folder name is "
            "replaced by <code>~</code>."
        )
        intro.setWordWrap(True)

        self.title = QLineEdit()
        self.title.setPlaceholderText(
            "Short summary, e.g. 'Crash when opening a CIF with partial occupancy'"
        )
        self.description = QPlainTextEdit(description)
        self.description.setPlaceholderText("What happened, and what did you expect?")
        self.steps = QPlainTextEdit()
        self.steps.setPlaceholderText("1. Open file ...\n2. Click ...")
        self.steps.setMaximumHeight(90)

        self.system_info = QPlainTextEdit()
        self.system_info.setReadOnly(True)
        self.system_info.setPlainText("Collecting system information…")
        self.include_logs = QCheckBox(f"Include the last {LOG_LINES} lines of the log")
        self.include_logs.setChecked(True)
        self._logs = logs if logs is not None else "\n".join(recent_log_lines(LOG_LINES))

        form = QFormLayout()
        form.addRow("Title", self.title)
        form.addRow("What happened?", self.description)
        form.addRow("Steps", self.steps)
        form.addRow("System info", self.system_info)
        form.addRow("", self.include_logs)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        self.open_button = buttons.addButton(
            "Open Report in Browser", QDialogButtonBox.ButtonRole.AcceptRole
        )
        buttons.accepted.connect(self.open_report)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addWidget(intro)
        layout.addLayout(form)
        layout.addWidget(buttons)

    def load_system_info(self, include_gpu: bool = True) -> None:
        QGuiApplication.setOverrideCursor(self.cursor())
        try:
            text = format_markdown(collect(include_gpu=include_gpu))
        finally:
            QGuiApplication.restoreOverrideCursor()
        self.system_info.setPlainText(redact_home(text))

    def build(self):
        return build_bug_report(
            title=self.title.text().strip(),
            description=self.description.toPlainText().strip(),
            steps=self.steps.toPlainText().strip(),
            system_info=self.system_info.toPlainText(),
            logs=self._logs if self.include_logs.isChecked() else "",
        )

    def open_report(self) -> None:
        report = self.build()
        self.last_url = report.url
        if report.overflow:
            QGuiApplication.clipboard().setText(report.overflow)
            QMessageBox.information(
                self,
                "Report a Bug",
                "Some details were too long for the link and have been copied to your "
                "clipboard. Please paste them into the issue before submitting.",
            )
        QDesktopServices.openUrl(QUrl(report.url))
        self.accept()
