"""Surface → Polarity Check (D03): what the two faces of this slab look like."""

from __future__ import annotations

from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QLabel,
    QTextBrowser,
    QVBoxLayout,
)

from lumacryst.analysis.polarity import SlabReport


def report_html(report: SlabReport) -> str:
    """The report as the dialog shows it, and as Copy puts it on the clipboard."""
    faces = {True: "the same", False: "different", None: "not compared"}[report.symmetric]
    rows = [
        ("Surface normal", f"along <b>{report.axis_name}</b>, {report.vacuum:.2f} Å of vacuum"),
        ("Surface area", f"{report.area:.2f} Å²"),
        ("Dipole", f"{report.dipole:+.3f} e·Å ({report.dipole_per_area:+.4f} e/Å)"),
        ("Polar", "<b>yes</b>" if report.polar else "no"),
        ("Two faces", faces),
        ("Bottom face", "/".join(report.bottom) or "—"),
        ("Top face", "/".join(report.top) or "—"),
    ]
    table = "".join(f"<tr><td>{name}</td><td>{value}</td></tr>" for name, value in rows)
    notes = "".join(f"<li>{note}</li>" for note in report.notes)
    advice = "".join(f"<li>{line}</li>" for line in report.advice)
    html = [f"<table cellpadding=4>{table}</table>"]
    if notes:
        html.append(f"<p><b>Notes</b></p><ul>{notes}</ul>")
    if advice:
        html.append(f"<p><b>What to do</b></p><ul>{advice}</ul>")
    return "\n".join(html)


def report_text(report: SlabReport) -> str:
    """The same thing in plain text, for the clipboard and the status bar."""
    lines = [report.summary(), ""]
    lines.append(f"Normal along {report.axis_name}, {report.vacuum:.2f} Å of vacuum, "
                 f"area {report.area:.2f} Å²")  # fmt: skip
    lines.append(f"Dipole {report.dipole:+.3f} e·Å ({report.dipole_per_area:+.4f} e/Å)")
    lines.append(f"Faces: {'/'.join(report.bottom) or '—'} at the bottom, "
                 f"{'/'.join(report.top) or '—'} on top")  # fmt: skip
    for note in report.notes:
        lines.append(f"- {note}")
    for line in report.advice:
        lines.append(f"* {line}")
    return "\n".join(lines)


class PolarityDialog(QDialog):
    """A slab's polarity and the likeness of its two faces, with what to do about it."""

    def __init__(self, main, report: SlabReport):
        super().__init__(main)
        self.main = main
        self.report = report
        self.setWindowTitle("Polarity Check")
        self.resize(560, 460)

        heading = QLabel(f"<b>{report.summary()}</b>")
        heading.setWordWrap(True)
        self.body = QTextBrowser()
        self.body.setHtml(report_html(report))
        self.body.setOpenExternalLinks(False)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        self.copy_button = buttons.addButton("Copy", QDialogButtonBox.ButtonRole.ActionRole)
        self.copy_button.clicked.connect(self.copy)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addWidget(heading)
        layout.addWidget(self.body, 1)
        layout.addWidget(buttons)

    def copy(self) -> None:
        QGuiApplication.clipboard().setText(report_text(self.report))
        self.main.statusBar().showMessage("Polarity report copied to the clipboard", 4000)
