"""Crash handler (Q02): log unhandled errors, save a report, offer to file a bug."""

from __future__ import annotations

import datetime as _dt
import logging
import sys
import threading
import traceback
from pathlib import Path

from lumacryst.core.paths import log_dir, redact_home

log = logging.getLogger(__name__)

_installed = {"done": False, "showing": False}


def write_crash_report(text: str, directory: Path | None = None) -> Path:
    directory = directory or log_dir()
    directory.mkdir(parents=True, exist_ok=True)
    stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    path = directory / f"crash-{stamp}.txt"
    path.write_text(redact_home(text), encoding="utf-8")
    return path


def _show_dialog(text: str, report_path: Path) -> None:
    from PySide6.QtWidgets import QApplication, QMessageBox

    from lumacryst.gui.bug_dialog import BugReportDialog

    app = QApplication.instance()
    if app is None or _installed["showing"]:
        return
    if app.platformName() in ("offscreen", "minimal"):
        return  # headless (CI, tests, batch use): nobody can click a dialog
    _installed["showing"] = True
    try:
        box = QMessageBox()
        box.setIcon(QMessageBox.Icon.Critical)
        box.setWindowTitle("LumaCryst ran into a problem")
        box.setText(
            "An unexpected error occurred. LumaCryst will try to keep running, "
            "but you may want to save your work."
        )
        box.setInformativeText(f"A crash report was saved to:\n{redact_home(str(report_path))}")
        box.setDetailedText(redact_home(text))
        report = box.addButton("Report a Bug…", QMessageBox.ButtonRole.ActionRole)
        box.addButton(QMessageBox.StandardButton.Close)
        box.exec()
        if box.clickedButton() is report:
            dlg = BugReportDialog(description="LumaCryst crashed with this error:\n\n" + text)
            dlg.load_system_info()
            dlg.exec()
    finally:
        _installed["showing"] = False


def handle_exception(exc_type, exc, tb) -> None:
    if issubclass(exc_type, KeyboardInterrupt):
        sys.__excepthook__(exc_type, exc, tb)
        return
    text = "".join(traceback.format_exception(exc_type, exc, tb))
    log.critical("Unhandled exception:\n%s", text)
    try:
        path = write_crash_report(text)
    except OSError:
        path = Path("(could not write crash report)")
    try:
        _show_dialog(text, path)
    except Exception:  # never let the crash handler crash
        log.exception("Crash dialog failed")


def install() -> None:
    if _installed["done"]:
        return
    sys.excepthook = handle_exception
    threading.excepthook = lambda a: handle_exception(a.exc_type, a.exc_value, a.exc_traceback)
    _installed["done"] = True
