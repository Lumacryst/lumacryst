"""Help -> Add-ons: optional packages, installed on request (see ``core.addons``)."""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

from PySide6.QtCore import QThread, QTimer, Signal
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from lumacryst.analysis import calculator_process
from lumacryst.core import addons
from lumacryst.gui import theme


class _Install(QThread):
    """Runs one pip command; the window reads its log file while it runs, because a
    packaged app's helper may have no standard output to read."""

    finished_with = Signal(int)

    def __init__(self, commands: list[list[str]], parent=None):
        super().__init__(parent)
        self.commands = commands  # run in order; the first that fails ends it
        self.process: subprocess.Popen | None = None
        self._stopped = False

    def run(self) -> None:
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        code = 0
        for command in self.commands:
            if self._stopped:
                code = -1
                break
            try:
                self.process = subprocess.Popen(
                    command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL, creationflags=flags,
                )  # fmt: skip
                code = self.process.wait()
            except OSError:
                code = -1
            if code != 0:
                break
        self.finished_with.emit(int(code))

    def stop(self) -> None:
        self._stopped = True
        if self.process is not None and self.process.poll() is None:
            self.process.kill()


class AddonsDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Add-ons")
        self.resize(760, 520)
        self.addons = addons.listed()
        self._worker: _Install | None = None
        self._log: Path | None = None
        self._shown = 0
        intro = QLabel(
            "Optional packages that some tools need. Installing one downloads it from "
            "the Python package index (pypi.org); nothing is downloaded until you press "
            "Install and confirm."
        )
        intro.setWordWrap(True)
        self.table = QTableWidget(len(self.addons), 4, self)
        self.table.setHorizontalHeaderLabels(["Add-on", "Status", "What it adds", "To know"])
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setWordWrap(True)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.install_button = QPushButton("Install")
        self.install_button.clicked.connect(self.install_selected)
        self.stop_button = QPushButton("Stop")
        self.stop_button.clicked.connect(self.stop)
        self.stop_button.setEnabled(False)
        self.remove_one_button = QPushButton("Remove")
        self.remove_one_button.setToolTip(
            "Remove the selected add-on, and what only it needed; the others stay"
        )
        self.remove_one_button.clicked.connect(lambda: self.remove_selected())
        self.remove_button = QPushButton("Remove All Add-ons")
        self.remove_button.clicked.connect(lambda: self.remove_all())
        self.remove_button.setVisible(addons.into_app())
        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.output = QPlainTextEdit()
        self.output.setReadOnly(True)
        self.output.setPlaceholderText("What the installer reports appears here.")
        row = QHBoxLayout()
        row.addWidget(self.install_button)
        row.addWidget(self.stop_button)
        row.addWidget(self.remove_one_button)
        row.addStretch(1)
        row.addWidget(self.remove_button)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addWidget(intro)
        lay.addWidget(self.table, 2)
        lay.addLayout(row)
        lay.addWidget(self.status)
        lay.addWidget(self.output, 1)
        lay.addWidget(buttons)
        self._poll = QTimer(self)
        self._poll.setInterval(400)
        self._poll.timeout.connect(self._read_log)
        self.table.itemSelectionChanged.connect(self._selection_changed)
        self.fill()
        self.table.selectRow(0)

    # ------------------------------------------------------------------ table
    def fill(self) -> None:
        for row, addon in enumerate(self.addons):
            there = addons.installed(addon)
            state = ("Installed" if there else
                     "Needs a pip install" if addons.not_for_this_install(addon) else
                     "Not installed")  # fmt: skip
            cells = (addon.title, state, addon.gives, addon.note)
            for column, text in enumerate(cells):
                self.table.setItem(row, column, QTableWidgetItem(text))
        self.table.resizeRowsToContents()
        self._selection_changed()

    def selected(self) -> addons.Addon | None:
        row = self.table.currentRow()
        return self.addons[row] if 0 <= row < len(self.addons) else None

    def _selection_changed(self) -> None:
        addon = self.selected()
        busy = self._worker is not None
        able = addons.can_install()
        unable = addon is not None and addons.not_for_this_install(addon)
        self.install_button.setEnabled(bool(addon) and able and not busy and not unable)
        self.remove_one_button.setEnabled(
            addon is not None and not busy and addons.in_folder(addon)
        )
        if addon is not None:
            self.install_button.setText("Reinstall" if addons.installed(addon) else "Install")
        if unable and not busy:
            self.status.setText(theme.span(
                f"{addon.title} is compiled on your computer, which this installed copy of "
                "LumaCryst cannot do. It works with LumaCryst installed with pip "
                "(pip install lumacryst) in a Python of your own, with a C++ compiler.",
                "error"))  # fmt: skip
        elif not able and not busy:
            command = addons.shown_command(addon) if addon else "pip install …"
            self.status.setText(
                theme.span(
                    f"This LumaCryst has no pip to install with. In its environment: {command}"
                )
            )

    # ------------------------------------------------------------------ install
    def install_selected(self) -> None:
        addon = self.selected()
        if addon is None or self._worker is not None:
            return
        lacking = addons.build_tools_missing(addon)
        if lacking:
            self.status.setText(theme.span(
                f"{addon.title} cannot be built on this computer yet: see the message.",
                "error"))  # fmt: skip
            QMessageBox.warning(self, "Install an add-on", lacking)
            return
        where = ("into LumaCryst's own add-ons folder" if addons.into_app()
                 else "into the Python environment LumaCryst runs in")  # fmt: skip
        question = QMessageBox(
            QMessageBox.Icon.Question, "Install an add-on",
            f"Download and install {addon.title} {where}?",
            QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel, self,
        )  # fmt: skip
        question.setInformativeText(f"{addon.note}\n\nThis runs:\n{addons.shown_command(addon)}")
        if question.exec() != QMessageBox.StandardButton.Ok:
            return
        self.start(addon)

    def start(self, addon: addons.Addon) -> None:
        """Start the install without asking (the question is ``install_selected``)."""
        # a loaded library cannot be replaced on Windows: let go of an idle helper's
        calculator_process.shutdown(only_resting=True)
        self._log = Path(tempfile.mkdtemp(prefix="lumacryst-addon-")) / "pip.log"
        self._shown = 0
        self.output.clear()
        self.status.setText(f"Installing {addon.title}… this can take several minutes.")
        commands = [*addons.install_commands(addon, self._log), *addons.after_commands(addon)]
        self._worker = _Install(commands, self)
        self._worker.finished_with.connect(lambda code, a=addon: self._done(a, code))
        self.install_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self._worker.start()
        self._poll.start()

    def stop(self) -> None:
        if self._worker is not None:
            self._worker.stop()

    def _read_log(self) -> None:
        if self._log is None or not self._log.is_file():
            return
        try:
            text = self._log.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return
        if len(text) > self._shown:
            self.output.appendPlainText(text[self._shown :].rstrip("\n"))
            self._shown = len(text)

    def _done(self, addon: addons.Addon, code: int) -> None:
        self._poll.stop()
        self._read_log()
        self._worker = None
        self.stop_button.setEnabled(False)
        addons.activate()
        calculator_process.shutdown(only_resting=True)  # the next one sees what is new
        self.fill()
        if code == 0 and addons.installed(addon):
            self.status.setText(theme.span(
                f"{addon.title} is installed. Tools that use it work from now on; if one "
                "still says otherwise, restart LumaCryst.", "accent"))  # fmt: skip
        elif code == 0:
            text = (f"The installer finished, but {addon.title} cannot be loaded. Restart "
                    "LumaCryst; if it is still missing, the report below says why.")  # fmt: skip
            self.status.setText(theme.span(text, "error"))
        else:
            self.status.setText(theme.span(
                f"{addon.title} was not installed (the installer ended with code {code}). "
                "The last lines below say why.", "error"))  # fmt: skip

    def remove_selected(self, ask: bool = True) -> None:
        """Remove the selected add-on only."""
        addon = self.selected()
        if addon is None or self._worker is not None or not addons.in_folder(addon):
            return
        if ask:
            question = QMessageBox(
                QMessageBox.Icon.Question, "Remove an add-on", f"Remove {addon.title}?",
                QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel, self,
            )  # fmt: skip
            question.setInformativeText(
                "Its packages and what only it needed are deleted from the add-ons folder. "
                "The other add-ons stay."
            )
            if question.exec() != QMessageBox.StandardButton.Ok:
                return
        calculator_process.shutdown(only_resting=True)
        removed, kept = addons.remove(addon)
        text = f"{addon.title} is removed ({len(removed)} packages)."
        if kept:
            text += f" Kept, because another add-on needs them: {', '.join(kept)}."
        text += " Restart LumaCryst to finish."
        self.status.setText(text)
        self.output.setPlainText("Removed:\n" + "\n".join(removed))
        self.fill()

    def remove_all(self) -> None:
        question = QMessageBox(
            QMessageBox.Icon.Question, "Remove all add-ons",
            "Delete everything this window installed?",
            QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel, self,
        )  # fmt: skip
        question.setInformativeText(str(addons.folder().parent))
        if question.exec() != QMessageBox.StandardButton.Ok:
            return
        addons.remove_all()
        self.status.setText("The add-ons are removed. Restart LumaCryst to finish.")
        self.fill()

    def reject(self) -> None:
        self.stop()
        if self._worker is not None:
            self._worker.wait(3000)
        super().reject()
