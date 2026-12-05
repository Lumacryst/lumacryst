"""Help → Plugins (O04): what loaded, what did not, and why.

The most useful thing a plugin manager can do is explain a plugin that is *not*
working. A plugin that fails to import, asks for an API version this build does not
have, or raises while registering is listed here with the reason, so the answer to
"my colleague's script isn't showing up" is on screen rather than in a log file.

Switching one off takes effect at the next start. Nothing here tries to unload a
plugin: once a module has registered a step and a reader, taking them away again
cannot be done honestly — a project might already hold that step — so the choice is
remembered and applied when the app is next opened, and the dialog says so.
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from lumacryst.core import plugins
from lumacryst.gui import theme

COLUMNS = ("On", "Plugin", "Version", "Adds", "Where it came from", "Status")


class PluginDialog(QDialog):
    """A table of the plugins this session knows about."""

    def __init__(self, main):
        super().__init__(main)
        self.main = main
        self.setWindowTitle("Plugins")
        self.resize(820, 380)
        self._filling = False

        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        self.table.itemChanged.connect(self._toggled)

        self.note = QLabel()
        self.note.setWordWrap(True)
        self.note.setOpenExternalLinks(False)

        self.folder = QPushButton("Open Plugin Folder")
        self.folder.clicked.connect(self.open_folder)
        self.rescan = QPushButton("Look Again")
        self.rescan.clicked.connect(self.look_again)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)

        row = QHBoxLayout()
        row.addWidget(self.folder)
        row.addWidget(self.rescan)
        row.addStretch(1)
        row.addWidget(buttons)

        layout = QVBoxLayout(self)
        layout.addWidget(self.table)
        layout.addWidget(self.note)
        layout.addLayout(row)
        self.refresh()

    # ------------------------------------------------------------------ filling in
    def refresh(self) -> None:
        found = plugins.loaded()
        self._filling = True
        try:
            self.table.setRowCount(len(found))
            for row, plugin in enumerate(found):
                check = QTableWidgetItem()
                check.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled)
                check.setCheckState(
                    Qt.CheckState.Checked if plugin.enabled else Qt.CheckState.Unchecked
                )
                check.setData(Qt.ItemDataRole.UserRole, plugin.name)
                self.table.setItem(row, 0, check)
                adds = ", ".join(
                    f"{len(names)} {point}{'s' if len(names) != 1 else ''}"
                    for point, names in sorted(plugin.added.items())
                )
                status = "loaded" if plugin.ok else (plugin.problem or "switched off")
                for column, text in enumerate(
                    (plugin.name, plugin.version, adds or "—", plugin.source, status), start=1
                ):
                    item = QTableWidgetItem(str(text))
                    if column == 5 and plugin.problem:
                        item.setToolTip(plugin.problem)
                    self.table.setItem(row, column, item)
        finally:
            self._filling = False
        self._say()

    def _say(self) -> None:
        found = plugins.loaded()
        bad = plugins.problems()
        if not found:
            self.note.setText(theme.span(
                f"No plugins. A single .py file in {plugins.plugin_dir()} is enough — "
                "see the plugin section of the documentation for what one looks like."
            ))  # fmt: skip
            return
        text = f"{sum(1 for p in found if p.ok)} of {len(found)} loaded."
        if bad:
            text += f" {len(bad)} did not load; the reason is in the Status column."
        text += " Switching one on or off takes effect the next time LumaCryst starts."
        self.note.setText(theme.span(text))

    # ------------------------------------------------------------------ the actions
    def _toggled(self, item: QTableWidgetItem) -> None:
        if self._filling or item.column() != 0:
            return
        name = item.data(Qt.ItemDataRole.UserRole)
        if not name:
            return
        plugins.set_enabled(str(name), item.checkState() == Qt.CheckState.Checked)
        self._say()

    def open_folder(self) -> None:
        """Show the plugin folder in the file manager, creating it if need be."""
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices

        folder = plugins.plugin_dir()
        try:
            folder.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            self.note.setText(theme.span(f"Could not make {folder}: {error}", "error"))
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    def look_again(self) -> None:
        """Load anything new in the folder, without restarting.

        A plugin added while the app is running can be loaded straight away; one that
        was *changed* cannot be reloaded honestly, since its old classes are already
        registered, so it is left alone and the dialog says what happened.
        """
        before = {p.source for p in plugins.loaded()}
        plugins.load_all()
        new = [p for p in plugins.loaded() if p.source not in before]
        if new:
            self.refresh()
            names = ", ".join(p.name for p in new)
            self.note.setText(theme.span(f"Loaded: {names}."))
        else:
            self.note.setText(theme.span(
                "Nothing new. A plugin that was edited needs a restart: its classes "
                "are already registered and cannot be replaced while the app runs."
            ))  # fmt: skip
