"""Help → Examples (O10): structures to open and short walks through the app.

The examples are built rather than loaded from files, so opening one goes through the
same path as building a structure by hand: a new tab with its own undo history, which
the user can then edit, save or throw away.

A tutorial names real tools, and each step is a button that runs the tool it names.
That is deliberately not a scripted demo: the user does each step themselves, in the
real window, so what they learn is where the tool is rather than what a video looked
like.
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from lumacryst.gui import theme
from lumacryst.support import gallery


class GalleryDialog(QDialog):
    """Examples on one tab, tutorials on the other."""

    def __init__(self, main):
        super().__init__(main)
        self.main = main
        self.setWindowTitle("Examples and Tutorials")
        self.resize(760, 460)

        tabs = QTabWidget()
        tabs.addTab(self._examples_tab(), "Examples")
        tabs.addTab(self._tutorials_tab(), "Tutorials")
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addWidget(tabs)
        layout.addWidget(buttons)

    # ------------------------------------------------------------------ examples
    def _examples_tab(self) -> QWidget:
        self.examples = QListWidget()
        for group in gallery.groups():
            header = QListWidgetItem(group)
            header.setFlags(Qt.ItemFlag.NoItemFlags)
            self.examples.addItem(header)
            for example in gallery.EXAMPLES:
                if example.group != group:
                    continue
                item = QListWidgetItem(f"    {example.name}")
                item.setData(Qt.ItemDataRole.UserRole, example.key)
                self.examples.addItem(item)
        self.examples.currentItemChanged.connect(self._example_chosen)

        self.about = QLabel()
        self.about.setWordWrap(True)
        self.about.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.about.setMinimumWidth(320)
        self.open_button = QPushButton("Open")
        self.open_button.clicked.connect(self.open_selected)
        self.open_button.setEnabled(False)

        right = QVBoxLayout()
        right.addWidget(self.about, 1)
        right.addWidget(self.open_button)

        page = QWidget()
        row = QHBoxLayout(page)
        row.addWidget(self.examples, 1)
        row.addLayout(right, 1)
        return page

    def _example_chosen(self, item: QListWidgetItem | None) -> None:
        key = item.data(Qt.ItemDataRole.UserRole) if item is not None else None
        if not key:
            self.about.setText("")
            self.open_button.setEnabled(False)
            return
        example = gallery.by_key(str(key))
        teaches = "".join(f"<li>{what}</li>" for what in example.teaches)
        self.about.setText(
            f"<b>{example.name}</b><p>{example.description}</p>"
            + (f"{theme.span('Good for trying:')}<ul>{teaches}</ul>" if teaches else "")
        )
        self.open_button.setEnabled(True)

    def open_selected(self) -> None:
        item = self.examples.currentItem()
        key = item.data(Qt.ItemDataRole.UserRole) if item is not None else None
        if key:
            self.main.open_example(str(key))

    # ------------------------------------------------------------------ tutorials
    def _tutorials_tab(self) -> QWidget:
        self.tutorials = QListWidget()
        for item in gallery.TUTORIALS:
            row = QListWidgetItem(item.title)
            row.setData(Qt.ItemDataRole.UserRole, item.key)
            self.tutorials.addItem(row)
        self.tutorials.currentItemChanged.connect(self._tutorial_chosen)

        self.steps = QListWidget()
        self.steps.itemActivated.connect(self._run_step)
        self.steps.itemClicked.connect(self._run_step)
        self.tutorial_about = QLabel()
        self.tutorial_about.setWordWrap(True)
        self.start = QPushButton("Open its example")
        self.start.clicked.connect(self._start_tutorial)
        self.start.setEnabled(False)

        right = QVBoxLayout()
        right.addWidget(self.tutorial_about)
        right.addWidget(self.start)
        right.addWidget(QLabel(theme.span("Click a step to run that tool:")))
        right.addWidget(self.steps, 1)

        page = QWidget()
        row = QHBoxLayout(page)
        row.addWidget(self.tutorials, 1)
        row.addLayout(right, 2)
        return page

    def _tutorial_chosen(self, item: QListWidgetItem | None) -> None:
        self.steps.clear()
        key = item.data(Qt.ItemDataRole.UserRole) if item is not None else None
        if not key:
            self.tutorial_about.setText("")
            self.start.setEnabled(False)
            return
        walk = gallery.tutorial(str(key))
        self.tutorial_about.setText(f"<b>{walk.title}</b><p>{walk.about}</p>")
        self.start.setEnabled(True)
        self.start.setProperty("example", walk.example)
        for k, step in enumerate(walk.steps, start=1):
            row = QListWidgetItem(f"{k}. {step.text}")
            row.setData(Qt.ItemDataRole.UserRole, step.command)
            if not step.command:
                row.setToolTip("Nothing to click for this one")
            else:
                action = self.main.actions.get(step.command)
                if action is not None and not action.isEnabled():
                    row.setToolTip(f"{action.toolTip()}")
            self.steps.addItem(row)

    def _start_tutorial(self) -> None:
        key = self.start.property("example")
        if key:
            self.main.open_example(str(key))
            self._tutorial_chosen(self.tutorials.currentItem())  # tools may now be live

    def _run_step(self, item: QListWidgetItem) -> None:
        command = item.data(Qt.ItemDataRole.UserRole)
        if not command:
            return
        action = self.main.actions.get(str(command))
        if action is None:
            return
        if not action.isEnabled():
            self.main.statusBar().showMessage(action.toolTip(), 6000)
            return
        action.trigger()
