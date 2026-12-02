"""Tabbed ribbon toolbar: one tab per category, buttons in labelled groups.

Double-click a tab to collapse or expand the ribbon.
"""

from __future__ import annotations

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QStackedWidget,
    QTabBar,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

ICON_SIZE = QSize(24, 24)

_STYLE = """
#Ribbon { background: #f6f7f9; border-bottom: 1px solid #dcdfe4; }
#Ribbon QTabBar::tab { padding: 5px 14px; border: none; color: #3a4150; }
#Ribbon QTabBar::tab:selected { color: #1f6feb; border-bottom: 2px solid #1f6feb; }
#Ribbon QTabBar::tab:hover:!selected { color: #111; }
#RibbonGroupTitle { color: #7a8190; font-size: 11px; }
#Ribbon QToolButton { border: 1px solid transparent; border-radius: 6px; padding: 3px 6px;
                      color: #2d3440; }
#Ribbon QToolButton:hover:enabled { background: #e8ecf3; border-color: #d4dae4; }
#Ribbon QToolButton:checked { background: #dde8fb; border-color: #b9cff5; color: #1f6feb; }
#Ribbon QToolButton:disabled { color: #a6acb7; }
#RibbonSeparator { color: #dcdfe4; }
"""


class RibbonGroup(QWidget):
    def __init__(self, title: str, parent: QWidget | None = None):
        super().__init__(parent)
        self.buttons: list[QToolButton] = []
        self._row = QHBoxLayout()
        self._row.setSpacing(2)
        self._row.setContentsMargins(0, 0, 0, 0)
        label = QLabel(title)
        label.setObjectName("RibbonGroupTitle")
        label.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 2)
        layout.setSpacing(2)
        layout.addLayout(self._row)
        layout.addWidget(label)

    def add_action(self, action: QAction) -> QToolButton:
        b = QToolButton(self)
        b.setDefaultAction(action)
        b.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
        b.setIconSize(ICON_SIZE)
        b.setMinimumWidth(58)
        b.setAutoRaise(True)
        self._row.addWidget(b)
        self.buttons.append(b)
        return b


class Ribbon(QWidget):
    collapsedChanged = Signal(bool)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("Ribbon")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setStyleSheet(_STYLE)
        self.tabs = QTabBar(self)
        self.tabs.setDrawBase(False)
        self.tabs.setExpanding(False)
        self.pages = QStackedWidget(self)
        self.pages.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self._groups: dict[tuple[str, str], RibbonGroup] = {}
        self._collapsed = False
        self._page_layouts: dict[str, QHBoxLayout] = {}

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 2, 6, 2)
        layout.setSpacing(0)
        layout.addWidget(self.tabs)
        layout.addWidget(self.pages)

        self.tabs.currentChanged.connect(self._on_tab)
        self.tabs.tabBarDoubleClicked.connect(lambda _i: self.set_collapsed(not self.collapsed))

    # --------------------------------------------------------------- building
    def add_tab(self, name: str) -> None:
        page = QWidget()
        row = QHBoxLayout(page)
        row.setContentsMargins(0, 2, 0, 0)
        row.setSpacing(4)
        row.addStretch(1)
        self._page_layouts[name] = row
        self.pages.addWidget(page)
        self.tabs.addTab(name)

    def group(self, tab: str, title: str) -> RibbonGroup:
        key = (tab, title)
        if key not in self._groups:
            if tab not in self._page_layouts:
                self.add_tab(tab)
            row = self._page_layouts[tab]
            if row.count() > 1:  # separator before every group except the first
                sep = QFrame()
                sep.setObjectName("RibbonSeparator")
                sep.setFrameShape(QFrame.Shape.VLine)
                row.insertWidget(row.count() - 1, sep)
            g = RibbonGroup(title)
            row.insertWidget(row.count() - 1, g)
            self._groups[key] = g
        return self._groups[key]

    def add_action(self, tab: str, group: str, action: QAction) -> QToolButton:
        return self.group(tab, group).add_action(action)

    # --------------------------------------------------------------- state
    @property
    def collapsed(self) -> bool:
        return self._collapsed

    def set_collapsed(self, collapsed: bool) -> None:
        self._collapsed = collapsed
        self.pages.setVisible(not collapsed)
        self.collapsedChanged.emit(collapsed)

    def select_tab(self, name: str) -> None:
        for i in range(self.tabs.count()):
            if self.tabs.tabText(i) == name:
                self.tabs.setCurrentIndex(i)
                return
        raise KeyError(name)

    def buttons(self) -> list[QToolButton]:
        return [b for g in self._groups.values() for b in g.buttons]

    def _on_tab(self, index: int) -> None:
        self.pages.setCurrentIndex(index)
