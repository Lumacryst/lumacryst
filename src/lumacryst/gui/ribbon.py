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
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QTabBar,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

LARGE_ICON = QSize(28, 28)
SMALL_ICON = QSize(16, 16)
SMALL_PER_COLUMN = 3
RIBBON_HEIGHT = 108


def style_sheet(c=None) -> str:
    """The ribbon's style sheet in the light or dark theme colours."""
    from lumacryst.gui.theme import colours

    c = c or colours()
    return f"""
#Ribbon {{ background: {c.background}; border-bottom: 1px solid {c.border}; }}
#Ribbon QScrollArea, #Ribbon QScrollArea > QWidget > QWidget, #RibbonPage {{
    border: none; background: transparent; }}
#Ribbon QTabBar::tab {{ padding: 5px 14px; border: none; color: {c.text};
                        background: transparent; }}
#Ribbon QTabBar::tab:selected {{ color: {c.accent}; border-bottom: 2px solid {c.accent}; }}
#Ribbon QTabBar::tab:hover:!selected {{ color: {c.accent}; }}
#RibbonGroupTitle {{ color: {c.muted}; font-size: 11px; background: transparent; }}
#Ribbon QToolButton {{ border: 1px solid transparent; border-radius: 5px; padding: 2px 5px;
                       color: {c.text}; background: transparent; }}
#Ribbon QToolButton[ribbonSize="small"] {{ padding: 1px 6px 1px 3px; text-align: left; }}
#Ribbon QScrollBar:horizontal {{ height: 7px; background: transparent; }}
#Ribbon QScrollBar::handle:horizontal {{ background: {c.scrollbar}; border-radius: 3px;
                                         min-width: 30px; }}
#Ribbon QScrollBar::add-line, #Ribbon QScrollBar::sub-line {{ width: 0; }}
#Ribbon QToolButton:hover:enabled {{ background: {c.hover}; border-color: {c.border}; }}
#Ribbon QToolButton:checked {{ background: {c.checked}; border-color: {c.accent};
                               color: {c.accent}; }}
#Ribbon QToolButton:disabled {{ color: {c.disabled}; }}
#RibbonSeparator {{ color: {c.border}; }}
"""


class RibbonGroup(QWidget):
    """A labelled group: large buttons side by side, small ones stacked in columns."""

    def __init__(self, title: str, parent: QWidget | None = None):
        super().__init__(parent)
        self.buttons: list[QToolButton] = []
        self._row = QHBoxLayout()
        self._row.setSpacing(2)
        self._row.setContentsMargins(0, 0, 0, 0)
        self._column: QVBoxLayout | None = None
        self._column_count = 0
        label = QLabel(title.replace("&&", "&"))
        label.setObjectName("RibbonGroupTitle")
        label.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 2)
        layout.setSpacing(2)
        layout.addLayout(self._row, 1)
        layout.addWidget(label)

    def add_action(self, action: QAction, size: str = "large") -> QToolButton:
        b = QToolButton(self)
        b.setDefaultAction(action)
        b.setAutoRaise(True)
        b.setProperty("ribbonSize", size)
        if size == "small":
            b.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
            b.setIconSize(SMALL_ICON)
            b.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            text_w = b.fontMetrics().horizontalAdvance(action.text().replace("&&", "&"))
            b.setMinimumWidth(text_w + SMALL_ICON.width() + 22)
            if self._column is None or self._column_count >= SMALL_PER_COLUMN:
                holder = QWidget(self)
                self._column = QVBoxLayout(holder)
                self._column.setContentsMargins(0, 0, 0, 0)
                self._column.setSpacing(0)
                self._column.addStretch(1)
                self._column_count = 0
                self._row.addWidget(holder)
            self._column.insertWidget(self._column_count, b)
            self._column_count += 1
        else:
            b.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
            b.setIconSize(LARGE_ICON)
            text_w = b.fontMetrics().horizontalAdvance(action.text().replace("&&", "&"))
            b.setMinimumWidth(max(56, text_w + 18))
            b.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
            self._row.addWidget(b)
            self._column = None  # small buttons after a large one start a new column
        self.buttons.append(b)
        return b


class Ribbon(QWidget):
    collapsedChanged = Signal(bool)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("Ribbon")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.apply_theme()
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
    def apply_theme(self) -> None:
        """Re-colour for the current (light or dark) palette."""
        self.setStyleSheet(style_sheet())

    def add_tab(self, name: str) -> None:
        page = QWidget()
        page.setObjectName("RibbonPage")
        row = QHBoxLayout(page)
        row.setContentsMargins(0, 2, 0, 0)
        row.setSpacing(4)
        row.addStretch(1)
        self._page_layouts[name] = row
        scroll = QScrollArea()
        scroll.setWidget(page)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setFixedHeight(RIBBON_HEIGHT)
        self.pages.addWidget(scroll)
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

    def add_action(self, tab: str, group: str, action: QAction, size: str = "large") -> QToolButton:
        return self.group(tab, group).add_action(action, size)

    # --------------------------------------------------------------- state
    @property
    def collapsed(self) -> bool:
        return self._collapsed

    def set_collapsed(self, collapsed: bool) -> None:
        self._collapsed = collapsed
        self.pages.setVisible(not collapsed)
        self.collapsedChanged.emit(collapsed)

    def current_tab(self) -> str:
        return self.tabs.tabText(self.tabs.currentIndex())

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
