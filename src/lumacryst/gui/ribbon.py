"""Tabbed ribbon toolbar: one tab per category, buttons in labelled groups.

Double-click a tab to collapse or expand the ribbon.
"""

from __future__ import annotations

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QAction, QFont, QFontMetrics
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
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

from lumacryst.core.i18n import tr

LARGE_ICON = QSize(28, 28)
SMALL_ICON = QSize(16, 16)
#: Small buttons stacked in one column before a new column is started.
SMALL_PER_COLUMN = 3
RIBBON_HEIGHT = 108
#: How the ribbon lays out its tools. "grid" is the default: every tool an icon tile
#: of the same size, two rows to a group, the name in the tooltip and the status
#: bar. "text" is the older layout with names beside the icons, and "icons" that
#: layout with the small buttons' names dropped; both remain a choice under View.
LABEL_MODES = ("grid", "text", "icons")
DEFAULT_LABELS = "grid"
LABEL_SETTING = "ribbon_labels"
#: The icon grid: tiles in two rows; a group with an odd number of tools leads with
#: one double-height tile, so every group is a full rectangle with no gap in it.
TILE = QSize(38, 34)
TILE_ICON = QSize(22, 22)
BIG_TILE = QSize(54, 34 * 2 + 2)
BIG_TILE_ICON = QSize(32, 32)
GRID_ROWS = 2
GRID_HEIGHT = 98
TITLE_PIXELS = 11  # group names; the style sheet uses the same number
_NO_LIMIT = 16777215  # QWIDGETSIZE_MAX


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
#RibbonGroupTitle {{ color: {c.muted}; font-size: {TITLE_PIXELS}px; background: transparent; }}
#Ribbon QToolButton {{ border: 1px solid transparent; border-radius: 5px; padding: 2px 5px;
                       color: {c.text}; background: transparent; }}
#Ribbon QToolButton[ribbonSize="small"] {{ padding: 1px 6px 1px 3px; text-align: left; }}
#Ribbon QToolButton[ribbonTile="true"] {{ padding: 0; border-radius: 7px;
                                          background: {c.tile}; }}
#Ribbon QToolButton[ribbonTile="true"]:disabled {{ background: transparent;
                                                   border: 1px dashed {c.border}; }}
#Ribbon QToolButton[ribbonTile="true"]:hover:enabled {{ background: {c.checked};
                                                        border-color: {c.accent}; }}
#Ribbon QToolButton[ribbonTile="true"]:checked {{ background: {c.checked};
                                                  border-color: {c.accent}; }}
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
    """A labelled group of tools, laid out by the ribbon's mode.

    "grid": equal icon tiles in two rows; with an odd number of tools the group's
    main tool is a double-height tile, so the group is always a full rectangle.
    "text" and "icons": large buttons side by side with their names beneath, small
    ones stacked three to a column, with or without their names.
    """

    def __init__(self, title: str, parent: QWidget | None = None):
        super().__init__(parent)
        self.buttons: list[QToolButton] = []
        self._mode = "text"
        self._holder = QWidget(self)
        self._grid = QGridLayout(self._holder)
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setSpacing(2)
        self.title = tr(title).replace("&&", "&")
        label = QLabel(self.title)
        label.setObjectName("RibbonGroupTitle")
        label.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        label.setToolTip(self.title)
        # The name never widens the group: a long one is cut by the group's edge.
        label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self._label = label
        # ...but the group is never narrower than its own name.
        # Measured in the size the style sheet draws it at (11 px): the label's own
        # font is the desktop's until the sheet is applied, and on Windows that is
        # nearly twice as wide, which made narrow groups wide enough to scroll.
        font = QFont(label.font())
        font.setPixelSize(TITLE_PIXELS)
        # Capped per character as well: where no real font is installed (a headless
        # Windows runner) every glyph measures a full em, twice its true width.
        measured = QFontMetrics(font).horizontalAdvance(self.title)
        self._title_width = min(measured, 7 * len(self.title)) + 14
        self.setMinimumWidth(self._title_width)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 2)
        layout.setSpacing(2)
        layout.addWidget(self._holder, 1, Qt.AlignmentFlag.AlignHCenter)
        layout.addWidget(label)

    def add_action(self, action: QAction, size: str = "large") -> QToolButton:
        b = QToolButton(self._holder)
        b.setDefaultAction(action)
        b.setAutoRaise(True)
        b.setProperty("ribbonSize", size)
        self.buttons.append(b)
        self._relayout()
        return b

    # ------------------------------------------------------------------ layout
    @property
    def mode(self) -> str:
        return self._mode

    def set_mode(self, mode: str) -> None:
        if mode != self._mode:
            self._mode = mode
            self._relayout()

    @property
    def compact(self) -> bool:
        """True when this group's small buttons show no names."""
        return self._mode != "text"

    def set_compact(self, compact: bool) -> None:
        """Older name for choosing between "icons" and "text"."""
        self.set_mode("icons" if compact else "text")

    def tiles(self) -> list[tuple[QToolButton, int, int, int]]:
        """Where each button sits in the icon grid: (button, row, column, rows)."""
        buttons = list(self.buttons)
        placed = []
        column = 0
        if len(buttons) % GRID_ROWS:  # odd: the main tool leads, double height
            lead = next((b for b in buttons if b.property("ribbonSize") == "large"), buttons[0])
            buttons.remove(lead)
            placed.append((lead, 0, 0, GRID_ROWS))
            column = 1
        for k, b in enumerate(buttons):
            placed.append((b, k % GRID_ROWS, column + k // GRID_ROWS, 1))
        return placed

    def _relayout(self) -> None:
        for b in self.buttons:
            self._grid.removeWidget(b)
        if self._mode == "grid":
            for b, row, column, rows in self.tiles():
                big = rows > 1
                b.setProperty("ribbonTile", "true")
                b.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
                b.setIconSize(BIG_TILE_ICON if big else TILE_ICON)
                b.setFixedSize(BIG_TILE if big else TILE)
                self._grid.addWidget(b, row, column, rows, 1)
        else:
            self._legacy_layout()
        for b in self.buttons:  # the style sheet keys on the properties just set
            b.style().unpolish(b)
            b.style().polish(b)
        # A group on a tab that is not showing gets no layout pass, and its layouts
        # keep the size they had in the previous mode unless told it is stale.
        self._grid.invalidate()
        self._holder.updateGeometry()
        # ...and never narrower than its tools either. An explicit minimum width
        # replaces the one the layout would work out, so it has to include the
        # tools: with the name's width alone, a ribbon narrower than its tab (a
        # dock open beside it) squeezed the groups until the tiles overlapped,
        # where it should scroll.
        self.setMinimumWidth(max(self._title_width, self._grid.minimumSize().width() + 8))
        if self.layout() is not None:
            self.layout().invalidate()
        self.updateGeometry()

    def _legacy_layout(self) -> None:
        """Names shown: large buttons one per column, small ones three to a column."""
        column, row = 0, 0
        for b in self.buttons:
            b.setProperty("ribbonTile", "false")
            b.setMinimumSize(0, 0)
            b.setMaximumSize(_NO_LIMIT, _NO_LIMIT)
            action = b.defaultAction()
            if b.property("ribbonSize") == "small":
                b.setIconSize(SMALL_ICON)
                b.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
                _apply_label_style(b, self._mode == "icons")
                if row >= SMALL_PER_COLUMN:
                    column, row = column + 1, 0
                self._grid.addWidget(b, row, column, 1, 1, Qt.AlignmentFlag.AlignTop)
                row += 1
            else:
                if row:  # a large button after small ones starts its own column
                    column, row = column + 1, 0
                b.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
                b.setIconSize(LARGE_ICON)
                text_w = b.fontMetrics().horizontalAdvance(action.text().replace("&&", "&"))
                b.setMinimumWidth(max(56, text_w + 18))
                b.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
                self._grid.addWidget(b, 0, column, SMALL_PER_COLUMN, 1)
                column += 1


def _apply_label_style(button: QToolButton, compact: bool) -> None:
    """Icon-only or icon-and-text, with a minimum width that fits either way."""
    if compact:
        button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        button.setMinimumWidth(SMALL_ICON.width() + 14)
        return
    button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
    text = button.defaultAction().text().replace("&&", "&") if button.defaultAction() else ""
    width = button.fontMetrics().horizontalAdvance(text)
    button.setMinimumWidth(width + SMALL_ICON.width() + 22)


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
        self._tab_groups: dict[str, list[RibbonGroup]] = {}
        self._labels = label_mode()
        self._compact = False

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
        scroll.setFixedHeight(GRID_HEIGHT if self._labels == "grid" else RIBBON_HEIGHT)
        self.pages.addWidget(scroll)
        index = self.tabs.addTab(tr(name))
        self.tabs.setTabData(index, name)  # tabs are looked up by their English name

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
            g.set_mode(self._labels)
            row.insertWidget(row.count() - 1, g)
            self._groups[key] = g
            self._tab_groups.setdefault(tab, []).append(g)
        return self._groups[key]

    def add_action(self, tab: str, group: str, action: QAction, size: str = "large") -> QToolButton:
        return self.group(tab, group).add_action(action, size)

    # --------------------------------------------------------------- labels
    @property
    def labels(self) -> str:
        """How small buttons are labelled: "text" or "icons"."""
        return self._labels

    def set_labels(self, mode: str, remember: bool = True) -> str:
        """Choose how small buttons are labelled, and remember it between sessions."""
        if mode not in LABEL_MODES:
            raise ValueError(f"unknown label mode {mode!r}")
        self._labels = mode
        if remember:
            import contextlib

            from lumacryst.core import settings

            # a read-only config directory must not break the ribbon
            with contextlib.suppress(OSError):
                settings.set(LABEL_SETTING, mode)
        self.apply_labels()
        return mode

    def apply_labels(self) -> bool:
        """Show the small buttons' text, or only their icons, as the setting says.

        The ribbon shows the text. Nothing shrinks it on its own: a tab that grew
        icons by itself as the window narrowed was worse than a wide ribbon.
        """
        compact = self._labels != "text"
        for groups in self._tab_groups.values():
            for g in groups:
                g.set_mode(self._labels)
        height = GRID_HEIGHT if self._labels == "grid" else RIBBON_HEIGHT
        for i in range(self.pages.count()):
            self.pages.widget(i).setFixedHeight(height)
        for row in self._page_layouts.values():
            row.invalidate()
        self._compact = compact
        return compact

    def compact_tabs(self) -> list[str]:
        """Which tabs are showing icons only."""
        return [t for t, gs in self._tab_groups.items() if gs and gs[0].compact]

    # --------------------------------------------------------------- state
    @property
    def collapsed(self) -> bool:
        return self._collapsed

    def set_collapsed(self, collapsed: bool) -> None:
        self._collapsed = collapsed
        self.pages.setVisible(not collapsed)
        self.collapsedChanged.emit(collapsed)

    def current_tab(self) -> str:
        return self.tabs.tabData(self.tabs.currentIndex())

    def select_tab(self, name: str) -> None:
        for i in range(self.tabs.count()):
            if self.tabs.tabData(i) == name:
                self.tabs.setCurrentIndex(i)
                return
        raise KeyError(name)

    def buttons(self) -> list[QToolButton]:
        return [b for g in self._groups.values() for b in g.buttons]

    def _on_tab(self, index: int) -> None:
        self.pages.setCurrentIndex(index)
        self.apply_labels()


def label_mode() -> str:
    """The label mode the user chose, or "auto"."""
    from lumacryst.core import settings

    value = str(settings.get(LABEL_SETTING, DEFAULT_LABELS))
    return value if value in LABEL_MODES else DEFAULT_LABELS
