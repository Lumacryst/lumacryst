"""The welcome page: what the window shows when no structure is open.

Instead of an empty canvas: the recent files as small pictures of how each looked
when it was last saved or closed, a few examples to open with one click, and what is
new in this version, each line with a link that runs the tool it names.

Nothing here draws a structure. The pictures of recent files are taken from the view
when a file is saved or closed (``MainWindow.keep_thumbnail``) and the examples'
pictures ship with LumaCryst, so the page costs nothing at start-up. It goes as soon
as a structure is opened and comes back when the last tab is closed. Help → Welcome
Page shows it at any time; its tick box turns it off.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QSize, Qt, QUrl
from PySide6.QtGui import QDesktopServices, QIcon, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

import lumacryst
from lumacryst.gui import iconset, theme

log = logging.getLogger(__name__)

SETTING = "welcome.enabled"
#: The examples offered, in order (keys of ``support.gallery``).
EXAMPLES = ("perovskite", "nacl", "co_pt", "cluster")
PICTURES = Path(__file__).parent / "pictures"
CARD = QSize(156, 104)
CARD_WIDTH = CARD.width() + 24
#: Cards in a row: the four most recent files, and four examples (owner, 21 Dec).
ROW = 4
GAP = 12


@dataclass(frozen=True)
class News:
    """One line of What's New, and the tool it is about (a command id), if any."""

    text: str
    command: str = ""
    link: str = "Try it"


WHATS_NEW: tuple[News, ...] = (
    News(
        "Colour rules: colour atoms by an expression, as in OVITO, kept with the project "
        "and named in the legend",
        "view.color_property",
        "Colour",
    ),
    News(
        "Identify fcc planar faults: twin boundaries, intrinsic and extrinsic stacking "
        "faults, with their areas",
        "analyze.structure_id",
    ),
    News(
        "Grain boundaries: every Σ and plane of a cubic crystal, Σ9 (221) and Σ11 (113) "
        "included, and a new choice in a fifth of a second",
        "build.grain_boundary",
    ),
    News(
        "Polycrystals and nanocrystals build about seven times faster, in the "
        "background, with progress",
        "build.polycrystal",
    ),
    News("Interpolate a path through a middle point, such as a guessed saddle point", "elec.neb"),
    News(
        "Machine-learned potentials: training sets, MACE and NEP training, fine-tuning "
        "and parity plots",
        "dyn.ml_set",
        "Training Set",
    ),
    News(
        "Quantum ESPRESSO inputs, constant-potential electrochemistry and radiation damage",
        "elec.qe_inputs",
        "QE Inputs",
    ),
    News(
        "Showcase: left alone, the structure turns and its features are named",
        "render.showcase_now",
        "Showcase now",
    ),
    News(
        "Copy Picture (Ctrl+Shift+C), smooth camera moves, atom details on hover and a "
        "note when a long job ends",
        "file.copy_image",
        "Copy Picture",
    ),
)


def enabled() -> bool:
    from lumacryst.core import settings

    return bool(settings.get(SETTING, True))


def set_enabled(on: bool) -> None:
    from lumacryst.core import settings

    settings.set(SETTING, bool(on))


def example_picture(key: str) -> Path | None:
    found = PICTURES / f"{key}.png"
    return found if found.is_file() else None


class Card(QToolButton):
    """A picture with a name under it."""

    def __init__(self, title: str, detail: str, picture: Path | None, fallback: str,
                 parent=None):  # fmt: skip
        super().__init__(parent)
        self.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
        self.setIconSize(CARD)
        self.setFixedWidth(CARD_WIDTH)
        self.setAutoRaise(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        icon = QIcon()
        if picture is not None:
            pixmap = QPixmap(str(picture))
            if not pixmap.isNull():
                icon = QIcon(pixmap.scaled(CARD, Qt.AspectRatioMode.KeepAspectRatio,
                                           Qt.TransformationMode.SmoothTransformation))  # fmt: skip
        if icon.isNull():
            icon = QIcon(_placeholder(fallback, self.devicePixelRatioF()))
        self.setIcon(icon)
        metrics = self.fontMetrics()
        width = CARD_WIDTH - 12
        lines = [metrics.elidedText(title, Qt.TextElideMode.ElideMiddle, width)]
        if detail:
            lines.append(metrics.elidedText(detail, Qt.TextElideMode.ElideLeft, width))
        self.setText("\n".join(lines))


class WelcomePage(QScrollArea):
    """Recent files, examples, what is new."""

    def __init__(self, main):
        super().__init__(main)
        self.main = main
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.recent_cards: list[Card] = []
        self.example_cards: list[Card] = []
        self._columns = 0

        # the page is as wide as a row of cards and sits in the middle of the window,
        # across and, when there is room, down
        inner = QWidget()
        down = QVBoxLayout(inner)
        down.addStretch(1)
        across = QHBoxLayout()
        across.addStretch(1)
        self.body = QWidget()
        self.body.setFixedWidth(ROW * CARD_WIDTH + (ROW - 1) * GAP + 48)
        self.body.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred)
        across.addWidget(self.body)
        across.addStretch(1)
        down.addLayout(across)
        down.addStretch(1)
        col = QVBoxLayout(self.body)
        col.setContentsMargins(24, 24, 24, 24)
        col.setSpacing(14)

        # --- heading
        head = QHBoxLayout()
        logo = QLabel()
        logo.setPixmap(QPixmap(str(Path(__file__).parent / "icons" / "lumacryst-64.png")))
        head.addWidget(logo)
        title = QLabel(
            f"<span style='font-size:20pt; font-weight:600'>LumaCryst</span>"
            f"&nbsp;&nbsp;{theme.span(lumacryst.__version__)}<br>"
            f"{theme.span('Build, view and analyse crystal structures')}"
        )
        head.addWidget(title, 1)
        self.back = QPushButton("Back to the Structure")
        self.back.clicked.connect(self.main.hide_welcome)
        head.addWidget(self.back, 0, Qt.AlignmentFlag.AlignTop)
        col.addLayout(head)

        buttons = QHBoxLayout()
        starts = (
            ("file.open", "Open a File…"),
            ("build.bulk", "Bulk Crystal…"),
            ("help.palette", "Find a Tool…"),
            ("help.guide", "User Guide"),
        )
        for cid, text in starts:
            button = QPushButton(text)
            action = main.actions.get(cid)
            if action is not None:
                button.setIcon(action.icon())
                shortcut = action.shortcut().toString()
                if shortcut:
                    button.setToolTip(shortcut)
            button.clicked.connect(lambda _=False, c=cid: self.run(c))
            buttons.addWidget(button)
        buttons.addStretch(1)
        col.addLayout(buttons)
        hint = QLabel(theme.span("Or drop a structure file anywhere on this window."))
        col.addWidget(hint)

        # --- recent files
        row = QHBoxLayout()
        row.addWidget(_heading("Recent Files"))
        row.addStretch(1)
        self.clear_button = QPushButton("Clear List")
        self.clear_button.setFlat(True)
        self.clear_button.clicked.connect(self.clear_recent)
        row.addWidget(self.clear_button)
        col.addLayout(row)
        self.recent_grid = QGridLayout()
        self.recent_grid.setHorizontalSpacing(GAP)
        self.recent_grid.setVerticalSpacing(8)
        col.addLayout(self.recent_grid)
        self.no_recent = QLabel(theme.span("Files you open appear here, with a picture of "
                                           "how you left them."))  # fmt: skip
        col.addWidget(self.no_recent)

        # --- examples
        row = QHBoxLayout()
        row.addWidget(_heading("Examples"))
        row.addStretch(1)
        more = QPushButton("More Examples and Tutorials…")
        more.setFlat(True)
        more.clicked.connect(lambda: self.run("help.tutorials"))
        row.addWidget(more)
        col.addLayout(row)
        self.example_grid = QGridLayout()
        self.example_grid.setHorizontalSpacing(GAP)
        self.example_grid.setVerticalSpacing(8)
        col.addLayout(self.example_grid)
        self._make_examples()

        # --- what is new
        col.addWidget(_heading("What's New"))
        self.news = QLabel(self._news_html())
        self.news.setWordWrap(True)
        self.news.setTextFormat(Qt.TextFormat.RichText)
        self.news.linkActivated.connect(self._link)
        col.addWidget(self.news)

        self.show_box = QCheckBox("Show this page when no structure is open")
        self.show_box.setChecked(enabled())
        self.show_box.toggled.connect(self._toggled)
        col.addWidget(self.show_box)
        self.setWidget(inner)

    # ------------------------------------------------------------------ content
    def refresh(self) -> None:
        """Read the recent files again (on every showing: the list changes)."""
        from lumacryst.core import recent

        for card in self.recent_cards:
            self.recent_grid.removeWidget(card)
            card.deleteLater()
        self.recent_cards = []
        recent.prune()  # a file deleted or moved since is forgotten
        for item in recent.entries(limit=ROW):
            folder = item.path.parent.name
            detail = folder if item.exists else "not found"
            card = Card(item.path.name, detail, recent.thumbnail(item.path), "file-code")
            card.setToolTip(str(item.path))
            card.setEnabled(item.exists)
            card.clicked.connect(lambda _=False, p=item.path: self.open_recent(p))
            card.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
            card.customContextMenuRequested.connect(
                lambda pos, c=card, p=item.path: self._card_menu(c, p, pos)
            )
            self.recent_cards.append(card)
        self.no_recent.setVisible(not self.recent_cards)
        self.clear_button.setVisible(bool(self.recent_cards))
        self.back.setVisible(self.main.document is not None)
        self.news.setText(self._news_html())  # the link colour follows the theme
        self.show_box.blockSignals(True)
        self.show_box.setChecked(enabled())
        self.show_box.blockSignals(False)
        self._columns = 0  # lay both grids out again
        self._lay_out()

    def _make_examples(self) -> None:
        from lumacryst.support import gallery

        for key in EXAMPLES:
            try:
                example = gallery.by_key(key)
            except (KeyError, LookupError):
                continue
            card = Card(example.name, example.group, example_picture(key), "atom")
            card.setToolTip(example.description)
            card.clicked.connect(lambda _=False, k=key: self.main.open_example(k))
            self.example_cards.append(card)

    def _news_html(self) -> str:
        c = theme.colours()
        items = []
        for news in WHATS_NEW:
            link = ""
            if news.command and news.command in getattr(self.main, "actions", {}):
                link = (f" <a href='cmd:{news.command}' style='color:{c.accent}'>"
                        f"{news.link}</a>")  # fmt: skip
            items.append(f"<li style='margin-bottom:3px'>{news.text}.{link}</li>")
        notes = f"<a href='notes' style='color:{c.accent}'>Release notes on GitHub</a>"
        return f"<ul style='margin-left:-20px'>{''.join(items)}</ul>{notes}"

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._lay_out()

    def _lay_out(self) -> None:
        columns = ROW
        if columns == self._columns:
            return
        self._columns = columns
        for grid, cards in ((self.recent_grid, self.recent_cards),
                            (self.example_grid, self.example_cards)):  # fmt: skip
            for card in cards:
                grid.removeWidget(card)
            for k, card in enumerate(cards):
                grid.addWidget(card, k // columns, k % columns, Qt.AlignmentFlag.AlignLeft)
            grid.setColumnStretch(columns, 1)

    # ------------------------------------------------------------------ doing
    def run(self, command: str) -> None:
        action = self.main.actions.get(command)
        if action is None:
            return
        if not action.isEnabled():
            self.main.statusBar().showMessage(
                f"{action.text().replace('&', '')}: open a structure first", 6000
            )
            return
        action.trigger()

    def open_recent(self, path: Path) -> None:
        self.main._open_recent(path)

    def clear_recent(self) -> None:
        self.main._clear_recent()
        self.refresh()

    def _card_menu(self, card: Card, path: Path, pos) -> None:
        from lumacryst.core import recent

        menu = QMenu(self)
        menu.addAction("Open", lambda: self.open_recent(path))
        menu.addAction("Remove from List", lambda: (recent.forget(path),
                                                    self.main._fill_recent_menu(),
                                                    self.refresh()))  # fmt: skip
        menu.popup(card.mapToGlobal(pos))

    def _link(self, href: str) -> None:
        if href.startswith("cmd:"):
            self.run(href[4:])
        elif href == "notes":
            from lumacryst.support.updates import RELEASES_PAGE

            QDesktopServices.openUrl(QUrl(RELEASES_PAGE))  # the user clicked it

    def _toggled(self, on: bool) -> None:
        set_enabled(on)
        if not on:
            self.main.statusBar().showMessage(
                "The welcome page is off; Help → Welcome Page shows it again", 8000
            )
            self.main.hide_welcome()


def _placeholder(name: str, ratio: float = 1.0) -> QPixmap:
    """A card-sized panel with a small icon in the middle, for a file with no picture
    yet (it gets one when it is next saved or closed)."""
    from PySide6.QtCore import QRect
    from PySide6.QtGui import QColor, QPainter

    pixmap = QPixmap(round(CARD.width() * ratio), round(CARD.height() * ratio))
    pixmap.setDevicePixelRatio(ratio)
    c = theme.colours()
    pixmap.fill(QColor(c.panel or c.background))
    painter = QPainter(pixmap)
    side = 40
    box = QRect((CARD.width() - side) // 2, (CARD.height() - side) // 2, side, side)
    iconset.icon(name).paint(painter, box)
    painter.end()
    return pixmap


def _heading(text: str) -> QLabel:
    label = QLabel(f"<span style='font-size:13pt; font-weight:600'>{text}</span>")
    return label
