"""Load bundled SVG icons as QIcons, coloured for the light or dark theme."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from PySide6.QtCore import QByteArray, QSize, Qt
from PySide6.QtGui import QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

ICON_DIR = Path(__file__).parent / "icons" / "lucide"


SIZES = (16, 24, 32, 48, 64)


def _renderer(svg: str, color: str) -> QSvgRenderer:
    return QSvgRenderer(QByteArray(svg.replace("currentColor", color).encode()))


def _draw(renderer: QSvgRenderer, size: int) -> QPixmap:
    pm = QPixmap(QSize(size, size))
    pm.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pm)
    renderer.render(painter)
    painter.end()
    return pm


def _pixmap(svg: str, color: str, size: int) -> QPixmap:
    return _draw(_renderer(svg, color), size)


def icon(name: str | None) -> QIcon:
    """The icon in the current theme's colours (the SVGs draw with currentColor)."""
    from lumacryst.gui.theme import is_dark

    return _icon(name, is_dark())


@lru_cache(maxsize=512)
def _icon(name: str | None, dark: bool) -> QIcon:
    from lumacryst.gui.theme import DARK, LIGHT

    if not name:
        return QIcon()
    c = DARK if dark else LIGHT
    path = ICON_DIR / f"{name}.svg"
    if not path.exists():
        return QIcon()
    svg = path.read_text(encoding="utf-8")
    # The file is parsed once for each colour and the disabled picture is drawn once
    # for both states. It used to be parsed and drawn afresh for every one of twenty
    # pixmaps: 3760 of them for the ribbon, 0.4 s of every start (R43).
    ic = QIcon()
    normal, active, disabled = (_renderer(svg, colour) for colour in
                                (c.icon, c.icon_active, c.icon_disabled))  # fmt: skip
    for size in SIZES:
        ic.addPixmap(_draw(normal, size), QIcon.Mode.Normal, QIcon.State.Off)
        ic.addPixmap(_draw(active, size), QIcon.Mode.Normal, QIcon.State.On)
        grey = _draw(disabled, size)
        ic.addPixmap(grey, QIcon.Mode.Disabled, QIcon.State.Off)
        ic.addPixmap(grey, QIcon.Mode.Disabled, QIcon.State.On)
    return ic
