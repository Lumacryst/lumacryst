"""Load bundled SVG icons as QIcons, coloured for the light or dark theme."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from PySide6.QtCore import QByteArray, QSize, Qt
from PySide6.QtGui import QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

ICON_DIR = Path(__file__).parent / "icons" / "lucide"


def _pixmap(svg: str, color: str, size: int) -> QPixmap:
    data = QByteArray(svg.replace("currentColor", color).encode())
    renderer = QSvgRenderer(data)
    pm = QPixmap(QSize(size, size))
    pm.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pm)
    renderer.render(painter)
    painter.end()
    return pm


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
    ic = QIcon()
    for size in (16, 24, 32, 48, 64):
        ic.addPixmap(_pixmap(svg, c.icon, size), QIcon.Mode.Normal, QIcon.State.Off)
        ic.addPixmap(_pixmap(svg, c.icon_active, size), QIcon.Mode.Normal, QIcon.State.On)
        ic.addPixmap(_pixmap(svg, c.icon_disabled, size), QIcon.Mode.Disabled, QIcon.State.Off)
        ic.addPixmap(_pixmap(svg, c.icon_disabled, size), QIcon.Mode.Disabled, QIcon.State.On)
    return ic
