"""Load bundled SVG icons as QIcons with normal and disabled colours."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from PySide6.QtCore import QByteArray, QSize, Qt
from PySide6.QtGui import QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

ICON_DIR = Path(__file__).parent / "icons" / "lucide"
NORMAL_COLOR = "#2d3440"
ACTIVE_COLOR = "#1f6feb"
DISABLED_COLOR = "#b4b9c2"


def _pixmap(svg: str, color: str, size: int) -> QPixmap:
    data = QByteArray(svg.replace("currentColor", color).encode())
    renderer = QSvgRenderer(data)
    pm = QPixmap(QSize(size, size))
    pm.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pm)
    renderer.render(painter)
    painter.end()
    return pm


@lru_cache(maxsize=256)
def icon(name: str | None) -> QIcon:
    if not name:
        return QIcon()
    path = ICON_DIR / f"{name}.svg"
    if not path.exists():
        return QIcon()
    svg = path.read_text(encoding="utf-8")
    ic = QIcon()
    for size in (16, 24, 32, 48, 64):
        ic.addPixmap(_pixmap(svg, NORMAL_COLOR, size), QIcon.Mode.Normal, QIcon.State.Off)
        ic.addPixmap(_pixmap(svg, ACTIVE_COLOR, size), QIcon.Mode.Normal, QIcon.State.On)
        ic.addPixmap(_pixmap(svg, DISABLED_COLOR, size), QIcon.Mode.Disabled, QIcon.State.Off)
        ic.addPixmap(_pixmap(svg, DISABLED_COLOR, size), QIcon.Mode.Disabled, QIcon.State.On)
    return ic
