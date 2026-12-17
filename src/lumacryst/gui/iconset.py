"""Load bundled SVG icons as QIcons, coloured for the light or dark theme."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from PySide6.QtCore import QByteArray, QSize, Qt
from PySide6.QtGui import QIcon, QIconEngine, QPainter, QPixmap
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


class _SvgEngine(QIconEngine):
    """Draws an icon at the size and in the mode asked for, when it is first asked for
    (R43): building the ribbon used to draw every icon at five sizes in three colours
    up front, about 0.35 s of every start, for pictures most of which are never shown."""

    def __init__(self, renderers: dict[str, QSvgRenderer]):
        super().__init__()
        self._renderers = renderers
        self._cache: dict[tuple, QPixmap] = {}

    def _which(self, mode, state) -> str:
        if mode == QIcon.Mode.Disabled:
            return "disabled"
        return "active" if state == QIcon.State.On else "normal"

    def pixmap(self, size, mode, state):
        side = max(1, min(size.width(), size.height()))
        key = (self._which(mode, state), side)
        pm = self._cache.get(key)
        if pm is None:
            pm = self._cache[key] = _draw(self._renderers[key[0]], side)
        return pm

    def paint(self, painter, rect, mode, state) -> None:
        painter.drawPixmap(rect, self.pixmap(rect.size(), mode, state))

    def availableSizes(self, mode=QIcon.Mode.Normal, state=QIcon.State.Off):
        return [QSize(s, s) for s in SIZES]

    def clone(self):
        return _SvgEngine(self._renderers)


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
    renderers = {"normal": _renderer(svg, c.icon), "active": _renderer(svg, c.icon_active),
                 "disabled": _renderer(svg, c.icon_disabled)}  # fmt: skip
    return QIcon(_SvgEngine(renderers))
