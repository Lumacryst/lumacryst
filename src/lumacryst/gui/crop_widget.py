"""A picture of the view on which a crop rectangle is dragged (Export Image).

The crop is kept as fractions of the picture, (left, top, right, bottom), so the box
drawn on this small preview applies unchanged to an image saved at 4× or to a
vector drawing (:mod:`lumacryst.visual.region`).
"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QSizePolicy, QWidget

from lumacryst.visual import region


class CropPreview(QWidget):
    """Shows a picture; drag on it to choose the part to keep.

    Dragging inside an existing crop moves it; dragging elsewhere draws a new one; a
    click without a drag keeps the whole picture.
    """

    changed = Signal(tuple)

    def __init__(self, image: np.ndarray | None = None, parent=None, max_side: int = 520):
        super().__init__(parent)
        self.max_side = max_side
        self.crop: tuple[float, float, float, float] = region.FULL
        self._pixmap: QPixmap | None = None
        self._drag: tuple[str, QPointF, tuple] | None = None
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.setToolTip("Drag to choose the part of the picture to save; drag inside the "
                        "box to move it.")  # fmt: skip
        if image is not None:
            self.set_image(image)

    # ------------------------------------------------------------------ picture
    def set_image(self, image: np.ndarray) -> None:
        img = np.ascontiguousarray(np.asarray(image, np.uint8))
        h, w = img.shape[:2]
        fmt = QImage.Format.Format_RGBA8888 if img.shape[-1] == 4 else QImage.Format.Format_RGB888
        qimg = QImage(img.data, w, h, img.strides[0], fmt).copy()
        scale = min(1.0, self.max_side / max(w, h))
        self._pixmap = QPixmap.fromImage(qimg).scaled(
            max(1, int(w * scale)), max(1, int(h * scale)),
            Qt.AspectRatioMode.IgnoreAspectRatio, Qt.TransformationMode.SmoothTransformation,
        )  # fmt: skip
        self.setFixedSize(self._pixmap.size())
        self.update()

    def sizeHint(self) -> QSize:
        return self._pixmap.size() if self._pixmap is not None else QSize(320, 240)

    # ------------------------------------------------------------------ crop
    def set_crop(self, box) -> None:
        box = region.normalise_crop(box)
        if box != self.crop:
            self.crop = box
            self.update()
            self.changed.emit(box)

    def _frac(self, pos: QPointF) -> tuple[float, float]:
        w, h = max(1, self.width()), max(1, self.height())
        return (min(max(pos.x() / w, 0.0), 1.0), min(max(pos.y() / h, 0.0), 1.0))

    def _rect(self) -> QRectF:
        x0, y0, x1, y1 = self.crop
        w, h = self.width(), self.height()
        return QRectF(x0 * w, y0 * h, (x1 - x0) * w, (y1 - y0) * h)

    def mousePressEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return
        pos = event.position()
        inside = not region.is_full(self.crop) and self._rect().contains(pos)
        self._drag = ("move" if inside else "draw", pos, self.crop)

    def mouseMoveEvent(self, event) -> None:
        pos = event.position()
        if self._drag is None:
            inside = not region.is_full(self.crop) and self._rect().contains(pos)
            self.setCursor(Qt.CursorShape.SizeAllCursor if inside else Qt.CursorShape.CrossCursor)
            return
        kind, start, before = self._drag
        if kind == "draw":
            (ax, ay), (bx, by) = self._frac(start), self._frac(pos)
            self.crop = (min(ax, bx), min(ay, by), max(ax, bx), max(ay, by))
        else:
            (ax, ay), (bx, by) = self._frac(start), self._frac(pos)
            x0, y0, x1, y1 = before
            dx = min(max(bx - ax, -x0), 1.0 - x1)
            dy = min(max(by - ay, -y0), 1.0 - y1)
            self.crop = (x0 + dx, y0 + dy, x1 + dx, y1 + dy)
        self.update()

    def mouseReleaseEvent(self, event) -> None:
        if self._drag is None:
            return
        self._drag = None
        box = region.normalise_crop(self.crop)  # a stray click keeps everything
        self.crop = box
        self.update()
        self.changed.emit(box)

    # ------------------------------------------------------------------ drawing
    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        if self._pixmap is not None:
            p.drawPixmap(0, 0, self._pixmap)
        else:
            p.fillRect(self.rect(), QColor(200, 200, 200))
        if not region.is_full(self.crop) or self._drag is not None:
            rect = self._rect()
            shade = QColor(0, 0, 0, 110)
            w, h = self.width(), self.height()
            p.fillRect(QRectF(0, 0, w, rect.top()), shade)
            p.fillRect(QRectF(0, rect.bottom(), w, h - rect.bottom()), shade)
            p.fillRect(QRectF(0, rect.top(), rect.left(), rect.height()), shade)
            p.fillRect(QRectF(rect.right(), rect.top(), w - rect.right(), rect.height()), shade)
            p.setPen(QPen(QColor(255, 255, 255), 3))
            p.drawRect(rect)
            p.setPen(QPen(QColor(30, 115, 240), 1.5, Qt.PenStyle.DashLine))
            p.drawRect(rect)
        p.end()
