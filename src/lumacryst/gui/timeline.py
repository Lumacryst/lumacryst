"""The timeline under the view: slider, play and pause, speed, loop (M01).

Its own module so that opening the window does not import Matplotlib, which the
analysis windows of ``md_windows`` need and the timeline does not."""

from __future__ import annotations

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QSlider,
    QSpinBox,
    QToolButton,
    QWidget,
)

from lumacryst.gui import iconset


class Timeline(QWidget):
    """Frame slider with play/pause, shown under the view for trajectories."""

    frame_changed = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.play_button = QToolButton()
        self.play_button.setIcon(iconset.icon("play"))
        self.play_button.setCheckable(True)
        self.play_button.setToolTip("Play / pause")
        self.play_button.toggled.connect(self.set_playing)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.valueChanged.connect(self._moved)
        self.spin = QSpinBox()
        self.spin.valueChanged.connect(self._moved)
        self.total = QLabel()
        self.fps = QSpinBox()
        self.fps.setRange(1, 60)
        self.fps.setValue(10)
        self.fps.setSuffix(" fps")
        self.fps.valueChanged.connect(lambda v: self.timer.setInterval(int(1000 / v)))
        self.step = QSpinBox()
        self.step.setRange(1, 10000)
        self.step.setPrefix("every ")
        self.loop = QToolButton()
        self.loop.setText("Loop")
        self.loop.setCheckable(True)
        self.loop.setChecked(True)
        self.bounce = QToolButton()
        self.bounce.setText("Back && forth")
        self.bounce.setCheckable(True)
        self.bounce.setToolTip(
            "Play to the last frame and then backwards to the first, instead of "
            "jumping back to the start. Right for a reaction path."
        )
        self._direction = 1
        self.timer = QTimer(self)
        self.timer.setInterval(100)
        self.timer.timeout.connect(self.advance)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(6, 2, 6, 2)
        for w in (self.play_button, self.slider, self.spin, self.total, self.step, self.fps,
                  self.loop, self.bounce):  # fmt: skip
            lay.addWidget(w, 1 if w is self.slider else 0)

    def set_range(self, n_frames: int, frame: int = 0) -> None:
        for w in (self.slider, self.spin):
            w.blockSignals(True)
            w.setRange(0, max(0, n_frames - 1))
            w.setValue(frame)
            w.blockSignals(False)
        self.total.setText(f"/ {n_frames - 1}")
        self.setVisible(n_frames > 1)
        if n_frames <= 1:
            self.set_playing(False)

    @property
    def frame(self) -> int:
        return self.slider.value()

    def set_frame(self, k: int) -> None:
        self.slider.setValue(k)

    def _moved(self, k: int) -> None:
        for w in (self.slider, self.spin):
            if w.value() != k:
                w.blockSignals(True)
                w.setValue(k)
                w.blockSignals(False)
        self.frame_changed.emit(k)

    def set_playing(self, on: bool) -> None:
        if self.play_button.isChecked() != on:
            self.play_button.setChecked(on)
            return
        self.play_button.setIcon(iconset.icon("pause" if on else "play"))
        if on:
            self.timer.start()
        else:
            self.timer.stop()

    def advance(self) -> bool:
        """Next frame; at the end loop or stop. Returns False when it stopped."""
        last = self.slider.maximum()
        if self.bounce.isChecked() and last > 0:
            k = self.frame + self._direction * self.step.value()
            if k >= last or k <= 0:  # turn round at either end, landing on it
                k = min(max(k, 0), last)
                if k == 0 and self._direction < 0 and not self.loop.isChecked():
                    self._direction = 1
                    self.set_frame(0)
                    self.set_playing(False)  # one trip there and back
                    return False
                self._direction = -1 if k == last else 1
            self.set_frame(k)
            return True
        self._direction = 1
        k = self.frame + self.step.value()
        if k > last:
            if not self.loop.isChecked():
                self.set_playing(False)
                return False
            k = 0
        self.set_frame(k)
        return True
