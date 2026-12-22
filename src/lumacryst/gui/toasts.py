"""Messages that a background job has finished: a small note in the bottom-right
corner of the window, with a button that opens the result.

A relaxation, a phonon or vibration calculation, an SQS search, an MD run or a path
trace can take minutes, and the user has usually gone to do something else. The
status bar says when they end, but only for a few seconds and only if one is
looking. So a note also comes up in the corner and stays until it has been seen: it
counts down only while LumaCryst is the active window and the mouse is not on it.
When LumaCryst is behind another program, the taskbar or dock entry is flagged and,
where the system has a notification area, the system shows the message too.

Quick jobs do not get one: what ends within a few seconds while the user is looking
is said in the status bar as before (``NOTIFY_AFTER``).

The notes are small windows of their own rather than widgets drawn over the view: the
view is a native GPU surface, and a widget laid over it is not reliably drawn on top.
They never take the keyboard focus from what the user is typing in.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable

from PySide6.QtCore import QEvent, QObject, QPoint, Qt, QTimer
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSystemTrayIcon,
    QToolButton,
    QVBoxLayout,
)

from lumacryst.gui import theme

log = logging.getLogger(__name__)

#: A job that ends sooner than this (seconds) while the window is active gets no note.
NOTIFY_AFTER = 5.0
#: How long a note stays once it can be seen (seconds), and how many are kept.
SECONDS = 8.0
MOST = 4
MARGIN = 14
WIDTH = 330
TICK_MS = 250


class Toast(QFrame):
    """One note: a title, a line or two, and at most one button."""

    def __init__(self, owner: Toasts, title: str, text: str = "",
                 action: Callable[[], object] | None = None, label: str = "Show",
                 failed: bool = False):  # fmt: skip
        super().__init__(owner.main, Qt.WindowType.Tool | Qt.WindowType.FramelessWindowHint)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self.setObjectName("toast")
        self.owner, self.action = owner, action
        self.left = SECONDS
        c = theme.colours()
        edge = c.error if failed else c.accent
        self.setStyleSheet(
            f"QFrame#toast {{ background: {c.panel if c.panel else c.background}; "
            f"border: 1px solid {c.border}; border-left: 4px solid {edge}; "
            "border-radius: 6px; }"
            f"QLabel {{ color: {c.text}; background: transparent; border: none; }}"
        )
        self.setFixedWidth(WIDTH)
        heading = QLabel(f"<b>{_escape(title)}</b>")
        self.title = title
        close = QToolButton()
        close.setText("×")
        close.setAutoRaise(True)
        close.setToolTip("Dismiss")
        close.clicked.connect(self.dismiss)
        top = QHBoxLayout()
        top.addWidget(heading, 1)
        top.addWidget(close)
        col = QVBoxLayout(self)
        col.setContentsMargins(12, 8, 8, 10)
        col.setSpacing(4)
        col.addLayout(top)
        self.body = QLabel(text)
        self.body.setWordWrap(True)
        self.body.setTextFormat(Qt.TextFormat.PlainText)
        if text:
            col.addWidget(self.body)
        self.button = None
        if action is not None and label:
            self.button = QPushButton(label)
            self.button.clicked.connect(self.run)
            row = QHBoxLayout()
            row.addStretch(1)
            row.addWidget(self.button)
            col.addLayout(row)
        self.adjustSize()

    def run(self) -> None:
        """The button: bring the window forward and open the result."""
        action = self.action
        self.dismiss()
        self.owner.bring_forward()
        if action is not None:
            try:
                action()
            except Exception:  # the result may have gone (its tab closed meanwhile)
                log.warning("could not open the result of a finished job", exc_info=True)

    def dismiss(self) -> None:
        self.owner.forget(self)
        self.close()

    def tick(self, seconds: float) -> None:
        if self.underMouse():
            self.left = max(self.left, 2.0)  # read it in peace; a little time after
            return
        self.left -= seconds
        if self.left <= 0:
            self.dismiss()


class Toasts(QObject):
    """The notes of one main window, stacked in its bottom-right corner."""

    def __init__(self, main):
        super().__init__(main)
        self.main = main
        self.shown: list[Toast] = []
        self._tray: QSystemTrayIcon | None = None
        self._tray_off = QTimer(self)
        self._tray_off.setSingleShot(True)
        self._tray_off.timeout.connect(self._hide_tray)
        self._tray_action: Callable[[], object] | None = None
        self.timer = QTimer(self)
        self.timer.setInterval(TICK_MS)
        self.timer.timeout.connect(self._tick)
        main.installEventFilter(self)

    # ------------------------------------------------------------------ showing
    def show(self, title: str, text: str = "", action: Callable[[], object] | None = None,
             label: str = "Show", failed: bool = False, started: float | None = None,
             clock=time.monotonic) -> Toast | None:  # fmt: skip
        """Put up a note, unless the job was quick and the user was looking. Returns
        the note, or None when none was needed."""
        active = self.active()
        if started is not None and clock() - started < NOTIFY_AFTER and active:
            return None
        while len(self.shown) >= MOST:
            self.shown[0].dismiss()
        toast = Toast(self, title, text, action, label, failed)
        self.shown.append(toast)
        self.place()
        toast.show()
        toast.raise_()
        self.timer.start()
        if not active:
            self._from_behind(title, text, action, failed)
        return toast

    def active(self) -> bool:
        return QApplication.activeWindow() is not None and not self.main.isMinimized()

    def forget(self, toast: Toast) -> None:
        if toast in self.shown:
            self.shown.remove(toast)
        if not self.shown:
            self.timer.stop()
        self.place()

    def clear(self) -> None:
        for toast in list(self.shown):
            toast.dismiss()

    def place(self) -> None:
        """Stack the notes upwards from the bottom-right corner of the view area."""
        area = self.main.centralWidget() or self.main
        corner = area.mapToGlobal(QPoint(area.width(), area.height()))
        y = corner.y() - MARGIN
        for toast in reversed(self.shown):
            toast.adjustSize()
            y -= toast.height()
            toast.move(corner.x() - MARGIN - toast.width(), y)
            y -= 8

    def bring_forward(self) -> None:
        main = self.main
        if main.isMinimized():
            main.showNormal()
        main.raise_()
        main.activateWindow()

    def eventFilter(self, watched, event) -> bool:
        if watched is self.main and self.shown and event.type() in (
            QEvent.Type.Move, QEvent.Type.Resize, QEvent.Type.WindowStateChange
        ):  # fmt: skip
            self.place()
        return False

    def _tick(self) -> None:
        if not self.active():
            return  # it waits until the user is back
        for toast in list(self.shown):
            toast.tick(TICK_MS / 1000)

    # ------------------------------------------------------------------ the system
    def _from_behind(self, title: str, text: str, action, failed: bool) -> None:
        """LumaCryst is behind another program: flag it in the taskbar or dock, and
        let the system show the message where it can."""
        try:
            QApplication.alert(self.main, 0)
        except Exception:  # not every platform can
            log.debug("could not flag the window", exc_info=True)
        if not (QSystemTrayIcon.isSystemTrayAvailable() and QSystemTrayIcon.supportsMessages()):
            return
        try:
            if self._tray is None:
                self._tray = QSystemTrayIcon(self.main.windowIcon(), self)
                self._tray.setToolTip("LumaCryst")
                self._tray.messageClicked.connect(self._tray_clicked)
                self._tray.activated.connect(lambda _reason: self._tray_clicked())
            self._tray_action = action
            self._tray.show()
            icon = (QSystemTrayIcon.MessageIcon.Warning if failed
                    else QSystemTrayIcon.MessageIcon.Information)  # fmt: skip
            self._tray.showMessage(title, text, icon, 10000)
            self._tray_off.start(20000)  # the icon is there only while the message is
        except Exception:
            log.debug("could not show a system notification", exc_info=True)

    def _tray_clicked(self) -> None:
        action, self._tray_action = self._tray_action, None
        self.bring_forward()
        self._hide_tray()
        if action is not None:
            for toast in list(self.shown):
                if toast.action is action:
                    toast.dismiss()
            try:
                action()
            except Exception:
                log.warning("could not open the result of a finished job", exc_info=True)

    def _hide_tray(self) -> None:
        if self._tray is not None:
            self._tray.hide()


def tell(main, title: str, text: str = "", action=None, label: str = "Show",
         failed: bool = False, started: float | None = None, window=None):  # fmt: skip
    """For the windows that run their own jobs (Phonons, Vibrations, MD, Path
    Trace): a note through their main window, when there is one. ``window``: the
    job's own window, which gets no note while it is the active one."""
    if main is None or not hasattr(main, "notify"):
        return None
    try:
        return main.notify(title, text, action, label, failed, started, window=window)
    except Exception:  # a note must never break the window that finished
        log.debug("could not show a note", exc_info=True)
        return None


def forward(window) -> Callable[[], None]:
    """An action that brings ``window`` to the front."""

    def run() -> None:
        if window.isMinimized():
            window.showNormal()
        window.show()
        window.raise_()
        window.activateWindow()

    return run


def _escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
