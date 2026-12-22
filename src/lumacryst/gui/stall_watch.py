"""Notes in the log when the window stops answering for a moment, with what it was doing.

A stutter that happens on one machine and not on another (a file on a network share,
a particular graphics card) cannot be found by guessing. So a timer on the window's
own thread ticks every 50 ms, and a small watcher thread checks that it keeps
ticking. When the ticks stop for longer than ``THRESHOLD``, the watcher writes the
window thread's Python stack to the log: the line it was on is the cause, or the
call into a library (the graphics driver, a file read) that did not come back. When
the window answers again, how long it was stuck is written too.

It costs one timer tick and one thread wake-up every 50 ms, and writes nothing while
the window keeps up. At most ``MOST`` stalls are logged in a run, and none within
``QUIET`` seconds of the last one.
"""

from __future__ import annotations

import logging
import os
import sys
import threading
import time
import traceback

from PySide6.QtCore import QObject, QTimer

log = logging.getLogger(__name__)

TICK_MS = 50
#: Seconds without a tick that count as a stall (a frame at 60 Hz is 0.017 s).
THRESHOLD = 0.25
QUIET = 10.0
MOST = 40


class StallWatch(QObject):
    def __init__(self, parent=None, threshold: float = THRESHOLD):
        super().__init__(parent)
        self.threshold = threshold
        self.main_thread = threading.get_ident()
        self.last = time.monotonic()
        self.stalls: list[tuple[float, str]] = []  # (seconds, stack), for the tests
        self._stuck_since: float | None = None
        self._last_report = -QUIET
        self._stop = threading.Event()
        self.timer = QTimer(self)
        self.timer.setInterval(TICK_MS)
        self.timer.timeout.connect(self._tick)
        self.timer.start()
        self.thread = threading.Thread(target=self._watch, name="stall watch", daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self._stop.set()
        self.timer.stop()

    def _tick(self) -> None:
        now = time.monotonic()
        stuck = self._stuck_since
        if stuck is not None:
            self._stuck_since = None
            log.warning("The window answered again after %.0f ms", (now - stuck) * 1000)
        self.last = now

    def _watch(self) -> None:
        while not self._stop.wait(TICK_MS / 1000):
            now = time.monotonic()
            late = now - self.last
            if late < self.threshold or self._stuck_since is not None:
                continue
            if len(self.stalls) >= MOST or now - self._last_report < QUIET:
                continue
            frame = sys._current_frames().get(self.main_thread)
            if frame is None:
                continue
            stack = "".join(traceback.format_stack(frame, limit=14))
            self._stuck_since = self.last
            self._last_report = now
            self.stalls.append((late, stack))
            log.warning("The window stalled (%.0f ms so far); it was in:\n%s", late * 1000,
                        stack)  # fmt: skip


def enabled() -> bool:
    """Off with LUMACRYST_STALL_WATCH=0 (the tests, where slow steps are expected)."""
    return os.environ.get("LUMACRYST_STALL_WATCH", "") != "0"
