"""Smooth camera moves: Along a/b/c, [uvw], (hkl), Reset View and centring on an atom
glide to the new view in about a third of a second instead of jumping to it.

The camera turns about the point it looks at, not along a straight line between two
positions: halfway between a view along a and one along c, a straight line would pass
through the structure. So each frame is put together from the point looked at, the
direction (a quaternion, turned the short way round) and the size of the view, each
eased from where the move started to where it ends; the camera's position follows
from those exactly as pygfx's own controllers work it out.

Nothing is drawn that would not be drawn anyway: a frame is asked for only while a
move is under way, and a move ends in the exact state the jump would have given, so
a project saved straight after a move stores the same camera either way. Pressing a
mouse button or turning the wheel during a move stops it where it is, so the drag or
the zoom carries on from the view on the screen; a key, a change of tab or a save
first finishes it.
View → Smooth Camera Moves turns the gliding off.
"""

from __future__ import annotations

import math
import os
import time

import numpy as np
from PySide6.QtCore import QObject, QTimer

#: How long a move takes, in seconds, and how often it is drawn.
SECONDS = 0.32
FRAME_MS = 15
SETTING = "view.smooth_camera"
#: Moves smaller than this are not animated (a second press of Along a).
_SMALL = 1e-4


def enabled() -> bool:
    """On unless View → Smooth Camera Moves was turned off (or the tests turn it off
    with ``LUMACRYST_GLIDE=0``, so that a view command lands at once)."""
    if os.environ.get("LUMACRYST_GLIDE", "") == "0":
        return False
    from lumacryst.core import settings

    return bool(settings.get(SETTING, True))


def set_enabled(on: bool) -> None:
    from lumacryst.core import settings

    settings.set(SETTING, bool(on))


# ------------------------------------------------------------------------ the maths
def ease(t: float) -> float:
    """Slow in, slow out (a smoothstep of the cubic kind)."""
    t = min(max(t, 0.0), 1.0)
    return t * t * (3.0 - 2.0 * t)


def distance_factor(fov: float) -> float:
    """How far the camera stands from the point it looks at, per unit of view size:
    the same as pygfx's controllers use, so a glide ends where they would begin."""
    if fov > 0:
        return max(0.5 / math.tan(0.5 * math.radians(min(fov, 179.0))), 0.0)
    return 0.0


def rotate(q: np.ndarray, v) -> np.ndarray:
    """The vector ``v`` turned by the quaternion ``q`` (x, y, z, w)."""
    x, y, z, w = np.asarray(q, float) / (np.linalg.norm(q) or 1.0)
    u = np.array([x, y, z])
    v = np.asarray(v, float)
    return v + 2.0 * np.cross(u, np.cross(u, v) + w * v)


def slerp(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    """Turn from quaternion ``a`` to ``b`` the short way round."""
    a = np.asarray(a, float) / (np.linalg.norm(a) or 1.0)
    b = np.asarray(b, float) / (np.linalg.norm(b) or 1.0)
    dot = float(a @ b)
    if dot < 0.0:  # q and -q are the same turn: take the nearer one
        b, dot = -b, -dot
    if dot > 0.9995:
        q = a + t * (b - a)
        return q / np.linalg.norm(q)
    theta = math.acos(min(dot, 1.0))
    s = math.sin(theta)
    return (math.sin((1 - t) * theta) * a + math.sin(t * theta) * b) / s


def _extent(state: dict) -> float:
    return 0.5 * (float(state["width"]) + float(state["height"]))


def pivot(state: dict) -> np.ndarray:
    """The point a camera state looks at (what an orbit turns about)."""
    d = distance_factor(float(state.get("fov", 0.0))) * _extent(state)
    return np.asarray(state["position"], float) + rotate(state["rotation"], (0.0, 0.0, -d))


def between(start: dict, end: dict, t: float) -> dict:
    """The camera state a fraction ``t`` (already eased) of the way from ``start`` to
    ``end``. Both must have the same projection (field of view)."""
    out = dict(end)
    q = slerp(start["rotation"], end["rotation"], t)
    centre = (1 - t) * pivot(start) + t * pivot(end)
    width = (1 - t) * float(start["width"]) + t * float(end["width"])
    height = (1 - t) * float(start["height"]) + t * float(end["height"])
    zoom = (1 - t) * float(start.get("zoom", 1.0)) + t * float(end.get("zoom", 1.0))
    d = distance_factor(float(end.get("fov", 0.0))) * 0.5 * (width + height)
    out.update(rotation=q, width=width, height=height, zoom=zoom,
               position=centre + rotate(q, (0.0, 0.0, d)))  # fmt: skip
    return out


def same_view(a: dict, b: dict) -> bool:
    qa, qb = np.asarray(a["rotation"], float), np.asarray(b["rotation"], float)
    turn = 1.0 - abs(float(qa @ qb)) / ((np.linalg.norm(qa) * np.linalg.norm(qb)) or 1.0)
    size = max(_extent(a), _extent(b), 1e-9)
    moved = float(np.linalg.norm(pivot(a) - pivot(b))) / size
    resized = abs(_extent(a) - _extent(b)) / size
    return turn < _SMALL and moved < _SMALL and resized < _SMALL


def _copy(state: dict) -> dict:
    return {k: (np.array(v, float) if isinstance(v, (np.ndarray, list, tuple))
                and k in ("position", "rotation", "scale", "reference_up") else v)
            for k, v in dict(state).items()}  # fmt: skip


# ------------------------------------------------------------------------ the mover
class Glide(QObject):
    """Moves one camera at a time, smoothly, to where a view command puts it."""

    def __init__(self, main, clock=time.monotonic):
        super().__init__(main)
        self.main = main
        self.clock = clock
        self.camera = None
        self._start: dict | None = None
        self._end: dict | None = None
        self._began = 0.0
        self.timer = QTimer(self)
        self.timer.setInterval(FRAME_MS)
        self.timer.timeout.connect(self._frame)

    @property
    def running(self) -> bool:
        return self.camera is not None

    def move(self, camera, change) -> bool:
        """Call ``change()``, which puts ``camera`` where a view command wants it, and
        glide there from where it was. Returns True when it glides, False when the
        change was applied at once (gliding off, a change of projection, no move)."""
        self.finish()  # a move during a move starts from where that one would end
        before = _copy(camera.get_state())
        change()
        after = _copy(camera.get_state())
        if not enabled() or not self.main.isVisible():
            return False
        if (float(before.get("fov", 0)) == 0) != (float(after.get("fov", 0)) == 0):
            return False  # orthographic ↔ perspective: no sensible way between
        if same_view(before, after):
            return False
        camera.set_state(before)
        self.camera, self._start, self._end = camera, before, after
        self._began = self.clock()
        self.timer.start()
        self.main.canvas.request_draw()
        return True

    def finish(self) -> None:
        """End the move now, at the view it was going to."""
        if self.camera is None:
            return
        camera, end = self.camera, self._end
        self.camera = self._start = self._end = None
        self.timer.stop()
        camera.set_state(end)
        self.main.canvas.request_draw()

    def stop(self) -> None:
        """Stop where the move has got to (the mouse took over the camera)."""
        self.camera = self._start = self._end = None
        self.timer.stop()

    def _frame(self) -> None:
        if self.camera is None:
            self.timer.stop()
            return
        t = (self.clock() - self._began) / SECONDS
        if t >= 1.0:
            self.finish()
            return
        self.camera.set_state(between(self._start, self._end, ease(t)))
        self.main.canvas.request_draw()
