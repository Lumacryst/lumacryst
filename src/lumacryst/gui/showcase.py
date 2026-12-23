"""The idle showcase: when the window has been left alone for a while, the structure
in the current tab turns slowly and a caption names what is worth seeing in it, with
those atoms highlighted. The first touch of the mouse or keyboard stops it and puts
the view, and the selection, back exactly as they were.

It only runs while LumaCryst is the active window and nothing else is going on (no
dialog open, no box or lasso being drawn, no trajectory playing, no live path
trace), so it never competes with work or uses the graphics card behind another
program. Render → Showcase When Idle turns it off; Render → Showcase Now starts it
at once, for a talk or a stand.

Nothing here changes the document: the camera is a view setting, the spotlight is
drawing only, and the structure, its style and the selection are never touched.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import numpy as np
from PySide6.QtCore import QEvent, QObject, QTimer
from PySide6.QtGui import QCursor
from PySide6.QtWidgets import QApplication

log = logging.getLogger(__name__)

ENABLED_SETTING = "showcase.enabled"
SECONDS_SETTING = "showcase.idle_seconds"
DEFAULT_SECONDS = 20
#: How fast the structure turns about the screen's vertical, in degrees a second,
#: and how far and how slowly it nods about the horizontal.
TURN = 12.0
NOD, NOD_PERIOD = 16.0, 23.0
FRAME_MS = 33
#: How long each caption stays, in seconds, and how long it fades in and out.
CAPTION_SECONDS, FADE = 7.0, 0.8
#: Above this many atoms the features are named but not highlighted: highlighting
#: redraws the whole scene, which would stutter.
HIGHLIGHT_UP_TO = 20000
#: After Showcase Now, input is not taken as a wish to stop for this long (the click
#: that started it, the hand leaving the mouse).
GRACE = 1.0

#: Input that wakes the window. Movement only stops the show; a press or a key is
#: used up by stopping it, so it does nothing else (as with a screen saver).
_MOVES = {QEvent.Type.MouseMove, QEvent.Type.HoverMove, QEvent.Type.TabletMove}
_PRESSES = {
    QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonDblClick, QEvent.Type.Wheel,
    QEvent.Type.KeyPress, QEvent.Type.TouchBegin, QEvent.Type.TabletPress,
    QEvent.Type.ShortcutOverride,
}  # fmt: skip
_RELEASES = {QEvent.Type.MouseButtonRelease, QEvent.Type.KeyRelease}


@dataclass
class Fact:
    """One caption, and the atoms it is about (to highlight), if any."""

    title: str
    detail: str = ""
    atoms: tuple[int, ...] = ()


def facts(data, name: str = "", frames: int = 1) -> list[Fact]:
    """What is worth saying about a structure, from what is already known about it:
    nothing here computes anything slow (no symmetry search, no neighbour lists)."""
    s = data.structure
    n = len(s)
    if not n:
        return []
    symbols = np.asarray(s.symbols)
    out = [Fact(name or s.formula, f"{s.formula} · {n:,} atoms")]
    cell = getattr(s, "cell", None)
    periodic = cell is not None and np.linalg.matrix_rank(np.asarray(cell, float)) == 3
    if periodic:
        from ase.data import atomic_masses, atomic_numbers

        a, b, c, alpha, beta, gamma = _cellpar(np.asarray(cell, float))
        volume = abs(float(np.linalg.det(np.asarray(cell, float))))
        mass = float(sum(atomic_masses[atomic_numbers[e]] for e in symbols))
        density = mass / volume * 1.66053906660 if volume > 0 else 0.0
        detail = (f"a {a:.3f}  b {b:.3f}  c {c:.3f} Å  ·  "
                  f"\u03b1 {alpha:.1f}°  \u03b2 {beta:.1f}°  \u03b3 {gamma:.1f}°")  # fmt: skip
        sg = _known_spacegroup(s)
        title = f"Space group {sg}" if sg else "The cell"
        if density:
            detail += f"  ·  {density:.2f} g/cm³"
        out.append(Fact(title, detail))
    out.extend(_identified(data, n))
    elements, counts = np.unique(symbols, return_counts=True)
    if len(elements) > 1:
        minority = sorted(
            (int(k), str(e)) for e, k in zip(elements, counts, strict=True) if k < 0.25 * n
        )  # fmt: skip
        for count, element in minority[:3]:
            share = 100.0 * count / n
            atoms = tuple(int(i) for i in np.flatnonzero(symbols == element))
            out.append(Fact(f"{element} atoms", f"{count:,} of {n:,} ({share:.2g} %)", atoms))
    if frames > 1:
        out.append(Fact("A trajectory", f"{frames:,} frames"))
    if getattr(data, "volumetric", None) is not None:
        out.append(Fact("Volumetric data", "a field on a grid, for isosurfaces and slices"))
    return out


def _identified(data, n: int) -> list[Fact]:
    """The latest structure identification: the shares, and the minority kinds (grain
    boundaries, stacking faults…) to highlight."""
    found = (data.metadata or {}).get("structure_id") or {}
    if not found:
        return []
    prop = list(found)[-1]
    entry = found[prop]
    labels = list(entry.get("labels") or [])
    from lumacryst.analysis.properties import values_of

    values = values_of(data, prop)
    if values is None or len(values) != n or not labels:
        return []
    codes = np.nan_to_num(np.asarray(values, float), nan=0.0).astype(int)
    codes = np.where((codes >= 0) & (codes < len(labels)), codes, 0)
    counts = np.bincount(codes, minlength=len(labels))[: len(labels)]
    order = np.argsort(counts)[::-1]
    shares = "  ·  ".join(f"{labels[k]} {100 * counts[k] / n:.1f} %"
                          for k in order[:4] if counts[k])  # fmt: skip
    method = str(entry.get("method") or "structure")
    out = [Fact(f"Local structure ({method})", shares)]
    for k in order[1:4]:
        if counts[k] and counts[k] < 0.5 * n:
            atoms = tuple(int(i) for i in np.flatnonzero(codes == k))
            share = f"{int(counts[k]):,} atoms ({100 * counts[k] / n:.1f} %)"
            out.append(Fact(f"{labels[k]} atoms", share, atoms))
    return out


def _cellpar(cell: np.ndarray) -> tuple[float, ...]:
    lengths = np.linalg.norm(cell, axis=1)

    def angle(i, j):
        cosine = cell[i] @ cell[j] / (lengths[i] * lengths[j])
        return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))

    return (*(float(x) for x in lengths), angle(1, 2), angle(0, 2), angle(0, 1))


def _known_spacegroup(structure) -> str:
    try:
        from lumacryst.analysis.symmetry import known_spacegroup_label

        return known_spacegroup_label(structure) or ""
    except Exception:
        return ""


def _rotation(axis: np.ndarray, degrees: float) -> np.ndarray:
    axis = axis / (np.linalg.norm(axis) or 1.0)
    x, y, z = axis
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    t = 1 - c
    return np.array([[t * x * x + c, t * x * y - s * z, t * x * z + s * y],
                     [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
                     [t * x * z - s * y, t * y * z + s * x, t * z * z + c]])  # fmt: skip


def _quaternion(m: np.ndarray) -> np.ndarray:
    """Quaternion (x, y, z, w) of a 3 × 3 rotation matrix."""
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0:
        k = 2.0 * np.sqrt(trace + 1.0)
        q = [(m[2, 1] - m[1, 2]) / k, (m[0, 2] - m[2, 0]) / k, (m[1, 0] - m[0, 1]) / k, k / 4]
    else:
        i = int(np.argmax(np.diag(m)))
        j, k_ = (i + 1) % 3, (i + 2) % 3
        r = 2.0 * np.sqrt(1.0 + m[i, i] - m[j, j] - m[k_, k_])
        q = [0.0, 0.0, 0.0, (m[k_, j] - m[j, k_]) / r]
        q[i] = r / 4
        q[j] = (m[j, i] + m[i, j]) / r
        q[k_] = (m[k_, i] + m[i, k_]) / r
    q = np.asarray(q, float)
    return q / np.linalg.norm(q)


class Showcase(QObject):
    """Watches for input and turns the view of the current tab when there is none."""

    def __init__(self, main, clock=time.monotonic):
        super().__init__(main)
        self.main = main
        self.clock = clock
        self.running = False
        #: Why the last start was refused, or "" (for logs and tests).
        self.refused = ""
        self._last_input = clock()
        self._cursor = QCursor.pos()
        self._armed_at = 0.0
        self._swallow_until = 0.0
        self._started = 0.0
        self._cameras: list = []
        self._saved: list[dict] = []
        self._pivot = np.zeros(3)
        self._facts: list[Fact] = []
        self._fact = -1
        self._highlighted = False
        self.heartbeat = QTimer(self)
        self.heartbeat.setInterval(1000)
        self.heartbeat.timeout.connect(self._tick)
        self.frames = QTimer(self)
        self.frames.setInterval(FRAME_MS)
        self.frames.timeout.connect(self._frame)
        app = QApplication.instance()
        if app is not None:
            app.installEventFilter(self)
        self.heartbeat.start()

    # ------------------------------------------------------------------ settings
    @staticmethod
    def enabled() -> bool:
        """Whether the showcase starts by itself. LUMACRYST_SHOWCASE=0 turns it off for
        this run whatever the setting (the tests, a screenshot script)."""
        import os

        from lumacryst.core import settings

        if os.environ.get("LUMACRYST_SHOWCASE", "").strip() in ("0", "off", "no", "false"):
            return False
        return bool(settings.get(ENABLED_SETTING, True))

    @staticmethod
    def set_enabled(on: bool) -> None:
        from lumacryst.core import settings

        settings.set(ENABLED_SETTING, bool(on))

    @staticmethod
    def seconds() -> float:
        from lumacryst.core import settings

        try:
            return max(5.0, float(settings.get(SECONDS_SETTING, DEFAULT_SECONDS)))
        except (TypeError, ValueError):
            return float(DEFAULT_SECONDS)

    def shut_down(self) -> None:
        self.stop()
        self.heartbeat.stop()
        app = QApplication.instance()
        if app is not None:
            app.removeEventFilter(self)

    # ------------------------------------------------------------------ input
    def eventFilter(self, watched, event) -> bool:
        kind = event.type()
        if kind in _MOVES:
            self.user_input()
            return False
        if kind in _PRESSES or kind in _RELEASES:
            return self.user_input(pressed=kind in _PRESSES)
        if kind == QEvent.Type.WindowDeactivate and watched is self.main and self.running:
            self.stop()
        return False

    def user_input(self, pressed: bool = False) -> bool:
        """The user did something. Returns True when the input should be used up
        (a press or key that only stopped the show)."""
        now = self.clock()
        self._last_input = now
        if now < self._swallow_until:
            # the rest of the press that stopped the show (its key or button events)
            return True
        if not self.running or now < self._armed_at:
            return False
        self.stop()
        if pressed:
            self._swallow_until = now + 0.4
        return pressed

    def _tick(self) -> None:
        """Once a second: the mouse may have moved without an event reaching us (no
        widget tracks plain movement), and the idle time may be up."""
        where = QCursor.pos()
        if where != self._cursor:
            self._cursor = where
            self._last_input = self.clock()
        idle = self.clock() - self._last_input >= self.seconds()
        if not self.running and idle and self.enabled():
            self.start()

    # ------------------------------------------------------------------ show
    def can_start(self, manual: bool = False) -> str:
        """Why the show cannot start now, or "" when it can."""
        main = self.main
        if main.data is None or not len(main.data.structure):
            return "there is no structure open"
        if not main.isVisible() or main.isMinimized():
            return "the window is not shown"
        if not manual and not main.isActiveWindow():
            return "another program is in front"
        for widget in (QApplication.activeModalWidget(), QApplication.activePopupWidget()):
            if widget is not None and widget.isVisible() and _belongs(widget, main):
                return "a dialog is open"
        if getattr(main, "region_mode", None) is not None:
            return "a selection is being drawn"
        timeline = getattr(main, "timeline", None)
        timer = getattr(timeline, "timer", None)
        if timer is not None and timer.isActive():
            return "the trajectory is playing"
        live = getattr(main, "_live_render", None)
        if live is not None and getattr(live, "active", False):
            return "the live path trace is running"
        return ""

    def start(self, manual: bool = False) -> bool:
        if self.running:
            return True
        why = self.can_start(manual)
        self.refused = why
        if why:
            log.debug("showcase not started: %s", why)
            return False
        main = self.main
        glide = getattr(main, "glide", None)
        if glide is not None:
            glide.finish()  # a view command still gliding lands first
        cameras = list(main.pane_cameras) if main.pane_cameras else [main.camera]
        self._cameras = cameras
        self._saved = [_copy_state(cam.get_state()) for cam in cameras]
        scene = main.graph.render_scene
        if scene is not None and scene.camera is not None:
            self._pivot = np.asarray(scene.camera.center, float)
        else:
            self._pivot = np.asarray(main.data.structure.positions, float).mean(axis=0)
        frames = getattr(main.document, "n_frames", 1)
        frames = frames() if callable(frames) else frames
        try:
            frames = int(frames)
        except (TypeError, ValueError):
            frames = 1
        name = main._session.name if getattr(main, "_session", None) is not None else ""
        self._facts = facts(main.data, name, frames)
        self._fact = -1
        self._highlighted = False
        self._started = self.clock()
        self._armed_at = self._started + (GRACE if manual else 0.0)
        self._cursor = QCursor.pos()
        self.running = True
        self.frames.start()
        self._frame()
        return True

    def stop(self) -> None:
        """Stop, and put the view and the selection back as they were."""
        if not self.running:
            return
        self.running = False
        self.frames.stop()
        for camera, state in zip(self._cameras, self._saved, strict=False):
            try:
                camera.set_state(_copy_state(state))
            except Exception:
                log.debug("showcase: could not restore a camera", exc_info=True)
        main = self.main
        main.graph.set_caption(None)
        if self._highlighted:
            main.spotlight = None
            main.refresh()
        self._highlighted = False
        self._last_input = self.clock()
        main.canvas.request_draw()

    def elapsed(self) -> float:
        return self.clock() - self._started

    def _frame(self) -> None:
        if not self.running:
            return
        main = self.main
        if main.data is None or QApplication.activeModalWidget() is not None:
            self.stop()
            return
        if self.clock() >= self._armed_at and QCursor.pos() != self._cursor:
            self.stop()
            return
        t = self.elapsed()
        self.turn(t)
        self._caption(t)
        main.canvas.request_draw()

    def turn(self, t: float) -> None:
        """Place every camera ``t`` seconds into the show: turned about the screen's
        vertical through the structure's centre, nodding about its horizontal."""
        yaw = TURN * t
        pitch = NOD * np.sin(2 * np.pi * t / NOD_PERIOD)
        for camera, state in zip(self._cameras, self._saved, strict=False):
            q0 = np.asarray(state["rotation"], float)
            p0 = np.asarray(state["position"], float)
            m0 = _rotation_matrix(q0)
            up, right = m0[:, 1], m0[:, 0]
            spin = _rotation(up, -yaw) @ _rotation(right, pitch)
            camera.local.position = tuple(self._pivot + spin @ (p0 - self._pivot))
            camera.local.rotation = tuple(_quat_mul(_quaternion(spin), q0))

    def _caption(self, t: float) -> None:
        if not self._facts:
            return
        index = int(t // CAPTION_SECONDS) % len(self._facts)
        into = t - (t // CAPTION_SECONDS) * CAPTION_SECONDS
        opacity = min(1.0, into / FADE, (CAPTION_SECONDS - into) / FADE)
        fact = self._facts[index]
        if index != self._fact:
            self._fact = index
            self._highlight(fact)
        detail = fact.detail
        if t < CAPTION_SECONDS and index == 0:
            detail = (detail + "  ·  " if detail else "") + "move the mouse to stop"
        self.main.graph.set_caption(fact.title, detail, max(opacity, 0.0))

    def _highlight(self, fact: Fact) -> None:
        """Light up the fact's atoms and dim the rest (the window's spotlight), or
        light everything again for a fact about the whole structure. The selection
        is not touched."""
        main = self.main
        if len(main.data.structure) > HIGHLIGHT_UP_TO:
            return
        if fact.atoms:
            main.spotlight = set(fact.atoms)
            self._highlighted = True
            main.refresh()
        elif self._highlighted:
            main.spotlight = None
            self._highlighted = False
            main.refresh()


def _belongs(widget, main) -> bool:
    """Whether a dialog or menu is this window's (another main window's dialog, or one
    left behind by a window already closed, does not stop this one's show)."""
    while widget is not None:
        if widget is main:
            return True
        widget = widget.parentWidget()
    return False


def _copy_state(state: dict) -> dict:
    return {k: (np.array(v, copy=True) if isinstance(v, np.ndarray) else v)
            for k, v in dict(state).items()}  # fmt: skip


def _rotation_matrix(q: np.ndarray) -> np.ndarray:
    """3 × 3 rotation of a quaternion (x, y, z, w)."""
    x, y, z, w = q / (np.linalg.norm(q) or 1.0)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product a·b of quaternions (x, y, z, w): b first, then a."""
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw,
                     aw * bw - ax * bx - ay * by - az * bz])  # fmt: skip
