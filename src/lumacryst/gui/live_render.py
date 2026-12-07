"""Live path tracing in the viewport (G11): the "render mode" of the view.

While it is on, the view is path traced a few samples at a time and the picture so
far is laid over the canvas, sharpening as it goes. Turning or zooming the view, or
changing the structure or its style, takes the picture away at once — the ordinary
view is underneath, so navigation stays as quick as ever — and a new one starts when
the view has been still for a moment.

The renders run in the same child process as Render → Path Trace (see
``render.pathtrace.process``), at the size of the canvas up to ``MAX_SIDE`` pixels,
with the materials and lighting of the style and whatever Path Trace is set to for
the environment, floor and depth of field. The plan called for a wgpu compute path
tracer; using the publication renderer instead means the live picture is the
picture a final render gives, only noisier.
"""

from __future__ import annotations

import logging
from dataclasses import replace

import numpy as np
from PySide6.QtCore import QObject, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QLabel

from lumacryst.render.pathtrace import mitsuba_backend as mb
from lumacryst.render.pathtrace.process import render_in_process

log = logging.getLogger(__name__)

MAX_SIDE = 720
SAMPLES = 128
PASS_SAMPLES = 4
SETTLE_MS = 350
POLL_MS = 120


class LiveWorker(QThread):
    updated = Signal(object, float)  # the picture so far, and how far along
    finished_image = Signal(object)
    failed = Signal(str)

    def __init__(self, scene, camera, settings, metal_mask, parent=None):
        super().__init__(parent)
        self._args = (scene, camera, settings, metal_mask)
        self._cancel = False

    def cancel(self) -> None:
        self._cancel = True

    def run(self) -> None:
        try:
            image = render_in_process(
                *self._args,
                cancelled=lambda: self._cancel,
                preview=lambda img, fraction: self.updated.emit(img, fraction),
                pass_spp=PASS_SAMPLES,
            )
        except mb.RenderCancelled:
            return
        except Exception as e:
            log.exception("Live path tracing failed")
            self.failed.emit(str(e) or type(e).__name__)
            return
        if not self._cancel:
            self.finished_image.emit(image)


class LiveRender(QObject):
    """Owns the overlay and the renders of one main window."""

    status = Signal(str)

    def __init__(self, window):
        super().__init__(window)
        self.window_ = window
        self.active = False
        self.worker: LiveWorker | None = None
        self._old: list[LiveWorker] = []
        self._seen = None
        self.fraction = 0.0
        self.renders = 0
        self.overlay = QLabel(window.canvas)
        self.overlay.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.overlay.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.overlay.setScaledContents(True)
        self.overlay.hide()
        self._poll = QTimer(self)
        self._poll.setInterval(POLL_MS)
        self._poll.timeout.connect(self._check)
        self._settle = QTimer(self)
        self._settle.setSingleShot(True)
        self._settle.setInterval(SETTLE_MS)
        self._settle.timeout.connect(self.restart)

    # ------------------------------------------------------------------ on and off
    def set_active(self, on: bool) -> bool:
        if on and not mb.available():
            self.status.emit("Live path tracing needs: pip install 'lumacryst[pathtrace]'")
            return False
        self.active = bool(on)
        if self.active:
            self._seen = self.fingerprint()
            self._poll.start()
            self.restart()
        else:
            self._poll.stop()
            self._settle.stop()
            self._stop_worker()
            self.overlay.hide()
            self.status.emit("")
        return self.active

    def fingerprint(self):
        """Everything a picture depends on; when it changes the picture is stale."""
        w = self.window_
        cam = w.camera.get_state()
        key = tuple(np.round(np.concatenate([np.ravel(np.asarray(v, float))
                                             for v in cam.values()
                                             if isinstance(v, int | float | tuple | list
                                                           | np.ndarray)]), 5))  # fmt: skip
        size = tuple(int(x) for x in w.canvas.get_logical_size())
        dialog = getattr(w, "_pathtrace", None)
        chosen = dialog.settings() if dialog is not None else None
        return (key, size, id(w.data), id(w.style_), id(w.graph.render_scene), chosen)

    def _check(self) -> None:
        if not self.active:
            return
        now = self.fingerprint()
        if now != self._seen:
            self._seen = now
            self._stop_worker()
            self.overlay.hide()  # the ordinary view shows while things move
            self._settle.start()
        self.overlay.setGeometry(self.window_.canvas.rect())

    # ------------------------------------------------------------------ rendering
    def settings(self) -> mb.PathTraceSettings:
        w = self.window_
        style = w.style_
        dialog = getattr(w, "_pathtrace", None)
        base = dialog.settings() if dialog is not None else mb.PathTraceSettings(
            lighting=style.lighting, materials=tuple(style.materials or ()),
            background=tuple(w.graph.render_scene.background),
            background_top=w.graph.render_scene.background_top)  # fmt: skip
        width, height = (max(int(x), 16) for x in w.canvas.get_logical_size())
        scale = min(1.0, MAX_SIDE / max(width, height))
        size = (max(16, round(width * scale)), max(16, round(height * scale)))
        # the floor's shadow is composited at the end of a render, so the passes of a
        # live picture cannot show it unless the environment is the backdrop
        ground = base.ground if (base.environment and base.show_environment) else "none"
        if base.background is None:  # a transparent picture has nothing to lay over
            base = replace(base, background=tuple(w.graph.render_scene.background))
        return replace(base, size=size, spp=SAMPLES, ground=ground)

    def restart(self):
        """Start a new picture of the view as it is now. Returns the worker."""
        from lumacryst.render.realtime.view import view_camera
        from lumacryst.visual.build import build_scene

        self._stop_worker()
        w = self.window_
        if not self.active or w.data is None or w.data.structure is None:
            self.overlay.hide()
            return None
        settings = self.settings()
        scene = build_scene(w.data, w.style_, hidden=w.hidden)
        camera = view_camera(w.camera, settings.size)
        self.fraction = 0.0
        self.worker = LiveWorker(scene, camera, settings,
                                 mb.metal_mask_for(w.data.structure.numbers), self)  # fmt: skip
        self.worker.updated.connect(self._on_update)
        self.worker.finished_image.connect(lambda image: self._on_update(image, 1.0))
        self.worker.failed.connect(self._on_failed)
        self.renders += 1
        self.status.emit("Path tracing the view…")
        self.worker.start()
        return self.worker

    def _stop_worker(self) -> None:
        if self.worker is not None:
            self.worker.cancel()
            try:
                self.worker.updated.disconnect()
                self.worker.finished_image.disconnect()
                self.worker.failed.disconnect()
            except (RuntimeError, TypeError):
                pass
            self._old.append(self.worker)  # keep it until its thread has ended
            self.worker = None
        self._old = [t for t in self._old if t.isRunning()]

    def _on_update(self, image: np.ndarray, fraction: float) -> None:
        if not self.active or self.fingerprint() != self._seen:
            return  # the view moved while this was on its way
        h, w = image.shape[:2]
        data = np.ascontiguousarray(image)
        qimg = QImage(data.data, w, h, 4 * w, QImage.Format.Format_RGBA8888).copy()
        self.overlay.setPixmap(QPixmap.fromImage(qimg))
        self.overlay.setGeometry(self.window_.canvas.rect())
        self.overlay.show()
        self.overlay.raise_()
        self.fraction = fraction
        self.status.emit("Path traced view: done." if fraction >= 1
                         else f"Path tracing the view: {fraction:.0%}")  # fmt: skip

    def _on_failed(self, message: str) -> None:
        self.overlay.hide()
        self.status.emit(f"Live path tracing failed: {message}")

    def wait(self, timeout_s: float = 300) -> bool:
        """Block until the current picture is finished (tests)."""
        from PySide6.QtWidgets import QApplication

        if self.worker is None:
            return True
        done = self.worker.wait(int(timeout_s * 1000))
        QApplication.processEvents()
        return done

    def shutdown(self) -> None:
        self.set_active(False)
        for t in self._old:
            t.wait(5000)
