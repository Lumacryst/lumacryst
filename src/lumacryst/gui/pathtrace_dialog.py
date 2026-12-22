"""Path Trace dialog (G03, G06, G12): publication renders in a worker thread with
progress, cancel, preview and save. The camera is the viewport's, so what you framed
is what you get. The cover-art controls (G06) are here too: environment lighting, a
floor that catches the shadow, depth of field and a gradient background."""

from __future__ import annotations

import logging
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
)

from lumacryst.gui import theme
from lumacryst.gui.materials_dialog import LIGHTING_LABELS
from lumacryst.gui.toasts import forward, tell
from lumacryst.render.pathtrace import mitsuba_backend as mb
from lumacryst.render.pathtrace.process import render_in_process

log = logging.getLogger(__name__)

QUALITY_LABELS = {
    "preview": "Preview (16 samples)",
    "good": "Good (64 samples)",
    "publication": "Publication (256 samples)",
}
MATERIAL_LABELS = {
    "glossy": "Glossy",
    "matte": "Matte",
    "metallic": "Metallic (metals only)",
}  # the whole picture at once; Render → Materials sets one per surface
BACKGROUNDS = {
    "White": (1.0, 1.0, 1.0, 1.0),
    "Transparent": None,
    "Black": (0.0, 0.0, 0.0, 1.0),
    "As in the view (with its gradient)": "view",
}
GROUND_LABELS = {
    "none": "None",
    "shadow": "Catches the shadow",
    "glossy": "Glossy: shadow and reflection",
}
FILE_CHOICE = "<file>"


class RenderWorker(QThread):
    """Waits for one path-traced render, which runs in a child process (see
    ``render.pathtrace.process`` for why), without blocking the GUI."""

    progressed = Signal(float)
    rendered = Signal(object)
    failed = Signal(str)

    def __init__(self, scene, camera, settings, metal_mask, parent=None):
        super().__init__(parent)
        self._args = (scene, camera, settings, metal_mask)
        self._cancel = False
        self.image: np.ndarray | None = None

    def cancel(self) -> None:
        self._cancel = True

    def run(self) -> None:
        try:
            img = render_in_process(
                *self._args, progress=self.progressed.emit, cancelled=lambda: self._cancel
            )
        except mb.RenderCancelled:
            self.failed.emit("")
            return
        except Exception as e:  # shown to the user; details go to the log
            log.exception("Path tracing failed")
            self.failed.emit(str(e) or type(e).__name__)
            return
        self.image = img
        self.rendered.emit(img)


class PathTraceDialog(QDialog):
    def __init__(self, window):
        super().__init__(window)
        self.setWindowTitle("Path Trace")
        self.window_ = window
        self.worker: RenderWorker | None = None
        self.image: np.ndarray | None = None
        self._started = 0.0

        self.size_box = QComboBox()
        w, h = window.canvas.get_logical_size()
        w, h = max(int(w), 16), max(int(h), 16)
        for k in (1, 2, 3, 4):
            self.size_box.addItem(f"{k}×  ({w * k} × {h * k} px)", (w * k, h * k))
        self.size_box.setCurrentIndex(1)
        self.quality = self._combo(QUALITY_LABELS, "good")
        self.material = self._combo(MATERIAL_LABELS, "glossy")
        self.lighting = self._combo(LIGHTING_LABELS, "studio")
        # Render → Materials sets the lighting for both renderers; follow it here
        chosen = getattr(getattr(window, "style_", None), "lighting", "studio")
        if self.lighting.findData(chosen) >= 0:
            self.lighting.setCurrentIndex(self.lighting.findData(chosen))
        self.background = QComboBox()
        for name, value in BACKGROUNDS.items():
            self.background.addItem(name, value)
        self.denoise = QCheckBox("Denoise (Intel Open Image Denoise)")
        self.denoise.setChecked(True)
        # ---- cover art (G06) and environment lighting (G12)
        from lumacryst.visual import environments

        self.environment = QComboBox()
        self.environment.addItem("The lighting chosen above", "")
        for name in environments.ENVIRONMENTS:
            self.environment.addItem(environments.LABELS[name], name)
        self.environment.addItem("An image file (.hdr, .exr)…", FILE_CHOICE)
        self.environment.setToolTip(
            "Light the structure with its surroundings: glossy and metallic surfaces "
            "then have something to reflect"
        )
        self.environment_file = ""
        self.rotation = QSpinBox()
        self.rotation.setRange(-180, 180)
        self.rotation.setSuffix("°")
        self.rotation.setSingleStep(15)
        self.rotation.setToolTip("Turn the environment about the upward direction of the view")
        self.strength = QDoubleSpinBox()
        self.strength.setRange(0.05, 20.0)
        self.strength.setSingleStep(0.1)
        self.strength.setValue(1.0)
        self.strength.setToolTip("Exposure of the environment")
        self.show_environment = QCheckBox("Show the environment behind the structure")
        self.ground = self._combo(GROUND_LABELS, "none")
        self.blur = QSlider(Qt.Orientation.Horizontal)
        self.blur.setRange(0, 50)
        self.blur.setToolTip("Depth of field: 0 keeps everything sharp")
        self.focus = QComboBox()
        self.focus.addItem("The centre of the structure", "centre")
        self.focus.addItem("The selected atoms", "selection")
        self.cover_button = QPushButton("Cover Art Preset")
        self.cover_button.setToolTip(
            "Softbox lighting, a floor that catches the shadow, a little depth of "
            "field and publication quality"
        )
        self.cover_button.clicked.connect(self.cover_art)
        self.notes = QLabel("")
        self.notes.setWordWrap(True)
        self.environment.activated.connect(self._on_environment)
        for box in (self.environment, self.ground, self.focus):
            box.currentIndexChanged.connect(self._update_notes)
        self.blur.valueChanged.connect(self._update_notes)

        form = QFormLayout()
        form.addRow("Resolution", self.size_box)
        form.addRow("Quality", self.quality)
        form.addRow("Material", self.material)
        form.addRow("Lighting", self.lighting)
        form.addRow("Background", self.background)
        form.addRow("", self.denoise)
        form.addRow("Environment", self.environment)
        form.addRow("Turned by", self.rotation)
        form.addRow("Strength", self.strength)
        form.addRow("", self.show_environment)
        form.addRow("Floor", self.ground)
        form.addRow("Depth of field", self.blur)
        form.addRow("Focus on", self.focus)
        form.addRow("", self.cover_button)
        form.addRow(self.notes)
        hint = QLabel(theme.span("Uses the current view and style. Engine: Mitsuba 3 with "
                                 "Intel Open Image Denoise."))  # fmt: skip
        hint.setWordWrap(True)
        form.addRow(hint)
        self.iso_hint = QLabel(
            f"<span style='color:{theme.colours().warn}'>Translucent isosurfaces converge slowly: "
            "use Publication quality for the final image.</span>"
        )
        self.iso_hint.setWordWrap(True)
        style = window.style_
        self.iso_hint.setVisible(
            window.data is not None
            and window.data.volumetric is not None
            and style.show_iso
            and style.iso.opacity < 0.999
        )
        form.addRow(self.iso_hint)

        self.preview = QLabel("Press Render to start.")
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setMinimumSize(480, 360)
        self.preview.setStyleSheet(
            f"background: {theme.colours().panel}; border: 1px solid {theme.colours().border};"
        )
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setTextVisible(False)
        self.status = QLabel("")

        self.render_button = QPushButton("Render")
        self.render_button.setDefault(True)
        self.render_button.clicked.connect(self.start)
        self.stop_button = QPushButton("Stop")
        self.stop_button.setEnabled(False)
        self.stop_button.clicked.connect(self.stop)
        self.save_button = QPushButton("Save Image…")
        self.save_button.setEnabled(False)
        self.save_button.clicked.connect(self.save_dialog)
        close = QPushButton("Close")
        close.clicked.connect(self.close)
        buttons = QHBoxLayout()
        buttons.addWidget(self.render_button)
        buttons.addWidget(self.stop_button)
        buttons.addStretch(1)
        buttons.addWidget(self.save_button)
        buttons.addWidget(close)

        left = QVBoxLayout()
        left.addLayout(form)
        left.addStretch(1)
        right = QVBoxLayout()
        right.addWidget(self.preview, 1)
        right.addWidget(self.progress)
        right.addWidget(self.status)
        top = QHBoxLayout()
        top.addLayout(left)
        top.addLayout(right, 1)
        outer = QVBoxLayout(self)
        outer.addLayout(top, 1)
        outer.addLayout(buttons)

    @staticmethod
    def _combo(labels: dict[str, str], default: str) -> QComboBox:
        box = QComboBox()
        for key, label in labels.items():
            box.addItem(label, key)
        box.setCurrentIndex(list(labels).index(default))
        return box

    # ------------------------------------------------------------------ settings
    def surface_materials(self) -> tuple[tuple[str, str], ...]:
        """What Render → Materials chose for each surface, if anything (G12)."""
        style = getattr(self.window_, "style_", None)
        return tuple(getattr(style, "materials", ()) or ())

    def chosen_environment(self) -> str:
        chosen = self.environment.currentData()
        return self.environment_file if chosen == FILE_CHOICE else (chosen or "")

    def set_environment(self, name: str) -> None:
        """A built-in environment by name, "" for none, or the path of an image."""
        index = self.environment.findData(name)
        if index >= 0 and name != FILE_CHOICE:
            self.environment.setCurrentIndex(index)
            return
        self.environment_file = str(name)
        self.environment.setCurrentIndex(self.environment.findData(FILE_CHOICE))
        self.environment.setItemText(self.environment.currentIndex(),
                                     f"File: {Path(name).name}")  # fmt: skip

    def _on_environment(self, index: int) -> None:
        if self.environment.itemData(index) != FILE_CHOICE:
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "Environment image", "",
            "Environment images (*.hdr *.exr *.png *.jpg *.jpeg);;All files (*)",
        )  # fmt: skip
        if path:
            self.set_environment(path)
        elif not self.environment_file:
            self.environment.setCurrentIndex(0)

    def focus_distance(self) -> float | None:
        """Distance from the camera to the selected atoms along the view, or None."""
        from lumacryst.render.realtime.view import view_camera

        w = self.window_
        chosen = sorted(getattr(w, "selection", ()) or ())
        if self.focus.currentData() != "selection" or not chosen or w.data is None:
            return None
        cam = view_camera(w.camera, self.size_box.currentData())
        forward = np.asarray(cam.forward, float)
        forward /= np.linalg.norm(forward)
        centre = np.asarray(w.data.structure.positions, float)[chosen].mean(axis=0)
        distance = float((centre - np.asarray(cam.eye, float)) @ forward)
        return distance if distance > 0 else None

    def backgrounds(self):
        """(background, top) for the render."""
        chosen = self.background.currentData()
        if chosen != "view":
            return chosen, None
        scene = self.window_.graph.render_scene
        return tuple(scene.background), scene.background_top

    def settings(self) -> mb.PathTraceSettings:
        background, top = self.backgrounds()
        return mb.PathTraceSettings(
            size=self.size_box.currentData(),
            spp=mb.QUALITY[self.quality.currentData()],
            material=self.material.currentData(),
            materials=self.surface_materials(),
            lighting=self.lighting.currentData(),
            background=background,
            background_top=top,
            denoise=self.denoise.isChecked(),
            environment=self.chosen_environment(),
            environment_rotation=float(self.rotation.value()),
            environment_strength=float(self.strength.value()),
            show_environment=self.show_environment.isChecked(),
            ground=self.ground.currentData(),
            aperture=self.blur.value() / 100.0,
            focus=self.focus_distance(),
        )

    def cover_art(self) -> None:
        """The cover-art look in one press (G06); every control stays editable."""
        self.set_environment("softbox")
        self.ground.setCurrentIndex(self.ground.findData("shadow"))
        self.blur.setValue(12)
        self.quality.setCurrentIndex(self.quality.findData("publication"))
        self.background.setCurrentIndex(self.background.findData("view"))
        self._update_notes()

    def _update_notes(self, *_args) -> None:
        from lumacryst.render.realtime.view import view_camera

        s = self.settings()
        notes = []
        if self.window_.data is not None:
            notes += mb.ground_notes(view_camera(self.window_.camera, s.size), s)
        if s.aperture > 0 and self.focus.currentData() == "selection" and s.focus is None:
            notes.append("No atoms are selected, so the centre of the structure is in focus.")
        if s.aperture > 0 and getattr(self.window_.style_, "projection", "") == "orthographic":
            notes.append("Depth of field needs a lens: the picture is taken in a narrow "
                         "perspective that shows the same height.")  # fmt: skip
        if s.ground != "none" and s.background is None:
            notes.append("On a transparent picture the shadow is saved as transparency.")
        self.notes.setText(theme.span(" ".join(notes)) if notes else "")

    @property
    def running(self) -> bool:
        return self.worker is not None and self.worker.isRunning()

    # ------------------------------------------------------------------ rendering
    def start(self, _checked: bool = False, settings: mb.PathTraceSettings | None = None):
        """Start a render with the dialog's settings (or ``settings``). Returns the worker."""
        from lumacryst.render.realtime.view import view_camera
        from lumacryst.visual.build import build_scene

        if self.running or self.window_.data is None:
            return None
        settings = settings or self.settings()
        data = self.window_.data
        # Isosurfaces from the full grid, not the viewport's sampled one.
        scene = build_scene(data, replace(self.window_.style_, iso_full_resolution=True))
        camera = view_camera(self.window_.camera, settings.size)
        self.worker = RenderWorker(
            scene, camera, settings, mb.metal_mask_for(data.structure.numbers), self
        )
        self.worker.progressed.connect(self._on_progress)
        self.worker.rendered.connect(self._on_rendered)
        self.worker.failed.connect(self._on_failed)
        self._set_busy(True)
        self.progress.setValue(0)
        w, h = settings.size
        self.status.setText(f"Starting the renderer for {w} × {h} at {settings.spp} samples…")
        self._started = time.monotonic()
        self.worker.start()
        return self.worker

    def stop(self) -> None:
        if self.worker is not None:
            self.worker.cancel()
            self.status.setText("Stopping…")

    def wait(self, timeout_s: float = 600) -> bool:
        """Block until the current render ends (used by tests and on close)."""
        if self.worker is None:
            return True
        done = self.worker.wait(int(timeout_s * 1000))
        from PySide6.QtWidgets import QApplication

        QApplication.processEvents()  # deliver the queued finished signals
        return done

    def _set_busy(self, busy: bool) -> None:
        self.render_button.setEnabled(not busy)
        self.stop_button.setEnabled(busy)
        self.save_button.setEnabled(not busy and self.image is not None)
        for w in (self.size_box, self.quality, self.material, self.lighting, self.background,
                  self.environment, self.rotation, self.strength, self.show_environment,
                  self.ground, self.blur, self.focus, self.cover_button):  # fmt: skip
            w.setEnabled(not busy)
        self.denoise.setEnabled(not busy)

    def _on_progress(self, fraction: float) -> None:
        self.progress.setValue(int(fraction * 1000))
        elapsed = time.monotonic() - self._started
        if 0 < fraction < 1:
            left = elapsed * (1 - fraction) / fraction
            self.status.setText(f"{fraction:.0%} · about {_duration(left)} left")

    def _on_rendered(self, image: np.ndarray) -> None:
        self.image = image
        self._show(image)
        self._set_busy(False)
        self.progress.setValue(1000)
        h, w = image.shape[:2]
        took = _duration(time.monotonic() - self._started)
        self.status.setText(f"Done: {w} × {h} in {took}.")
        tell(self.window_, "Path trace finished", f"{w} × {h} in {took}", forward(self),
             "Show", started=self._started, window=self)  # fmt: skip

    def _on_failed(self, message: str) -> None:
        self._set_busy(False)
        self.progress.setValue(0)
        self.status.setText("Stopped." if not message else f"Render failed: {message}")
        if message:
            tell(self.window_, "Path trace failed", message, forward(self), "Show",
                 failed=True, window=self)  # fmt: skip

    def _show(self, image: np.ndarray) -> None:
        h, w = image.shape[:2]
        data = np.ascontiguousarray(image)
        qimg = QImage(data.data, w, h, 4 * w, QImage.Format.Format_RGBA8888).copy()
        pix = QPixmap.fromImage(qimg).scaled(
            self.preview.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.preview.setPixmap(pix)

    # ------------------------------------------------------------------ saving
    def save_dialog(self) -> None:
        if self.image is None:
            return
        path, chosen = QFileDialog.getSaveFileName(
            self, "Save Image", "structure-pathtraced.png",
            "PNG image (*.png);;TIFF image (*.tif);;JPEG image (*.jpg);;PDF (*.pdf)",
        )  # fmt: skip
        if path:
            from lumacryst.io.images import suffix_for_filter

            self.save(suffix_for_filter(path, chosen))

    def save(self, path: str | Path) -> Path:
        from lumacryst.io.images import save_picture

        path = save_picture(self.image, Path(path), dpi=300)
        self.status.setText(f"Saved {path.name}.")
        self.window_.statusBar().showMessage(f"Saved {path.name}", 6000)
        return path

    def closeEvent(self, event) -> None:
        if self.running:
            self.worker.cancel()
            self.wait(30)
        super().closeEvent(event)


def _duration(seconds: float) -> str:
    seconds = max(0, round(seconds))
    return f"{seconds} s" if seconds < 90 else f"{seconds // 60} min {seconds % 60:02d} s"
