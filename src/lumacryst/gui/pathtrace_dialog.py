"""Path Trace dialog (G03, G12): publication renders in a worker thread with progress,
cancel, preview and save. The camera is the viewport's, so what you framed is what
you get."""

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
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
)

from lumacryst.gui import theme
from lumacryst.gui.materials_dialog import LIGHTING_LABELS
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
}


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

        form = QFormLayout()
        form.addRow("Resolution", self.size_box)
        form.addRow("Quality", self.quality)
        form.addRow("Material", self.material)
        form.addRow("Lighting", self.lighting)
        form.addRow("Background", self.background)
        form.addRow("", self.denoise)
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

    def settings(self) -> mb.PathTraceSettings:
        return mb.PathTraceSettings(
            size=self.size_box.currentData(),
            spp=mb.QUALITY[self.quality.currentData()],
            material=self.material.currentData(),
            materials=self.surface_materials(),
            lighting=self.lighting.currentData(),
            background=self.background.currentData(),
            denoise=self.denoise.isChecked(),
        )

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
        for w in (self.size_box, self.quality, self.material, self.lighting, self.background):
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

    def _on_failed(self, message: str) -> None:
        self._set_busy(False)
        self.progress.setValue(0)
        self.status.setText("Stopped." if not message else f"Render failed: {message}")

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
