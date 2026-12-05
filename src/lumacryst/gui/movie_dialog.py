"""Dynamics → Movie (G05): a run playing, or the structure turning.

The frames are rendered one at a time at the size asked for, with the style and the
camera of the window, and written with :mod:`lumacryst.render.export.movie`. A GIF
can always be written; MP4 appears only when the machine already has an ffmpeg,
because LumaCryst does not ship one.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QSpinBox,
    QWidget,
)

from lumacryst.gui import theme
from lumacryst.render.export import movie as movies


def _safe_mode() -> bool:
    """Whether the viewport is running on a software adapter (Q04)."""
    from lumacryst.render.realtime import gpu

    return bool(gpu.is_safe_mode())


SIZES = ((640, 480), (960, 720), (1280, 960), (1920, 1440))
FORMAT_LABELS = {
    "gif": "Animated GIF",
    "mp4": "MP4 (H.264)",
    "png": "Numbered PNG frames",
}


class MovieDialog(QDialog):
    """What to film, how big, how fast, and in what format."""

    def __init__(self, main):
        super().__init__(main)
        self.main = main
        self.setWindowTitle("Movie")
        self.written: Path | None = None
        self.cancelled = False

        frames = self.frame_count()
        self.subject = QComboBox()
        if frames > 1:
            self.subject.addItem(f"The run playing ({frames} frames)", "trajectory")
        self.subject.addItem("The structure turning", "rotation")
        self.subject.currentIndexChanged.connect(self._subject_changed)

        self.first = QSpinBox()
        self.last = QSpinBox()
        self.stride = QSpinBox()
        self.stride.setRange(1, 1000)
        for box, value in ((self.first, 0), (self.last, max(0, frames - 1))):
            box.setRange(0, max(0, frames - 1))
            box.setValue(value)

        self.turns = QDoubleSpinBox()
        self.turns.setRange(0.1, 10.0)
        self.turns.setSingleStep(0.25)
        self.turns.setValue(1.0)
        self.turns.setSuffix(" turns")
        self.axis = QComboBox()
        self.axis.addItem("About the screen's up axis", "up")
        self.axis.addItem("About the viewing direction", "view")

        self.size = QComboBox()
        for w, h in SIZES:
            self.size.addItem(f"{w} × {h}", (w, h))
        self.size.setCurrentIndex(1)
        self.fps = QSpinBox()
        self.fps.setRange(1, 60)
        self.fps.setValue(movies.FPS)
        self.fps.setSuffix(" fps")
        self.format = QComboBox()
        for name in movies.formats():
            self.format.addItem(FORMAT_LABELS[name], name)
        self.loop = QCheckBox("Loop for ever")
        self.loop.setChecked(True)
        self.transparent = QCheckBox("Transparent background")

        self.progress = QProgressBar()
        self.progress.setVisible(False)
        self.note = QLabel()
        self.note.setWordWrap(True)

        form = QFormLayout(self)
        form.addRow("Film", self.subject)
        self.range_row = QWidget()
        row = QHBoxLayout(self.range_row)
        row.setContentsMargins(0, 0, 0, 0)
        for widget in (self.first, QLabel("to"), self.last, QLabel("every"), self.stride):
            row.addWidget(widget)
        form.addRow("Frames", self.range_row)
        form.addRow("Turn", self.turns)
        form.addRow("Axis", self.axis)
        form.addRow("Size", self.size)
        form.addRow("Speed", self.fps)
        form.addRow("Format", self.format)
        form.addRow("", self.loop)
        form.addRow("", self.transparent)
        form.addRow(self.progress)
        form.addRow(self.note)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        self.save_button = buttons.addButton("Save Movie…", QDialogButtonBox.ButtonRole.AcceptRole)
        buttons.accepted.connect(self.save)
        buttons.rejected.connect(self.stop)
        form.addRow(buttons)

        if "mp4" not in movies.formats():
            self.note.setText(theme.span(
                "MP4 needs an ffmpeg on this machine and LumaCryst does not ship one "
                "(it is GPL; this is BSD). Install ffmpeg, or pip install "
                "imageio-ffmpeg, and it will appear here. A GIF needs nothing."
            ))  # fmt: skip
        self._subject_changed()

    # ----------------------------------------------------------------- state
    def frame_count(self) -> int:
        document = getattr(self.main, "document", None)
        return int(getattr(document, "n_frames", 1) or 1)

    def _subject_changed(self) -> None:
        rotation = self.subject.currentData() == "rotation"
        self.range_row.setEnabled(not rotation)
        self.turns.setEnabled(rotation)
        self.axis.setEnabled(rotation)

    def spec(self) -> movies.MovieSpec:
        return movies.MovieSpec(
            size=self.size.currentData(),
            fps=self.fps.value(),
            loop=self.loop.isChecked(),
            transparent=self.transparent.isChecked(),
            turns=float(self.turns.value()),
            axis=self.axis.currentData(),
        )

    def frame_indices(self) -> list[int]:
        return list(range(self.first.value(), self.last.value() + 1, self.stride.value()))

    def how_many(self) -> int:
        if self.subject.currentData() == "rotation":
            return self.spec().rotation_steps
        return len(self.frame_indices())

    # ----------------------------------------------------------------- rendering
    def scenes(self):
        """A built scene per frame of the run, at the window's style."""
        from lumacryst.visual.build import build_scene

        document = self.main.document
        style = self.main.style_
        for index in self.frame_indices():
            yield build_scene(document.frame_data(index), style)

    def frames(self, spec):
        """The rendered frames, reporting progress and stopping when asked."""
        from lumacryst.visual.build import build_scene

        def step(done: int, total: int) -> None:
            self.progress.setMaximum(total or self.how_many())
            self.progress.setValue(done)
            QApplication.processEvents()

        if self.subject.currentData() == "rotation":
            scene = build_scene(self.main.data, self.main.style_)
            source = movies.rotation_frames(scene, spec, _safe_mode(), progress=step)
        else:
            source = movies.trajectory_frames(self.scenes(), spec, _safe_mode(),
                                              progress=step)  # fmt: skip
        for frame in source:
            if self.cancelled:
                return
            yield frame

    def save(self, path: str | Path | None = None) -> Path | None:
        if self.main.data is None:
            return None
        spec = self.spec()
        kind = self.format.currentData()
        if path is None:
            stem = Path(self.main.windowTitle().split(" — ")[0] or "movie").stem
            path, _ = QFileDialog.getSaveFileName(
                self, "Save Movie", f"{stem}.{kind}",
                f"{FORMAT_LABELS[kind]} (*.{kind})",
            )  # fmt: skip
            if not path:
                return None
        self.cancelled = False
        self.progress.setVisible(True)
        self.save_button.setEnabled(False)
        try:
            written = movies.write(list(self.frames(spec)), path, spec)
        except movies.MovieError as e:
            self.note.setText(theme.span(str(e), "error"))
            return None
        finally:
            self.progress.setVisible(False)
            self.save_button.setEnabled(True)
        if self.cancelled:
            return None
        self.written = Path(written)
        self.main.statusBar().showMessage(f"Saved {self.written.name}", 6000)
        self.accept()
        return self.written

    def stop(self) -> None:
        """Cancel stops a render in progress; otherwise it closes the dialog."""
        if self.progress.isVisible():
            self.cancelled = True
            return
        self.reject()
