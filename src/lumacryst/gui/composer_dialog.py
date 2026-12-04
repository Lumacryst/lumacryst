"""Figure Composer (G15): lay the open tabs out as one journal figure."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
)

from lumacryst.gui import theme
from lumacryst.render.export.figure import (
    JOURNAL_WIDTHS,
    LABEL_POSITIONS,
    LABEL_STYLES,
    FigureError,
    FigureLayout,
    FigureSpec,
    Panel,
    compose,
    save,
    write_spec,
)
from lumacryst.visual.build import build_scene

PREVIEW_DPI = 72
SAVE_FILTER = ("PNG image (*.png);;PDF (*.pdf);;SVG (*.svg);;TIFF (*.tif);;"
               "EPS (*.eps)")  # fmt: skip


class ComposerDialog(QDialog):
    """Pick the tabs to show, how they sit on the page, and save the figure."""

    def __init__(self, main):
        super().__init__(main)
        self.main = main
        self.setWindowTitle("Figure Composer")
        self.resize(880, 620)
        self._images: list[np.ndarray] = []

        self.panels = QListWidget()
        self.panels.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.panels.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
        self.panels.model().rowsMoved.connect(lambda *_: self.refresh())
        self.panels.itemChanged.connect(lambda *_: self.refresh())
        for session in main.sessions:
            if session.document is None:
                continue
            item = QListWidgetItem(session.name)
            item.setData(Qt.ItemDataRole.UserRole, session)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked)
            self.panels.addItem(item)

        self.caption = QLineEdit()
        self.caption.setPlaceholderText("Caption for the selected panel")
        self.caption.editingFinished.connect(self._set_caption)
        self.panels.currentItemChanged.connect(self._show_caption)

        self.columns = QSpinBox()
        self.columns.setRange(1, 6)
        self.columns.setValue(2)
        self.width = QComboBox()
        for name, mm in JOURNAL_WIDTHS.items():
            self.width.addItem(name, mm)
        self.width.setCurrentIndex(2)
        self.dpi = QComboBox()
        for value in (150, 300, 600, 1200):
            self.dpi.addItem(f"{value} dpi", value)
        self.dpi.setCurrentIndex(1)
        self.aspect = QDoubleSpinBox()
        self.aspect.setRange(0.3, 4.0)
        self.aspect.setSingleStep(0.05)
        self.aspect.setValue(4 / 3)
        self.labels = QComboBox()
        for style in LABEL_STYLES:
            self.labels.addItem(style, style)
        self.label_position = QComboBox()
        for position in LABEL_POSITIONS:
            self.label_position.addItem(position, position)
        self.gap = QDoubleSpinBox()
        self.gap.setRange(0.0, 20.0)
        self.gap.setValue(2.0)
        self.gap.setSuffix(" mm")
        self.share_camera = QCheckBox("Same camera in every panel")
        self.share_camera.setChecked(True)
        self.share_scale = QCheckBox("Same scale (Å per pixel) in every panel")
        self.share_scale.setChecked(True)
        self.transparent = QCheckBox("Transparent background")
        for widget in (self.columns, self.aspect, self.gap):
            widget.valueChanged.connect(lambda *_: self.refresh())
        for widget in (self.width, self.dpi, self.labels, self.label_position):
            widget.currentIndexChanged.connect(lambda *_: self.refresh())
        for widget in (self.share_camera, self.share_scale, self.transparent):
            widget.toggled.connect(lambda *_: self.refresh())

        form = QFormLayout()
        form.addRow("Columns", self.columns)
        form.addRow("Width", self.width)
        form.addRow("Resolution", self.dpi)
        form.addRow("Panel shape (w/h)", self.aspect)
        form.addRow("Labels", self.labels)
        form.addRow("Label corner", self.label_position)
        form.addRow("Gap", self.gap)

        self.preview = QLabel()
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setMinimumWidth(420)
        self.size_note = QLabel()
        self.size_note.setWordWrap(True)

        refresh = QPushButton("Update Preview")
        refresh.clicked.connect(self.refresh)
        save_spec = QPushButton("Save Plan…")
        save_spec.clicked.connect(self.save_spec_dialog)
        export = QPushButton("Save Figure…")
        export.clicked.connect(self.save_dialog)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        buttons.addButton(export, QDialogButtonBox.ButtonRole.ActionRole)
        buttons.addButton(save_spec, QDialogButtonBox.ButtonRole.ActionRole)
        buttons.addButton(refresh, QDialogButtonBox.ButtonRole.ActionRole)

        left = QVBoxLayout()
        left.addWidget(QLabel("<b>Panels</b> (tick, drag to reorder)"))
        left.addWidget(self.panels, 1)
        left.addWidget(self.caption)
        left.addLayout(form)
        left.addWidget(self.share_camera)
        left.addWidget(self.share_scale)
        left.addWidget(self.transparent)
        right = QVBoxLayout()
        right.addWidget(QLabel("<b>Preview</b>"))
        right.addWidget(self.preview, 1)
        right.addWidget(self.size_note)
        body = QHBoxLayout()
        body.addLayout(left, 2)
        body.addLayout(right, 3)
        lay = QVBoxLayout(self)
        lay.addLayout(body, 1)
        lay.addWidget(buttons)
        self.refresh()

    # -- what the user chose
    def chosen(self) -> list:
        out = []
        for i in range(self.panels.count()):
            item = self.panels.item(i)
            if item.checkState() == Qt.CheckState.Checked:
                out.append(item)
        return out

    def layout_for(self, dpi: int | None = None) -> FigureLayout:
        return FigureLayout(
            columns=self.columns.value(),
            width_mm=float(self.width.currentData()),
            dpi=int(dpi or self.dpi.currentData()),
            panel_aspect=float(self.aspect.value()),
            gap_mm=float(self.gap.value()),
            label_style=self.labels.currentData(),
            label_position=self.label_position.currentData(),
            transparent=self.transparent.isChecked(),
            share_camera=self.share_camera.isChecked(),
            share_scale=self.share_scale.isChecked(),
        )

    def panel_list(self) -> list[Panel]:
        panels = []
        for item in self.chosen():
            session = item.data(Qt.ItemDataRole.UserRole)
            source = session.project_path or getattr(session.document.state.source, "path", "")
            panels.append(Panel(source=str(source or ""), caption=item.data(CAPTION) or "",
                                camera=session.camera))  # fmt: skip
        return panels

    def _show_caption(self, item, _previous=None) -> None:
        self.caption.setText((item.data(CAPTION) or "") if item else "")

    def _set_caption(self) -> None:
        item = self.panels.currentItem()
        if item is not None:
            item.setData(CAPTION, self.caption.text())
            self.refresh()

    # -- rendering
    def render_images(self, dpi: int | None = None) -> list[np.ndarray]:
        """Render each chosen tab from the structure it already holds."""
        from dataclasses import replace

        from lumacryst.render.realtime.view import render_image

        layout = self.layout_for(dpi)
        items = self.chosen()
        if not items:
            return []
        size = layout.panel_pixels(len(items))
        scenes = []
        for item in items:
            session = item.data(Qt.ItemDataRole.UserRole)
            data = session.document.data
            scenes.append((build_scene(data, session.style), session.camera))
        if layout.share_scale:
            radius = max(float(scene.camera.radius) for scene, _c in scenes)
            scenes = [(replace(scene, camera=replace(scene.camera, radius=radius)), cam)
                      for scene, cam in scenes]  # fmt: skip
        shared = scenes[0][1] if layout.share_camera else None
        images = []
        for scene, camera in scenes:
            images.append(np.asarray(render_image(
                scene, size=size, camera_state=shared or camera,
                transparent=layout.transparent)))  # fmt: skip
        return images

    def refresh(self) -> bool:
        items = self.chosen()
        if not items:
            self.preview.setText(theme.span("Tick at least one panel."))
            self.size_note.setText("")
            return False
        try:
            self._images = self.render_images(PREVIEW_DPI)
            layout = self.layout_for(PREVIEW_DPI)
            figure = compose(self._images, layout, self.panel_list())
            from matplotlib.backends.backend_agg import FigureCanvasAgg

            canvas = FigureCanvasAgg(figure)
            canvas.draw()
            buffer = np.asarray(canvas.buffer_rgba())
        except (FigureError, ValueError, RuntimeError) as e:
            self.preview.setText(theme.span(str(e), "error"))
            return False
        h, w = buffer.shape[:2]
        image = QImage(buffer.tobytes(), w, h, 4 * w, QImage.Format.Format_RGBA8888)
        self.preview.setPixmap(
            QPixmap.fromImage(image).scaled(
                self.preview.width() or 420,
                self.preview.height() or 360,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )
        final = self.layout_for()
        w_mm, h_mm = final.figure_mm(len(items), any(p.caption for p in self.panel_list()))
        px = final.panel_pixels(len(items))
        self.size_note.setText(theme.span(
            f"{len(items)} panels · {w_mm:.0f} × {h_mm:.0f} mm at {final.dpi} dpi "
            f"({px[0]} × {px[1]} px per panel)"))  # fmt: skip
        return True

    # -- output
    def save_dialog(self) -> str:
        path, _ = QFileDialog.getSaveFileName(self, "Save Figure", "figure.png", SAVE_FILTER)
        return str(self.save(path)) if path else ""

    def save(self, path) -> Path | None:
        items = self.chosen()
        if not items:
            QMessageBox.information(self, "Figure Composer", "Tick at least one panel.")
            return None
        layout = self.layout_for()
        try:
            images = self.render_images()
            written = save(path, images, layout, self.panel_list())
        except (FigureError, ValueError, OSError) as e:
            QMessageBox.warning(self, "Figure Composer", str(e))
            return None
        self.main.statusBar().showMessage(f"Saved {written.name}", 6000)
        return written

    def save_spec_dialog(self) -> str:
        path, _ = QFileDialog.getSaveFileName(self, "Save Figure Plan", "figure.lcfigure",
                                              "Figure plan (*.lcfigure)")  # fmt: skip
        if not path:
            return ""
        written = write_spec(path, FigureSpec(tuple(self.panel_list()), self.layout_for()))
        self.main.statusBar().showMessage(f"Saved {written.name}", 4000)
        return str(written)


CAPTION = Qt.ItemDataRole.UserRole + 1
