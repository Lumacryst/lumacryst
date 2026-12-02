"""Main window (Phase 0): viewport, open files, styles, export, Report a Bug."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pygfx as gfx
from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QAction, QActionGroup, QDesktopServices, QGuiApplication, QKeySequence
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QSizePolicy,
    QToolBar,
    QWidget,
)
from rendercanvas.qt import QRenderWidget

import lumacryst
from lumacryst.core.data import DataCollection
from lumacryst.core.diagnostics import collect, format_markdown
from lumacryst.core.paths import log_dir, redact_home
from lumacryst.gui.bug_dialog import BugReportDialog
from lumacryst.io.readers import FILE_FILTER, ReadError, read_structure
from lumacryst.render.realtime import gpu
from lumacryst.render.realtime.view import SceneGraph, fit_camera, render_image
from lumacryst.visual.build import STYLES, Style, build_scene
from lumacryst.visual.elements import COLOR_SCHEMES

log = logging.getLogger(__name__)

MAX_ATOMS_FOR_SYMMETRY = 3000


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("LumaCryst")
        self.resize(1200, 820)
        self.setAcceptDrops(True)

        self.data: DataCollection | None = None
        self.style_ = Style()

        # --- viewport ------------------------------------------------------------
        self.canvas = QRenderWidget(self, update_mode="ondemand")
        self.setCentralWidget(self.canvas)
        self.renderer = gfx.renderers.WgpuRenderer(self.canvas)
        self.graph = SceneGraph()
        self.camera = gfx.PerspectiveCamera(30, depth_range=None)
        self.controller = gfx.OrbitController(self.camera, register_events=self.renderer)
        self.canvas.request_draw(self._draw)

        self._build_actions()
        self._build_menus()
        self._build_toolbar()
        self.status_label = QLabel("Open a structure file (Ctrl+O) or drop one here.")
        self.statusBar().addWidget(self.status_label, 1)
        if gpu.is_safe_mode():
            self.statusBar().addPermanentWidget(QLabel("Safe mode"))

    # ------------------------------------------------------------------ rendering
    def _draw(self) -> None:
        self.renderer.render(self.graph.root, self.camera)

    def refresh(self, reset_camera: bool = False) -> None:
        if self.data is None:
            return
        rs = build_scene(self.data, self.style_)
        self.graph.set_scene(rs)
        if reset_camera and rs.camera:
            fit_camera(self.camera, rs.camera)
        elif rs.camera:
            self.camera.fov = rs.camera.fov if self.style_.projection == "perspective" else 0
        self.canvas.request_draw()

    def reset_view(self) -> None:
        self.refresh(reset_camera=True)

    # ------------------------------------------------------------------ files
    def open_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Open Structure", "", FILE_FILTER)
        if path:
            self.open_file(path)

    def open_file(self, path: str | Path) -> bool:
        try:
            data = read_structure(path)
        except ReadError as e:
            QMessageBox.warning(self, "Could not open file", str(e))
            return False
        self.data = data
        self.refresh(reset_camera=True)
        name = Path(path).name
        self.setWindowTitle(f"{name} — LumaCryst")
        self.status_label.setText(self._describe(data))
        warning = data.metadata.get("warning")
        if warning:
            self.statusBar().showMessage(warning, 10000)
        return True

    def _describe(self, data: DataCollection) -> str:
        s = data.structure
        parts = [s.formula, f"{len(s)} atoms", f"{len(data.bonds or [])} bonds"]
        if s.has_cell and len(s) <= MAX_ATOMS_FOR_SYMMETRY:
            parts.append(self._space_group(s))
        return "   ·   ".join(p for p in parts if p)

    @staticmethod
    def _space_group(s) -> str:
        try:
            import spglib

            cell = (s.cell, s.to_ase().get_scaled_positions(), s.numbers)
            sg = spglib.get_spacegroup(cell, symprec=1e-3)
            return f"Space group {sg}" if sg else ""
        except Exception:
            return ""

    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        for url in event.mimeData().urls():
            if url.isLocalFile():
                self.open_file(url.toLocalFile())
                break

    # ------------------------------------------------------------------ export
    def export_dialog(self) -> None:
        if self.data is None:
            QMessageBox.information(self, "Export Image", "Open a structure first.")
            return
        dlg = QDialog(self)
        dlg.setWindowTitle("Export Image")
        scale = QComboBox()
        w, h = self.canvas.get_logical_size()
        for k in (1, 2, 4):
            scale.addItem(f"{k}×  ({int(w * k)} × {int(h * k)} px)", k)
        scale.setCurrentIndex(1)
        transparent = QCheckBox("Transparent background")
        form = QFormLayout(dlg)
        form.addRow("Resolution", scale)
        form.addRow("", transparent)
        bb = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        form.addRow(bb)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Image", "structure.png", "PNG image (*.png)"
        )
        if path:
            self.export_image(path, scale.currentData(), transparent.isChecked())

    def export_image(self, path: str | Path, scale: int = 2, transparent: bool = False) -> Path:
        from PIL import Image

        w, h = self.canvas.get_logical_size()
        size = (max(16, int(w * scale)), max(16, int(h * scale)))
        rs = build_scene(self.data, self.style_)
        img = render_image(
            rs, size=size, camera_state=self.camera.get_state(), transparent=transparent
        )
        Image.fromarray(img).save(path)
        self.statusBar().showMessage(f"Saved {Path(path).name} ({size[0]} × {size[1]})", 6000)
        return Path(path)

    # ------------------------------------------------------------------ help
    def report_bug(self) -> BugReportDialog:
        dlg = BugReportDialog(self)
        dlg.load_system_info()
        dlg.open()
        return dlg

    def copy_system_info(self) -> None:
        QGuiApplication.clipboard().setText(redact_home(format_markdown(collect())))
        self.statusBar().showMessage("System information copied to the clipboard", 5000)

    def open_log_folder(self) -> None:
        folder = log_dir()
        folder.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    def about(self) -> None:
        QMessageBox.about(
            self,
            "About LumaCryst",
            f"<h3>LumaCryst {lumacryst.__version__}</h3>"
            "<p>Crystal structure building, visualization and analysis.</p>"
            "<p>BSD-3-Clause · <a href='https://github.com/Lumacryst/lumacryst'>"
            "github.com/Lumacryst/lumacryst</a></p>",
        )

    # ------------------------------------------------------------------ style
    def set_style(self, **changes) -> None:
        fields = {**self.style_.__dict__, **changes}
        self.style_ = Style(**fields)
        self.refresh()

    # ------------------------------------------------------------------ UI setup
    def _action(self, text, slot, shortcut=None, checkable=False, checked=False) -> QAction:
        a = QAction(text, self)
        if shortcut:
            a.setShortcut(QKeySequence(shortcut))
        a.setCheckable(checkable)
        if checkable:
            a.setChecked(checked)
            a.toggled.connect(slot)
        else:
            a.triggered.connect(slot)
        return a

    def _build_actions(self) -> None:
        self.act_open = self._action("&Open…", self.open_dialog, QKeySequence.StandardKey.Open)
        self.act_export = self._action("&Export Image…", self.export_dialog, "Ctrl+E")
        self.act_quit = self._action("&Quit", self.close, QKeySequence.StandardKey.Quit)
        self.act_reset = self._action("&Reset View", self.reset_view, "R")
        self.act_cell = self._action(
            "Show Unit &Cell", lambda on: self.set_style(show_cell=on), checkable=True, checked=True
        )
        self.act_bonds = self._action(
            "Show &Bonds", lambda on: self.set_style(show_bonds=on), checkable=True, checked=True
        )
        self.act_ortho = self._action(
            "&Orthographic Projection",
            lambda on: self.set_style(projection="orthographic" if on else "perspective"),
            "O",
            checkable=True,
        )
        self.act_bug = self._action("Report a &Bug…", self.report_bug)
        self.act_sysinfo = self._action("Copy &System Information", self.copy_system_info)
        self.act_logs = self._action("Open &Log Folder", self.open_log_folder)
        self.act_about = self._action("&About LumaCryst", self.about)

    def _radio_menu(self, menu, title, options, current, apply):
        sub = menu.addMenu(title)
        group = QActionGroup(self)
        for opt in options:
            a = QAction(
                opt.replace("-", " ").title() if opt.islower() else opt, self, checkable=True
            )
            a.setChecked(opt == current)
            a.triggered.connect(lambda _=False, o=opt: apply(o))
            group.addAction(a)
            sub.addAction(a)
        return sub

    def _build_menus(self) -> None:
        mb = self.menuBar()
        m = mb.addMenu("&File")
        m.addActions([self.act_open, self.act_export])
        m.addSeparator()
        m.addAction(self.act_quit)

        v = mb.addMenu("&View")
        self._radio_menu(v, "&Style", STYLES, self.style_.mode, lambda o: self.set_style(mode=o))
        self._radio_menu(
            v,
            "&Colours",
            sorted(COLOR_SCHEMES),
            self.style_.color_scheme,
            lambda o: self.set_style(color_scheme=o),
        )
        v.addSeparator()
        v.addActions([self.act_cell, self.act_bonds, self.act_ortho])
        v.addSeparator()
        v.addAction(self.act_reset)

        h = mb.addMenu("&Help")
        h.addAction(self.act_bug)
        h.addActions([self.act_sysinfo, self.act_logs])
        h.addSeparator()
        h.addAction(self.act_about)

    def _build_toolbar(self) -> None:
        tb = QToolBar("Main", self)
        tb.setMovable(False)
        tb.addActions([self.act_open, self.act_export, self.act_reset])
        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        tb.addWidget(spacer)
        tb.addAction(self.act_bug)
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, tb)


def snapshot_widget(window: MainWindow) -> np.ndarray:
    """Grab the window as an RGBA array (used for screenshots and tests)."""
    from PySide6.QtGui import QImage

    img = window.grab().toImage().convertToFormat(QImage.Format.Format_RGBA8888)
    ptr = img.constBits()
    return np.array(ptr, dtype=np.uint8).reshape(img.height(), img.width(), 4).copy()
