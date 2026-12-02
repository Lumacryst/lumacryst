"""Main window: ribbon toolbar, viewport, menus. All actions come from the command registry."""

from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path

import numpy as np
import pygfx as gfx
from PySide6.QtCore import QUrl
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
    QVBoxLayout,
    QWidget,
)
from rendercanvas.qt import QRenderWidget

import lumacryst
from lumacryst.commands.catalog import build_registry
from lumacryst.commands.context import context_for
from lumacryst.core.data import DataCollection
from lumacryst.core.diagnostics import collect, format_markdown
from lumacryst.core.paths import log_dir, redact_home
from lumacryst.gui import iconset
from lumacryst.gui.bug_dialog import BugReportDialog
from lumacryst.gui.ribbon import Ribbon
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

        # --- commands -------------------------------------------------------------
        self.registry = build_registry()
        self._bind_handlers()
        self._build_command_actions()

        # --- ribbon + viewport ------------------------------------------------------
        central = QWidget(self)
        self.canvas = QRenderWidget(central, update_mode="ondemand")
        self.ribbon = self._build_ribbon()
        col = QVBoxLayout(central)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(0)
        col.addWidget(self.ribbon)
        col.addWidget(self.canvas, 1)
        self.setCentralWidget(central)
        self.renderer = gfx.renderers.WgpuRenderer(self.canvas)
        self.graph = SceneGraph()
        self.camera = gfx.PerspectiveCamera(30, depth_range=None)
        self.controller = gfx.OrbitController(self.camera, register_events=self.renderer)
        self.canvas.request_draw(self._draw)

        self._build_menus()
        self.status_label = QLabel("Open a structure file (Ctrl+O) or drop one here.")
        self.statusBar().addWidget(self.status_label, 1)
        if gpu.is_safe_mode():
            self.statusBar().addPermanentWidget(QLabel("Safe mode"))
        self.update_commands()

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
        self.update_commands()
        name = Path(path).name
        self.setWindowTitle(f"{name} — LumaCryst")
        self.status_label.setText(self._describe(data))
        warning = data.metadata.get("warning")
        if warning:
            self.statusBar().showMessage(warning, 10000)
        return True

    def _describe(self, data: DataCollection) -> str:
        s = data.structure
        kind = context_for(data).kind
        parts = [s.formula, f"{len(s)} atoms", kind, f"{len(data.bonds or [])} bonds"]
        if s.has_cell and len(s) <= MAX_ATOMS_FOR_SYMMETRY:
            parts.append(self._space_group(s))
        return "   ·   ".join(p for p in parts if p)

    @staticmethod
    def _space_group(s) -> str:
        try:
            import warnings

            import spglib

            cell = (s.cell, s.to_ase().get_scaled_positions(), s.numbers)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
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

    # ------------------------------------------------------------------ style & view
    def set_style(self, **changes) -> None:
        fields = {**self.style_.__dict__, **changes}
        self.style_ = Style(**fields)
        self.refresh()
        self._sync_checks()

    def view_along(self, axis: int) -> None:
        """Look along lattice vector a (0), b (1) or c (2), with that axis pointing at you."""
        if self.data is None or not self.data.structure.has_cell:
            return
        rs = build_scene(self.data, self.style_)
        cell = self.data.structure.cell
        direction = -cell[axis] / np.linalg.norm(cell[axis])
        up_vec = cell[2] if axis != 2 else cell[1]
        up = up_vec / np.linalg.norm(up_vec)
        spec = replace(rs.camera, view_dir=tuple(direction), up=tuple(up))
        fit_camera(self.camera, spec)
        self.canvas.request_draw()

    # ------------------------------------------------------------------ commands
    def _bind_handlers(self) -> None:
        r = self.registry
        r.bind("file.open", self.open_dialog)
        r.bind("file.export_image", self.export_dialog)
        r.bind("view.reset", self.reset_view)
        r.bind("help.report_bug", self.report_bug)
        for mode in STYLES:
            r.bind(f"view.style.{mode}", lambda _c=True, m=mode: self.set_style(mode=m))
        r.bind("view.cell", lambda on: self.set_style(show_cell=on))
        r.bind("view.bonds", lambda on: self.set_style(show_bonds=on))
        r.bind(
            "view.ortho",
            lambda on: self.set_style(projection="orthographic" if on else "perspective"),
        )
        for i, name in enumerate("abc"):
            r.bind(f"view.along_{name}", lambda i=i: self.view_along(i))

    def _build_command_actions(self) -> None:
        self.actions: dict[str, QAction] = {}
        exclusive: dict[str, QActionGroup] = {}
        for cmd in self.registry:
            a = QAction(iconset.icon(cmd.icon), cmd.title, self)
            if cmd.shortcut:
                a.setShortcut(QKeySequence(cmd.shortcut))
            a.setCheckable(cmd.checkable)
            if cmd.exclusive:
                exclusive.setdefault(cmd.exclusive, QActionGroup(self)).addAction(a)
            a.triggered.connect(lambda checked=False, cid=cmd.id: self._run(cid, checked))
            self.addAction(a)  # shortcuts work even when the ribbon is collapsed
            self.actions[cmd.id] = a

    def _run(self, command_id: str, checked: bool = False) -> None:
        cmd = self.registry[command_id]
        if cmd.handler is None:
            if cmd.planned:
                title = cmd.title.replace("&&", "&")
                self.statusBar().showMessage(
                    f"{title} is coming in a future version (feature {cmd.planned}).", 6000
                )
                if cmd.checkable:
                    self.actions[command_id].setChecked(False)
            return
        log.debug("command %s", command_id)
        if cmd.checkable:
            cmd.handler(checked)
        else:
            cmd.handler()
        self.update_commands()

    def update_commands(self) -> None:
        """Enable or disable every tool for the current context, with reasons."""
        ctx = context_for(self.data)
        for cid, (ok, reason) in self.registry.availability(ctx).items():
            cmd = self.registry[cid]
            a = self.actions[cid]
            a.setEnabled(ok)
            shortcut = f" <span style='color:#888'>({cmd.shortcut})</span>" if cmd.shortcut else ""
            tip = f"<b>{cmd.title.replace('&&', '&amp;')}</b>{shortcut}<br>{cmd.tooltip}"
            if not ok:
                tip += f"<br><i style='color:#b35c00'>{reason}</i>"
            elif cmd.planned:
                tip += f"<br><i style='color:#7a8190'>Coming soon (feature {cmd.planned})</i>"
            a.setToolTip(tip)
            a.setStatusTip(reason or cmd.tooltip)
        self._sync_checks()

    def _sync_checks(self) -> None:
        if not hasattr(self, "actions"):
            return
        st = self.style_
        for mode in STYLES:
            self.actions[f"view.style.{mode}"].setChecked(st.mode == mode)
        self.actions["view.cell"].setChecked(st.show_cell)
        self.actions["view.bonds"].setChecked(st.show_bonds)
        self.actions["view.ortho"].setChecked(st.projection == "orthographic")

    # ------------------------------------------------------------------ UI setup
    def _plain_action(self, text, slot, shortcut=None) -> QAction:
        a = QAction(text, self)
        if shortcut:
            a.setShortcut(QKeySequence(shortcut))
        a.triggered.connect(slot)
        return a

    def _build_menus(self) -> None:
        A = self.actions
        mb = self.menuBar()
        m = mb.addMenu("&File")
        m.addActions([A["file.open"], A["file.save"], A["file.export_image"]])
        m.addSeparator()
        m.addAction(self._plain_action("&Quit", self.close, QKeySequence.StandardKey.Quit))

        e = mb.addMenu("&Edit")
        e.addActions([A["edit.undo"], A["edit.redo"]])

        v = mb.addMenu("&View")
        layout = self.registry.layout()
        for group, cmds in layout["View"].items():
            for c in cmds:
                v.addAction(A[c.id])
            if group == "Style":
                colours = v.addMenu("&Colours")
                cg = QActionGroup(self)
                for scheme in sorted(COLOR_SCHEMES):
                    ca = QAction(scheme.upper() if len(scheme) <= 4 else scheme.title(), self)
                    ca.setCheckable(True)
                    ca.setChecked(scheme == self.style_.color_scheme)
                    ca.triggered.connect(lambda _=False, s=scheme: self.set_style(color_scheme=s))
                    cg.addAction(ca)
                    colours.addAction(ca)
            v.addSeparator()
        v.addAction(A["view.reset"])

        tools = mb.addMenu("&Tools")
        for tab in ("Build", "Surface", "Analyze", "Electronic", "Dynamics", "Render"):
            sub = tools.addMenu(tab)
            for i, cmds in enumerate(layout.get(tab, {}).values()):
                if i:
                    sub.addSeparator()
                sub.addActions([A[c.id] for c in cmds])

        h = mb.addMenu("&Help")
        h.addAction(A["help.report_bug"])
        h.addAction(self._plain_action("Copy &System Information", self.copy_system_info))
        h.addAction(self._plain_action("Open &Log Folder", self.open_log_folder))
        h.addSeparator()
        h.addAction(self._plain_action("&About LumaCryst", self.about))

    def _build_ribbon(self) -> Ribbon:
        ribbon = Ribbon(self)
        for tab, groups in self.registry.layout().items():
            ribbon.add_tab(tab)
            for group, cmds in groups.items():
                for c in cmds:
                    ribbon.add_action(tab, group, self.actions[c.id], c.size)
        return ribbon


def snapshot_widget(window: MainWindow) -> np.ndarray:
    """Grab the window as an RGBA array (used for screenshots and tests)."""
    from PySide6.QtGui import QImage

    img = window.grab().toImage().convertToFormat(QImage.Format.Format_RGBA8888)
    ptr = img.constBits()
    return np.array(ptr, dtype=np.uint8).reshape(img.height(), img.width(), 4).copy()
