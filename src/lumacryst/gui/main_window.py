"""Main window: ribbon toolbar, viewport, menus. All actions come from the command registry."""

from __future__ import annotations

import contextlib
import logging
import time
from dataclasses import replace
from pathlib import Path
from typing import ClassVar

import numpy as np
import pygfx as gfx
from PySide6.QtCore import QEvent, QPoint, Qt, QTimer, QUrl
from PySide6.QtGui import (
    QAction,
    QActionGroup,
    QDesktopServices,
    QFontDatabase,
    QGuiApplication,
    QKeySequence,
)
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QTabBar,
    QVBoxLayout,
    QWidget,
)
from rendercanvas.qt import QRenderWidget

import lumacryst
from lumacryst.builders.crystals import BuildError
from lumacryst.commands.catalog import build_registry
from lumacryst.commands.context import context_for
from lumacryst.core.data import DataCollection
from lumacryst.core.diagnostics import collect, format_markdown
from lumacryst.core.i18n import tr
from lumacryst.core.paths import log_dir, redact_home
from lumacryst.gui import iconset, theme
from lumacryst.gui.adsorption_panel import AdsorptionPanel
from lumacryst.gui.bug_dialog import BugReportDialog
from lumacryst.gui.builder_dialogs import BulkDialog, CleaveDialog, SurfaceDialog
from lumacryst.gui.dialogs import exec_modal, window_modal
from lumacryst.gui.isosurface_panel import IsosurfacePanel
from lumacryst.gui.ribbon import Ribbon
from lumacryst.gui.session import Session
from lumacryst.io.readers import ReadError, file_filter
from lumacryst.io.writers import WriteError, guess_write_format, save_filter, write_structure
from lumacryst.pipeline.document import Document
from lumacryst.pipeline.steps import (
    AddAdsorbate,
    BuildInterface,
    CleaveSlab,
    DeleteAtoms,
    FixAtoms,
    FixLayers,
    GrainBoundary,
    OrientCrystal,
    ProcessTrajectory,
    Roll,
    SetElement,
    SetRecoil,
    SetVacuum,
    SetVelocities,
    StackWith,
    Step,
    StepError,
    Supercell,
    TidyCell,
    TransformAtoms,
    Twist,
    Wrap,
)
from lumacryst.render.realtime import gpu
from lumacryst.render.realtime.view import SceneGraph, fit_camera, render_image
from lumacryst.visual.build import (
    REMEMBERED_FIELDS,
    SOLID_FROM_ATOMS,  # from this many atoms a structure opens space-filling
    STYLES,
    Style,
    build_scene,
    first_style,
    remembered,
    style_from_settings,
)
from lumacryst.visual.elements import COLOR_SCHEMES

log = logging.getLogger(__name__)
#: How long the mouse rests on an atom before the status bar names it (in ms).
HOVER_MS = 500
#: Seconds after the last turn of the wheel during which the view counts as being
#: zoomed, so a running job's picture waits.
WHEEL_QUIET = 0.35

MAX_ATOMS_FOR_SYMMETRY = 3000
#: How often the window looks at a trajectory scan still running (ms). Often
#: enough that the count looks live, seldom enough to cost nothing.
_INDEX_POLL_MS = 250

#: How much a frame's size may change before the camera frames it again (M01).
RESHAPE_TOLERANCE = 0.25


def _open_document(path, report):
    """Read a file for the background loader, reporting progress while it indexes.

    ``background=True`` means a trajectory comes back once its first frames are
    readable: the worker finishes in moments however large the file is, and the scan
    for the remaining frames goes on behind the window (see
    :meth:`MainWindow._follow_indexing`).
    """
    report(0, 0, "Opening")
    return Document.open(path, progress=report, background=True)


def _extent_of(structure) -> np.ndarray | None:
    """The size of a structure along x, y and z (its cell when it has one)."""
    if structure is None or len(structure) == 0:
        return None
    if structure.has_cell:
        return np.abs(np.asarray(structure.cell, float)).sum(axis=0)
    positions = np.asarray(structure.positions, float)
    return positions.max(axis=0) - positions.min(axis=0)


def _shape_changed(before, after, tolerance: float = RESHAPE_TOLERANCE) -> bool:
    """True when a frame is a different enough size that the view should be reset."""
    if before is None or after is None:
        return before is not after
    before, after = np.asarray(before, float), np.asarray(after, float)
    scale = np.maximum(np.maximum(before, after), 1e-6)
    return bool(np.any(np.abs(after - before) / scale > tolerance))


#: What Export Image offers. "drawing" in a filter's name means vector art; the
#: plain PDF is the same picture as the PNG, on a page. PDF first: the owner's
#: default (21 Dec). No commas in the names: some desktop dialogs split on them.
EXPORT_FILTERS = (
    "PDF image (*.pdf);;PNG image (*.png);;JPEG image (*.jpg);;TIFF image (*.tif);;"
    "SVG vector drawing (*.svg);;PDF vector drawing (*.pdf);;EPS vector drawing (*.eps)"
)
EXPORT_DEFAULT = "PDF image (*.pdf)"


class MainWindow(QMainWindow):
    #: Every window this one opened (A08). Qt frees a parentless window as soon as
    #: nothing refers to it, so the references live here and go when a window closes.
    _windows: ClassVar[list[MainWindow]] = []

    def __init__(self):
        super().__init__()
        self.setWindowTitle("LumaCryst")
        self.resize(*opening_size())
        self.setAcceptDrops(True)

        self.document: Document | None = None
        #: The Python console (O01), built when it is first opened.
        self.console = None
        #: The pipeline editor (O02), likewise.
        self.pipeline_panel = None
        #: Why the last quiet step was refused (the console reads this).
        self.last_step_error: str | None = None
        self.selection: set[int] = set()
        self.style_ = style_from_settings(first_style())
        self._warned: set[str] = set()  # scene warnings already shown
        #: Project file (A07) the session was opened from or saved to, and what it held.
        self.project_path: Path | None = None
        self._clean: tuple | None = None  # (pipeline state, style) when last saved/opened
        self._title = ""
        #: Ask before discarding unsaved work (tests switch it off).
        self.confirm_discard = True
        self._press: tuple[float, float, int] | None = None
        self.adsorption: AdsorptionPanel | None = None
        self.interstitial = None  # InterstitialPanel, made when first asked for
        self._manip: dict | None = None  # a selection being moved with the mouse
        #: A surface mesh drawn over the structure it was built from (E16).
        self._surface: dict | None = None
        self._dislocations: dict | None = None
        #: A frame being fetched from slow storage on a worker (see _fetch_frame_first).
        self._frame_fetch: dict | None = None
        #: "box" or "lasso" while one of the region tools is on, else None.
        self.region_mode: str | None = None
        #: The region being dragged: {"points": [...], "modifiers": (...), "pane": i}.
        self._region: dict | None = None
        self.scene_panel = None
        self.structure_id_panel = None
        self.salt_window = None
        self.clusters_window = None
        self.cascade_window = None
        self.phonon_window = None
        self.fermi_window = None
        self.unfold_window = None
        self.symmetry_elements_window = None
        self.strain_window = None
        self.iso_panel: IsosurfacePanel | None = None
        self._live_render = None  # gui.live_render.LiveRender, made when first used
        #: Atoms the idle showcase is pointing at (drawn lit, the rest dimmed), or None.
        self.spotlight: set[int] | None = None
        self.electronic_window = None
        self._layout_group = None
        self.brillouin_window = None
        self.vasp_window = None
        self.slices_window = None
        self.magnetism_window = None
        self.potential_window = None
        self.eos_window = None
        self.elastic_window = None
        self.thermo_window = None
        self.measure_panel = None
        self.symmetry_window = None
        self.distribution_window = None
        from lumacryst.gui.spacegroup import SpaceGroupLookup

        #: Works out space groups off the GUI thread (see :meth:`_space_group`).
        self._spacegroup = SpaceGroupLookup(self)
        self._spacegroup.found.connect(self._space_group_found)
        self.display_dialog = None
        self.rdf_window = None
        self.diffraction_window = None
        self.plots_window = None
        self.optical_window = None
        self.wulff_window = None
        #: Trajectory lines (E15): whether they are drawn, and the cached paths.
        self.show_trails = False
        self._trails = None
        self.trail_smoothing = 1
        self.stm_window = None
        self.coverage_window = None
        self.coordination_window = None
        self.polyhedra_window = None
        self.valence_window = None
        self.alignment_window = None
        self.wavefunction_window = None
        self.properties_window = None
        self.compare_window = None
        self.msd_window = None
        self._selection_order: list[int] = []
        #: For atoms selected by a click: the periodic image(s) that were clicked, as
        #: positions. Only those images are highlighted, and a lattice plane through
        #: the selection passes through them (a corner atom is one atom drawn eight
        #: times; which corner was meant is only known from the click).
        self._picked: dict[int, list[np.ndarray]] = {}
        #: Atoms not drawn (E11); display only, forgotten when the atom count changes.
        self.hidden: set[int] = set()
        #: Hide and Show All, to undo and redo: (hidden before, hidden after, the
        #: document's undo depth when it was done, label). They are not edits of the
        #: structure, so the document's history does not hold them.
        self._view_undo: list[tuple[set[int], set[int], int, str]] = []
        self._view_redo: list[tuple[set[int], set[int], int, str]] = []
        #: (structure, mode, align) drawn behind this one for comparison (E13).
        #: View state like the selection: not undoable, not saved.
        self.reference: tuple | None = None
        #: G09: "single", "two" or "four". View state, like the selection.
        self.layout_name = "single"
        self.pane_cameras: list = []
        self._pane_rects: list = []
        #: (viewport, controller) per pane, made once and reused (see _pane_control).
        self._pane_controls: list = []
        self.active_pane = 0
        #: Projection of each pane; a pane can have its own (Orthographic acts on one).
        self.pane_projection: list[str] = []
        self._pathtrace = None
        #: The active document tab (None when no structure is open).
        self._session: Session | None = None

        # --- commands -------------------------------------------------------------
        self.registry = build_registry()
        self._bind_handlers()
        self._bind_plugin_tools()
        self._build_command_actions()

        # --- ribbon + viewport ------------------------------------------------------
        central = QWidget(self)
        self.canvas = QRenderWidget(central, update_mode="ondemand")
        self.ribbon = self._build_ribbon()
        col = QVBoxLayout(central)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(0)
        col.addWidget(self.ribbon)
        self.doc_tabs = self._build_doc_tabs(central)
        col.addWidget(self.doc_tabs)
        col.addWidget(self.canvas, 1)
        # what the window shows when no structure is open (gui.welcome)
        from lumacryst.gui.welcome import WelcomePage

        self._welcome_forced = False
        self.welcome = WelcomePage(self)
        self.welcome.hide()
        col.addWidget(self.welcome, 1)
        from lumacryst.gui.timeline import Timeline

        self.timeline = Timeline(central)
        self.timeline.setVisible(False)
        self.timeline.frame_changed.connect(self.set_frame)
        self.timeline.play_button.toggled.connect(
            lambda on: self.actions["dyn.play"].setChecked(on)
        )
        col.addWidget(self.timeline)
        self.setCentralWidget(central)
        self.renderer = gfx.renderers.WgpuRenderer(self.canvas)
        self.graph = SceneGraph()
        self.camera = gfx.PerspectiveCamera(30, depth_range=None)
        self.graph.attach_camera(self.camera)
        self.controller = gfx.OrbitController(self.camera, register_events=self.renderer)
        self.renderer.add_event_handler(self._on_pointer, "pointer_down", "pointer_up")
        self.renderer.add_event_handler(self._on_key, "key_down")
        self.renderer.add_event_handler(self._on_move, "pointer_move")
        # The double-click comes from the canvas: pygfx makes its own only when both
        # clicks hit the same object, and the first click redraws the selected atom as
        # a new one, so double-clicking an atom never centred the view (24 Dec).
        self.canvas.add_event_handler(self._on_double, "double_click")
        self.renderer.add_event_handler(self._on_wheel, "wheel")
        self.renderer.add_event_handler(lambda _e: self._end_hover(), "pointer_leave")
        # a relaxation's pictures wait while the view is being turned (_relax_moved)
        self._held = False
        self._wheel_at = 0.0
        self._picture_waiting = False
        self._picture_timer = QTimer(self)
        self._picture_timer.setSingleShot(True)
        self._picture_timer.setInterval(int(WHEEL_QUIET * 1000) + 50)
        self._picture_timer.timeout.connect(self._show_waiting_picture)
        # the atom under a resting mouse, in the status bar (_hover)
        self._hover_point: tuple[float, float] | None = None
        self._hover_text = ""
        self._hover_timer = QTimer(self)
        self._hover_timer.setSingleShot(True)
        self._hover_timer.setInterval(HOVER_MS)
        self._hover_timer.timeout.connect(self._hover)
        self.canvas.request_draw(self._draw)
        # view commands glide to the new view instead of jumping (gui.camera_glide)
        from lumacryst.gui.camera_glide import Glide

        self.glide = Glide(self)

        self._build_menus()
        self.show_menu_bar(self.menu_bar_wanted(), remember=False)
        self.status_label = QLabel("Open a structure file (Ctrl+O) or drop one here.")
        self.statusBar().addWidget(self.status_label, 1)
        self.selection_label = QLabel("")
        self.statusBar().addPermanentWidget(self.selection_label)
        # A background calculation of the tab that is showing (Quick Relax, I08).
        self._plane_preview = None  # a lattice plane shown before it is added
        self._jobs: dict = {}  # Session -> _JobRecord
        self._reports: dict = {}  # Session -> the last relax report of that tab
        self._old_jobs: list = []  # stopped jobs still finishing their last step
        self._sqs_jobs: dict = {}  # Session -> SqsJob (does not lock the tab)
        self._sqs_results: dict = {}  # Session -> the candidates of its last search
        # unsaved tabs are written where a crash cannot lose them (R31)
        from lumacryst.io import recovery

        self._autosave = recovery.Autosave()
        self._autosave_timer = QTimer(self)
        self._autosave_timer.setInterval(recovery.EVERY * 1000)
        self._autosave_timer.timeout.connect(self.autosave)
        self._autosave_timer.start()
        # and a few seconds after each change, so an edit made just before a crash is
        # kept too (only every two minutes, a tab killed soon after an edit was lost)
        self._autosave_soon = QTimer(self)
        self._autosave_soon.setSingleShot(True)
        self._autosave_soon.setInterval(recovery.SOON * 1000)
        self._autosave_soon.timeout.connect(self.autosave)
        # the heavy libraries load in the background once the window is up, so the
        # first VASP Inputs or Bulk Crystal opens at once (gui.warmup)
        from lumacryst.gui import warmup

        QTimer.singleShot(warmup.DELAY_MS, warmup.start)
        # the idle showcase: the structure turns, with captions, when left alone
        from lumacryst.gui.showcase import Showcase

        self.showcase = Showcase(self)
        # what the window was doing when it stops answering, in the log (gui.stall_watch)
        from lumacryst.gui import stall_watch

        self.stall_watch = stall_watch.StallWatch(self) if stall_watch.enabled() else None
        # a note in the corner when a long background job ends (gui.toasts)
        from lumacryst.gui.toasts import Toasts

        self.toasts = Toasts(self)
        self._job_clock = QTimer(self)  # the elapsed time of a search, once a second
        self._job_clock.setInterval(1000)
        self._job_clock.timeout.connect(self._show_job)
        self.job_box = QWidget()
        row = QHBoxLayout(self.job_box)
        row.setContentsMargins(0, 0, 0, 0)
        self.job_label = QLabel("")
        self.job_bar = QProgressBar()
        self.job_bar.setFixedWidth(140)
        self.job_bar.setTextVisible(False)
        self.job_stop = QPushButton("Stop")
        self.job_stop.setToolTip("Stop the relaxation and keep the structure it has reached")
        self.job_stop.clicked.connect(lambda: self.stop_job())
        self.job_report = QPushButton("Relax Report")
        self.job_report.setToolTip("What the last relaxation of this tab did")
        self.job_report.clicked.connect(self.show_relax_report)
        self.job_sqs = QPushButton("SQS Candidates")
        self.job_sqs.setToolTip("The structures the last SQS search of this tab found")
        self.job_sqs.clicked.connect(lambda: self.show_sqs_results())
        for widget in (self.job_label, self.job_bar, self.job_stop, self.job_report,
                       self.job_sqs):  # fmt: skip
            row.addWidget(widget)
        self.statusBar().addPermanentWidget(self.job_box)
        self.job_box.hide()
        # Qt lays the status bar out again when a widget in it changes height (the job
        # box does), and that shows the structure's line again *under* a message that
        # is up: two texts on top of each other. Put it right after each layout.
        self.statusBar().installEventFilter(self)
        if gpu.is_safe_mode():
            self.statusBar().addPermanentWidget(QLabel("Safe mode"))
        self.update_commands()
        self._draw_empty()  # the canvas starts in the colour the user chose
        self._sync_welcome()

    # ------------------------------------------------------------------ document
    @property
    def data(self) -> DataCollection | None:
        return self.document.data if self.document else None

    @data.setter
    def data(self, value: DataCollection | None) -> None:
        """Scripts: show ``value`` in the current tab (None closes every tab)."""
        if value is None:
            self.close_all_tabs()
            return
        self.activate(Document.from_data(value), value.structure.formula if value.structure
                      else "structure", new_tab=self._session is None)  # fmt: skip

    @property
    def _n_atoms(self) -> int:
        return getattr(self, "_atoms_before", 0)

    def _group_layout_actions(self) -> None:
        """One, two and four views are one choice, so make them one radio group.

        They were three independent checkboxes: all three could be lit at once,
        and unchecking the active one did nothing at all (the handler ignored
        the off case), so the button went dark while the layout stayed split.
        An exclusive QActionGroup is the Qt way to say "pick exactly one", and
        it also stops a user unchecking their way into no layout.
        """
        from PySide6.QtGui import QActionGroup

        # Called from update_commands, which first runs once the command
        # dictionary exists; before that `self.actions` is still Qt's own method.
        if getattr(self, "_layout_group", None) is not None:
            return
        if not isinstance(getattr(self, "actions", None), dict):
            return
        group = QActionGroup(self)
        group.setExclusive(True)
        for name in ("single", "two", "four"):
            action = self.actions.get(f"view.viewports.{name}")
            if action is not None:
                group.addAction(action)
        self._layout_group = group
        self._show_layout_choice()

    def _show_layout_choice(self) -> None:
        """Light the action for the layout actually in force.

        ``set_layout`` runs during __init__, before the window replaces Qt's own
        ``actions()`` method with its command dictionary, so this has to cope
        with being called before there is anything to light.
        """
        if not isinstance(getattr(self, "actions", None), dict):
            return
        for name in ("single", "two", "four"):
            action = self.actions.get(f"view.viewports.{name}")
            if action is None:
                continue
            want = name == self.layout_name
            if action.isChecked() != want:
                action.blockSignals(True)  # reflecting the state, not asking for one
                action.setChecked(want)
                action.blockSignals(False)

    def set_layout(self, name: str) -> None:
        """One, two or four views of the same structure (G09).

        Each pane has a camera and a controller of its own, so a pane is turned,
        moved and zoomed on its own like the single view. The first pane is the view
        the user was already working in and the others look down the lattice
        vectors. Going back to one view keeps the view of the pane that was active.
        The layout belongs to the tab: another tab has its own, and a new one starts
        with a single view. View state, like the selection: not undoable, not saved.
        """
        from lumacryst.gui import viewports

        if name not in viewports.LAYOUTS:
            return
        kept = self.active_projection()
        if self.pane_cameras and 0 < self.active_pane < len(self.pane_cameras):
            # the single view carries on from the pane the user was working in
            self.camera.set_state(self.pane_cameras[self.active_pane].get_state())
        self.layout_name = name
        self._show_layout_choice()
        self.active_pane = 0
        if kept != self.style_.projection:  # the pane kept had its own projection
            self.style_ = replace(self.style_, projection=kept)
            self.remember_style()
        self._build_panes()
        self._sync_checks()
        self.canvas.update()
        self.canvas.request_draw()
        if name != "single":
            self.note_use("G09")

    def _build_panes(self) -> None:
        """Make the cameras and controllers of the current layout.

        Every pane is framed the way the single view is framed, by the scene's own
        camera description (``fit_camera``): the same code for a perspective and an
        orthographic view. An earlier version aimed the panes itself from the main
        camera's distance to the structure, which is zero for an orthographic camera
        (it sits at the centre), and blanked the first pane for good by asking a
        camera to look at the point it stood on.
        """
        from lumacryst.gui import viewports

        self.pane_cameras, self.pane_projection = [], []
        for _viewport, controller in self._pane_controls:
            _detach_cameras(controller)
            controller.enabled = False
        if self.layout_name == "single":
            self.controller.enabled = self.region_mode is None
            return
        self.controller.enabled = False  # the panes' own controllers take over
        boxes = self._pane_boxes()
        for index in range(len(viewports.panes_for(self.layout_name, self._cell()))):
            camera = self.camera if index == 0 else _copy_camera(self.camera)
            spec = self._pane_spec(index) if index > 0 else None
            if spec is not None:
                fit_camera(camera, spec)
            self.pane_cameras.append(camera)
            self.pane_projection.append(self.style_.projection)
            _viewport, controller = self._pane_control(index, boxes[index])
            controller.target = None  # the camera's own: the point fit_camera framed
            controller.add_camera(camera)
            controller.enabled = self.region_mode is None
        self.active_pane = min(self.active_pane, len(self.pane_cameras) - 1)

    def _cell(self):
        if self.data is None or self.data.structure is None:
            return None
        structure = self.data.structure
        return structure.cell if structure.has_cell else None

    def _pane_spec(self, index: int, projection: str | None = None):
        """How pane ``index`` is framed to begin with: the first like the single view,
        the others down the lattice vectors. None when there is nothing to frame."""
        from lumacryst.gui import viewports

        scene = self.graph.render_scene
        spec = scene.camera if scene is not None else None
        if spec is None:
            return None
        if projection is not None:
            spec = replace(spec, projection=projection)
        panes = viewports.panes_for(self.layout_name, self._cell())
        if index <= 0 or index >= len(panes):
            return spec
        where = viewports.direction_for(panes[index].down, self._cell())
        if where is None:
            return spec
        return replace(spec, view_dir=tuple(float(x) for x in where[0]),
                       up=tuple(float(x) for x in where[1]))  # fmt: skip

    @property
    def active_camera(self):
        """The camera the view commands act on: the active pane's in a split view
        (the one outlined in blue), the only one otherwise."""
        if self.pane_cameras and 0 <= self.active_pane < len(self.pane_cameras):
            return self.pane_cameras[self.active_pane]
        return self.camera

    def active_projection(self) -> str:
        """ "orthographic" or "perspective": the active pane's own in a split view."""
        if self.pane_cameras and 0 <= self.active_pane < len(self.pane_projection):
            return self.pane_projection[self.active_pane]
        return self.style_.projection

    def set_projection(self, projection: str) -> None:
        """Orthographic or perspective. In a split view only the active pane changes;
        the other panes keep theirs."""
        if not self.pane_cameras or self.layout_name == "single":
            self.set_style(projection=projection)
            return
        self.pane_projection[self.active_pane] = projection
        self.refresh()
        self._sync_checks()

    def _active_size(self) -> tuple[float, float]:
        """Logical size of what the active camera draws into: its pane, or the view."""
        if self.pane_cameras and self.layout_name != "single":
            boxes = self._pane_boxes()
            if 0 <= self.active_pane < len(boxes):
                _x, _y, w, h = boxes[self.active_pane]
                return float(w), float(h)
        w, h = self.canvas.get_logical_size()
        return float(w), float(h)

    def _pane_boxes(self) -> list[tuple[int, int, int, int]]:
        """Where the panes are, in the logical pixels pointer events come in."""
        from lumacryst.gui import viewports

        width, height = self.canvas.get_logical_size()
        return viewports.rects(self.layout_name, int(width), int(height))

    def _pane_control(self, index: int, box):
        """The viewport and controller of pane ``index``, made once and reused.

        pygfx cannot take a controller's event handlers off a renderer again, so
        making new ones at every change of layout would leave the old ones
        listening; at most four are ever made."""
        import pygfx as gfx

        while len(self._pane_controls) <= index:
            viewport = gfx.Viewport(self.renderer, box)
            controller = gfx.OrbitController(register_events=viewport)
            self._pane_controls.append((viewport, controller))
        viewport, controller = self._pane_controls[index]
        viewport.rect = box
        return viewport, controller

    def set_active_pane(self, index: int) -> None:
        """Mark a pane as the one being worked in: it is outlined, and One View keeps
        its view. Every pane answers to the mouse; this only says which is current."""
        if not self.pane_cameras or not 0 <= index < len(self.pane_cameras):
            return
        if index == self.active_pane:
            return
        self.active_pane = index
        self._sync_checks()  # Orthographic shows the active pane's projection
        self.canvas.request_draw()

    def go_to_state(self, state, label: str) -> bool:
        """Put the document at ``state``, undoably (O09: going back to a snapshot)."""
        if self.document is None:
            return False
        self._note_size()
        try:
            self.document._change(state, label)
        except Exception as e:
            QMessageBox.warning(self, "Could not go back to that", str(e))
            return False
        self._after_change(label)
        return True

    def _note_size(self) -> None:
        """Remember the structure's size before a change, for :meth:`_after_edit`."""
        s = self.data.structure if self.data is not None else None
        self._atoms_before = len(s) if s is not None else 0
        self._extent_before = _extent_of(s)

    def _after_change(self, label: str) -> None:
        """Show a change the document has made in place (not through ``self.data =``,
        which starts a new document and so loses Undo and how the structure was made)."""
        self.hidden = set()
        self._after_edit(label)

    def snapshot_dialog(self) -> None:
        """Name states of this structure and compare them (O09)."""
        from lumacryst.gui.snapshot_dialog import SnapshotDialog
        from lumacryst.pipeline.snapshots import Snapshots

        if self.document is None:
            return
        session = getattr(self, "_session", None)
        if session is not None and getattr(session, "snapshots", None) is None:
            session.snapshots = Snapshots()
        store = getattr(session, "snapshots", None) or Snapshots()
        exec_modal(SnapshotDialog(self, store))
        self.note_use("O09")

    def structure_id_window(self, method: str | None = None) -> None:
        """Identify the local crystal structure of every atom (N01, N03-N07).

        One window serves every method; the ribbon's named buttons open it with
        theirs already chosen, since those are the ones people reach for.
        """
        if self.data is None:
            return None
        if self.structure_id_panel is None:
            from lumacryst.gui.structure_id_panel import StructureIdPanel

            self.structure_id_panel = StructureIdPanel(self)
            self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.structure_id_panel)
        panel = self.structure_id_panel
        if self._session is not None:
            self._session.identify_closed = False
        if method:
            panel.set_method(method)
        panel.show()
        panel.raise_()
        panel.sync()
        return panel

    def _set_crash_reporting(self, on: bool) -> None:
        """Turn opt-in crash reporting on or off (Q06), saying what that means.

        Asked before it goes on, never before it goes off: turning something off
        should not require reading a dialog.
        """
        from lumacryst.support import telemetry

        if on:
            answer = QMessageBox.question(
                self,
                "Crash reporting",
                "Send crash reports to the developers?\n\n"
                "What is sent: the error, the traceback, and version and platform "
                "information — the same facts Report a Bug already shows you.\n\n"
                "What is never sent: your structures, their file names or their "
                "paths.\n\nThis is off until you say otherwise, and you can turn "
                "it off again at any time.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                action = self.actions.get("help.crash_reporting")
                if action is not None:
                    action.setChecked(False)
                return
        telemetry.set_enabled(on)
        self.statusBar().showMessage(telemetry.consent().text(), 10000)

    def database_window(self) -> None:
        """Find a structure in an outside database, or a local one (P01-P03)."""
        from lumacryst.gui.database_window import DatabaseWindow

        dialog = DatabaseWindow(self)
        if not exec_modal(dialog):
            return
        picked = dialog.selected()
        if picked is None:
            return
        structure, entry = picked
        self.show_atoms(structure.to_ase(), entry.label() or entry.identifier)
        self.note_use("P01" if entry.source == "Materials Project" else "P02")
        self.statusBar().showMessage(
            f"{entry.label()} from {entry.source}" + (f" — {entry.url}" if entry.url else ""),
            10000,
        )

    def export_web_page(self) -> None:
        """One self-contained interactive page (G18)."""
        from lumacryst.render.export.web import WebExportError, write

        if self.data is None or self.data.structure is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Interactive web page", f"{self.tab_title() or 'structure'}.html",
            "Web page (*.html)",
        )  # fmt: skip
        if not path:
            return
        scene = build_scene(self.data, self.style_, reference=self.reference)
        try:
            report = write(path, scene, title=self.tab_title() or "Structure")
        except (WebExportError, OSError) as e:
            QMessageBox.warning(self, "Could not write the page", str(e))
            return
        self.note_use("G18")
        self.statusBar().showMessage(report.text().splitlines()[0], 8000)

    def _toggle_ellipsoids(self, on: bool) -> None:
        """Draw displacement ellipsoids instead of spheres (E08).

        Says plainly when the open file has none, rather than quietly doing nothing:
        most CIFs are not refined structures, and the tool looks broken otherwise.
        """
        if on and not (self.data is not None and (self.data.metadata or {}).get("adps")):
            self.statusBar().showMessage(
                "This structure has no displacement parameters: they come from a "
                "refined CIF (_atom_site_U_iso_or_equiv, or the aniso loop).",
                8000,
            )
            action = self.actions.get("view.ellipsoids")
            if action is not None:
                action.setChecked(False)
            return
        self.set_style(show_ellipsoids=on)
        if on:
            self.note_use("E08")

    def compare_overlay(self) -> None:
        """Draw another structure behind this one, to see what moved (E13).

        View state, like the selection: it changes what is drawn and not what the
        structure is, so it is neither undoable nor saved with the project.
        """
        from lumacryst.gui.overlay_dialog import OverlayDialog

        if self.data is None or self.data.structure is None:
            return
        dialog = OverlayDialog(self, current=self.reference)
        if exec_modal(dialog):
            self.reference = dialog.reference()
            self.refresh()
            self.update_commands()
            if self.reference is None:
                self.statusBar().showMessage("Reference cleared", 4000)
            else:
                self.note_use("E13")
                self.statusBar().showMessage(dialog.summary(), 8000)

    def show_grid(self, grid) -> None:
        """Put a grid on the open structure and show it.

        For a grid that was computed rather than read (F10): it belongs to this
        structure, so it goes on this tab's data rather than opening another.
        """
        if self.document is None or self.data is None:
            return
        self.document.data = self.data.replace(volumetric=grid)
        self.data = self.document.data
        self._reset_panels()
        self.refresh()
        self.update_commands()

    def relax_dialog(self) -> None:
        """Quick relaxation with a cheap potential (I08), run in the background."""
        from lumacryst.gui.calculate_dialogs import RelaxDialog

        if self.data is None or self.data.structure is None:
            return
        if self._job() is not None:
            self.statusBar().showMessage(
                "This structure is already being relaxed: wait for it, or press Stop", 8000
            )
            return
        dialog = RelaxDialog(self.data.structure, self)
        if exec_modal(dialog):
            self.start_relax(**dialog.settings())

    # ------------------------------------------------------- background relax
    def _job(self, session=None):
        """The running calculation of a tab (the one showing by default), or None."""
        session = self._session if session is None else session
        return self._jobs.get(session) if session is not None else None

    def start_relax(self, **settings):
        """Relax the structure of the tab that is showing, without blocking the window.

        Progress is in the status bar, the view follows the atoms, and when it ends
        the geometry is applied to *that tab* as one undoable step, whichever tab is
        showing by then. Until it ends the tab cannot be edited, so the result cannot
        land on a structure that has changed underneath it. Returns the job, or None.
        """
        from lumacryst.gui.relax_job import RelaxJob

        session = self._session
        if session is None or self.data is None or self.data.structure is None:
            return None
        if session in self._jobs:
            return None
        job = RelaxJob(self.data.structure, settings, self)
        job.started_at = time.monotonic()
        job.progressed.connect(self._relax_progressed)
        job.moved.connect(self._relax_moved)
        job.done.connect(self._relax_done)
        job.failed.connect(self._relax_failed)
        self._jobs[session] = _JobRecord(job, session, self.document.state,
                                         int(settings.get("steps", 0)))  # fmt: skip
        self._reports.pop(session, None)
        self._show_job()
        job.start()
        return job

    def _record_of(self, job):
        for record in self._jobs.values():
            if record.job is job:
                return record
        return None

    def _relax_progressed(self, job, step: int, total: int, force: float) -> None:
        record = self._record_of(job)
        if record is None:
            return
        record.step, record.total, record.force = step, total, force
        if record.session is self._session:
            self._show_job()

    def _relax_moved(self, job, positions, cell) -> None:
        record = self._record_of(job)
        if record is None:
            return
        record.positions, record.cell = positions, cell
        if record.session is self._session:
            if self._view_busy():
                # rebuilding the scene under a turning view made it stutter (owner,
                # 21 Dec): the newest picture is shown when the mouse lets go
                self._picture_waiting = True
                self._picture_timer.start()
                return
            self.refresh()

    def _drawn_data(self):
        """What the view shows: the structure, or where a running relaxation has
        moved it to. Only the picture; the document changes when the job ends."""
        record = self._job()
        data = self.data
        if record is None or record.positions is None or data is None:
            return data
        structure = data.structure
        if structure is None or len(structure) != len(record.positions):
            return data
        try:
            atoms = structure.to_ase().copy()
            atoms.set_cell(record.cell, scale_atoms=False)
            atoms.set_positions(record.positions)
            return data.replace(structure=type(structure).from_ase(atoms))
        except Exception:  # the picture of a run must never break the view
            log.debug("could not show the relaxation in progress", exc_info=True)
            return data

    def _end_job(self, job):
        record = self._record_of(job)
        if record is not None:
            del self._jobs[record.session]
        return record

    def _relax_done(self, job, atoms, report) -> None:
        from lumacryst.gui.relax_job import relax_step

        record = self._end_job(job)
        if record is None:  # its tab was closed while it ran
            return
        session = record.session
        showing = session is self._session
        document = self.document if showing else session.document
        name = session.title
        if document is None or document.state != record.state:
            self.statusBar().showMessage(
                f"{name} changed while it was being relaxed, so the result was not applied",
                12000,
            )
            self._after_job(showing)
            return
        step = relax_step(atoms, report)
        try:
            if showing:
                applied = self.apply_step(step, quiet=True)
            else:
                document.apply(step)
                applied = True
        except Exception as e:
            applied, self.last_step_error = False, str(e)
        if not applied:
            self.statusBar().showMessage(
                f"The relaxed structure could not be applied: {self.last_step_error}", 12000
            )
            self._after_job(showing)
            return
        session.used.add("I08")
        if str(report.calculator).startswith("ilmlip"):
            session.used.add("ilmlip")  # its paper, in Cite What I Used
        self._reports[session] = report
        how = "converged" if report.converged else (
            "stopped" if report.stopped else "not converged")  # fmt: skip
        self.statusBar().showMessage(
            f"{name}: relaxed in {report.steps} steps, {how}; largest force "
            f"{report.max_force_after:.4f} eV/Å. Edit → Undo takes it back.",
            15000,
        )
        self._after_job(showing)
        self.notify("Relaxation finished",
                    f"{name}: {how} in {report.steps} steps; largest force "
                    f"{report.max_force_after:.3f} eV/Å",
                    lambda: self.show_session(session), "Show", started=_started(job),
                    session=session)  # fmt: skip

    def _relax_failed(self, job, why: str) -> None:
        record = self._end_job(job)
        if record is None:
            return
        showing = record.session is self._session
        self._after_job(showing)
        if showing:
            QMessageBox.warning(self, "Quick Relax", why)
        else:
            self.statusBar().showMessage(f"{record.session.title}: {why}", 15000)
            session = record.session
            self.notify("Relaxation failed", f"{session.title}: {why.splitlines()[-1]}",
                        lambda: self.show_session(session), "Show", failed=True,
                        session=session)  # fmt: skip

    def _after_job(self, showing: bool) -> None:
        self._show_job()
        self._update_tab_titles()
        if showing:
            self.refresh()  # the real structure again, not the run's picture
            self.update_commands()

    def stop_relax(self) -> None:
        """Stop the relaxation of the tab that is showing; what it reached is applied."""
        record = self._job()
        if record is not None:
            record.job.stop()
            self.job_label.setText("Stopping after this step...")
            self.job_stop.setEnabled(False)

    def stop_job(self) -> None:
        """The Stop button of the status bar: the relaxation of the showing tab if
        there is one, else its SQS search."""
        if self._job() is not None:
            self.stop_relax()
        else:
            self.stop_sqs()

    def _drop_job(self, session) -> None:
        """A tab is going away: stop its calculation and forget the result."""
        record = self._jobs.pop(session, None)
        self._reports.pop(session, None)
        search = self._sqs_jobs.pop(session, None)
        self._sqs_results.pop(session, None)
        if search is not None:
            search.stop()
            self._old_jobs = [j for j in self._old_jobs if j.isRunning()] + [search]
        if record is not None:
            record.job.stop()
            self._old_jobs = [j for j in self._old_jobs if j.isRunning()] + [record.job]

    def show_relax_report(self) -> None:
        report = self._reports.get(self._session)
        if report is not None:
            QMessageBox.information(self, "Quick Relax", report.text())

    def _show_job(self) -> None:
        """Put the showing tab's calculation, or its last report, in the status bar."""
        record, report = self._job(), self._reports.get(self._session)
        search = self._sqs_jobs.get(self._session)
        found = self._sqs_results.get(self._session)
        self.job_box.setVisible(any(x is not None for x in (record, report, search, found)))
        for widget in (self.job_label, self.job_bar, self.job_stop):
            widget.setVisible(record is not None or search is not None)
        self.job_report.setVisible(record is None and report is not None)
        self.job_sqs.setVisible(search is None and bool(found))
        if record is None and search is not None:
            self._show_search(search)
            return
        if record is None:
            return
        self.job_stop.setEnabled(not record.job._stop)
        self.job_stop.setToolTip("Stop the relaxation and keep the structure it has reached")
        self.job_bar.setRange(0, max(1, record.total))
        self.job_bar.setValue(min(record.step, max(1, record.total)))
        if record.job._stop:
            self.job_label.setText("Stopping after this step...")
        elif record.force is None:
            name = str(getattr(record.job, "settings", {}).get("calculator", "emt"))
            if name == "emt":
                self.job_label.setText("Relaxing: starting...")
            else:
                self.job_label.setText("Relaxing: loading the potential...")
        else:
            self.job_label.setText(
                f"Relaxing: step {record.step} of at most {record.total}, "
                f"largest force {record.force:.4f} eV/Å"
            )

    def _show_search(self, job) -> None:
        self.job_stop.setEnabled(not job._stop)
        self.job_stop.setToolTip("Stop the search and keep what it has found so far")
        spent = time.monotonic() - job.started_at
        clock = f"{int(spent) // 60}:{int(spent) % 60:02d}"
        name = getattr(job, "label", "SQS")
        if job._stop:
            self.job_label.setText(f"{name}: stopping...")
        elif job.seconds:
            self.job_bar.setRange(0, int(job.seconds))
            self.job_bar.setValue(min(int(spent), int(job.seconds)))
            limit = int(job.seconds)
            self.job_label.setText(
                f"{name}: {job.text} ({clock} of {limit // 60}:{limit % 60:02d})"
            )
        else:
            self.job_bar.setRange(0, max(1, job.total))
            self.job_bar.setValue(min(job.done_count, max(1, job.total)))
            self.job_label.setText(f"{name}: {job.text} ({clock})")

    def _update_tab_titles(self) -> None:
        with contextlib.suppress(Exception):
            self._update_title()

    def _busy(self) -> bool:
        """True (with a message) when the showing tab is being relaxed and so must
        not be edited: the result is for the structure the job was started on."""
        if self._job() is None:
            return False
        self.last_step_error = "this structure is being relaxed; wait for it or press Stop"
        self.statusBar().showMessage(
            "This structure is being relaxed: wait for it, or press Stop, before editing it",
            8000,
        )
        return True

    def _input_folder(self) -> Path | None:
        """The folder of the file the current tab came from, if it came from one."""
        source = getattr(self.document.state, "source", None) if self.document else None
        path = getattr(source, "path", None)
        if path:
            folder = Path(path).expanduser().parent
            return folder if folder.is_dir() else None
        return None

    def md_dialog(self, wait: bool = False):
        """Molecular dynamics in the app, opened as a new tab when it ends."""
        from lumacryst.gui.run_dialogs import MDDialog

        if self.data is None or self.data.structure is None:
            return None
        structure = self.data.structure
        folder = self._input_folder() or Path.home()
        name = f"{structure.formula or 'structure'}-md.extxyz"
        dialog = MDDialog(structure, self, default_path=folder / name)
        if not wait:
            dialog.show()
        self.note_use("md_run")
        return dialog

    def job_script_dialog(self):
        """A SLURM or PBS script for the inputs (I07)."""
        from lumacryst.gui.run_dialogs import JobScriptDialog

        dialog = JobScriptDialog(self, folder=self._input_folder())
        dialog.show()
        return dialog

    def vibrations_dialog(self):
        """Frequencies in the app, and the thermochemistry from them (K06)."""
        from lumacryst.gui.calculate_dialogs import VibrationsDialog

        if self.data is None or self.data.structure is None:
            return
        # not modal: the Hessian is computed in the background (R30) and the rest of
        # the program stays usable while it is
        self._vibrations_dialog = VibrationsDialog(self.data.structure, self)
        self._vibrations_dialog.show()
        self.note_use("K06")
        return self._vibrations_dialog

    def bader_window(self) -> None:
        """Bader charges through the user's own program (F08)."""
        from lumacryst.gui.electronic_extras import BaderWindow

        if self.data is None or self.data.structure is None:
            return
        exec_modal(BaderWindow(self.data.structure, self))
        self.note_use("F08")

    def wavefunction_grid_window(self, wavecar=None):
        """One state of a WAVECAR, put on the structure as a grid (F10)."""
        from lumacryst.gui.electronic_extras import WavefunctionWindow

        if self.data is None or self.data.structure is None:
            return None
        window = WavefunctionWindow(self.data.structure, self)
        folder = self._input_folder()
        if wavecar is not None:
            window.wavecar.setText(str(wavecar))
            window._inspect()  # say what is in it straight away
        elif folder is not None and (folder / "WAVECAR").is_file():
            window.wavecar.setText(str(folder / "WAVECAR"))  # the one beside the structure
        exec_modal(window)
        if window.grid is not None:
            self.show_grid(window.grid)
            self.note_use("F10")
        return window

    def open_wavecar(self, path) -> bool:
        """A WAVECAR has no atoms in it: open the structure of the same run, then the
        Wavefunction Grid dialog on this file (F10)."""
        from lumacryst.io.readers import structure_beside

        path = Path(path).expanduser()
        if not path.is_file():
            QMessageBox.warning(self, "WAVECAR", f"File not found: {path}")
            return False
        folder = self._input_folder()
        same_run = (folder is not None and self.data is not None
                    and folder.resolve() == path.parent.resolve())  # fmt: skip
        if not same_run:
            beside = structure_beside(path)
            if beside is None:
                QMessageBox.information(
                    self, "WAVECAR",
                    f"{path.name} holds wavefunctions but no atoms, and there is no CONTCAR, "
                    "POSCAR, vasprun.xml or OUTCAR beside it. Open the structure of that "
                    "run first, then Electronic → Wavefunction Grid.",
                )  # fmt: skip
                return False
            if not self.open_file(beside):
                return False
        self.statusBar().showMessage(
            f"{path.name}: choose a band and k-point to draw (Electronic → Wavefunction Grid)",
            8000,
        )
        self.wavefunction_grid_window(path)
        return True

    def piezo_window(self) -> None:
        """Piezoelectric tensors from a LEPSILON run (K08)."""
        from lumacryst.gui.electronic_extras import PiezoWindow

        exec_modal(PiezoWindow(self))
        self.note_use("K08")

    def defect_energy_window(self) -> None:
        """Defect formation energies and transition levels (J10)."""
        from lumacryst.gui.electronic_extras import DefectEnergyWindow

        exec_modal(DefectEnergyWindow(self))
        self.note_use("J10")

    def sqs_dialog(self) -> None:
        """A special quasirandom structure on this lattice (B09)."""
        from lumacryst.gui.alloy_dialogs import SqsDialog

        if self.data is None or self.data.structure is None:
            return
        if self._session in self._sqs_jobs:
            self.statusBar().showMessage(
                "A background calculation is already running for this tab: wait for it, or "
                "press Stop",
                8000,
            )
            return
        dialog = SqsDialog(self.data.structure, self)
        if exec_modal(dialog):
            self.start_sqs(**dialog.settings())

    # --------------------------------------------------------- background SQS
    def start_sqs(self, **settings):
        """Search for quasirandom structures on the lattice of the showing tab, in the
        background. The tab stays usable (the search makes new structures and edits
        nothing); the status bar shows progress and Stop; the candidates open in a
        window of their own when it ends. Returns the job, or None."""
        from lumacryst.gui.sqs_job import SqsJob

        session = self._session
        if session is None or self.data is None or self.data.structure is None:
            return None
        if session in self._sqs_jobs:
            return None
        job = SqsJob(self.data.structure, settings, self)
        job.started_at = time.monotonic()
        job.progressed.connect(self._sqs_progressed)
        job.done.connect(self._sqs_done)
        job.failed.connect(self._sqs_failed)
        job.text, job.done_count, job.total = "starting...", 0, 0
        self._sqs_jobs[session] = job
        self._sqs_results.pop(session, None)
        self._show_job()
        self._job_clock.start()
        job.start()
        return job

    def watch_job(self, job) -> None:
        """Show a background job of another window (Phonons) in the status bar of the
        showing tab: its progress, and Stop. The window that started it takes the
        result; a tab already running a search keeps showing that one."""
        session = self._session
        if session is None or session in self._sqs_jobs:
            return
        self._sqs_jobs[session] = job
        job.progressed.connect(self._sqs_progressed)
        job.finished.connect(self._watched_over)  # a bound method: runs in this thread
        self._show_job()
        self._job_clock.start()

    def _watched_over(self) -> None:
        job = self.sender()
        if job is not None and self._sqs_session(job) is not None:
            self._sqs_ended(job)

    def _sqs_session(self, job):
        for session, running in self._sqs_jobs.items():
            if running is job:
                return session
        return None

    def _sqs_progressed(self, job, done: int, total: int, text: str) -> None:
        job.done_count, job.total, job.text = done, total, text
        if self._sqs_session(job) is self._session:
            self._show_job()

    def _sqs_ended(self, job):
        session = self._sqs_session(job)
        if session is not None:
            del self._sqs_jobs[session]
        if not self._sqs_jobs:
            self._job_clock.stop()
        self._show_job()
        return session

    def _sqs_done(self, job, candidates) -> None:
        session = self._sqs_ended(job)
        if session is None:  # its tab was closed while it ran
            return
        if not candidates:
            self.statusBar().showMessage(
                f"{session.title}: the SQS search was stopped before it had a structure", 12000
            )
            return
        self._sqs_results[session] = list(candidates)
        best = candidates[0].report
        self.statusBar().showMessage(
            f"{session.title}: {len(candidates)} SQS candidate(s); the best matches "
            f"{best.matched} of {len(best.deviations)} orbits. SQS Candidates in the status "
            "bar shows them.",
            15000,
        )
        self._show_job()
        if session is self._session:
            self.show_sqs_results()

        def show():
            if self.show_session(session):
                self.show_sqs_results()

        self.notify("SQS search finished",
                    f"{session.title}: {len(candidates)} candidate(s); the best matches "
                    f"{best.matched} of {len(best.deviations)} orbits",
                    show, "Show Candidates", started=_started(job), session=session)  # fmt: skip

    def _sqs_failed(self, job, why: str) -> None:
        session = self._sqs_ended(job)
        if session is None:
            return
        if session is self._session:
            QMessageBox.warning(self, "Special Quasirandom Structure", why)
        else:
            self.statusBar().showMessage(f"{session.title}: {why.splitlines()[-1]}", 15000)
            self.notify("SQS search failed", f"{session.title}: {why.splitlines()[-1]}",
                        lambda: self.show_session(session), "Show", failed=True,
                        session=session)  # fmt: skip

    def stop_sqs(self) -> None:
        """Stop the search of the showing tab; what it has found so far is kept."""
        job = self._sqs_jobs.get(self._session)
        if job is not None:
            job.stop()
            self._show_job()

    def show_sqs_results(self):
        """The candidates of the showing tab's last search, in their window."""
        from lumacryst.gui.alloy_dialogs import SqsResultsWindow

        candidates = self._sqs_results.get(self._session)
        if not candidates:
            return None
        old = getattr(self, "sqs_window", None)
        if old is not None:
            old.close()
        self.sqs_window = SqsResultsWindow(self, candidates, self._session.title)
        self.sqs_window.show()
        return self.sqs_window

    def enumerate_dialog(self) -> None:
        """Every distinct ordering of this lattice (B10)."""
        from lumacryst.gui.alloy_dialogs import EnumerateDialog

        if self.data is None or self.data.structure is None:
            return
        dialog = EnumerateDialog(self.data.structure, self)
        if exec_modal(dialog):
            chosen = dialog.selected()
            if chosen is not None:
                self.show_atoms(chosen, chosen.get_chemical_formula())
                self.note_use("B10")

    def adlayer_dialog(self, mode: str = "random") -> None:
        """Random adlayers (D09) and the complete set (D10) share one window."""
        from lumacryst.gui.pattern_dialogs import AdlayerDialog

        if self.data is None or self.data.structure is None:
            return
        dialog = AdlayerDialog(self.data.structure, self)
        index = dialog.mode.findData(mode)
        if index >= 0:
            dialog.mode.setCurrentIndex(index)
        if exec_modal(dialog) and dialog.results:
            self.apply_step(dialog.step_for(dialog.selected_index()))
            self.note_use("D10" if mode == "unique" else "D09")

    def unique_adlayer_dialog(self) -> None:
        self.adlayer_dialog("unique")

    def ordering_dialog(self) -> None:
        """Chemical orderings of an alloy (D11)."""
        from lumacryst.gui.pattern_dialogs import OrderingDialog

        if self.data is None or self.data.structure is None:
            return
        dialog = OrderingDialog(self.data.structure, self)
        if exec_modal(dialog) and dialog.results:
            self.apply_step(dialog.step_for(dialog.selected_index()))
            self.note_use("D11")

    def show_atoms(self, atoms, title: str) -> bool:
        """Open a loose structure in a tab of its own.

        For a generator whose results are structures rather than edits of the open
        one (B09, B10): they are built from the lattice, not from the decoration, so
        there is no step that turns this tab into that one.
        """
        from lumacryst.core.data import DataCollection, Structure

        try:
            document = Document.from_data(DataCollection(structure=Structure.from_ase(atoms)))
        except Exception as e:
            QMessageBox.warning(self, "Could not open that", str(e))
            return False
        self.activate(document, title)
        return True

    def tab_title(self) -> str:
        """What the active tab is called, for naming one made from it."""
        index = self.doc_tabs.currentIndex() if hasattr(self, "doc_tabs") else -1
        return self.doc_tabs.tabText(index).rstrip("*") if index >= 0 else "Structure"

    def apply_step_in_new_tab(self, step: Step, title: str) -> bool:
        """Open a copy of this document with one more step, in a tab of its own.

        A generator that makes several structures (D09-D11) needs somewhere to put
        them. They are copies of the document rather than loose structures, so each
        keeps the pipeline that led to it and each can be undone back to the slab it
        came from.
        """
        if self.document is None:
            return False
        try:
            document = Document.from_state(self.document.state)
            document.apply(step)
        except Exception as e:
            QMessageBox.warning(self, "Could not build that", str(e))
            return False
        self.activate(document, title)
        return True

    def apply_step(self, step: Step, quiet: bool = False) -> bool:
        """Apply an edit through the document so it can be undone.

        ``quiet`` reports a refusal through :attr:`last_step_error` instead of a
        message box: the console (O01) applies steps on the user's behalf and must
        answer in the console, not interrupt with a dialog.
        """
        if self.document is None:
            return False
        if self._busy():
            if not quiet:
                QMessageBox.information(self, step.describe(), self.last_step_error)
            return False
        self._note_size()
        self.last_step_error = None
        try:
            self.document.apply(step)
        except StepError as e:
            self.last_step_error = str(e)
            if not quiet:
                QMessageBox.warning(self, step.describe(), str(e))
            return False
        self._after_edit(step.describe())
        return True

    def _view_step(self, stack) -> bool:
        """Whether the newest entry of a hide/show stack is the latest thing done at
        this point of the document's history."""
        return bool(stack) and self.document is not None and (
            stack[-1][2] == self.document.undo_depth
        )  # fmt: skip

    def _hide_changed(self, before: set[int], label: str) -> None:
        depth = self.document.undo_depth if self.document is not None else 0
        self._view_undo.append((set(before), set(self.hidden), depth, label))
        self._view_redo.clear()

    def undo(self) -> None:
        if self._busy():
            return
        if self._view_step(self._view_undo):  # hiding atoms is undone like an edit
            entry = self._view_undo.pop()
            self._view_redo.append(entry)
            self.hidden = set(entry[0])
            self.refresh()
            self.update_commands()
            self.statusBar().showMessage(f"Undo: {entry[3]}", 4000)
            return
        if self.document and self.data is not None:
            self._note_size()  # so a supercell undone refits the view (O02)
        if self.document and (label := self.document.undo()):
            self._after_edit(f"Undo: {label}", history=True)

    def redo(self) -> None:
        if self._busy():
            return
        if self._view_step(self._view_redo):
            entry = self._view_redo.pop()
            self._view_undo.append(entry)
            self.hidden = set(entry[1])
            self.selection -= self.hidden
            self.refresh()
            self.update_commands()
            self.statusBar().showMessage(f"Redo: {entry[3]}", 4000)
            return
        if self.document and self.data is not None:
            self._note_size()
        if self.document and (label := self.document.redo()):
            self._after_edit(f"Redo: {label}", history=True)

    def _after_edit(self, message: str, history: bool = False) -> None:
        depth = self.document.undo_depth if self.document is not None else 0
        if history:  # a step back or forward: what was hidden at that point stays
            self._view_undo = [e for e in self._view_undo if e[2] <= depth]
            self._view_redo = [e for e in self._view_redo if e[2] >= depth]
        else:  # a new edit: nothing hidden later can be redone
            self._view_undo = [e for e in self._view_undo if e[2] < depth]
            self._view_redo.clear()
        if self.hidden and self.data is not None and self._n_atoms != len(self.data.structure):
            self.hidden.clear()  # indices moved: show everything again
        self.selection.clear()  # indices are not stable across edits
        self._forget_picks()
        self._update_adsorption_sites()
        # A structure *built* here grows large by an edit, not by being opened: the
        # polycrystal builder's result was still drawn ball-and-stick, and seen
        # through, until it was saved and opened again.
        # Only when the size crosses the line, so a style the user then chooses stays.
        now = len(self.data.structure) if self.data is not None else 0
        before = getattr(self, "_atoms_before", now)
        if self._session is not None and (before < SOLID_FROM_ATOMS) != (now < SOLID_FROM_ATOMS):
            self._solid_if_large(self.document)
        # A step that changes how big the structure is gets the camera refitted,
        # by the same rule a trajectory frame does: a supercell or a cleaved slab
        # otherwise lands half outside the view, which a user has to fix by hand
        # every time. A small edit keeps the viewpoint, which is the whole reason
        # this is not simply reset every time.
        grew = _shape_changed(
            getattr(self, "_extent_before", None),
            _extent_of(self.data.structure if self.data is not None else None),
        )
        self.refresh(reset_camera=grew)
        self.status_label.setText(self._describe(self.data))
        self.statusBar().showMessage(message, 4000)
        self.update_commands()
        self._sync_electronic()
        self._sync_slices()
        self._sync_magnetism()
        self._sync_potential()
        self._sync_properties()
        self._tell_console()
        self._tell_pipeline()

    # ------------------------------------------------------------------ rendering
    def _draw(self) -> None:
        self._apply_occlusion()
        self._apply_shadows()
        if self.layout_name != "single":
            self._draw_panes()
            self.graph.drawn()
            return
        self.graph.face(self.camera)
        region = self.graph.region_points is not None
        corners = self.graph.has_triad or self.graph.has_overlay
        caption = self.graph.has_caption
        self.renderer.render(self.graph.root, self.camera,
                             flush=not (corners or region or caption))  # fmt: skip
        if corners:  # the triad, the legend and the scale bar go over the frame (E10)
            self.graph.render_triad(self.renderer)
            self.graph.render_overlay(self.renderer, self.camera)
        if self.graph.has_caption:  # the idle showcase's caption (gui.showcase)
            self.graph.render_caption(self.renderer)
        if region:  # a box or lasso being dragged goes over everything
            self.graph.render_region(self.renderer)
        self.graph.drawn()

    def _draw_panes(self) -> None:
        """The same scene from several directions, into sub-rectangles (G09).

        One renderer and one scene drawn several times, not several renderers: a
        second renderer would be a second copy of every buffer on the GPU, and the
        scene here can be millions of atoms. The corner overlays are left to the
        single-pane view, where there is room for them.
        """

        boxes = self._pane_boxes()
        self._pane_rects = boxes
        self.graph.face(self.camera)
        region = self.graph.region_points is not None
        for index, (box, camera) in enumerate(zip(boxes, self.pane_cameras, strict=False)):
            if index < len(self._pane_controls):
                self._pane_controls[index][0].rect = box  # follows a resized window
            self.renderer.render(self.graph.root, camera, rect=box, flush=False,
                                 clear=index == 0)  # fmt: skip
        caption = self.graph.has_caption
        if 0 <= self.active_pane < len(boxes):
            self.graph.render_frame(self.renderer, boxes[self.active_pane],
                                    flush=not (region or caption))  # fmt: skip
        if caption:
            self.graph.render_caption(self.renderer)
        if region:
            self.graph.render_region(self.renderer)

    def _apply_occlusion(self) -> None:
        """Keep the ambient-occlusion pass in step with the style and the camera (G01)."""
        from lumacryst.render.realtime import occlusion

        _width, height = self.canvas.get_physical_size()
        occlusion.apply_to(self.renderer, self.camera, self.style_.ambient_occlusion,
                           self.style_.ao_radius, 1.0, max(1, int(height)))  # fmt: skip

    def _apply_shadows(self) -> None:
        """Keep the soft-shadow pass in step with the style and the camera (G01)."""
        from lumacryst.render.realtime import shadows

        _width, height = self.canvas.get_physical_size()
        shadows.apply_to(self.renderer, self.camera, self.style_.shadows,
                         self.style_.shadow_reach, 1.0, max(1, int(height)),
                         frontal=self.graph.material.frontal)  # fmt: skip

    def refresh(self, reset_camera: bool = False) -> None:
        if self.data is None:
            self._draw_empty()
            return
        self._sync_volumetric()
        markers = None
        preview = None
        live = self._live()
        if live is not None:
            shown = live.view_style(self.style_) if hasattr(live, "view_style") else self.style_
            markers = live.markers(shown)
            preview = live.preview(self.style_)  # full size, so it stands out
        n = len(self.data.structure) if self.data.structure is not None else 0
        self.hidden = {i for i in self.hidden if i < n}
        # A live session may ask for its own view of the structure (the interstitial
        # panel shrinks the atoms to show the voids); the user's style is untouched.
        drawn = live.view_style(self.style_) if hasattr(live, "view_style") else self.style_
        if self._plane_preview is not None:  # Display Options → Lattice Planes → Preview
            drawn = replace(drawn, planes=(*drawn.planes, self._plane_preview))
        spotlight = getattr(self, "spotlight", None)
        rs = build_scene(self._drawn_data(), drawn, None if spotlight else self.selection,
                         markers, self.hidden, reference=self.reference,
                         picked=self._picked, spotlight=spotlight)  # fmt: skip
        if preview is not None:
            rs.spheres.append(preview)  # what a live session would add, not yet real
        if self._manip is not None and self.data is not None:
            rs.spheres.append(self._manipulation_preview())
        surface = self._surface_batch()
        if surface is not None:
            rs.meshes.append(surface)
        tubes = self._dislocation_batch()
        if tubes is not None:
            rs.cylinders.append(tubes)
        if self.scene_panel is not None and self.scene_panel.isVisible():
            self.scene_panel.sync()
        if self.structure_id_panel is not None and self.structure_id_panel.isVisible():
            self.structure_id_panel.sync()
        overlay = self._measure_overlay()
        if overlay is not None:
            rs.lines.append(overlay)
        if self.data is not None and self.data.structure is not None:
            from lumacryst.visual.constraints import constraint_guides

            guides = constraint_guides(self.data.structure)  # lines, planes and springs
            if guides is not None:
                rs.lines.append(guides)
        trail = self._trail_overlay()
        if trail is not None:
            rs.lines.append(trail)
        self._update_title()
        self._show_scene_warnings(rs)
        self.graph.set_scene(rs)
        if reset_camera and rs.camera:
            fit_camera(self.camera, rs.camera)
            if self.layout_name != "single":  # another structure: frame every pane again
                self._build_panes()
        elif rs.camera:
            cameras = self.pane_cameras or [self.camera]
            wanted = self.pane_projection or [self.style_.projection]
            for camera, projection in zip(cameras, wanted, strict=False):
                fov = rs.camera.fov if projection == "perspective" else 0
                if (camera.fov == 0) != (fov == 0):
                    # Between orthographic and perspective the camera has to be
                    # placed again: an orthographic one sits at the structure's
                    # centre, which is inside it for a perspective view. The
                    # direction it was looking in is kept.
                    _refit_keeping_direction(camera, rs.camera)
                camera.fov = fov
        self.canvas.request_draw()

    def _show_scene_warnings(self, rs) -> None:
        """Say when a part of the scene could not be drawn. Every note goes to the
        status bar; only one that needs reading and acting on (isosurfaces, when the
        installed scikit-image does not match the installed NumPy: it carries the
        command that fixes it) also gets a message box.

        Once *per document*, not once per session. It used to be per session, and
        the result was a worse bug than the warning: a user opened a CHGCAR and
        was told why there were no isosurfaces, then opened a LOCPOT and got an
        isosurface panel that drew nothing and said nothing, which looks like a
        different fault entirely. ``_warned`` is cleared in :meth:`activate`.
        """
        for text in getattr(rs, "warnings", ()):
            first = text.splitlines()[0]
            # The status bar says it every time, since it costs the user nothing.
            self.statusBar().showMessage(first, 20000)
            if "\n" not in text:
                # A one-line note (no polyhedra in this structure, a field with one
                # value) is not worth stopping for: with the Polyhedral style
                # remembered between sessions it came up on every file opened.
                continue
            if text in self._warned:
                continue
            self._warned.add(text)
            box = QMessageBox(QMessageBox.Icon.Information, "Isosurfaces", text, parent=self)
            # Plain text, so the pip command keeps its spacing and line breaks
            # whatever Qt guesses about the string, and can be copied verbatim.
            box.setTextFormat(Qt.TextFormat.PlainText)
            box.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            box.exec()

    def _draw_empty(self) -> None:
        """Clear the canvas to the chosen background when no structure is open, so the
        window looks the same before the first file as after it."""
        from lumacryst.visual.scene import RenderScene

        background = self.style_.background
        if self.style_.background_mode == "theme":
            from lumacryst.visual.build import resolve_background

            background = resolve_background("theme", theme.is_dark())
        self.graph.set_scene(RenderScene(background=background))
        self.canvas.request_draw()

    def reset_view(self) -> None:
        """Frame the structure again. In a split view only the active pane goes back
        to the direction it started with; the other panes stay as they are. The view
        glides there (gui.camera_glide)."""
        if self.layout_name == "single" or not self.pane_cameras:
            self.glide.move(self.camera, lambda: self.refresh(reset_camera=True))
            return
        self.refresh()
        spec = self._pane_spec(self.active_pane, self.active_projection())
        if spec is not None:
            self.glide.move(self.active_camera, lambda: fit_camera(self.active_camera, spec))
        self.canvas.request_draw()

    def centre_on(self, point) -> bool:
        """Turn the view about ``point`` (Cartesian, Å) from now on, and glide so that
        it is in the middle of the view; the direction and the zoom are kept.
        Double-clicking an atom does this; Reset View goes back."""
        from lumacryst.gui.camera_glide import distance_factor, rotate

        if self.data is None:
            return False
        camera = self.active_camera
        point = np.asarray(point, float)

        def change():
            state = dict(camera.get_state())
            d = distance_factor(float(state.get("fov", 0.0)))
            d *= 0.5 * (float(state["width"]) + float(state["height"]))
            state["position"] = point + rotate(state["rotation"], (0.0, 0.0, d))
            camera.set_state(state)

        self.glide.move(camera, change)
        self.canvas.request_draw()
        return True

    def centre_on_selection(self) -> bool:
        """View → Centre on Selection: the middle of the selected atoms (the images
        that were clicked, for atoms picked in the view)."""
        if self.data is None or not self.selection:
            return False
        s = self.data.structure
        points = []
        for i in sorted(self.selection):
            points.extend(self._picked.get(i) or [s.positions[i]])
        return self.centre_on(np.mean(np.asarray(points, float), axis=0))

    def _on_double(self, event) -> None:
        """Double-click an atom to centre the view on it (the image that was clicked).
        ``event`` is the canvas's event (a dict) or an object with the same fields."""
        get = event.get if isinstance(event, dict) else lambda k, d=None: getattr(event, k, d)
        if self.data is None or get("button", 1) != 1 or self._manip is not None:
            return
        if self.region_mode is not None or self.measuring:
            return
        info = self.renderer.get_pick_info((get("x"), get("y")))
        hit = self.graph.pick(info)
        if not hit or hit[0] != "atom":
            return
        point = self.graph.pick_position(info)
        if point is None:
            point = self.data.structure.positions[hit[1]]
        self.centre_on(point)

    def _on_wheel(self, _event) -> None:
        self.glide.stop()  # zooming during a glide goes on from the view on screen
        self._wheel_at = time.monotonic()
        if self._picture_waiting:
            self._picture_timer.start()

    def _view_busy(self) -> bool:
        """The user is turning or zooming the view right now."""
        return self._held or time.monotonic() - self._wheel_at < WHEEL_QUIET

    def _show_waiting_picture(self) -> None:
        if self._picture_waiting and not self._view_busy():
            self._picture_waiting = False
            self.refresh()
        elif self._picture_waiting:
            self._picture_timer.start()

    # ------------------------------------------------------------------ files
    def open_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Open", "", file_filter())
        if path:
            self.open_file(path)

    def open_file(self, path: str | Path) -> bool:
        """Open a structure, trajectory, grid or DFT output in a new tab.

        A large file is read in a worker thread with a progress dialog that can be
        cancelled, so the window never stops responding (item 6): the operating system
        offers to kill an application whose window has not repainted for a few seconds,
        which looks like a crash even though the read is going fine.
        """
        from lumacryst.gui import loader
        from lumacryst.io.project import is_project

        if is_project(path):
            return self.open_project(path)
        from lumacryst.analysis import cohp
        from lumacryst.io.readers import is_wavecar

        if is_wavecar(path):
            return self.open_wavecar(path)
        if cohp.is_lobster_file(path):
            # not a structure: LOBSTER's bond curves go to the window that reads them
            window = self.show_cohp()
            if window.open(path) is None:
                return False
            self.remember_recent(path)
            self.statusBar().showMessage(
                f"{Path(path).name} is LOBSTER bond data: opened in Electronic → COHP", 8000
            )
            return True
        if Path(path).suffix.lower() == ".lobster":
            QMessageBox.information(
                self, "LOBSTER file",
                f"{Path(path).name} is a LOBSTER output LumaCryst does not read. It reads "
                "COHPCAR.lobster, COOPCAR.lobster and COBICAR.lobster (Electronic → COHP).",
            )  # fmt: skip
            return False
        if not self.ask_dump_species(path):
            return False
        if loader.is_small(path):
            try:
                document = Document.open(path)
            except ReadError as e:
                QMessageBox.warning(self, "Could not open file", str(e))
                return False
        else:
            document, error = loader.open_in_background(self, path, _open_document)
            if document is None:
                if error is not None:
                    QMessageBox.warning(self, "Could not open file", str(error))
                else:
                    self.statusBar().showMessage(f"Stopped reading {Path(path).name}", 6000)
                return False
        self.activate(document, Path(path).name)
        self.remember_recent(path)
        data = document.data
        self._follow_indexing(data)
        warning = data.metadata.get("warning")
        if warning:
            self.statusBar().showMessage(warning, 10000)
        return True

    def _bind_plugin_tools(self) -> None:
        """Bind the handlers of the tools plugins added (O04).

        The commands themselves are already in the registry (``build_registry``), so
        all that is left is to connect each to its plugin. A handler that cannot be
        bound is reported and skipped: one bad tool must not stop the window opening.
        """
        from lumacryst.commands.registry import PLUGIN_COMMANDS

        for command, handler in PLUGIN_COMMANDS:
            if handler is None:
                continue
            try:
                self.registry.bind(command.id, lambda *_a, _h=handler: _h(self))
            except Exception as error:
                log.warning("could not bind the plugin tool %s: %s", command.id, error)

    def open_example(self, key: str) -> bool:
        """Open one of the built-in examples in a new tab (O10)."""
        from lumacryst.pipeline.document import Document
        from lumacryst.support import gallery

        try:
            example = gallery.by_key(key)
            data = example.build()
        except Exception as error:
            QMessageBox.warning(self, "Examples", f"Could not build that example: {error}")
            return False
        self.activate(Document.from_data(data, key=example.name), example.name)
        if example.step is not None:  # a step of the pipeline, so it can still be changed
            self.add_spiral(example.step)
        self.statusBar().showMessage(f"{example.name} — {example.description}", 10000)
        return True

    def show_guide(self, page: str = "", anchor: str = ""):
        """Home → User Guide (F1): the guide's pages, inside the app."""
        from lumacryst.gui.help_window import HelpWindow

        if getattr(self, "help_window", None) is None:
            self.help_window = HelpWindow(self)
        if page:
            self.help_window.show_page(page, anchor)
        self.help_window.show()
        self.help_window.raise_()
        return self.help_window

    def gallery_dialog(self) -> None:
        """Help → Examples: structures to open and short tutorials (O10)."""
        from lumacryst.gui.gallery_dialog import GalleryDialog

        exec_modal(GalleryDialog(self))

    def updates_dialog(self) -> None:
        """Help → Check for Updates (O12). Nothing is sent until the button is pressed."""
        from lumacryst.gui.update_dialog import UpdateDialog

        exec_modal(UpdateDialog(self))

    def plugins_dialog(self) -> None:
        """Help → Plugins: what loaded, what did not, and why (O04)."""
        from lumacryst.gui.plugin_dialog import PluginDialog

        exec_modal(PluginDialog(self))

    def addons_dialog(self) -> None:
        """Help → Add-ons: optional packages, installed on request."""
        from lumacryst.gui.addons_dialog import AddonsDialog

        dialog = AddonsDialog(self)
        exec_modal(dialog)
        self.update_commands()

    def language_dialog(self) -> None:
        """Choose the language of the window (O11)."""
        from lumacryst.gui import language

        current = language.language()
        names = list(language.LANGUAGES)
        labels = [language.LANGUAGES[k] for k in names]
        chosen, ok = QInputDialog.getItem(
            self, "Language", "Language of the window", labels,
            names.index(current), False,
        )  # fmt: skip
        if not ok:
            return
        picked = names[labels.index(chosen)]
        language.set_language(picked)
        from lumacryst.core import i18n

        QMessageBox.information(
            self, "Language",
            f"{language.LANGUAGES[picked]}: windows opened from now on use it; the ribbon and "
            "the menus change when LumaCryst is started again. Names of tools, labels and "
            "buttons are translated; longer explanations, messages and reports are still "
            "in English."
            + ("" if i18n.active() or i18n.current() == "en" else
               " There is no translation for this language yet."),
        )  # fmt: skip

    def toggle_scene(self, on: bool | None = None) -> None:
        """Show or hide the Scene panel (E18): what is in the view, with tick boxes."""
        if self.scene_panel is None:
            from lumacryst.gui.scene_panel import ScenePanel

            self.scene_panel = ScenePanel(self)
            self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, self.scene_panel)
            self._follow_dock(self.scene_panel, "view.scene")
        wanted = self.scene_panel.isHidden() if on is None else bool(on)
        self.scene_panel.setVisible(wanted)
        if wanted:
            self.scene_panel.sync()
        action = self.actions.get("view.scene")
        if action is not None and action.isChecked() != wanted:
            action.setChecked(wanted)

    # ------------------------------------------------------------------ pipeline
    def toggle_pipeline(self, on: bool | None = None) -> None:
        """Show or hide the pipeline editor (O02, H05)."""
        if self.pipeline_panel is None:
            from lumacryst.gui.pipeline_panel import PipelinePanel

            self.pipeline_panel = PipelinePanel(self)
            self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, self.pipeline_panel)
            self._follow_dock(self.pipeline_panel, "view.pipeline")
        wanted = self.pipeline_panel.isHidden() if on is None else bool(on)
        self.pipeline_panel.setVisible(wanted)
        if wanted:
            self.pipeline_panel.refresh()
        action = self.actions.get("view.pipeline")
        if action is not None and action.isChecked() != wanted:
            action.setChecked(wanted)

    def _tell_pipeline(self) -> None:
        if self.pipeline_panel is not None and not self.pipeline_panel.isHidden():
            self.pipeline_panel.refresh()

    def _edit_pipeline(self, work, label: str) -> bool:
        """Run one pipeline edit, reporting a refusal rather than raising (O02)."""
        if self.document is None:
            return False
        self._note_size()
        try:
            work()
        except StepError as e:
            QMessageBox.warning(self, label, f"{e}\n\nThe pipeline is unchanged.")
            self._tell_pipeline()  # the checkbox may have moved; put it back
            return False
        except IndexError:
            return False
        self._after_edit(self.document.undo_label or label)
        return True

    def remove_step(self, index: int) -> bool:
        return self._edit_pipeline(lambda: self.document.remove_step(index), "Remove step")

    def replace_step(self, index: int, step: Step) -> bool:
        return self._edit_pipeline(lambda: self.document.replace_step(index, step), "Edit step")

    def move_step(self, index: int, to: int) -> bool:
        if index == to:
            return False
        return self._edit_pipeline(lambda: self.document.move_step(index, to), "Move step")

    def enable_step(self, index: int, on: bool) -> bool:
        label = "Enable step" if on else "Disable step"
        return self._edit_pipeline(lambda: self.document.enable_step(index, on), label)

    def walk_history(self, to: int) -> None:
        """Undo or redo until the history's ``to`` entry is the current one (H05)."""
        if self.document is None:
            return
        self._note_size()
        for _ in range(len(self.document.history)):  # bounded: never loops forever
            now = next((k for k, (_, here) in enumerate(self.document.history) if here), None)
            if now is None or now == to:
                break
            if now > to:
                self.document.undo()
            else:
                self.document.redo()
        self._after_edit("History")

    # ------------------------------------------------------------------ console
    def _follow_dock(self, dock, command: str) -> None:
        """Keep a ribbon toggle in step with a dock the user can close themselves.

        A dock has its own close button, and closing it that way never goes
        through the handler the ribbon calls — so the tool stayed lit after the
        Python console had been shut, which is what a user reported. Qt's
        visibilityChanged is the signal that catches every route in and out,
        including a tab switch and the window being restored.
        """
        action = self.actions.get(command)
        if action is None:
            return

        def shown(visible: bool) -> None:
            if action.isChecked() != visible:
                action.blockSignals(True)  # reflecting a state, not asking for one
                action.setChecked(visible)
                action.blockSignals(False)

        dock.visibilityChanged.connect(shown)

    def toggle_console(self, on: bool | None = None) -> None:
        """Show or hide the Python console (O01), building it the first time."""
        if self.console is None:
            from lumacryst.gui.console_panel import ConsolePanel

            self.console = ConsolePanel(self)
            self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, self.console)
            self._follow_dock(self.console, "view.console")
        # isHidden, not isVisible: a dock on a window that has not been shown yet is
        # not visible, but it has not been hidden either
        wanted = self.console.isHidden() if on is None else bool(on)
        self.console.setVisible(wanted)
        if wanted:
            self.console.push()  # it may have been hidden through several edits
        action = self.actions.get("view.console")
        if action is not None and action.isChecked() != wanted:
            action.setChecked(wanted)

    def _tell_console(self) -> None:
        """Let the console see what the window now holds (O01)."""
        if self.console is not None and not self.console.isHidden():
            self.console.push()

    # -------------------------------------------------------------- recent files
    def remember_recent(self, path: str | Path) -> None:
        """Put a file at the top of the Open Recent menu (A08)."""
        from lumacryst.core import recent

        try:
            recent.remember(path)
        except OSError as error:  # a read-only or full config directory is not fatal
            log.warning("Could not remember %s: %s", path, error)
        self._fill_recent_menu()

    def _fill_recent_menu(self) -> None:
        """Rebuild the submenu from the stored list."""
        menu = getattr(self, "recent_menu", None)
        if menu is None:
            return
        from lumacryst.core import recent

        menu.clear()
        recent.prune()  # a file deleted or moved since drops out of the list
        found = recent.entries()
        for item in found:
            action = menu.addAction(item.label)
            action.setToolTip(str(item.path))
            action.setEnabled(item.exists)
            if not item.exists:
                action.setToolTip(f"{item.path} (not found)")
            action.triggered.connect(lambda _=False, p=item.path: self._open_recent(p))
        if not found:
            empty = menu.addAction("No recent files")
            empty.setEnabled(False)
            return
        menu.addSeparator()
        menu.addAction(self._plain_action("Clear List", self._clear_recent))

    def _open_recent(self, path: Path) -> None:
        from lumacryst.core import recent

        if not path.exists():
            QMessageBox.warning(self, "Not found", f"{path} is no longer there.")
            recent.forget(path)
            self._fill_recent_menu()
            return
        self.open_file(path)

    def _clear_recent(self) -> None:
        from lumacryst.core import recent

        recent.clear()
        self._fill_recent_menu()

    def eventFilter(self, watched, event) -> bool:
        if event.type() == QEvent.Type.LayoutRequest and watched is self.statusBar():
            QTimer.singleShot(0, self._one_status_text)
        return super().eventFilter(watched, event)

    def _one_status_text(self) -> None:
        """While a message is up, the structure's line is not (see ``__init__``)."""
        if self.statusBar().currentMessage() and self.status_label.isVisible():
            self.status_label.hide()
            # hidden the way Qt hides it, so that Qt shows it again when the message goes
            self.status_label.setAttribute(Qt.WidgetAttribute.WA_WState_ExplicitShowHide, False)

    # ------------------------------------------------------------------ menu bar
    def menu_bar_wanted(self) -> bool:
        """Whether the menu bar is shown: off unless the user asked for it.

        Everything in it is in the ribbon, so it only took a row from the view. On
        macOS the menu bar is the system's, takes no room in the window and is
        expected to be there, so it stays."""
        import sys

        from lumacryst.core import settings

        return bool(settings.get(MENU_BAR_SETTING, sys.platform == "darwin"))

    def show_menu_bar(self, show: bool, remember: bool = True) -> None:
        from lumacryst.core import settings

        self.menuBar().setVisible(bool(show))
        if remember:
            settings.set(MENU_BAR_SETTING, bool(show))

    def recent_files_menu(self) -> None:
        """Home → Recent Files: the files opened lately, as a list under the pointer."""
        from PySide6.QtGui import QCursor

        self._fill_recent_menu()
        self.recent_menu.popup(QCursor.pos())

    def second_start(self, files) -> None:
        """LumaCryst was started again while this window is open: come to the front
        and open what the second start was given."""
        self.setWindowState(self.windowState() & ~Qt.WindowState.WindowMinimized)
        self.show()
        self.raise_()
        self.activateWindow()
        for name in files:
            path = Path(name)
            if path.is_file():
                self.open_file(path)

    # -------------------------------------------------------------- more windows
    def new_window(self) -> MainWindow:
        """Open a second window, so two structures can be compared side by side (A08).

        Not offered in the interface since 10 Dec 2026: the owner asked for one window
        (structures are compared in tabs, or with Analyze → Compare in the View).

        The windows are independent: each has its own tabs, its own undo history and
        its own renderer. Qt owns a top-level window with no parent only as long as
        something holds a reference, so the new window is kept in a class-level list
        and dropped when it closes.
        """
        window = MainWindow()
        MainWindow._windows.append(window)
        window.destroyed.connect(lambda *_: self._forget_window(window))
        geometry = self.geometry()
        window.resize(self.size())
        window.move(geometry.x() + 40, geometry.y() + 40)
        window.show()
        return window

    @staticmethod
    def _forget_window(window) -> None:
        with contextlib.suppress(ValueError):  # already gone
            MainWindow._windows.remove(window)

    def _space_group_found(self, structure, _label: str) -> None:
        """A background search came back: show it, if that structure is still open."""
        if self.data is not None and self.data.structure is structure:
            self.status_label.setText(self._describe(self.data))

    def _describe(self, data: DataCollection) -> str:
        s = data.structure
        if s is None:
            return "No structure"
        kind = context_for(data).kind
        from lumacryst.io.occupancy import formula as disordered_formula
        from lumacryst.io.occupancy import sites_from

        sites = sites_from(data.metadata)
        name = disordered_formula(s, sites) if sites else s.formula
        parts = [name, f"{len(s)} atoms", kind, f"{len(data.bonds or [])} bonds"]
        if sites:
            parts.append(f"{len(sites)} disordered site{'s' if len(sites) != 1 else ''}")
        n_fixed = int(s.fixed.sum())
        if n_fixed:
            parts.append(f"{n_fixed} fixed")
        if s.has_cell and len(s) <= MAX_ATOMS_FOR_SYMMETRY:
            parts.append(self._space_group(s, playing=data.trajectory is not None))
        if data.volumetric is not None:
            g = data.volumetric
            parts.append(f"{g.kind} grid {'×'.join(map(str, g.shape))}")
        if data.electronic is not None:
            from lumacryst.analysis.electronic import describe_gap

            gap = describe_gap(data.electronic.gap, data.electronic.bands)
            parts.append("Metal" if gap.startswith("Metal") else gap.split(";")[0])
        return "   ·   ".join(p for p in parts if p)

    def _space_group(self, s, playing: bool = False) -> str:
        """The space group for the status bar, if we have it.

        spglib holds the interpreter lock for the whole search and cannot be
        interrupted, and a cell with vacancies — a defect supercell, an alloy — can
        keep it busy for half a minute. So nothing is computed here: a known answer is
        shown, and an unknown one is looked for in the background (:mod:`spacegroup`)
        and appears when it arrives. A trajectory is not searched at all, because the
        frame changes faster than the answer could come back and an MD snapshot has no
        symmetry to report anyway.
        """
        from lumacryst.analysis.symmetry import known_spacegroup_label

        sg = known_spacegroup_label(s)
        if sg is None:
            if not playing:
                self._spacegroup.start(s)
            return ""
        return f"Space group {sg}" if sg else ""

    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        for url in event.mimeData().urls():  # each file in its own tab
            if url.isLocalFile():
                self.open_file(url.toLocalFile())

    # ------------------------------------------------------------------ trajectories
    def _follow_indexing(self, data) -> None:
        """Keep the timeline and the status bar up with a scan still running (A05).

        The structure is already drawn: a trajectory is handed over as soon as its
        first frames can be read, and the rest are found on a thread. All that is
        left for the window is to notice the count growing. A timer does it rather
        than a signal from the reader, because the reader is deliberately free of Qt
        and a poll a few times a second is what the eye can follow anyway.
        """
        from lumacryst.gui import loader

        reader = getattr(data, "trajectory", None)
        if reader is None or not getattr(reader, "indexing", False):
            return
        name = Path(reader.path).name

        document = self.document

        def tick() -> None:
            # Followed by document, not by data: stepping to another frame replaces
            # the data, and the timeline must go on growing after that. In another
            # tab the scan is simply left to run, and picked up on coming back.
            here = self.document is document
            known = reader.frames_known
            if here:
                self._sync_timeline()
            if reader.indexing:
                if here and self._frame_fetch is None:
                    self.statusBar().showMessage(f"Reading {name}: {known} frames so far", 2000)
                loader.later(_INDEX_POLL_MS, tick)
            elif here:
                self.statusBar().showMessage(f"{name}: {known} frames", 5000)
                self._sync_timeline()
                self.update_commands()

        loader.later(_INDEX_POLL_MS, tick)

    def set_frame(self, frame: int) -> None:
        """Show frame ``frame`` of the trajectory (M01); the steps apply to every frame."""
        if self.document is None or self.document.n_frames < 2:
            return
        if self._fetch_frame_first(frame):
            return  # on its way from slow storage; shown when it arrives
        before = self.data.structure
        n_atoms = len(before)
        extent = _extent_of(before)
        try:
            self.document.set_frame(frame)
        except Exception as e:  # a broken frame: say so, stay where we were
            self.timeline.set_playing(False)
            QMessageBox.warning(self, "Frame", str(e))
            return
        if len(self.data.structure) != n_atoms:
            self.selection.clear()
        self._forget_picks()
        if self.timeline.frame != self.document.frame:
            self.timeline.blockSignals(True)
            self.timeline.set_frame(self.document.frame)
            self.timeline.blockSignals(False)
        # A trajectory can hold structures of different shapes and sizes (a bulk cell
        # and then a slab, say). When the frame is a different size, frame it again so
        # it stays in the middle of the view instead of drifting off the screen.
        self.refresh(reset_camera=_shape_changed(extent, _extent_of(self.data.structure)))
        self.status_label.setText(self._describe(self.data))
        if self.plots_window is not None and self.plots_window.isVisible():
            self.plots_window.set_frame(self.document.frame)  # the energy graph follows

    def _trajectory_reader(self):
        """The trajectory behind the current tab, or None."""
        from lumacryst.pipeline.document import PipelineState

        doc = self.document
        if doc is None:
            return None
        try:
            return doc.evaluator.evaluate(PipelineState(doc.state.source)).trajectory
        except Exception:
            return None

    def _fetch_frame_first(self, frame: int) -> bool:
        """Fetch a frame off this thread when reading it here would stall the window.

        On storage a few MB/s wide a frame of an MD run takes seconds to arrive, and
        longer while the rest of the file is still being scanned over the same link.
        Read on the thread that draws, that is a frozen window. So a frame that is
        not in memory is fetched on a worker; the view stays on the frame it has,
        playback waits, and the frame is shown when it lands. Dragging the slider
        meanwhile only changes which frame is wanted next. True if that is under way.
        """
        import threading

        from lumacryst.gui import loader

        reader = self._trajectory_reader()
        quick = getattr(reader, "quick", None)
        if quick is None:
            return False
        frame = max(0, min(int(frame), len(reader) - 1))
        if self._frame_fetch is not None:
            self._frame_fetch["wanted"] = frame
            return True
        if quick(frame):
            return False
        job = {"wanted": frame, "frame": frame, "document": self.document, "error": None,
               "playing": self.timeline.timer.isActive()}  # fmt: skip
        self._frame_fetch = job
        self.timeline.timer.stop()  # playback waits for the frame rather than racing on

        def work() -> None:
            try:
                reader[frame]  # parsed into the reader's cache
            except Exception as error:  # shown by the ordinary path when it is asked again
                job["error"] = error

        thread = threading.Thread(target=work, name=f"frame {frame}", daemon=True)
        thread.start()
        rate = f" ({reader.rate:.0f} MB/s)" if getattr(reader, "rate", None) else ""
        self.statusBar().showMessage(f"Reading frame {frame} from slow storage{rate}…")

        def arrived() -> None:
            if thread.is_alive():
                loader.later(60, arrived)
                return
            self._frame_fetch = None
            if self.document is not job["document"]:
                return  # another tab now; the frame is cached for when it is wanted
            self.statusBar().clearMessage()
            target = job["wanted"]
            if job["error"] is None or target != job["frame"]:
                self.set_frame(target)
            else:
                self.timeline.set_playing(False)
                QMessageBox.warning(self, "Frame", str(job["error"]))
                return
            if job["playing"] and self.timeline.play_button.isChecked():
                self.timeline.timer.start()

        loader.later(60, arrived)
        return True

    def _sync_timeline(self) -> None:
        doc = self.document
        n = doc.n_frames if doc is not None else 1
        self.timeline.set_range(n, doc.frame if doc is not None else 0)

    def play(self, on: bool) -> None:
        self.timeline.set_playing(on)

    def bond_rules_dialog(self) -> None:
        """Bond rules (E04): an undoable step, so later edits keep the rules."""
        from lumacryst.gui.bond_dialog import BondRulesDialog

        if self.data is None:
            return
        dlg = BondRulesDialog(self)
        if exec_modal(dlg):
            self.apply_step(dlg.step())

    def code_dialog(self):
        """The pipeline as a Python script (O03)."""
        from lumacryst.gui.code_dialog import CodeDialog

        if self.document is None:
            return None
        dlg = CodeDialog(self)
        exec_modal(dlg)
        return dlg

    def show_palette(self):
        """Command palette (O07): find any tool by name."""
        from lumacryst.gui.palette import CommandPalette

        dlg = CommandPalette(self)
        exec_modal(dlg)
        return dlg

    def tool_labels_dialog(self) -> str:
        """Whether the ribbon shows tool names beside the icons, or icons alone."""
        from PySide6.QtWidgets import QInputDialog

        from lumacryst.gui.ribbon import LABEL_MODES

        labels = {"grid": "Icon grid (names in the tooltips)",
                  "text": "Names beside the icons",
                  "icons": "Names under the large icons only"}  # fmt: skip
        current = self.ribbon.labels
        choice, ok = QInputDialog.getItem(
            self, "Tool Labels", "How should the ribbon label its tools?",
            [labels[m] for m in LABEL_MODES], LABEL_MODES.index(current), False,
        )  # fmt: skip
        if not ok:
            return current
        mode = next(m for m, text in labels.items() if text == choice)
        self.ribbon.set_labels(mode)
        self.statusBar().showMessage(f"Tool labels: {labels[mode]}", 4000)
        return mode

    def set_dark_theme(self, dark: bool) -> None:
        """Dark window chrome (O11): menus, panels and dialogs, saved for next time.
        The canvas has its own switch, because a figure's background is a choice of
        its own and most journals want it white."""
        theme.set_mode("dark" if dark else "light")
        self.apply_theme()

    def set_showcase(self, on: bool) -> None:
        """Render → Showcase When Idle: turn the structure, with captions, after the
        window has been left alone for a while (gui.showcase). Remembered."""
        from lumacryst.gui.showcase import Showcase

        Showcase.set_enabled(on)
        if not on:
            self.showcase.stop()
        self.statusBar().showMessage(
            f"The structure turns after {self.showcase.seconds():.0f} s without input"
            if on else "The idle showcase is off", 5000)  # fmt: skip

    def set_smooth_camera(self, on: bool) -> None:
        """View → Smooth Camera Moves (gui.camera_glide). Remembered."""
        from lumacryst.gui import camera_glide

        camera_glide.set_enabled(on)
        if not on:
            self.glide.finish()

    def showcase_now(self) -> bool:
        """Render → Showcase Now: start the showcase at once, for a talk or a stand.
        Moving the mouse stops it."""
        started = self.showcase.start(manual=True)
        if not started:
            why = self.showcase.can_start(manual=True)
            self.statusBar().showMessage(f"The showcase cannot start: {why}", 5000)
        return started

    def set_dark_canvas(self, dark: bool) -> None:
        """The quick switch; View → Colour has the other backgrounds."""
        from lumacryst.visual.build import resolve_background

        mode = "dark" if dark else "white"
        self.set_style(background_mode=mode, background=resolve_background(mode))

    def color_dialog(self):
        """Colour by element or by a property (E09), with the safety check (G14)."""
        from lumacryst.gui.color_dialog import ColorDialog

        if self.data is None:
            return None
        dlg = ColorDialog(self)
        exec_modal(dlg)  # it applies as you go; Cancel puts the old colours back
        return dlg

    def convert_grid(self, path: str | Path = "", channel: str = "") -> Path | None:
        """Write the open grid as CHGCAR, cube or XSF (F11)."""
        from lumacryst.io.volumetric import write_volumetric

        if self.data is None or self.data.volumetric is None:
            QMessageBox.information(self, "Convert Grid",
                                    "Open volumetric data (CHGCAR, cube, XSF) first.")  # fmt: skip
            return None
        grid = self.data.volumetric
        if channel and channel not in grid.names:
            QMessageBox.warning(self, "Convert Grid",
                                f"This grid has no field called {channel}.")  # fmt: skip
            return None
        if not channel:
            channel = grid.names[0]
            if len(grid.names) > 1:
                channel, ok = QInputDialog.getItem(self, "Convert Grid", "Which field?",
                                                   list(grid.names), 0, False)  # fmt: skip
                if not ok:
                    return None
        if not path:
            stem = Path(self.title or "grid").stem or "grid"
            path, _ = QFileDialog.getSaveFileName(
                self, "Convert Grid", f"{stem}.cube",
                "Gaussian cube (*.cube);;XCrySDen (*.xsf);;VASP (CHGCAR* CHG* LOCPOT* ELFCAR*)",
            )  # fmt: skip
            if not path:
                return None
        try:
            written = write_volumetric(path, self.data.structure, grid, channel)
        except (ValueError, OSError) as e:
            QMessageBox.warning(self, "Convert Grid", str(e))
            return None
        self.statusBar().showMessage(f"Saved {written.name} ({channel})", 6000)
        return written

    def composer_dialog(self):
        """Figure Composer: the open tabs as one multi-panel figure (G15)."""
        from lumacryst.gui.composer_dialog import ComposerDialog

        if self.data is None:
            QMessageBox.information(self, "Figure Composer", "Open a structure first.")
            return None
        self.note_use("figure")
        dlg = ComposerDialog(self)
        exec_modal(dlg)
        return dlg

    def batch_render_dialog(self, paths=()):
        """Render many structure files with one style (G19)."""
        from lumacryst.gui.batch_render_dialog import BatchRenderDialog

        dlg = BatchRenderDialog(self)
        if paths:
            dlg.add(paths)
        exec_modal(dlg)
        return dlg

    def recipe_dialog(self):
        """Figure presets and render recipes (G07, G16)."""
        from lumacryst.gui.recipe_dialog import RecipeDialog

        if self.data is None:
            return None
        dlg = RecipeDialog(self)
        exec_modal(dlg)
        return dlg

    def set_line_art(self, on: bool) -> None:
        """Flat shading with outlines (G13), for printing in one colour."""
        self.set_style(render_mode="line-art" if on else "shaded")

    def camera_state(self) -> dict:
        """A snapshot of where the camera is, safe to keep (the live state is a view
        onto the camera and changes as it moves) and safe to write to a file."""
        from lumacryst.visual.build import json_ready

        self.glide.finish()
        return json_ready(dict(self.active_camera.get_state()))

    def restore_camera(self, state) -> bool:
        """Put the camera back where a project or a recipe says."""
        import numpy as np

        try:
            self.active_camera.set_state({k: np.asarray(v) if isinstance(v, list) else v
                                          for k, v in dict(state).items()})  # fmt: skip
        except (TypeError, ValueError, KeyError):
            log.warning("could not restore the camera")
            return False
        self.canvas.request_draw()
        return True

    def resolve_disorder(self) -> bool:
        """Make an ordered copy of a disordered structure (A02)."""
        from PySide6.QtWidgets import QInputDialog

        from lumacryst.io.occupancy import sites_from
        from lumacryst.pipeline.steps import ResolveDisorder

        sites = sites_from(self.data.metadata) if self.data else {}
        if not sites:
            return False
        choices = ["Keep the majority element of each site",
                   "Draw at random from the occupancies (a random alloy)"]  # fmt: skip
        choice, ok = QInputDialog.getItem(self, "Resolve Disorder",
                                          f"{len(sites)} site(s) to resolve:", choices, 0,
                                          False)  # fmt: skip
        if not ok:
            return False
        if choice == choices[0]:
            return self.apply_step(ResolveDisorder("majority"))
        seed, ok = QInputDialog.getInt(self, "Resolve Disorder", "Random seed:", 0, 0, 10**6)
        return self.apply_step(ResolveDisorder("random", seed)) if ok else False

    def structure_dialog(self, name: str):
        """One of the dialogs that change the structure (B12, B15, B27, B30, B31)."""
        import lumacryst.gui.structure_dialogs as dialogs

        if self.data is None:
            return None
        dlg = getattr(dialogs, name)(self)
        if exec_modal(dlg):
            self.apply_step(dlg.step())
        return dlg

    def spin_spiral_dialog(self, preset=None):
        """Electronic → Spin Spiral (L05): build the spiral, then show its moments."""
        from lumacryst.gui.structure_dialogs import SpinSpiralDialog

        if self.data is None:
            return None
        dlg = SpinSpiralDialog(self)
        if preset is not None:
            dlg.load(preset)
        if exec_modal(dlg):
            self.add_spiral(dlg.step(), dlg.only_magnetic.isChecked())
        return dlg

    def add_spiral(self, step, only_magnetic: bool = True) -> bool:
        """Apply a spin spiral and show it (L05): the moments as arrows long enough to
        read, seen face-on to the plane they turn in, the other atoms hidden if asked
        (Show All brings them back)."""
        from lumacryst.builders.spin_spiral import arrow_length
        from lumacryst.pipeline.steps import StepError

        try:
            result = step.build(self.data)
        except StepError as e:
            QMessageBox.warning(self, "Spin Spiral", str(e))
            return False
        if not self.apply_step(step):
            return False
        self.note_use("L05")
        s = self.data.structure
        largest = float(np.linalg.norm(s.get_property("initial_magmoms"), axis=1).max())
        scale = arrow_length(s, result.magnetic) / largest if largest > 0 else None
        self.set_style(show_moments=True, vector_source="moments", vector_scale=scale)
        if only_magnetic:
            before = set(self.hidden)
            self.hidden = set(range(len(s))) - set(result.magnetic)
            self._hide_changed(before, "Hide the atoms without a moment")
            self.refresh()
        self.look_towards(np.cross(result.e1, result.e2), up=result.e1)
        self.statusBar().showMessage(result.describe(), 10000)
        return True

    def cut_dialog(self):
        """Slice (E12): hide what is on one side of a plane; display only."""
        from lumacryst.gui.cut_dialog import CutDialog

        if self.data is None:
            return None
        dlg = CutDialog(self)
        exec_modal(dlg)
        return dlg

    def show_properties(self):
        """Per-atom properties (A12)."""
        from lumacryst.gui.properties_window import PropertiesWindow

        if self.properties_window is None:
            self.properties_window = PropertiesWindow(self)
        self.properties_window.set_data(self.data)
        self.properties_window.show()
        self.properties_window.raise_()
        return self.properties_window

    def show_coordination(self):
        """Coordination window (H07)."""
        from lumacryst.gui.coordination_window import CoordinationWindow

        self.note_use("coordination")
        if self.coordination_window is None:
            self.coordination_window = CoordinationWindow(self)
        self.coordination_window.set_data(self.data)
        self.coordination_window.show()
        self.coordination_window.raise_()
        return self.coordination_window

    def show_polyhedra_metrics(self):
        """Polyhedron metrics window (H03)."""
        from lumacryst.gui.polyhedra_window import PolyhedraWindow

        self.note_use("polyhedra", "coordination")
        if self.polyhedra_window is None:
            self.polyhedra_window = PolyhedraWindow(self)
        self.polyhedra_window.set_data(self.data)
        self.polyhedra_window.show()
        self.polyhedra_window.raise_()
        return self.polyhedra_window

    def show_wavefunction(self):
        """Wavefunction analysis window (F12)."""
        from lumacryst.gui.wavefunction_window import WavefunctionWindow

        if self.data is None or self.data.electronic is None:
            QMessageBox.information(self, "Wavefunction Analysis",
                                    "Open a DFT run with bands first (vasprun.xml).")  # fmt: skip
            return None
        self.note_use("wavefunction")
        if self.wavefunction_window is None:
            self.wavefunction_window = WavefunctionWindow(self)
        self.wavefunction_window.set_data(self.data)
        self.wavefunction_window.show()
        self.wavefunction_window.raise_()
        return self.wavefunction_window

    def show_alignment(self):
        """Potential alignment window (F13)."""
        from lumacryst.gui.alignment_window import AlignmentWindow

        if self.data is None or self.data.volumetric is None:
            QMessageBox.information(self, "Potential Alignment",
                                    "Open the defect supercell's LOCPOT first.")  # fmt: skip
            return None
        self.note_use("alignment")
        if self.alignment_window is None:
            self.alignment_window = AlignmentWindow(self)
        self.alignment_window.set_data(self.data)
        self.alignment_window.show()
        self.alignment_window.raise_()
        return self.alignment_window

    def show_bond_valence(self):
        """Bond-valence window (H04)."""
        from lumacryst.gui.valence_window import ValenceWindow

        self.note_use("bond_valence")
        if self.valence_window is None:
            self.valence_window = ValenceWindow(self)
        self.valence_window.set_data(self.data)
        self.valence_window.show()
        self.valence_window.raise_()
        return self.valence_window

    def show_coverage(self):
        """Identify Coverage window (D08)."""
        from lumacryst.gui.coverage_window import CoverageWindow

        if self.coverage_window is None:
            self.coverage_window = CoverageWindow(self)
        self.coverage_window.set_data(self.data)
        self.coverage_window.show()
        self.coverage_window.raise_()
        return self.coverage_window

    def show_diffraction(self, tab: int = 0):
        """Simulated powder and electron diffraction (H06, H09)."""
        from lumacryst.gui.diffraction_window import DiffractionWindow

        if self.data is None or self.data.structure is None:
            QMessageBox.information(self, "Simulated Diffraction", "Open a structure first.")
            return None
        if not self.data.structure.has_cell:
            QMessageBox.information(
                self, "Simulated Diffraction",
                "Diffraction needs a periodic crystal: a molecule has no lattice planes.",
            )  # fmt: skip
            return None
        self.note_use("diffraction")
        if self.diffraction_window is None:
            self.diffraction_window = DiffractionWindow(self)
        self.diffraction_window.tabs.setCurrentIndex(int(tab))
        self.diffraction_window.set_data(self.data)
        self.diffraction_window.show()
        self.diffraction_window.raise_()
        return self.diffraction_window

    def show_stm(self):
        """Simulated STM image (H08)."""
        from lumacryst.gui.stm_window import STMWindow

        if self.data is None:
            QMessageBox.information(self, "Simulated STM", "Open a structure first.")
            return None
        self.note_use("stm")
        if self.stm_window is None:
            self.stm_window = STMWindow(self)
        self.stm_window.set_data(self.data)
        self.stm_window.show()
        self.stm_window.raise_()
        return self.stm_window

    def show_plots(self, tab: int = 0):
        """Distributions of per-atom data, and the run log (M08, M12)."""
        from lumacryst.gui.plots_window import PlotsWindow

        if self.data is None and tab != 3:
            QMessageBox.information(self, "Distributions", "Open a structure first.")
            return None
        self.note_use("plots")
        if self.plots_window is None:
            self.plots_window = PlotsWindow(self)
        self.plots_window.tabs.setCurrentIndex(int(tab))
        self.plots_window.set_data(self.data)
        self.plots_window.show()
        self.plots_window.raise_()
        return self.plots_window

    def process_trajectory_dialog(self):
        """Unwrap, hold the centre of mass still, smooth or time-average (M07)."""
        if self.data is None or self.data.trajectory is None:
            QMessageBox.information(
                self, "Clean Up a Trajectory",
                "This works on a trajectory: open a multi-frame file first.",
            )  # fmt: skip
            return None
        from lumacryst.gui.trajectory_dialog import TrajectoryDialog

        dlg = TrajectoryDialog(self.data, self)
        if exec_modal(dlg):
            self.apply_step(ProcessTrajectory(**dlg.params()))
        return dlg

    def show_optical(self, tab: int = 0):
        """Optical constants and band centres (L01, D15)."""
        from lumacryst.gui.optical_window import OpticalWindow

        if self.data is None or self.data.electronic is None:
            QMessageBox.information(
                self, "Optical Constants",
                "Open a finished DFT run (vasprun.xml) first: these come from its "
                "dielectric function and its density of states.",
            )  # fmt: skip
            return None
        self.note_use("optical" if tab == 0 else "dband")
        if self.optical_window is None:
            self.optical_window = OpticalWindow(self)
        self.optical_window.tabs.setCurrentIndex(int(tab))
        self.optical_window.set_data(self.data)
        self.optical_window.show()
        self.optical_window.raise_()
        return self.optical_window

    def show_symmetry_elements(self):
        """Draw the symmetry elements of the crystal (C04)."""
        from lumacryst.gui.symmetry_elements_dialog import SymmetryElementsWindow

        if self.symmetry_elements_window is None:
            self.symmetry_elements_window = SymmetryElementsWindow(self)
        self.symmetry_elements_window.set_data(self.data)
        self.symmetry_elements_window.show()
        self.symmetry_elements_window.raise_()
        self.note_use("symmetry")
        return self.symmetry_elements_window

    def show_fermi_surface(self):
        """Fermi surface from a uniform-mesh run (J06)."""
        from lumacryst.gui.fermi_window import FermiSurfaceWindow

        if self.fermi_window is None:
            self.fermi_window = FermiSurfaceWindow(self)
        self.fermi_window.set_data(self.data)
        self.fermi_window.show()
        self.fermi_window.raise_()
        return self.fermi_window

    def show_unfolding(self):
        """Band unfolding of a supercell (J05)."""
        from lumacryst.gui.unfold_window import UnfoldWindow

        if self.unfold_window is None:
            self.unfold_window = UnfoldWindow(self)
        self.unfold_window.set_data(self.data)
        self.unfold_window.show()
        self.unfold_window.raise_()
        return self.unfold_window

    def show_phonons(self):
        """Phonons with phonopy (K05) and their modes (E17)."""
        from lumacryst.gui.phonon_window import PhononWindow

        if self.phonon_window is None:
            self.phonon_window = PhononWindow(self)
        self.phonon_window.set_data(self.data)
        self.phonon_window.show()
        self.phonon_window.raise_()
        return self.phonon_window

    def show_clusters(self):
        """Cluster analysis (M09)."""
        from lumacryst.gui.strain_cluster_windows import ClustersWindow

        if self.clusters_window is None:
            self.clusters_window = ClustersWindow(self)
        self.clusters_window.set_data(self.data)
        self.clusters_window.show()
        self.clusters_window.raise_()
        return self.clusters_window

    def recoil_dialog(self):
        """A primary knock-on atom for a displacement cascade (R37)."""
        if not self.data or self.data.structure is None:
            return None
        from lumacryst.gui.radiation_windows import RecoilDialog

        chosen = next(iter(self.selection)) if len(self.selection) == 1 else None
        dlg = RecoilDialog(self.data.structure, self, atom=chosen)
        done = exec_modal(dlg)
        params = dlg.params()
        dlg.deleteLater()
        if done:
            self.apply_step(SetRecoil(**params))
            self.set_selection([params["atom"]])
        return done

    def lammps_inputs_dialog(self, folder=None):
        """A LAMMPS run of the open structure: minimisation, MD, or a tensile or shear
        test, written to a folder (R56)."""
        if not self.data or self.data.structure is None:
            return None
        from lumacryst.gui.lammps_dialog import LammpsInputsDialog
        from lumacryst.io.lammps_inputs import LammpsInputError

        if folder is None and self.data.source:
            folder = Path(self.data.source).parent / "lammps"
        dlg = LammpsInputsDialog(self.data.structure, self, folder=folder)
        result = None
        if exec_modal(dlg):
            try:
                result = dlg.write()
            except (LammpsInputError, OSError) as error:
                QMessageBox.warning(self, "LAMMPS Inputs", str(error))
            else:
                QMessageBox.information(self, "LAMMPS Inputs", result.summary())
        dlg.deleteLater()
        return result

    def cascade_inputs_dialog(self, folder=None):
        """LAMMPS inputs for the cascade the recoil starts (R41)."""
        if not self.data or self.data.structure is None:
            return None
        from lumacryst.gui.radiation_windows import CascadeInputsDialog
        from lumacryst.io.cascade_inputs import CascadeInputError

        if folder is None and self.data.source:
            folder = Path(self.data.source).parent / "cascade"
        dlg = CascadeInputsDialog(self.data.structure, self, folder=folder)
        done = exec_modal(dlg)
        result = None
        if done:
            try:
                result = dlg.write()
            except (CascadeInputError, OSError) as error:
                QMessageBox.warning(self, "Cascade Inputs", str(error))
            else:
                QMessageBox.information(self, "Cascade Inputs", result.summary())
        dlg.deleteLater()
        return result

    def _dump_types(self, path):
        """The unnamed atom types of a dump; found on a worker on a network drive, since
        it takes reading the first frame."""
        from lumacryst.core.storage import is_remote
        from lumacryst.gui import loader
        from lumacryst.io import trajectory as tr

        if not is_remote(path):
            return tr.dump_types(path)
        types, error = loader.run_in_background(
            self, lambda _report: tr.dump_types(path), "Opening", f"Reading {Path(path).name}…"
        )
        if error is not None:
            log.warning("could not look for atom types in %s: %s", Path(path).name, error)
        return types

    def ask_dump_species(self, path) -> bool:
        """Elements for the atom types of a LAMMPS dump that names none.

        Asked once per file; the answer is remembered. False if the user cancels."""
        from lumacryst.io import trajectory as tr

        types = self._dump_types(path)
        if not types:
            return True
        known = tr.remembered_species(path) or {}
        if all(t in known for t in types):
            return True
        from lumacryst.gui.radiation_windows import DumpSpeciesDialog

        guess = {**tr.guess_species(path, types), **known}
        dlg = DumpSpeciesDialog(Path(path).name, types, guess, self)
        done = exec_modal(dlg)
        if done:
            tr.remember_species(path, tr.check_species(dlg.species(), types))
        dlg.deleteLater()
        return bool(done)

    def show_cascade(self):
        """Defects through a cascade, their clusters, and dpa (R38, R39, R40)."""
        from lumacryst.gui.radiation_windows import CascadeWindow

        if self.cascade_window is None:
            self.cascade_window = CascadeWindow(self)
        self.cascade_window.set_data(self.data)
        self.cascade_window.show()
        self.cascade_window.raise_()
        return self.cascade_window

    def show_atomic_strain(self):
        """Atomic strain against a reference (M05)."""
        from lumacryst.gui.strain_cluster_windows import AtomicStrainWindow

        if self.strain_window is None:
            self.strain_window = AtomicStrainWindow(self)
        self.strain_window.set_data(self.data)
        self.strain_window.show()
        self.strain_window.raise_()
        return self.strain_window

    def show_hydrogen(self):
        """Hydrogen diffusion from MD at several temperatures (R59)."""
        from lumacryst.gui.hydrogen_window import HydrogenWindow

        if getattr(self, "hydrogen_window", None) is None:
            self.hydrogen_window = HydrogenWindow(self)
        self.hydrogen_window.set_data(self.data)
        self.hydrogen_window.show()
        self.hydrogen_window.raise_()
        return self.hydrogen_window

    def show_salt(self):
        """Salt Interface window (M13, M14, B38)."""
        from lumacryst.gui.salt_window import SaltWindow

        if self.salt_window is None:
            self.salt_window = SaltWindow(self)
        self.salt_window.set_data(self.data)
        self.salt_window.show()
        self.salt_window.raise_()
        return self.salt_window

    def set_surface_overlay(self, mesh, opacity: float = 0.45) -> None:
        """Draw a surface mesh (E16) over the structure it was built from; None removes
        it. It is display only, and goes when the structure it belongs to changes."""
        if mesh is None or not len(mesh.faces):
            self._surface = None
        else:
            self._surface = {"mesh": mesh, "opacity": float(opacity), "document": self.document,
                             "frame": self.document.frame if self.document else 0,
                             "atoms": len(self.data.structure) if self.data else 0}  # fmt: skip
        self.refresh()

    def _surface_batch(self):
        from lumacryst.visual.scene import MeshBatch

        s = self._surface
        if s is None or self.data is None or self.document is None:
            return None
        if (s["document"] is not self.document or s["frame"] != self.document.frame
                or s["atoms"] != len(self.data.structure)):  # fmt: skip
            self._surface = None  # another structure now: the mesh is not its surface
            return None
        mesh = s["mesh"]
        tri = mesh.vertices[mesh.faces]  # (F, 3, 3): flat shading, a normal per face
        normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
        return MeshBatch(tri.reshape(-1, 3), np.arange(3 * len(tri)).reshape(-1, 3),
                         np.repeat(normal, 3, axis=0), (0.35, 0.6, 0.9, s["opacity"]),
                         role="surface-mesh")  # fmt: skip

    def set_dislocation_overlay(self, result, radius: float = 0.6) -> None:
        """Draw dislocation lines (N08) over the structure they were found in, coloured
        by Burgers vector family; None removes them. Display only, like the surface."""
        if result is None or not result.lines:
            self._dislocations = None
        else:
            self._dislocations = {
                "result": result,
                "radius": float(radius),
                "document": self.document,
                "frame": self.document.frame if self.document else 0,
                "atoms": len(self.data.structure) if self.data else 0,
            }
        self.refresh()

    def _dislocation_batch(self):
        d = self._dislocations
        if d is None or self.data is None or self.document is None:
            return None
        from lumacryst.gui.md_extra_windows import family_colour
        from lumacryst.visual.scene import CylinderBatch

        if (d["document"] is not self.document or d["frame"] != self.document.frame
                or d["atoms"] != len(self.data.structure)):  # fmt: skip
            self._dislocations = None  # another structure now: these are not its lines
            return None
        p0, p1, colours = [], [], []
        for line in d["result"].lines:
            p0.append(line.points[:-1])
            p1.append(line.points[1:])
            colours.append(np.tile(family_colour(line.family), (len(line.points) - 1, 1)))
        p0, p1, colours = np.vstack(p0), np.vstack(p1), np.vstack(colours)
        return CylinderBatch(p0, p1, np.full(len(p0), d["radius"]), colours, colours)

    def _analysis_window(self, attribute: str, factory):
        window = getattr(self, attribute, None)
        if window is None:
            window = factory(self)
            setattr(self, attribute, window)
        window.set_data(self.data)
        window.show()
        window.raise_()
        return window

    def show_vdos(self):
        """Vibrational density of states from an MD run (M11)."""
        from lumacryst.gui.md_extra_windows import VdosWindow

        self.note_use("vdos")
        return self._analysis_window("vdos_window", VdosWindow)

    def show_structure_factor(self):
        """Structure factor and spatial correlations (M10)."""
        from lumacryst.gui.md_extra_windows import StructureFactorWindow

        return self._analysis_window("sq_window", StructureFactorWindow)

    def show_rings(self):
        """Ring statistics (N10)."""
        from lumacryst.gui.md_extra_windows import RingsWindow

        self.note_use("rings")
        return self._analysis_window("rings_window", RingsWindow)

    def show_surface_mesh(self):
        """Surface mesh, area, volume and voids (E16)."""
        from lumacryst.gui.md_extra_windows import SurfaceWindow

        self.note_use("surface_mesh")
        return self._analysis_window("surface_window", SurfaceWindow)

    def show_grains(self):
        """Grain segmentation (N09)."""
        from lumacryst.gui.md_extra_windows import GrainsWindow

        self.note_use("ptm")
        return self._analysis_window("grains_window", GrainsWindow)

    def show_dislocations(self):
        """Dislocation analysis (N08)."""
        from lumacryst.gui.md_extra_windows import DislocationsWindow

        self.note_use("ptm")
        self.note_use("dislocation_lines")
        return self._analysis_window("dislocations_window", DislocationsWindow)

    def show_rdf(self):
        """RDF window (M02)."""
        from lumacryst.gui.md_windows import RDFWindow

        if self.rdf_window is None:
            self.rdf_window = RDFWindow(self)
        self.rdf_window.set_data(self.data)
        self.rdf_window.show()
        self.rdf_window.raise_()
        return self.rdf_window

    def show_distributions(self):
        """Bond length and angle distributions (M06)."""
        from lumacryst.gui.md_windows import DistributionWindow

        if self.distribution_window is None:
            self.distribution_window = DistributionWindow(self)
        self.distribution_window.set_data(self.data)
        self.distribution_window.show()
        self.distribution_window.raise_()
        self.note_use("M06")
        return self.distribution_window

    def show_msd(self):
        """MSD window (M03)."""
        from lumacryst.gui.md_windows import MSDWindow

        if self.msd_window is None:
            self.msd_window = MSDWindow(self)
        self.msd_window.set_data(self.data)
        self.msd_window.show()
        self.msd_window.raise_()
        return self.msd_window

    # ------------------------------------------------------------------ measure (H01)
    @property
    def measuring(self) -> bool:
        return (
            self.measure_panel is not None
            and self.measure_panel.isVisible()
            and self.actions["analyze.measure"].isChecked()
        )

    def set_measure_mode(self, on: bool) -> None:
        """Measure tool: clicks pick atoms for distances, angles and dihedrals."""
        from lumacryst.gui.measure_panel import MeasurePanel

        if not on:
            if self.measure_panel is not None:
                self.measure_panel.hide()
            self._forget_picks()
            self.actions["analyze.measure"].setChecked(False)
            self.refresh()
            return
        if self.measure_panel is None:
            self.measure_panel = MeasurePanel(self)
            self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.measure_panel)
            self._follow_dock(self.measure_panel, "analyze.measure")
            self.measure_panel.changed.connect(self.refresh)
            self.measure_panel.closed.connect(lambda: self.set_measure_mode(False))
        self.actions["analyze.measure"].setChecked(True)
        self.measure_panel.show()
        self.measure_panel.raise_()
        order = [i for i in self._selection_order if i in self.selection]
        if self.data is not None and 2 <= len(order) <= 4:
            # the selected atoms, in the order they were selected (minimum images)
            from lumacryst.analysis.geometry import chain

            panel = self.measure_panel
            panel.set_kind(len(order))
            for atom, pos in zip(order, chain(self.data.structure, order), strict=True):
                panel.add_pick(atom, pos, self.data.structure)
        self.statusBar().showMessage("Measure: click atoms in the view (press M again to stop).",
                                     6000)  # fmt: skip

    def _measure_click(self, hit, info) -> None:
        panel = self.measure_panel
        if not hit or hit[0] != "atom":
            panel.reset()
            self.clear_selection()
            return
        position = self.graph.pick_position(info)
        m = panel.add_pick(hit[1], position, self.data.structure)
        self.set_selection([a for a, _ in panel.picks])
        if m is not None:
            self.statusBar().showMessage(m.text, 10000)

    def _forget_picks(self) -> None:
        self._picked = {}  # positions clicked before the edit mean nothing after it
        if self.measure_panel is not None:
            self.measure_panel.blockSignals(True)
            self.measure_panel.reset()
            self.measure_panel.blockSignals(False)

    # ------------------------------------------------------------------ trails (E15)
    def toggle_trails(self, on: bool | None = None) -> bool:
        """Draw the path each atom took over the trajectory (E15)."""
        if on is None:
            on = not self.show_trails
        on = bool(on)
        if on and (self.data is None or self.data.trajectory is None):
            self.statusBar().showMessage(
                "Trails need a trajectory: open a multi-frame file first.", 8000
            )
            self.actions["dyn.trails"].setChecked(False)
            return False
        self.show_trails = on
        self._trails = None  # recomputed on the next draw
        self.actions["dyn.trails"].setChecked(on)
        self.refresh()
        return on

    def _trail_overlay(self):
        """The trajectory lines, computed once and kept until the trajectory changes."""
        if not self.show_trails or self.data is None:
            return None
        reader = self.data.trajectory
        if reader is None or len(reader) < 2:
            return None
        from lumacryst.visual.scene import LineSegments

        if self._trails is None:
            from lumacryst.analysis.trajectory_tools import TrajectoryToolError, trails

            try:
                positions, cells, _frames = reader.positions(step=max(1, len(reader) // 400))
                self._trails = trails(positions, cells, window=self.trail_smoothing)
            except (TrajectoryToolError, ValueError, OSError) as error:
                self.statusBar().showMessage(f"Could not draw the trails: {error}", 8000)
                self.show_trails = False
                return None
        segments = self._trails.segments()
        if not len(segments):
            return None
        return LineSegments(segments, color=(0.20, 0.45, 0.85, 0.75), width=1.2)

    def _measure_overlay(self):
        from lumacryst.visual.scene import LineSegments

        panel = self.measure_panel
        if panel is None or not panel.isVisible() or len(panel.picks) < 2:
            return None
        pts = np.array([p for _, p in panel.picks], float)
        segments = np.stack([pts[:-1], pts[1:]], axis=1).reshape(-1, 3)
        return LineSegments(segments, color=(0.9, 0.38, 0.0, 1.0), width=2.5, dashed=True,
                            on_top=True)  # fmt: skip

    # ------------------------------------------------------------------ projects
    def _mark_clean(self) -> None:
        self._clean = (self.document.state, self.style_) if self.document else None
        self._update_title()

    @property
    def is_modified(self) -> bool:
        """Unsaved changes: steps or display settings differ from the last save/open."""
        if self.document is None:
            return False
        return self._clean != (self.document.state, self.style_)

    def _update_title(self) -> None:
        name = self.project_path.name if self.project_path else self._title
        if not name or self.document is None:
            self.setWindowTitle("LumaCryst")
            return
        star = " *" if self.is_modified else ""
        if star and hasattr(self, "_autosave_soon"):
            self._autosave_soon.start()  # a recovery copy shortly (R31)
        self.setWindowTitle(f"{name}{star} — LumaCryst")
        i = self._tab_index(self._session)
        if i >= 0:
            self.doc_tabs.setTabText(i, f"{name}{star}")
            source = self.document.state.source
            path = getattr(source, "path", None) or self.project_path
            self.doc_tabs.setTabToolTip(i, redact_home(str(path)) if path else name)

    def maybe_discard(self) -> bool:
        """True if the current work may be replaced: nothing unsaved, or the user saved
        it or chose to discard it."""
        if not self.confirm_discard or not self.is_modified:
            return True
        name = self.project_path.name if self.project_path else self._title or "this session"
        buttons = (QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Discard
                   | QMessageBox.StandardButton.Cancel)  # fmt: skip
        box = QMessageBox(QMessageBox.Icon.Question, "Unsaved changes",
                          f"Save the changes to {name}?", buttons, self)  # fmt: skip
        answer = box.exec()
        if answer == QMessageBox.StandardButton.Save:
            return self.save_project()
        return answer == QMessageBox.StandardButton.Discard

    def view_state(self) -> dict:
        from lumacryst.visual.build import style_to_dict

        return {"style": style_to_dict(self.style_),
                "camera": self.camera_state(),
                "frame": self.document.frame if self.document else 0}  # fmt: skip

    def save_project(self, path: str | Path | None = None, embed: bool | None = None) -> bool:
        """Save to ``path``, else to the current project file, else ask for a name."""
        if self.document is None:
            return False
        path = path or self.project_path
        if path is None:
            return self.save_project_as()
        from lumacryst.io import project

        if embed is None:
            embed = True
            size = project.embedded_size(self.document.state)
            if size > 300e6:
                answer = QMessageBox.question(
                    self, "Large data files",
                    f"The data files are {size / 1e6:.0f} MB. Copy them into the project "
                    "(it then opens anywhere), or only link to them (a small project file "
                    "that needs the files where they are now)?\n\nYes: copy them.   "
                    "No: link to them.")  # fmt: skip
                embed = answer != QMessageBox.StandardButton.No
        try:
            saved = project.save(path, self.document.state, self.view_state(), embed=embed)
        except project.ProjectError as e:
            QMessageBox.warning(self, "Could not save", str(e))
            return False
        self.project_path = saved
        self._mark_clean()
        if self._session is not None:
            self._autosave.forget(str(id(self._session)))
        self.keep_thumbnail()  # its picture on the welcome page
        self.statusBar().showMessage(f"Saved {saved.name}", 4000)
        return True

    def save_project_as(self) -> bool:
        if self.document is None:
            return False
        start = self.project_path or Path(Path(self._title).stem + ".lumacryst")
        path, _ = QFileDialog.getSaveFileName(self, "Save Project", str(start),
                                              "LumaCryst project (*.lumacryst)")  # fmt: skip
        return self.save_project(path) if path else False

    def open_project(self, path: str | Path) -> bool:
        from lumacryst.io import project
        from lumacryst.pipeline.steps import StepError
        from lumacryst.visual.build import style_from_dict

        try:
            proj = project.load(path)
            document = Document.from_state(proj.state)
        except (project.ProjectError, ReadError, StepError, OSError) as e:
            QMessageBox.warning(self, "Could not open project", str(e))
            return False
        self.activate(document, Path(path).name, project_path=Path(path),
                      style=style_from_dict(proj.view.get("style", {})),
                      frame=int(proj.view.get("frame", 0) or 0),
                      camera=proj.view.get("camera"))  # fmt: skip
        n = len(document.state.steps)
        message = f"Opened {self.project_path.name}" + (
            f" ({n} step{'s' if n != 1 else ''}, each can be undone)" if n else ""
        )
        if proj.notes:
            message += "; " + "; ".join(proj.notes)
        self.statusBar().showMessage(message, 10000)
        return True

    def changeEvent(self, event) -> None:
        """Follow the desktop when it switches between light and dark themes.

        WindowActivate is checked as well as the palette events, because not
        every desktop and Qt platform plugin delivers one: a user changed their
        desktop from dark to light and the ribbon stayed dark. Re-reading the
        palette when the window is activated catches the common case, where the
        theme changed while the app was in the background. ``apply_theme`` only
        does work when something has actually changed, so this is cheap.
        """
        if event.type() in (
            QEvent.Type.PaletteChange,
            QEvent.Type.ApplicationPaletteChange,
            QEvent.Type.ThemeChange,
            QEvent.Type.WindowActivate,
        ):
            self.apply_theme()
        super().changeEvent(event)

    def apply_theme(self) -> None:
        """Re-colour the ribbon, icons and tooltips for the current palette.

        Called on window activation as well as on a palette change, so it must
        do nothing when nothing moved.
        """
        if not hasattr(self, "ribbon"):
            return
        dark = theme.is_dark()
        if getattr(self, "_theme_dark", None) == dark:
            return
        self._theme_dark = dark
        self.ribbon.apply_theme()
        if self.style_.background_mode == "theme":
            from lumacryst.visual.build import resolve_background

            self.set_style(background=resolve_background("theme", theme.is_dark()))
        for cid, action in self.actions.items():
            action.setIcon(iconset.icon(self.registry[cid].icon))
        self.update_commands()

    def closeEvent(self, event) -> None:
        if not self.maybe_discard_all():
            event.ignore()
            return
        self.keep_thumbnail()
        self.toasts.clear()
        if self.stall_watch is not None:
            self.stall_watch.stop()
        self._autosave_timer.stop()
        self._autosave_soon.stop()
        self._autosave.close()  # a clean exit: nothing to recover next time (R31)
        self._shut_down()
        event.accept()

    # ------------------------------------------------------------ crash recovery (R31)
    def autosave(self) -> int:
        """Write every tab with unsaved changes to this run's recovery folder; drop the
        copies of tabs that are saved or closed. Returns how many were written."""
        from lumacryst.io import project
        from lumacryst.visual.build import style_to_dict

        written = 0
        open_keys = set()
        if self._session is not None:
            # the active tab's state lives in the window until it is stored
            self._session.document, self._session.title = self.document, self._title
            self._session.project_path = self.project_path
            self._session.style, self._session.clean = self.style_, self._clean
        for s in self.sessions:
            key = str(id(s))
            open_keys.add(key)
            if s.document is None or not s.is_modified:
                self._autosave.forget(key)
                continue
            view = {"style": style_to_dict(s.style), "camera": s.camera,
                    "frame": s.document.frame}  # fmt: skip
            try:
                token = (s.document.state, s.style)
                written += self._autosave.save(key, s.document.state, view, s.name,
                                               s.project_path, token)  # fmt: skip
            except (project.ProjectError, OSError, ValueError, TypeError) as error:
                log.warning("could not keep a recovery copy of %s: %s", s.name, error)
        for key in self._autosave.keys() - open_keys:
            self._autosave.forget(key)
        return written

    def offer_recovery(self, answer=None) -> int:
        """After a run that did not close properly: offer its unsaved tabs back.
        ``answer`` ("recover", "discard" or "later") skips the question. Returns how
        many tabs were opened."""
        from datetime import datetime

        from lumacryst.io import project, recovery
        from lumacryst.pipeline.steps import StepError
        from lumacryst.visual.build import style_from_dict

        found = recovery.orphans()
        if not found:
            return 0
        tabs = [e for o in found for e in o.entries]
        if answer is None:
            when = datetime.fromtimestamp(found[0].saved_at).strftime("%d %b %Y %H:%M")
            names = "\n".join(f"  • {e.title}" for e in tabs[:12])
            more = f"\n  … and {len(tabs) - 12} more" if len(tabs) > 12 else ""
            reply = QMessageBox.question(
                self, "Recover unsaved tabs",
                f"LumaCryst did not close properly last time. {len(tabs)} tab(s) with "
                f"unsaved changes were kept (last copy {when}):\n\n{names}{more}\n\n"
                "Yes: open them again.   No: discard them.   Cancel: ask next time.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
                | QMessageBox.StandardButton.Cancel)  # fmt: skip
            answer = {QMessageBox.StandardButton.Yes: "recover",
                      QMessageBox.StandardButton.No: "discard"}.get(reply, "later")  # fmt: skip
        if answer == "later":
            return 0
        opened = 0
        for orphan in found:
            if answer == "recover":
                for entry in orphan.entries:
                    try:
                        proj = project.load(orphan.path(entry))
                        document = Document.from_state(proj.state)
                    except (project.ProjectError, ReadError, StepError, OSError) as e:
                        log.warning("could not recover %s: %s", entry.title, e)
                        continue
                    original = Path(entry.project_path) if entry.project_path else None
                    self.activate(document, f"{entry.title} (recovered)",
                                  project_path=original,
                                  style=style_from_dict(proj.view.get("style", {})),
                                  frame=int(proj.view.get("frame", 0) or 0),
                                  camera=proj.view.get("camera"))  # fmt: skip
                    self._clean = None  # unsaved until the user saves it
                    self._update_title()
                    opened += 1
            recovery.discard(orphan)
        if opened:
            self.statusBar().showMessage(f"Recovered {opened} tab(s); save them to keep "
                                         "them.", 10000)  # fmt: skip
        return opened

    def _shut_down(self) -> None:
        """Let go of the things that outlive the widget tree (A08).

        One window closing must not leave a draw callback or a background symmetry
        search pointing at a canvas Qt is about to delete — with several windows open
        that is no longer only an exit-time nicety.
        """
        showcase = getattr(self, "showcase", None)
        if showcase is not None:
            showcase.shut_down()
        # the window's own tool windows and dialogs go with it (a Wulff or Phonons
        # window left open would otherwise outlive it, with its jobs)
        for child in self.findChildren(QWidget):
            if child.isWindow() and child.isVisible():
                with contextlib.suppress(Exception):
                    child.close()
        if self._live_render is not None:
            self._live_render.shutdown()
        if not any(isinstance(w, MainWindow) and w is not self and w.isVisible()
                   for w in QApplication.topLevelWidgets()):  # fmt: skip
            from lumacryst.analysis import calculator_process

            calculator_process.shutdown()  # a job that waits for it then ends at once
        for session in list(self._jobs):
            self._drop_job(session)
        for job in self._old_jobs:
            with contextlib.suppress(Exception):
                job.wait(3000)
        if self.console is not None:
            self.console.shut_down()
        lookup = getattr(self, "_spacegroup", None)
        if lookup is not None:
            with contextlib.suppress(Exception):
                lookup.wait(200)
        with contextlib.suppress(Exception):
            self.canvas.request_draw(None)
        MainWindow._forget_window(self)

    # ------------------------------------------------------------------ export
    def export_dialog(self) -> None:
        if self.data is None:
            QMessageBox.information(self, "Export Image", "Open a structure first.")
            return
        dlg = self.export_image_dialog()
        if not exec_modal(dlg):
            return
        path, chosen = QFileDialog.getSaveFileName(self, "Save Image", "structure.pdf",
                                                   EXPORT_FILTERS, EXPORT_DEFAULT)  # fmt: skip
        if not path:
            return
        from lumacryst.io.images import suffix_for_filter

        target = suffix_for_filter(path, chosen, EXPORT_FILTERS)
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            self.export_image(
                target, dlg.scale.currentData(), dlg.transparent.isChecked(),
                vector="drawing" in (chosen or ""), white_background=dlg.white.isChecked(),
                crop=dlg.preview.crop,
            )  # fmt: skip
        except Exception as error:  # say so: a 4× picture once failed without a word
            QApplication.restoreOverrideCursor()
            log.warning("could not export %s", target.name, exc_info=True)
            QMessageBox.warning(self, "Export Image",
                                f"Could not save {target.name}: {error}\n\nA smaller "
                                "resolution may work on this graphics card.")  # fmt: skip
            return
        QApplication.restoreOverrideCursor()
        if not Path(target).is_file():
            QMessageBox.warning(self, "Export Image", f"{target.name} was not written.")
            return
        self.statusBar().showMessage(f"Saved {target}", 6000)

    def export_image_dialog(self) -> QDialog:
        """The Export Image dialog: resolution, background, and a preview of the view
        on which a crop can be dragged (made separately so tests can drive it)."""
        from lumacryst.gui.crop_widget import CropPreview
        from lumacryst.visual import region

        dlg = QDialog(self)
        dlg.setWindowTitle("Export Image")
        w, h = self.canvas.get_logical_size()
        dlg.scale = scale = QComboBox()
        for k in (1, 2, 4):
            scale.addItem("", k)
        scale.setCurrentIndex(1)
        dlg.transparent = transparent = QCheckBox("Transparent background")
        dlg.white = white = QCheckBox("White background")
        white.setToolTip("Save on white whatever the canvas colour is. The view does not change.")
        white.setChecked(self._dark_canvas())  # a dark canvas is for working, not for a page
        transparent.toggled.connect(lambda on: white.setEnabled(not on))
        dlg.preview = preview = CropPreview(self._export_preview())
        whole = QPushButton("Whole View")
        fit = QPushButton("Fit to Structure")
        fit.setToolTip("Crop to what is drawn, with a small margin")
        whole.clicked.connect(lambda: preview.set_crop(region.FULL))

        def fit_crop() -> None:
            img = self._export_preview(white=False)
            preview.set_crop(region.content_box(img, background=self.style_.background))

        fit.clicked.connect(fit_crop)

        def relabel(*_) -> None:
            for i in range(scale.count()):
                k = scale.itemData(i)
                full_w, full_h = max(16, int(w * k)), max(16, int(h * k))
                x0, y0, x1, y1 = region.crop_pixels(preview.crop, full_w, full_h)
                scale.setItemText(i, f"{k}×  ({x1 - x0} × {y1 - y0} px)")

        preview.changed.connect(relabel)
        relabel()
        buttons = QHBoxLayout()
        buttons.addWidget(whole)
        buttons.addWidget(fit)
        buttons.addStretch(1)
        hint = QLabel("Drag on the picture to save only part of the view; drag inside the "
                      "box to move it.")  # fmt: skip
        hint.setWordWrap(True)
        form = QFormLayout(dlg)
        form.addRow(preview)
        form.addRow(hint)
        form.addRow(buttons)
        form.addRow("Resolution", scale)
        form.addRow("", white)
        form.addRow("", transparent)
        bb = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        form.addRow(bb)
        return dlg

    def _export_preview(self, white: bool = False):
        """A small picture of the view as it will be saved, for choosing a crop."""
        w, h = self.canvas.get_logical_size()
        scale = min(1.0, 520.0 / max(w, h, 1))
        size = (max(16, int(w * scale)), max(16, int(h * scale)))
        style = self.style_
        if white:
            style = replace(style, background=(1.0, 1.0, 1.0, 1.0), background_mode="white",
                            background_top_mode="none")  # fmt: skip
        rs = build_scene(self.data, style)
        return render_image(rs, size=size, camera_state=self.active_camera.get_state(),
                            style=style)  # fmt: skip

    def _dark_canvas(self) -> bool:
        from lumacryst.visual.build import is_dark

        return bool(is_dark(self.style_.background))

    def _picture_scene(self, white: bool = False):
        """What is in the view, as a scene to render again: hidden atoms stay hidden,
        and the surface and the dislocation lines drawn over the structure are part of
        the picture. ``white``: on white, whatever the canvas is."""
        style = self.style_
        if white:
            style = replace(style, background=(1.0, 1.0, 1.0, 1.0), background_mode="white",
                            background_top_mode="none")  # fmt: skip
        rs = build_scene(self.data, style, None, None, self.hidden, reference=self.reference)
        surface, tubes = self._surface_batch(), self._dislocation_batch()
        if surface is not None:
            rs.meshes.append(surface)
        if tubes is not None:
            rs.cylinders.append(tubes)
        return rs, style

    def picture(self, scale: float = 2, transparent: bool = False, crop=None,
                scene=None) -> np.ndarray:  # fmt: skip
        """The view rendered again at ``scale`` times its size, as an (H, W, 4) uint8
        array: what Export Image saves and Copy Picture puts on the clipboard."""
        self.glide.finish()  # the view it is going to, not a frame on the way
        w, h = self.canvas.get_logical_size()
        size = (max(16, int(w * scale)), max(16, int(h * scale)))
        rs, style = scene if scene is not None else self._picture_scene()
        img = render_image(rs, size=size, camera_state=self.active_camera.get_state(),
                           transparent=transparent, style=style)  # fmt: skip
        if crop is not None:
            from lumacryst.visual.region import crop_image

            img = crop_image(img, crop)
        return img

    def copy_picture(self, scale: float = 2) -> bool:
        """Home → Copy Picture (Ctrl+Shift+C): the view on the clipboard, twice the size
        of the window so it stays sharp on a slide. Paste it into PowerPoint, Word,
        Teams or an e-mail; Export Image is for a file, a transparent background or
        another size."""
        from PySide6.QtGui import QImage

        if self.data is None:
            return False
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            img = np.ascontiguousarray(self.picture(scale))
        except Exception as e:  # a failed render must not take the window down
            log.warning("could not copy the picture", exc_info=True)
            QApplication.restoreOverrideCursor()
            self.statusBar().showMessage(f"Could not copy the picture: {e}", 8000)
            return False
        QApplication.restoreOverrideCursor()
        height, width = img.shape[:2]
        image = QImage(img.data, width, height, 4 * width, QImage.Format.Format_RGBA8888)
        QGuiApplication.clipboard().setImage(image.copy())  # copy: img goes away
        self.statusBar().showMessage(
            f"Picture of the view on the clipboard ({width} × {height}); paste it with "
            "Ctrl+V", 6000)  # fmt: skip
        return True

    def export_image(
        self, path: str | Path, scale: int = 2, transparent: bool = False,
        vector: bool | None = None, white_background: bool = False, crop=None,
    ) -> Path:  # fmt: skip
        """Save the view.

        ``crop``: keep only part of it, as fractions (left, top, right, bottom) of the
        view with the origin top-left; None keeps it all.

        ``vector``: draw vector art (G04) instead of saving the rendered picture.
        None decides from the suffix: .svg and .eps are always drawings and .pdf is
        one unless told otherwise, which is what the command line has always done.
        ``vector=False`` with a .pdf puts the same picture as the PNG on a PDF page.
        ``white_background``: save on white whatever the canvas is; the cell edges
        and labels take the colour that shows on white. The view is not changed.
        """
        from lumacryst.io.images import save_picture
        from lumacryst.render.export import vector as vector_art

        path = Path(path)
        w, h = self.canvas.get_logical_size()
        rs, style = self._picture_scene(white_background and not transparent)
        suffix = path.suffix.lower()
        if vector is None:
            vector = suffix in vector_art.FORMATS
        if vector and suffix not in vector_art.FORMATS:
            vector = False  # a drawing was asked for under a picture's name
        if not vector and suffix == ".svg":
            vector = True  # there is no such thing as an SVG of pixels here
        if vector:
            page = (max(16, int(w)), max(16, int(h)))  # vector art needs no up-scaling
            scene = replace(rs, camera=self._camera_spec(rs))
            _written, warnings = vector_art.write(scene, path, size=page, transparent=transparent,
                                                  crop=crop)  # fmt: skip
            for why in warnings:
                self.statusBar().showMessage(why, 12000)
            if not warnings:
                self.statusBar().showMessage(f"Saved {path.name} as vector art", 6000)
            return path
        img = self.picture(scale, transparent, crop=crop, scene=(rs, style))
        save_picture(img, path, dpi=72.0 * scale)
        height, width = img.shape[:2]
        self.statusBar().showMessage(f"Saved {path.name} ({width} × {height})", 6000)
        return path

    def _camera_spec(self, rs):
        """The scene's camera moved to where the user is actually looking from (G04).

        ``build_scene`` works out a camera that frames the structure; the window's
        camera is wherever the user has dragged it to. A vector export has to use the
        second, or the figure is not the view.
        """
        import numpy as np

        state = self.active_camera.get_state()
        spec = rs.camera
        if spec is None or not state:
            return spec
        position = np.asarray(state.get("position", (0.0, 0.0, 1.0)), float)
        centre = np.asarray(spec.center, float)
        forward = centre - position
        if np.linalg.norm(forward) < 1e-9:
            return spec
        rotation = state.get("rotation")
        up = spec.up
        if rotation is not None:  # the camera's own up vector, from its rotation
            import pylinalg as la

            up = tuple(float(v) for v in la.vec_transform_quat((0.0, 1.0, 0.0), rotation))
        return replace(
            spec,
            view_dir=tuple(float(v) for v in forward / np.linalg.norm(forward)),
            up=up,
            projection="orthographic" if float(state.get("fov", 0) or 0) < 1e-6 else "perspective",
            fov=float(state.get("fov", spec.fov) or spec.fov),
        )

    def code_export_dialog(self) -> None:
        """Write the structure as an input for another simulation code (I05)."""
        if self.data is None or self.data.structure is None:
            QMessageBox.information(self, "Inputs for Other Codes", "Open a structure first.")
            return
        from lumacryst.gui.export_dialogs import CodeExportDialog
        from lumacryst.io.codes import CodeError, write_input

        source = getattr(self.document.state.source, "path", None) if self.document else None
        dlg = CodeExportDialog(self.data.structure, self, source=source)
        if not exec_modal(dlg):
            return
        path, _ = QFileDialog.getSaveFileName(self, "Write the input", dlg.suggested_name(),
                                              "All files (*)")  # fmt: skip
        if not path:
            return
        try:
            report = write_input(self.data, path, **dlg.params())
        except CodeError as error:
            QMessageBox.warning(self, "Could not write the input", str(error))
            return
        self.statusBar().showMessage(report.summary(), 15000)
        for why in report.warnings:
            log.info("%s", why)

    def model_export_dialog(self) -> None:
        """Export the scene as a 3D model (G17)."""
        if self.data is None:
            QMessageBox.information(self, "Export 3D Model", "Open a structure first.")
            return
        from lumacryst.gui.export_dialogs import ModelExportDialog, ask_for_model_path
        from lumacryst.render.export.mesh3d import MeshError
        from lumacryst.render.export.mesh3d import write as write_model

        scene = build_scene(self.data, self.style_)
        scene = replace(scene, camera=self._camera_spec(scene))
        dlg = ModelExportDialog(scene, self)
        if not exec_modal(dlg):
            return
        stem = Path(self._title).stem or "structure"
        path = ask_for_model_path(self, dlg.suffix(), stem)
        if not path:
            return
        try:
            report = write_model(scene, path, **dlg.params())
        except MeshError as error:
            QMessageBox.warning(self, "Could not export the model", str(error))
            return
        self.statusBar().showMessage(report.summary(), 15000)
        for why in report.warnings:
            log.info("%s", why)

    def pathtrace_dialog(self, focus: str | None = None):
        """Open the Path Trace dialog (G03). ``focus`` is "material" or "lighting"."""
        from lumacryst.render.pathtrace import mitsuba_backend as mb

        if self.data is None:
            QMessageBox.information(self, "Path Trace", "Open a structure first.")
            return None
        if not mb.available():
            QMessageBox.information(
                self,
                "Path Trace",
                "Publication rendering needs the path tracer:\n\n"
                "    pip install 'lumacryst[pathtrace]'",
            )
            return None
        from lumacryst.gui.pathtrace_dialog import PathTraceDialog

        if self._pathtrace is None:
            self._pathtrace = PathTraceDialog(self)
        dlg = self._pathtrace
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()
        if focus in ("material", "lighting", "blur"):
            getattr(dlg, focus).setFocus()
        return dlg

    def set_live_render(self, on: bool) -> bool:
        """Render → Live Path Trace (G11): path trace the view as it is worked on."""
        from lumacryst.gui.live_render import LiveRender

        if self._live_render is None:
            if not on:
                return False
            self._live_render = LiveRender(self)
            self._live_render.status.connect(
                lambda text: self.statusBar().showMessage(text, 0 if text else 1)
            )
        active = self._live_render.set_active(on)
        action = self.actions.get("render.live")
        if action is not None and action.isChecked() != active:
            action.setChecked(active)
        return active

    # ------------------------------------------------------------------ help
    def report_bug(self) -> BugReportDialog:
        dlg = BugReportDialog(self)
        dlg.load_system_info()
        window_modal(dlg)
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
        """Home → About LumaCryst: the version and licence, and the two things the
        Help menu alone used to hold (system information, the log folder)."""
        box = QMessageBox(self)
        box.setWindowTitle("About LumaCryst")
        box.setTextFormat(Qt.TextFormat.RichText)
        box.setText(
            f"<h3>LumaCryst {lumacryst.__version__}</h3>"
            "<p>Crystal structure building, visualization and analysis.</p>"
            "<p>BSD-3-Clause · <a href='https://github.com/Lumacryst/lumacryst'>"
            "github.com/Lumacryst/lumacryst</a></p>"
        )
        system = box.addButton("Copy &System Information", QMessageBox.ButtonRole.ActionRole)
        logs = box.addButton("Open &Log Folder", QMessageBox.ButtonRole.ActionRole)
        box.addButton(QMessageBox.StandardButton.Ok)
        box.exec()
        if box.clickedButton() is system:
            self.copy_system_info()
        elif box.clickedButton() is logs:
            self.open_log_folder()

    # ------------------------------------------------------------------ selection
    def set_selection(self, indices, mode: str = "replace", keep_picks: bool = False) -> None:
        """mode: 'replace', 'add' or 'toggle'."""
        n = len(self.data.structure) if self.data else 0
        given = [int(i) for i in indices if 0 <= int(i) < n]
        new = set(given)
        if mode == "replace":
            self.selection = new
        elif mode == "add":
            self.selection |= new
        elif mode == "toggle":
            self.selection ^= new
        elif mode == "intersect":
            self.selection &= new
        elif mode == "remove":
            self.selection -= new
        else:
            raise ValueError(mode)
        order = [i for i in self._selection_order if i in self.selection]
        self._selection_order = order + [i for i in dict.fromkeys(given)
                                         if i in self.selection and i not in order]  # fmt: skip
        if mode == "replace" and not keep_picks:
            self._picked = {}  # a box, an expression, Select All: whole atoms
        self._picked = {i: p for i, p in self._picked.items() if i in self.selection}
        self._selection_changed()

    def _click_select(self, atom: int, position, extend: bool) -> None:
        """Select by a click, remembering which periodic image was clicked.

        Shift-clicking another image of an atom already selected adds that image (two
        corners of the cell are the same atom, and both may be wanted for a plane);
        shift-clicking the same image again takes it out."""
        point = None if position is None else np.asarray(position, float)
        if not extend:
            self._picked = {atom: [point]} if point is not None else {}
            self.set_selection([atom], "replace", keep_picks=True)
            return
        images = self._picked.get(atom, [])
        if atom not in self.selection:
            if point is not None:
                self._picked[atom] = [point]
            self.set_selection([atom], "add", keep_picks=True)
            return
        same = [k for k, p in enumerate(images) if point is not None
                and np.linalg.norm(p - point) < 0.05]  # fmt: skip
        if point is not None and images and not same:
            images.append(point)  # another image of the same atom
            self._selection_changed()
            return
        if same and len(images) > 1:
            del images[same[0]]
            self._selection_changed()
            return
        self._picked.pop(atom, None)
        self.set_selection([atom], "toggle", keep_picks=True)

    def picked_points(self, indices=None) -> list[tuple[int, np.ndarray]]:
        """(atom, position) for the selection, in the order selected: the clicked
        image(s) of an atom selected by a click, else its position in the cell."""
        if self.data is None or self.data.structure is None:
            return []
        if indices is None:
            indices = [i for i in self._selection_order if i in self.selection]
        positions = np.asarray(self.data.structure.positions, float)
        out = []
        for i in indices:
            images = self._picked.get(int(i))
            for p in images or [None]:
                out.append((int(i), positions[int(i)] if p is None else np.asarray(p, float)))
        return out

    def clear_selection(self) -> None:
        if self._manip is not None:  # Esc while moving atoms cancels the move
            self.finish_manipulation(False)
            return
        self.set_selection([], "replace")

    def select_all(self) -> None:
        if self.data:
            self.set_selection(range(len(self.data.structure)))

    def invert_selection(self) -> None:
        if self.data:
            n = len(self.data.structure)
            self.set_selection(set(range(n)) - self.selection)

    def select_same_element(self) -> None:
        if not (self.data and self.selection):
            return
        numbers = self.data.structure.numbers
        wanted = {int(numbers[i]) for i in self.selection}
        self.set_selection(np.flatnonzero(np.isin(numbers, list(wanted))))

    def _selection_changed(self) -> None:
        self.refresh()
        self.selection_label.setText(self._selection_summary())
        self.update_commands()

    def _selection_summary(self) -> str:
        if not self.selection or not self.data:
            return ""
        s = self.data.structure
        if len(self.selection) == 1:
            i = next(iter(self.selection))
            x, y, z = s.positions[i]
            return f"{s.symbols[i]} #{i}   ({x:.3f}, {y:.3f}, {z:.3f}) Å"
        syms = np.array(s.symbols)[sorted(self.selection)]
        counts = ", ".join(
            f"{n} {e}" for e, n in zip(*np.unique(syms, return_counts=True), strict=True)
        )
        return f"{len(self.selection)} atoms selected ({counts})"

    def selection_table(self) -> str:
        """Tab-separated index, element, Cartesian and fractional coordinates."""
        if not (self.data and self.selection):
            return ""
        s = self.data.structure
        idx = sorted(self.selection)
        header = ["index", "element", "x (Å)", "y (Å)", "z (Å)"]
        frac = None
        if s.has_cell:
            frac = np.linalg.solve(s.cell.T, s.positions[idx].T).T
            header += ["a (frac)", "b (frac)", "c (frac)"]
        lines = ["\t".join(header)]
        symbols, positions = s.symbols, s.positions
        for k, i in enumerate(idx):
            row = [str(i), symbols[i], *(f"{v:.6f}" for v in positions[i])]
            if frac is not None:
                row += [f"{v:.6f}" for v in frac[k]]
            lines.append("\t".join(row))
        return "\n".join(lines)

    def copy_selection(self) -> None:
        QGuiApplication.clipboard().setText(self.selection_table())
        self.statusBar().showMessage("Coordinates copied to the clipboard", 4000)

    # ------------------------------------------------------------------ mouse
    def pick_atom(self, x: float, y: float) -> int | None:
        return self.graph.atom_from_pick(self.renderer.get_pick_info((x, y)))

    # -------------------------------------------------------------- hover
    def _hover_at(self, event) -> None:
        """The mouse moved: look at what is under it once it has rested for
        HOVER_MS. Nothing is picked while it moves, or while a button is held (the
        view is being turned), so turning stays as fast as before."""
        busy = (getattr(event, "buttons", None) or self._region is not None
                or self._manip is not None or self.data is None)  # fmt: skip
        if busy:
            self._end_hover()
            return
        self._hover_point = (float(event.x), float(event.y))
        self._hover_timer.start()  # starts again on every move

    def _hover(self) -> None:
        """The mouse has rested: name the atom under it in the status bar."""
        from lumacryst.analysis.atom_summary import describe

        point, text = self._hover_point, ""
        if point is not None and self.data is not None and self.data.structure is not None:
            try:
                atom = self.pick_atom(*point)
            except Exception:  # picking must never break the view
                log.debug("hover pick failed", exc_info=True)
                atom = None
            if atom is not None:
                text = describe(self.data, atom)
        if text:
            self._hover_text = text
            self.statusBar().showMessage(text)
        else:
            self._end_hover(keep_point=True)

    def _end_hover(self, keep_point: bool = False) -> None:
        self._hover_timer.stop()
        if not keep_point:
            self._hover_point = None
        if self._hover_text and self.statusBar().currentMessage() == self._hover_text:
            self.statusBar().clearMessage()
        self._hover_text = ""

    def _on_pointer(self, event) -> None:
        # a running job's picture waits while the view is held (see _relax_moved)
        if event.type == "pointer_down":
            self._held = True
        elif event.type == "pointer_up":
            self._held = False
            self._show_waiting_picture()
        if self.region_mode is not None and self.data is not None:
            if event.type == "pointer_down" and event.button == 1:
                self.begin_region(event.x, event.y, tuple(event.modifiers or ()))
                return
            if event.type == "pointer_up" and self._region is not None and event.button == 1:
                self.end_region()
                return
        if event.type == "pointer_down":
            self.glide.stop()  # a press during a glide: the drag goes on from here
            # Press in a pane to drive that pane. set_active_pane existed and was
            # never called from anywhere, so a split view turned as one: the
            # controller stayed on whichever camera it was first given.
            self._activate_pane_at(event.x, event.y)
            self._press = (event.x, event.y, event.button)
            return
        press, self._press = self._press, None
        if press is None or press[2] != event.button:
            return
        if (event.x - press[0]) ** 2 + (event.y - press[1]) ** 2 > 16:
            return  # a drag (rotate / pan), not a click
        if self._manip is not None:  # a click accepts the move, the right button drops it
            self.finish_manipulation(event.button == 1)
            return
        self.click(event.x, event.y, event.button, event.modifiers)

    def _activate_pane_at(self, x: float, y: float) -> None:
        """Give the camera controller to the pane the pointer is in (G09)."""
        if self.layout_name == "single" or not self.pane_cameras:
            return
        from lumacryst.gui import viewports

        self.set_active_pane(viewports.which(self._pane_boxes(), x, y))

    def click(self, x: float, y: float, button: int = 1, modifiers=()) -> None:
        """Handle a click in the viewport (also used by tests)."""
        if self.data is None:
            return
        info = self.renderer.get_pick_info((x, y))
        hit = self.graph.pick(info)
        if self.measuring and button == 1:
            self._measure_click(hit, info)
            return
        if hit and hit[0] == "site":
            # First click moves the preview to the site, a second click on the same
            # site places: nothing lands where a stray click happened to fall.
            live = self._live()
            if button == 1 and live is not None and live.pick(hit[1]):
                self.place_previewed()
            return
        if hit and hit[0] == "preview":
            if button == 1:
                self.place_previewed()  # clicking the preview itself accepts it
            return
        atom = hit[1] if hit and hit[0] == "atom" else None
        extend = "Shift" in modifiers or "Control" in modifiers or "Meta" in modifiers
        if button == 1:
            if atom is None:
                if not extend:
                    self.clear_selection()
            else:
                self._click_select(atom, self.graph.pick_position(info), extend)
        elif button == 2:
            if atom is not None and atom not in self.selection:
                self.set_selection([atom])
            menu = self.context_menu(atom)
            menu.popup(self.canvas.mapToGlobal(QPoint(int(x), int(y))))

    # ------------------------------------------------------------------ box / lasso
    def set_region_mode(self, mode: str | None, on: bool = True) -> None:
        """Turn the Box or Lasso tool on or off. While one is on, the left button
        draws a region instead of turning the view; the other buttons still pan and
        zoom, and Esc or the tool's button turns it off again."""
        mode = mode if on else None
        if mode not in (None, "box", "lasso"):
            raise ValueError(mode)
        self.region_mode = mode
        self._region = None
        self.graph.set_region(None)
        if self.layout_name == "single":
            self.controller.enabled = mode is None
        for _viewport, controller in self._pane_controls[: len(self.pane_cameras)]:
            controller.enabled = mode is None
        for name in ("box", "lasso"):
            action = self.actions.get(f"select.{name}")
            if action is not None:
                action.blockSignals(True)
                action.setChecked(mode == name)
                action.blockSignals(False)
        if mode is not None:
            tool = "Box" if mode == "box" else "Lasso"
            self.statusBar().showMessage(
                f"{tool} selection: drag over atoms with the left button. Shift adds, "
                "Ctrl removes, Alt keeps only atoms wholly inside. Esc turns it off.",
                10000,
            )
        self.canvas.request_draw()

    def begin_region(self, x: float, y: float, modifiers=()) -> None:
        pane = None
        if self.layout_name != "single" and self.pane_cameras:
            from lumacryst.gui import viewports

            size = self.canvas.get_logical_size()
            pane = viewports.which(viewports.rects(self.layout_name, int(size[0]),
                                                   int(size[1])), x, y)  # fmt: skip
        self._region = {"points": [(float(x), float(y))], "modifiers": tuple(modifiers),
                        "pane": pane}  # fmt: skip

    def extend_region(self, x: float, y: float) -> None:
        if self._region is None:
            return
        points = self._region["points"]
        if self.region_mode == "box":
            del points[1:]
        points.append((float(x), float(y)))
        self.graph.set_region(self._region_polygon())
        self.canvas.request_draw()

    def _region_polygon(self):
        from lumacryst.visual import region

        points = self._region["points"] if self._region else []
        if self.region_mode == "box" and len(points) >= 2:
            return region.box_polygon(points[0], points[-1])
        return region.simplify(points)

    def end_region(self) -> list[int]:
        """Select what the dragged region holds (also used by tests)."""
        if self._region is None:
            return []
        polygon = self._region_polygon()
        modifiers, pane = self._region["modifiers"], self._region["pane"]
        self._region = None
        self.graph.set_region(None)
        self.canvas.request_draw()
        return self.select_in_region(polygon, modifiers, pane=pane)

    def select_in_region(self, polygon, modifiers=(), *, pane: int | None = None) -> list[int]:
        """Select the atoms drawn inside ``polygon`` (logical pixels of the view).

        Shift adds them to the selection, Ctrl (Cmd) takes them out of it, Alt counts
        only atoms whose whole sphere is inside.
        """
        from lumacryst.render.realtime.view import view_camera
        from lumacryst.visual import region

        rs = self.graph.render_scene
        if self.data is None or rs is None or region.polygon_area(polygon) < 9.0:
            return []
        size = tuple(float(v) for v in self.canvas.get_logical_size())
        camera = self.camera
        poly = np.asarray(polygon, float)
        if pane is not None and pane < len(self.pane_cameras):
            from lumacryst.gui import viewports

            x0, y0, w, h = viewports.rects(self.layout_name, int(size[0]), int(size[1]))[pane]
            camera, size, poly = self.pane_cameras[pane], (float(w), float(h)), poly - (x0, y0)
        found = region.atoms_in_region(
            rs, view_camera(camera, (int(size[0]), int(size[1]))), size, poly,
            whole_sphere="Alt" in modifiers,
        )  # fmt: skip
        if "Control" in modifiers or "Meta" in modifiers:
            mode = "remove"
        elif "Shift" in modifiers:
            mode = "add"
        else:
            mode = "replace"
        self.set_selection(found, mode)
        verb = {"remove": "Removed", "add": "Added"}.get(mode, "Selected")
        self.statusBar().showMessage(f"{verb} {len(found)} atom(s) in the region", 5000)
        return found

    def _label_fix_action(self) -> None:
        """Name the Fix tool for what it will actually do to this selection.

        The handler has always toggled, but the label always read "Fix
        Selected", so a user who had just fixed some atoms had no way to know
        the same item would unfix them.
        """
        action = self.actions.get("build.fix")
        if action is None:
            return
        unfix = bool(
            self.selection
            and self.data is not None
            and self.data.structure.fixed[sorted(self.selection)].all()
        )
        action.setText("Unfix Selected" if unfix else "Fix Selected")

    def context_menu(self, atom: int | None) -> QMenu:
        """Right-click menu: every action that applies to what was clicked."""
        A = self.actions
        self._label_fix_action()
        menu = QMenu(self)
        if atom is not None and self.selection:
            title = menu.addAction(self._selection_summary())
            title.setEnabled(False)
            menu.addSeparator()
            menu.addActions([A["analyze.info"], A["analyze.measure"]])
            menu.addAction(iconset.icon("clipboard-copy"), "Copy Coordinates", self.copy_selection)
            menu.addAction(A["view.centre_selection"])
            menu.addSeparator()
            menu.addActions([A["select.same_element"], A["select.invert"], A["select.clear"]])
            menu.addSeparator()
            menu.addActions(
                [A["build.replace"], A["build.transform"], A["build.fix"], A["select.hide"]]
            )
            menu.addAction(A["surface.place"])
            menu.addSeparator()
            menu.addAction(A["edit.delete"])
        else:
            menu.addActions([A["select.all"], A["view.reset"], A["file.export_image"],
                             A["file.copy_image"], A["render.pathtrace"]])  # fmt: skip
            menu.addMenu(self.view_menu(menu))
            if self.hidden:
                menu.addAction(A["select.show_all"])
            menu.addSeparator()
            for mode in STYLES:
                menu.addAction(A[f"view.style.{mode}"])
            menu.addSeparator()
            menu.addActions([A["edit.undo"], A["edit.redo"]])
        return menu

    def preview_plane(self, plane) -> None:
        """Draw a lattice plane (h, k, l, distance) that is not in the style: what
        Display Options is about to add. None takes it away."""
        plane = tuple(plane) if plane is not None else None
        if plane != self._plane_preview:
            self._plane_preview = plane
            self.refresh()

    def view_menu(self, parent=None) -> QMenu:
        """Right-click → View: look along a lattice vector or a Cartesian axis.

        Along a, b, c follow the crystal (they are the ribbon's tools, and act on the
        active pane); along x, y, z are fixed in space. An axis is listed only when
        it is not the direction of its lattice vector (an orthogonal cell in the
        usual orientation shows a, b, c alone; a hexagonal one adds y)."""
        menu = QMenu("View", parent or self)
        menu.addActions([self.actions[f"view.along_{axis}"] for axis in "abc"])
        fixed = (("Along x", (1.0, 0.0, 0.0), (0, 0, 1)), ("Along y", (0.0, 1.0, 0.0), (0, 0, 1)),
                 ("Along z", (0.0, 0.0, 1.0), (0, 1, 0)))  # fmt: skip
        # In a cell with a along x, b along y, c along z the two sets are the same
        # three views; only the ones that differ are offered a second time.
        structure = self.data.structure if self.data is not None else None
        cell = (
            np.asarray(structure.cell, float).reshape(3, 3)
            if structure is not None and structure.has_cell
            else None
        )
        extra = []
        for row, (title, direction, up) in enumerate(fixed):
            if cell is not None:
                vector = cell[row]
                length = float(np.linalg.norm(vector))
                if length > 0 and float(vector @ np.asarray(direction)) / length > 0.99999:
                    continue  # this lattice vector already lies along the axis
            extra.append((title, direction, up))
        if extra:
            menu.addSeparator()
        for title, direction, up in extra:
            action = menu.addAction(title)
            action.setEnabled(self.data is not None)
            action.triggered.connect(lambda _=False, d=direction, u=up: self.look_towards(d, up=u))
        return menu

    # ------------------------------------------------------------------ editing (B05, B28, E11)
    def hide_selected(self) -> None:
        if self.selection:
            before = set(self.hidden)
            self.hidden |= self.selection
            n = len(self.selection)
            self._hide_changed(before, f"Hide {n} atom(s)")
            self.selection.clear()
            self._selection_changed()
            self.statusBar().showMessage(f"{n} atom(s) hidden; Undo or Show All (Shift+H) "
                                         "brings them back", 6000)  # fmt: skip

    def show_all(self) -> None:
        if self.hidden:
            before = set(self.hidden)
            self.hidden.clear()
            self._hide_changed(before, "Show All")
            self.refresh()
            self.update_commands()

    def select_expression_dialog(self):
        from lumacryst.gui.edit_dialogs import SelectExpressionDialog

        dlg = SelectExpressionDialog(self)
        if exec_modal(dlg):
            dlg.apply()
        return dlg

    def select_layer_dialog(self):
        from lumacryst.gui.edit_dialogs import LayerDialog

        dlg = LayerDialog(self)
        if exec_modal(dlg):
            dlg.apply()
        return dlg

    def add_atom_dialog(self):
        from lumacryst.gui.edit_dialogs import AddAtomDialog

        dlg = AddAtomDialog(self)
        if exec_modal(dlg):
            self.apply_step(dlg.step())
        return dlg

    def transform_dialog(self):
        from lumacryst.gui.edit_dialogs import TransformDialog

        if not self.selection:
            return None
        dlg = TransformDialog(self)
        if exec_modal(dlg):
            self.apply_step(dlg.step())
        return dlg

    def rectangular_surface(self):
        """Surface → Rectangular Cell (R35): the smallest rectangular surface cell of
        a slab whose cell is hexagonal or oblique in the plane."""
        from lumacryst.builders.orient import rectangular_surface_cell

        if not self.data or not self.data.structure.has_cell:
            return None
        found = rectangular_surface_cell(np.asarray(self.data.structure.cell, float))
        if found is None:
            self.statusBar().showMessage(
                "The surface cell is rectangular already, or the lattice has no "
                "rectangular cell of a small size", 8000)  # fmt: skip
            return None
        a, b, c = found
        before = len(self.data.structure)
        self.apply_step(OrientCrystal(a=a, b=b, c=c, standard_orientation=True))
        self.statusBar().showMessage(
            f"Rectangular cell along {list(a)} and {list(b)}: {before} atoms became "
            f"{len(self.data.structure)}", 8000)  # fmt: skip
        return found

    def geometry_dialog(self):
        """Set the distance, angle or dihedral of the atoms picked (R29)."""
        from lumacryst.gui.edit_dialogs import GeometryDialog

        if not self.data or not 2 <= len(self.selection) <= 4:
            self.statusBar().showMessage(
                "Pick two atoms for a distance, three for an angle or four for a dihedral, "
                "in order", 8000)  # fmt: skip
            return None
        dlg = GeometryDialog(self)
        done = exec_modal(dlg)
        step = dlg.step()
        dlg.deleteLater()
        if done:
            self.apply_step(step)
        return done

    def delete_selected(self) -> None:
        if self.selection:
            self.apply_step(DeleteAtoms(tuple(sorted(self.selection))))

    def replace_selected(self, symbol: str | None = None) -> None:
        if not self.selection:
            return
        if symbol is None:
            from lumacryst.gui.periodic_table import pick_element

            symbols = self.data.structure.symbols
            chosen = sorted({symbols[i] for i in self.selection})
            n = len(self.selection)
            symbol = pick_element(
                self, "Replace Element", current=chosen[0] if len(chosen) == 1 else None,
                present=set(symbols), scheme=self.style_.color_scheme,
                prompt=f"Replace {n} selected atom{'s' if n != 1 else ''} "
                       f"({', '.join(chosen)}) with:",
            )  # fmt: skip
            if not symbol:
                return
        symbol = symbol.strip().capitalize()
        self.apply_step(SetElement(tuple(sorted(self.selection)), symbol))

    def supercell_dialog(self) -> None:
        if not (self.data and self.data.structure.has_cell):
            return
        dlg = SupercellDialog(len(self.data.structure), self)
        if exec_modal(dlg):
            self.apply_step(Supercell(dlg.repeat()))

    def atom_info(self) -> None:
        if not self.selection:
            return
        dlg = QDialog(self)
        dlg.setWindowTitle("Atom Info")
        dlg.resize(640, 320)
        text = QPlainTextEdit(self.selection_table().replace("\t", "    "))
        text.setReadOnly(True)
        text.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        copy = bb.addButton("Copy", QDialogButtonBox.ButtonRole.ActionRole)
        copy.clicked.connect(self.copy_selection)
        bb.rejected.connect(dlg.reject)
        lay = QVBoxLayout(dlg)
        lay.addWidget(QLabel(self._selection_summary()))
        lay.addWidget(text)
        lay.addWidget(bb)
        window_modal(dlg)
        dlg.open()

    # ------------------------------------------------------------------ adsorption
    # ------------------------------------------------------------------ isosurfaces
    def show_iso_panel(self) -> IsosurfacePanel:
        if self.iso_panel is None:
            self.iso_panel = IsosurfacePanel(self)
            self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.iso_panel)
            self._follow_dock(self.iso_panel, "elec.charge")
            self.iso_panel.changed.connect(self._iso_changed)
        self.iso_panel.show()
        self.iso_panel.raise_()
        self.refresh()
        return self.iso_panel

    # ------------------------------------------------------------------ electronic
    def show_electronic(self, kind: str | None = None):
        """Open the Electronic Structure window (J01–J03) for the current data."""
        from lumacryst.gui.electronic_window import ElectronicWindow

        es = self.data.electronic if self.data is not None else None
        if es is None:
            QMessageBox.information(self, "Electronic Structure",
                                    "Open a vasprun.xml (VASP output) first.")  # fmt: skip
            return None
        if self.electronic_window is None:
            self.electronic_window = ElectronicWindow(self)
        title = f"{self.data.structure.formula} — {Path(self.data.source or '').name}"
        self.electronic_window.set_data(es, title, kind)
        self.electronic_window.show()
        self.electronic_window.raise_()
        return self.electronic_window

    def show_brillouin(self):
        """Brillouin zone and k-path (C08) for the current structure."""
        from lumacryst.gui.brillouin_window import BrillouinWindow

        if self.data is None or self.data.structure is None or not self.data.structure.has_cell:
            QMessageBox.information(
                self, "Brillouin Zone", "Open a crystal with a unit cell first."
            )
            return None
        if self.brillouin_window is None:
            self.brillouin_window = BrillouinWindow(self)
        self.brillouin_window.set_data(self.data)
        self.brillouin_window.show()
        self.brillouin_window.raise_()
        return self.brillouin_window

    def show_slices(self):
        """2D sections through the volumetric data (F02)."""
        from lumacryst.gui.slices_window import SlicesWindow

        if self.data is None or self.data.volumetric is None:
            QMessageBox.information(self, "Slices", "Open volumetric data (CHGCAR, ...) first.")
            return None
        if self.slices_window is None:
            self.slices_window = SlicesWindow(self)
            self.slices_window.plane_changed.connect(self._slice_plane_changed)
        self.slices_window.show()
        self.slices_window.raise_()
        self.slices_window.set_data(self.data)
        return self.slices_window

    def _slice_plane_changed(self) -> None:
        shown = self.slices_window.plane_for_3d() if self.slices_window else None
        plane, repeat = shown if shown else (None, (1, 1))
        if plane != self.style_.slice_plane or repeat != self.style_.slice_repeat:
            self.set_style(slice_plane=plane, slice_repeat=repeat)

    def _post_window(self, attribute: str, name: str, feature: str = ""):
        """One of the DFT post-processing windows (gui.dft_post_windows), made once."""
        from lumacryst.gui import dft_post_windows

        window = getattr(self, attribute, None)
        if window is None:
            window = getattr(dft_post_windows, name)(self)
            setattr(self, attribute, window)
        window.set_data(self.data)
        window.show()
        window.raise_()
        if feature:
            self.note_use(feature)
        return window

    def _energetics_window(self, attribute: str, name: str, feature: str = ""):
        """One of the surface-energetics or local-order windows, made once."""
        from lumacryst.gui import energetics_windows

        window = getattr(self, attribute, None)
        if window is None:
            window = getattr(energetics_windows, name)(self)
            setattr(self, attribute, window)
        window.set_data(self.data)
        window.show()
        window.raise_()
        if feature:
            self.note_use(feature)
        return window

    def near_surface_dialog(self):
        """A solute in layers below the surface (R23)."""
        if not self.data or self.data.structure is None:
            return None
        from lumacryst.gui.surface_tools_windows import NearSurfaceDialog
        from lumacryst.pipeline.steps import NearSurfaceAlloy

        dlg = NearSurfaceDialog(self.data.structure, self)
        done = exec_modal(dlg)
        params = dlg.params() if done else None
        dlg.deleteLater()
        if done:
            self.apply_step(NearSurfaceAlloy(**params))
        return done

    def _surface_tool_window(self, attribute: str, name: str):
        from lumacryst.gui import surface_tools_windows

        window = getattr(self, attribute, None)
        if window is None:
            window = getattr(surface_tools_windows, name)(self)
            setattr(self, attribute, window)
        window.set_data(self.data)
        window.show()
        window.raise_()
        return window

    def show_cleavage(self):
        """Work of separation and toughness of a cut (R24)."""
        return self._surface_tool_window("cleavage_window", "CleavageWindow")

    def show_thermal(self):
        """Properties against temperature, quasi-harmonic (R51)."""
        from lumacryst.gui.thermal_window import ThermalWindow

        if getattr(self, "thermal_window", None) is None:
            self.thermal_window = ThermalWindow(self)
        window = self.thermal_window
        window.set_data(self.data)
        window.show()
        window.raise_()
        return window

    def show_boundary_search(self):
        """The lowest-energy structure of the open grain boundary (R49)."""
        from lumacryst.gui.boundary_search_window import BoundarySearchWindow

        if getattr(self, "boundary_search_window", None) is None:
            self.boundary_search_window = BoundarySearchWindow(self)
        window = self.boundary_search_window
        window.set_data(self.data)
        window.show()
        window.raise_()
        return window

    def show_segregation(self):
        """Solutes at a grain boundary and on the surface it opens into (R61)."""
        from lumacryst.gui.segregation_window import SegregationWindow

        if getattr(self, "segregation_window", None) is None:
            self.segregation_window = SegregationWindow(self)
        window = self.segregation_window
        window.set_data(self.data)
        window.show()
        window.raise_()
        return window

    def show_stacking_faults(self):
        """Generalised stacking-fault energies (R33)."""
        return self._surface_tool_window("stacking_fault_window", "StackingFaultWindow")

    def _lattice_dynamics_window(self, attribute: str, name: str):
        from lumacryst.gui import lattice_dynamics_windows

        window = getattr(self, attribute, None)
        if window is None:
            window = getattr(lattice_dynamics_windows, name)(self)
            setattr(self, attribute, window)
        window.set_data(self.data)
        window.show()
        window.raise_()
        return window

    def _double_layer_window(self, attribute: str, name: str):
        from lumacryst.gui import double_layer_windows

        window = getattr(self, attribute, None)
        if window is None:
            window = getattr(double_layer_windows, name)(self)
            setattr(self, attribute, window)
        window.set_data(self.data)
        window.show()
        window.raise_()
        return window

    def show_constant_potential(self):
        """Constant-potential DFT set-up and read-back (R26)."""
        return self._double_layer_window("constant_potential_window", "ConstantPotentialWindow")

    def show_double_layer(self):
        """The electric double layer over a run (R27)."""
        return self._double_layer_window("double_layer_window", "DoubleLayerWindow")

    def show_potentiostat(self, page: str = "cell"):
        """The computational potentiostat: cell, run folder, results (R44)."""
        from lumacryst.gui.potentiostat_window import PotentiostatWindow

        if getattr(self, "potentiostat_window", None) is None:
            self.potentiostat_window = PotentiostatWindow(self)
        self.potentiostat_window.set_data(self.data)
        self.potentiostat_window.show_page(page)
        self.potentiostat_window.show()
        self.potentiostat_window.raise_()
        return self.potentiostat_window

    def show_learning(self, page: str = "data"):
        """Learning from a table of the user's data (R45)."""
        from lumacryst.gui.learning_window import LearningWindow

        if getattr(self, "learning_window", None) is None:
            self.learning_window = LearningWindow(self)
        self.learning_window.show_page(page)
        self.learning_window.show()
        self.learning_window.raise_()
        return self.learning_window

    def show_ml_potentials(self, page: str = "set"):
        """Training set, training files and model errors (R01-R03)."""
        from lumacryst.gui.ml_windows import MLPotentialsWindow

        if getattr(self, "ml_window", None) is None:
            self.ml_window = MLPotentialsWindow(self)
        self.ml_window.set_data(self.data)
        self.ml_window.show_page(page)
        self.ml_window.show()
        self.ml_window.raise_()
        return self.ml_window

    def show_soft_modes(self):
        """Follow an imaginary phonon (R19)."""
        return self._lattice_dynamics_window("soft_mode_window", "SoftModeWindow")

    def show_tc(self):
        """Superconducting Tc estimates (R09)."""
        return self._lattice_dynamics_window("tc_window", "TcWindow")

    def show_step_paths(self):
        """Adatom paths over a step edge (R25)."""
        return self._surface_tool_window("step_paths_window", "StepPathsWindow")

    def show_boundary_energy(self):
        """Grain-boundary energy from typed energies (D19)."""
        return self._energetics_window("boundary_energy_window", "BoundaryEnergyWindow")

    def show_surface_energy(self):
        """Surface energy from slab energies (D19)."""
        return self._energetics_window("surface_energy_window", "SurfaceEnergyWindow")

    def show_adsorption_energy(self):
        """Adsorption energy against coverage (D20)."""
        return self._energetics_window("adsorption_energy_window", "AdsorptionEnergyWindow")

    def show_surface_phases(self):
        """Surface phase diagram by ab initio thermodynamics (D21)."""
        return self._energetics_window("surface_phase_window", "SurfacePhaseWindow",
                                       "surface_phases")  # fmt: skip

    def show_short_range_order(self):
        """Warren-Cowley short-range order (N11)."""
        return self._energetics_window("sro_window", "ShortRangeOrderWindow", "sro")

    def show_similarity(self):
        """Environment similarity (N12)."""
        return self._energetics_window("similarity_window", "SimilarityWindow")

    def show_angular_order(self):
        """Tetrahedral and planar angular order (N13)."""
        return self._energetics_window("angular_order_window", "AngularOrderWindow",
                                       "angular_order")  # fmt: skip

    def _echem_window(self, attribute: str, name: str, feature: str = ""):
        """One of the electrochemistry or spectra windows, made once."""
        from lumacryst.gui import echem_spectra_windows

        window = getattr(self, attribute, None)
        if window is None:
            window = getattr(echem_spectra_windows, name)(self)
            setattr(self, attribute, window)
        window.set_data(self.data)
        window.show()
        window.raise_()
        if feature:
            self.note_use(feature)
        return window

    def show_hydrogen_electrode(self):
        """Computational hydrogen electrode (D25)."""
        return self._echem_window("che_window", "HydrogenElectrodeWindow", "che")

    def show_surface_pourbaix(self):
        """Surface Pourbaix diagram (D26)."""
        return self._echem_window("surface_pourbaix_window", "SurfacePourbaixWindow", "che")

    def show_volcano(self):
        """Volcano plot (D27)."""
        return self._echem_window("volcano_window", "VolcanoWindow", "che")

    def show_pair_distribution(self):
        """Pair distribution function G(r) (H12)."""
        return self._echem_window("pdf_window", "PairDistributionWindow")

    def show_exafs(self):
        """EXAFS shells and FEFF input (H13)."""
        return self._echem_window("exafs_window", "ExafsWindow")

    def show_infrared(self):
        """Infrared intensities from a VASP run (H14)."""
        return self._echem_window("infrared_window", "InfraredWindow")

    def _topology_window(self, attribute: str, name: str):
        from lumacryst.gui import topology_windows

        window = getattr(self, attribute, None)
        if window is None:
            window = getattr(topology_windows, name)(self)
            setattr(self, attribute, window)
        window.set_data(self.data)
        window.show()
        window.raise_()
        self.note_use("berry")
        return window

    def show_berry(self):
        """Berry curvature and Chern numbers from a Wannier90 model (J09)."""
        return self._topology_window("berry_window", "BerryWindow")

    def show_spin_texture(self):
        """Spin texture from a PROCAR or a spinor model (J09)."""
        return self._topology_window("spin_texture_window", "SpinTextureWindow")

    def stepped_dialog(self, kind: str = "family"):
        """Surface → Stepped / Kinked Surface (D22, D23)."""
        from lumacryst.gui.steps_dialogs import SteppedSurfaceDialog

        dlg = SteppedSurfaceDialog(self, kind)
        if exec_modal(dlg):
            self.build_new("stepped", **dlg.params())
        return dlg

    def reconstruct_dialog(self):
        """Surface → Reconstruction (D24)."""
        from lumacryst.gui.steps_dialogs import ReconstructDialog

        dlg = ReconstructDialog(self)
        if exec_modal(dlg):
            self.apply_step(dlg.step())
        return dlg

    def show_pores(self, view: str = "sizes"):
        """Analyze → Pores (N14, N15, N16): one window, three views."""
        from lumacryst.gui.pores_window import PoresWindow

        if getattr(self, "pores_window", None) is None:
            self.pores_window = PoresWindow(self)
        self.pores_window.set_data(self.data)
        self.pores_window.show_view(view)
        self.pores_window.show()
        self.pores_window.raise_()
        return self.pores_window

    def show_reaction_diagram(self):
        """Reaction and free-energy diagrams (D18)."""
        return self._post_window("reaction_window", "ReactionWindow")

    def show_elastic_surface(self):
        """Elastic anisotropy in every direction (K03)."""
        return self._post_window("elastic_surface_window", "ElasticSurfaceWindow")

    def show_band_surfaces(self):
        """Bands as surfaces over a plane of the zone (J07)."""
        return self._post_window("band_surface_window", "BandSurfaceWindow")

    def show_cohp(self):
        """COHP, COOP and COBI from LOBSTER (J08)."""
        return self._post_window("cohp_window", "CohpWindow", "cohp")

    def show_phase_diagram(self):
        """Phase and Pourbaix diagrams (K07)."""
        return self._post_window("phase_window", "PhaseWindow", "pymatgen")

    def show_leed(self):
        """LEED pattern of a slab (H10)."""
        return self._post_window("leed_window", "LeedWindow")

    def show_genetic(self):
        """Genetic-algorithm search for the best chemical ordering (D12)."""
        return self._post_window("genetic_window", "GeneticWindow", "genetic")

    def show_adlayer_search(self):
        """Genetic search for the best arrangement of adsorbates (D12)."""
        return self._post_window("adlayer_search_window", "AdlayerSearchWindow", "genetic")

    def show_exchange(self):
        """Exchange constants from the energies of magnetic arrangements (L04)."""
        from lumacryst.gui.exchange_window import ExchangeWindow

        if getattr(self, "exchange_window", None) is None:
            self.exchange_window = ExchangeWindow(self)
        self.exchange_window.show()
        self.exchange_window.raise_()
        return self.exchange_window

    def show_anisotropy(self):
        """Magnetic anisotropy energy from spin-orbit runs (L04)."""
        from lumacryst.gui.anisotropy_window import AnisotropyWindow

        if getattr(self, "anisotropy_window", None) is None:
            self.anisotropy_window = AnisotropyWindow(self)
        self.anisotropy_window.show()
        self.anisotropy_window.raise_()
        return self.anisotropy_window

    def show_magnetism(self):
        """Site moments, order and order check of a spin-polarised run (L04)."""
        from lumacryst.gui.magnetism_window import MagnetismWindow

        if self.data is None or self.data.magnetism is None:
            QMessageBox.information(self, "Magnetism", "Open a spin-polarised OUTCAR (or a "
                                    "vasprun.xml with its OUTCAR) first.")  # fmt: skip
            return None
        if self.magnetism_window is None:
            self.magnetism_window = MagnetismWindow(self)
            self.magnetism_window.arrows_changed.connect(
                lambda show, scale: self.set_style(show_moments=show, moment_scale=scale)
            )
            self.magnetism_window.atom_clicked.connect(lambda i: self.set_selection([i]))
        self.magnetism_window.set_data(self.data)
        self.magnetism_window.show()
        self.magnetism_window.raise_()
        return self.magnetism_window

    def show_potential(self):
        """Planar/macroscopic averages and the work function (F05, D17)."""
        from lumacryst.gui.potential_window import PotentialWindow

        if self.data is None or self.data.volumetric is None:
            QMessageBox.information(self, "Work Function", "Open a LOCPOT (or other "
                                    "volumetric data) first.")  # fmt: skip
            return None
        if self.potential_window is None:
            self.potential_window = PotentialWindow(self)
        self.potential_window.set_data(self.data)
        self.potential_window.show()
        self.potential_window.raise_()
        return self.potential_window

    def show_difference(self) -> bool:
        """Density difference (F03): current grid ± other files, as an undoable step."""

        from lumacryst.gui.difference_dialog import DifferenceDialog

        if self.data is None or self.data.volumetric is None:
            QMessageBox.information(self, "Density Difference", "Open the density of the "
                                    "whole system (e.g. its CHGCAR) first.")  # fmt: skip
            return False
        dialog = DifferenceDialog(self.data, self)
        if not exec_modal(dialog):
            return False
        return self.apply_step(dialog.step())

    def _hide_too_large(self) -> None:
        """An open window follows the structure, so a window whose tool is not offered for
        this many atoms closes, instead of holding up the program while it tries."""
        if self.data is None or self.data.structure is None:
            return
        from dataclasses import replace

        ctx = context_for(self.data, n_selected=len(self.selection))
        for window, cid in ((self.symmetry_window, "analyze.symmetry"),
                            (self.brillouin_window, "elec.bz"),
                            (self.valence_window, "analyze.bond_valence"),
                            (self.interstitial, "build.interstitial")):  # fmt: skip
            if window is None or not window.isVisible():
                continue
            command = self.registry[cid]
            offered, why = command.availability(ctx)
            if not offered and command.availability(replace(ctx, n_atoms=1))[0]:
                window.hide()
                self.statusBar().showMessage(why, 6000)

    def _sync_properties(self) -> None:
        self._hide_too_large()
        windows = (self.eos_window, self.elastic_window, self.thermo_window,
                   self.symmetry_window, self.rdf_window, self.msd_window,
                   self.distribution_window, self.coverage_window, self.coordination_window,
                   self.properties_window)  # fmt: skip
        for w in windows:
            if w is not None and w.isVisible():
                w.set_data(self.data)

    def show_symmetry(self):
        """Symmetry window (C01): space group, Wyckoff positions, standard cells."""
        from lumacryst.gui.symmetry_window import SymmetryWindow

        if self.symmetry_window is None:
            self.symmetry_window = SymmetryWindow(self)
        self.symmetry_window.set_data(self.data)
        self.symmetry_window.show()
        self.symmetry_window.raise_()
        return self.symmetry_window

    def show_thermo(self):
        """Free-Energy Corrections window (D16)."""
        from lumacryst.gui.thermo_window import ThermoWindow

        if self.thermo_window is None:
            self.thermo_window = ThermoWindow(self)
        self.thermo_window.set_data(self.data)
        self.thermo_window.show()
        self.thermo_window.raise_()
        return self.thermo_window

    def show_elastic(self):
        """Elastic Constants window (K01, K02)."""
        from lumacryst.gui.elastic_window import ElasticWindow

        if self.elastic_window is None:
            self.elastic_window = ElasticWindow(self)
        self.elastic_window.set_data(self.data)
        self.elastic_window.show()
        self.elastic_window.raise_()
        return self.elastic_window

    def show_eos(self):
        """Equation-of-state fits (K04)."""
        from lumacryst.gui.eos_window import EosWindow

        if self.eos_window is None:
            self.eos_window = EosWindow(self)
        self.eos_window.set_data(self.data)
        self.eos_window.show()
        self.eos_window.raise_()
        return self.eos_window

    def _sync_potential(self) -> None:
        w = self.potential_window
        if w is None:
            return
        if self.data is None or self.data.volumetric is None:
            w.hide()
        elif w.isVisible() and w.data is not self.data:
            w.set_data(self.data)

    def _sync_magnetism(self) -> None:
        w = self.magnetism_window
        if w is None:
            return
        if self.data is None or self.data.magnetism is None:
            w.set_data(None)
            w.hide()
        elif w.data is not self.data:
            w.set_data(self.data)

    def show_vasp_inputs(self, focus: str | None = None):
        """VASP input files for the current structure (I01-I04)."""
        from lumacryst.gui.vasp_dialog import VaspInputsWindow

        if self.data is None or self.data.structure is None:
            QMessageBox.information(self, "VASP Inputs", "Open or build a structure first.")
            return None
        if self.vasp_window is None:
            self.vasp_window = VaspInputsWindow(self)
        self.vasp_window.set_data(self.data)
        if focus:
            self.vasp_window.focus(focus)
        self.vasp_window.show()
        self.vasp_window.raise_()
        return self.vasp_window

    def show_qe_inputs(self):
        """Quantum ESPRESSO input files for the current structure (R50)."""
        from lumacryst.gui.qe_dialog import QeInputsWindow

        if self.data is None or self.data.structure is None:
            QMessageBox.information(self, "QE Inputs", "Open or build a structure first.")
            return None
        if getattr(self, "qe_window", None) is None:
            self.qe_window = QeInputsWindow(self)
        self.qe_window.set_data(self.data)
        self.qe_window.show()
        self.qe_window.raise_()
        return self.qe_window

    def show_masses(self):
        w = self.show_electronic()
        return w.show_masses() if w is not None else None

    def _sync_slices(self) -> None:
        w = self.slices_window
        if w is None:
            return
        if self.data is None or self.data.volumetric is None:
            w.hide()
            if self.style_.slice_plane is not None:
                self.style_ = replace(self.style_, slice_plane=None)
        elif w.isVisible() and w.data is not self.data:
            w.set_data(self.data)

    def _sync_electronic(self) -> None:
        """After edits or a new document: follow the data, keep an added DOS."""
        w = self.electronic_window
        if w is None:
            return
        es = self.data.electronic if self.data is not None else None
        if es is None:
            w.set_data(None)
            w.hide()
        elif w.base is not es and w.isVisible():
            self.show_electronic()

    def _sync_volumetric(self) -> None:
        """Keep the panel and the style in step with the current grid. A new structure
        gets the defaults for its data; edits and tab switches keep the settings."""
        grid = self.data.volumetric if self.data is not None else None
        if grid is not None and self.iso_panel is None:
            self.show_iso_panel()  # opening volumetric data shows its controls
            return
        if grid is None and self.iso_panel is not None and self.iso_panel.isVisible():
            self.iso_panel.hide()  # e.g. a step that changed the cell dropped the grid
        if self.iso_panel is not None and self.iso_panel.grid is not grid:
            # keep the settings when they fit the new grid (an edit such as a supercell,
            # or a tab coming back); a new structure's style has none, so it gets defaults
            self.iso_panel.restore(grid, self.style_.iso, self.style_.show_iso)
            s = self.style_
            self.iso_panel.set_cloud(s.show_cloud and grid is not None, s.cloud_map,
                                     s.cloud_density, s.cloud_gamma)  # fmt: skip
            self.style_ = replace(
                self.style_,
                iso=self.iso_panel.settings(),
                show_iso=self.iso_panel.shown(),
                **self.iso_panel.cloud(),
            )

    def _iso_changed(self) -> None:
        self.set_style(iso=self.iso_panel.settings(), show_iso=self.iso_panel.shown(),
                       **self.iso_panel.cloud())  # fmt: skip

    def show_adsorption_panel(self) -> AdsorptionPanel:
        if self.adsorption is None:
            self.adsorption = AdsorptionPanel(self)
            self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.adsorption)
            self._follow_dock(self.adsorption, "surface.sites")
            self.adsorption.changed.connect(self.refresh)
            self.adsorption.place_requested.connect(self.place_previewed)
            self.adsorption.clear_requested.connect(self.clear_adsorbates)
            self.adsorption.visibilityChanged.connect(lambda _v: self.refresh())
        if self.interstitial is not None:
            self.interstitial.hide()  # one live session at a time
        self.adsorption.show()
        self.adsorption.raise_()
        self._update_adsorption_sites()
        self.refresh()
        return self.adsorption

    def _live(self):
        """The live session that is open: the panel whose preview is being drawn
        and that marker clicks, the arrow keys and Enter go to. None when neither is."""
        for panel in (self.adsorption, self.interstitial):
            if panel is not None and panel.isVisible():
                return panel
        return None

    def show_interstitial_panel(self):
        """Build → Interstitials (B11): place interstitials with a live preview."""
        from lumacryst.gui.interstitial_panel import InterstitialPanel

        if self.interstitial is None:
            self.interstitial = InterstitialPanel(self)
            self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.interstitial)
            self._follow_dock(self.interstitial, "build.interstitial")
            self.interstitial.changed.connect(self.refresh)
            self.interstitial.place_requested.connect(self.place_previewed)
            self.interstitial.visibilityChanged.connect(lambda _v: self.refresh())
        if self.adsorption is not None:
            self.adsorption.hide()  # one live session at a time
        self.interstitial.show()
        self.interstitial.raise_()
        self._update_interstitial_sites()
        self.refresh()
        return self.interstitial

    def _update_interstitial_sites(self) -> None:
        self._hide_too_large()
        panel = self.interstitial
        if panel is None or not panel.isVisible():
            return
        data = self.data
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)  # a second or two when large
        try:
            panel.recompute(data.structure if data is not None else None)
        finally:
            QApplication.restoreOverrideCursor()

    def _update_adsorption_sites(self, fresh: bool = False) -> None:
        """``fresh``: another document is being shown, so the preview starts again
        at its first site rather than where it was on the last one."""
        if fresh and self.interstitial is not None:
            self.interstitial.current = None
        self._update_interstitial_sites()
        if self.adsorption is not None and fresh:
            self.adsorption.current = None
        if self.adsorption is None or not self.adsorption.isVisible():
            return
        data = self.data
        if data is None or context_for(data).kind not in ("slab", "cluster"):
            self.adsorption.recompute(None)
        else:
            self.adsorption.recompute(data.structure)

    def place_at_site(self, site_index: int) -> bool:
        """Place one adsorbate on a site, whatever the preview is showing."""
        panel = self.adsorption
        if panel is None or not (0 <= site_index < len(panel.sites)):
            return False
        site = panel.sites[site_index]
        step = AddAdsorbate(
            panel.adsorbate.currentText(),
            site.position,
            site.normal,
            panel.height_for(site.kind),
            panel.rotation.value(),
            site=site.kind,
        )
        return self.apply_step(step)

    def place_previewed(self) -> bool:
        """Make the open live session's preview real: one step, however many atoms."""
        panel = self._live()
        if panel is None:
            return False
        step = panel.step_for()
        return step is not None and self.apply_step(step)

    def _on_key(self, event) -> None:
        """Keys pressed in the view go to the live session that is open, so the
        arrows and Enter work without first clicking back into the panel."""
        self.glide.finish()
        panel = self._live()
        if panel is not None and not self.measuring:
            panel.handle_key(event.key)
            return
        key = str(event.key)
        if key == "Escape" and self.region_mode is not None:
            self.set_region_mode(None)
            return
        if self._manip is not None:
            if key == "Enter":
                self.finish_manipulation(True)
            elif key == "Escape":
                self.finish_manipulation(False)
            elif key.lower() in ("x", "y", "z"):
                self.set_manipulation_axis(key.lower())
        elif key.lower() in ("g", "r") and self.selection and not self.measuring:
            self.start_manipulation("move" if key.lower() == "g" else "rotate")

    # ------------------------------------------------------------------ G / R (B28)
    def start_manipulation(self, mode: str) -> bool:
        """Begin moving ("move", key G) or turning ("rotate", key R) the selected
        atoms with the mouse. Nothing changes until it is accepted."""
        if mode not in ("move", "rotate") or not self.selection or self.data is None:
            return False
        indices = sorted(self.selection)
        positions = np.asarray(self.data.structure.positions, float)[indices]
        self._manip = {
            "mode": mode, "indices": indices, "start": positions, "axis": None,
            "centre": positions.mean(axis=0), "dx": 0.0, "dy": 0.0, "origin": None,
            "shift": np.zeros(3), "rotation": np.eye(3), "degrees": 0.0,
        }  # fmt: skip
        self._say_manipulation()
        self.refresh()
        return True

    def set_manipulation_axis(self, axis: str | None) -> None:
        """Lock the move or the turn to x, y or z; the same key again frees it."""
        if self._manip is None:
            return
        self._manip["axis"] = None if self._manip["axis"] == axis else axis
        self.manipulate(self._manip["dx"], self._manip["dy"])

    def manipulate(self, dx: float, dy: float) -> None:
        """The pointer is (dx, dy) pixels from where the manipulation began."""
        from lumacryst.render.realtime.view import view_camera
        from lumacryst.visual.manipulate import drag_rotation, drag_shift

        m = self._manip
        if m is None:
            return
        m["dx"], m["dy"] = float(dx), float(dy)
        w, h = self._active_size()
        cam = view_camera(self.active_camera, (max(1, int(w)), max(1, int(h))))
        if m["mode"] == "move":
            if cam.ortho_height is not None:
                visible = float(cam.ortho_height)
            else:
                depth = float(np.linalg.norm(np.asarray(cam.eye) - m["centre"]))
                visible = 2.0 * depth * np.tan(np.radians(cam.fov_y) / 2.0)
            m["shift"] = drag_shift(dx, dy, cam.forward, cam.up, visible / max(1.0, h), m["axis"])
        else:
            m["rotation"], m["degrees"] = drag_rotation(dx, cam.forward, m["axis"])
        self._say_manipulation()
        self.refresh()

    def _say_manipulation(self) -> None:
        m = self._manip
        lock = f", locked to {m['axis']}" if m["axis"] else ""
        if m["mode"] == "move":
            x, y, z = m["shift"]
            what = f"Move: {x:+.3f} {y:+.3f} {z:+.3f} Å{lock}"
        else:
            what = f"Rotate: {m['degrees']:+.1f}°{lock}"
        self.statusBar().showMessage(
            f"{what}   ·   move the mouse, X / Y / Z to lock an axis, Enter or click "
            "to apply, Esc to cancel"
        )

    def finish_manipulation(self, apply: bool) -> bool:
        """Accept the move as one undoable step, or drop it."""
        m, self._manip = self._manip, None
        self.statusBar().clearMessage()
        if m is None:
            return False
        if apply and m["mode"] == "move" and float(np.linalg.norm(m["shift"])) > 1e-9:
            x, y, z = (float(v) for v in m["shift"])
            step = TransformAtoms(tuple(m["indices"]), shift=(x, y, z),
                                  label="Move")  # fmt: skip
        elif apply and m["mode"] == "rotate" and abs(m["degrees"]) > 1e-9:
            step = TransformAtoms(
                tuple(m["indices"]), tuple(float(v) for v in m["rotation"].ravel()),
                tuple(float(v) for v in m["centre"]),
                label=f"Rotate by {m['degrees']:.1f}°,",
            )  # fmt: skip
        else:
            self.refresh()
            return False
        keep = list(m["indices"])
        done = self.apply_step(step)
        if done:
            self.set_selection(keep)  # still selected, to carry on adjusting
        return done

    def _manipulation_preview(self):
        """The selected atoms where the move would put them, drawn pale."""
        from lumacryst.visual.build import atom_radii
        from lumacryst.visual.elements import element_colors
        from lumacryst.visual.manipulate import moved
        from lumacryst.visual.scene import SphereBatch

        m = self._manip
        numbers = np.asarray(self.data.structure.numbers)[m["indices"]]
        centres = moved(m["start"], m["mode"], m["centre"], m["shift"], m["rotation"])
        colors = np.array(element_colors(numbers, self.style_.color_scheme), float)
        colors[:, :3] += (1.0 - colors[:, :3]) * 0.45
        return SphereBatch(centres, atom_radii(numbers, self.style_, self.data.structure), colors,
                           np.full(len(numbers), -1), role="preview")  # fmt: skip

    def _on_move(self, event) -> None:
        self._hover_at(event)
        if self._region is not None:
            self.extend_region(event.x, event.y)
            return
        if self._manip is None:
            return
        if self._manip["origin"] is None:
            self._manip["origin"] = (event.x, event.y)
        ox, oy = self._manip["origin"]
        self.manipulate(event.x - ox, event.y - oy)

    # ------------------------------------------------------------------ builders
    def set_document(self, document: Document, title: str) -> None:
        """Replace the current structure (e.g. after building a new one)."""
        self.activate(document, title)

    def activate(self, document: Document, title: str, *, project_path: Path | None = None,
                 style=None, frame: int = 0, camera: dict | None = None,
                 new_tab: bool = True) -> None:  # fmt: skip
        """Show a document, in a new tab by default (A08). The new tab starts clean:
        no selection, hidden atoms or measurements, the per-structure display
        settings at their defaults (drawing preferences carry over), and only the
        panels and windows that apply to its data."""
        from lumacryst.visual.build import style_for_new_structure

        base = self.style_
        was = getattr(self._session, "solid_from", None)
        if was:  # the tab being left was drawn solid for its size: not a preference
            base = replace(base, mode=was)
        if new_tab or self._session is None:
            self._store_session()
            session = Session(document, title)
            self._session = session
            if self.layout_name != "single":  # a new tab starts with one view
                self.pane_cameras, self.active_pane = [], 0
                self.set_layout("single")
            self.doc_tabs.blockSignals(True)
            i = self.doc_tabs.addTab(title)
            self.doc_tabs.setTabData(i, session)
            self.doc_tabs.setCurrentIndex(i)
            self.doc_tabs.blockSignals(False)
            self.doc_tabs.setVisible(True)
        self._welcome_forced = False
        self._sync_welcome()  # the view takes the welcome page's place
        self.timeline.set_playing(False)
        # A new document gets to be told again what cannot be drawn for it; see
        # _show_scene_warnings for why this is not once per session.
        self._warned.clear()
        self.document = document
        self.selection = set()
        self._selection_order = []
        self.hidden = set()
        self.reference = None  # a reference belongs to the structure it was set on
        self.project_path = project_path
        self._title = title
        self.style_ = style if style is not None else style_for_new_structure(base)
        self._session.solid_from = None
        if style is None:
            self._solid_if_large(document)
        if frame and document.n_frames > 1:
            document.set_frame(frame)
        self._forget_picks()
        self._reset_panels()
        self._clean = None
        self._sync_timeline()
        self._update_adsorption_sites(fresh=True)
        self.refresh(reset_camera=True)
        self._mark_clean()  # after the isosurface panel has set up the new grid
        if camera:
            try:
                self.camera.set_state({k: np.asarray(v) if isinstance(v, list) else v
                                       for k, v in camera.items()})  # fmt: skip
            except (TypeError, ValueError, KeyError):
                log.warning("could not restore the camera of %s", title)
            self.canvas.request_draw()
        self._show_job()  # a new tab has no calculation of its own
        tab = self._ribbon_tab_for(document.data)
        if tab:
            self.ribbon.select_tab(tab)
        self.status_label.setText(self._describe(document.data))
        self.update_commands()
        self._tell_console()  # a new tab means new `atoms` in the console (O01)
        self._tell_pipeline()
        if document.data.electronic is not None:
            # Deliberately NOT opening the window. Reading a vasprun.xml used to
            # throw the Electronic Structure window up unasked, which is wrong
            # twice over: it covers the structure the user opened the file to
            # look at, and it decides for them that bands are what they wanted.
            # The status bar says the data is there; Electronic → Band Structure
            # or DOS opens it when they ask.
            self.statusBar().showMessage(
                "This file carries electronic structure — open it with "
                "Electronic → Band Structure or DOS.",
                12000,
            )
        self._sync_electronic()
        self._sync_data_windows()

    def _sync_data_windows(self) -> None:
        self._sync_slices()
        self._sync_magnetism()
        self._sync_potential()
        self._sync_properties()
        self._sync_other_windows()

    @staticmethod
    def _ribbon_tab_for(data: DataCollection | None) -> str | None:
        """The ribbon tab whose tools a new file of this kind needs (None: keep)."""
        if data is None:
            return None
        if data.trajectory is not None and len(data.trajectory) > 1:
            return "Dynamics"
        if data.electronic is not None or data.volumetric is not None:
            return "Electronic"
        if context_for(data).kind in ("slab", "cluster"):
            return "Surface"
        return None

    # ------------------------------------------------------------------ tabs (A08)
    def _build_doc_tabs(self, parent) -> QTabBar:
        bar = QTabBar(parent)
        bar.setTabsClosable(True)
        bar.setMovable(True)
        bar.setDocumentMode(True)
        bar.setExpanding(False)
        bar.setElideMode(Qt.TextElideMode.ElideMiddle)
        bar.setUsesScrollButtons(True)
        bar.setVisible(False)
        bar.currentChanged.connect(self._switch_to)
        bar.tabCloseRequested.connect(self.close_tab)
        bar.tabBarDoubleClicked.connect(self.duplicate_tab)
        bar.setToolTip("Double-click a tab to open a copy of it beside it")
        return bar

    def duplicate_tab(self, index: int | None = None) -> bool:
        """Open a copy of a tab (by default the active one) as a new tab beside it: the
        same structure, steps and history to undo, look and view, to take another way
        from there. The copy is unsaved exactly when the original is."""
        if index is None:
            index = self.doc_tabs.currentIndex()
        if not 0 <= index < self.doc_tabs.count():
            return False
        self._store_session()
        original = self.doc_tabs.tabData(index)
        if original is None or original.document is None:
            return False
        copy = original.document.duplicate()
        title = f"{original.name} (copy)"
        self.activate(copy, title, style=original.style, frame=copy.frame,
                      camera=original.camera)  # fmt: skip
        self.selection = set(original.selection)
        self._selection_order = list(original.selection_order)
        self.hidden = set(original.hidden)
        self._session.used = set(original.used)
        # unsaved when the original is: the copy holds whatever the original had not saved
        self._clean = original.clean
        here = self._tab_index(self._session)
        if here != index + 1:
            self.doc_tabs.blockSignals(True)
            self.doc_tabs.moveTab(here, index + 1)
            self.doc_tabs.blockSignals(False)
        self._update_title()
        self.refresh()
        self.statusBar().showMessage(f"Opened a copy of {original.name}", 5000)
        return True

    @property
    def sessions(self) -> list[Session]:
        """Open tabs, in their order on the tab bar."""
        self._store_session()
        return [self.doc_tabs.tabData(i) for i in range(self.doc_tabs.count())]

    # -------------------------------------------------------------- welcome page
    def _sync_welcome(self) -> None:
        """The welcome page in the view's place when no structure is open (and it is
        wanted), or after Help → Welcome Page; the view otherwise."""
        from lumacryst.gui import welcome

        wanted = welcome.enabled() and (self._session is None or self._welcome_forced)
        if wanted:
            self.welcome.refresh()
        if wanted == (not self.welcome.isHidden()):
            return
        if wanted:
            self.canvas.hide()
            self.welcome.show()
        else:
            self.welcome.hide()
            self.canvas.show()
            layout = self.centralWidget().layout() if self.centralWidget() else None
            if layout is not None:
                layout.activate()  # the view has its size before anything is drawn
            self.canvas.request_draw()

    def show_welcome(self) -> None:
        """Help → Welcome Page: recent files, examples and what is new; also while a
        structure is open, until a tab or Back to the Structure is chosen."""
        from lumacryst.gui import welcome

        welcome.set_enabled(True)
        self._welcome_forced = True
        self._sync_welcome()

    def hide_welcome(self) -> None:
        self._welcome_forced = False
        if self._session is None:
            from lumacryst.gui import welcome

            if welcome.enabled():
                return  # nothing open: the page is what there is to see
        self.welcome.hide()
        self.canvas.show()
        self.canvas.request_draw()

    def keep_thumbnail(self) -> Path | None:
        """Keep a small picture of the view for the welcome page, under the file the
        tab came from (a project, or the structure file it was opened from). Read back
        from the frame already drawn: nothing is rendered again."""
        from lumacryst.core import recent

        if self.data is None or self.canvas.isHidden():
            return None
        source = self.project_path or getattr(self.data, "source", None)
        if not source:
            return None
        try:
            frame = self.renderer.snapshot()
        except Exception:  # a picture for the welcome page is never worth an error
            log.debug("no picture of the view", exc_info=True)
            return None
        return recent.save_thumbnail(source, frame)

    def notify(self, title: str, text: str = "", action=None, label: str = "Show",
               failed: bool = False, started: float | None = None, session=None,
               window=None):  # fmt: skip
        """A note in the corner that a background job has ended (gui.toasts), with a
        button that runs ``action``. ``started`` (time.monotonic() at the start): a
        job that took only a few seconds while the window was active gets none.

        A job of ``session`` (a tab) gets no note while that tab is the one showing
        and LumaCryst is in front: the user is looking at the result (owner, 21 Dec).
        The same for a job of ``window`` (Phonons, Vibrations ...) while that window
        is the active one."""
        if self.toasts.active():
            if session is not None and session is self._session:
                return None
            if window is not None and window.isActiveWindow():
                return None
        return self.toasts.show(title, text, action, label, failed, started)

    def show_session(self, session) -> bool:
        """Bring a tab to the front (a finished job's Show button). False when the
        tab has been closed since."""
        index = self._tab_index(session)
        if index < 0:
            self.statusBar().showMessage("That tab has been closed", 5000)
            return False
        self.doc_tabs.setCurrentIndex(index)
        return True

    def _tab_index(self, session: Session | None) -> int:
        for i in range(self.doc_tabs.count()):
            if self.doc_tabs.tabData(i) is session:
                return i
        return -1

    def _store_session(self) -> None:
        """Copy the window's live state into the active tab."""
        self.glide.finish()  # the view it was going to, not a frame on the way
        s = self._session
        if s is None:
            return
        s.document, s.title, s.project_path = self.document, self._title, self.project_path
        s.style, s.clean = self.style_, self._clean
        s.selection, s.selection_order = set(self.selection), list(self._selection_order)
        s.picked = {i: list(p) for i, p in self._picked.items()}
        s.hidden = set(self.hidden)
        s.view_undo, s.view_redo = list(self._view_undo), list(self._view_redo)
        s.ribbon_tab = self.ribbon.current_tab()
        s.layout = self.layout_name
        from lumacryst.visual.build import json_ready

        try:
            s.camera = json_ready(dict(self.camera.get_state()))
            # every pane's own view and projection, and which pane was active
            s.panes = [(json_ready(dict(c.get_state())), projection) for c, projection
                       in zip(self.pane_cameras, self.pane_projection, strict=False)]  # fmt: skip
            s.active_pane = self.active_pane
        except Exception:  # pygfx camera state is best effort
            s.camera, s.panes = None, []

    def _switch_to(self, index: int) -> None:
        """Show tab ``index``: its structure, selection, style, camera and ribbon tab."""
        session = self.doc_tabs.tabData(index) if index >= 0 else None
        if session is None:
            self._session = None
            if self.document is not None or self.doc_tabs.isVisible():
                self._show_nothing()
            return
        if self._welcome_forced:  # Help → Welcome Page, then a tab was chosen
            self._welcome_forced = False
            self._sync_welcome()
        if session is self._session:
            return
        self._store_session()
        self.timeline.set_playing(False)
        self._session = session
        self.document, self._title = session.document, session.title
        self.project_path, self.style_, self._clean = (session.project_path, session.style,
                                                       session.clean)  # fmt: skip
        self.selection, self._selection_order = set(session.selection), list(
            session.selection_order)  # fmt: skip
        self.hidden = set(session.hidden)
        self._view_undo = list(getattr(session, "view_undo", []) or [])
        self._view_redo = list(getattr(session, "view_redo", []) or [])
        self._forget_picks()
        self._picked = dict(getattr(session, "picked", {}) or {})
        self._reset_panels()
        self._sync_timeline()
        self._update_adsorption_sites(fresh=True)
        self.refresh(reset_camera=session.camera is None)
        if session.camera is not None:
            try:
                self.camera.set_state(session.camera)
            except Exception:
                self.refresh(reset_camera=True)
            self.canvas.request_draw()
        if session.layout != self.layout_name or session.layout != "single":
            self.active_pane = 0
            self.pane_cameras = []  # they framed the other tab's structure
            self.set_layout(session.layout)
            self._restore_panes(session)
        if session.ribbon_tab:
            self.ribbon.select_tab(session.ribbon_tab)
        self._update_title()
        self.status_label.setText(self._describe(self.document.data))
        self.selection_label.setText(self._selection_summary())
        self.update_commands()
        self._show_job()
        self._sync_electronic()
        self._sync_data_windows()

    def _restore_panes(self, session) -> None:
        """Give a split tab its panes back as they were left: each one's view and
        projection, and the pane that was active."""
        if not session.panes or len(session.panes) != len(self.pane_cameras):
            return
        try:
            for camera, (state, _projection) in zip(self.pane_cameras, session.panes, strict=True):
                camera.set_state({k: np.asarray(v) if isinstance(v, list) else v
                                  for k, v in state.items()})  # fmt: skip
        except (TypeError, ValueError, KeyError):
            log.warning("could not restore the views of %s", session.title)
            self._build_panes()
            return
        self.pane_projection = [projection for _state, projection in session.panes]
        self.active_pane = min(max(0, session.active_pane), len(self.pane_cameras) - 1)
        self._sync_checks()
        self.canvas.request_draw()

    def _show_nothing(self) -> None:
        """No tab left: an empty view and tools that need a structure greyed out."""
        self.document = None
        self.selection, self._selection_order, self.hidden = set(), [], set()
        self._view_undo, self._view_redo = [], []
        self._picked = {}
        self.project_path, self._title, self._clean = None, "", None
        self._forget_picks()
        self._reset_panels()
        self._sync_timeline()
        self.pane_cameras, self.active_pane = [], 0
        self.set_layout("single")  # no structure, no split: the next one starts plain
        self._draw_empty()  # the canvas keeps the colour the user chose
        self.doc_tabs.setVisible(False)
        self._sync_welcome()
        self._update_title()
        self.status_label.setText("Open a structure file (Ctrl+O) or drop one here.")
        self.selection_label.setText(self._selection_summary())
        self.update_commands()
        self._show_job()
        self._sync_electronic()
        self._sync_data_windows()

    def close_tab(self, index: int | None = None) -> bool:
        """Close a tab (the current one by default), asking about unsaved changes."""
        if index is None:
            index = self.doc_tabs.currentIndex()
        if index < 0:
            return False
        shown = index == self.doc_tabs.currentIndex()
        if not shown:
            self.doc_tabs.setCurrentIndex(index)  # so the question shows that structure
        if not self.maybe_discard():
            return False
        if shown:
            self.keep_thumbnail()  # how it was left, for the welcome page
        self._drop_job(self._session)
        if self._session is not None:
            self._autosave.forget(str(id(self._session)))
        self._session = None  # nothing to store from the tab being closed
        self.doc_tabs.blockSignals(True)
        self.doc_tabs.removeTab(index)
        self.doc_tabs.blockSignals(False)
        self._switch_to(self.doc_tabs.currentIndex())  # -1 when it was the last tab
        return True

    def close_all_tabs(self) -> bool:
        while self.doc_tabs.count():
            if not self.close_tab(self.doc_tabs.count() - 1):
                return False
        return True

    def maybe_discard_all(self) -> bool:
        """Before quitting: ask about every tab with unsaved changes."""
        if not self.confirm_discard:
            return True
        for s in self.sessions:
            if s.is_modified:
                self.doc_tabs.setCurrentIndex(self._tab_index(s))
                if not self.maybe_discard():
                    return False
        return True

    def next_tab(self, step: int = 1) -> None:
        n = self.doc_tabs.count()
        if n > 1:
            self.doc_tabs.setCurrentIndex((self.doc_tabs.currentIndex() + step) % n)

    def _reset_panels(self) -> None:
        """Side panels for a new document: close those that do not apply to it."""
        data = self.data
        kind = context_for(data).kind if data is not None else "none"
        if self.measure_panel is not None and self.measure_panel.isVisible():
            self.measure_panel.hide()
        if "analyze.measure" in getattr(self, "actions", {}):
            self.actions["analyze.measure"].setChecked(False)
        if self.iso_panel is not None:
            if data is None or data.volumetric is None:
                self.iso_panel.hide()
            else:
                self.iso_panel.show()  # new grid: _sync_volumetric resets its settings
        if self.adsorption is not None and kind not in ("slab", "cluster"):
            self.adsorption.hide()
        if self.structure_id_panel is not None:
            # The panel belongs to the structure it was opened on: it goes when that
            # tab is closed or left, and comes back with a tab that has an
            # identification in its pipeline.
            self.structure_id_panel.follow_document()

    def _sync_other_windows(self) -> None:
        """Windows that show the open structure follow it, or close when it lacks what
        they need."""
        data = self.data
        n_frames = self.document.n_frames if self.document is not None else 1
        kind = context_for(data).kind if data is not None else "none"
        for w, ok in ((self.rdf_window, n_frames > 1), (self.msd_window, n_frames > 1),
                      (self.coverage_window, kind in ("slab", "cluster")),
                      (self.brillouin_window, data is not None and data.structure is not None
                       and data.structure.has_cell)):  # fmt: skip
            if w is not None and w.isVisible() and not ok:
                w.hide()
        if self.brillouin_window is not None and self.brillouin_window.isVisible():
            self.brillouin_window.set_data(data)
        if self.vasp_window is not None and self.vasp_window.isVisible():
            self.vasp_window.set_data(data)
        if self.polyhedra_window is not None and self.polyhedra_window.isVisible():
            self.polyhedra_window.set_data(data)
        if self.valence_window is not None and self.valence_window.isVisible():
            self.valence_window.set_data(data)
        if self.alignment_window is not None and self.alignment_window.isVisible():
            self.alignment_window.set_data(data)
        if self.wavefunction_window is not None and self.wavefunction_window.isVisible():
            self.wavefunction_window.set_data(data)
        if self.coordination_window is not None and self.coordination_window.isVisible():
            self.coordination_window.set_data(data)

    def build_new(self, builder: str, **params) -> bool:
        try:
            doc = Document.build(builder, **params)
        except BuildError as e:
            QMessageBox.warning(self, "Cannot build", str(e))
            return False
        self.set_document(doc, doc.state.source.describe())
        return True

    def bulk_dialog(self) -> None:
        dlg = BulkDialog(self)
        if exec_modal(dlg):
            self.build_new("bulk", **dlg.params())

    def lowdim_dialog(self, kind: str = "tube"):
        """Build → Nanotube / Nanoribbon / Nanowire (B08, B22, B20): one dialog, opened
        on the kind whose tool was pressed."""
        from lumacryst.gui.builder_dialogs import LowDimensionalDialog

        dlg = LowDimensionalDialog(self, kind=kind)
        if exec_modal(dlg):
            step = dlg.step()
            if step is not None:  # cut from the structure that is open (R34)
                self.apply_step(step)
            else:
                self.build_new("lowdim", **dlg.params())
        return dlg

    def passivate_structure(self) -> None:
        """Build → Passivate (B25): hydrogen on whatever bonds are left dangling."""
        from lumacryst.pipeline.steps import Passivate

        if self.data is None:
            return None
        before = len(self.data.structure)
        self.apply_step(Passivate())
        if self.data is not None:
            added = len(self.data.structure) - before
            self.statusBar().showMessage(
                f"Capped {added} dangling bond{'s' if added != 1 else ''} with hydrogen", 6000
            )
        self.note_use("B25")
        return None

    def nanoparticle_dialog(self) -> None:
        from lumacryst.gui.builder_dialogs import NanoparticleDialog

        dlg = NanoparticleDialog(self)
        if exec_modal(dlg):
            self.build_new("nanoparticle", **dlg.params())

    def batch_convert_dialog(self, paths=()):
        """Convert many structure files to one format (A06)."""
        from lumacryst.gui.convert_dialog import ConvertDialog

        dlg = ConvertDialog(self)
        if paths:
            dlg.add(paths)
        elif self.project_path or self._title:
            source = self.document.state.source if self.document is not None else None
            path = getattr(source, "path", None)
            if path:
                dlg.add([path])
        exec_modal(dlg)
        return dlg

    def moire_dialog(self) -> None:
        """Build a twisted bilayer (B23)."""
        from lumacryst.gui.moire_dialog import MoireDialog

        dlg = MoireDialog(self)
        if exec_modal(dlg):
            self.note_use("moire")
            self.build_new("moire", **dlg.params())

    def molecule_dialog(self) -> None:
        """Build a molecule from the library or from SMILES (B06)."""
        from lumacryst.gui.builder_dialogs import MoleculeDialog

        dlg = MoleculeDialog(self)
        if exec_modal(dlg):
            self.build_new("molecule", **dlg.params())

    def sketch_dialog(self, dialog=None) -> None:
        """Draw a molecule and build it (B06). From Canvas brings in the molecule that
        is open, and Build then puts the new one in its place."""
        from lumacryst.gui.sketch_dialog import SketchDialog

        open_ = self.document.as_sketch if self.document is not None and self.data else None
        dlg = dialog or SketchDialog(self, from_canvas=open_)
        if dialog is not None or exec_modal(dlg):
            if dlg.replaces() and self.document is not None:
                self.replace_with_sketch(dlg.params())
            else:
                self.build_new("sketch", **dlg.params())

    def replace_with_sketch(self, params: dict) -> bool:
        """Put a sketch in place of the open molecule, undoably (B06)."""
        from lumacryst.pipeline.document import BuildSource

        self._note_size()
        try:
            self.document.replace_source(BuildSource.make("sketch", **params), "Edit Sketch")
        except BuildError as e:
            QMessageBox.warning(self, "Cannot build", str(e))
            return False
        self._after_change("Edit Sketch (Undo brings back the molecule that was there)")
        return True

    def spacegroup_dialog(self) -> None:
        from lumacryst.gui.builder_dialogs import SpaceGroupDialog

        dlg = SpaceGroupDialog(self)
        if exec_modal(dlg):
            self.build_new("spacegroup", **dlg.params())

    def defect_dialog(self) -> None:
        from lumacryst.gui.edit_dialogs import DefectDialog

        if not self.data:
            return
        dlg = DefectDialog(self)
        if exec_modal(dlg):
            self.apply_defect(dlg.steps())

    def apply_defect(self, steps) -> bool:
        """Apply a supercell and/or defect steps, then select the new or changed atoms."""
        from lumacryst.pipeline.steps import PointDefect

        for step in steps:
            if not self.apply_step(step):
                return False
        defect = next((s for s in steps if isinstance(s, PointDefect)), None)
        if defect is not None and defect.kind == "substitution":
            self.set_selection(list(defect.indices))
        elif defect is not None and defect.kind == "interstitial" and steps[-1] is defect:
            n = len(self.data.structure)
            self.set_selection(list(range(n - len(defect.positions), n)))
        return True

    def show_compare(self):
        from lumacryst.gui.compare_window import CompareWindow

        if self.compare_window is None:
            self.compare_window = CompareWindow(self)
        self.compare_window.show()
        self.compare_window.raise_()
        return self.compare_window

    def surface_dialog(self) -> None:
        dlg = SurfaceDialog(self)
        if exec_modal(dlg):
            self.build_new("surface", **dlg.params())

    def cleave_dialog(self) -> None:
        if not self.data:
            return
        dlg = CleaveDialog(self.data.structure.to_ase(), self)
        if exec_modal(dlg):
            self.apply_step(CleaveSlab(**dlg.params()))

    def boundary_dialog(self) -> None:
        """Build a CSL grain boundary from the open crystal (B18)."""
        if not self.data or self.data.structure is None:
            return
        from lumacryst.gui.boundary_dialog import BoundaryDialog

        dlg = BoundaryDialog(self.data.structure, self)
        if exec_modal(dlg):
            self.apply_step(GrainBoundary(**dlg.params()))

    def interface_dialog(self) -> None:
        """Put a film on the open crystal as a lattice-matched interface (B17)."""
        if not self.data or self.data.structure is None:
            return
        from lumacryst.gui.interface_dialogs import InterfaceDialog

        dlg = InterfaceDialog(self.data.structure, self)
        if exec_modal(dlg) and dlg.film is not None:
            try:
                step = BuildInterface.of(dlg.film.to_ase(), dlg.film_name, **dlg.params())
            except StepError as error:
                self.statusBar().showMessage(str(error), 8000)
                return
            self.apply_step(step)

    def stack_dialog(self) -> None:
        """Stack 2D layers in a chosen registry (B24)."""
        from lumacryst.gui.interface_dialogs import StackDialog

        base = None
        if self.data is not None and self.data.structure is not None:
            base = self.data.structure.to_ase()
        dlg = StackDialog(self, base=base)
        if not exec_modal(dlg):
            return
        if dlg.uses_open_layer():
            self.apply_step(StackWith(**dlg.step_params()))
        else:
            self.build_new("stack", **dlg.params())

    def cell_dialog(self) -> None:
        """Reduce, unskew or rebox the cell (B34)."""
        if not self.data or self.data.structure is None:
            return
        from lumacryst.gui.deform_dialogs import CellDialog

        dlg = CellDialog(self.data.structure, self)
        if exec_modal(dlg):
            self.apply_step(TidyCell(**dlg.params()))

    def roll_dialog(self) -> None:
        """Roll a sheet into a tube or bend it to a radius (B29)."""
        self._deform_dialog("roll")

    def twist_dialog(self) -> None:
        """Twist about an axis (B29)."""
        self._deform_dialog("twist")

    def _deform_dialog(self, mode: str) -> None:
        if not self.data or self.data.structure is None:
            return
        from lumacryst.gui.deform_dialogs import DeformDialog

        dlg = DeformDialog(self.data.structure, self, mode=mode)
        if exec_modal(dlg):
            self.apply_step(Twist(**dlg.params()) if mode == "twist" else Roll(**dlg.params()))

    def dislocation_dialog(self, dialog=None) -> None:
        """Insert a straight dislocation (B19)."""
        if not self.data or self.data.structure is None:
            return
        from lumacryst.gui.deform_dialogs import DislocationDialog

        dlg = dialog or DislocationDialog(self.data.structure, self)
        accepted = dialog is not None or exec_modal(dlg)
        if accepted and self.apply_step(dlg.step()):
            self.note_use("dislocation")

    def velocities_dialog(self) -> None:
        """Draw initial velocities from a Maxwell-Boltzmann distribution (B36)."""
        if not self.data or self.data.structure is None:
            return
        from lumacryst.gui.deform_dialogs import VelocityDialog

        dlg = VelocityDialog(self.data.structure, self)
        if exec_modal(dlg):
            self.apply_step(SetVelocities(**dlg.params()))

    def wulff_dialog(self):
        """The Wulff habit, and the nanocrystal or polycrystal it implies (D14, B21, B26)."""
        if self.data is None or self.data.structure is None:
            return None
        if not self.data.structure.has_cell:
            QMessageBox.information(
                self, "Wulff Shape",
                "A crystal habit comes from a periodic crystal: open one first.",
            )  # fmt: skip
            return None
        from lumacryst.gui.wulff_window import WulffWindow

        self.note_use("wulff")
        if self.wulff_window is None or self.wulff_window.structure is not self.data.structure:
            self.wulff_window = WulffWindow(self.data.structure, self)
        self.wulff_window.show()
        self.wulff_window.raise_()
        return self.wulff_window

    def path_dialog(self):
        """Interpolate NEB images between the open structure and another (B16)."""
        if self.data is None or self.data.structure is None:
            return None
        from lumacryst.gui.path_dialog import PathDialog

        dlg = PathDialog(self.data.structure, self)
        exec_modal(dlg)
        return dlg

    def clear_adsorbates(self) -> int:
        """Remove every adsorbate, leaving the surface (the Adsorption panel's button).

        What counts as an adsorbate is what the site finder already decides, with the
        panel's own choice of surface elements, so the two cannot disagree."""
        from lumacryst.builders.adsorption import SiteError, substrate_mask

        if self.data is None or self.data.structure is None:
            return 0
        surface = None
        if self.adsorption is not None and hasattr(self.adsorption, "substrate_elements"):
            surface = self.adsorption.substrate_elements() or None
        try:
            mask = substrate_mask(self.data.structure, substrate=surface)
        except SiteError as e:
            self.statusBar().showMessage(str(e), 6000)
            return 0
        extra = [int(i) for i in np.flatnonzero(~mask)]
        if not extra:
            self.statusBar().showMessage("There are no adsorbates on this surface.", 5000)
            return 0
        self.apply_step(DeleteAtoms(tuple(extra)))
        self.statusBar().showMessage(f"Removed {len(extra)} adsorbate atoms.", 5000)
        return len(extra)

    def vacuum_dialog(self, dialog=None) -> None:
        """Surface → Vacuum: the gap along c, and the slab at the centre or the bottom."""
        if not self.data:
            return
        from lumacryst.commands.context import vacuum_gaps
        from lumacryst.gui.structure_dialogs import VacuumDialog

        current = float(vacuum_gaps(self.data.structure)[2])
        dlg = dialog or VacuumDialog(current, _slab_position(self.data.structure), self)
        if dialog is not None or exec_modal(dlg):
            self.apply_step(SetVacuum(**dlg.params()))

    def fix_layers_dialog(self) -> None:
        if not self.data:
            return
        from lumacryst.builders.crystals import layer_index

        n_layers = int(layer_index(self.data.structure.to_ase()).max()) + 1
        value, ok = QInputDialog.getInt(
            self, "Fix Layers",
            f"Fix the bottom N of {n_layers} layers (0 releases all fixed atoms):",
            min(2, n_layers), 0, n_layers,
        )  # fmt: skip
        if ok:
            self.apply_step(FixLayers(value))

    def fix_selected(self) -> None:
        if not self.selection:
            return
        idx = tuple(sorted(self.selection))
        already = bool(self.data.structure.fixed[list(idx)].all())
        self.apply_step(FixAtoms(idx, fixed=not already))

    def export_structure_dialog(self) -> None:
        if not self.data:
            return
        start = "POSCAR"
        path, chosen = QFileDialog.getSaveFileName(self, "Export Structure", start, save_filter())
        if not path:
            return
        p = Path(path)
        if guess_write_format(p) is None:  # no extension typed: take it from the filter
            ext = chosen.split("(")[-1].split()[0].strip("*)")
            p = p.with_name(p.name + ext) if ext.startswith(".") else p.with_name(ext)
        self.export_structure(p)

    def export_structure(self, path) -> Path | None:
        try:
            out = write_structure(self.data, path)
        except WriteError as e:
            QMessageBox.warning(self, "Export Structure", str(e))
            return None
        from lumacryst.io.writers import constraint_notes

        notes = constraint_notes(self.data, out)
        self.last_export_notes = notes
        if notes:  # the file is fine; what it could not carry is worth a moment
            QMessageBox.information(self, "Export Structure",
                                    f"Saved {Path(out).name}.\n\n" + "\n".join(notes))  # fmt: skip
        self.statusBar().showMessage(f"Saved {Path(out).name}", 6000)
        return out

    # ------------------------------------------------------------------ style & view
    def display_options(self, tab: str | None = None):
        """Display Options dialog (polyhedra, lattice planes, labels)."""
        from lumacryst.gui.display_dialog import DisplayOptionsDialog

        if self.display_dialog is None:
            self.display_dialog = DisplayOptionsDialog(self)
        if tab:
            for k in range(self.display_dialog.tabs.count()):
                if self.display_dialog.tabs.tabText(k) == tab:
                    self.display_dialog.tabs.setCurrentIndex(k)
        self.display_dialog.sync()
        self.display_dialog.show()
        self.display_dialog.raise_()
        return self.display_dialog

    def set_style(self, **changes) -> None:
        fields = {**self.style_.__dict__, **changes}
        if "mode" in changes and self._session is not None:
            self._session.solid_from = None  # the user chose a style for this tab
        self.style_ = Style(**fields)
        if "projection" in changes:  # chosen for the tab as a whole: every pane
            self.pane_projection = [self.style_.projection] * len(self.pane_cameras)
        self.refresh()
        self._sync_checks()
        if any(k in REMEMBERED_FIELDS for k in changes):
            self.remember_style()

    def restore_defaults(self, everything: bool | None = None) -> list[str]:
        """Help → Restore Defaults: forget the remembered settings.

        Asks which (``everything`` None): only how things look, or also what the app
        was pointed to (POTCAR folder, API key, recent files). The open structures are
        not touched; their look goes back to the defaults at once."""
        from lumacryst.core import settings
        from lumacryst.gui import ribbon as ribbon_module

        if everything is None:
            box = QMessageBox(self)
            box.setWindowTitle("Restore Defaults")
            box.setIcon(QMessageBox.Icon.Question)
            box.setText("Which settings should go back to their defaults?")
            box.setInformativeText(
                "Appearance: drawing style, colours, canvas, legend and scale bar, "
                "theme, ribbon labels and language.\n\n"
                "Everything: also the POTCAR folder, the Materials Project key, recent "
                "files, crash reporting and disabled plugins.\n\n"
                "Open structures and saved projects are not changed. The settings as "
                f"they are now are kept in {settings.BACKUP_NAME} beside the settings file."
            )
            menus = QCheckBox("Show the menu bar (File, Edit, View, Tools, Help)")
            menus.setChecked(self.menuBar().isVisible() or self.menu_bar_wanted())
            menus.toggled.connect(self.show_menu_bar)  # at once, whichever button follows
            box.setCheckBox(menus)
            look = box.addButton("Appearance", QMessageBox.ButtonRole.AcceptRole)
            whole = box.addButton("Everything", QMessageBox.ButtonRole.DestructiveRole)
            box.addButton(QMessageBox.StandardButton.Cancel)
            box.exec()
            if box.clickedButton() not in (look, whole):
                return []
            everything = box.clickedButton() is whole
        try:
            gone = settings.reset(everything)
        except OSError as e:
            QMessageBox.warning(self, "Restore Defaults", f"The settings could not be written: {e}")
            return []
        fresh = first_style()
        self.style_ = replace(self.style_, **{f: getattr(fresh, f) for f in REMEMBERED_FIELDS})
        theme.apply_mode()  # nothing is remembered now: the theme of a first start
        self.ribbon.set_labels(ribbon_module.DEFAULT_LABELS, remember=False)
        if everything:
            self._fill_recent_menu()
        if self.data is not None:
            self.refresh()
        else:
            self._draw_empty()
        self._sync_checks()
        self.statusBar().showMessage(
            "Settings restored to their defaults" if gone else "The settings were already "
            "at their defaults", 8000)  # fmt: skip
        return gone

    def _solid_if_large(self, document) -> None:
        """Open a large structure with full-size atoms, so it is not seen through.

        Ball-and-stick shrinks the atoms to show the bonds between them. In a cell of
        tens of thousands of atoms that shows the far side and the inside instead
        (grain-boundary atoms *inside* a polycrystal, where OVITO shows only those on
        its faces), and above the bond limit there are no bonds to show at all. Such
        a tab starts space-filling. It is this tab's style, not the user's
        preference: View → Style changes it back, and the next small structure opens
        ball-and-stick as before."""
        data = document.data
        structure = data.structure if data is not None else None
        if structure is None or len(structure) < SOLID_FROM_ATOMS:
            was = getattr(self._session, "solid_from", None)
            if was and self.style_.mode == "space-filling":
                # it was solid only for its size, and is small again (an undo)
                self.style_ = replace(self.style_, mode=was)
                self._session.solid_from = None
            return
        if self.style_.mode != "ball-and-stick":
            return
        self._session.solid_from = self.style_.mode
        self.style_ = replace(self.style_, mode="space-filling")
        self.statusBar().showMessage(
            f"{len(structure):,} atoms: drawn with full-size atoms so the structure is "
            "solid. View → Style changes it.", 12000,
        )  # fmt: skip

    def remember_style(self) -> None:
        """Save how the user likes the canvas, so the next session opens that way."""
        from lumacryst.core import settings

        style = self.style_
        was = getattr(self._session, "solid_from", None)
        if was:  # drawn solid for its size: the preference is still what it was
            style = replace(style, mode=was)
        try:
            settings.set("style", remembered(style))
        except OSError as e:  # a read-only config directory must not break the app
            log.warning("could not save the display settings: %s", e)

    def view_along(self, axis: int) -> None:
        """Look along lattice vector a (0), b (1) or c (2), with that axis pointing at you."""
        if self.data is None or not self.data.structure.has_cell:
            return
        cell = self.data.structure.cell
        self.look_towards(cell[axis], up=cell[2] if axis != 2 else cell[1])

    def view_direction(self):
        """Unit vector from the structure towards the viewer in the active pane, or
        None with nothing open."""
        if self.data is None:
            return None
        from lumacryst.gui.camera_glide import rotate

        v = np.asarray(rotate(self.active_camera.get_state()["rotation"], (0.0, 0.0, 1.0)), float)
        n = float(np.linalg.norm(v))
        return v / n if n > 0 else None

    def look_towards(self, direction, up=None) -> bool:
        """Point the camera at the structure from along ``direction`` (a Cartesian vector
        that points from the structure towards the viewer). ``up`` is a hint; the lattice
        vector least parallel to the view is used when it is not given (G08)."""
        if self.data is None:
            return False
        direction = np.asarray(direction, float)
        if np.linalg.norm(direction) < 1e-9:
            return False
        direction = direction / np.linalg.norm(direction)
        if up is None:
            cell = self.data.structure.cell
            if self.data.structure.has_cell:
                lengths = np.linalg.norm(cell, axis=1)
                dots = np.abs(cell @ direction) / np.maximum(lengths, 1e-12)
                up = cell[int(np.argmin(dots))]
            else:
                up = (0.0, 0.0, 1.0)
        up = np.asarray(up, float)
        up = up - direction * float(up @ direction)  # keep it perpendicular to the view
        if np.linalg.norm(up) < 1e-6:
            up = np.cross(direction, (1.0, 0.0, 0.0))
            if np.linalg.norm(up) < 1e-6:
                up = np.cross(direction, (0.0, 1.0, 0.0))
        # the scene on screen already knows how to frame the structure: building it
        # again took seconds with bonded neighbours drawn (owner, 21 Dec)
        shown = getattr(self.graph, "render_scene", None)
        base = getattr(shown, "camera", None)
        if base is None:
            base = build_scene(self.data, self.style_).camera
        spec = replace(base, view_dir=tuple(-direction),
                       up=tuple(up / np.linalg.norm(up)))  # fmt: skip
        spec = replace(spec, projection=self.active_projection())
        camera = self.active_camera
        self.glide.move(camera, lambda: self._turn_keeping_zoom(camera, spec))
        self.canvas.request_draw()
        return True

    def _turn_keeping_zoom(self, camera, spec) -> None:
        """Turn ``camera`` to the direction of ``spec`` about the point it looks at,
        keeping how far it is zoomed: Along a after zooming in stays zoomed in (owner,
        21 Dec). Reset View is what frames the whole structure again."""
        from lumacryst.gui.camera_glide import distance_factor, pivot, rotate

        before = dict(camera.get_state())
        fit_camera(camera, spec)
        after = dict(camera.get_state())
        if float(before.get("fov", 0.0)) != float(after.get("fov", 0.0)):
            return  # a change of projection: frame afresh
        centre = pivot(before)
        size = 0.5 * (float(before["width"]) + float(before["height"]))
        d = distance_factor(float(after.get("fov", 0.0))) * size
        after.update(width=before["width"], height=before["height"],
                     zoom=before.get("zoom", after.get("zoom", 1.0)),
                     position=centre + rotate(after["rotation"], (0.0, 0.0, d)))  # fmt: skip
        camera.set_state(after)

    def view_direction_dialog(self, plane: bool = False):
        """Look along a lattice direction [uvw], or normal to a plane (hkl) (G08)."""
        from lumacryst.gui.view_dialog import ViewDirectionDialog

        if self.data is None or not self.data.structure.has_cell:
            QMessageBox.information(self, "View Direction", "Open a structure with a cell first.")
            return None
        dlg = ViewDirectionDialog(self, plane=plane)
        exec_modal(dlg)
        return dlg

    def movie_dialog(self):
        """Dynamics → Movie (G05): the run playing, or the structure turning."""
        from lumacryst.gui.movie_dialog import MovieDialog

        if self.data is None:
            return None
        dlg = MovieDialog(self)
        exec_modal(dlg)
        self.note_use("G05")
        return dlg

    def background_dialog(self):
        """View → Background (G12): a colour or a gradient behind the structure."""
        from lumacryst.gui.background_dialog import BackgroundDialog

        dlg = BackgroundDialog(self)
        exec_modal(dlg)
        return dlg

    def occlusion_dialog(self):
        """Render → Ambient Occlusion (G01)."""
        from lumacryst.gui.occlusion_dialog import OcclusionDialog

        dlg = OcclusionDialog(self)
        exec_modal(dlg)
        self.note_use("G01")
        return dlg

    def materials_dialog(self, focus: str = "material"):
        """Render → Materials (G12): what each surface is made of, and the lighting."""
        from lumacryst.gui.materials_dialog import MaterialsDialog

        dlg = MaterialsDialog(self, focus)
        exec_modal(dlg)
        self.note_use("G12")
        return dlg

    def range_dialog(self):
        """View → Drawing Range (E03): the fractional box to draw."""
        from lumacryst.gui.range_dialog import DrawingRangeDialog

        dlg = DrawingRangeDialog(self)
        exec_modal(dlg)
        return dlg

    def vectors_dialog(self, source: str | None = None):
        """View → Vectors (E07): which per-atom vectors to draw as arrows."""
        from lumacryst.gui.vectors_dialog import VectorsDialog

        dlg = VectorsDialog(self, source)
        exec_modal(dlg)
        return dlg

    def displacement_dialog(self):
        """Dynamics → Displacements (M04): the same dialog, opened on the
        displacement from a reference frame."""
        return self.vectors_dialog("displacements")

    def polarity_dialog(self):
        """Surface → Polarity Check (D03)."""
        from lumacryst.analysis.polarity import PolarityError, check
        from lumacryst.gui.polarity_dialog import PolarityDialog

        if self.data is None:
            return None
        try:
            report = check(self.data.structure)
        except PolarityError as e:
            QMessageBox.information(self, "Polarity Check", str(e))
            return None
        self.note_use("D03")
        self.statusBar().showMessage(report.summary(), 8000)
        dlg = PolarityDialog(self, report)
        window_modal(dlg)
        return dlg

    def feedback_dialog(self):
        """Help → Feedback (Q05): a pre-filled feature request on GitHub."""
        from lumacryst.gui.feedback_dialog import FeedbackDialog

        dlg = FeedbackDialog(self)
        exec_modal(dlg)
        return dlg

    def repeat_dialog(self) -> None:
        dlg = QDialog(self)
        dlg.setWindowTitle("Repeat Images")
        form = QFormLayout(dlg)
        spins = []
        for axis, n in zip("abc", self.style_.repeat, strict=True):
            sp = QSpinBox()
            sp.setRange(1, 10)
            sp.setValue(n)
            form.addRow(f"Cells along {axis}", sp)
            spins.append(sp)
        note = QLabel(theme.span("Display only: the structure, export and undo history are "
                                 "unchanged."))  # fmt: skip
        note.setWordWrap(True)
        form.addRow(note)
        bb = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        form.addRow(bb)
        if exec_modal(dlg):
            self.set_style(repeat=tuple(sp.value() for sp in spins))
            self.reset_view()

    # ------------------------------------------------------------------ commands
    def _bind_handlers(self) -> None:
        r = self.registry
        r.bind("file.open", self.open_dialog)
        r.bind("file.close", self.close_tab)
        r.bind("file.save", self.save_project)
        r.bind("file.save_as", self.save_project_as)
        r.bind("file.export_image", self.export_dialog)
        r.bind("select.box", lambda on: self.set_region_mode("box", on))
        r.bind("select.lasso", lambda on: self.set_region_mode("lasso", on))
        r.bind("view.reset", self.reset_view)
        r.bind("view.centre_selection", self.centre_on_selection)
        r.bind("view.smooth_camera", self.set_smooth_camera)
        r.bind("file.copy_image", self.copy_picture)
        r.bind("help.welcome", self.show_welcome)
        r.bind("help.report_bug", self.report_bug)
        for mode in STYLES:
            r.bind(f"view.style.{mode}", lambda _c=True, m=mode: self.set_style(mode=m))
        r.bind("view.cell", lambda on: self.set_style(show_cell=on))
        r.bind("view.ellipsoids", self._toggle_ellipsoids)
        r.bind("view.bonds", lambda on: self.set_style(show_bonds=on))
        r.bind(
            "view.ortho",
            lambda on: self.set_projection("orthographic" if on else "perspective"),
        )
        for i, name in enumerate("abc"):
            r.bind(f"view.along_{name}", lambda i=i: self.view_along(i))
        r.bind("edit.undo", self.undo)
        r.bind("edit.redo", self.redo)
        r.bind("edit.delete", self.delete_selected)
        r.bind("select.expression", self.select_expression_dialog)
        r.bind("select.layer", self.select_layer_dialog)
        r.bind("select.hide", self.hide_selected)
        r.bind("select.show_all", self.show_all)
        r.bind("build.add_atom", self.add_atom_dialog)
        r.bind("build.transform", self.transform_dialog)
        r.bind("select.all", self.select_all)
        r.bind("select.invert", self.invert_selection)
        r.bind("select.clear", self.clear_selection)
        r.bind("select.same_element", self.select_same_element)
        r.bind("build.supercell", self.supercell_dialog)
        r.bind("build.replace", self.replace_selected)
        r.bind("build.wrap", lambda: self.apply_step(Wrap()))
        r.bind("analyze.info", self.atom_info)
        r.bind("analyze.coordination", self.show_coordination)
        r.bind("analyze.polyhedra", self.show_polyhedra_metrics)
        r.bind("analyze.bond_valence", self.show_bond_valence)
        r.bind("elec.alignment", self.show_alignment)
        r.bind("elec.wavefunction", self.show_wavefunction)
        r.bind("view.bond_rules", self.bond_rules_dialog)
        r.bind("view.color_property", self.color_dialog)
        r.bind("view.dark_canvas", self.set_dark_canvas)
        r.bind("render.showcase", self.set_showcase)
        r.bind("render.showcase_now", self.showcase_now)
        r.bind("view.theme", self.set_dark_theme)
        r.bind("view.tool_labels", self.tool_labels_dialog)
        r.bind("help.palette", self.show_palette)
        r.bind("help.restore_defaults", lambda: self.restore_defaults())
        r.bind("help.about", self.about)
        r.bind("file.recent", self.recent_files_menu)
        r.bind("surface.surface_energy", self.show_surface_energy)
        r.bind("surface.boundary_energy", self.show_boundary_energy)
        r.bind("surface.near_surface", self.near_surface_dialog)
        r.bind("surface.cleavage", self.show_cleavage)
        r.bind("surface.boundary_search", self.show_boundary_search)
        r.bind("elec.thermal", self.show_thermal)
        r.bind("surface.segregation", self.show_segregation)
        r.bind("surface.stacking_fault", self.show_stacking_faults)
        r.bind("surface.step_paths", self.show_step_paths)
        r.bind("elec.soft_modes", self.show_soft_modes)
        r.bind("elec.tc", self.show_tc)
        r.bind("surface.constant_potential", self.show_constant_potential)
        r.bind("surface.double_layer", self.show_double_layer)
        r.bind("surface.potentiostat", lambda: self.show_potentiostat())
        r.bind("dyn.ml_set", lambda: self.show_ml_potentials("set"))
        r.bind("dyn.ml_files", lambda: self.show_ml_potentials("files"))
        r.bind("dyn.ml_errors", lambda: self.show_ml_potentials("errors"))
        r.bind("dyn.ml_new", lambda: self.show_ml_potentials("new"))
        r.bind("dyn.learn", lambda: self.show_learning())
        r.bind("surface.adsorption_energy", self.show_adsorption_energy)
        r.bind("surface.phase_diagram", self.show_surface_phases)
        r.bind("surface.hydrogen_electrode", self.show_hydrogen_electrode)
        r.bind("surface.pourbaix", self.show_surface_pourbaix)
        r.bind("surface.volcano", self.show_volcano)
        r.bind("analyze.pdf", self.show_pair_distribution)
        r.bind("analyze.exafs", self.show_exafs)
        r.bind("analyze.infrared", self.show_infrared)
        r.bind("elec.berry", self.show_berry)
        r.bind("elec.spin_texture", self.show_spin_texture)
        r.bind("surface.stepped", lambda: self.stepped_dialog("family"))
        r.bind("surface.kinked", lambda: self.stepped_dialog("kinked"))
        r.bind("surface.reconstruct", self.reconstruct_dialog)
        r.bind("analyze.pores", lambda: self.show_pores("sizes"))
        r.bind("analyze.pore_volume", lambda: self.show_pores("access"))
        r.bind("analyze.channels", lambda: self.show_pores("channels"))
        r.bind("analyze.sro", self.show_short_range_order)
        r.bind("analyze.similarity", self.show_similarity)
        r.bind("analyze.angular_order", self.show_angular_order)
        r.bind("file.export_python", self.code_dialog)
        r.bind("view.slice", self.cut_dialog)
        r.bind("build.resolve_disorder", self.resolve_disorder)
        r.bind("elec.convert_grid", self.convert_grid)
        r.bind("view.along_uvw", lambda: self.view_direction_dialog(plane=False))
        r.bind("view.normal_hkl", lambda: self.view_direction_dialog(plane=True))
        r.bind("render.recipe", self.recipe_dialog)
        r.bind("render.composer", self.composer_dialog)
        r.bind("render.batch", self.batch_render_dialog)
        r.bind("render.outline", self.set_line_art)
        r.bind("render.dof", lambda: self.pathtrace_dialog("blur"))
        r.bind("render.live", self.set_live_render)
        for cid, name in (("build.strain", "StrainDialog"), ("build.clean", "CleanDialog"),
                          ("build.stress", "StressDialog"), ("build.crack", "CrackDialog"),
                          ("build.stacking_fault", "StackingFaultDialog"),
                          ("build.bicrystal", "BicrystalDialog"),
                          ("build.cell", "CellDialog"),
                          ("build.center", "CenterDialog"),
                          ("build.core_shell", "CoreShellDialog"),
                          ("analyze.setting", "SettingDialog"),
                          ("build.orient", "OrientDialog"), ("build.merge", "MergeDialog"),
                          ("build.rattle", "RattleDialog"),
                          ("build.fill", "FillDialog"),
                          ("build.constrain", "ConstraintDialog")):  # fmt: skip
            r.bind(cid, lambda _n=name: self.structure_dialog(_n))
        r.bind("view.properties", self.show_properties)
        r.bind("analyze.measure", self.set_measure_mode)
        for cid in ("analyze.symmetry", "build.primitive", "analyze.symmetrize"):
            r.bind(cid, self.show_symmetry)
        r.bind("surface.sites", self.show_adsorption_panel)
        r.bind("view.boundary", lambda on: self.set_style(boundary=on))
        r.bind("view.complete", lambda on: self.set_style(complete_bonds=on))
        r.bind("view.repeat", self.repeat_dialog)
        r.bind("view.range", self.range_dialog)
        r.bind("view.vectors", self.vectors_dialog)
        r.bind("elec.spin_spiral", self.spin_spiral_dialog)
        r.bind("dyn.displacement", self.displacement_dialog)
        r.bind("surface.polarity", self.polarity_dialog)
        r.bind("help.guide", lambda: self.show_guide())
        r.bind("help.feedback", self.feedback_dialog)
        r.bind("view.polyhedra", lambda on: self.set_style(show_polyhedra=on))
        r.bind("view.labels", lambda on: self.set_style(show_labels=on))
        r.bind("view.axes", lambda on: self.set_style(show_axes=on))
        r.bind("view.planes", lambda: self.display_options("Lattice Planes"))
        r.bind("view.display_options", self.display_options)
        r.bind("build.nanoparticle", self.nanoparticle_dialog)
        r.bind("build.spacegroup", self.spacegroup_dialog)
        r.bind("build.molecule", self.molecule_dialog)
        r.bind("build.sketch", self.sketch_dialog)
        r.bind("build.moire", self.moire_dialog)
        for cid, kind in (("build.nanotube", "tube"), ("build.ribbon", "ribbon"),
                          ("build.nanowire", "wire")):  # fmt: skip
            r.bind(cid, lambda kind=kind: self.lowdim_dialog(kind))
        r.bind("build.passivate", self.passivate_structure)
        r.bind("file.batch_convert", self.batch_convert_dialog)
        r.bind("build.defect", self.defect_dialog)
        r.bind("build.interstitial", self.show_interstitial_panel)
        r.bind("analyze.compare", self.show_compare)
        r.bind("surface.identify", self.show_coverage)
        for _name in ("single", "two", "four"):
            r.bind(f"view.viewports.{_name}",
                   lambda on, which=_name: self.set_layout(which) if on else None)  # fmt: skip
        r.bind("analyze.structure_id", self.structure_id_window)
        r.bind("analyze.cna", lambda: self.structure_id_window("cna"))
        r.bind("analyze.voronoi", lambda: self.structure_id_window("voronoi_volume"))
        r.bind("analyze.centrosymmetry", lambda: self.structure_id_window("centrosymmetry"))
        r.bind("help.crash_reporting", self._set_crash_reporting)
        r.bind("file.import_db", self.database_window)
        r.bind("view.snapshots", self.snapshot_dialog)
        r.bind("export.html", self.export_web_page)
        r.bind("analyze.overlay", self.compare_overlay)
        r.bind("elec.quick_relax", self.relax_dialog)
        r.bind("elec.job_script", self.job_script_dialog)
        r.bind("dyn.run_md", self.md_dialog)
        r.bind("dyn.clusters", self.show_clusters)
        r.bind("dyn.recoil", self.recoil_dialog)
        r.bind("analyze.set_geometry", self.geometry_dialog)
        r.bind("surface.rectangular", self.rectangular_surface)
        r.bind("dyn.cascade", self.show_cascade)
        r.bind("dyn.cascade_inputs", self.cascade_inputs_dialog)
        r.bind("dyn.lammps_inputs", self.lammps_inputs_dialog)
        r.bind("dyn.vdos", self.show_vdos)
        r.bind("dyn.structure_factor", self.show_structure_factor)
        r.bind("analyze.rings", self.show_rings)
        r.bind("analyze.surface_mesh", self.show_surface_mesh)
        r.bind("analyze.grains", self.show_grains)
        r.bind("elec.anisotropy", self.show_anisotropy)
        r.bind("surface.reaction", self.show_reaction_diagram)
        r.bind("surface.ga", self.show_genetic)
        r.bind("surface.adlayer_search", self.show_adlayer_search)
        r.bind("elec.exchange", self.show_exchange)
        r.bind("analyze.leed", self.show_leed)
        r.bind("elec.elastic_surface", self.show_elastic_surface)
        r.bind("elec.bands3d", self.show_band_surfaces)
        r.bind("elec.cohp", self.show_cohp)
        r.bind("elec.phase", self.show_phase_diagram)
        r.bind("analyze.dislocations", self.show_dislocations)
        r.bind("elec.phonons", self.show_phonons)
        r.bind("elec.fermi", self.show_fermi_surface)
        r.bind("elec.unfold", self.show_unfolding)
        r.bind("build.dislocation", self.dislocation_dialog)
        r.bind("analyze.symmetry_elements", self.show_symmetry_elements)
        r.bind("dyn.atomic_strain", self.show_atomic_strain)
        r.bind("elec.vibrations", self.vibrations_dialog)
        r.bind("elec.bader", self.bader_window)
        r.bind("elec.parchg", self.wavefunction_grid_window)
        r.bind("elec.piezo", self.piezo_window)
        r.bind("elec.defect_energy", self.defect_energy_window)
        r.bind("build.sqs", self.sqs_dialog)
        r.bind("build.orderings", self.enumerate_dialog)
        r.bind("surface.coverage", self.adlayer_dialog)
        r.bind("surface.enumerate", self.unique_adlayer_dialog)
        r.bind("surface.ordering", self.ordering_dialog)
        r.bind("dyn.play", self.play)
        r.bind("dyn.rdf", self.show_rdf)
        r.bind("dyn.salt", self.show_salt)
        r.bind("dyn.hydrogen", self.show_hydrogen)
        r.bind("dyn.msd", self.show_msd)
        r.bind("dyn.bond_dist", self.show_distributions)
        r.bind("dyn.movie", self.movie_dialog)
        r.bind("build.bulk", self.bulk_dialog)
        r.bind("surface.standard", self.surface_dialog)
        r.bind("surface.cleave", self.cleave_dialog)
        r.bind("build.grain_boundary", self.boundary_dialog)
        r.bind("build.interface", self.interface_dialog)
        r.bind("build.tidy_cell", self.cell_dialog)
        r.bind("analyze.xrd", self.show_diffraction)
        r.bind("analyze.saed", lambda: self.show_diffraction(1))
        r.bind("analyze.stm", self.show_stm)
        r.bind("export.3d", self.model_export_dialog)
        r.bind("elec.other_codes", self.code_export_dialog)
        r.bind("dyn.plots", self.show_plots)
        r.bind("dyn.runlog", lambda: self.show_plots(3))
        r.bind("dyn.trails", self.toggle_trails)
        r.bind("dyn.process", self.process_trajectory_dialog)
        r.bind("elec.optical", self.show_optical)
        r.bind("elec.neb", self.path_dialog)
        for cid in ("surface.wulff", "build.nanocrystal", "build.polycrystal"):
            r.bind(cid, self.wulff_dialog)
        r.bind("surface.dband", lambda: self.show_optical(1))
        r.bind("build.roll", self.roll_dialog)
        r.bind("build.twist", self.twist_dialog)
        r.bind("dyn.velocities", self.velocities_dialog)
        r.bind("build.vdw_stack", self.stack_dialog)
        r.bind("surface.vacuum", self.vacuum_dialog)
        r.bind("surface.fix_layers", self.fix_layers_dialog)
        r.bind("build.fix", self.fix_selected)
        r.bind("file.export_structure", self.export_structure_dialog)
        r.bind("surface.place", self.show_adsorption_panel)
        r.bind("render.pathtrace", self.pathtrace_dialog)
        r.bind("elec.charge", self.show_iso_panel)
        r.bind("elec.bands", lambda: self.show_electronic("bands"))
        r.bind("elec.dos", lambda: self.show_electronic("dos"))
        r.bind("elec.gap", lambda: self.show_electronic())
        r.bind("elec.bz", self.show_brillouin)
        r.bind("elec.effective_mass", self.show_masses)
        r.bind("elec.vasp_inputs", self.show_vasp_inputs)
        r.bind("elec.qe_inputs", lambda: self.show_qe_inputs())
        r.bind("elec.slices", self.show_slices)
        r.bind("elec.magnetism", self.show_magnetism)
        r.bind("elec.work_function", self.show_potential)
        r.bind("elec.difference", self.show_difference)
        r.bind("elec.eos", self.show_eos)
        r.bind("elec.elastic", self.show_elastic)
        r.bind("surface.free_energy", self.show_thermo)
        r.bind("elec.kpoints", lambda: self.show_vasp_inputs("kpoints"))
        r.bind("elec.magmom", lambda: self.show_vasp_inputs("magnetism"))
        r.bind("render.ao", self.occlusion_dialog)
        r.bind("view.console", self.toggle_console)
        r.bind("view.pipeline", self.toggle_pipeline)
        r.bind("view.scene", self.toggle_scene)
        r.bind("help.plugins", self.plugins_dialog)
        r.bind("help.addons", self.addons_dialog)
        r.bind("help.tutorials", self.gallery_dialog)
        r.bind("help.updates", self.updates_dialog)
        r.bind("view.language", self.language_dialog)
        r.bind("view.legend", lambda on: self.set_style(show_legend=on))
        r.bind("view.scale_bar", lambda on: self.set_style(show_scale_bar=on))
        r.bind("view.background", self.background_dialog)
        r.bind("render.materials", self.materials_dialog)
        r.bind("render.lighting", lambda: self.materials_dialog("lighting"))
        r.bind("export.cite", self.cite_dialog)
        self._record_citations(r)

    #: Which command means which reference, for "Cite what I used" (O08).
    CITED: ClassVar[dict[str, tuple[str, ...]]] = {
        "analyze.coordination": ("coordination",), "view.polyhedra": ("polyhedra",),
        "analyze.polyhedra": ("polyhedra", "coordination"),
        "analyze.bond_valence": ("bond_valence",),
        "elec.alignment": ("alignment", "volumetric"),
        "elec.wavefunction": ("wavefunction", "bands"),
        "analyze.symmetry": ("symmetry",), "analyze.symmetrize": ("symmetry",),
        "build.spacegroup": ("space_group",), "build.nanoparticle": ("nanoparticle",),
        "elec.eos": ("eos", "plots"), "elec.elastic": ("elastic", "plots"),
        "surface.free_energy": ("thermo", "plots"), "elec.bader": ("bader",),
        "elec.bands": ("bands", "kpath", "plots"), "elec.dos": ("dos", "plots"),
        "elec.bz": ("kpath",), "elec.kpoints": ("vasp_inputs", "kpath"),
        "elec.vasp_inputs": ("vasp_inputs",), "elec.magmom": ("vasp_inputs",),
        "elec.qe_inputs": ("qe_inputs",),
        "elec.slices": ("volumetric", "plots"), "elec.difference": ("volumetric",),
        "elec.work_function": ("volumetric", "plots"), "elec.charge": ("volumetric",),
        "elec.effective_mass": ("bands", "plots"), "render.pathtrace": ("pathtrace",),
        "render.materials": ("pathtrace",), "render.lighting": ("pathtrace",),
        "surface.sites": ("nanoparticle",), "surface.place": ("nanoparticle",),
        "dyn.rdf": ("plots",), "dyn.msd": ("plots",),
    }  # fmt: skip

    def _record_citations(self, r) -> None:
        """Note which references a command brings in when the user runs it (O08)."""

        def wrap(handler, features):
            def run(*args, **kwargs):
                self.note_use(*features)
                return handler(*args, **kwargs)

            return run

        for command_id, features in self.CITED.items():
            try:
                cmd = r[command_id]
            except KeyError:
                continue
            if cmd.handler is not None:
                cmd.handler = wrap(cmd.handler, features)

    def note_use(self, *features: str) -> None:
        """Remember that this tab used something worth citing (O08)."""
        if self._session is not None:
            self._session.used.update(features)

    def citations(self):
        """What this tab should cite: its steps, the features used and its data (O08)."""
        from lumacryst.support import citations as cite

        steps = list(self.document.state.steps) if self.document is not None else []
        used = set(self._session.used) if self._session is not None else set()
        data = self.data
        if data is not None:
            if data.volumetric is not None:
                used.add("volumetric")
            if getattr(data, "electronic", None) is not None:
                used.add("bands")
            if self.style_.show_polyhedra:
                used.add("polyhedra")
        metadata = data.metadata if data is not None else {}
        return cite.collect(steps, used, metadata)

    def cite_dialog(self):
        """BibTeX and a draft Methods paragraph for this session (O08)."""
        from lumacryst.gui.cite_dialog import CiteDialog

        if self.data is None:
            QMessageBox.information(self, "Cite What I Used", "Open a structure first.")
            return None
        dlg = CiteDialog(self)
        exec_modal(dlg)
        return dlg

    def _build_command_actions(self) -> None:
        self.actions: dict[str, QAction] = {}
        exclusive: dict[str, QActionGroup] = {}
        for cmd in self.registry:
            a = QAction(iconset.icon(cmd.icon), tr(cmd.title), self)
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
        ctx = context_for(self.data, n_selected=len(self.selection))
        availability = self.registry.availability(ctx)
        self._label_fix_action()  # so the ribbon says Fix or Unfix, like the menu
        self._group_layout_actions()  # once, as soon as the actions exist
        doc = self.document
        view_undo, view_redo = self._view_step(self._view_undo), self._view_step(self._view_redo)
        if availability["edit.undo"][0] and not (view_undo or (doc and doc.can_undo)):
            availability["edit.undo"] = (False, "Nothing to undo.")
        if availability["edit.redo"][0] and not (view_redo or (doc and doc.can_redo)):
            availability["edit.redo"] = (False, "Nothing to redo.")
        for cid, (ok, reason) in availability.items():
            cmd = self.registry[cid]
            a = self.actions[cid]
            a.setEnabled(ok)
            c = theme.colours()
            shortcut = (
                f" <span style='color:{c.muted}'>({cmd.shortcut})</span>" if cmd.shortcut else ""
            )
            tip = f"<b>{tr(cmd.title).replace('&&', '&amp;')}</b>{shortcut}<br>{tr(cmd.tooltip)}"
            if not ok:
                tip += f"<br><i style='color:{c.error}'>{tr(reason)}</i>"
            elif cmd.planned:
                tip += f"<br><i style='color:{c.muted}'>Coming soon (feature {cmd.planned})</i>"
            if cid == "edit.undo" and ok:
                tip += f"<br>{self._view_undo[-1][3] if view_undo else doc.undo_label}"
            if cid == "edit.redo" and ok:
                tip += f"<br>{self._view_redo[-1][3] if view_redo else doc.redo_label}"
            a.setToolTip(tip)
            a.setStatusTip(tr(reason) if reason else tr(cmd.tooltip))
        self._sync_checks()

    def _sync_checks(self) -> None:
        if not hasattr(self, "actions"):
            return
        if "view.smooth_camera" in self.actions:
            from lumacryst.gui import camera_glide

            action = self.actions["view.smooth_camera"]
            action.blockSignals(True)
            action.setChecked(camera_glide.enabled())
            action.blockSignals(False)
        if "render.showcase" in self.actions:
            from lumacryst.gui.showcase import Showcase

            action = self.actions["render.showcase"]
            action.blockSignals(True)
            action.setChecked(Showcase.enabled())
            action.blockSignals(False)
        st = self.style_
        for mode in STYLES:
            self.actions[f"view.style.{mode}"].setChecked(st.mode == mode)
        self.actions["view.cell"].setChecked(st.show_cell)
        self.actions["view.legend"].setChecked(st.show_legend)
        self.actions["view.scale_bar"].setChecked(st.show_scale_bar)
        from lumacryst.visual.build import is_dark as dark_background

        self.actions["view.dark_canvas"].setChecked(dark_background(st.background))
        self.actions["render.outline"].setChecked(st.render_mode == "line-art")
        if "view.theme" in self.actions:
            self.actions["view.theme"].setChecked(theme.is_dark())
        self.actions["view.bonds"].setChecked(st.show_bonds)
        self.actions["view.ortho"].setChecked(self.active_projection() == "orthographic")
        self.actions["view.boundary"].setChecked(st.boundary)
        complete = st.complete_bonds
        if complete is None:
            complete = context_for(self.data).kind not in ("bulk", "none")
        self.actions["view.complete"].setChecked(complete)
        self.actions["view.polyhedra"].setChecked(st.show_polyhedra)
        self.actions["view.labels"].setChecked(st.show_labels)
        self.actions["view.axes"].setChecked(st.show_axes)
        if self.display_dialog is not None and self.display_dialog.isVisible():
            self.display_dialog.sync()

    # ------------------------------------------------------------------ UI setup
    def _plain_action(self, text, slot, shortcut=None) -> QAction:
        a = QAction(text, self)
        if shortcut:
            a.setShortcut(QKeySequence(shortcut))
            self.addAction(a)  # the shortcut must work with the menu bar hidden
        a.triggered.connect(slot)
        return a

    def _build_menus(self) -> None:
        A = self.actions
        mb = self.menuBar()
        m = mb.addMenu("&File")
        m.addActions(
            [
                A["file.open"],
                A["file.close"],
                A["file.save"],
                A["file.save_as"],
                A["file.export_structure"],
                A["file.export_python"],
                A["file.export_image"],
                A["file.copy_image"],
                A["render.pathtrace"],
            ]
        )
        self.recent_menu = m.addMenu("Open &Recent")  # filled on every open (A08)
        self._fill_recent_menu()
        m.addSeparator()
        m.addAction(self._plain_action("Next Tab", lambda: self.next_tab(1),
                                       QKeySequence("Ctrl+Tab")))  # fmt: skip
        m.addAction(self._plain_action("Previous Tab", lambda: self.next_tab(-1),
                                       QKeySequence("Ctrl+Shift+Tab")))  # fmt: skip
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
        h.addAction(A["help.guide"])
        h.addAction(A["help.tutorials"])
        h.addAction(A["help.welcome"])
        h.addSeparator()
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


class SupercellDialog(QDialog):
    """Builder dialog for B03: choose repeats, see the resulting atom count."""

    def __init__(self, n_atoms: int, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Supercell")
        self.n_atoms = n_atoms
        self.spins = []
        form = QFormLayout(self)
        for axis in "abc":
            sp = QSpinBox()
            sp.setRange(1, 50)
            sp.setValue(2 if axis != "c" else 1)
            sp.valueChanged.connect(self._update)
            form.addRow(f"Repeat along {axis}", sp)
            self.spins.append(sp)
        self.preview = QLabel()
        form.addRow("", self.preview)
        bb = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        form.addRow(bb)
        self._update()

    def repeat(self) -> tuple[int, int, int]:
        return tuple(sp.value() for sp in self.spins)

    def _update(self) -> None:
        a, b, c = self.repeat()
        self.preview.setText(f"{self.n_atoms} atoms → {self.n_atoms * a * b * c} atoms")


def snapshot_widget(window: MainWindow) -> np.ndarray:
    """Grab the window as an RGBA array (used for screenshots and tests)."""
    from PySide6.QtGui import QImage

    img = window.grab().toImage().convertToFormat(QImage.Format.Format_RGBA8888)
    ptr = img.constBits()
    return np.array(ptr, dtype=np.uint8).reshape(img.height(), img.width(), 4).copy()


#: Settings key: show the menu bar (off by default, except on macOS).
MENU_BAR_SETTING = "window/menu_bar"


#: The window's size when it opens, in logical pixels (1200 × 820 until 21 Dec; the
#: owner asked for a little more), and never more than this share of the screen.
#: Every ribbon tab must fit this width (tests/test_gui.py), so it is also the room
#: the ribbon has: Build is 1217 px on Windows with Stacking Fault (25 Dec).
OPENING_SIZE = (1290, 890)
OPENING_SHARE = 0.92


def opening_size() -> tuple[int, int]:
    """OPENING_SIZE, shrunk to fit the screen's free area (a laptop's task bar)."""
    width, height = OPENING_SIZE
    screen = QGuiApplication.primaryScreen()
    if screen is not None:
        free = screen.availableGeometry()
        width = min(width, int(free.width() * OPENING_SHARE))
        height = min(height, int(free.height() * OPENING_SHARE))
    return max(width, 800), max(height, 560)


def _started(job) -> float | None:
    """When a background job began (time.monotonic()), if it was noted."""
    value = getattr(job, "started_at", None)
    return float(value) if isinstance(value, (int, float)) else None


class _JobRecord:
    """A running background calculation and the tab it belongs to."""

    def __init__(self, job, session, state, total: int):
        self.job, self.session, self.state, self.total = job, session, state, total
        self.step, self.force = 0, None
        self.positions, self.cell = None, None


def _copy_camera(camera):
    """A camera in the same state, for another pane."""
    import pygfx as gfx

    made = gfx.PerspectiveCamera()
    made.set_state(camera.get_state())
    return made


def _refit_keeping_direction(camera, spec) -> None:
    """Frame the scene again from the direction the camera is looking in now."""
    import numpy as _np

    world = _np.asarray(camera.world.matrix, float)
    forward, up = -world[:3, 2], world[:3, 1]
    if _np.linalg.norm(forward) < 1e-9 or _np.linalg.norm(up) < 1e-9:
        fit_camera(camera, spec)
        return
    fit_camera(camera, replace(spec, view_dir=tuple(forward / _np.linalg.norm(forward)),
                               up=tuple(up / _np.linalg.norm(up))))  # fmt: skip


def _detach_cameras(controller) -> None:
    for existing in list(getattr(controller, "cameras", []) or []):
        with contextlib.suppress(Exception):  # one already detached is no problem
            controller.remove_camera(existing)


def _slab_position(structure) -> str:
    """Whether the slab sits at the bottom of its cell now, so the dialog starts there."""
    import numpy as _np

    atoms = structure.to_ase()
    normal = _np.cross(atoms.cell[0], atoms.cell[1])
    length = float(_np.linalg.norm(normal))
    if length < 1e-9 or len(atoms) == 0:
        return "centre"
    heights = atoms.positions @ (normal / length)
    span = abs(float(atoms.cell[2] @ (normal / length)))
    below, above = float(heights.min()), span - float(heights.max())
    return "bottom" if below < 0.3 and above > 2.0 else "centre"
