"""The embedded Python console (O01): the whole of ASE and pymatgen, on the open structure.

This is how LumaCryst keeps its promise that every capability of its backbone libraries
is reachable. The GUI covers the common workflows; the console covers the rest, on the
structure that is on screen, with the result drawn as soon as the command returns.

The kernel runs **in this process**, so ``atoms`` is the real object the app holds and
there is no copying across a socket. The price is that a long command blocks the
window, which is the usual trade for an in-process console and is said plainly in the
banner.

What the console binds:

``atoms``
    The current frame as :class:`ase.Atoms`. Rebinding it or changing it in place is an
    edit: when the command returns, the change is applied as a pipeline step, so it
    appears in the undo history, is replayed on every frame of a trajectory and is
    written out by the Python export (O03) like any other edit.
``data``
    The whole :class:`~lumacryst.core.data.DataCollection` — bonds, grid, bands.
``app``, ``scene``, ``pipeline``
    Facades over the window, the view and the pipeline (see the classes below).
    They are deliberately small: everything else is reachable through ``app.window``.

The kernel is not started until the panel is first shown, so a session that never
opens the console pays nothing for it.
"""

from __future__ import annotations

import logging
import textwrap

import numpy as np
from PySide6.QtWidgets import QDockWidget, QLabel, QVBoxLayout, QWidget

log = logging.getLogger(__name__)

#: What a fresh console prints.
BANNER = """\
LumaCryst console — the current structure is `atoms` (ase.Atoms).

  atoms.positions[0] += [0.1, 0, 0]   an edit: undoable, like any other
  scene.show(ase.build.bulk("Pt"))    put something else in the view
  app.structure, data, pipeline.steps what the app is holding
  app.help()                          the rest

The kernel shares this process, so a slow command holds up the window.
"""


def available() -> tuple[bool, str]:
    """Whether a console can be started here, and why not if it cannot."""
    try:
        import qtconsole  # noqa: F401
        from qtconsole.inprocess import QtInProcessKernelManager  # noqa: F401
        from qtconsole.rich_jupyter_widget import RichJupyterWidget  # noqa: F401
    except Exception as error:  # pragma: no cover - depends on the install
        return False, (
            "The console needs qtconsole and ipykernel, which are part of the GUI "
            f"install: pip install 'lumacryst[gui]' ({error})."
        )
    return True, ""


def fingerprint(atoms) -> tuple | None:
    """A cheap summary of an ``Atoms``, to notice that a command changed it.

    Identity is not enough: a command may change the object in place, and comparing
    whole arrays on every prompt would cost more than it saves on a large structure.
    Hashing the bytes of the three arrays that define a structure is the middle road.
    """
    if atoms is None:
        return None
    try:
        return (
            len(atoms),
            hash(np.ascontiguousarray(atoms.positions, dtype=np.float64).tobytes()),
            hash(np.ascontiguousarray(atoms.numbers, dtype=np.int64).tobytes()),
            hash(np.ascontiguousarray(np.asarray(atoms.cell), dtype=np.float64).tobytes()),
            tuple(bool(p) for p in atoms.pbc),
        )
    except Exception:  # pragma: no cover - not an Atoms at all
        return None


class ConsoleApp:
    """What ``app`` is in the console: the window, with the useful parts named."""

    def __init__(self, window):
        self.window = window

    # ------------------------------------------------------------------ the data
    @property
    def document(self):
        """The current tab's :class:`~lumacryst.pipeline.document.Document`."""
        return self.window.document

    @property
    def data(self):
        return self.window.data

    @property
    def structure(self):
        """The current :class:`~lumacryst.core.data.Structure` (ours, not ASE's)."""
        return None if self.window.data is None else self.window.data.structure

    @property
    def atoms(self):
        """The current frame as :class:`ase.Atoms` (a copy)."""
        s = self.structure
        return None if s is None else s.to_ase()

    @property
    def selection(self) -> set[int]:
        return set(self.window.selection)

    def select(self, indices) -> None:
        """Select these atoms (0-based), as clicking them would."""
        self.window.set_selection({int(i) for i in indices})

    @property
    def frame(self) -> int:
        return 0 if self.document is None else self.document.frame

    def set_frame(self, frame: int) -> None:
        self.window.set_frame(int(frame))

    # ------------------------------------------------------------------ editing
    def apply(self, step):
        """Apply a pipeline step, exactly as a dialog would: undoable."""
        return self.window.apply_step(step)

    def set_atoms(self, atoms, label: str = "Console edit"):
        """Replace the structure with ``atoms`` as an undoable step."""
        from lumacryst.pipeline.steps import SetStructure

        return self.apply(SetStructure.of(atoms, label))

    def undo(self) -> None:
        self.window.undo()

    def redo(self) -> None:
        self.window.redo()

    # ------------------------------------------------------------------ files
    def open(self, path) -> bool:
        """Open a file in a new tab."""
        return self.window.open_file(path)

    def run(self, command: str, **kwargs):
        """Run any tool by its command id, e.g. ``app.run("analyze.symmetry")``."""
        action = self.window.actions.get(command)
        if action is None:
            raise KeyError(f"no such tool: {command!r} (app.tools() lists them)")
        return action.trigger(**kwargs) if kwargs else action.trigger()

    def tools(self) -> list[str]:
        """Every command id, for :meth:`run`."""
        return sorted(self.window.actions)

    def help(self) -> None:
        print(textwrap.dedent("""\
            app      .structure .atoms .data .document .selection .frame
                     .apply(step) .set_atoms(atoms) .undo() .redo()
                     .open(path) .run("view.cell") .tools() .window
            scene    .show(obj) .style .set_style(**fields) .camera .refresh()
            pipeline .steps .source .apply(step) .undo() .redo() .to_json()
            atoms    the current frame; change it and the change is applied
            data     the DataCollection: .structure .bonds .volumetric .electronic
            """))  # fmt: skip


class ConsoleScene:
    """What ``scene`` is in the console: the view."""

    def __init__(self, window):
        self.window = window

    @property
    def style(self):
        return self.window.style_

    def set_style(self, **fields):
        """Change display settings, as the View tools do (``mode="wireframe"``, ...)."""
        self.window.set_style(**fields)
        return self.style

    @property
    def camera(self) -> dict:
        return self.window.camera_state()

    def refresh(self, reset_camera: bool = False) -> None:
        self.window.refresh(reset_camera=reset_camera)

    def show(self, obj, label: str = "Console structure"):
        """Put a structure in the view: ``ase.Atoms``, a pymatgen structure, a
        ``DataCollection``, or a path to a file.

        With a tab open this is an undoable edit of it; with none it opens a tab.
        """
        from pathlib import Path

        from lumacryst.core.data import DataCollection, Structure

        if isinstance(obj, str | Path):
            return self.window.open_file(obj)
        if isinstance(obj, DataCollection):
            atoms = None if obj.structure is None else obj.structure.to_ase()
        elif isinstance(obj, Structure):
            atoms = obj.to_ase()
        elif hasattr(obj, "get_positions"):  # ase.Atoms
            atoms = obj
        elif hasattr(obj, "lattice") and hasattr(obj, "species"):  # pymatgen
            atoms = Structure.from_pymatgen(obj).to_ase()
        else:
            raise TypeError(f"cannot show a {type(obj).__name__}")
        if atoms is None:
            raise ValueError("there is no structure in that")
        if self.window.document is None:
            from lumacryst.pipeline.document import Document

            document = Document.from_data(DataCollection(structure=Structure.from_ase(atoms)))
            self.window.activate(document, label)
            return self.window.data
        from lumacryst.pipeline.steps import SetStructure

        return self.window.apply_step(SetStructure.of(atoms, label))


class ConsolePipeline:
    """What ``pipeline`` is in the console: the steps behind the current tab."""

    def __init__(self, window):
        self.window = window

    def _document(self):
        document = self.window.document
        if document is None:
            raise RuntimeError("no structure is open")
        return document

    @property
    def steps(self) -> list:
        return list(self._document().state.steps)

    @property
    def source(self):
        return self._document().state.source

    def apply(self, step):
        return self.window.apply_step(step)

    def undo(self) -> None:
        self.window.undo()

    def redo(self) -> None:
        self.window.redo()

    def to_json(self) -> str:
        return self._document().state.to_json()

    def describe(self) -> list[str]:
        """One line per step, as the history shows them."""
        return [step.describe() for step in self.steps]

    def __repr__(self) -> str:  # pragma: no cover - console convenience
        try:
            lines = self.describe()
        except RuntimeError:
            return "<pipeline: nothing open>"
        inside = "\n".join(f"  {k + 1}. {text}" for k, text in enumerate(lines))
        return f"<pipeline: {self.source.describe()}>" + (f"\n{inside}" if inside else "")


class ConsolePanel(QDockWidget):
    """Dock holding an in-process Jupyter console bound to the window (O01)."""

    def __init__(self, window):
        super().__init__("Python Console", window)
        self.setObjectName("console")
        self.window = window
        self._kernel_manager = None
        self._kernel_client = None
        self._widget = None
        self._pushed: tuple | None = None
        self._applying = False

        usable, why = available()
        if not usable:
            holder = QWidget(self)
            layout = QVBoxLayout(holder)
            note = QLabel(why, holder)
            note.setWordWrap(True)
            layout.addWidget(note)
            self.setWidget(holder)
            return
        self.setWidget(self._build())

    # ------------------------------------------------------------------ the kernel
    def _build(self):
        from qtconsole.inprocess import QtInProcessKernelManager
        from qtconsole.rich_jupyter_widget import RichJupyterWidget

        self._kernel_manager = QtInProcessKernelManager()
        self._kernel_manager.start_kernel(show_banner=False)
        self._kernel_client = self._kernel_manager.client()
        self._kernel_client.start_channels()

        widget = RichJupyterWidget(parent=self)
        widget.kernel_manager = self._kernel_manager
        widget.kernel_client = self._kernel_client
        widget.banner = BANNER
        widget.set_default_style("linux" if self._dark() else "lightbg")
        self._widget = widget

        shell = self._kernel_manager.kernel.shell
        shell.events.register("post_execute", self._after_command)
        self.push()
        return widget

    def _dark(self) -> bool:
        try:
            from lumacryst.gui import theme

            return bool(theme.is_dark())
        except Exception:  # pragma: no cover - theme not available
            return False

    @property
    def shell(self):
        """The IPython shell, or None when the console could not start."""
        manager = self._kernel_manager
        return None if manager is None else manager.kernel.shell

    # ------------------------------------------------------------------ the binding
    def namespace(self) -> dict:
        """What the console starts with, refreshed on every push."""
        import ase
        import ase.build

        import lumacryst
        from lumacryst.pipeline import steps as step_types

        window = self.window
        atoms = (
            None
            if window.data is None or window.data.structure is None
            else (window.data.structure.to_ase())
        )
        return {
            "app": ConsoleApp(window),
            "scene": ConsoleScene(window),
            "pipeline": ConsolePipeline(window),
            "atoms": atoms,
            "data": window.data,
            "steps": step_types,
            "np": np,
            "ase": ase,
            "lumacryst": lumacryst,
        }

    def push(self) -> None:
        """Rebind the console's names to what the window holds now.

        Called when the console opens and after every change the app makes, so the
        console and the window never disagree about what is open.
        """
        shell = self.shell
        if shell is None or self._applying:
            return
        bound = self.namespace()
        shell.push(bound)
        self._pushed = fingerprint(bound["atoms"])

    def _after_command(self) -> None:
        """A command has run: if it changed ``atoms``, make that an undoable edit."""
        shell = self.shell
        if shell is None:
            return
        atoms = shell.user_ns.get("atoms")
        if atoms is None or not hasattr(atoms, "get_positions"):
            self.push()  # the name was replaced by something that is not a structure
            return
        now = fingerprint(atoms)
        if now == self._pushed:
            return
        self._applying = True
        try:
            if not self.window.apply_step(_edit_step(atoms), quiet=True):
                why = getattr(self.window, "last_step_error", None) or "no structure is open"
                print(f"The change to `atoms` was not applied: {why}")
        except Exception as error:  # a refused edit is the user's to see, not a crash
            print(f"The change to `atoms` was not applied: {error}")
        finally:
            self._applying = False
        self.push()

    # ------------------------------------------------------------------ teardown
    def shut_down(self) -> None:
        """Stop the kernel. Safe to call twice, and when it never started."""
        import contextlib

        if self._widget is not None:
            with contextlib.suppress(Exception):
                self._widget.kernel_client = None
        if self._kernel_client is not None:
            with contextlib.suppress(Exception):
                self._kernel_client.stop_channels()
            self._kernel_client = None
        if self._kernel_manager is not None:
            with contextlib.suppress(Exception):
                self._kernel_manager.shutdown_kernel()
            self._kernel_manager = None

    def closeEvent(self, event):
        self.hide()
        event.ignore()  # closing the dock hides it; the kernel keeps its state


def _edit_step(atoms):
    from lumacryst.pipeline.steps import SetStructure

    return SetStructure.of(atoms, "Console edit")
