"""Stable public API for scripts and plugins (O04), with its own version.

Everything a plugin should need is re-exported here, and this is the only module a
plugin ought to import from. The rest of the package is ours to rearrange — the
pipeline, the visual layer and the renderers have all moved more than once — and a
plugin that reaches into them will break when they move again. What is named here
will not change without the major version changing with it.

The version is **not** the application's version. It says what this surface offers:

* the **major** goes up when something here changes meaning or disappears, which
  stops older plugins from loading rather than letting them misbehave;
* the **minor** goes up when something is added, so a plugin can ask for ``"1.2"``
  and be told plainly that it needs a newer LumaCryst.

A plugin declares what it needs::

    from lumacryst.api import PluginInfo

    def register(api):
        api.add_step(MyStep)                      # a pipeline step
        api.add_reader(".myfmt", read_my_format)  # a format we did not know
        api.add_colour_scheme("solarized", table) # (110, 3) RGB, 0-1

    LUMACRYST_PLUGIN = PluginInfo(name="My tools", version="1.0", api="1",
                                  register=register)

The object handed to ``register`` is :class:`Extensions`. Each of its ``add_*``
methods goes to the same registry the app itself uses, so a plugin's step is saved in
projects, replayed on every frame and written out by the Python export exactly like a
built-in one — there is no second-class path for plugin content.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

log = logging.getLogger(__name__)

#: Version of *this surface*, not of the application. See the module docstring.
API_VERSION = "1.1"

# What a plugin builds with. These are re-exports on purpose: a plugin importing
# `lumacryst.api` gets a promise, where one importing `lumacryst.pipeline.steps`
# gets whatever that module happens to look like today.
from lumacryst.commands.registry import Command  # noqa: E402  (since 1.1)
from lumacryst.core.data import (  # noqa: E402
    Bonds,
    DataCollection,
    Structure,
    VolumetricGrid,
)
from lumacryst.core.plugins import EXTENSION_POINTS, PluginInfo  # noqa: E402
from lumacryst.pipeline.steps import Step, StepError  # noqa: E402

__all__ = [
    "API_VERSION",
    "EXTENSION_POINTS",
    "Bonds",
    "Command",
    "DataCollection",
    "Extensions",
    "PluginInfo",
    "Step",
    "StepError",
    "Structure",
    "VolumetricGrid",
    "compatible",
]


def compatible(wanted: str) -> bool:
    """Whether this API can serve a plugin that asks for version ``wanted``."""
    from lumacryst.core.plugins import _check_api

    return not _check_api(wanted)


class Extensions:
    """What a plugin is handed: one method per thing it can add.

    Every method records what was added on the plugin, so the manager can show it and
    the diagnostics report can name it. A name that is already taken is refused with
    a clear error rather than silently replacing something of the app's: a plugin
    that shadows the CIF reader would be very hard to debug from a bug report.
    """

    def __init__(self, plugin) -> None:
        self._plugin = plugin

    # ------------------------------------------------------------------ recording
    def _note(self, point: str, name: str) -> None:
        if point not in EXTENSION_POINTS:  # pragma: no cover - a typo in this file
            raise ValueError(f"{point!r} is not an extension point")
        self._plugin.added.setdefault(point, []).append(name)
        log.info("plugin %s adds %s %s", self._plugin.name, point, name)

    # ------------------------------------------------------------------ pipeline
    def add_step(self, step_class: type[Step]) -> type[Step]:
        """Add a pipeline step. It is saved, replayed and undone like any other."""
        from lumacryst.pipeline.steps import STEP_TYPES, register_step

        name = getattr(step_class, "type_name", "")
        if not name or name == "step":
            raise ValueError(f"{step_class.__name__} needs a type_name of its own")
        if name in STEP_TYPES:
            raise ValueError(f"a step called {name!r} is already registered")
        register_step(step_class)
        self._note("step", name)
        return step_class

    def add_builder(self, name: str, make: Callable[..., Any]) -> None:
        """Add a builder, so ``Document.build(name, **params)`` works with it.

        ``make(**params)`` returns ``ase.Atoms``, a ``Structure`` or a
        ``DataCollection``. The parameters are saved in the project, so they must be
        plain JSON values.
        """
        from lumacryst.pipeline.document import BUILDERS

        if name in BUILDERS:
            raise ValueError(f"a builder called {name!r} is already registered")
        BUILDERS[name] = make
        self._note("builder", name)

    # ------------------------------------------------------------------ files
    def add_reader(self, suffix: str, read: Callable[[Any], Any], format: str = "") -> None:
        """Read files with this suffix (".myfmt") with ``read(path)``.

        ``read`` returns ``ase.Atoms``, a ``Structure`` or a whole ``DataCollection``
        — a reader that brings a grid or bands with it returns the collection.
        """
        from lumacryst.io.readers import PLUGIN_READERS

        suffix = _suffix(suffix)
        if suffix in PLUGIN_READERS:
            raise ValueError(f"a reader for {suffix!r} is already registered")
        PLUGIN_READERS[suffix] = (read, format or suffix.lstrip("."))
        self._note("reader", suffix)

    def add_writer(self, suffix: str, write: Callable[[Any, Any], Any],
                   needs_cell: bool = False) -> None:  # fmt: skip
        """Write files with this suffix with ``write(data, path)``."""
        from lumacryst.io.writers import PLUGIN_WRITERS

        suffix = _suffix(suffix)
        if suffix in PLUGIN_WRITERS:
            raise ValueError(f"a writer for {suffix!r} is already registered")
        PLUGIN_WRITERS[suffix] = (write, bool(needs_cell))
        self._note("writer", suffix)

    def add_exporter(self, name: str, export: Callable[..., Any]) -> None:
        """Add a way of exporting the scene (a 3D format, a scene description)."""
        from lumacryst.render.export import PLUGIN_EXPORTERS

        if name in PLUGIN_EXPORTERS:
            raise ValueError(f"an exporter called {name!r} is already registered")
        PLUGIN_EXPORTERS[name] = export
        self._note("exporter", name)

    # ------------------------------------------------------------------ looks
    def add_colour_scheme(self, name: str, table) -> None:
        """Add an element colour scheme: an (N, 3) array of RGB values from 0 to 1."""
        import numpy as np

        from lumacryst.visual.elements import COLOR_SCHEMES

        if name in COLOR_SCHEMES:
            raise ValueError(f"a colour scheme called {name!r} is already registered")
        colours = np.asarray(table, dtype=np.float32)
        if colours.ndim != 2 or colours.shape[1] != 3:
            raise ValueError("a colour scheme is an (N, 3) array of RGB values")
        if colours.min() < 0 or colours.max() > 1:
            raise ValueError("colour values run from 0 to 1")
        COLOR_SCHEMES[name] = colours
        self._note("colour_scheme", name)

    # ------------------------------------------------------------------ the window
    def add_command(self, command, handler: Callable[..., Any] | None = None) -> None:
        """Add a tool to the ribbon and the command palette.

        ``command`` is a :class:`Command` (``Command(id, title, tab, group, icon,
        shortcut, tooltip)``; exported here since API 1.1). The handler
        is called with the main window. Nothing here imports Qt, so a plugin that
        only adds a step or a reader works headless.
        """
        from lumacryst.commands.registry import PLUGIN_COMMANDS

        PLUGIN_COMMANDS.append((command, handler))
        self._note("command", command.id)

    def add_panel(self, name: str, make: Callable[[Any], Any]) -> None:
        """Add a dock panel. ``make(window)`` returns a ``QDockWidget``."""
        from lumacryst.commands.registry import PLUGIN_PANELS

        if name in PLUGIN_PANELS:
            raise ValueError(f"a panel called {name!r} is already registered")
        PLUGIN_PANELS[name] = make
        self._note("panel", name)

    def add_render_backend(self, name: str, render: Callable[..., Any]) -> None:
        """Add a renderer that takes a ``RenderScene`` and returns an image."""
        from lumacryst.render import PLUGIN_BACKENDS

        if name in PLUGIN_BACKENDS:
            raise ValueError(f"a render backend called {name!r} is already registered")
        PLUGIN_BACKENDS[name] = render
        self._note("render_backend", name)


def _suffix(value: str) -> str:
    text = str(value).lower()
    if not text:
        raise ValueError("a suffix is needed")
    return text if text.startswith(".") else f".{text}"
