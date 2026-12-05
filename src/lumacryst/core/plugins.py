"""Finding, loading and managing plugins (O04).

A plugin is an ordinary Python module that adds something to LumaCryst: a reader for
a format we do not know, a builder, a pipeline step, an exporter, a colour scheme, a
panel. There are two places to put one:

* **installed packages** that declare an entry point in the group
  ``lumacryst.plugins`` — how a plugin from PyPI or conda arrives;
* **the user's plugin folder**, ``<config>/plugins``, where a single ``.py`` file or a
  folder with an ``__init__.py`` is enough. This is the one that matters for a group
  with a script they want everyone to have, and it needs no packaging at all.

A plugin says what it is by defining ``LUMACRYST_PLUGIN``::

    from lumacryst.api import PluginInfo, register_step, Step

    def register(api):
        api.add_step(MyStep)
        api.add_reader(".myfmt", read_my_format)

    LUMACRYST_PLUGIN = PluginInfo(
        name="My tools", version="1.2", api="1", register=register,
    )

**Nothing here trusts a plugin.** A module that fails to import, declares nothing,
asks for an API version we do not provide, or raises while registering is recorded
with the reason and switched off; the app carries on. That is the whole point of
loading them through one place: a bad plugin must not be able to stop LumaCryst from
starting, and the user must be able to see why it did not load.

Plugins are *not* loaded automatically by the library. Something has to ask —
:func:`load_all`, which the GUI and the CLI call once at startup — so that importing
``lumacryst`` in a script never runs third-party code the author did not ask for.
"""

from __future__ import annotations

import importlib
import importlib.util
import logging
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

#: The entry-point group an installed plugin declares itself in.
ENTRY_POINT_GROUP = "lumacryst.plugins"
#: The attribute a plugin module must define.
DECLARATION = "LUMACRYST_PLUGIN"
#: Settings key holding the names of plugins the user switched off.
DISABLED_SETTING = "disabled_plugins"
#: What a plugin may add to. Each is a hook the app already had; a plugin reaches
#: them through :mod:`lumacryst.api` rather than by importing their modules, so the
#: list of what a plugin can do is written down in one place.
EXTENSION_POINTS = (
    "step",
    "reader",
    "writer",
    "builder",
    "command",
    "panel",
    "exporter",
    "colour_scheme",
    "render_backend",
)


@dataclass(frozen=True)
class PluginInfo:
    """What a plugin says about itself.

    ``api`` is the API version it needs, as a major version ("1") or a major.minor
    ("1.2") meaning "at least this minor, same major".
    """

    name: str
    version: str = "0"
    api: str = "1"
    register: Callable[[Any], None] | None = None
    description: str = ""
    author: str = ""
    url: str = ""


@dataclass
class Loaded:
    """A plugin the app knows about, loaded or not, and why."""

    info: PluginInfo | None
    source: str  # "entry point: name" or the path of the file
    module: Any = None
    enabled: bool = True
    #: Why it is not working; empty when it is.
    problem: str = ""
    #: What it added, by extension point.
    added: dict[str, list[str]] = field(default_factory=dict)

    @property
    def name(self) -> str:
        if self.info is not None:
            return self.info.name
        return Path(self.source).stem or self.source

    @property
    def version(self) -> str:
        return self.info.version if self.info else "?"

    @property
    def ok(self) -> bool:
        return self.enabled and not self.problem

    def describe(self) -> str:
        state = "loaded" if self.ok else (self.problem or "switched off")
        return f"{self.name} {self.version} — {state} ({self.source})"


#: Everything found so far, newest discovery last.
_PLUGINS: list[Loaded] = []


def plugin_dir() -> Path:
    """The user's plugin folder. It is not created until something is put in it."""
    import os

    from lumacryst.core.paths import config_dir

    root = os.environ.get("LUMACRYST_CONFIG_DIR")
    return (Path(root) if root else config_dir()) / "plugins"


def disabled() -> set[str]:
    """Names of plugins the user has switched off."""
    from lumacryst.core import settings

    values = settings.get(DISABLED_SETTING, []) or []
    return {str(v) for v in values if isinstance(v, str)}


def set_enabled(name: str, on: bool) -> None:
    """Switch a plugin on or off for the next start (loading cannot be undone)."""
    from lumacryst.core import settings

    off = disabled()
    if on:
        off.discard(name)
    else:
        off.add(name)
    settings.set(DISABLED_SETTING, sorted(off))
    for plugin in _PLUGINS:
        if plugin.name == name:
            plugin.enabled = on


def loaded() -> list[Loaded]:
    """Every plugin found, in the order they were found."""
    return list(_PLUGINS)


def problems() -> list[Loaded]:
    """The ones that did not load, for the status bar and the diagnostics report."""
    return [p for p in _PLUGINS if p.problem]


# --------------------------------------------------------------------- discovery
def find_entry_points() -> list[tuple[str, Any]]:
    """(name, entry point) for every installed package that declares one."""
    from importlib.metadata import entry_points

    try:
        found = entry_points(group=ENTRY_POINT_GROUP)
    except Exception as error:  # pragma: no cover - a broken metadata tree
        log.warning("could not read entry points: %s", error)
        return []
    return [(ep.name, ep) for ep in found]


def find_files(folder: Path | None = None) -> list[Path]:
    """Plugin files and folders in the user's plugin folder, in a stable order."""
    folder = plugin_dir() if folder is None else Path(folder)
    if not folder.is_dir():
        return []
    found = []
    for path in sorted(folder.iterdir()):
        if path.name.startswith(("_", ".")):
            continue
        if path.suffix == ".py" or (path.is_dir() and (path / "__init__.py").is_file()):
            found.append(path)
    return found


def _import_file(path: Path):
    """Import a module from a path, without putting its folder on ``sys.path``."""
    name = f"lumacryst_plugin_{path.stem}"
    target = path / "__init__.py" if path.is_dir() else path
    spec = importlib.util.spec_from_file_location(name, target)
    if spec is None or spec.loader is None:
        raise ImportError(f"{path} is not importable")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # so dataclasses and pickling inside it work
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


# --------------------------------------------------------------------- loading
def _check_api(wanted: str) -> str:
    """Empty when this app provides the API a plugin asks for, else why not."""
    from lumacryst.api import API_VERSION

    try:
        parts = [int(p) for p in str(wanted).split(".")[:2]]
    except ValueError:
        return f"{wanted!r} is not an API version"
    ours = [int(p) for p in API_VERSION.split(".")[:2]]
    if parts[0] != ours[0]:
        return f"needs LumaCryst API {wanted}, this is {API_VERSION}"
    if len(parts) > 1 and parts[1] > ours[1]:
        return f"needs LumaCryst API {wanted}, this is {API_VERSION}"
    return ""


def _load_one(module, source: str) -> Loaded:
    """Register one already-imported module, catching whatever it does wrong."""
    info = getattr(module, DECLARATION, None)
    if info is None:
        return Loaded(None, source, module, problem=f"defines no {DECLARATION}")
    if not isinstance(info, PluginInfo):
        return Loaded(None, source, module, problem=f"{DECLARATION} is not a PluginInfo")
    plugin = Loaded(info, source, module)
    if info.name in disabled():
        plugin.enabled = False
        return plugin
    why = _check_api(info.api)
    if why:
        plugin.problem = why
        return plugin
    if info.register is None:
        return plugin  # a plugin may do its work at import time
    from lumacryst.api import Extensions

    api = Extensions(plugin)
    try:
        info.register(api)
    except Exception as error:
        plugin.problem = f"{type(error).__name__} while registering: {error}"
        log.warning("plugin %s failed to register: %s", info.name, error, exc_info=True)
    return plugin


def load_all(folder: Path | None = None, entry_points: bool = True) -> list[Loaded]:
    """Find and load every plugin. Safe to call twice: already-loaded ones are kept.

    Returns everything known afterwards, including the ones that did not load.
    """
    known = {p.source for p in _PLUGINS}
    if entry_points:
        for name, ep in find_entry_points():
            source = f"entry point: {name}"
            if source in known:
                continue
            try:
                module = ep.load()
            except Exception as error:
                _PLUGINS.append(Loaded(None, source, problem=f"{type(error).__name__}: {error}"))
                log.warning("plugin %s could not be imported: %s", name, error)
                continue
            _PLUGINS.append(_load_one(module, source))
    for path in find_files(folder):
        source = str(path)
        if source in known:
            continue
        try:
            module = _import_file(path)
        except BaseException as error:  # a plugin may raise anything at all
            _PLUGINS.append(Loaded(None, source, problem=f"{type(error).__name__}: {error}"))
            log.warning("plugin %s could not be imported: %s", path.name, error)
            continue
        _PLUGINS.append(_load_one(module, source))
    for plugin in _PLUGINS:
        log.info("plugin: %s", plugin.describe())
    return loaded()


def forget_all() -> None:
    """Drop the record of what was loaded. For the tests; does not undo registration."""
    _PLUGINS.clear()


def describe() -> str:
    """One line for the diagnostics report (Q03)."""
    if not _PLUGINS:
        return "no plugins"
    ok = sum(1 for p in _PLUGINS if p.ok)
    bad = [p for p in _PLUGINS if p.problem]
    text = f"{ok} loaded"
    if bad:
        text += "; not loaded: " + ", ".join(f"{p.name} ({p.problem})" for p in bad)
    return text
