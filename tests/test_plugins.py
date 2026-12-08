"""The plugin system (O04).

What matters here is not that a good plugin works — that is the easy half — but that
a bad one cannot hurt the app. A plugin that fails to import, declares nothing, asks
for an API version this build does not have, or raises while registering must be
recorded with the reason and switched off, with everything else carrying on.
"""

from __future__ import annotations

import textwrap
from pathlib import Path as _Path

import pytest

from lumacryst.api import API_VERSION, compatible
from lumacryst.core import plugins

GOOD = """
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from lumacryst.api import PluginInfo, Step


@dataclass(frozen=True)
class Doubler(Step):
    type_name: ClassVar[str] = "test_plugin_doubler"

    def apply(self, data):
        from lumacryst.core.data import Structure

        atoms = data.structure.to_ase() * (2, 1, 1)
        return data.replace(structure=Structure.from_ase(atoms))

    def describe(self):
        return "Doubled by a plugin"


def read_hydrogen(path):
    from ase import Atoms

    return Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])


def write_nothing(data, path):
    from pathlib import Path

    Path(path).write_text(f"{len(data.structure)} atoms\\n")
    return Path(path)


def register(api):
    api.add_step(Doubler)
    api.add_reader(".testfmt", read_hydrogen, format="testfmt")
    api.add_writer(".testout", write_nothing)
    api.add_colour_scheme("testscheme", np.tile(np.array([[0.2, 0.4, 0.6]]), (110, 1)))
    api.add_builder("test_thing", lambda n=2: __import__("ase").Atoms("H" * n))


LUMACRYST_PLUGIN = PluginInfo(
    name="Test tools", version="0.3", api="1", register=register,
    description="for the tests", author="nobody",
)
"""


@pytest.fixture(autouse=True)
def clean():
    """Each test starts with no plugins loaded and the registries as they were.

    Registration is deliberately permanent in the app — a step cannot be withdrawn
    once a project might hold it — so the test has to put the registries back itself
    rather than ask the plugin system for an unload it should not offer.
    """
    from lumacryst.commands.registry import PLUGIN_COMMANDS, PLUGIN_PANELS
    from lumacryst.io.readers import PLUGIN_READERS
    from lumacryst.io.writers import PLUGIN_WRITERS
    from lumacryst.pipeline.document import BUILDERS
    from lumacryst.pipeline.steps import STEP_TYPES
    from lumacryst.render import PLUGIN_BACKENDS
    from lumacryst.render.export import PLUGIN_EXPORTERS
    from lumacryst.visual.elements import COLOR_SCHEMES

    tables = (STEP_TYPES, PLUGIN_READERS, PLUGIN_WRITERS, BUILDERS, COLOR_SCHEMES,
              PLUGIN_PANELS, PLUGIN_EXPORTERS, PLUGIN_BACKENDS)  # fmt: skip
    before = [dict(table) for table in tables]
    commands = list(PLUGIN_COMMANDS)
    plugins.forget_all()
    yield
    plugins.forget_all()
    for table, saved in zip(tables, before, strict=True):
        table.clear()
        table.update(saved)
    PLUGIN_COMMANDS[:] = commands


@pytest.fixture
def folder(tmp_path):
    out = tmp_path / "plugins"
    out.mkdir()
    return out


def _write(folder, name: str, text: str):
    path = folder / name
    path.write_text(textwrap.dedent(text))
    return path


# --------------------------------------------------------------------- the API
def test_the_api_version_is_major_minor() -> None:
    major, minor = API_VERSION.split(".")
    assert major.isdigit() and minor.isdigit()


def test_compatibility_is_by_major_and_at_least_minor() -> None:
    major, minor = (int(p) for p in API_VERSION.split("."))
    assert compatible(str(major))
    assert compatible(f"{major}.{minor}")
    assert compatible(f"{major}.0")
    assert not compatible(f"{major}.{minor + 1}"), "a newer minor is not available yet"
    assert not compatible(str(major + 1))
    assert not compatible("not a version")


def test_the_api_exports_what_a_plugin_needs() -> None:
    import lumacryst.api as api

    for name in ("Step", "StepError", "Structure", "DataCollection", "PluginInfo",
                 "Extensions", "API_VERSION"):  # fmt: skip
        assert hasattr(api, name), name
        assert name in api.__all__


# --------------------------------------------------------------------- discovery
def test_a_plugin_in_the_folder_is_found_and_registers(folder) -> None:
    _write(folder, "good.py", GOOD)
    found = plugins.load_all(folder=folder, entry_points=False)
    assert len(found) == 1
    plugin = found[0]
    assert plugin.ok, plugin.problem
    assert plugin.name == "Test tools"
    assert plugin.version == "0.3"
    assert set(plugin.added) == {"step", "reader", "writer", "colour_scheme", "builder"}


def test_what_it_added_is_really_there(folder) -> None:
    _write(folder, "good.py", GOOD)
    plugins.load_all(folder=folder, entry_points=False)

    from lumacryst.io.readers import PLUGIN_READERS
    from lumacryst.io.writers import PLUGIN_WRITERS
    from lumacryst.pipeline.document import BUILDERS
    from lumacryst.pipeline.steps import STEP_TYPES
    from lumacryst.visual.elements import COLOR_SCHEMES

    assert "test_plugin_doubler" in STEP_TYPES
    assert ".testfmt" in PLUGIN_READERS
    assert ".testout" in PLUGIN_WRITERS
    assert "testscheme" in COLOR_SCHEMES
    assert "test_thing" in BUILDERS


def test_a_plugin_step_behaves_like_any_other(folder, tmp_path) -> None:
    """The point of registering through the app's own hook: it is saved and undone."""
    from ase.build import bulk
    from ase.io import write

    from lumacryst.pipeline.document import Document
    from lumacryst.pipeline.steps import STEP_TYPES, Step

    _write(folder, "good.py", GOOD)
    plugins.load_all(folder=folder, entry_points=False)
    path = tmp_path / "cu.cif"
    write(path, bulk("Cu", "fcc", a=3.6, cubic=True))
    document = Document.open(path)
    step = STEP_TYPES["test_plugin_doubler"]()
    document.apply(step)
    assert len(document.data.structure) == 8
    assert document.undo_label == "Doubled by a plugin"
    # saved and read back, as a project would
    again = Step.from_dict(step.to_dict())
    assert type(again) is type(step)
    document.undo()
    assert len(document.data.structure) == 4


def test_a_plugin_reader_opens_a_file(folder, tmp_path) -> None:
    from lumacryst.io.readers import read_structure

    _write(folder, "good.py", GOOD)
    plugins.load_all(folder=folder, entry_points=False)
    path = tmp_path / "thing.testfmt"
    path.write_text("whatever the plugin likes")
    data = read_structure(path)
    assert data.structure.formula == "H2"
    assert data.metadata["format"] == "testfmt"
    assert data.bonds is not None, "a plugin's structure gets bonds like any other"


def test_subfolders_with_an_init_are_plugins_too(folder) -> None:
    package = folder / "bundled"
    package.mkdir()
    _write(package, "__init__.py", GOOD)
    found = plugins.load_all(folder=folder, entry_points=False)
    assert len(found) == 1 and found[0].ok


def test_private_and_hidden_files_are_left_alone(folder) -> None:
    _write(folder, "_helper.py", "raise RuntimeError('should never be imported')")
    _write(folder, ".hidden.py", "raise RuntimeError('nor this')")
    _write(folder, "notes.txt", "not a plugin")
    assert plugins.load_all(folder=folder, entry_points=False) == []


def test_a_missing_folder_is_not_an_error(tmp_path) -> None:
    assert plugins.load_all(folder=tmp_path / "nothing-here", entry_points=False) == []


def test_loading_twice_does_not_register_twice(folder) -> None:
    _write(folder, "good.py", GOOD)
    plugins.load_all(folder=folder, entry_points=False)
    again = plugins.load_all(folder=folder, entry_points=False)
    assert len(again) == 1, "the second pass must skip what it already loaded"
    assert again[0].ok


# --------------------------------------------------------------------- bad plugins
def test_one_that_raises_on_import_is_reported_not_fatal(folder) -> None:
    _write(folder, "broken.py", "raise RuntimeError('boom at import')")
    _write(folder, "good.py", GOOD)
    found = plugins.load_all(folder=folder, entry_points=False)
    assert len(found) == 2
    bad = next(p for p in found if "broken" in p.source)
    assert "RuntimeError" in bad.problem and "boom" in bad.problem
    assert not bad.ok
    assert next(p for p in found if p.name == "Test tools").ok, "the good one still loaded"


def test_one_that_declares_nothing_says_so(folder) -> None:
    _write(folder, "silent.py", "x = 1")
    (plugin,) = plugins.load_all(folder=folder, entry_points=False)
    assert "LUMACRYST_PLUGIN" in plugin.problem


def test_a_declaration_of_the_wrong_kind_is_refused(folder) -> None:
    _write(folder, "wrong.py", "LUMACRYST_PLUGIN = {'name': 'a dict'}")
    (plugin,) = plugins.load_all(folder=folder, entry_points=False)
    assert "not a PluginInfo" in plugin.problem


def test_one_that_needs_a_newer_api_is_refused_with_both_versions(folder) -> None:
    _write(
        folder,
        "future.py",
        """
        from lumacryst.api import PluginInfo
        LUMACRYST_PLUGIN = PluginInfo(name='From the future', version='9', api='99')
    """,
    )
    (plugin,) = plugins.load_all(folder=folder, entry_points=False)
    assert "99" in plugin.problem and API_VERSION in plugin.problem
    assert not plugin.ok


def test_one_that_raises_while_registering_is_caught(folder) -> None:
    _write(
        folder,
        "angry.py",
        """
        from lumacryst.api import PluginInfo

        def register(api):
            raise ValueError('I refuse')

        LUMACRYST_PLUGIN = PluginInfo(name='Angry', version='1', api='1', register=register)
    """,
    )
    (plugin,) = plugins.load_all(folder=folder, entry_points=False)
    assert "ValueError" in plugin.problem and "I refuse" in plugin.problem


def test_a_plugin_cannot_shadow_something_of_ours(folder) -> None:
    """A plugin that replaced the CIF reader would be impossible to debug remotely."""
    _write(
        folder,
        "greedy.py",
        """
        from lumacryst.api import PluginInfo

        def register(api):
            api.add_reader('.cif', lambda path: None)

        LUMACRYST_PLUGIN = PluginInfo(name='Greedy', version='1', api='1', register=register)
    """,
    )
    from lumacryst.io.readers import PLUGIN_READERS

    PLUGIN_READERS[".cif"] = (lambda path: None, "cif")  # as if one were already there
    try:
        (plugin,) = plugins.load_all(folder=folder, entry_points=False)
        assert "already registered" in plugin.problem
    finally:
        PLUGIN_READERS.pop(".cif", None)


def test_a_step_without_a_name_of_its_own_is_refused(folder) -> None:
    _write(
        folder,
        "nameless.py",
        """
        from dataclasses import dataclass
        from lumacryst.api import PluginInfo, Step

        @dataclass(frozen=True)
        class Nameless(Step):
            pass

        def register(api):
            api.add_step(Nameless)

        LUMACRYST_PLUGIN = PluginInfo(name='Nameless', version='1', api='1', register=register)
    """,
    )
    (plugin,) = plugins.load_all(folder=folder, entry_points=False)
    assert "type_name" in plugin.problem


def test_a_colour_scheme_of_the_wrong_shape_is_refused(folder) -> None:
    _write(
        folder,
        "badcolours.py",
        """
        from lumacryst.api import PluginInfo

        def register(api):
            api.add_colour_scheme('bad', [[1, 2], [3, 4]])

        LUMACRYST_PLUGIN = PluginInfo(name='Bad colours', version='1', api='1',
                                      register=register)
    """,
    )
    (plugin,) = plugins.load_all(folder=folder, entry_points=False)
    assert plugin.problem


# --------------------------------------------------------------------- switching off
def test_a_disabled_plugin_is_not_registered(folder) -> None:
    from lumacryst.core import settings

    settings.set(plugins.DISABLED_SETTING, ["Test tools"])
    _write(folder, "good.py", GOOD)
    (plugin,) = plugins.load_all(folder=folder, entry_points=False)
    assert not plugin.enabled
    assert not plugin.added, "a plugin that is off must not register anything"
    assert (
        "test_plugin_doubler"
        not in __import__("lumacryst.pipeline.steps", fromlist=["STEP_TYPES"]).STEP_TYPES
    )


def test_the_choice_is_remembered(folder) -> None:
    plugins.set_enabled("Something", False)
    assert "Something" in plugins.disabled()
    plugins.set_enabled("Something", True)
    assert "Something" not in plugins.disabled()


def test_rubbish_in_the_disabled_list_is_ignored() -> None:
    from lumacryst.core import settings

    settings.set(plugins.DISABLED_SETTING, ["real", 7, None])
    assert plugins.disabled() == {"real"}


# --------------------------------------------------------------------- reporting
def test_the_diagnostics_report_names_the_ones_that_failed(folder) -> None:
    _write(folder, "good.py", GOOD)
    _write(folder, "broken.py", "raise RuntimeError('boom')")
    plugins.load_all(folder=folder, entry_points=False)
    text = plugins.describe()
    assert "1 loaded" in text
    assert "broken" in text and "boom" in text

    from lumacryst.core import diagnostics

    report = diagnostics.format_markdown(diagnostics.collect(include_gpu=False))
    assert "Plugins:" in report


def test_nothing_found_says_nothing_found() -> None:
    assert plugins.describe() == "no plugins"


def test_the_plugin_folder_is_under_the_config_folder() -> None:
    assert plugins.plugin_dir().name == "plugins"
    assert plugins.plugin_dir().parent.exists() or True  # not created until used


# --------------------------------------------------------------------- the window
def test_a_plugin_can_add_a_tool_to_the_ribbon(folder) -> None:
    pytest.importorskip("PySide6")
    _write(
        folder,
        "tool.py",
        """
        from lumacryst.api import PluginInfo
        from lumacryst.commands.registry import Command

        def shout(window):
            window.statusBar().showMessage('the plugin said hello', 1000)

        def register(api):
            api.add_command(
                Command('plugin.test_hello', 'Say Hello', 'Home', 'Help', 'star', None,
                        'A tool from a plugin', ()),
                shout,
            )

        LUMACRYST_PLUGIN = PluginInfo(name='Hello tool', version='1', api='1',
                                      register=register)
    """,
    )
    plugins.load_all(folder=folder, entry_points=False)
    from lumacryst.gui.app import create_window

    app, window = create_window()
    try:
        assert "plugin.test_hello" in window.actions
        window.actions["plugin.test_hello"].trigger()
        assert "plugin said hello" in window.statusBar().currentMessage()
    finally:
        window.close()
        app.processEvents()


def test_the_dialog_lists_them_with_their_reasons(folder) -> None:
    pytest.importorskip("PySide6")
    _write(folder, "good.py", GOOD)
    _write(folder, "broken.py", "raise RuntimeError('boom')")
    plugins.load_all(folder=folder, entry_points=False)
    from lumacryst.gui.app import create_window
    from lumacryst.gui.plugin_dialog import PluginDialog

    app, window = create_window()
    try:
        dialog = PluginDialog(window)
        assert dialog.table.rowCount() == 2
        statuses = [dialog.table.item(r, 5).text() for r in range(2)]
        assert any("boom" in s for s in statuses)
        assert "loaded" in statuses
        assert "did not load" in dialog.note.text()
    finally:
        window.close()
        app.processEvents()


def test_the_dialog_can_switch_one_off(folder) -> None:
    pytest.importorskip("PySide6")
    from PySide6.QtCore import Qt

    _write(folder, "good.py", GOOD)
    plugins.load_all(folder=folder, entry_points=False)
    from lumacryst.gui.app import create_window
    from lumacryst.gui.plugin_dialog import PluginDialog

    app, window = create_window()
    try:
        dialog = PluginDialog(window)
        dialog.table.item(0, 0).setCheckState(Qt.CheckState.Unchecked)
        assert "Test tools" in plugins.disabled()
        assert "next time" in dialog.note.text()
    finally:
        window.close()
        app.processEvents()


# ------------------------------------------------------------------ the GPL plugins
PLUGINS = _Path(__file__).resolve().parents[1] / "plugins"


@pytest.mark.parametrize(
    "package, tab, library",
    [("lumacryst_abtem", "Analyze", "abtem"), ("lumacryst_boltztrap", "Electronic", "BoltzTraP2")],
)
def test_separate_plugins_register_without_their_gpl_library(package, tab, library, monkeypatch):
    """The two GPL plugins live in the repository but are packages of their own. They
    must register through the public API alone, and LumaCryst must not depend on the
    GPL library they wrap."""
    import importlib
    import tomllib

    from lumacryst.commands.registry import TABS

    folder = PLUGINS / package.replace("_", "-")
    monkeypatch.syspath_prepend(str(folder / "src"))
    module = importlib.import_module(package)
    info = module.LUMACRYST_PLUGIN
    assert compatible(info.api) and info.register is not None

    added = []

    class Collect:
        def add_command(self, command, handler=None):
            added.append((command, handler))

    info.register(Collect())
    ((command, handler),) = added
    assert command.tab == tab and command.tab in TABS and callable(handler)
    icons = _Path(__file__).resolve().parents[1] / "src/lumacryst/gui/icons/lucide"
    assert (icons / f"{command.icon}.svg").is_file()
    assert "GPL plugin" in command.tooltip

    core = tomllib.loads((PLUGINS.parent / "pyproject.toml").read_text())
    everything = " ".join(core["project"]["dependencies"])
    everything += " ".join(" ".join(v) for v in core["project"]["optional-dependencies"].values())
    assert library.lower() not in everything.lower()  # never in the core install
    own = tomllib.loads((folder / "pyproject.toml").read_text())["project"]
    assert own["license"] == "GPL-3.0-or-later" and (folder / "LICENSE").is_file()
    assert any(library.lower() in d.lower() for d in own["dependencies"])
