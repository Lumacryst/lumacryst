"""The embedded Python console (O01).

The console is the app's promise that everything ASE and pymatgen can do is reachable,
so what these tests check is the binding: that the console sees what the window holds,
and that a change made there becomes an ordinary undoable edit rather than a mutation
nobody recorded.
"""

from __future__ import annotations

import pytest
from ase.build import bulk, molecule

pytest.importorskip("PySide6")
pytest.importorskip("qtconsole")

from lumacryst.gui import console_panel
from lumacryst.pipeline.steps import SetStructure, StepError


@pytest.fixture
def window():
    from lumacryst.gui.app import create_window

    app, win = create_window()
    win.confirm_discard = False
    yield win
    if win.console is not None:
        win.console.shut_down()
    win.close()
    app.processEvents()


@pytest.fixture
def opened(window, tmp_path):
    from ase.io import write

    path = tmp_path / "nacl.cif"
    write(path, bulk("NaCl", "rocksalt", a=5.64, cubic=True))
    assert window.open_file(path)
    return window


# ----------------------------------------------------------------- the step it uses
def test_a_structure_can_be_carried_by_a_step(tmp_path) -> None:
    """The console's edits ride on a step, so they undo and save like the rest."""
    from lumacryst.core.data import DataCollection, Structure

    atoms = bulk("Cu", "fcc", a=3.6, cubic=True)
    step = SetStructure.of(atoms, "Console edit")
    before = DataCollection(structure=Structure.from_ase(molecule("H2O")))
    after = step.apply(before)
    assert after.structure.formula == "Cu4"
    assert step.describe() == "Console edit"
    assert SetStructure.from_dict(step.to_dict()) == step  # projects and undo need this


def test_a_structure_too_large_to_record_is_refused() -> None:
    big = bulk("Cu", "fcc", a=3.6, cubic=True) * (40, 40, 40)
    assert len(big) > SetStructure.LIMIT
    with pytest.raises(StepError, match="too many"):
        SetStructure.of(big)


def test_the_step_writes_itself_out_as_python() -> None:
    lines = SetStructure.of(molecule("H2O")).python()
    assert lines and any("Atoms(" in line for line in lines)


# ----------------------------------------------------------------- the fingerprint
def test_a_change_is_noticed_and_an_unchanged_structure_is_not() -> None:
    atoms = bulk("Si", "diamond", a=5.43)
    before = console_panel.fingerprint(atoms)
    assert console_panel.fingerprint(atoms.copy()) == before, "a copy is the same structure"
    atoms.positions[0] += [0.01, 0, 0]
    assert console_panel.fingerprint(atoms) != before
    assert console_panel.fingerprint(None) is None
    assert console_panel.fingerprint("not atoms") is None


def test_a_new_cell_or_element_is_noticed() -> None:
    atoms = bulk("Si", "diamond", a=5.43)
    plain = console_panel.fingerprint(atoms)
    wider = atoms.copy()
    wider.set_cell(atoms.cell * 1.01, scale_atoms=False)
    assert console_panel.fingerprint(wider) != plain
    other = atoms.copy()
    other.symbols = ["Ge"] * len(other)
    assert console_panel.fingerprint(other) != plain


# ----------------------------------------------------------------- the live console
def test_the_console_binds_what_the_window_holds(opened) -> None:
    opened.toggle_console(True)
    shell = opened.console.shell
    assert shell is not None, console_panel.available()[1]
    for name in ("app", "scene", "pipeline", "atoms", "data", "np", "ase", "steps"):
        assert name in shell.user_ns, name
    assert shell.user_ns["atoms"].get_chemical_formula() == "Cl4Na4"
    assert shell.user_ns["app"].structure is opened.data.structure


def test_changing_atoms_becomes_an_undoable_edit(opened) -> None:
    opened.toggle_console(True)
    shell = opened.console.shell
    shell.run_cell("atoms.positions[0] += [0.3, 0.0, 0.0]")
    assert [s.describe() for s in opened.document.state.steps] == ["Console edit"]
    assert float(opened.data.structure.positions[0][0]) == pytest.approx(0.3)
    opened.undo()
    assert float(opened.data.structure.positions[0][0]) == pytest.approx(0.0)
    assert not opened.document.state.steps


def test_rebinding_atoms_also_counts(opened) -> None:
    opened.toggle_console(True)
    opened.console.shell.run_cell("atoms = ase.build.bulk('Pt', 'fcc', a=3.92, cubic=True)")
    assert opened.data.structure.formula == "Pt4"


def test_a_command_that_changes_nothing_adds_no_step(opened) -> None:
    opened.toggle_console(True)
    shell = opened.console.shell
    shell.run_cell("lengths = atoms.get_all_distances()")
    shell.run_cell("print(atoms.get_chemical_formula())")
    assert not opened.document.state.steps, "reading the structure is not an edit"


def test_scene_show_puts_a_structure_in_the_view(opened) -> None:
    opened.toggle_console(True)
    opened.console.shell.run_cell("scene.show(ase.build.bulk('Au', 'fcc', a=4.08))")
    assert opened.data.structure.formula == "Au"
    assert [s.describe() for s in opened.document.state.steps] == ["Console structure"]


def test_scene_show_accepts_a_pymatgen_structure(opened) -> None:
    opened.toggle_console(True)
    opened.console.shell.run_cell(
        "from pymatgen.core import Lattice, Structure as PS\n"
        "scene.show(PS(Lattice.cubic(4.0), ['Na', 'Cl'], [[0, 0, 0], [0.5, 0.5, 0.5]]))"
    )
    assert opened.data.structure.formula in ("ClNa", "NaCl")


def test_scene_show_refuses_what_it_cannot_draw(opened) -> None:
    opened.toggle_console(True)
    scene = console_panel.ConsoleScene(opened)
    with pytest.raises(TypeError):
        scene.show(42)


def test_the_style_can_be_changed_from_the_console(opened) -> None:
    opened.toggle_console(True)
    opened.console.shell.run_cell("scene.set_style(mode='wireframe')")
    assert opened.style_.mode == "wireframe"


def test_the_console_follows_a_new_tab(opened, tmp_path) -> None:
    from ase.io import write

    opened.toggle_console(True)
    other = tmp_path / "si.cif"
    write(other, bulk("Si", "diamond", a=5.43))
    opened.open_file(other)
    assert opened.console.shell.user_ns["atoms"].get_chemical_formula() == "Si2"


def test_an_edit_in_the_gui_reaches_the_console(opened) -> None:
    from lumacryst.pipeline.steps import Supercell

    opened.toggle_console(True)
    opened.apply_step(Supercell((2, 1, 1)))
    assert len(opened.console.shell.user_ns["atoms"]) == 16


def test_the_pipeline_facade_lists_the_steps(opened) -> None:
    from lumacryst.pipeline.steps import Supercell

    opened.toggle_console(True)
    opened.apply_step(Supercell((2, 1, 1)))
    pipeline = opened.console.shell.user_ns["pipeline"]
    assert pipeline.describe() == ["Supercell 2×1×1"]
    assert "supercell" in pipeline.to_json()


def test_app_can_run_any_tool_by_id(opened) -> None:
    opened.toggle_console(True)
    app_facade = opened.console.shell.user_ns["app"]
    assert "view.cell" in app_facade.tools()
    with pytest.raises(KeyError):
        app_facade.run("no.such.tool")


def test_a_refused_edit_is_reported_without_a_dialog(opened, monkeypatch) -> None:
    """A step the pipeline refuses must answer in the console, not open a message box."""
    from PySide6.QtWidgets import QMessageBox

    shown = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: shown.append(a))
    opened.toggle_console(True)
    opened.console.shell.run_cell("atoms.symbols = ['X'] * len(atoms)")
    assert not shown, "the console must not interrupt with a dialog"
    assert not opened.document.state.steps


def test_the_toggle_shows_and_hides(opened) -> None:
    opened.toggle_console(True)
    assert not opened.console.isHidden()
    opened.toggle_console(False)
    assert opened.console.isHidden()
    opened.toggle_console()  # no argument: flip it
    assert not opened.console.isHidden()


def test_the_console_survives_being_shut_down_twice(opened) -> None:
    opened.toggle_console(True)
    opened.console.shut_down()
    opened.console.shut_down()
    assert opened.console.shell is None
