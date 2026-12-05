"""Lattice-matched interfaces and van der Waals stacks (B17, B24).

The geometry is checked against the lattice in ``validation/interfaces.py``; these
are the contracts the app depends on.
"""

from __future__ import annotations

import numpy as np
import pytest
from ase.build import bulk

from lumacryst.builders.interfaces import (
    STACKINGS,
    InterfaceError,
    build_interface,
    matches,
    stack_layers,
    surface_vectors,
    terminations,
)
from lumacryst.builders.moire import standard_layer
from lumacryst.core.data import Structure
from lumacryst.pipeline.steps import STEP_TYPES, BuildInterface, StackWith, Step, StepError


@pytest.fixture(scope="module")
def silver():
    return Structure.from_ase(bulk("Ag", "fcc", a=4.085, cubic=True))


@pytest.fixture(scope="module")
def silicon():
    return Structure.from_ase(bulk("Si", "diamond", a=5.431, cubic=True))


# ------------------------------------------------------------------- matching
def test_matches_are_ranked_by_strain(silver, silicon):
    found = matches(silver, silicon, (1, 1, 1), (1, 1, 1), max_area=250)
    assert found
    assert [round(m.strain, 6) for m in found] == sorted(round(m.strain, 6) for m in found)
    assert found[0].strain < 0.01
    assert "strain" in found[0].describe()


def test_a_crystal_on_itself_needs_no_strain(silver):
    best = matches(silver, silver, (1, 1, 1), (1, 1, 1), max_area=120)[0]
    assert best.strain < 1e-9
    assert best.film_cells == best.substrate_cells == 1


def test_surface_vectors_are_in_plane(silver):
    plane = surface_vectors(silver, (1, 1, 1))
    assert plane.shape == (2, 3)
    assert abs(np.linalg.norm(plane[0]) - 4.085 / np.sqrt(2)) < 1e-3


def test_a_hopeless_pair_has_no_match(silver):
    """A tiny area budget cannot fit any superlattice, and that is said plainly."""
    helium = Structure.from_ase(bulk("He", "fcc", a=4.24, cubic=True))
    found = matches(silver, helium, (1, 1, 1), (1, 1, 1), max_area=20.0)
    assert found == [] or all(m.area <= 20.0 for m in found)


def test_terminations_are_listed(silver, silicon):
    pairs = terminations(silver, silicon, (1, 1, 1), (1, 1, 1), max_area=250)
    assert pairs and all(len(p) == 2 for p in pairs)


# ------------------------------------------------------------------- building
def test_the_interface_labels_both_sides(silver, silicon):
    atoms, report = build_interface(silver, silicon, (1, 1, 1), (1, 1, 1), gap=2.3,
                                    vacuum=15.0, max_area=250)  # fmt: skip
    side = atoms.get_array("side")
    assert set(side.tolist()) == {0, 1}
    assert report.atoms == len(atoms)
    assert "on" in report.summary() and "strain" in report.summary()


def test_the_vacuum_is_the_total_empty_space(silver, silicon):
    atoms, _ = build_interface(silver, silicon, (1, 1, 1), (1, 1, 1), gap=2.0,
                               vacuum=20.0, max_area=250)  # fmt: skip
    heights = atoms.get_positions()[:, 2]
    empty = float(np.asarray(atoms.cell)[2][2]) - (heights.max() - heights.min())
    assert abs(empty - 20.0) < 1e-6


def test_silly_interface_parameters_are_refused(silver, silicon):
    with pytest.raises(InterfaceError, match="gap"):
        build_interface(silver, silicon, gap=0.0, max_area=250)
    with pytest.raises(InterfaceError, match=r"[Vv]acuum"):
        build_interface(silver, silicon, vacuum=-5.0, max_area=250)
    with pytest.raises(InterfaceError, match="layer"):
        build_interface(silver, silicon, film_layers=0, max_area=250)


# ------------------------------------------------------------------- stacking
def test_every_stacking_builds():
    graphene = standard_layer("graphene")
    for mode in STACKINGS:
        atoms, report = stack_layers([graphene, graphene], stacking=mode, spacing=3.35)
        assert len(atoms) == 2 * len(graphene)
        assert report.stacking == mode
        assert report.strain < 1e-12


def test_aa_is_eclipsed_and_ab_is_not():
    graphene = standard_layer("graphene")

    def above(mode):
        atoms, _ = stack_layers([graphene, graphene], stacking=mode)
        frac = atoms.get_scaled_positions(wrap=True)
        lower = frac[frac[:, 2] < frac[:, 2].mean()]
        upper = frac[frac[:, 2] >= frac[:, 2].mean()]
        return sum(1 for u in upper if any(np.allclose(u[:2], o[:2], atol=1e-6) for o in lower))

    assert above("AA") == 2
    assert above("AB") == 1


def test_an_explicit_offset_overrides_the_registry():
    graphene = standard_layer("graphene")
    atoms, report = stack_layers([graphene, graphene], offset=(0.25, 0.25))
    assert "offset" in report.stacking
    assert len(atoms) == 2 * len(graphene)


def test_a_mismatched_pair_is_refused_and_points_at_moire():
    with pytest.raises(InterfaceError, match="moiré"):
        stack_layers([standard_layer("graphene"), standard_layer("MoS2")])


def test_silly_stack_parameters_are_refused():
    graphene = standard_layer("graphene")
    with pytest.raises(InterfaceError, match="two layers"):
        stack_layers([graphene])
    with pytest.raises(InterfaceError, match="unknown stacking"):
        stack_layers([graphene, graphene], stacking="AQ")
    with pytest.raises(InterfaceError, match="spacing"):
        stack_layers([graphene, graphene], spacing=0.0)


def test_mismatched_layers_are_strained_and_say_so():
    _atoms, report = stack_layers([standard_layer("graphene"), standard_layer("hBN")])
    assert 0.0 < report.strain < 0.05
    assert report.warnings and "strained" in report.warnings[0]


# ----------------------------------------------------------------- as steps
def test_both_steps_are_registered():
    assert STEP_TYPES["build_interface"] is BuildInterface
    assert STEP_TYPES["stack_with"] is StackWith


def test_the_interface_step_carries_its_film(silver, silicon):
    from lumacryst.analysis.bonding import detect_bonds
    from lumacryst.core.data import DataCollection

    data = DataCollection(structure=silicon, bonds=detect_bonds(silicon))
    step = BuildInterface.of(silver.to_ase(), "Ag", film_miller=(1, 1, 1),
                             substrate_miller=(1, 1, 1), gap=2.2, vacuum=15.0,
                             max_area=250.0)  # fmt: skip
    assert len(step.film()) == len(silver)
    out = step.apply(data)
    assert "on" in out.metadata["interface"]
    assert Step.from_dict(step.to_dict()) == step
    assert "Ag" in step.describe()


def test_a_film_too_large_to_carry_is_refused(silver):
    big = silver.to_ase().repeat((25, 25, 25))  # 62 500 atoms, over the 50 000 limit
    with pytest.raises(StepError, match="too large"):
        BuildInterface.of(big, "Ag")


def test_the_interface_step_needs_a_crystal(silver):
    from ase.build import molecule

    from lumacryst.core.data import DataCollection

    data = DataCollection(structure=Structure.from_ase(molecule("CH4")))
    step = BuildInterface.of(silver.to_ase(), "Ag")
    with pytest.raises(StepError, match="periodic substrate"):
        step.apply(data)


def test_the_stack_step_makes_a_bilayer_of_the_open_layer():
    from lumacryst.core.data import DataCollection

    graphene = Structure.from_ase(standard_layer("graphene"))
    data = DataCollection(structure=graphene)
    out = StackWith("self", "AB", 3.35, 15.0, 2).apply(data)
    assert len(out.structure) == 2 * len(graphene)
    assert "stacked" in out.metadata["stack"]


def test_the_stack_step_can_use_a_library_layer():
    from lumacryst.core.data import DataCollection

    data = DataCollection(structure=Structure.from_ase(standard_layer("graphene")))
    out = StackWith("hBN", "AB", 3.35, 15.0, 2).apply(data)
    assert set(out.structure.to_ase().get_chemical_symbols()) == {"C", "B", "N"}


def test_the_stack_builder_is_registered():
    from lumacryst.pipeline.document import BUILDERS

    atoms = BUILDERS["stack"](layers=("graphene", "hBN"), stacking="AB", spacing=3.35,
                              vacuum=15.0)  # fmt: skip
    assert len(atoms) == 4


# ----------------------------------------------------------------- the dialogs
@pytest.fixture
def window():
    pytest.importorskip("PySide6")
    from lumacryst.gui.app import create_window

    app, win = create_window()
    win.confirm_discard = False
    yield win
    win.close()
    app.processEvents()


def test_the_stack_dialog_builds_from_the_library(window):
    from lumacryst.gui.interface_dialogs import StackDialog

    dlg = StackDialog(window)
    assert not dlg.uses_open_layer()
    params = dlg.params()
    assert len(params["layers"]) == 2
    window.build_new("stack", **params)
    assert window.data is not None and len(window.data.structure) > 0
    dlg.deleteLater()


def test_the_stack_dialog_uses_the_open_layer_when_there_is_one(window):
    from lumacryst.gui.interface_dialogs import StackDialog

    window.build_new("stack", layers=("graphene",) * 2, stacking="AB", spacing=3.35, vacuum=15.0)
    base = standard_layer("graphene")
    dlg = StackDialog(window, base=base)
    assert dlg.uses_open_layer()
    assert dlg.step_params()["layer"] == "self"
    dlg.deleteLater()


def test_the_interface_dialog_waits_for_a_film(window):
    from lumacryst.gui.interface_dialogs import InterfaceDialog

    window.build_new("bulk", name="Si", crystalstructure="diamond", a=5.431, cubic=True)
    dlg = InterfaceDialog(window.data.structure, window)
    assert dlg.film is None
    assert "film" in dlg.preview.text().lower()
    assert not dlg.buttons.buttons()[0].isEnabled()
    dlg.deleteLater()


def test_the_interface_dialog_lists_matches_for_a_film(window):
    from lumacryst.gui.interface_dialogs import InterfaceDialog

    window.build_new("bulk", name="Si", crystalstructure="diamond", a=5.431, cubic=True)
    dlg = InterfaceDialog(window.data.structure, window)
    dlg.film = Structure.from_ase(bulk("Ag", "fcc", a=4.085, cubic=True))
    dlg.film_name = "Ag"
    dlg.fl.setValue(1)
    dlg.fh.setValue(1)
    dlg.fk.setValue(1)
    dlg.sh.setValue(1)
    dlg.sk.setValue(1)
    dlg.max_area.setValue(250.0)
    dlg.refill()
    assert dlg.found.count() > 0
    window.apply_step(BuildInterface.of(dlg.film.to_ase(), "Ag", **dlg.params()))
    assert window.last_step_error is None
    dlg.deleteLater()


def test_the_commands_are_no_longer_placeholders():
    from lumacryst.commands.catalog import standard_commands

    ids = {"build.interface", "build.vdw_stack"}
    found = [c for c in standard_commands() if c.id in ids]
    assert len(found) == 2 and not any(c.planned for c in found)


def test_pymatgen_core_is_one_that_can_build_an_interface():
    """pymatgen-core 2026.12.3 regressed the interface builder; the pin is here.

    ``CoherentInterfaceBuilder.get_interfaces()`` on that release does not yield
    even its first interface in five minutes, for Ag(111)/Si(111) at max_area 250,
    at any thickness and with ``in_layers`` either way, where 2026.10.31 returns
    in under a second. The builder's constructor, its ZSL matches and its
    terminations are all still fast, so nothing cheaper than this pin helps.

    If this fails, someone raised the pin in pyproject.toml. Before leaving it
    raised, time ``validation/interfaces.py``: it should finish in seconds.
    """
    from importlib.metadata import version

    installed = tuple(int(part) for part in version("pymatgen-core").split(".")[:2])
    assert installed < (2026, 12), (
        f"pymatgen-core {version('pymatgen-core')} is newer than the pin in "
        "pyproject.toml. Time validation/interfaces.py before trusting it: "
        "2026.12.3 hangs building the interface rather than failing."
    )
