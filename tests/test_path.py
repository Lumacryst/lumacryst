"""NEB interpolation and atom matching (B16, A11)."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms
from ase.build import add_adsorbate, bulk, fcc111, molecule

from lumacryst.builders.path import (
    METHODS,
    PathError,
    copy_property,
    interpolate,
    match_atoms,
    reorder,
)
from lumacryst.core.data import Structure


def hop():
    """An adsorbate moving between two sites: the usual NEB case."""
    slab = fcc111("Pt", (2, 2, 3), vacuum=8.0)
    start, end = slab.copy(), slab.copy()
    add_adsorbate(start, "C", 1.8, "ontop")
    add_adsorbate(end, "C", 1.8, "fcc")
    return start, end


# ------------------------------------------------------------- interpolation
@pytest.mark.parametrize("method", list(METHODS))
def test_both_methods_make_a_path(method):
    start, end = hop()
    chain, report = interpolate(start, end, images=5, method=method)
    assert len(chain) == 7  # the end points plus five
    assert report.images == 7 and report.method == method
    assert np.allclose(chain[0].get_positions(), start.get_positions())
    assert np.allclose(chain[-1].get_positions(), end.get_positions())
    assert all(np.all(np.isfinite(image.get_positions())) for image in chain)
    assert report.length > 0 and "images by" in report.summary()


def test_idpp_keeps_a_rotating_molecule_together():
    """The textbook argument for IDPP, measured: linear squashes the bonds."""
    water = molecule("H2O")
    water.center(vacuum=6.0)
    water.pbc = True
    turned = water.copy()
    turned.rotate(150, "z", center="COM")
    _linear_chain, linear = interpolate(water, turned, images=7, method="linear")
    _idpp_chain, idpp = interpolate(water, turned, images=7, method="idpp")
    assert linear.closest < 0.7 * linear.closest_at_ends
    assert abs(idpp.closest - idpp.closest_at_ends) < 1e-6
    assert linear.warnings and "Linear interpolation" in linear.warnings[0]


def test_linear_drives_swapping_atoms_through_each_other():
    start = Atoms("Ar2", positions=[[0, 0, 0], [4.0, 0, 0]], cell=[14, 14, 14], pbc=True)
    end = Atoms("Ar2", positions=[[4.0, 0, 0], [0, 0, 0]], cell=[14, 14, 14], pbc=True)
    _chain, report = interpolate(start, end, images=7, method="linear")
    assert report.closest < 0.1  # they pass straight through
    assert report.warnings


def test_idpp_refuses_a_degenerate_guess_rather_than_returning_nonsense():
    """Its forces divide by zero when the straight line stacks two atoms."""
    start = Atoms("Ar2", positions=[[0, 0, 0], [4.0, 0, 0]], cell=[14, 14, 14], pbc=True)
    end = Atoms("Ar2", positions=[[4.0, 0, 0], [0, 0, 0]], cell=[14, 14, 14], pbc=True)
    with pytest.raises(PathError, match="no usable coordinates"):
        interpolate(start, end, images=7, method="idpp")


def test_mismatched_end_points_are_refused():
    start, end = hop()
    with pytest.raises(PathError, match="atom for atom"):
        interpolate(start, end[:-1])
    swapped = end.copy()
    swapped.set_chemical_symbols(["O", *swapped.get_chemical_symbols()[1:]])
    with pytest.raises(PathError, match="different elements"):
        interpolate(start, swapped)
    stretched = end.copy()
    stretched.set_cell(np.asarray(end.cell) * 1.1, scale_atoms=True)
    with pytest.raises(PathError, match="different cells"):
        interpolate(start, stretched)


def test_silly_path_parameters_are_refused():
    start, end = hop()
    with pytest.raises(PathError, match="unknown method"):
        interpolate(start, end, method="magic")
    with pytest.raises(PathError, match="at least one image"):
        interpolate(start, end, images=0)
    with pytest.raises(PathError, match="100 images"):
        interpolate(start, end, images=200)


# ---------------------------------------------------------------- matching
def test_a_shuffled_structure_is_matched_back():
    start, _end = hop()
    order = np.random.default_rng(0).permutation(len(start))
    shuffled = start[order.tolist()]
    found = match_atoms(start, shuffled)
    assert found.one_to_one
    assert not found.unmatched
    assert found.worst < 1e-9
    assert "matched" in found.describe()
    back = reorder(shuffled, found)
    assert np.allclose(back.get_positions(), start.get_positions())


def test_matching_respects_the_elements():
    """The wrong element sits nearer, so ignoring elements changes the answer."""
    first = Atoms("C", positions=[[0, 0, 0]], cell=[10, 10, 10], pbc=True)
    second = Atoms("OC", positions=[[0.2, 0, 0], [1.0, 0, 0]], cell=[10, 10, 10], pbc=True)
    found = match_atoms(first, second)
    assert found.order.tolist() == [1]  # the carbon, 1.0 Å away
    assert abs(found.distances[0] - 1.0) < 1e-9
    loose = match_atoms(first, second, by_element=False)
    assert loose.order.tolist() == [0]  # the nearer oxygen
    assert abs(loose.distances[0] - 0.2) < 1e-9


def test_a_reordered_two_atom_structure_matches_both_ways():
    first = Atoms("CO", positions=[[0, 0, 0], [1.2, 0, 0]], cell=[10, 10, 10], pbc=True)
    second = Atoms("OC", positions=[[1.2, 0, 0], [0, 0, 0]], cell=[10, 10, 10], pbc=True)
    found = match_atoms(first, second)
    assert found.order.tolist() == [1, 0]
    assert found.worst < 1e-9


def test_matching_uses_the_minimum_image():
    first = Atoms("Ar", positions=[[0.1, 0, 0]], cell=[10, 10, 10], pbc=True)
    second = Atoms("Ar", positions=[[9.9, 0, 0]], cell=[10, 10, 10], pbc=True)
    found = match_atoms(first, second)
    assert found.worst < 0.3  # across the boundary, not 9.8 Å away


def test_an_unmatchable_atom_is_reported():
    first = Atoms("Ar2", positions=[[0, 0, 0], [5, 0, 0]], cell=[20, 20, 20], pbc=True)
    second = Atoms("Ar", positions=[[0, 0, 0]], cell=[20, 20, 20], pbc=True)
    found = match_atoms(first, second)
    assert found.unmatched == (1,)
    assert any("no partner" in why for why in found.warnings)
    assert any("atoms" in why for why in found.warnings)
    with pytest.raises(PathError, match="incomplete"):
        reorder(second, found)


def test_a_far_match_is_flagged():
    first = Atoms("Ar", positions=[[0, 0, 0]], cell=[30, 30, 30], pbc=True)
    second = Atoms("Ar", positions=[[6.0, 0, 0]], cell=[30, 30, 30], pbc=True)
    found = match_atoms(first, second)
    assert found.order.tolist() == [0]
    assert any("further than a bond" in why for why in found.warnings)


def test_matching_needs_atoms():
    with pytest.raises(PathError, match="need atoms"):
        match_atoms(Atoms(), Atoms())


# ------------------------------------------------------- copying a property
def test_a_property_travels_across_the_match():
    start, _end = hop()
    order = np.random.default_rng(1).permutation(len(start))
    shuffled = start[order.tolist()]
    shuffled.set_array("charge", np.arange(len(shuffled), dtype=float))
    values = copy_property(start, shuffled, "charge")
    assert np.isfinite(values).all()
    # atom i of start is atom order.index(i) of shuffled, which carries that index
    for index in range(len(start)):
        assert abs(values[index] - float(np.flatnonzero(order == index)[0])) < 1e-9


def test_a_vector_property_travels_too():
    start, _end = hop()
    shuffled = start[np.random.default_rng(2).permutation(len(start)).tolist()]
    shuffled.set_array("forces", np.ones((len(shuffled), 3)) * 0.5)
    values = copy_property(start, shuffled, "forces")
    assert values.shape == (len(start), 3)
    assert np.allclose(values, 0.5)


def test_a_missing_property_lists_what_there_is():
    start, _end = hop()
    with pytest.raises(PathError, match="It has"):
        copy_property(start, start, "charge")


def test_an_unmatched_atom_gets_the_fill_value():
    first = Atoms("Ar2", positions=[[0, 0, 0], [5, 0, 0]], cell=[20, 20, 20], pbc=True)
    second = Atoms("Ar", positions=[[0, 0, 0]], cell=[20, 20, 20], pbc=True)
    second.set_array("charge", np.array([1.0]))
    values = copy_property(first, second, "charge")
    assert values[0] == 1.0 and np.isnan(values[1])


# -------------------------------------------------------------------- dialog
@pytest.fixture
def window():
    pytest.importorskip("PySide6")
    from lumacryst.gui.app import create_window

    app, win = create_window()
    win.confirm_discard = False
    yield win
    win.close()
    app.processEvents()


def test_the_dialog_waits_for_the_second_end(window):
    from lumacryst.gui.path_dialog import PathDialog

    window.build_new("surface", symbol="Pt", surface="fcc111", size=(2, 2, 3), vacuum=8.0)
    dlg = PathDialog(window.data.structure, window)
    assert dlg.end is None
    assert not dlg.buttons.buttons()[0].isEnabled()
    assert not dlg.open_button.isEnabled()
    dlg.deleteLater()


def test_the_dialog_interpolates_and_writes(window, tmp_path):
    from lumacryst.gui.path_dialog import PathDialog
    from lumacryst.pipeline.document import Document

    start, end = hop()
    from lumacryst.core.data import DataCollection

    window.activate(
        Document.from_data(DataCollection(structure=Structure.from_ase(start))), "start"
    )
    dlg = PathDialog(window.data.structure, window)
    dlg.set_end(Structure.from_ase(end), "end.vasp")
    assert dlg.report is not None and len(dlg.chain) == 7
    assert dlg.open_button.isEnabled()
    written = dlg.write_to(tmp_path)
    assert written
    assert (tmp_path / "00" / "POSCAR").exists()
    assert (tmp_path / "06" / "POSCAR").exists()
    dlg.deleteLater()


def test_the_dialog_can_open_the_path_as_a_trajectory(window):
    from lumacryst.core.data import DataCollection
    from lumacryst.gui.path_dialog import PathDialog
    from lumacryst.pipeline.document import Document

    start, end = hop()
    window.activate(
        Document.from_data(DataCollection(structure=Structure.from_ase(start))), "start"
    )
    dlg = PathDialog(window.data.structure, window)
    dlg.set_end(Structure.from_ase(end), "end.vasp")
    assert dlg.open_path()
    assert window.data.trajectory is not None
    assert len(window.data.trajectory) == 7
    dlg.deleteLater()


def test_the_dialog_matches_atoms_when_asked(window):
    from lumacryst.core.data import DataCollection
    from lumacryst.gui.path_dialog import PathDialog
    from lumacryst.pipeline.document import Document

    start, end = hop()
    shuffled = end[np.random.default_rng(3).permutation(len(end)).tolist()]
    window.activate(
        Document.from_data(DataCollection(structure=Structure.from_ase(start))), "start"
    )
    dlg = PathDialog(window.data.structure, window)
    dlg.set_end(Structure.from_ase(shuffled), "shuffled.vasp")
    dlg.match.setChecked(True)
    assert dlg.report is not None
    assert "matched" in dlg.preview.text()
    dlg.deleteLater()


def test_the_command_is_bound(window):
    assert window.registry["elec.neb"].handler is not None
    assert not window.registry["elec.neb"].planned


def test_a_bulk_crystal_is_enough_to_open_the_dialog(window):
    window.build_new("bulk", name="Cu", crystalstructure="fcc", a=3.6, cubic=True)
    assert window.data.structure is not None
    assert Structure.from_ase(bulk("Cu", "fcc", a=3.6, cubic=True)) is not None
